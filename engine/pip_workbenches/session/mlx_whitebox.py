"""White-box MLX residual hooks: tokenizer, logit lens, steering and saliency (P3·2).

This module opens a live local ``mlx_lm`` decoder-only checkpoint for mechanistic
inspection on the user's own prompts:

* **Tokenizer & embeddings** -- exact token ids from the same tokenizer object
  ``mlx_lm.load`` returned (encoded with ``mlx_lm``'s own special-token rule),
  per-token raw bytes, byte-aligned character spans and input-embedding L2
  norms (dequantized rows for quantized embedding tables).
* **Logit lens** -- one forward pass with transparent residual hooks that
  capture the residual stream ``h_l`` after every (or a strided subset of)
  transformer block; each ``h_l`` is projected through the model's own final
  norm + LM head (+ final logit soft-cap where the architecture applies one).
  The final-layer projection is checked against the model's real logits.
* **Activation steering** -- a steering vector ``v`` (contrastive
  ``mean(h_l(pos)) - mean(h_l(neg))`` or a custom direction) is injected as
  ``h_l += alpha * v`` at selected blocks during the forward pass and greedy
  generation, with side-by-side baseline vs steered logits and continuations.
  ``alpha == 0`` is verified to reproduce the unhooked baseline bit for bit.
* **Gradient saliency** -- ``mx.value_and_grad`` of a target logit (or logprob,
  optionally minus a foil) w.r.t. the input embeddings, reported as per-token
  ``||grad||_2`` and ``grad . input``, under a hard sequence-length cap.

Hooks never edit weights: each block in ``inner.layers`` is temporarily wrapped
by a proxy that forwards every call and attribute, and the original list entries
are restored in ``finally``. Architectures are detected explicitly; anything
outside :data:`SUPPORTED_ARCHITECTURES` fails closed with a clear reason.

A deterministic numpy :class:`SyntheticWhiteboxModel` implements the same
operations (analytic gradients included) for the fake worker backend and for
offline tests; its results are labelled ``numpy_reference`` /
``synthetic_fixture`` and are never evidence about a real model.

Measurements describe only the inspected local checkpoint. They do not reveal
the hidden internals of a closed or remote model (e.g. an Ollama or API model),
and attribution scores do not prove causal mechanism.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import math
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

MLX_WHITEBOX_API_VERSION: Final = "p3.2.mlx-whitebox.v1"
INTERNALS_OPERATIONS: Final[tuple[str, ...]] = ("tokenize", "logit_lens", "steer", "saliency")
MAX_INTERNALS_PROMPT_TOKENS: Final = 2048
MAX_SALIENCY_TOKENS: Final = 512
DEFAULT_SALIENCY_MAX_TOKENS: Final = 256
MAX_LENS_POSITIONS: Final = 64
MAX_LENS_TOP_K: Final = 20
MAX_STEER_LAYERS: Final = 8
MAX_STEER_NEW_TOKENS: Final = 64
MAX_CONTRAST_PROMPTS: Final = 16
STEER_ALPHA_LIMIT: Final = 256.0
# Full-sequence head projections keep the final-layer lens bit-identical to the
# model's own head (same matmul kernel path); beyond these sizes positions are
# projected alone and compared within a stated bf16 tolerance instead.
FULL_PROJECTION_MAX_TOKENS: Final = 256
FULL_PROJECTION_MAX_ELEMENTS: Final = 1 << 28
FINAL_LAYER_EXACT_TOLERANCE: Final = 1e-3
FINAL_LAYER_SLICE_TOLERANCE: Final = 0.25

PROVENANCE_LIVE: Final = "live_mlx"
PROVENANCE_REFERENCE: Final = "numpy_reference"
EVIDENCE_REAL: Final = "real_model"
EVIDENCE_SYNTHETIC: Final = "synthetic_fixture"

CROSS_MODEL_DISCLOSURE: Final = (
    "These measurements describe only the inspected local checkpoint's own weights, "
    "activations, logits and gradients. They do not reveal the hidden internals of a "
    "closed, remote or black-box (e.g. Ollama) model."
)
ATTRIBUTION_DISCLAIMER: Final = (
    "Gradient saliency is a local first-order sensitivity measure; it does not prove "
    "causal mechanism."
)

SUPPORTED_ARCHITECTURES: Final[dict[str, str]] = {
    "llama": "Llama 2 / Llama 3 (dense decoder)",
    "mistral": "Mistral (Llama-style dense decoder)",
    "qwen2": "Qwen2 / Qwen2.5 (dense decoder)",
    "qwen3": "Qwen3 (dense decoder)",
    "qwen3_5": "Qwen3.5 hybrid (Gated DeltaNet linear attention + full attention)",
    "gemma2": "Gemma 2 (soft-capped logits)",
    "gemma3": "Gemma 3 (text tower of the multimodal checkpoint)",
    "gemma3_text": "Gemma 3 (text-only)",
}
_GEMMA_FAMILIES: Final = frozenset({"gemma2", "gemma3", "gemma3_text"})

Operation = Literal["tokenize", "logit_lens", "steer", "saliency"]
_F64 = npt.NDArray[np.float64]


# MARK: - Errors


class WhiteboxError(Exception):
    """Structured white-box probe error (``code`` maps to an HTTP status upstream)."""

    code: str = "whitebox_error"

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = dict(details or {})


class UnsupportedArchitectureError(WhiteboxError):
    """The loaded checkpoint is outside the explicitly supported decoder families."""

    code = "unsupported_architecture"


class SequenceTooLongError(WhiteboxError):
    """The rendered prompt exceeds the probe's token cap."""

    code = "sequence_too_long"


class WhiteboxRequestError(WhiteboxError):
    """The request is well-formed JSON but invalid for this model (layer, token, vector)."""

    code = "invalid_request"


class GradientUnsupportedError(WhiteboxError):
    """No differentiable path exists through this checkpoint's kernels."""

    code = "gradient_unsupported"


class WhiteboxCancelled(WhiteboxError):
    """The probe was cancelled cooperatively between phases."""

    code = "cancelled"


# MARK: - Request contracts


class _PromptRequest(BaseModel):
    """Shared prompt fields: raw prompt or chat-template rendering."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str | None = Field(default=None, min_length=1, max_length=1024)
    prompt: str = Field(min_length=1, max_length=32_000)
    system_prompt: str | None = Field(default=None, max_length=8_000)
    use_chat_template: bool = False
    enable_thinking: bool = False

    @model_validator(mode="after")
    def _prompt_not_blank(self) -> _PromptRequest:
        if not self.prompt.strip():
            raise ValueError("prompt must not be blank")
        return self

    def chat_messages(self) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": self.prompt})
        return messages


class TokenizeRequest(_PromptRequest):
    """``POST /v1/labs/internals/tokenize``."""

    include_embedding_norms: bool = True


class LogitLensRequest(_PromptRequest):
    """``POST /v1/labs/internals/logit-lens``."""

    top_k: int = Field(default=5, ge=1, le=MAX_LENS_TOP_K)
    layers: tuple[int, ...] | None = Field(default=None, min_length=1, max_length=512)
    layer_stride: int = Field(default=1, ge=1, le=64)
    positions: Literal["last", "all"] = "last"
    max_positions: int = Field(default=32, ge=1, le=MAX_LENS_POSITIONS)
    include_embeddings: bool = True
    target_token: str | None = Field(default=None, min_length=1, max_length=256)
    target_token_id: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _single_target(self) -> LogitLensRequest:
        if self.target_token is not None and self.target_token_id is not None:
            raise ValueError("provide at most one of target_token or target_token_id")
        return self


class SteerRequest(_PromptRequest):
    """``POST /v1/labs/internals/steer``."""

    layers: tuple[int, ...] = Field(min_length=1, max_length=MAX_STEER_LAYERS)
    alpha: float = Field(default=4.0, ge=-STEER_ALPHA_LIMIT, le=STEER_ALPHA_LIMIT)
    vector_mode: Literal["contrastive", "custom"] = "contrastive"
    positive_prompts: tuple[str, ...] = Field(default=(), max_length=MAX_CONTRAST_PROMPTS)
    negative_prompts: tuple[str, ...] = Field(default=(), max_length=MAX_CONTRAST_PROMPTS)
    contrast_position: Literal["last", "mean"] = "last"
    custom_vector: tuple[float, ...] | None = Field(default=None, min_length=1, max_length=65_536)
    normalize: bool = False
    inject_positions: Literal["all", "last"] = "all"
    max_new_tokens: int = Field(default=24, ge=0, le=MAX_STEER_NEW_TOKENS)
    top_k: int = Field(default=8, ge=1, le=MAX_LENS_TOP_K)
    target_tokens: tuple[str, ...] = Field(default=(), max_length=8)

    @model_validator(mode="after")
    def _vector_source_valid(self) -> SteerRequest:
        if not math.isfinite(self.alpha):
            raise ValueError("alpha must be finite")
        if len(set(self.layers)) != len(self.layers):
            raise ValueError("steering layers must be unique")
        if any(layer < 0 for layer in self.layers):
            raise ValueError("steering layers must be non-negative block indices")
        for text in (*self.positive_prompts, *self.negative_prompts, *self.target_tokens):
            if not text.strip() or len(text) > 4_000:
                raise ValueError("contrast prompts and target tokens must be 1...4000 chars")
        if self.vector_mode == "contrastive":
            if not self.positive_prompts or not self.negative_prompts:
                raise ValueError(
                    "contrastive steering needs at least one positive and one negative prompt"
                )
            if self.custom_vector is not None:
                raise ValueError("custom_vector is only accepted with vector_mode='custom'")
        else:
            if self.custom_vector is None:
                raise ValueError("vector_mode='custom' requires custom_vector")
            if not all(math.isfinite(x) for x in self.custom_vector):
                raise ValueError("custom_vector entries must be finite")
        return self


class SaliencyRequest(_PromptRequest):
    """``POST /v1/labs/internals/saliency``."""

    target_token: str | None = Field(default=None, min_length=1, max_length=256)
    target_token_id: int | None = Field(default=None, ge=0)
    foil_token: str | None = Field(default=None, min_length=1, max_length=256)
    foil_token_id: int | None = Field(default=None, ge=0)
    objective: Literal["logit", "logprob"] = "logit"
    max_seq_len: int = Field(default=DEFAULT_SALIENCY_MAX_TOKENS, ge=1, le=MAX_SALIENCY_TOKENS)
    top_k: int = Field(default=5, ge=1, le=MAX_LENS_TOP_K)

    @model_validator(mode="after")
    def _single_target_and_foil(self) -> SaliencyRequest:
        if self.target_token is not None and self.target_token_id is not None:
            raise ValueError("provide at most one of target_token or target_token_id")
        if self.foil_token is not None and self.foil_token_id is not None:
            raise ValueError("provide at most one of foil_token or foil_token_id")
        return self


InternalsRequest = TokenizeRequest | LogitLensRequest | SteerRequest | SaliencyRequest

REQUEST_MODELS: Final[dict[str, type[_PromptRequest]]] = {
    "tokenize": TokenizeRequest,
    "logit_lens": LogitLensRequest,
    "steer": SteerRequest,
    "saliency": SaliencyRequest,
}


def parse_internals_request(operation: str, payload: Mapping[str, Any]) -> InternalsRequest:
    """Validate one operation's JSON body (``ValidationError`` / ``WhiteboxRequestError``)."""

    model = REQUEST_MODELS.get(operation)
    if model is None:
        raise WhiteboxRequestError(
            f"unknown internals operation {operation!r}; "
            f"expected one of {list(INTERNALS_OPERATIONS)}"
        )
    parsed = model.model_validate(dict(payload))
    assert isinstance(parsed, (TokenizeRequest, LogitLensRequest, SteerRequest, SaliencyRequest))
    return parsed


def validation_message(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ()))
        parts.append(f"{loc}: {err.get('msg', 'invalid')}" if loc else str(err.get("msg")))
    return "; ".join(parts) or str(exc)


# MARK: - Shared numeric helpers


@dataclass(frozen=True)
class DistributionStats:
    """Reduced next-token distribution statistics at P positions (numpy, host side)."""

    top_ids: npt.NDArray[np.int64]  # (P, k)
    top_logits: npt.NDArray[np.float64]  # (P, k)
    top_probs: npt.NDArray[np.float64]  # (P, k)
    entropy: npt.NDArray[np.float64]  # (P,)
    target_logit: npt.NDArray[np.float64] | None = None  # (P,)
    target_prob: npt.NDArray[np.float64] | None = None
    target_rank: npt.NDArray[np.int64] | None = None  # 1-based
    kl_to_reference: npt.NDArray[np.float64] | None = None


def _np_log_softmax(logits: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def np_distribution_stats(
    logits: npt.NDArray[np.float64],
    *,
    top_k: int,
    target_id: int | None,
    reference_logp: npt.NDArray[np.float64] | None = None,
) -> DistributionStats:
    """Numpy reduction of (P, V) logits (top-k, entropy, target rank, KL to reference)."""

    x = np.asarray(logits, dtype=np.float64)
    logp = _np_log_softmax(x)
    p = np.exp(logp)
    entropy = -np.sum(p * logp, axis=-1)
    k = min(top_k, x.shape[-1])
    order = np.argsort(-x, axis=-1, kind="stable")[:, :k]
    top_logits = np.take_along_axis(x, order, axis=-1)
    top_probs = np.take_along_axis(p, order, axis=-1)
    t_logit = t_prob = None
    t_rank = None
    if target_id is not None:
        t_logit = x[:, target_id]
        t_prob = p[:, target_id]
        t_rank = (np.sum(x > t_logit[:, None], axis=-1) + 1).astype(np.int64)
    kl = None
    if reference_logp is not None:
        ref = np.asarray(reference_logp, dtype=np.float64)
        kl = np.sum(np.exp(ref) * (ref - logp), axis=-1)
    return DistributionStats(
        top_ids=order.astype(np.int64),
        top_logits=top_logits,
        top_probs=top_probs,
        entropy=entropy,
        target_logit=t_logit,
        target_prob=t_prob,
        target_rank=t_rank,
        kl_to_reference=kl,
    )


def _round(value: float, digits: int = 6) -> float:
    if not math.isfinite(value):
        return float(value)
    return round(float(value), digits)


# MARK: - Architecture detection (MLX)


@dataclass
class ArchitectureInfo:
    """Explicitly detected decoder layout used for residual hooks and the lens head."""

    model_type: str
    family: str
    inner: Any
    head_owner: Any
    num_layers: int
    hidden_size: int
    vocab_size: int
    tied_embeddings: bool
    final_logit_softcap: float | None
    embedding_scale: float | None
    layer_kinds: tuple[str, ...]
    quantization: dict[str, Any] | None
    supports_input_embeddings: bool
    notes: tuple[str, ...] = ()

    @property
    def layers(self) -> list[Any]:
        layers: list[Any] = self.inner.layers
        return layers

    def head(self, normed: Any) -> Any:
        """Apply the model's own LM head (+ soft-cap) to final-normed hidden states."""

        lm_head = getattr(self.head_owner, "lm_head", None)
        if callable(lm_head) and not self.tied_embeddings:
            out = lm_head(normed)
        else:
            out = self.inner.embed_tokens.as_linear(normed)
        if self.final_logit_softcap:
            mx = importlib.import_module("mlx.core")
            cap = self.final_logit_softcap
            out = mx.tanh(out / cap) * cap
        return out

    def project(self, hidden: Any) -> Any:
        """Logit-lens projection: final norm then LM head (model dtype in, model dtype out)."""

        return self.head(self.inner.norm(hidden))

    def to_dict(self) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        for kind in self.layer_kinds:
            kinds[kind] = kinds.get(kind, 0) + 1
        return {
            "model_type": self.model_type,
            "family": self.family,
            "support_level": "supported",
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "tied_embeddings": self.tied_embeddings,
            "final_norm": type(self.inner.norm).__name__,
            "final_logit_softcap": self.final_logit_softcap,
            "embedding_scale": self.embedding_scale,
            "layer_kinds": list(self.layer_kinds),
            "layer_kind_counts": kinds,
            "quantization": self.quantization,
            "notes": list(self.notes),
        }


def _model_type_of(model: Any) -> str:
    for candidate in (
        getattr(model, "model_type", None),
        getattr(getattr(model, "args", None), "model_type", None),
    ):
        if isinstance(candidate, str) and candidate:
            return candidate
    return ""


def _layer_kind(layer: Any) -> str:
    if getattr(layer, "is_linear", False):
        return "linear_attention"
    if getattr(layer, "is_sliding", False) or getattr(layer, "use_sliding", False):
        return "sliding_attention"
    if hasattr(layer, "self_attn"):
        return "full_attention"
    return "block"


def detect_architecture(model: Any) -> ArchitectureInfo:
    """Detect a supported ``mlx_lm`` decoder layout or fail closed with a clear reason."""

    model_type = _model_type_of(model)
    supported = sorted(SUPPORTED_ARCHITECTURES)
    if model_type not in SUPPORTED_ARCHITECTURES:
        raise UnsupportedArchitectureError(
            f"model_type {model_type or '<unknown>'!r} is not a supported white-box decoder "
            f"family; supported: {', '.join(supported)}. Residual hooks, the logit lens head "
            "and gradient paths are only enabled for explicitly verified layouts.",
            details={"model_type": model_type or None, "supported": supported},
        )
    head_owner = getattr(model, "language_model", None)
    if head_owner is None or not hasattr(head_owner, "model"):
        head_owner = model
    inner = getattr(head_owner, "model", None)
    missing: list[str] = []
    layers = getattr(inner, "layers", None) if inner is not None else None
    if inner is None:
        missing.append("inner transformer (.model)")
    if not isinstance(layers, list) or not layers:
        missing.append("transformer block list (.layers)")
    if inner is not None and not callable(getattr(inner, "norm", None)):
        missing.append("final norm (.norm)")
    embed = getattr(inner, "embed_tokens", None) if inner is not None else None
    if embed is None or not callable(embed):
        missing.append("token embedding (.embed_tokens)")
    if missing:
        raise UnsupportedArchitectureError(
            f"{model_type!r} checkpoint does not expose the expected decoder layout: "
            f"missing {', '.join(missing)}.",
            details={"model_type": model_type, "missing": missing, "supported": supported},
        )
    assert isinstance(layers, list)
    if any(layer is None for layer in layers):
        raise UnsupportedArchitectureError(
            "pipeline-sharded checkpoints (some blocks resident on another rank) are not "
            "supported by local residual hooks.",
            details={"model_type": model_type},
        )
    args = getattr(head_owner, "args", None) or getattr(model, "args", None)
    hidden_size = int(getattr(args, "hidden_size", 0) or 0)
    vocab_size = int(getattr(args, "vocab_size", 0) or 0)
    lm_head = getattr(head_owner, "lm_head", None)
    tie_flag = getattr(args, "tie_word_embeddings", None)
    tied = bool(tie_flag) if tie_flag is not None else not callable(lm_head)
    if not tied and not callable(lm_head):
        tied = True
    if tied and not callable(getattr(embed, "as_linear", None)):
        raise UnsupportedArchitectureError(
            f"{model_type!r} ties its LM head to the embedding table but the embedding "
            "module exposes no as_linear projection.",
            details={"model_type": model_type, "missing": ["embed_tokens.as_linear"]},
        )
    softcap_raw = getattr(head_owner, "final_logit_softcapping", None)
    softcap = float(softcap_raw) if isinstance(softcap_raw, (int, float)) and softcap_raw else None
    embedding_scale = (
        math.sqrt(hidden_size) if model_type in _GEMMA_FAMILIES and hidden_size else None
    )
    quantization: dict[str, Any] | None = None
    bits = getattr(embed, "bits", None)
    if isinstance(bits, int):
        quantization = {
            "bits": bits,
            "group_size": getattr(embed, "group_size", None),
            "mode": str(getattr(embed, "mode", "affine")),
        }
    try:
        params = inspect.signature(model.__call__).parameters
        supports_input_embeddings = "input_embeddings" in params
    except (TypeError, ValueError):
        supports_input_embeddings = False
    kinds = tuple(_layer_kind(layer) for layer in layers)
    notes: list[str] = []
    if "linear_attention" in kinds:
        notes.append(
            "Hybrid stack: Gated DeltaNet linear-attention blocks interleave with full "
            "softmax-attention blocks; both write the same residual stream h_l."
        )
    if quantization is not None:
        notes.append(
            f"{quantization['bits']}-bit quantized weights: embedding rows and logits are "
            "dequantized on the fly; the quantized tables themselves are never edited."
        )
    if embedding_scale is not None:
        notes.append(
            f"Gemma scales input embeddings by sqrt(hidden_size)={embedding_scale:.3f} before "
            "block 0; reported embedding norms are raw table rows."
        )
    if softcap is not None:
        notes.append(f"Final logits are soft-capped with tanh(x/{softcap})*{softcap}.")
    return ArchitectureInfo(
        model_type=model_type,
        family=SUPPORTED_ARCHITECTURES[model_type],
        inner=inner,
        head_owner=head_owner,
        num_layers=len(layers),
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        tied_embeddings=tied,
        final_logit_softcap=softcap,
        embedding_scale=embedding_scale,
        layer_kinds=kinds,
        quantization=quantization,
        supports_input_embeddings=supports_input_embeddings,
        notes=tuple(notes),
    )


# MARK: - Residual hooks (MLX)


@dataclass
class SteeringSpec:
    """One layer's injection: ``h_l += alpha * v`` (``last_only`` = final position per call)."""

    vector: npt.NDArray[np.float32]
    alpha: float
    last_only: bool = False


class _HookSession:
    def __init__(
        self,
        capture_layers: Sequence[int],
        capture_embeddings: bool,
        steering: Mapping[int, tuple[Any, bool]],
    ) -> None:
        self.capture_layers = frozenset(int(i) for i in capture_layers)
        self.capture_embeddings = capture_embeddings
        self.steering = dict(steering)
        self.captured: dict[int, Any] = {}
        self.embeddings: Any = None
        self.calls = 0


class _ResidualHook:
    """Transparent proxy around one block: forwards calls/attributes, captures/steers output."""

    def __init__(self, layer: Any, index: int, session: _HookSession) -> None:
        self._pip_layer = layer
        self._pip_index = index
        self._pip_session = session

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pip_layer, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        session = self._pip_session
        index = self._pip_index
        if index == 0 and session.capture_embeddings and args:
            session.embeddings = args[0]
        out = self._pip_layer(*args, **kwargs)
        mx = importlib.import_module("mlx.core")
        if not isinstance(out, mx.array):
            raise UnsupportedArchitectureError(
                f"block {index} returned {type(out).__name__}, not a residual array; this "
                "layout cannot be hooked transparently."
            )
        steer = session.steering.get(index)
        if steer is not None:
            delta, last_only = steer
            delta = delta.astype(out.dtype)
            if last_only and out.ndim == 3 and out.shape[1] > 1:
                out = mx.concatenate([out[:, :-1, :], out[:, -1:, :] + delta], axis=1)
            else:
                out = out + delta
        if index in session.capture_layers:
            session.captured[index] = out
        session.calls += 1
        return out


@contextlib.contextmanager
def residual_hooks(
    arch: ArchitectureInfo,
    *,
    capture_layers: Sequence[int] = (),
    capture_embeddings: bool = False,
    steering: Mapping[int, SteeringSpec] | None = None,
) -> Iterator[_HookSession]:
    """Temporarily wrap every block; the original list entries are always restored."""

    mx = importlib.import_module("mlx.core")
    prepared: dict[int, tuple[Any, bool]] = {}
    for layer_index, spec in (steering or {}).items():
        vector = mx.array(np.asarray(spec.vector, dtype=np.float32))
        prepared[int(layer_index)] = (float(spec.alpha) * vector, bool(spec.last_only))
    session = _HookSession(capture_layers, capture_embeddings, prepared)
    layers = arch.layers
    originals = list(layers)
    try:
        for i, layer in enumerate(originals):
            layers[i] = _ResidualHook(layer, i, session)
        yield session
    finally:
        for i, layer in enumerate(originals):
            layers[i] = layer


# MARK: - Tokenizer helpers


def _gpt2_unicode_to_byte() -> dict[str, int]:
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    byte_values = list(printable)
    code_points = list(printable)
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            code_points.append(256 + extra)
            extra += 1
    return {chr(cp): bv for bv, cp in zip(byte_values, code_points, strict=True)}


_UNICODE_TO_BYTE: Final = _gpt2_unicode_to_byte()


@dataclass
class TokenRecord:
    index: int
    token_id: int
    piece: str
    raw: bytes | None
    special: bool
    char_start: int | None = None
    char_end: int | None = None
    added: bool = False
    partial_char: bool = False
    embedding_l2_norm: float | None = None

    def to_dict(self) -> dict[str, Any]:
        text = (
            self.piece
            if self.special or self.raw is None
            else self.raw.decode("utf-8", errors="replace")
        )
        return {
            "index": self.index,
            "id": self.token_id,
            "piece": self.piece,
            "text": text,
            "bytes_hex": self.raw.hex() if self.raw is not None else None,
            "byte_length": len(self.raw) if self.raw is not None else 0,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "special": self.special,
            "added": self.added,
            "partial_char": self.partial_char,
            "embedding_l2_norm": self.embedding_l2_norm,
        }


def align_token_spans(text: str, records: list[TokenRecord]) -> tuple[bool, bool]:
    """Assign character spans by walking raw token bytes over ``text``'s UTF-8 bytes.

    Returns ``(aligned, bytes_concat_exact)``. Special tokens whose literal text
    is absent from ``text`` (e.g. an automatically prepended BOS) get a
    zero-width span and ``added=True``. Byte-level BPE can split one multi-byte
    character across tokens; such spans cover the whole character and are
    flagged ``partial_char``.
    """

    data = text.encode("utf-8")
    char_at_byte: list[int] = []
    boundaries = set()
    for char_index, char in enumerate(text):
        boundaries.add(len(char_at_byte))
        char_at_byte.extend([char_index] * len(char.encode("utf-8")))
    boundaries.add(len(data))
    char_at_byte.append(len(text))
    cursor = 0
    first_text_token = True
    for record in records:
        raw = record.raw
        if raw is None or raw == b"":
            record.char_start = record.char_end = char_at_byte[cursor]
            record.added = True
            continue
        candidate = raw
        if (
            first_text_token
            and not record.special
            and raw.startswith(b" ")
            and not data.startswith(b" ", cursor)
            and data.startswith(raw[1:], cursor)
        ):
            candidate = raw[1:]  # SentencePiece dummy-prefix space
        first_text_token = first_text_token and record.special
        if data.startswith(candidate, cursor):
            start, end = cursor, cursor + len(candidate)
            record.char_start = char_at_byte[start]
            record.char_end = char_at_byte[end - 1] + 1 if end > start else record.char_start
            record.partial_char = start not in boundaries or end not in boundaries
            cursor = end
            continue
        if record.special:
            record.char_start = record.char_end = char_at_byte[cursor]
            record.added = True
            continue
        for item in records:
            item.char_start = item.char_end = None
            item.partial_char = False
        return False, False
    return True, cursor == len(data)


# MARK: - Engines


@dataclass
class ForwardResult:
    logits: Any  # (1, n, V) native
    captured: dict[int, Any]  # layer -> (1, n, d) native
    embeddings: Any = None  # (1, n, d) native input to block 0


@dataclass
class SaliencyComputation:
    objective_value: float
    gradient: npt.NDArray[np.float64]  # (n, d)
    embeddings: npt.NDArray[np.float64]  # (n, d)
    gradient_meta: dict[str, Any] = field(default_factory=dict)


class WhiteboxEngine(Protocol):
    """Array primitives shared by the live MLX engine and the synthetic numpy engine."""

    backend: str
    provenance: str
    evidence: str
    num_layers: int
    hidden_size: int

    def architecture(self) -> dict[str, Any]: ...

    def render(self, request: _PromptRequest) -> tuple[str, bool]: ...

    def encode(self, text: str) -> tuple[list[int], bool]: ...

    def encode_fragment(self, text: str) -> list[int]: ...

    def token_text(self, token_id: int) -> str: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...

    def token_records(self, token_ids: Sequence[int]) -> list[TokenRecord]: ...

    def tokenizer_info(self) -> dict[str, Any]: ...

    def embedding_norms(self, token_ids: Sequence[int]) -> npt.NDArray[np.float64]: ...

    def forward(
        self,
        token_ids: Sequence[int],
        *,
        capture_layers: Sequence[int] = (),
        capture_embeddings: bool = False,
        steering: Mapping[int, SteeringSpec] | None = None,
    ) -> ForwardResult: ...

    def lens_logits(self, hidden: Any, positions: Sequence[int], *, full: bool) -> Any: ...

    def select_logits(self, logits: Any, positions: Sequence[int]) -> Any: ...

    def log_softmax(self, logits: Any) -> Any: ...

    def distribution_stats(
        self, logits: Any, *, top_k: int, target_id: int | None, reference_logp: Any = None
    ) -> DistributionStats: ...

    def max_abs_diff(self, a: Any, b: Any) -> float: ...

    def arrays_equal(self, a: Any, b: Any) -> bool: ...

    def residual_summary(
        self, hidden: Any, mode: Literal["last", "mean"]
    ) -> npt.NDArray[np.float64]: ...

    def mean_residual_norm(self, hidden: Any) -> float: ...

    def last_logits(self, logits: Any) -> npt.NDArray[np.float64]: ...

    def generate(
        self,
        token_ids: Sequence[int],
        *,
        max_new_tokens: int,
        steering: Mapping[int, SteeringSpec] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[int]: ...

    def saliency(
        self,
        token_ids: Sequence[int],
        *,
        target_id: int,
        foil_id: int | None,
        objective: Literal["logit", "logprob"],
    ) -> SaliencyComputation: ...

    def memory(self) -> dict[str, Any] | None: ...

    def release(self) -> None: ...


def _reference_sdpa(
    original: Callable[..., Any],
) -> Callable[..., Any]:
    """Unfused softmax attention with a VJP (fallback when fused kernels have none)."""

    mx = importlib.import_module("mlx.core")

    def _sdpa(
        q: Any,
        k: Any,
        v: Any,
        *,
        scale: float,
        mask: Any = None,
        sinks: Any = None,
        window_size: int = -1,
        **kwargs: Any,
    ) -> Any:
        if sinks is not None or window_size != -1:
            return original(
                q, k, v, scale=scale, mask=mask, sinks=sinks, window_size=window_size, **kwargs
            )
        n_q, n_kv = q.shape[1], k.shape[1]
        if n_q != n_kv:
            k = mx.repeat(k, n_q // n_kv, axis=1)
            v = mx.repeat(v, n_q // n_kv, axis=1)
        scores = (q.astype(mx.float32) * scale) @ k.astype(mx.float32).swapaxes(-1, -2)
        t_q, t_k = q.shape[2], k.shape[2]
        if isinstance(mask, str):
            q_idx = mx.arange(t_k - t_q, t_k)[:, None]
            k_idx = mx.arange(t_k)[None]
            scores = mx.where(q_idx >= k_idx, scores, -mx.inf)
        elif mask is not None:
            if mask.dtype == mx.bool_:
                scores = mx.where(mask, scores, -mx.inf)
            else:
                scores = scores + mask.astype(mx.float32)
        weights = mx.softmax(scores, axis=-1)
        return (weights @ v.astype(mx.float32)).astype(v.dtype)

    return _sdpa


def _is_missing_vjp(exc: Exception) -> bool:
    text = str(exc)
    return any(token in text for token in ("vjp", "VJP", "logsumexp"))


class MlxWhiteboxEngine:
    """Live MLX engine over a model/tokenizer pair returned by ``mlx_lm.load``."""

    backend = "mlx"
    provenance = PROVENANCE_LIVE
    evidence = EVIDENCE_REAL

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self._mx: Any = importlib.import_module("mlx.core")
        self.model = model
        self.tokenizer = tokenizer
        self.arch = detect_architecture(model)
        self.num_layers = self.arch.num_layers
        embed_weight_dim = self.arch.hidden_size
        if not embed_weight_dim:
            probe = self.arch.inner.embed_tokens(self._mx.array([0]))
            embed_weight_dim = int(probe.shape[-1])
        self.hidden_size = embed_weight_dim
        self._special_ids = self._collect_special_ids()

    # Tokenizer ------------------------------------------------------------

    def _collect_special_ids(self) -> dict[int, tuple[str, bool]]:
        specials: dict[int, tuple[str, bool]] = {}
        added = getattr(self.tokenizer, "added_tokens_decoder", None)
        if isinstance(added, Mapping):
            for token_id, token in added.items():
                content = str(getattr(token, "content", token))
                specials[int(token_id)] = (content, bool(getattr(token, "special", True)))
        for token_id in list(getattr(self.tokenizer, "all_special_ids", None) or []):
            known = specials.get(int(token_id))
            content = (
                known[0]
                if known is not None
                else str(self.tokenizer.convert_ids_to_tokens([int(token_id)])[0])
            )
            specials[int(token_id)] = (content, True)
        return specials

    def architecture(self) -> dict[str, Any]:
        return self.arch.to_dict()

    def render(self, request: _PromptRequest) -> tuple[str, bool]:
        tok = self.tokenizer
        has_template = bool(getattr(tok, "has_chat_template", False)) or bool(
            getattr(tok, "chat_template", None)
        )
        if request.use_chat_template and has_template:
            for kwargs in ({"enable_thinking": request.enable_thinking}, {}):
                try:
                    rendered = tok.apply_chat_template(
                        request.chat_messages(),
                        add_generation_prompt=True,
                        tokenize=False,
                        **kwargs,
                    )
                except TypeError:
                    continue
                if isinstance(rendered, str) and rendered:
                    return rendered, True
        if request.system_prompt:
            return f"{request.system_prompt}\n\n{request.prompt}", False
        return request.prompt, False

    def encode(self, text: str) -> tuple[list[int], bool]:
        # Same special-token rule as ``mlx_lm.generate.stream_generate``.
        bos = getattr(self.tokenizer, "bos_token", None)
        add_special = bos is None or not text.startswith(str(bos))
        ids = [int(t) for t in self.tokenizer.encode(text, add_special_tokens=add_special)]
        return ids, add_special

    def encode_fragment(self, text: str) -> list[int]:
        return [int(t) for t in self.tokenizer.encode(text, add_special_tokens=False)]

    def token_text(self, token_id: int) -> str:
        if token_id in self._special_ids:
            return self._special_ids[token_id][0]
        return str(self.tokenizer.decode([int(token_id)]))

    def decode(self, token_ids: Sequence[int]) -> str:
        return str(self.tokenizer.decode([int(t) for t in token_ids]))

    def _piece_bytes(self, piece: str, token_id: int) -> bytes | None:
        detok = getattr(self.tokenizer, "_detokenizer", None)
        kind = type(detok).__name__ if detok is not None else ""
        if "BPE" in kind:
            try:
                return bytes(_UNICODE_TO_BYTE[ch] for ch in piece)
            except KeyError:
                pass
        if "SPM" in kind:
            if piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
                with contextlib.suppress(ValueError):
                    return bytes([int(piece[3:5], 16)])
            return piece.replace("▁", " ").encode("utf-8")
        text = str(self.tokenizer.decode([token_id]))
        return None if "�" in text else text.encode("utf-8")

    def token_records(self, token_ids: Sequence[int]) -> list[TokenRecord]:
        ids = [int(t) for t in token_ids]
        convert = getattr(self.tokenizer, "convert_ids_to_tokens", None)
        pieces = [str(p) for p in convert(ids)] if callable(convert) else [""] * len(ids)
        records: list[TokenRecord] = []
        for index, (token_id, piece) in enumerate(zip(ids, pieces, strict=True)):
            special = token_id in self._special_ids
            if special:
                content = self._special_ids[token_id][0]
                records.append(
                    TokenRecord(index, token_id, content, content.encode("utf-8"), True)
                )
                continue
            records.append(
                TokenRecord(index, token_id, piece, self._piece_bytes(piece, token_id), False)
            )
        return records

    def tokenizer_info(self) -> dict[str, Any]:
        tok = self.tokenizer
        hf = getattr(tok, "_tokenizer", tok)
        detok = getattr(tok, "_detokenizer", None)
        eos = sorted(int(t) for t in (getattr(tok, "eos_token_ids", None) or []))
        return {
            "class": type(hf).__name__,
            "wrapper": type(tok).__name__,
            "detokenizer": type(detok).__name__ if detok is not None else None,
            "vocab_size": len(tok),
            "bos_token": getattr(tok, "bos_token", None),
            "eos_token_ids": eos,
            "special_token_count": len(self._special_ids),
            "source": "mlx_lm.load tokenizer (same object the MLX worker generates with)",
        }

    def embedding_norms(self, token_ids: Sequence[int]) -> npt.NDArray[np.float64]:
        mx = self._mx
        rows = self.arch.inner.embed_tokens(mx.array([int(t) for t in token_ids]))
        norms = mx.linalg.norm(rows.astype(mx.float32), axis=-1)
        mx.eval(norms)
        return np.asarray(norms, dtype=np.float64)

    # Forward / lens ---------------------------------------------------------

    def forward(
        self,
        token_ids: Sequence[int],
        *,
        capture_layers: Sequence[int] = (),
        capture_embeddings: bool = False,
        steering: Mapping[int, SteeringSpec] | None = None,
    ) -> ForwardResult:
        mx = self._mx
        tokens = mx.array([[int(t) for t in token_ids]])
        if not capture_layers and not capture_embeddings and not steering:
            logits = self.model(tokens)
            mx.eval(logits)
            return ForwardResult(logits=logits, captured={})
        with residual_hooks(
            self.arch,
            capture_layers=capture_layers,
            capture_embeddings=capture_embeddings,
            steering=steering,
        ) as session:
            logits = self.model(tokens)
            arrays = [logits, *session.captured.values()]
            if session.embeddings is not None:
                arrays.append(session.embeddings)
            mx.eval(*arrays)
        return ForwardResult(
            logits=logits, captured=dict(session.captured), embeddings=session.embeddings
        )

    def lens_logits(self, hidden: Any, positions: Sequence[int], *, full: bool) -> Any:
        mx = self._mx
        idx = mx.array([int(p) for p in positions])
        if full:
            projected = self.arch.project(hidden)[0]
            return projected[idx].astype(mx.float32)
        return self.arch.project(hidden[0][idx]).astype(mx.float32)

    def select_logits(self, logits: Any, positions: Sequence[int]) -> Any:
        mx = self._mx
        idx = mx.array([int(p) for p in positions])
        return logits[0][idx].astype(mx.float32)

    def log_softmax(self, logits: Any) -> Any:
        mx = self._mx
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def distribution_stats(
        self, logits: Any, *, top_k: int, target_id: int | None, reference_logp: Any = None
    ) -> DistributionStats:
        mx = self._mx
        x = logits.astype(mx.float32)
        lse = mx.logsumexp(x, axis=-1, keepdims=True)
        logp = x - lse
        entropy = -mx.sum(mx.exp(logp) * logp, axis=-1)
        k = min(int(top_k), int(x.shape[-1]))
        part = mx.argpartition(-x, kth=k - 1, axis=-1)[:, :k]
        part_vals = mx.take_along_axis(x, part, axis=-1)
        order = mx.argsort(-part_vals, axis=-1)
        top_ids = mx.take_along_axis(part, order, axis=-1)
        top_logits = mx.take_along_axis(part_vals, order, axis=-1)
        top_probs = mx.exp(top_logits - lse)
        outputs: list[Any] = [top_ids, top_logits, top_probs, entropy]
        t_logit = t_prob = t_rank = kl = None
        if target_id is not None:
            t_logit = x[:, int(target_id)]
            t_prob = mx.exp(t_logit - lse[:, 0])
            t_rank = mx.sum(x > t_logit[:, None], axis=-1) + 1
            outputs.extend([t_logit, t_prob, t_rank])
        if reference_logp is not None:
            kl = mx.sum(mx.exp(reference_logp) * (reference_logp - logp), axis=-1)
            outputs.append(kl)
        mx.eval(*outputs)
        return DistributionStats(
            top_ids=np.asarray(top_ids, dtype=np.int64),
            top_logits=np.asarray(top_logits, dtype=np.float64),
            top_probs=np.asarray(top_probs, dtype=np.float64),
            entropy=np.asarray(entropy, dtype=np.float64),
            target_logit=None if t_logit is None else np.asarray(t_logit, dtype=np.float64),
            target_prob=None if t_prob is None else np.asarray(t_prob, dtype=np.float64),
            target_rank=None if t_rank is None else np.asarray(t_rank, dtype=np.int64),
            kl_to_reference=None if kl is None else np.asarray(kl, dtype=np.float64),
        )

    def max_abs_diff(self, a: Any, b: Any) -> float:
        mx = self._mx
        value = mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)))
        return float(value.item())

    def arrays_equal(self, a: Any, b: Any) -> bool:
        return bool(self._mx.array_equal(a, b).item())

    def residual_summary(
        self, hidden: Any, mode: Literal["last", "mean"]
    ) -> npt.NDArray[np.float64]:
        mx = self._mx
        row = hidden[0, -1, :] if mode == "last" else mx.mean(hidden[0].astype(mx.float32), axis=0)
        row = row.astype(mx.float32)
        mx.eval(row)
        return np.asarray(row, dtype=np.float64)

    def mean_residual_norm(self, hidden: Any) -> float:
        mx = self._mx
        value = mx.mean(mx.linalg.norm(hidden[0].astype(mx.float32), axis=-1))
        return float(value.item())

    def last_logits(self, logits: Any) -> npt.NDArray[np.float64]:
        mx = self._mx
        row = logits[0, -1, :].astype(mx.float32)
        mx.eval(row)
        return np.asarray(row, dtype=np.float64)

    def generate(
        self,
        token_ids: Sequence[int],
        *,
        max_new_tokens: int,
        steering: Mapping[int, SteeringSpec] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[int]:
        if max_new_tokens <= 0:
            return []
        mx = self._mx
        generate_mod: Any = importlib.import_module("mlx_lm.generate")
        eos = {int(t) for t in (getattr(self.tokenizer, "eos_token_ids", None) or [])}
        emitted: list[int] = []

        def _greedy(logprobs: Any) -> Any:
            return mx.argmax(logprobs, axis=-1)

        context = (
            residual_hooks(self.arch, steering=steering)
            if steering
            else contextlib.nullcontext()
        )
        with context:
            generator = generate_mod.generate_step(
                mx.array([int(t) for t in token_ids], dtype=mx.uint32),
                self.model,
                max_tokens=max_new_tokens,
                sampler=_greedy,
            )
            try:
                for token, _logprobs in generator:
                    token_id = int(token)
                    emitted.append(token_id)
                    if token_id in eos:
                        break
                    if cancel_event is not None and cancel_event.is_set():
                        raise WhiteboxCancelled("steering generation cancelled")
            finally:
                close = getattr(generator, "close", None)
                if callable(close):
                    close()
        return emitted

    # Saliency ---------------------------------------------------------------

    @contextlib.contextmanager
    def _embedding_input(self) -> Iterator[Callable[[Any, Any], Any]]:
        """Yield ``forward(tokens, embeddings)`` that feeds embeddings into block 0."""

        if self.arch.supports_input_embeddings:
            yield lambda tokens, emb: self.model(tokens, input_embeddings=emb)
            return
        inner = self.arch.inner
        original = inner["embed_tokens"]
        holder: dict[str, Any] = {}

        class _EmbeddingOverride:
            def __getattr__(self, name: str) -> Any:
                return getattr(original, name)

            def __call__(self, _ids: Any) -> Any:
                return holder["emb"]

        dict.__setitem__(inner, "embed_tokens", _EmbeddingOverride())

        def _forward(tokens: Any, emb: Any) -> Any:
            holder["emb"] = emb
            return self.model(tokens)

        try:
            yield _forward
        finally:
            dict.__setitem__(inner, "embed_tokens", original)

    def saliency(
        self,
        token_ids: Sequence[int],
        *,
        target_id: int,
        foil_id: int | None,
        objective: Literal["logit", "logprob"],
    ) -> SaliencyComputation:
        mx = self._mx
        tokens = mx.array([[int(t) for t in token_ids]])
        emb = self.arch.inner.embed_tokens(tokens)
        mx.eval(emb)
        model = self.model
        was_training = bool(getattr(model, "training", False))
        meta: dict[str, Any] = {
            "wrt": "input embeddings (output of the embedding table, before any model scaling)",
            "dtype": str(emb.dtype).replace("mlx.core.", ""),
            "quantized_embedding_table": self.arch.quantization is not None,
            "input_path": "input_embeddings argument"
            if self.arch.supports_input_embeddings
            else "embedding-module override",
            "linear_attention_path": "n/a",
            "attention_path": "native_fused",
        }
        if self.arch.quantization is not None:
            meta["quantization_disclosure"] = (
                f"The {self.arch.quantization['bits']}-bit embedding table is not "
                "differentiable; the gradient is taken w.r.t. its dequantized "
                f"{meta['dtype']} output rows, which are the exact inputs block 0 receives."
            )
        if "linear_attention" in self.arch.layer_kinds:
            meta["linear_attention_path"] = (
                "differentiable ops path (the fused Gated DeltaNet Metal kernel has no VJP; "
                "the module training flag is set only during the backward pass, no weights "
                "are updated)"
            )

        with self._embedding_input() as forward:

            def _objective(e: Any) -> Any:
                out = forward(tokens, e)
                last = out[0, -1, :].astype(mx.float32)
                if objective == "logprob":
                    last = last - mx.logsumexp(last, axis=-1)
                value = last[int(target_id)]
                if foil_id is not None:
                    value = value - last[int(foil_id)]
                return value

            value_and_grad = mx.value_and_grad(_objective)
            original_sdpa = mx.fast.scaled_dot_product_attention
            try:
                model.train(True)
                try:
                    value, grad = value_and_grad(emb)
                    mx.eval(value, grad)
                except (RuntimeError, ValueError) as exc:
                    if not _is_missing_vjp(exc):
                        raise
                    mx.fast.scaled_dot_product_attention = _reference_sdpa(original_sdpa)
                    meta["attention_path"] = (
                        "reference_unfused (the fused attention kernel chosen for this short "
                        f"sequence has no VJP: {exc}); float32 softmax, numerically equivalent "
                        "within bf16 rounding"
                    )
                    try:
                        value, grad = value_and_grad(emb)
                        mx.eval(value, grad)
                    except (RuntimeError, ValueError) as inner_exc:
                        raise GradientUnsupportedError(
                            f"no differentiable path through this checkpoint: {inner_exc}"
                        ) from inner_exc
            finally:
                mx.fast.scaled_dot_product_attention = original_sdpa
                model.train(was_training)
        grad_np = np.asarray(grad[0].astype(mx.float32), dtype=np.float64)
        emb_np = np.asarray(emb[0].astype(mx.float32), dtype=np.float64)
        return SaliencyComputation(
            objective_value=float(value.item()),
            gradient=grad_np,
            embeddings=emb_np,
            gradient_meta=meta,
        )

    def memory(self) -> dict[str, Any] | None:
        mx = self._mx
        return {
            "active_bytes": int(mx.get_active_memory()),
            "peak_bytes": int(mx.get_peak_memory()),
            "cache_bytes": int(mx.get_cache_memory()),
        }

    def release(self) -> None:
        clear = getattr(self._mx, "clear_cache", None)
        if callable(clear):
            clear()


# MARK: - Synthetic numpy engine (fake worker backend, offline tests)


SYNTHETIC_MODEL_ID: Final = "pip/synthetic-whitebox-toy@p3.2"
_SYNTH_SPECIALS: Final[tuple[str, ...]] = ("<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>")


@dataclass
class SyntheticWhiteboxModel:
    """Tiny deterministic residual model over a byte vocabulary (no real weights).

    ``h_{l+1} = h_l + tanh(C h_l W_l)`` with ``C`` the causal running-mean
    mixer, final RMSNorm, tied unembedding. Gradients are analytic (exact
    backprop through the toy graph) so saliency can be cross-checked by finite
    differences in tests.
    """

    num_layers: int = 4
    hidden_size: int = 16
    seed: int = 20_241_216
    eps: float = 1e-6
    embedding: npt.NDArray[np.float64] = field(init=False, repr=False)
    weights: list[npt.NDArray[np.float64]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        vocab = 256 + len(_SYNTH_SPECIALS)
        self.embedding = rng.normal(0.0, 0.6, (vocab, self.hidden_size))
        self.weights = [
            rng.normal(0.0, 0.9 / math.sqrt(self.hidden_size), (self.hidden_size, self.hidden_size))
            for _ in range(self.num_layers)
        ]

    @property
    def vocab_size(self) -> int:
        return int(self.embedding.shape[0])

    @property
    def eos_id(self) -> int:
        return 256 + _SYNTH_SPECIALS.index("<|eos|>")

    @staticmethod
    def _causal_mixer(n: int) -> npt.NDArray[np.float64]:
        mixer = np.tril(np.ones((n, n)))
        return mixer / mixer.sum(axis=1, keepdims=True)

    def _rms(self, h: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return h / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + self.eps)

    def forward_embeddings(
        self,
        emb: npt.NDArray[np.float64],
        steering: Mapping[int, SteeringSpec] | None = None,
    ) -> tuple[list[_F64], list[_F64], _F64]:
        """Return (residuals h_0..h_L, pre-activations Z_l, logits)."""

        n = emb.shape[0]
        mixer = self._causal_mixer(n)
        h = np.asarray(emb, dtype=np.float64)
        residuals = [h]
        pre: list[npt.NDArray[np.float64]] = []
        for layer, weight in enumerate(self.weights):
            z = mixer @ h @ weight
            pre.append(z)
            h = h + np.tanh(z)
            spec = (steering or {}).get(layer)
            if spec is not None:
                delta = float(spec.alpha) * np.asarray(spec.vector, dtype=np.float64)
                if spec.last_only:
                    h = h.copy()
                    h[-1] = h[-1] + delta
                else:
                    h = h + delta
            residuals.append(h)
        logits = self.project(h)
        return residuals, pre, logits

    def project(self, h: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.asarray(self._rms(h) @ self.embedding.T, dtype=np.float64)

    def objective_and_grad(
        self,
        emb: npt.NDArray[np.float64],
        *,
        target_id: int,
        foil_id: int | None,
        objective: Literal["logit", "logprob"],
    ) -> tuple[float, npt.NDArray[np.float64]]:
        residuals, pre, logits = self.forward_embeddings(emb)
        last = logits[-1]
        logp = _np_log_softmax(last[None])[0]
        expected_row = np.exp(logp) @ self.embedding  # d logsumexp / d normed
        u = self.embedding[target_id].copy()
        if objective == "logprob":
            u = u - expected_row
            value = float(logp[target_id])
        else:
            value = float(last[target_id])
        if foil_id is not None:
            if objective == "logprob":
                value -= float(logp[foil_id])
                u = u - (self.embedding[foil_id] - expected_row)
            else:
                value -= float(last[foil_id])
                u = u - self.embedding[foil_id]
        h_last = residuals[-1][-1]
        d = h_last.shape[0]
        r = math.sqrt(float(np.mean(h_last * h_last)) + self.eps)
        grad_h = np.zeros_like(residuals[-1])
        grad_h[-1] = u / r - h_last * float(h_last @ u) / (d * r**3)
        mixer = self._causal_mixer(emb.shape[0])
        for layer in range(self.num_layers - 1, -1, -1):
            z = pre[layer]
            local = grad_h * (1.0 - np.tanh(z) ** 2)
            grad_h = grad_h + mixer.T @ local @ self.weights[layer].T
        return value, grad_h


class SyntheticWhiteboxEngine:
    """Numpy engine over :class:`SyntheticWhiteboxModel` (labelled synthetic, never live)."""

    backend = "fake"
    provenance = PROVENANCE_REFERENCE
    evidence = EVIDENCE_SYNTHETIC

    def __init__(self, model: SyntheticWhiteboxModel | None = None) -> None:
        self.model = model or SyntheticWhiteboxModel()
        self.num_layers = self.model.num_layers
        self.hidden_size = self.model.hidden_size

    def architecture(self) -> dict[str, Any]:
        return {
            "model_type": "synthetic_toy",
            "family": "Synthetic numpy residual toy (causal running-mean mixer, tied head)",
            "support_level": "synthetic_fixture",
            "num_layers": self.model.num_layers,
            "hidden_size": self.model.hidden_size,
            "vocab_size": self.model.vocab_size,
            "tied_embeddings": True,
            "final_norm": "RMSNorm",
            "final_logit_softcap": None,
            "embedding_scale": None,
            "layer_kinds": ["block"] * self.model.num_layers,
            "layer_kind_counts": {"block": self.model.num_layers},
            "quantization": None,
            "notes": [
                "Synthetic fixture: deterministic random weights, byte-level vocabulary. "
                "Results exercise the white-box contract only and are never evidence about "
                "a real model."
            ],
        }

    def render(self, request: _PromptRequest) -> tuple[str, bool]:
        if request.use_chat_template:
            system = f"{request.system_prompt}\n" if request.system_prompt else ""
            return f"<|user|>{system}{request.prompt}<|assistant|>", True
        if request.system_prompt:
            return f"{request.system_prompt}\n\n{request.prompt}", False
        return request.prompt, False

    def _tokenize(self, text: str) -> list[int]:
        ids: list[int] = []
        cursor = 0
        while cursor < len(text):
            for offset, special in enumerate(_SYNTH_SPECIALS):
                if text.startswith(special, cursor):
                    ids.append(256 + offset)
                    cursor += len(special)
                    break
            else:
                ids.extend(text[cursor].encode("utf-8"))
                cursor += 1
        return ids

    def encode(self, text: str) -> tuple[list[int], bool]:
        return self._tokenize(text), False

    def encode_fragment(self, text: str) -> list[int]:
        return self._tokenize(text)

    def token_text(self, token_id: int) -> str:
        if token_id >= 256:
            return _SYNTH_SPECIALS[token_id - 256]
        return bytes([token_id]).decode("utf-8", errors="replace")

    def decode(self, token_ids: Sequence[int]) -> str:
        out = bytearray()
        text_parts: list[str] = []
        for token in token_ids:
            if token >= 256:
                text_parts.append(out.decode("utf-8", errors="replace"))
                out.clear()
                text_parts.append(_SYNTH_SPECIALS[token - 256])
            else:
                out.append(int(token))
        text_parts.append(out.decode("utf-8", errors="replace"))
        return "".join(text_parts)

    def token_records(self, token_ids: Sequence[int]) -> list[TokenRecord]:
        records: list[TokenRecord] = []
        for index, token_id in enumerate(token_ids):
            if token_id >= 256:
                content = _SYNTH_SPECIALS[token_id - 256]
                records.append(
                    TokenRecord(index, int(token_id), content, content.encode("utf-8"), True)
                )
            else:
                raw = bytes([int(token_id)])
                piece = raw.decode("latin-1") if 32 <= token_id < 127 else f"<0x{token_id:02X}>"
                records.append(TokenRecord(index, int(token_id), piece, raw, False))
        return records

    def tokenizer_info(self) -> dict[str, Any]:
        return {
            "class": "SyntheticByteTokenizer",
            "wrapper": None,
            "detokenizer": "bytes",
            "vocab_size": self.model.vocab_size,
            "bos_token": None,
            "eos_token_ids": [self.model.eos_id],
            "special_token_count": len(_SYNTH_SPECIALS),
            "source": "synthetic fixture byte tokenizer",
        }

    def embedding_norms(self, token_ids: Sequence[int]) -> npt.NDArray[np.float64]:
        rows = self.model.embedding[[int(t) for t in token_ids]]
        return np.asarray(np.linalg.norm(rows, axis=-1), dtype=np.float64)

    def _embed(self, token_ids: Sequence[int]) -> npt.NDArray[np.float64]:
        return np.asarray(self.model.embedding[[int(t) for t in token_ids]], dtype=np.float64)

    def forward(
        self,
        token_ids: Sequence[int],
        *,
        capture_layers: Sequence[int] = (),
        capture_embeddings: bool = False,
        steering: Mapping[int, SteeringSpec] | None = None,
    ) -> ForwardResult:
        residuals, _pre, logits = self.model.forward_embeddings(self._embed(token_ids), steering)
        captured = {int(layer): residuals[int(layer) + 1][None] for layer in capture_layers}
        return ForwardResult(
            logits=logits[None],
            captured=captured,
            embeddings=residuals[0][None] if capture_embeddings else None,
        )

    def lens_logits(self, hidden: Any, positions: Sequence[int], *, full: bool) -> Any:
        rows = np.asarray(hidden, dtype=np.float64)[0][list(positions)]
        return self.model.project(rows)

    def select_logits(self, logits: Any, positions: Sequence[int]) -> Any:
        return np.asarray(logits, dtype=np.float64)[0][list(positions)]

    def log_softmax(self, logits: Any) -> Any:
        return _np_log_softmax(np.asarray(logits, dtype=np.float64))

    def distribution_stats(
        self, logits: Any, *, top_k: int, target_id: int | None, reference_logp: Any = None
    ) -> DistributionStats:
        return np_distribution_stats(
            np.asarray(logits, dtype=np.float64),
            top_k=top_k,
            target_id=target_id,
            reference_logp=reference_logp,
        )

    def max_abs_diff(self, a: Any, b: Any) -> float:
        return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))

    def arrays_equal(self, a: Any, b: Any) -> bool:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))

    def residual_summary(
        self, hidden: Any, mode: Literal["last", "mean"]
    ) -> npt.NDArray[np.float64]:
        rows = np.asarray(hidden, dtype=np.float64)[0]
        summary = rows[-1] if mode == "last" else rows.mean(axis=0)
        return np.array(summary, dtype=np.float64)

    def mean_residual_norm(self, hidden: Any) -> float:
        rows = np.asarray(hidden, dtype=np.float64)[0]
        return float(np.mean(np.linalg.norm(rows, axis=-1)))

    def last_logits(self, logits: Any) -> npt.NDArray[np.float64]:
        return np.array(np.asarray(logits, dtype=np.float64)[0, -1], dtype=np.float64)

    def generate(
        self,
        token_ids: Sequence[int],
        *,
        max_new_tokens: int,
        steering: Mapping[int, SteeringSpec] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[int]:
        history = [int(t) for t in token_ids]
        emitted: list[int] = []
        for _ in range(max_new_tokens):
            if cancel_event is not None and cancel_event.is_set():
                raise WhiteboxCancelled("steering generation cancelled")
            _res, _pre, logits = self.model.forward_embeddings(self._embed(history), steering)
            token = int(np.argmax(logits[-1]))
            emitted.append(token)
            history.append(token)
            if token == self.model.eos_id:
                break
        return emitted

    def saliency(
        self,
        token_ids: Sequence[int],
        *,
        target_id: int,
        foil_id: int | None,
        objective: Literal["logit", "logprob"],
    ) -> SaliencyComputation:
        emb = self._embed(token_ids)
        value, grad = self.model.objective_and_grad(
            emb, target_id=target_id, foil_id=foil_id, objective=objective
        )
        return SaliencyComputation(
            objective_value=value,
            gradient=grad,
            embeddings=emb,
            gradient_meta={
                "wrt": "synthetic input embeddings",
                "dtype": "float64",
                "quantized_embedding_table": False,
                "input_path": "analytic numpy backprop",
                "linear_attention_path": "n/a",
                "attention_path": "n/a (causal running-mean mixer)",
            },
        )

    def memory(self) -> dict[str, Any] | None:
        return None

    def release(self) -> None:
        return None


# MARK: - Operations (shared by both engines)


def _check_cancel(cancel_event: threading.Event | None, phase: str) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise WhiteboxCancelled(f"internals probe cancelled {phase}")


def _resolve_token(
    engine: WhiteboxEngine,
    *,
    text: str | None,
    token_id: int | None,
    role: str,
    vocab_limit: int,
) -> tuple[int, str, list[str]] | None:
    notes: list[str] = []
    if token_id is not None:
        if token_id >= vocab_limit:
            raise WhiteboxRequestError(
                f"{role}_token_id {token_id} is outside the logits axis (size {vocab_limit})"
            )
        return token_id, engine.token_text(token_id), notes
    if text is None:
        return None
    ids = engine.encode_fragment(text)
    if not ids:
        raise WhiteboxRequestError(f"{role}_token {text!r} encodes to zero tokens")
    if len(ids) > 1:
        notes.append(
            f"{role} text {text!r} encodes to {len(ids)} tokens; using the first token "
            f"{engine.token_text(ids[0])!r} (id {ids[0]})."
        )
    if ids[0] >= vocab_limit:
        raise WhiteboxRequestError(f"{role} token id {ids[0]} is outside the logits axis")
    return ids[0], engine.token_text(ids[0]), notes


def _check_length(token_count: int, cap: int, *, what: str, hard_cap: int) -> None:
    if token_count > cap:
        raise SequenceTooLongError(
            f"{what} has {token_count} tokens, above the cap of {cap} tokens "
            f"(hard maximum {hard_cap}). Shorten the prompt or raise the cap up to the maximum.",
            details={"token_count": token_count, "max_tokens": cap, "hard_cap": hard_cap},
        )


def _envelope(
    engine: WhiteboxEngine,
    operation: str,
    *,
    model_id: str,
    prompt_text: str,
    template_applied: bool,
    token_ids: Sequence[int],
    started: float,
    adapter_path: str | None,
    adapter_scale: float | None,
    disclosures: Sequence[str],
) -> dict[str, Any]:
    finished = time.perf_counter()
    return {
        "api_version": MLX_WHITEBOX_API_VERSION,
        "operation": operation,
        "provenance": engine.provenance,
        "backend": engine.backend,
        "evidence": engine.evidence,
        "model_id": model_id,
        "adapter_path": adapter_path,
        "adapter_scale": adapter_scale,
        "architecture": engine.architecture(),
        "prompt": {
            "text": prompt_text,
            "chat_template_applied": template_applied,
            "token_count": len(token_ids),
            "token_ids": [int(t) for t in token_ids],
        },
        "timing": {"total_ms": round((finished - started) * 1000.0, 3)},
        "memory": engine.memory(),
        "disclosures": [*disclosures, CROSS_MODEL_DISCLOSURE],
    }


def _top_list(
    engine: WhiteboxEngine, stats: DistributionStats, row: int
) -> list[dict[str, Any]]:
    return [
        {
            "id": int(token_id),
            "text": engine.token_text(int(token_id)),
            "logit": _round(float(stats.top_logits[row, rank])),
            "prob": _round(float(stats.top_probs[row, rank]), 8),
        }
        for rank, token_id in enumerate(stats.top_ids[row])
    ]


def _render_and_encode(
    engine: WhiteboxEngine, request: _PromptRequest, *, cap: int, hard_cap: int, what: str
) -> tuple[str, bool, list[int], bool]:
    text, template_applied = engine.render(request)
    ids, add_special = engine.encode(text)
    if not ids:
        raise WhiteboxRequestError("the rendered prompt encodes to zero tokens")
    _check_length(len(ids), cap, what=what, hard_cap=hard_cap)
    return text, template_applied, ids, add_special


def run_tokenize(
    engine: WhiteboxEngine,
    request: TokenizeRequest,
    *,
    model_id: str,
    cancel_event: threading.Event | None = None,
    adapter_path: str | None = None,
    adapter_scale: float | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    text, template_applied, ids, add_special = _render_and_encode(
        engine,
        request,
        cap=MAX_INTERNALS_PROMPT_TOKENS,
        hard_cap=MAX_INTERNALS_PROMPT_TOKENS,
        what="rendered prompt",
    )
    _check_cancel(cancel_event, "before tokenizer inspection")
    records = engine.token_records(ids)
    aligned, bytes_exact = align_token_spans(text, records)
    norms: npt.NDArray[np.float64] | None = None
    if request.include_embedding_norms:
        norms = engine.embedding_norms(ids)
        for record, norm in zip(records, norms, strict=True):
            record.embedding_l2_norm = _round(float(norm))
    decoded = engine.decode(ids)
    disclosures = [
        "Token ids come from the exact tokenizer object the MLX worker generates with, "
        "encoded with mlx_lm's own special-token rule "
        f"(add_special_tokens={add_special})."
    ]
    arch = engine.architecture()
    if norms is not None and arch.get("quantization"):
        disclosures.append(
            "Embedding L2 norms are computed on dequantized rows of the "
            f"{arch['quantization']['bits']}-bit embedding table (float32 accumulation)."
        )
    result = _envelope(
        engine,
        "tokenize",
        model_id=model_id,
        prompt_text=text,
        template_applied=template_applied,
        token_ids=ids,
        started=started,
        adapter_path=adapter_path,
        adapter_scale=adapter_scale,
        disclosures=disclosures,
    )
    result.update(
        {
            "tokens": [record.to_dict() for record in records],
            "token_count": len(ids),
            "char_count": len(text),
            "byte_count": len(text.encode("utf-8")),
            "add_special_tokens": add_special,
            "roundtrip_exact": decoded == text,
            "bytes_concat_exact": bytes_exact,
            "span_method": "byte_alignment" if aligned else "unavailable",
            "tokenizer": engine.tokenizer_info(),
            "embedding_norm_stats": None
            if norms is None or not len(norms)
            else {
                "min": _round(float(norms.min())),
                "max": _round(float(norms.max())),
                "mean": _round(float(norms.mean())),
            },
        }
    )
    return result


def _resolve_lens_layers(request: LogitLensRequest, num_layers: int) -> list[int]:
    if request.layers is not None:
        bad = [layer for layer in request.layers if not 0 <= layer < num_layers]
        if bad:
            raise WhiteboxRequestError(
                f"logit-lens layers {bad} are outside 0...{num_layers - 1}",
                details={"num_layers": num_layers},
            )
        chosen = set(request.layers)
    else:
        chosen = set(range(0, num_layers, request.layer_stride))
    chosen.add(num_layers - 1)
    return sorted(chosen)


def run_logit_lens(
    engine: WhiteboxEngine,
    request: LogitLensRequest,
    *,
    model_id: str,
    cancel_event: threading.Event | None = None,
    adapter_path: str | None = None,
    adapter_scale: float | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    text, template_applied, ids, _add = _render_and_encode(
        engine,
        request,
        cap=MAX_INTERNALS_PROMPT_TOKENS,
        hard_cap=MAX_INTERNALS_PROMPT_TOKENS,
        what="rendered prompt",
    )
    layers = _resolve_lens_layers(request, engine.num_layers)
    n = len(ids)
    if request.positions == "last":
        positions = [n - 1]
    else:
        positions = list(range(max(0, n - request.max_positions), n))
    _check_cancel(cancel_event, "before the forward pass")
    forward = engine.forward(
        ids, capture_layers=layers, capture_embeddings=request.include_embeddings
    )
    final_logits = engine.select_logits(forward.logits, positions)
    vocab_limit = int(engine.last_logits(forward.logits).shape[0])  # logits axis size
    disclosures: list[str] = [
        "Baseline logit lens: each residual h_l is projected through the model's own final "
        "norm and LM head. Tuned lens and SAE feature probes are not used."
    ]
    resolved = _resolve_token(
        engine,
        text=request.target_token,
        token_id=request.target_token_id,
        role="target",
        vocab_limit=vocab_limit,
    )
    final_stats = engine.distribution_stats(final_logits, top_k=request.top_k, target_id=None)
    if resolved is None:
        target_id = int(final_stats.top_ids[-1, 0])
        target = {"id": target_id, "text": engine.token_text(target_id), "source": "final_top1"}
    else:
        target_id, target_text, notes = resolved
        disclosures.extend(notes)
        target = {"id": target_id, "text": target_text, "source": "request"}
    final_logp = engine.log_softmax(final_logits)
    full = n <= FULL_PROJECTION_MAX_TOKENS
    entries: list[tuple[str, int, str, Any]] = []
    kinds = list(engine.architecture().get("layer_kinds") or [])
    if request.include_embeddings and forward.embeddings is not None:
        entries.append(("embed", -1, "embedding", forward.embeddings))
    for layer in layers:
        kind = kinds[layer] if layer < len(kinds) else "block"
        entries.append((f"blocks.{layer}.resid_post", layer, kind, forward.captured[layer]))
    rows: list[dict[str, Any]] = []
    first_match: int | None = None
    final_top1 = [int(x) for x in final_stats.top_ids[:, 0]]
    for name, layer, kind, hidden in entries:
        _check_cancel(cancel_event, f"at {name}")
        lens = engine.lens_logits(hidden, positions, full=full)
        stats = engine.distribution_stats(
            lens, top_k=request.top_k, target_id=target_id, reference_logp=final_logp
        )
        position_rows = []
        for row, position in enumerate(positions):
            assert stats.target_logit is not None
            assert stats.target_prob is not None
            assert stats.target_rank is not None
            assert stats.kl_to_reference is not None
            position_rows.append(
                {
                    "position": position,
                    "top": _top_list(engine, stats, row),
                    "entropy_nats": _round(float(stats.entropy[row])),
                    "target_logit": _round(float(stats.target_logit[row])),
                    "target_prob": _round(float(stats.target_prob[row]), 8),
                    "target_rank": int(stats.target_rank[row]),
                    "kl_to_final": _round(max(0.0, float(stats.kl_to_reference[row]))),
                    "top1_matches_final": int(stats.top_ids[row, 0]) == final_top1[row],
                }
            )
        if layer >= 0 and first_match is None and position_rows[-1]["top1_matches_final"]:
            first_match = layer
        if layer >= 0 and not position_rows[-1]["top1_matches_final"]:
            first_match = None
        rows.append({"layer": layer, "name": name, "kind": kind, "positions": position_rows})

    # Final-layer check: lens(h_L) vs the model's real logits at the analysed positions.
    last_layer = engine.num_layers - 1
    hidden_last = forward.captured[last_layer]
    exact_possible = n <= FULL_PROJECTION_MAX_TOKENS or (
        n * vocab_limit <= FULL_PROJECTION_MAX_ELEMENTS
    )
    check_lens = engine.lens_logits(hidden_last, positions, full=exact_possible)
    max_diff = engine.max_abs_diff(check_lens, final_logits)
    check_stats = engine.distribution_stats(check_lens, top_k=1, target_id=None)
    top1_match = [int(x) for x in check_stats.top_ids[:, 0]] == final_top1
    tolerance = FINAL_LAYER_EXACT_TOLERANCE if exact_possible else FINAL_LAYER_SLICE_TOLERANCE
    final_check = {
        "max_abs_diff": _round(max_diff, 8),
        "top1_match": top1_match,
        "tolerance": tolerance,
        "within_tolerance": max_diff <= tolerance,
        "method": "full_sequence_projection" if exact_possible else "position_slice_projection",
        "compared": "lens(h_L) = head(final_norm(h_L)) vs the model's own output logits",
    }
    if request.include_embeddings and engine.architecture().get("tied_embeddings"):
        disclosures.append(
            "The LM head is tied to the embedding table, so the embedding row (layer -1) "
            "mostly predicts its own input token; that is a property of tied weights, not "
            "of the prompt."
        )
    if not full:
        disclosures.append(
            f"Prompt has {n} tokens (> {FULL_PROJECTION_MAX_TOKENS}); intermediate layers are "
            "projected at the analysed positions only, which can differ from a full-sequence "
            "projection by bf16 kernel rounding."
        )
    last_row_entropy = [r["positions"][-1]["entropy_nats"] for r in rows if r["layer"] >= 0]
    result = _envelope(
        engine,
        "logit_lens",
        model_id=model_id,
        prompt_text=text,
        template_applied=template_applied,
        token_ids=ids,
        started=started,
        adapter_path=adapter_path,
        adapter_scale=adapter_scale,
        disclosures=disclosures,
    )
    result.update(
        {
            "positions": positions,
            "position_tokens": [
                {"position": p, "id": int(ids[p]), "text": engine.token_text(int(ids[p]))}
                for p in positions
            ],
            "layers_analyzed": layers,
            "layer_stride": request.layer_stride,
            "top_k": request.top_k,
            "target": target,
            "final": {
                "positions": [
                    {
                        "position": position,
                        "top": _top_list(engine, final_stats, row),
                        "entropy_nats": _round(float(final_stats.entropy[row])),
                    }
                    for row, position in enumerate(positions)
                ]
            },
            "layers": rows,
            "final_layer_check": final_check,
            "convergence": {
                "first_layer_top1_matches_final": first_match,
                "entropy_by_layer_last_position": last_row_entropy,
            },
        }
    )
    return result


def _steering_vectors(
    engine: WhiteboxEngine,
    request: SteerRequest,
    *,
    cancel_event: threading.Event | None,
) -> tuple[dict[int, npt.NDArray[np.float64]], dict[str, Any]]:
    layers = list(request.layers)
    info: dict[str, Any] = {
        "mode": request.vector_mode,
        "normalized": request.normalize,
    }
    vectors: dict[int, npt.NDArray[np.float64]] = {}
    if request.vector_mode == "custom":
        assert request.custom_vector is not None
        if len(request.custom_vector) != engine.hidden_size:
            raise WhiteboxRequestError(
                f"custom_vector has {len(request.custom_vector)} entries but the residual "
                f"stream has hidden_size={engine.hidden_size}",
                details={"hidden_size": engine.hidden_size},
            )
        base = np.asarray(request.custom_vector, dtype=np.float64)
        for layer in layers:
            vectors[layer] = base.copy()
    else:
        sums_pos = {layer: np.zeros(engine.hidden_size) for layer in layers}
        sums_neg = {layer: np.zeros(engine.hidden_size) for layer in layers}
        for group, sums in (
            (request.positive_prompts, sums_pos),
            (request.negative_prompts, sums_neg),
        ):
            for prompt in group:
                _check_cancel(cancel_event, "while building the steering vector")
                ids, _add = engine.encode(prompt)
                _check_length(
                    len(ids),
                    MAX_INTERNALS_PROMPT_TOKENS,
                    what="contrast prompt",
                    hard_cap=MAX_INTERNALS_PROMPT_TOKENS,
                )
                result = engine.forward(ids, capture_layers=layers)
                for layer in layers:
                    sums[layer] += engine.residual_summary(
                        result.captured[layer], request.contrast_position
                    )
        for layer in layers:
            vectors[layer] = sums_pos[layer] / len(request.positive_prompts) - sums_neg[
                layer
            ] / len(request.negative_prompts)
        info.update(
            {
                "positive_count": len(request.positive_prompts),
                "negative_count": len(request.negative_prompts),
                "contrast_position": request.contrast_position,
                "formula": "v_l = mean(h_l(positive)) - mean(h_l(negative))",
                "contrast_tokenization": "raw text (no chat template), mlx_lm special-token rule",
            }
        )
    raw_norms = {str(layer): _round(float(np.linalg.norm(vec))) for layer, vec in vectors.items()}
    if request.normalize:
        for layer, vec in vectors.items():
            norm = float(np.linalg.norm(vec))
            if norm <= 0.0 or not math.isfinite(norm):
                raise WhiteboxRequestError(
                    f"steering vector at layer {layer} has zero norm; cannot normalize"
                )
            vectors[layer] = vec / norm
    info["raw_norms"] = raw_norms
    info["applied_norms"] = {
        str(layer): _round(float(np.linalg.norm(vec))) for layer, vec in vectors.items()
    }
    return vectors, info


def _token_shift_rows(
    engine: WhiteboxEngine,
    targets: Sequence[str],
    baseline: npt.NDArray[np.float64],
    steered: npt.NDArray[np.float64],
) -> tuple[list[dict[str, Any]], list[str]]:
    base_logp = _np_log_softmax(baseline[None])[0]
    steer_logp = _np_log_softmax(steered[None])[0]
    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    for text in targets:
        resolved = _resolve_token(
            engine, text=text, token_id=None, role="target", vocab_limit=baseline.shape[0]
        )
        assert resolved is not None
        token_id, token_text, extra = resolved
        notes.extend(extra)
        rows.append(
            {
                "text": text,
                "id": token_id,
                "token_text": token_text,
                "baseline_logit": _round(float(baseline[token_id])),
                "steered_logit": _round(float(steered[token_id])),
                "delta": _round(float(steered[token_id] - baseline[token_id])),
                "baseline_prob": _round(float(np.exp(base_logp[token_id])), 8),
                "steered_prob": _round(float(np.exp(steer_logp[token_id])), 8),
            }
        )
    return rows, notes


def run_steering(
    engine: WhiteboxEngine,
    request: SteerRequest,
    *,
    model_id: str,
    cancel_event: threading.Event | None = None,
    adapter_path: str | None = None,
    adapter_scale: float | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    bad = [layer for layer in request.layers if layer >= engine.num_layers]
    if bad:
        raise WhiteboxRequestError(
            f"steering layers {bad} are outside 0...{engine.num_layers - 1}",
            details={"num_layers": engine.num_layers},
        )
    text, template_applied, ids, _add = _render_and_encode(
        engine,
        request,
        cap=MAX_INTERNALS_PROMPT_TOKENS,
        hard_cap=MAX_INTERNALS_PROMPT_TOKENS,
        what="rendered prompt",
    )
    vectors, vector_info = _steering_vectors(engine, request, cancel_event=cancel_event)
    last_only = request.inject_positions == "last"
    steering = {
        layer: SteeringSpec(vector=vec.astype(np.float32), alpha=request.alpha, last_only=last_only)
        for layer, vec in vectors.items()
    }
    zero_steering = {
        layer: SteeringSpec(vector=vec.astype(np.float32), alpha=0.0, last_only=last_only)
        for layer, vec in vectors.items()
    }
    _check_cancel(cancel_event, "before the baseline pass")
    baseline = engine.forward(ids)  # unhooked baseline
    reference = engine.forward(ids, capture_layers=list(request.layers))
    residual_norms = {
        str(layer): _round(engine.mean_residual_norm(reference.captured[layer]))
        for layer in request.layers
    }
    _check_cancel(cancel_event, "before the steered pass")
    steered = engine.forward(ids, steering=steering)
    zero = engine.forward(ids, steering=zero_steering)
    parity = {
        "checked": True,
        "bit_exact": engine.arrays_equal(zero.logits, baseline.logits),
        "max_abs_diff": _round(engine.max_abs_diff(zero.logits, baseline.logits), 8),
        "compared": "alpha=0 injection through the same hooks vs the unhooked baseline forward",
    }
    base_last = engine.last_logits(baseline.logits)
    steer_last = engine.last_logits(steered.logits)
    base_stats = np_distribution_stats(base_last[None], top_k=request.top_k, target_id=None)
    steer_stats = np_distribution_stats(
        steer_last[None],
        top_k=request.top_k,
        target_id=None,
        reference_logp=_np_log_softmax(base_last[None]),
    )
    assert steer_stats.kl_to_reference is not None
    target_rows, target_notes = _token_shift_rows(
        engine, request.target_tokens, base_last, steer_last
    )
    _check_cancel(cancel_event, "before generation")
    base_tokens = engine.generate(
        ids, max_new_tokens=request.max_new_tokens, cancel_event=cancel_event
    )
    steer_tokens = engine.generate(
        ids,
        max_new_tokens=request.max_new_tokens,
        steering=steering,
        cancel_event=cancel_event,
    )
    divergence: int | None = None
    for index, (a, b) in enumerate(zip(base_tokens, steer_tokens, strict=False)):
        if a != b:
            divergence = index
            break
    if divergence is None and len(base_tokens) != len(steer_tokens):
        divergence = min(len(base_tokens), len(steer_tokens))
    disclosures = [
        "Steering adds alpha * v to the residual stream output of each selected block "
        f"({'every position' if not last_only else 'the final position of each forward call'}); "
        "base weights are never modified and hooks are removed after every pass.",
        "Continuations use greedy decoding so baseline and steered runs are directly comparable.",
        *target_notes,
    ]
    vector_info["residual_norm_reference"] = residual_norms
    result = _envelope(
        engine,
        "steer",
        model_id=model_id,
        prompt_text=text,
        template_applied=template_applied,
        token_ids=ids,
        started=started,
        adapter_path=adapter_path,
        adapter_scale=adapter_scale,
        disclosures=disclosures,
    )
    result.update(
        {
            "layers": list(request.layers),
            "alpha": request.alpha,
            "inject_positions": request.inject_positions,
            "vector": vector_info,
            "baseline": {
                "top": _top_list(engine, base_stats, 0),
                "token_ids": base_tokens,
                "text": engine.decode(base_tokens),
            },
            "steered": {
                "top": _top_list(engine, steer_stats, 0),
                "token_ids": steer_tokens,
                "text": engine.decode(steer_tokens),
            },
            "logit_shift": {
                "max_abs_delta": _round(float(np.max(np.abs(steer_last - base_last)))),
                "kl_baseline_to_steered": _round(
                    max(0.0, float(steer_stats.kl_to_reference[0]))
                ),
                "top1_changed": int(base_stats.top_ids[0, 0]) != int(steer_stats.top_ids[0, 0]),
                "targets": target_rows,
            },
            "continuation_diff": {
                "identical": base_tokens == steer_tokens,
                "first_divergence_index": divergence,
                "baseline_tokens": len(base_tokens),
                "steered_tokens": len(steer_tokens),
            },
            "alpha_zero_parity": parity,
            "max_new_tokens": request.max_new_tokens,
            "decoding": "greedy",
        }
    )
    return result


def run_saliency(
    engine: WhiteboxEngine,
    request: SaliencyRequest,
    *,
    model_id: str,
    cancel_event: threading.Event | None = None,
    adapter_path: str | None = None,
    adapter_scale: float | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    text, template_applied, ids, _add = _render_and_encode(
        engine,
        request,
        cap=request.max_seq_len,
        hard_cap=MAX_SALIENCY_TOKENS,
        what="saliency prompt",
    )
    _check_cancel(cancel_event, "before the forward pass")
    native = engine.forward(ids)
    last = engine.last_logits(native.logits)
    vocab_limit = int(last.shape[0])
    stats = np_distribution_stats(last[None], top_k=request.top_k, target_id=None)
    notes: list[str] = []
    resolved = _resolve_token(
        engine,
        text=request.target_token,
        token_id=request.target_token_id,
        role="target",
        vocab_limit=vocab_limit,
    )
    if resolved is None:
        target_id = int(stats.top_ids[0, 0])
        target = {"id": target_id, "text": engine.token_text(target_id), "source": "model_argmax"}
    else:
        target_id, target_text, extra = resolved
        notes.extend(extra)
        target = {"id": target_id, "text": target_text, "source": "request"}
    foil_resolved = _resolve_token(
        engine,
        text=request.foil_token,
        token_id=request.foil_token_id,
        role="foil",
        vocab_limit=vocab_limit,
    )
    foil: dict[str, Any] | None = None
    foil_id: int | None = None
    if foil_resolved is not None:
        foil_id, foil_text, extra = foil_resolved
        notes.extend(extra)
        foil = {"id": foil_id, "text": foil_text}
        if foil_id == target_id:
            raise WhiteboxRequestError("foil token must differ from the target token")
    _check_cancel(cancel_event, "before the backward pass")
    computation = engine.saliency(
        ids, target_id=target_id, foil_id=foil_id, objective=request.objective
    )
    grad = computation.gradient
    emb = computation.embeddings
    grad_l2 = np.linalg.norm(grad, axis=-1)
    grad_x_input = np.sum(grad * emb, axis=-1)
    finite = bool(np.all(np.isfinite(grad)))
    peak = float(grad_l2.max()) if grad_l2.size and finite else 0.0
    records = engine.token_records(ids)
    align_token_spans(text, records)
    tokens = []
    for record, g_norm, gxi in zip(records, grad_l2, grad_x_input, strict=True):
        tokens.append(
            {
                "index": record.index,
                "id": record.token_id,
                "text": record.to_dict()["text"],
                "special": record.special,
                "char_start": record.char_start,
                "char_end": record.char_end,
                "grad_l2": _round(float(g_norm), 8),
                "grad_x_input": _round(float(gxi), 8),
                "normalized": _round(float(g_norm) / peak, 6) if peak > 0 else 0.0,
            }
        )
    base_logp = _np_log_softmax(last[None])[0]
    model_value = float(last[target_id]) if request.objective == "logit" else float(
        base_logp[target_id]
    )
    if foil_id is not None:
        model_value -= (
            float(last[foil_id]) if request.objective == "logit" else float(base_logp[foil_id])
        )
    objective_label = (
        f"{'logit' if request.objective == 'logit' else 'log_softmax'}[target]"
        + (f" - {'logit' if request.objective == 'logit' else 'log_softmax'}[foil]" if foil else "")
    )
    meta = dict(computation.gradient_meta)
    meta["nonfinite"] = not finite
    disclosures = [ATTRIBUTION_DISCLAIMER, *notes]
    if "quantization_disclosure" in meta:
        disclosures.append(str(meta["quantization_disclosure"]))
    result = _envelope(
        engine,
        "saliency",
        model_id=model_id,
        prompt_text=text,
        template_applied=template_applied,
        token_ids=ids,
        started=started,
        adapter_path=adapter_path,
        adapter_scale=adapter_scale,
        disclosures=disclosures,
    )
    result.update(
        {
            "target": target,
            "foil": foil,
            "objective": objective_label,
            "objective_value": _round(computation.objective_value),
            "model_objective_value": _round(model_value),
            "objective_gap": _round(abs(computation.objective_value - model_value)),
            "position": len(ids) - 1,
            "sequence_length": len(ids),
            "max_seq_len": request.max_seq_len,
            "hard_cap": MAX_SALIENCY_TOKENS,
            "tokens": tokens,
            "gradient": meta,
            "top_predictions": _top_list(engine, stats, 0),
        }
    )
    return result


OPERATION_RUNNERS: Final[dict[str, Callable[..., dict[str, Any]]]] = {
    "tokenize": run_tokenize,
    "logit_lens": run_logit_lens,
    "steer": run_steering,
    "saliency": run_saliency,
}


def run_internals_operation(
    engine: WhiteboxEngine,
    operation: str,
    request: InternalsRequest,
    *,
    model_id: str,
    cancel_event: threading.Event | None = None,
    adapter_path: str | None = None,
    adapter_scale: float | None = None,
) -> dict[str, Any]:
    """Dispatch one validated internals request to its runner and release scratch memory."""

    runner = OPERATION_RUNNERS.get(operation)
    if runner is None:
        raise WhiteboxRequestError(f"unknown internals operation {operation!r}")
    expected = REQUEST_MODELS[operation]
    if not isinstance(request, expected):
        raise WhiteboxRequestError(
            f"{operation} expects {expected.__name__}, got {type(request).__name__}"
        )
    try:
        return runner(
            engine,
            request,
            model_id=model_id,
            cancel_event=cancel_event,
            adapter_path=adapter_path,
            adapter_scale=adapter_scale,
        )
    finally:
        engine.release()


def run_synthetic_internals(
    operation: str,
    payload: Mapping[str, Any],
    *,
    model_id: str | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Synthetic-fixture probe used by the fake MLX worker backend and offline tests."""

    request = parse_internals_request(operation, payload)
    return run_internals_operation(
        SyntheticWhiteboxEngine(),
        operation,
        request,
        model_id=model_id or request.model_id or SYNTHETIC_MODEL_ID,
        cancel_event=cancel_event,
    )


__all__ = [
    "ATTRIBUTION_DISCLAIMER",
    "CROSS_MODEL_DISCLOSURE",
    "DEFAULT_SALIENCY_MAX_TOKENS",
    "INTERNALS_OPERATIONS",
    "MAX_INTERNALS_PROMPT_TOKENS",
    "MAX_LENS_POSITIONS",
    "MAX_SALIENCY_TOKENS",
    "MAX_STEER_LAYERS",
    "MLX_WHITEBOX_API_VERSION",
    "REQUEST_MODELS",
    "SUPPORTED_ARCHITECTURES",
    "SYNTHETIC_MODEL_ID",
    "ArchitectureInfo",
    "DistributionStats",
    "GradientUnsupportedError",
    "LogitLensRequest",
    "MlxWhiteboxEngine",
    "SaliencyRequest",
    "SequenceTooLongError",
    "SteerRequest",
    "SteeringSpec",
    "SyntheticWhiteboxEngine",
    "SyntheticWhiteboxModel",
    "TokenRecord",
    "TokenizeRequest",
    "UnsupportedArchitectureError",
    "WhiteboxCancelled",
    "WhiteboxEngine",
    "WhiteboxError",
    "WhiteboxRequestError",
    "align_token_spans",
    "detect_architecture",
    "np_distribution_stats",
    "parse_internals_request",
    "residual_hooks",
    "run_internals_operation",
    "run_logit_lens",
    "run_saliency",
    "run_steering",
    "run_synthetic_internals",
    "run_tokenize",
    "validation_message",
]
