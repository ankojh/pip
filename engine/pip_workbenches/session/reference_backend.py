"""A real, small deterministic decoder-only transformer implemented in NumPy.

This module is the M5·3 reference research backend. It is **not** a mock or a
stub: it implements an actual tokenizer, a causal multi-head transformer with
pre-norm residual blocks, real KV caching, real logit masking, named activation
taps and edits, exact reverse-mode analytical backpropagation, LoRA adapters
and content-hashed checkpoint serialization.

The model is intentionally small and synthetic: its weights come from a fixed
seed, not from pretraining. Its evidence class is therefore always
``deterministic_reference_transformer``; it never impersonates a pretrained
open-weight or closed model.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal, Self, cast

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.session.identity import (
    EvidenceClass,
    ResearchDtype,
    ResearchModelIdentity,
)

FloatArray = npt.NDArray[np.floating[Any]]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

REFERENCE_BACKEND_ID: Final = "reference_transformer_numpy"
REFERENCE_BACKEND_REVISION: Final = "m5.3-reference-transformer-v1"
REFERENCE_TOKENIZER_ID: Final = "pip-byte-tokenizer-v1"
CHAT_TEMPLATE_VERSION: Final = "pip-research-chat-v1"

BOS_TOKEN_ID: Final = 256
EOS_TOKEN_ID: Final = 257
USER_TOKEN_ID: Final = 258
ASSISTANT_TOKEN_ID: Final = 259
END_TOKEN_ID: Final = 260
SYSTEM_TOKEN_ID: Final = 261
BYTE_VOCAB_SIZE: Final = 256
TOKENIZER_VOCAB_SIZE: Final = 262

_SPECIAL_TOKEN_NAMES: Final[dict[int, str]] = {
    BOS_TOKEN_ID: "<bos>",
    EOS_TOKEN_ID: "<eos>",
    USER_TOKEN_ID: "<user>",
    ASSISTANT_TOKEN_ID: "<assistant>",
    END_TOKEN_ID: "<end>",
    SYSTEM_TOKEN_ID: "<system>",
}

CHAT_TEMPLATE_DEFINITION: Final = (
    "pip-research-chat-v1:"
    "bos>system>bytes(content)>end>user>bytes(content)>end>"
    "assistant>bytes(assistant_prefix)"
)
CHAT_TEMPLATE_HASH: Final = hashlib.sha256(CHAT_TEMPLATE_DEFINITION.encode("utf-8")).hexdigest()
NO_INTERVENTION_SIGNATURE: Final = hashlib.sha256(b'{"edits":[]}').hexdigest()


def canonical_sha256(payload: Any) -> str:
    """SHA-256 of deterministic sorted-key JSON-compatible data."""

    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _canonical_array_digest(name: str, array: npt.NDArray[Any]) -> str:
    contiguous = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    hasher.update(name.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(str(contiguous.dtype).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(str(tuple(int(dim) for dim in contiguous.shape)).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(contiguous.tobytes())
    return hasher.hexdigest()


def weights_digest(parameters: Mapping[str, npt.NDArray[Any]]) -> str:
    """Canonical SHA-256 over every parameter name, dtype, shape and byte value."""

    hasher = hashlib.sha256()
    for name in sorted(parameters):
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(_canonical_array_digest(name, parameters[name]).encode("ascii"))
        hasher.update(b"\n")
    return hasher.hexdigest()


class ReferenceBackendError(RuntimeError):
    """Base class for honest reference-backend failures."""


class ReferenceCapabilityDisabledError(ReferenceBackendError):
    """A configured capability was explicitly disabled for this backend."""

    def __init__(self, capability: str, reason: str) -> None:
        self.capability = capability
        self.reason = reason
        super().__init__(
            f"reference backend disables {capability!r}: {reason}"
        )


class SequenceLengthError(ReferenceBackendError):
    """A token sequence or position exceeds ``max_seq_len``."""


class ActivationSiteError(ReferenceBackendError):
    """An unknown or non-editable activation site was requested."""


class CheckpointIntegrityError(ReferenceBackendError):
    """A saved checkpoint failed digest verification."""


class GradientContextClosedError(ReferenceBackendError):
    """A gradient context was used after it was closed."""


class AdapterValidationError(ReferenceBackendError):
    """A LoRA adapter spec/matrix is incompatible with this backend."""


# --------------------------------------------------------------------- tokenizer


class ByteTokenizer:
    """Deterministic byte-level tokenizer with explicit special token IDs.

    Regular text is encoded as its exact UTF-8 bytes (token IDs ``0..255``);
    control tokens use fixed IDs above 255. There is no vocabulary-learning,
    normalization, or silent truncation step, so token IDs are exact and
    reproducible on every host.
    """

    tokenizer_id: str = REFERENCE_TOKENIZER_ID
    vocab_size: int = TOKENIZER_VOCAB_SIZE
    bos_token_id: int = BOS_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID
    user_token_id: int = USER_TOKEN_ID
    assistant_token_id: int = ASSISTANT_TOKEN_ID
    end_token_id: int = END_TOKEN_ID
    system_token_id: int = SYSTEM_TOKEN_ID

    def encode(self, text: str) -> tuple[int, ...]:
        """Encode text into exact UTF-8 byte token IDs."""

        return tuple(int(value) for value in text.encode("utf-8"))

    def encode_with_special(self, token_ids: Sequence[int]) -> tuple[int, ...]:
        """Validate explicit token IDs (including special tokens)."""

        for token_id in token_ids:
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(
                    f"token id {token_id} is outside the vocabulary [0, {self.vocab_size})"
                )
        return tuple(int(token_id) for token_id in token_ids)

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode byte token IDs, rendering special tokens as explicit markers."""

        buffer = bytearray()
        pieces: list[str] = []
        for raw_id in token_ids:
            token_id = int(raw_id)
            if token_id < BYTE_VOCAB_SIZE:
                buffer.append(token_id)
                continue
            if buffer:
                pieces.append(buffer.decode("utf-8", errors="replace"))
                buffer.clear()
            pieces.append(_SPECIAL_TOKEN_NAMES.get(token_id, f"<token:{token_id}>"))
        if buffer:
            pieces.append(buffer.decode("utf-8", errors="replace"))
        return "".join(pieces)

    def decode_bytes_only(self, token_ids: Sequence[int]) -> str:
        """Decode only byte tokens, skipping control markers (for generations)."""

        raw = bytes(int(token_id) for token_id in token_ids if 0 <= int(token_id) < 256)
        return raw.decode("utf-8", errors="replace")

    @property
    def hash(self) -> str:
        """Stable tokenizer specification hash."""

        return canonical_sha256(
            {
                "tokenizer_id": self.tokenizer_id,
                "vocab_size": self.vocab_size,
                "specials": {
                    "bos": self.bos_token_id,
                    "eos": self.eos_token_id,
                    "user": self.user_token_id,
                    "assistant": self.assistant_token_id,
                    "end": self.end_token_id,
                    "system": self.system_token_id,
                },
                "encoding": "utf-8-bytes-exact",
            }
        )


BYTE_TOKENIZER: Final = ByteTokenizer()


class ChatMessage(StrictModel):
    """One message rendered by the deterministic research chat template."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=8_000)


class PromptEncoding(StrictModel):
    """Exact tokens rendered from a chat request, including assistant prefix."""

    token_ids: tuple[int, ...] = Field(min_length=1, max_length=8_192)
    tokenizer_id: str
    chat_template_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    assistant_prefix_token_count: int = Field(ge=0, le=8_192)
    prompt_text: str = Field(default="", max_length=8_000)


def encode_chat(
    messages: Sequence[ChatMessage],
    *,
    assistant_prefix: str | None = None,
    tokenizer: ByteTokenizer = BYTE_TOKENIZER,
) -> PromptEncoding:
    """Render messages with exact token IDs and an optional assistant prefix."""

    ids: list[int] = [tokenizer.bos_token_id]
    for message in messages:
        if message.role == "system":
            marker = tokenizer.system_token_id
        elif message.role == "user":
            marker = tokenizer.user_token_id
        elif message.role == "assistant":
            marker = tokenizer.assistant_token_id
        else:  # pragma: no cover - Literal prevents this
            raise ValueError(f"unsupported role {message.role!r}")
        ids.append(marker)
        ids.extend(tokenizer.encode(message.content))
        ids.append(tokenizer.end_token_id)
    prefix_count = 0
    if assistant_prefix is not None:
        ids.append(tokenizer.assistant_token_id)
        prefix_ids = tokenizer.encode(assistant_prefix)
        ids.extend(prefix_ids)
        prefix_count = len(prefix_ids)
    return PromptEncoding(
        token_ids=tuple(ids),
        tokenizer_id=tokenizer.tokenizer_id,
        chat_template_hash=CHAT_TEMPLATE_HASH,
        assistant_prefix_token_count=prefix_count,
        prompt_text=assistant_prefix or "",
    )


def encode_assistant_prefix_continuation(
    system_prompt: str,
    user_prompt: str,
    assistant_prefix: str,
    *,
    tokenizer: ByteTokenizer = BYTE_TOKENIZER,
) -> PromptEncoding:
    """Render a prompt that ends with exact assistant-prefix token IDs."""

    return encode_chat(
        (
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt),
        ),
        assistant_prefix=assistant_prefix,
        tokenizer=tokenizer,
    )


# ------------------------------------------------------------------------ config


class MLPActivation(StrEnum):
    """Supported real MLP blocks in the reference transformer."""

    GELU = "gelu"
    SWIGLU = "swiglu"


class ReferenceTransformerConfig(StrictModel):
    """Architecture and determinism configuration for the reference transformer."""

    checkpoint_id: str = Field(
        default="pip/reference-transformer-tiny-numpy", min_length=1, max_length=200
    )
    checkpoint_revision: str = Field(default="m5.3-v1", min_length=1, max_length=128)
    vocab_size: int = Field(default=TOKENIZER_VOCAB_SIZE, ge=TOKENIZER_VOCAB_SIZE, le=4_096)
    d_model: int = Field(default=32, ge=8, le=1_024)
    n_layers: int = Field(default=2, ge=1, le=32)
    n_heads: int = Field(default=4, ge=1, le=32)
    d_mlp: int = Field(default=64, ge=8, le=4_096)
    max_seq_len: int = Field(default=128, ge=4, le=8_192)
    dtype: ResearchDtype = ResearchDtype.FLOAT64
    mlp_activation: MLPActivation = MLPActivation.GELU
    tie_embeddings: bool = False
    layer_norm_eps: float = Field(default=1e-5, gt=0.0, le=1e-2)
    init_scale: float = Field(default=0.08, gt=0.0, le=1.0)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    disabled_capabilities: tuple[str, ...] = Field(default=(), max_length=32)

    @model_validator(mode="after")
    def _shape_is_valid(self) -> Self:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.dtype not in {ResearchDtype.FLOAT64, ResearchDtype.FLOAT32}:
            raise ValueError(
                "the NumPy reference transformer computes in float64 or float32 only; "
                "declare a different backend for float16/bfloat16"
            )
        if len(set(self.disabled_capabilities)) != len(self.disabled_capabilities):
            raise ValueError("disabled_capabilities must not contain duplicates")
        return self

    @property
    def head_dim(self) -> int:
        """Per-head hidden dimension."""

        return self.d_model // self.n_heads

    @property
    def np_dtype(self) -> np.dtype[Any]:
        """NumPy dtype object used for every tensor in this model."""

        return np.dtype(self.dtype.numpy_dtype_name)

    @property
    def profile_key(self) -> str:
        """Hash of the configuration affecting probe results and behavior."""

        return canonical_sha256(self.model_dump(mode="json"))


# ----------------------------------------------------------------------- edits


class EditOp(StrEnum):
    """Supported activation edit operations."""

    NOOP = "noop"
    ADD = "add"
    REPLACE = "replace"
    ZERO = "zero"
    SCALE = "scale"


@dataclass(frozen=True)
class ActivationEdit:
    """One named activation read/write intervention applied during a forward pass.

    ``positions`` are absolute token positions for the forward call. They must
    belong to the tokens being computed in this call; editing a position that
    already lives in a bound KV prefix requires invalidating and recomputing
    that suffix through :class:`~pip_workbenches.session.session.ModelSession`.
    """

    site: str
    op: EditOp
    tensor: FloatArray | None = None
    positions: tuple[int, ...] | None = None
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.site or len(self.site) > 128:
            raise ValueError("activation edit site must be a non-empty name")
        if self.op in {EditOp.ADD, EditOp.REPLACE} and self.tensor is None:
            raise ValueError(f"activation edit op {self.op.value!r} requires a tensor")
        if self.tensor is not None:
            if not np.issubdtype(self.tensor.dtype, np.floating):
                raise ValueError("activation edit tensor must have a floating dtype")
            if not np.all(np.isfinite(self.tensor)):
                raise ValueError("activation edit tensor must be finite")
        if not math.isfinite(self.scale):
            raise ValueError("activation edit scale must be finite")
        if self.positions is not None:
            if any(pos < 0 for pos in self.positions):
                raise ValueError("activation edit positions must be non-negative")
            if tuple(sorted(set(self.positions))) != self.positions:
                raise ValueError(
                    "activation edit positions must be strictly increasing"
                )

    def signature_payload(self) -> dict[str, Any]:
        """JSON-safe payload included in cache intervention signatures."""

        return {
            "site": self.site,
            "op": self.op.value,
            "positions": list(self.positions) if self.positions is not None else None,
            "scale": self.scale,
            "tensor_sha256": (
                _canonical_array_digest("edit.tensor", self.tensor)
                if self.tensor is not None
                else None
            ),
        }

    @classmethod
    def noop(cls, site: str) -> ActivationEdit:
        """An identity edit at ``site``."""

        return cls(site=site, op=EditOp.NOOP)

    @classmethod
    def add(
        cls,
        site: str,
        tensor: FloatArray,
        *,
        positions: tuple[int, ...] | None = None,
    ) -> ActivationEdit:
        """Add ``tensor`` (broadcastable to the activation shape)."""

        return cls(site=site, op=EditOp.ADD, tensor=tensor, positions=positions)

    @classmethod
    def replace(
        cls,
        site: str,
        tensor: FloatArray,
        *,
        positions: tuple[int, ...] | None = None,
    ) -> ActivationEdit:
        """Replace the activation (or selected positions) with ``tensor``."""

        return cls(site=site, op=EditOp.REPLACE, tensor=tensor, positions=positions)

    @classmethod
    def zero(
        cls,
        site: str,
        *,
        positions: tuple[int, ...] | None = None,
    ) -> ActivationEdit:
        """Zero the activation (optionally at selected positions)."""

        return cls(site=site, op=EditOp.ZERO, positions=positions)

    @classmethod
    def scale_by(
        cls,
        site: str,
        factor: float,
        *,
        positions: tuple[int, ...] | None = None,
    ) -> ActivationEdit:
        """Multiply the activation by ``factor``."""

        return cls(site=site, op=EditOp.SCALE, scale=factor, positions=positions)


def intervention_signature(edits: Sequence[ActivationEdit]) -> str:
    """Deterministic SHA-256 signature of an ordered activation edit list."""

    if not edits:
        return NO_INTERVENTION_SIGNATURE
    return canonical_sha256({"edits": [edit.signature_payload() for edit in edits]})


def activatable_sites(config: ReferenceTransformerConfig) -> tuple[str, ...]:
    """Named activation tap sites in deterministic order."""

    sites: list[str] = ["embedding"]
    for layer in range(config.n_layers):
        sites.extend(
            [
                f"blocks.{layer}.resid_pre",
                f"blocks.{layer}.ln1_out",
                f"blocks.{layer}.attn_pattern",
                f"blocks.{layer}.attn_out",
                f"blocks.{layer}.resid_mid",
                f"blocks.{layer}.ln2_out",
                f"blocks.{layer}.mlp_out",
                f"blocks.{layer}.resid_post",
            ]
        )
    sites.append("ln_final")
    return tuple(sites)


def _is_pattern_site(site: str) -> bool:
    return site.endswith(".attn_pattern")


# ------------------------------------------------------------------ KV & logits


@dataclass(frozen=True)
class KVCacheState:
    """Real per-layer key/value cache tensors plus the token position of each slot.

    Each array has axes ``(batch, n_heads, seq, head_dim)``. Operations return a
    new immutable cache with copied arrays, so a forked or edited cache can never
    mutate its baseline.
    """

    k: tuple[FloatArray, ...]
    v: tuple[FloatArray, ...]
    positions: tuple[int, ...]
    dtype: ResearchDtype

    def __post_init__(self) -> None:
        if len(self.k) != len(self.v):
            raise ValueError("KVCacheState k/v layer counts differ")
        if len(self.positions) > 0 and (
            tuple(sorted(set(self.positions))) != self.positions
        ):
            raise ValueError("KVCacheState positions must be strictly increasing")
        if any(pos < 0 for pos in self.positions):
            raise ValueError("KVCacheState positions must be non-negative")
        expected_shape: tuple[int, ...] | None = None
        for layer_k, layer_v in zip(self.k, self.v, strict=True):
            if layer_k.shape != layer_v.shape:
                raise ValueError("KVCacheState k/v shapes differ")
            if layer_k.ndim != 4:
                raise ValueError("KVCacheState tensors must be (batch, heads, seq, head_dim)")
            if layer_k.shape[2] != len(self.positions):
                raise ValueError("KVCacheState seq length does not match positions")
            if expected_shape is None:
                expected_shape = layer_k.shape
            elif layer_k.shape != expected_shape:
                raise ValueError("KVCacheState layer shapes differ")

    @property
    def layer_count(self) -> int:
        """Number of cached transformer layers."""

        return len(self.k)

    @property
    def batch_size(self) -> int:
        """Batch size of the cached tensors (0 if no layers)."""

        return int(self.k[0].shape[0]) if self.k else 0

    @property
    def n_heads(self) -> int:
        """Attention head count of the cached tensors."""

        return int(self.k[0].shape[1]) if self.k else 0

    @property
    def head_dim(self) -> int:
        """Head dimension of the cached tensors."""

        return int(self.k[0].shape[3]) if self.k else 0

    @property
    def seq_len(self) -> int:
        """Number of cached token positions."""

        return len(self.positions)

    @property
    def is_empty(self) -> bool:
        """Whether the cache holds no token slots."""

        return self.seq_len == 0

    @property
    def byte_size(self) -> int:
        """Exact bytes occupied by the key and value arrays."""

        return sum(int(arr.nbytes) for arr in (*self.k, *self.v))

    def fork(self) -> KVCacheState:
        """Deep copy: editing the returned cache cannot affect this one."""

        return KVCacheState(
            k=tuple(np.array(layer, copy=True) for layer in self.k),
            v=tuple(np.array(layer, copy=True) for layer in self.v),
            positions=self.positions,
            dtype=self.dtype,
        )

    copy = fork

    def truncated(self, new_length: int) -> KVCacheState:
        """Keep only the first ``new_length`` cached positions."""

        if not 0 <= new_length <= self.seq_len:
            raise ValueError(
                f"cannot truncate KV cache of length {self.seq_len} to {new_length}"
            )
        return KVCacheState(
            k=tuple(np.array(layer[:, :, :new_length, :], copy=True) for layer in self.k),
            v=tuple(np.array(layer[:, :, :new_length, :], copy=True) for layer in self.v),
            positions=self.positions[:new_length],
            dtype=self.dtype,
        )

    def with_layer_scaled(self, layer_index: int, factor: float) -> KVCacheState:
        """Return a fork with key/value tensors of one layer scaled by ``factor``."""

        self._check_layer(layer_index)
        if not math.isfinite(factor):
            raise ValueError("KV scale factor must be finite")
        new_k = list(np.array(layer, copy=True) for layer in self.k)
        new_v = list(np.array(layer, copy=True) for layer in self.v)
        new_k[layer_index] = new_k[layer_index] * factor
        new_v[layer_index] = new_v[layer_index] * factor
        return KVCacheState(
            k=tuple(new_k),
            v=tuple(new_v),
            positions=self.positions,
            dtype=self.dtype,
        )

    def with_layer_zeroed(self, layer_index: int) -> KVCacheState:
        """Return a fork with one layer's key/value tensors zeroed."""

        self._check_layer(layer_index)
        new_k = list(np.array(layer, copy=True) for layer in self.k)
        new_v = list(np.array(layer, copy=True) for layer in self.v)
        new_k[layer_index] = np.zeros_like(new_k[layer_index])
        new_v[layer_index] = np.zeros_like(new_v[layer_index])
        return KVCacheState(
            k=tuple(new_k),
            v=tuple(new_v),
            positions=self.positions,
            dtype=self.dtype,
        )

    def with_layer_spliced(
        self,
        layer_index: int,
        start: int,
        k_replacement: FloatArray,
        v_replacement: FloatArray,
    ) -> KVCacheState:
        """Replace a same-length cached span in one layer with new K/V tensors."""

        self._check_layer(layer_index)
        if start < 0 or start > self.seq_len:
            raise ValueError("KV splice start is outside the cached sequence")
        k_base = self.k[layer_index]
        v_base = self.v[layer_index]
        end = start + int(k_replacement.shape[2])
        if k_replacement.ndim != 4 or v_replacement.shape != k_replacement.shape:
            raise ValueError("KV splice replacements must be matching 4-D tensors")
        if k_replacement.shape[0] != k_base.shape[0] or k_replacement.shape[1] != k_base.shape[1]:
            raise ValueError("KV splice batch/head shape mismatch")
        if k_replacement.shape[3] != k_base.shape[3]:
            raise ValueError("KV splice head_dim mismatch")
        if end > self.seq_len:
            raise ValueError("KV splice span exceeds cached sequence")
        new_k = list(np.array(layer, copy=True) for layer in self.k)
        new_v = list(np.array(layer, copy=True) for layer in self.v)
        new_k[layer_index][:, :, start:end, :] = k_replacement.astype(
            k_base.dtype, copy=False
        )
        new_v[layer_index][:, :, start:end, :] = v_replacement.astype(
            v_base.dtype, copy=False
        )
        return KVCacheState(
            k=tuple(new_k),
            v=tuple(new_v),
            positions=self.positions,
            dtype=self.dtype,
        )

    def digest(self) -> str:
        """Canonical SHA-256 digest over cache positions and every tensor."""

        hasher = hashlib.sha256()
        hasher.update(self.dtype.value.encode("ascii"))
        hasher.update(b"\0")
        hasher.update(
            json.dumps(list(self.positions), separators=(",", ":")).encode("ascii")
        )
        hasher.update(b"\0")
        for index, (layer_k, layer_v) in enumerate(zip(self.k, self.v, strict=True)):
            hasher.update(f"k{index}:".encode("ascii"))
            hasher.update(_canonical_array_digest(f"k{index}", layer_k).encode("ascii"))
            hasher.update(f":v{index}:".encode("ascii"))
            hasher.update(_canonical_array_digest(f"v{index}", layer_v).encode("ascii"))
        return hasher.hexdigest()

    def _check_layer(self, layer_index: int) -> None:
        if not 0 <= layer_index < self.layer_count:
            raise ValueError(
                f"layer index {layer_index} is outside [0, {self.layer_count})"
            )


@dataclass(frozen=True)
class TokenConstraint:
    """A deterministic vocabulary logit-masking constraint.

    Either an explicit allowed-mask boolean vector or a non-empty set of allowed
    token IDs may be provided. Disallowed logits are masked to ``-inf`` in the
    constrained copy while ``raw_logits`` remain untouched.
    """

    allowed_token_ids: tuple[int, ...] | None = None
    allowed_mask: BoolArray | None = None

    def __post_init__(self) -> None:
        if (self.allowed_token_ids is None) == (self.allowed_mask is None):
            raise ValueError("TokenConstraint requires exactly one of ids or mask")
        if self.allowed_token_ids is not None:
            if not self.allowed_token_ids:
                raise ValueError("TokenConstraint requires at least one allowed token id")
            if any(token < 0 for token in self.allowed_token_ids):
                raise ValueError("allowed token ids must be non-negative")
            if len(set(self.allowed_token_ids)) != len(self.allowed_token_ids):
                raise ValueError("allowed token ids must be unique")
        if self.allowed_mask is not None:
            if self.allowed_mask.dtype != np.bool_:
                raise ValueError("allowed_mask must have bool dtype")
            if self.allowed_mask.ndim != 1:
                raise ValueError("allowed_mask must be one-dimensional")
            if not bool(np.any(self.allowed_mask)):
                raise ValueError("allowed_mask must allow at least one token")

    @classmethod
    def from_ids(cls, token_ids: Sequence[int]) -> TokenConstraint:
        """Build a constraint from explicit token IDs."""

        return cls(allowed_token_ids=tuple(int(token) for token in token_ids))

    @classmethod
    def from_mask(cls, mask: BoolArray) -> TokenConstraint:
        """Build a constraint from a boolean vocabulary mask."""

        return cls(allowed_mask=np.asarray(mask, dtype=np.bool_))

    def resolve_mask(self, vocab_size: int) -> BoolArray:
        """Concrete boolean vocabulary mask of length ``vocab_size``."""

        if self.allowed_mask is not None:
            if self.allowed_mask.shape[0] != vocab_size:
                raise ValueError("constraint mask length does not match vocab size")
            return np.asarray(self.allowed_mask, dtype=np.bool_)
        assert self.allowed_token_ids is not None
        mask = np.zeros(vocab_size, dtype=np.bool_)
        for token in self.allowed_token_ids:
            if token >= vocab_size:
                raise ValueError(
                    f"allowed token id {token} exceeds vocab size {vocab_size}"
                )
            mask[token] = True
        return mask


# --------------------------------------------------------------------- adapters


@dataclass(frozen=True)
class AdapterSpec:
    """LoRA adapter identity and low-rank configuration."""

    adapter_id: str
    rank: int = 2
    alpha: float = 4.0
    target_modules: tuple[str, ...] = (
        "attn.w_q",
        "attn.w_k",
        "attn.w_v",
        "attn.w_o",
        "mlp.fc1",
        "mlp.fc2",
    )
    seed: int = 0
    b_init_scale: float = 0.0
    dtype: ResearchDtype | None = None

    def __post_init__(self) -> None:
        if not self.adapter_id or len(self.adapter_id) > 128:
            raise ValueError("adapter_id must be 1..128 characters")
        if self.rank < 1 or self.rank > 256:
            raise ValueError("LoRA rank must be in 1..256")
        if not math.isfinite(self.alpha) or self.alpha <= 0.0:
            raise ValueError("LoRA alpha must be a positive finite number")
        if not self.target_modules:
            raise ValueError("LoRA adapter must target at least one module")
        if len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("LoRA target_modules must not contain duplicates")
        if self.seed < 0:
            raise ValueError("LoRA seed must be non-negative")
        if not math.isfinite(self.b_init_scale) or self.b_init_scale < 0.0:
            raise ValueError("b_init_scale must be finite and non-negative")

    @property
    def scale(self) -> float:
        """LoRA scaling factor ``alpha / rank``."""

        return self.alpha / self.rank


@dataclass(frozen=True)
class LoRAAdapter:
    """Rank-r LoRA matrices attached to attention/MLP projection modules."""

    spec: AdapterSpec
    a: Mapping[str, FloatArray]
    b: Mapping[str, FloatArray]

    def validate_against(self, config: ReferenceTransformerConfig) -> None:
        """Validate module names and matrix shapes against a backend config."""

        for module in self.spec.target_modules:
            self._module_shape(module, config)
        if set(self.a) != set(self.b):
            raise AdapterValidationError("LoRA A and B parameter keys differ")
        for key in self.a:
            layer_text, module = _split_module_key(key)
            if not 0 <= layer_text < config.n_layers:
                raise AdapterValidationError(f"LoRA layer index out of range: {key}")
            if module not in self.spec.target_modules:
                raise AdapterValidationError(
                    f"LoRA parameter {key!r} targets undeclared module {module!r}"
                )
            in_dim, out_dim = self._module_shape(module, config)
            expected_a = (in_dim, self.spec.rank)
            expected_b = (self.spec.rank, out_dim)
            if self.a[key].shape != expected_a:
                raise AdapterValidationError(
                    f"LoRA A {key!r} shape {self.a[key].shape} != {expected_a}"
                )
            if self.b[key].shape != expected_b:
                raise AdapterValidationError(
                    f"LoRA B {key!r} shape {self.b[key].shape} != {expected_b}"
                )
        expected_keys = self._expected_keys(config)
        if set(self.a) != expected_keys:
            raise AdapterValidationError(
                "LoRA adapter keys do not match target modules and layer count"
            )

    def _expected_keys(self, config: ReferenceTransformerConfig) -> set[str]:
        return {
            f"blocks.{layer}.{module}"
            for layer in range(config.n_layers)
            for module in self.spec.target_modules
        }

    @staticmethod
    def _module_shape(
        module: str, config: ReferenceTransformerConfig
    ) -> tuple[int, int]:
        if module in {"attn.w_q", "attn.w_k", "attn.w_v", "attn.w_o"}:
            return config.d_model, config.d_model
        if config.mlp_activation is MLPActivation.GELU:
            if module == "mlp.fc1":
                return config.d_model, config.d_mlp
            if module == "mlp.fc2":
                return config.d_mlp, config.d_model
        else:
            if module in {"mlp.gate", "mlp.up"}:
                return config.d_model, config.d_mlp
            if module == "mlp.down":
                return config.d_mlp, config.d_model
        raise AdapterValidationError(
            f"module {module!r} is not a projection of mlp_activation="
            f"{config.mlp_activation.value}"
        )

    @property
    def scale(self) -> float:
        """Effective LoRA scaling factor."""

        return self.spec.scale

    @property
    def is_zero(self) -> bool:
        """True when every B matrix is exactly zero (zero-weight no-op adapter)."""

        return all(bool(np.all(layer == 0)) for layer in self.b.values())

    @property
    def trainable_parameter_count(self) -> int:
        """Number of scalar A and B parameters."""

        return sum(int(arr.size) for arr in (*self.a.values(), *self.b.values()))

    def digest(self) -> str:
        """Canonical SHA-256 over spec and all A/B matrix values."""

        hasher = hashlib.sha256()
        payload = {
            "adapter_id": self.spec.adapter_id,
            "rank": self.spec.rank,
            "alpha": self.spec.alpha,
            "target_modules": list(self.spec.target_modules),
            "seed": self.spec.seed,
            "dtype": self.spec.dtype.value if self.spec.dtype is not None else None,
        }
        hasher.update(canonical_sha256(payload).encode("ascii"))
        for prefix, matrices in (("A", self.a), ("B", self.b)):
            for key in sorted(matrices):
                hasher.update(f":{prefix}:{key}:".encode("ascii"))
                hasher.update(_canonical_array_digest(key, matrices[key]).encode("ascii"))
        return hasher.hexdigest()


def _split_module_key(key: str) -> tuple[int, str]:
    parts = key.split(".", 2)
    if len(parts) != 3 or parts[0] != "blocks":
        raise AdapterValidationError(f"invalid adapter parameter key {key!r}")
    try:
        layer = int(parts[1])
    except ValueError as exc:
        raise AdapterValidationError(f"invalid adapter layer index in {key!r}") from exc
    return layer, parts[2]


def create_lora_adapter(
    spec: AdapterSpec,
    config: ReferenceTransformerConfig,
) -> LoRAAdapter:
    """Create deterministic rank-r A/B matrices for every targeted projection."""

    dtype = config.np_dtype
    rng = np.random.default_rng(spec.seed)
    a: dict[str, FloatArray] = {}
    b: dict[str, FloatArray] = {}
    for layer in range(config.n_layers):
        for module in spec.target_modules:
            in_dim, out_dim = LoRAAdapter._module_shape(module, config)
            key = f"blocks.{layer}.{module}"
            a_matrix = rng.normal(
                0.0, 1.0 / math.sqrt(max(1, in_dim)), size=(in_dim, spec.rank)
            ).astype(dtype, copy=False)
            if spec.b_init_scale > 0.0:
                b_matrix = (
                    rng.normal(
                        0.0, 1.0 / math.sqrt(max(1, spec.rank)), size=(spec.rank, out_dim)
                    )
                    * spec.b_init_scale
                ).astype(dtype, copy=False)
            else:
                b_matrix = np.zeros((spec.rank, out_dim), dtype=dtype)
            a[key] = cast(FloatArray, a_matrix)
            b[key] = cast(FloatArray, b_matrix)
    adapter = LoRAAdapter(spec=spec, a=a, b=b)
    adapter.validate_against(config)
    return adapter


# --------------------------------------------------------------------- results


@dataclass(frozen=True)
class ForwardResult:
    """One forward pass result with pre- and post-constraint logits."""

    token_ids: IntArray
    positions: tuple[int, ...]
    raw_logits: FloatArray
    constrained_logits: FloatArray
    constraint_applied: bool
    taps: Mapping[str, FloatArray]
    kv_cache: KVCacheState | None
    dtype: ResearchDtype
    adapter_ids: tuple[str, ...]
    adapter_hash: str | None
    weights_sha256: str

    @property
    def logits(self) -> FloatArray:
        """Effective (constrained when applied) logits."""

        return self.constrained_logits

    def next_token_logits(self, *, constrained: bool = True) -> FloatArray:
        """Logits of the final sequence position, shape ``(batch, vocab)``."""

        source = self.constrained_logits if constrained else self.raw_logits
        return np.array(source[:, -1, :], copy=True)


@dataclass(frozen=True)
class GreedyGenerationResult:
    """Deterministic greedy continuation of a prompt/assistant prefix."""

    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    generated_text: str
    full_token_ids: tuple[int, ...]
    adapter_ids: tuple[str, ...]


@dataclass(frozen=True)
class GradientResult:
    """Analytical reverse-mode gradients for one scalar objective."""

    loss: float
    parameter_gradients: Mapping[str, FloatArray]
    lora_gradients: Mapping[str, Mapping[str, FloatArray]]
    activation_gradients: Mapping[str, FloatArray]
    input_embedding_gradients: FloatArray
    adapter_ids: tuple[str, ...]
    weights_sha256: str
    dtype: ResearchDtype


@dataclass(frozen=True)
class CheckpointManifest:
    """Metadata persisted alongside a reference checkpoint's weights."""

    checkpoint_id: str
    checkpoint_revision: str
    architecture: dict[str, Any]
    weights_sha256: str
    file_sha256: str
    array_sha256: dict[str, str]
    schema_version: str = "m5.3.reference_checkpoint.v1"


# ------------------------------------------------------------------- internals


@dataclass
class _EditPlan:
    by_site: dict[str, list[ActivationEdit]]

    def has(self, site: str) -> bool:
        return site in self.by_site

    def get(self, site: str) -> tuple[ActivationEdit, ...]:
        return tuple(self.by_site.get(site, ()))


@dataclass
class _LayerTrace:
    resid_pre_raw: FloatArray
    resid_pre: FloatArray
    ln1_in: FloatArray
    ln1_out_raw: FloatArray
    ln1_out: FloatArray
    q: FloatArray
    k: FloatArray
    v: FloatArray
    pattern: FloatArray
    attn_concat: FloatArray
    attn_out_raw: FloatArray
    attn_out: FloatArray
    resid_mid_raw: FloatArray
    resid_mid: FloatArray
    ln2_in: FloatArray
    ln2_out_raw: FloatArray
    ln2_out: FloatArray
    mlp_hidden: FloatArray
    mlp_gelu_tanh: FloatArray | None
    mlp_up: FloatArray | None
    mlp_out_raw: FloatArray
    mlp_out: FloatArray
    resid_post_raw: FloatArray
    resid_post: FloatArray


@dataclass
class _ForwardTrace:
    result_logits: FloatArray
    input_embedding: FloatArray
    layers: list[_LayerTrace]
    final_in: FloatArray
    final_out_raw: FloatArray
    final_out: FloatArray
    mask: BoolArray
    local_positions: tuple[int, ...]
    key_positions: tuple[int, ...]
    model_ids: IntArray


def _layernorm_forward(
    x: FloatArray, weight: FloatArray, bias: FloatArray, eps: float
) -> FloatArray:
    mean = np.mean(x, axis=-1, keepdims=True)
    centered = x - mean
    variance = np.mean(centered * centered, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(variance + eps)
    normalized = centered * inv_std
    return cast(FloatArray, normalized * weight + bias)


def _layernorm_backward(
    d_out: FloatArray,
    x: FloatArray,
    weight: FloatArray,
    eps: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    # axes (..., d_model)
    mean = np.mean(x, axis=-1, keepdims=True)
    centered = x - mean
    variance = np.mean(centered * centered, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(variance + eps)
    normalized = centered * inv_std
    reduce_axes = tuple(range(x.ndim - 1))
    d_weight = np.sum(d_out * normalized, axis=reduce_axes)
    d_bias = np.sum(d_out, axis=reduce_axes)
    d_normalized = d_out * weight
    d_model = x.shape[-1]
    sum_d = np.sum(d_normalized, axis=-1, keepdims=True)
    sum_d_xhat = np.sum(d_normalized * normalized, axis=-1, keepdims=True)
    d_x = inv_std / d_model * (
        d_model * d_normalized - sum_d - normalized * sum_d_xhat
    )
    return cast(FloatArray, d_x), d_weight, d_bias


_GELU_C = math.sqrt(2.0 / math.pi)


def _gelu_forward(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    inner = _GELU_C * (x + 0.044715 * x * x * x)
    tanh_inner = np.tanh(inner)
    y = 0.5 * x * (1.0 + tanh_inner)
    return cast(FloatArray, y), cast(FloatArray, tanh_inner)


def _gelu_backward(d_y: FloatArray, x: FloatArray, tanh_inner: FloatArray) -> FloatArray:
    sech2 = 1.0 - tanh_inner * tanh_inner
    derivative = 0.5 * (1.0 + tanh_inner) + 0.5 * x * sech2 * _GELU_C * (
        1.0 + 3.0 * 0.044715 * x * x
    )
    return cast(FloatArray, d_y * derivative)


def _silu_forward(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    sigmoid = 1.0 / (1.0 + np.exp(-x))
    return cast(FloatArray, x * sigmoid), cast(FloatArray, sigmoid)


def _silu_backward(d_y: FloatArray, x: FloatArray, sigmoid: FloatArray) -> FloatArray:
    derivative = sigmoid * (1.0 + x * (1.0 - sigmoid))
    return cast(FloatArray, d_y * derivative)


def _softmax_forward_masked(scores: FloatArray, mask: BoolArray) -> FloatArray:
    masked = np.where(mask, scores, -np.inf)
    max_scores = np.max(masked, axis=-1, keepdims=True)
    shifted = masked - max_scores
    exp_scores = np.where(mask, np.exp(np.where(mask, shifted, 0.0)), 0.0)
    denom = np.sum(exp_scores, axis=-1, keepdims=True)
    return cast(FloatArray, exp_scores / denom)


# ----------------------------------------------------------------------- backend


class ReferenceTransformer:
    """Real NumPy decoder-only transformer with full research operations."""

    def __init__(self, config: ReferenceTransformerConfig | None = None) -> None:
        self._config = config if config is not None else ReferenceTransformerConfig()
        self._np_dtype = self._config.np_dtype
        self._tokenizer = BYTE_TOKENIZER
        self._params: dict[str, FloatArray] = self._initial_parameters(self._config.seed)
        self._baseline_params: dict[str, FloatArray] = {
            key: np.array(value, copy=True) for key, value in self._params.items()
        }
        self._adapters: dict[str, LoRAAdapter] = {}
        self._active_adapter_ids: list[str] = []
        self._check_disabled_capability()

    @property
    def config(self) -> ReferenceTransformerConfig:
        """Architecture/dtype configuration."""

        return self._config

    @property
    def tokenizer(self) -> ByteTokenizer:
        """Deterministic byte tokenizer."""

        return self._tokenizer

    @property
    def parameters(self) -> Mapping[str, FloatArray]:
        """Read-only view of the current base parameter arrays (no adapters baked)."""

        return {key: np.array(value, copy=True) for key, value in self._params.items()}

    @property
    def base_weights_sha256(self) -> str:
        """SHA-256 digest of the base parameters (adapters are not baked in)."""

        return weights_digest(self._params)

    @property
    def baseline_weights_sha256(self) -> str:
        """SHA-256 digest of the immutable construction baseline."""

        return weights_digest(self._baseline_params)

    @property
    def active_adapter_ids(self) -> tuple[str, ...]:
        """Currently attached and active adapter ids in attach order."""

        return tuple(self._active_adapter_ids)

    @property
    def active_adapter_hash(self) -> str | None:
        """Composite content hash of active adapters, or ``None`` when none."""

        if not self._active_adapter_ids:
            return None
        if len(self._active_adapter_ids) == 1:
            return self._adapters[self._active_adapter_ids[0]].digest()
        pairs = [
            f"{adapter_id}:{self._adapters[adapter_id].digest()}"
            for adapter_id in sorted(self._active_adapter_ids)
        ]
        return canonical_sha256({"adapters": pairs})

    @property
    def identity(self) -> ResearchModelIdentity:
        """Exact pinned identity of this backend and current base checkpoint."""

        return ResearchModelIdentity(
            backend_id=REFERENCE_BACKEND_ID,
            checkpoint_id=self._config.checkpoint_id,
            checkpoint_revision=self._config.checkpoint_revision,
            checkpoint_hash=self.base_weights_sha256,
            tokenizer_id=self._tokenizer.tokenizer_id,
            chat_template_hash=CHAT_TEMPLATE_HASH,
            dtype=self._config.dtype,
            quantization=None,
            seed_determinism_limit=(
                "CPU NumPy deterministic for a fixed seed, weights, input and dtype; "
                "greedy decoding repeats exactly on the same build. Floating-point "
                "ordering across BLAS versions is not guaranteed bit-identical for "
                "float32; array quantization is not implemented on this backend."
            ),
            evidence_class=EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER,
        )

    @property
    def capability_profile_key(self) -> str:
        """Key separating backend instances with different disabled features/config."""

        return canonical_sha256(
            {"identity": self.identity.model_dump(mode="json"), "config": self._config.profile_key}
        )

    def _check_disabled_capability(self, capability: str | None = None) -> None:
        if capability is None:
            return
        if capability in self._config.disabled_capabilities:
            raise ReferenceCapabilityDisabledError(
                capability,
                "disabled by ReferenceTransformerConfig.disabled_capabilities",
            )

    def is_capability_disabled(self, capability: str) -> bool:
        """Whether a capability value was explicitly disabled in configuration."""

        return capability in self._config.disabled_capabilities

    # ------------------------------------------------------------- parameters

    def _initial_parameters(self, seed: int) -> dict[str, FloatArray]:
        config = self._config
        rng = np.random.default_rng(seed)
        dtype = config.np_dtype
        init = config.init_scale
        params: dict[str, FloatArray] = {}

        def normal(shape: tuple[int, ...], scale: float = init) -> FloatArray:
            return cast(FloatArray, rng.normal(0.0, scale, size=shape).astype(dtype))

        params["wte"] = normal((config.vocab_size, config.d_model))
        params["wpe"] = normal((config.max_seq_len, config.d_model))
        for layer in range(config.n_layers):
            prefix = f"blocks.{layer}"
            params[f"{prefix}.ln1.weight"] = np.ones(config.d_model, dtype=dtype)
            params[f"{prefix}.ln1.bias"] = np.zeros(config.d_model, dtype=dtype)
            for name in ("w_q", "w_k", "w_v", "w_o"):
                params[f"{prefix}.attn.{name}"] = normal((config.d_model, config.d_model))
            params[f"{prefix}.ln2.weight"] = np.ones(config.d_model, dtype=dtype)
            params[f"{prefix}.ln2.bias"] = np.zeros(config.d_model, dtype=dtype)
            if config.mlp_activation is MLPActivation.GELU:
                params[f"{prefix}.mlp.fc1"] = normal((config.d_model, config.d_mlp))
                params[f"{prefix}.mlp.fc2"] = normal((config.d_mlp, config.d_model))
            else:
                params[f"{prefix}.mlp.gate"] = normal((config.d_model, config.d_mlp))
                params[f"{prefix}.mlp.up"] = normal((config.d_model, config.d_mlp))
                params[f"{prefix}.mlp.down"] = normal((config.d_mlp, config.d_model))
        params["ln_final.weight"] = np.ones(config.d_model, dtype=dtype)
        params["ln_final.bias"] = np.zeros(config.d_model, dtype=dtype)
        if not config.tie_embeddings:
            params["lm_head.weight"] = normal((config.d_model, config.vocab_size))
        return params

    def reset_baseline(self) -> None:
        """Restore construction baseline weights and clear every adapter."""

        self._check_disabled_capability("baseline_reset")
        self._params = {
            key: np.array(value, copy=True)
            for key, value in self._baseline_params.items()
        }
        self._adapters.clear()
        self._active_adapter_ids.clear()

    def apply_weight_overrides(
        self, overrides: Mapping[str, FloatArray]
    ) -> None:
        """Mutate this clone's weight arrays in place (callers use cloned backends).

        The original baseline remains available to :meth:`reset_baseline`; the
        reference backend never edits another backend instance.
        """

        for name, value in overrides.items():
            if name not in self._params:
                raise ReferenceBackendError(f"unknown parameter {name!r}")
            current = self._params[name]
            candidate = np.asarray(value, dtype=self._np_dtype)
            if candidate.shape != current.shape:
                raise ValueError(
                    f"parameter {name!r} shape {candidate.shape} != {current.shape}"
                )
            if not np.all(np.isfinite(candidate)):
                raise ValueError(f"parameter {name!r} override contains non-finite values")
            self._params[name] = np.array(candidate, copy=True)

    def clone(self, *, include_adapters: bool = False) -> ReferenceTransformer:
        """Create an independent backend with copied weights (base stays untouched)."""

        clone = ReferenceTransformer(self._config)
        clone._params = {
            key: np.array(value, copy=True) for key, value in self._params.items()
        }
        clone._baseline_params = {
            key: np.array(value, copy=True) for key, value in self._params.items()
        }
        if include_adapters:
            for adapter_id in self._active_adapter_ids:
                adapter = self._adapters[adapter_id]
                clone._adapters[adapter_id] = LoRAAdapter(
                    spec=adapter.spec,
                    a={key: np.array(val, copy=True) for key, val in adapter.a.items()},
                    b={key: np.array(val, copy=True) for key, val in adapter.b.items()},
                )
                clone._active_adapter_ids.append(adapter_id)
        return clone

    # --------------------------------------------------------------- adapters

    def attach_adapter(
        self,
        spec: AdapterSpec,
        *,
        a: Mapping[str, FloatArray] | None = None,
        b: Mapping[str, FloatArray] | None = None,
        activate: bool = True,
    ) -> LoRAAdapter:
        """Attach a LoRA adapter to this backend without modifying base weights."""

        self._check_disabled_capability("adapter_load_reset")
        if spec.adapter_id in self._adapters:
            raise AdapterValidationError(
                f"adapter {spec.adapter_id!r} is already attached"
            )
        if a is None and b is None:
            adapter = create_lora_adapter(spec, self._config)
        else:
            if a is None or b is None:
                raise AdapterValidationError("provide both A and B matrices or neither")
            typed_a = {
                key: cast(FloatArray, np.asarray(value, dtype=self._np_dtype))
                for key, value in a.items()
            }
            typed_b = {
                key: cast(FloatArray, np.asarray(value, dtype=self._np_dtype))
                for key, value in b.items()
            }
            adapter = LoRAAdapter(spec=spec, a=typed_a, b=typed_b)
            adapter.validate_against(self._config)
        self._adapters[spec.adapter_id] = adapter
        if activate:
            self._active_adapter_ids.append(spec.adapter_id)
        return adapter

    def adapter(self, adapter_id: str) -> LoRAAdapter:
        """Attached adapter by id."""

        if adapter_id not in self._adapters:
            raise KeyError(f"no adapter {adapter_id!r} is attached")
        return self._adapters[adapter_id]

    def set_active_adapters(self, adapter_ids: Sequence[str]) -> None:
        """Select which attached adapters are active (order is significant)."""

        for adapter_id in adapter_ids:
            if adapter_id not in self._adapters:
                raise KeyError(f"no adapter {adapter_id!r} is attached")
        if len(set(adapter_ids)) != len(adapter_ids):
            raise ValueError("active adapter ids must be unique")
        self._active_adapter_ids = list(adapter_ids)

    def detach_adapter(self, adapter_id: str) -> None:
        """Remove one adapter; other adapters and base weights remain intact."""

        self._check_disabled_capability("adapter_load_reset")
        if adapter_id not in self._adapters:
            raise KeyError(f"no adapter {adapter_id!r} is attached")
        del self._adapters[adapter_id]
        self._active_adapter_ids = [
            active for active in self._active_adapter_ids if active != adapter_id
        ]

    def reset_adapters(self) -> None:
        """Detach every adapter and restore baseline forward behaviour."""

        self._check_disabled_capability("adapter_load_reset")
        self._adapters.clear()
        self._active_adapter_ids.clear()

    def merge_adapter(self, adapter_id: str) -> ReferenceTransformer:
        """Return a cloned backend with one adapter baked into copied weights."""

        self._check_disabled_capability("adapter_load_reset")
        if adapter_id not in self._adapters:
            raise KeyError(f"no adapter {adapter_id!r} is attached")
        adapter = self._adapters[adapter_id]
        clone = self.clone()
        for key in sorted(adapter.a):
            layer, module = _split_module_key(key)
            param_key = self._linear_param_key(layer, module)
            weight = clone._params[param_key]
            delta = adapter.scale * (adapter.a[key] @ adapter.b[key])
            clone._params[param_key] = cast(
                FloatArray, (weight + delta).astype(self._np_dtype, copy=False)
            )
        return clone

    def _active_adapters(self) -> tuple[LoRAAdapter, ...]:
        return tuple(self._adapters[adapter_id] for adapter_id in self._active_adapter_ids)

    def _linear_param_key(self, layer: int, module: str) -> str:
        if module in {"attn.w_q", "attn.w_k", "attn.w_v", "attn.w_o"}:
            return f"blocks.{layer}.{module}"
        if module in {"mlp.fc1", "mlp.fc2", "mlp.gate", "mlp.up", "mlp.down"}:
            return f"blocks.{layer}.{module}"
        raise AdapterValidationError(f"unknown projection module {module!r}")

    def _effective_weights(self, adapters: Sequence[LoRAAdapter]) -> dict[str, FloatArray]:
        weights = {key: np.array(value, copy=True) for key, value in self._params.items()}
        for adapter in adapters:
            for key, a_matrix in adapter.a.items():
                layer, module = _split_module_key(key)
                param_key = self._linear_param_key(layer, module)
                delta = adapter.scale * (a_matrix @ adapter.b[key])
                weights[param_key] = cast(
                    FloatArray,
                    (weights[param_key] + delta).astype(self._np_dtype, copy=False),
                )
        return weights

    # ---------------------------------------------------------------- forward

    def _normalize_inputs(
        self,
        token_ids: IntArray | Sequence[int] | Sequence[Sequence[int]],
        positions: Sequence[int] | None,
    ) -> tuple[IntArray, tuple[int, ...]]:
        if isinstance(token_ids, np.ndarray):
            ids = np.asarray(token_ids, dtype=np.int64)
        else:
            raw = list(token_ids)
            if raw and isinstance(raw[0], Sequence) and not isinstance(raw[0], (str, bytes)):
                ids = np.asarray(raw, dtype=np.int64)
            else:
                ids = np.asarray([raw], dtype=np.int64)
        if ids.ndim == 1:
            ids = ids.reshape(1, -1)
        if ids.ndim != 2 or ids.shape[1] < 1:
            raise ValueError("token_ids must have shape (seq,) or (batch, seq)")
        if int(np.min(ids)) < 0 or int(np.max(ids)) >= self._config.vocab_size:
            raise ValueError("token id outside model vocabulary")
        seq_len = int(ids.shape[1])
        if seq_len > self._config.max_seq_len:
            raise SequenceLengthError(
                f"sequence length {seq_len} exceeds max_seq_len {self._config.max_seq_len}"
            )
        if positions is None:
            resolved = tuple(range(seq_len))
        else:
            resolved = tuple(int(pos) for pos in positions)
            if len(resolved) != seq_len:
                raise ValueError("positions length must equal sequence length")
            if tuple(sorted(set(resolved))) != resolved:
                raise ValueError("positions must be strictly increasing")
            if any(pos < 0 or pos >= self._config.max_seq_len for pos in resolved):
                raise SequenceLengthError("position outside [0, max_seq_len)")
        return ids, resolved

    def _validate_edits(
        self,
        edits: Sequence[ActivationEdit],
        positions: tuple[int, ...],
    ) -> _EditPlan:
        allowed_sites = set(activatable_sites(self._config))
        plan: dict[str, list[ActivationEdit]] = {}
        position_to_local = {pos: index for index, pos in enumerate(positions)}
        for edit in edits:
            if edit.site not in allowed_sites:
                raise ActivationSiteError(f"unknown activation site {edit.site!r}")
            if _is_pattern_site(edit.site) and edit.op is not EditOp.NOOP:
                raise ActivationSiteError(
                    f"site {edit.site!r} is read-only; attention-pattern edits are not "
                    "supported by the reference backend"
                )
            if edit.positions is not None:
                missing = [
                    pos for pos in edit.positions if pos not in position_to_local
                ]
                if missing:
                    raise ActivationSiteError(
                        f"edit at {edit.site!r} targets positions {missing} outside this "
                        "forward pass; invalidate and recompute the affected suffix first"
                    )
            plan.setdefault(edit.site, []).append(edit)
        return _EditPlan(by_site=plan)

    def _edit_selection_mask(
        self,
        edit: ActivationEdit,
        *,
        batch_size: int,
        local_seq: int,
        positions: tuple[int, ...],
        dtype: np.dtype[Any],
    ) -> BoolArray:
        if edit.positions is None:
            return np.ones((1, local_seq, 1), dtype=np.bool_)
        mask = np.zeros((1, local_seq, 1), dtype=np.bool_)
        pos_to_local = {pos: index for index, pos in enumerate(positions)}
        for pos in edit.positions:
            mask[0, pos_to_local[pos], 0] = True
        return mask

    def _apply_edit(
        self,
        edit: ActivationEdit,
        activation: FloatArray,
        *,
        positions: tuple[int, ...],
    ) -> FloatArray:
        if edit.op is EditOp.NOOP:
            return activation
        mask = self._edit_selection_mask(
            edit,
            batch_size=int(activation.shape[0]),
            local_seq=int(activation.shape[1]),
            positions=positions,
            dtype=self._np_dtype,
        )
        if edit.op is EditOp.ADD:
            assert edit.tensor is not None
            delta = np.broadcast_to(
                edit.tensor.astype(self._np_dtype, copy=False), activation.shape
            )
            return cast(
                FloatArray,
                np.where(mask, activation + delta, activation),
            )
        if edit.op is EditOp.REPLACE:
            assert edit.tensor is not None
            replacement = np.broadcast_to(
                edit.tensor.astype(self._np_dtype, copy=False), activation.shape
            )
            return cast(FloatArray, np.where(mask, replacement, activation))
        if edit.op is EditOp.ZERO:
            zeros = np.zeros_like(activation)
            return cast(FloatArray, np.where(mask, zeros, activation))
        if edit.op is EditOp.SCALE:
            scaled = activation * edit.scale
            return cast(FloatArray, np.where(mask, scaled, activation))
        raise ActivationSiteError(f"unsupported edit op {edit.op!r}")

    def _apply_site_edits(
        self,
        plan: _EditPlan,
        site: str,
        activation: FloatArray,
        *,
        positions: tuple[int, ...],
    ) -> FloatArray:
        current = activation
        for edit in plan.get(site):
            current = self._apply_edit(edit, current, positions=positions)
        return current

    def _linear(
        self,
        x: FloatArray,
        weight: FloatArray,
    ) -> FloatArray:
        return cast(FloatArray, x @ weight)

    def _forward_impl(
        self,
        token_ids: IntArray | Sequence[int] | Sequence[Sequence[int]],
        positions: Sequence[int] | None,
        *,
        kv_cache: KVCacheState | None,
        return_cache: bool,
        taps: Sequence[str],
        edits: Sequence[ActivationEdit],
        constraint: TokenConstraint | None,
        capture_for_backward: bool,
    ) -> tuple[ForwardResult, _ForwardTrace | None]:
        config = self._config
        dtype = self._np_dtype
        ids, resolved_positions = self._normalize_inputs(token_ids, positions)
        batch_size, seq_len = int(ids.shape[0]), int(ids.shape[1])
        if kv_cache is not None:
            if kv_cache.dtype is not config.dtype:
                raise ValueError("KV cache dtype does not match backend dtype")
            if kv_cache.layer_count != config.n_layers:
                raise ValueError("KV cache layer count does not match backend")
            if kv_cache.batch_size != batch_size:
                raise ValueError("KV cache batch size does not match input batch")
            if kv_cache.n_heads != config.n_heads or kv_cache.head_dim != config.head_dim:
                raise ValueError("KV cache head shape does not match backend")
            if not kv_cache.is_empty and kv_cache.positions[-1] >= resolved_positions[0]:
                raise ValueError(
                    "new token positions must be strictly after cached positions; "
                    "invalidate the edited suffix before recomputing"
                )
        allowed_sites = set(activatable_sites(config))
        requested_taps = tuple(dict.fromkeys(taps))
        for site in requested_taps:
            if site not in allowed_sites:
                raise ActivationSiteError(f"unknown activation tap site {site!r}")
        edit_plan = self._validate_edits(edits, resolved_positions)
        adapters = self._active_adapters()
        weights = self._effective_weights(adapters)

        key_positions: tuple[int, ...] = (
            (kv_cache.positions if kv_cache is not None else ()) + resolved_positions
        )
        cache_len = kv_cache.seq_len if kv_cache is not None else 0
        total_len = cache_len + seq_len
        # mask shape (seq_len, total_len) for each query position
        mask = np.zeros((seq_len, total_len), dtype=np.bool_)
        for q_index, q_pos in enumerate(resolved_positions):
            for k_index, k_pos in enumerate(key_positions):
                if k_pos <= q_pos:
                    mask[q_index, k_index] = True

        # Embeddings
        wte = weights["wte"]
        wpe = weights["wpe"]
        if not np.all(np.isfinite(wte)) or not np.all(np.isfinite(wpe)):
            raise ReferenceBackendError("non-finite embedding weights")
        input_embedding = cast(
            FloatArray,
            (wte[ids] + wpe[np.asarray(resolved_positions, dtype=np.int64)][None, :, :]).astype(
                dtype, copy=False
            ),
        )
        h = self._apply_site_edits(
            edit_plan, "embedding", input_embedding, positions=resolved_positions
        )
        taps_out: dict[str, FloatArray] = {}
        if "embedding" in requested_taps:
            taps_out["embedding"] = np.array(h, copy=True)

        layer_traces: list[_LayerTrace] = []
        new_k_layers: list[FloatArray] = []
        new_v_layers: list[FloatArray] = []
        for layer_index in range(config.n_layers):
            prefix = f"blocks.{layer_index}"
            resid_pre_raw = h
            resid_pre = self._apply_site_edits(
                edit_plan,
                f"{prefix}.resid_pre",
                resid_pre_raw,
                positions=resolved_positions,
            )
            if f"{prefix}.resid_pre" in requested_taps:
                taps_out[f"{prefix}.resid_pre"] = np.array(resid_pre, copy=True)
            ln1_out_raw = _layernorm_forward(
                resid_pre,
                weights[f"{prefix}.ln1.weight"],
                weights[f"{prefix}.ln1.bias"],
                config.layer_norm_eps,
            )
            ln1_out = self._apply_site_edits(
                edit_plan,
                f"{prefix}.ln1_out",
                ln1_out_raw,
                positions=resolved_positions,
            )
            if f"{prefix}.ln1_out" in requested_taps:
                taps_out[f"{prefix}.ln1_out"] = np.array(ln1_out, copy=True)

            q_flat = self._linear(ln1_out, weights[f"{prefix}.attn.w_q"])
            k_flat = self._linear(ln1_out, weights[f"{prefix}.attn.w_k"])
            v_flat = self._linear(ln1_out, weights[f"{prefix}.attn.w_v"])
            q = (
                q_flat.reshape(batch_size, seq_len, config.n_heads, config.head_dim)
                .transpose(0, 2, 1, 3)
            )
            k_new = (
                k_flat.reshape(batch_size, seq_len, config.n_heads, config.head_dim)
                .transpose(0, 2, 1, 3)
            )
            v_new = (
                v_flat.reshape(batch_size, seq_len, config.n_heads, config.head_dim)
                .transpose(0, 2, 1, 3)
            )
            if kv_cache is not None and kv_cache.seq_len > 0:
                k_full = np.concatenate([kv_cache.k[layer_index], k_new], axis=2)
                v_full = np.concatenate([kv_cache.v[layer_index], v_new], axis=2)
            else:
                k_full = k_new
                v_full = v_new
            scores = np.einsum("bhqd,bhkd->bhqk", q, k_full) / math.sqrt(config.head_dim)
            pattern = _softmax_forward_masked(scores, mask[None, None, :, :])
            attn_heads = np.einsum("bhqk,bhkd->bhqd", pattern, v_full)
            attn_concat = cast(
                FloatArray,
                attn_heads.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, config.d_model),
            )
            attn_out_raw = self._linear(attn_concat, weights[f"{prefix}.attn.w_o"])
            attn_out = self._apply_site_edits(
                edit_plan,
                f"{prefix}.attn_out",
                attn_out_raw,
                positions=resolved_positions,
            )
            if f"{prefix}.attn_pattern" in requested_taps:
                taps_out[f"{prefix}.attn_pattern"] = np.array(pattern, copy=True)
            if f"{prefix}.attn_out" in requested_taps:
                taps_out[f"{prefix}.attn_out"] = np.array(attn_out, copy=True)

            resid_mid_raw = cast(FloatArray, resid_pre + attn_out)
            resid_mid = self._apply_site_edits(
                edit_plan,
                f"{prefix}.resid_mid",
                resid_mid_raw,
                positions=resolved_positions,
            )
            if f"{prefix}.resid_mid" in requested_taps:
                taps_out[f"{prefix}.resid_mid"] = np.array(resid_mid, copy=True)
            ln2_out_raw = _layernorm_forward(
                resid_mid,
                weights[f"{prefix}.ln2.weight"],
                weights[f"{prefix}.ln2.bias"],
                config.layer_norm_eps,
            )
            ln2_out = self._apply_site_edits(
                edit_plan,
                f"{prefix}.ln2_out",
                ln2_out_raw,
                positions=resolved_positions,
            )
            if f"{prefix}.ln2_out" in requested_taps:
                taps_out[f"{prefix}.ln2_out"] = np.array(ln2_out, copy=True)

            mlp_gelu_tanh: FloatArray | None = None
            mlp_up: FloatArray | None = None
            if config.mlp_activation is MLPActivation.GELU:
                mlp_hidden = self._linear(ln2_out, weights[f"{prefix}.mlp.fc1"])
                mlp_activation, mlp_tanh = _gelu_forward(mlp_hidden)
                mlp_gelu_tanh = mlp_tanh
                mlp_out_raw = self._linear(mlp_activation, weights[f"{prefix}.mlp.fc2"])
            else:
                gate_pre = self._linear(ln2_out, weights[f"{prefix}.mlp.gate"])
                up = self._linear(ln2_out, weights[f"{prefix}.mlp.up"])
                silu_gate, _ = _silu_forward(gate_pre)
                mlp_hidden = gate_pre
                mlp_activation = cast(FloatArray, silu_gate * up)
                mlp_out_raw = self._linear(mlp_activation, weights[f"{prefix}.mlp.down"])
                mlp_up = up
            mlp_out = self._apply_site_edits(
                edit_plan,
                f"{prefix}.mlp_out",
                mlp_out_raw,
                positions=resolved_positions,
            )
            if f"{prefix}.mlp_out" in requested_taps:
                taps_out[f"{prefix}.mlp_out"] = np.array(mlp_out, copy=True)
            resid_post_raw = cast(FloatArray, resid_mid + mlp_out)
            resid_post = self._apply_site_edits(
                edit_plan,
                f"{prefix}.resid_post",
                resid_post_raw,
                positions=resolved_positions,
            )
            if f"{prefix}.resid_post" in requested_taps:
                taps_out[f"{prefix}.resid_post"] = np.array(resid_post, copy=True)
            if capture_for_backward:
                layer_traces.append(
                    _LayerTrace(
                        resid_pre_raw=resid_pre_raw,
                        resid_pre=resid_pre,
                        ln1_in=resid_pre,
                        ln1_out_raw=ln1_out_raw,
                        ln1_out=ln1_out,
                        q=cast(FloatArray, q),
                        k=k_new,
                        v=v_new,
                        pattern=pattern,
                        attn_concat=attn_concat,
                        attn_out_raw=attn_out_raw,
                        attn_out=attn_out,
                        resid_mid_raw=resid_mid_raw,
                        resid_mid=resid_mid,
                        ln2_in=resid_mid,
                        ln2_out_raw=ln2_out_raw,
                        ln2_out=ln2_out,
                        mlp_hidden=mlp_hidden,
                        mlp_gelu_tanh=mlp_gelu_tanh,
                        mlp_up=mlp_up,
                        mlp_out_raw=mlp_out_raw,
                        mlp_out=mlp_out,
                        resid_post_raw=resid_post_raw,
                        resid_post=resid_post,
                    )
                )
            h = resid_post
            if return_cache:
                new_k_layers.append(np.array(k_new, copy=True))
                new_v_layers.append(np.array(v_new, copy=True))

        final_out_raw = _layernorm_forward(
            h,
            weights["ln_final.weight"],
            weights["ln_final.bias"],
            config.layer_norm_eps,
        )
        final_out = self._apply_site_edits(
            edit_plan, "ln_final", final_out_raw, positions=resolved_positions
        )
        if "ln_final" in requested_taps:
            taps_out["ln_final"] = np.array(final_out, copy=True)
        if config.tie_embeddings:
            logits_raw = self._linear(final_out, weights["wte"].T)
        else:
            logits_raw = self._linear(final_out, weights["lm_head.weight"])
        if constraint is not None:
            allowed = constraint.resolve_mask(config.vocab_size)
            constrained = cast(
                FloatArray,
                np.where(allowed[None, None, :], logits_raw, -np.inf),
            )
        else:
            constrained = np.array(logits_raw, copy=True)
        out_cache: KVCacheState | None = None
        if return_cache:
            if kv_cache is not None and kv_cache.seq_len > 0:
                combined_k = tuple(
                    np.concatenate([kv_cache.k[i], new_k_layers[i]], axis=2)
                    for i in range(config.n_layers)
                )
                combined_v = tuple(
                    np.concatenate([kv_cache.v[i], new_v_layers[i]], axis=2)
                    for i in range(config.n_layers)
                )
            else:
                combined_k = tuple(new_k_layers)
                combined_v = tuple(new_v_layers)
            out_cache = KVCacheState(
                k=tuple(cast(FloatArray, layer) for layer in combined_k),
                v=tuple(cast(FloatArray, layer) for layer in combined_v),
                positions=key_positions,
                dtype=config.dtype,
            )
        result = ForwardResult(
            token_ids=ids,
            positions=resolved_positions,
            raw_logits=logits_raw,
            constrained_logits=constrained,
            constraint_applied=constraint is not None,
            taps=taps_out,
            kv_cache=out_cache,
            dtype=config.dtype,
            adapter_ids=self.active_adapter_ids,
            adapter_hash=self.active_adapter_hash,
            weights_sha256=self.base_weights_sha256,
        )
        trace: _ForwardTrace | None = None
        if capture_for_backward:
            trace = _ForwardTrace(
                result_logits=logits_raw,
                input_embedding=input_embedding,
                layers=layer_traces,
                final_in=h,
                final_out_raw=final_out_raw,
                final_out=final_out,
                mask=mask,
                local_positions=resolved_positions,
                key_positions=key_positions,
                model_ids=ids,
            )
        return result, trace

    def forward(
        self,
        token_ids: IntArray | Sequence[int] | Sequence[Sequence[int]],
        *,
        positions: Sequence[int] | None = None,
        kv_cache: KVCacheState | None = None,
        return_cache: bool = False,
        taps: Sequence[str] = (),
        edits: Sequence[ActivationEdit] = (),
        constraint: TokenConstraint | None = None,
    ) -> ForwardResult:
        """Run a real forward pass, optionally continuing a bound KV cache."""

        self._check_disabled_capability("raw_logits")
        if constraint is not None:
            self._check_disabled_capability("constrained_logits")
        if taps:
            self._check_disabled_capability("activation_tap")
        if edits:
            self._check_disabled_capability("activation_edit")
        if kv_cache is not None or return_cache:
            self._check_disabled_capability("kv_fork_edit")
        result, _ = self._forward_impl(
            token_ids,
            positions,
            kv_cache=kv_cache,
            return_cache=return_cache,
            taps=taps,
            edits=edits,
            constraint=constraint,
            capture_for_backward=False,
        )
        return result

    # ------------------------------------------------------------- generation

    def generate_greedy(
        self,
        prompt_token_ids: Sequence[int],
        max_new_tokens: int,
        *,
        constraint: TokenConstraint | None = None,
        stop_on_eos: bool = True,
    ) -> GreedyGenerationResult:
        """Greedy continuation from prompt/assistant-prefix tokens using a real KV cache."""

        self._check_disabled_capability("assistant_prefix_continuation")
        if max_new_tokens < 0 or max_new_tokens > self._config.max_seq_len:
            raise ValueError("max_new_tokens out of range")
        if not prompt_token_ids:
            raise ValueError("prompt_token_ids must be non-empty")
        prompt_tuple = tuple(int(token) for token in prompt_token_ids)
        if len(prompt_tuple) > self._config.max_seq_len:
            raise SequenceLengthError("prompt exceeds max_seq_len")
        prefill = self.forward(
            prompt_tuple,
            return_cache=True,
            constraint=constraint,
        )
        assert prefill.kv_cache is not None
        cache = prefill.kv_cache
        generated: list[int] = []
        if max_new_tokens > 0:
            next_logits = prefill.next_token_logits(constrained=constraint is not None)
            for step in range(max_new_tokens):
                token = int(np.argmax(next_logits[0]))
                if stop_on_eos and token == EOS_TOKEN_ID:
                    break
                generated.append(token)
                if step == max_new_tokens - 1:
                    break
                next_pos = len(prompt_tuple) + step
                if next_pos >= self._config.max_seq_len:
                    break
                step_result = self.forward(
                    (token,),
                    positions=(next_pos,),
                    kv_cache=cache,
                    return_cache=True,
                    constraint=constraint,
                )
                assert step_result.kv_cache is not None
                cache = step_result.kv_cache
                next_logits = step_result.next_token_logits(
                    constrained=constraint is not None
                )
        return GreedyGenerationResult(
            prompt_token_ids=prompt_tuple,
            generated_token_ids=tuple(generated),
            generated_text=self._tokenizer.decode_bytes_only(generated),
            full_token_ids=prompt_tuple + tuple(generated),
            adapter_ids=self.active_adapter_ids,
        )

    # --------------------------------------------------------------- gradients

    def gradient_context(
        self,
        *,
        taps: Sequence[str] = (),
        constraint: TokenConstraint | None = None,
    ) -> GradientContext:
        """Open an isolated analytical gradient context for this backend."""

        return GradientContext(self, taps=taps, constraint=constraint)

    def backward_from_logits(
        self,
        token_ids: IntArray | Sequence[int] | Sequence[Sequence[int]],
        upstream_logit_grads: FloatArray,
        *,
        positions: Sequence[int] | None = None,
        taps: Sequence[str] = (),
        constraint: TokenConstraint | None = None,
    ) -> GradientResult:
        """Convenience one-shot gradient for the linear objective ``<dlogits, logits>``."""

        with self.gradient_context(taps=taps, constraint=constraint) as context:
            return context.backward_from_logits(
                token_ids, upstream_logit_grads, positions=positions
            )

    # -------------------------------------------------------------- checkpoint

    def save_checkpoint(
        self,
        directory: Path | str,
        *,
        extra_metadata: Mapping[str, str] | None = None,
    ) -> CheckpointManifest:
        """Write weights + manifest + SHA-256 digests to ``directory``."""

        self._check_disabled_capability("checkpoint_save_load")
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        weights_path = root / "weights.npz"
        arrays: dict[str, Any] = {
            key: np.ascontiguousarray(value) for key, value in sorted(self._params.items())
        }
        np.savez(weights_path, **arrays)
        digest = weights_digest(self._params)
        file_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        array_hashes = {
            key: _canonical_array_digest(key, value) for key, value in self._params.items()
        }
        architecture: dict[str, Any] = self._config.model_dump(mode="json")
        manifest = CheckpointManifest(
            checkpoint_id=self._config.checkpoint_id,
            checkpoint_revision=self._config.checkpoint_revision,
            architecture=architecture,
            weights_sha256=digest,
            file_sha256=file_sha,
            array_sha256=array_hashes,
        )
        manifest_payload: dict[str, Any] = {
            "checkpoint_id": manifest.checkpoint_id,
            "checkpoint_revision": manifest.checkpoint_revision,
            "architecture": manifest.architecture,
            "weights_sha256": manifest.weights_sha256,
            "file_sha256": manifest.file_sha256,
            "array_sha256": manifest.array_sha256,
            "schema_version": manifest.schema_version,
            "extra_metadata": dict(extra_metadata or {}),
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest_payload, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return manifest

    @classmethod
    def load_checkpoint(
        cls,
        directory: Path | str,
        *,
        expected_weights_sha256: str | None = None,
    ) -> ReferenceTransformer:
        """Load and verify a checkpoint directory; raises on any hash mismatch."""

        root = Path(directory)
        manifest_path = root / "manifest.json"
        weights_path = root / "weights.npz"
        if not manifest_path.is_file() or not weights_path.is_file():
            raise CheckpointIntegrityError(
                f"checkpoint directory {str(root)!r} is missing manifest.json or weights.npz"
            )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointIntegrityError(f"cannot read checkpoint manifest: {exc}") from exc
        if not isinstance(manifest, dict):
            raise CheckpointIntegrityError("checkpoint manifest is not a JSON object")
        architecture = manifest.get("architecture")
        if not isinstance(architecture, dict):
            raise CheckpointIntegrityError("checkpoint manifest has no architecture")
        try:
            normalized_architecture = dict(architecture)
            normalized_architecture["dtype"] = ResearchDtype(str(architecture["dtype"]))
            normalized_architecture["mlp_activation"] = MLPActivation(
                str(architecture["mlp_activation"])
            )
            disabled = architecture.get("disabled_capabilities", ())
            if not isinstance(disabled, (list, tuple)):
                raise ValueError("disabled_capabilities must be a list")
            normalized_architecture["disabled_capabilities"] = tuple(str(item) for item in disabled)
            config = ReferenceTransformerConfig.model_validate(normalized_architecture)
        except Exception as exc:
            raise CheckpointIntegrityError(f"invalid checkpoint architecture: {exc}") from exc
        file_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        if manifest.get("file_sha256") != file_sha:
            raise CheckpointIntegrityError("checkpoint weights file SHA-256 mismatch")
        try:
            loaded_npz = np.load(weights_path, allow_pickle=False)
            raw_arrays = {key: loaded_npz[key] for key in loaded_npz.files}
        except Exception as exc:
            raise CheckpointIntegrityError(f"cannot load checkpoint weights: {exc}") from exc
        backend = cls(config)
        expected_keys = set(backend._params)
        if set(raw_arrays) != expected_keys:
            raise CheckpointIntegrityError(
                "checkpoint parameter keys do not match architecture"
            )
        params: dict[str, FloatArray] = {}
        for key in sorted(raw_arrays):
            value = np.asarray(raw_arrays[key], dtype=config.np_dtype)
            if value.shape != backend._params[key].shape:
                raise CheckpointIntegrityError(
                    f"checkpoint parameter {key!r} shape mismatch"
                )
            params[key] = array_contiguous_float(value)
        digest = weights_digest(params)
        if manifest.get("weights_sha256") != digest:
            raise CheckpointIntegrityError("checkpoint weights SHA-256 mismatch")
        if expected_weights_sha256 is not None and digest != expected_weights_sha256:
            raise CheckpointIntegrityError(
                "checkpoint does not match expected weights SHA-256"
            )
        array_hashes = manifest.get("array_sha256")
        if not isinstance(array_hashes, dict):
            raise CheckpointIntegrityError("checkpoint manifest has no array hashes")
        for key, value in params.items():
            if array_hashes.get(key) != _canonical_array_digest(key, value):
                raise CheckpointIntegrityError(
                    f"checkpoint parameter {key!r} digest mismatch"
                )
        backend._params = params
        backend._baseline_params = {
            key: np.array(value, copy=True) for key, value in params.items()
        }
        return backend


def array_contiguous_float(value: npt.NDArray[Any]) -> FloatArray:
    """Normalize a loaded array to a C-contiguous floating array."""

    return cast(FloatArray, np.ascontiguousarray(value))


# ------------------------------------------------------------------ gradients


class GradientContext:
    """Exact analytical reverse-mode backpropagation for the reference backend.

    The context captures one forward graph per call and runs manual reverse-mode
    differentiation through embeddings, layer norms, causal attention, GELU or
    SwiGLU MLPs, residual paths, activation edits and LoRA adapters. Passing it
    as a context manager calls :meth:`close` even if the caller raises.
    """

    def __init__(
        self,
        backend: ReferenceTransformer,
        *,
        taps: Sequence[str] = (),
        constraint: TokenConstraint | None = None,
    ) -> None:
        self._backend = backend
        self._taps = tuple(dict.fromkeys(taps))
        self._constraint = constraint
        self._closed = False
        self._active = False
        allowed_sites = set(activatable_sites(backend.config))
        for site in self._taps:
            if site not in allowed_sites:
                raise ActivationSiteError(f"unknown activation gradient site {site!r}")

    @property
    def closed(self) -> bool:
        """Whether this context has been closed."""

        return self._closed

    @property
    def active(self) -> bool:
        """Whether a backward call is currently executing."""

        return self._active

    def __enter__(self) -> GradientContext:
        if self._closed:
            raise GradientContextClosedError("gradient context is already closed")
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Close this gradient context; later calls fail closed."""

        self._closed = True
        self._active = False

    def _require_open(self) -> None:
        if self._closed:
            raise GradientContextClosedError("gradient context is closed")
        if self._active:
            raise ReferenceBackendError("gradient context is not reentrant")
        self._backend._check_disabled_capability("backward_gradient")

    def _prepare(
        self,
        token_ids: IntArray | Sequence[int] | Sequence[Sequence[int]],
        positions: Sequence[int] | None,
    ) -> tuple[ForwardResult, _ForwardTrace]:
        backend = self._backend
        ids = np.asarray(
            token_ids if isinstance(token_ids, np.ndarray) else list(token_ids),
            dtype=np.int64,
        )
        result, trace = backend._forward_impl(
            ids,
            tuple(positions) if positions is not None else None,
            kv_cache=None,
            return_cache=False,
            taps=self._taps,
            edits=(),
            constraint=self._constraint,
            capture_for_backward=True,
        )
        assert trace is not None
        return result, trace

    def backward_from_logits(
        self,
        token_ids: IntArray | Sequence[int] | Sequence[Sequence[int]],
        upstream_logit_grads: FloatArray,
        *,
        positions: Sequence[int] | None = None,
    ) -> GradientResult:
        """Compute exact gradients for ``loss = sum(upstream * raw_logits)``."""

        self._require_open()
        self._active = True
        try:
            result, trace = self._prepare(token_ids, positions)
            upstream = np.asarray(upstream_logit_grads, dtype=self._backend.config.np_dtype)
            if upstream.shape != result.raw_logits.shape:
                raise ValueError(
                    f"upstream gradient shape {upstream.shape} != logits shape "
                    f"{result.raw_logits.shape}"
                )
            loss = float(np.sum(upstream * result.raw_logits))
            d_raw = upstream
            if self._constraint is not None:
                allowed = self._constraint.resolve_mask(self._backend.config.vocab_size)
                d_raw = np.where(allowed[None, None, :], d_raw, 0.0)
            return self._backward(trace, cast(FloatArray, d_raw), loss)
        finally:
            self._active = False

    def backward_cross_entropy(
        self,
        token_ids: IntArray | Sequence[int] | Sequence[Sequence[int]],
        target_ids: IntArray | Sequence[int] | Sequence[Sequence[int]],
        *,
        positions: Sequence[int] | None = None,
        position_mask: BoolArray | None = None,
    ) -> GradientResult:
        """Compute exact cross-entropy gradients averaged over active positions."""

        self._require_open()
        self._active = True
        try:
            result, trace = self._prepare(token_ids, positions)
            logits = result.raw_logits
            targets = np.asarray(
                target_ids if isinstance(target_ids, np.ndarray) else list(target_ids),
                dtype=np.int64,
            )
            if targets.ndim == 1:
                targets = targets.reshape(1, -1)
            if targets.shape != logits.shape[:2]:
                raise ValueError("target_ids shape must match (batch, seq)")
            if position_mask is None:
                mask = np.ones(logits.shape[:2], dtype=np.bool_)
            else:
                mask = np.asarray(position_mask, dtype=np.bool_)
                if mask.shape != logits.shape[:2]:
                    raise ValueError("position_mask shape must match (batch, seq)")
            count = int(np.sum(mask))
            if count == 0:
                raise ValueError("cross-entropy mask selects zero positions")
            # Stable softmax / log-sum-exp
            max_logits = np.max(logits, axis=-1, keepdims=True)
            shifted = logits - max_logits
            exp_logits = np.exp(shifted)
            sum_exp = np.sum(exp_logits, axis=-1, keepdims=True)
            probs = exp_logits / sum_exp
            safe_targets = np.where(mask, targets, 0)
            gathered = np.take_along_axis(logits, safe_targets[:, :, None], axis=-1)[
                :, :, 0
            ]
            log_z = max_logits[:, :, 0] + np.log(sum_exp[:, :, 0])
            loss = float(np.sum((log_z - gathered) * mask) / count)
            dlogits = probs.copy()
            batch_idx = np.arange(targets.shape[0])[:, None]
            seq_idx = np.arange(targets.shape[1])[None, :]
            dlogits[batch_idx, seq_idx, safe_targets] -= 1.0
            dlogits = np.where(
                mask[:, :, None], dlogits / count, 0.0
            ).astype(self._backend.config.np_dtype, copy=False)
            if self._constraint is not None:
                allowed = self._constraint.resolve_mask(self._backend.config.vocab_size)
                dlogits = np.where(allowed[None, None, :], dlogits, 0.0)
            return self._backward(trace, cast(FloatArray, dlogits), loss)
        finally:
            self._active = False

    # ---------------------------------------------------------- reverse mode

    def _backward(
        self,
        trace: _ForwardTrace,
        d_logits: FloatArray,
        loss: float,
    ) -> GradientResult:
        backend = self._backend
        config = backend.config
        dtype = backend._np_dtype
        adapters = backend._active_adapters()
        weights = backend._effective_weights(adapters)
        grad_params: dict[str, FloatArray] = {
            key: np.zeros_like(value, dtype=dtype) for key, value in weights.items()
        }
        d_weight_eff: dict[str, FloatArray] = {
            key: np.zeros_like(value, dtype=dtype) for key, value in weights.items()
        }
        # Accumulate all linear parameter grads into d_weight_eff; add to grad_params
        # for base params later. For tied embeddings the lm_head is wte.T.
        if config.tie_embeddings:
            # logits = final_out @ wte.T; gradient wrt wte is d_logits.T @ final_out
            d_final = cast(FloatArray, d_logits @ weights["wte"])
            d_wte_lm = cast(
                FloatArray,
                np.einsum("btv,btd->vd", d_logits, trace.final_out),
            )
        else:
            d_final = cast(FloatArray, d_logits @ weights["lm_head.weight"].T)
            d_weight_eff["lm_head.weight"] = cast(
                FloatArray,
                np.einsum("btv,btd->dv", d_logits, trace.final_out),
            )
        d_final_out = d_final
        # Edits are not applied in gradient path (edits=() in _prepare), so final_out
        # == final_out_raw. Chain through final layer norm.
        activation_gradients: dict[str, FloatArray] = {}
        if "ln_final" in self._taps:
            activation_gradients["ln_final"] = np.array(d_final_out, copy=True)
        d_h, d_gamma, d_beta = _layernorm_backward(
            d_final_out,
            trace.final_in,
            weights["ln_final.weight"],
            config.layer_norm_eps,
        )
        d_weight_eff["ln_final.weight"] = d_gamma
        d_weight_eff["ln_final.bias"] = d_beta
        d_resid = d_h
        for layer_index in range(config.n_layers - 1, -1, -1):
            layer = trace.layers[layer_index]
            prefix = f"blocks.{layer_index}"
            if f"{prefix}.resid_post" in self._taps:
                activation_gradients[f"{prefix}.resid_post"] = np.array(d_resid, copy=True)
            # resid_post = resid_mid + mlp_out
            d_resid_post = d_resid
            d_mlp_out = d_resid_post
            if f"{prefix}.mlp_out" in self._taps:
                activation_gradients[f"{prefix}.mlp_out"] = np.array(d_mlp_out, copy=True)
            # MLP backward
            d_ln2_out, mlp_weight_grads = _mlp_backward_impl(
                layer_index, layer, d_mlp_out, weights, config, dtype
            )
            for key, value in mlp_weight_grads.items():
                d_weight_eff[key] = d_weight_eff[key] + value
            if f"{prefix}.ln2_out" in self._taps:
                activation_gradients[f"{prefix}.ln2_out"] = np.array(d_ln2_out, copy=True)
            d_resid_mid_ln2, d_ln2_w, d_ln2_b = _layernorm_backward(
                d_ln2_out,
                layer.ln2_in,
                weights[f"{prefix}.ln2.weight"],
                config.layer_norm_eps,
            )
            d_weight_eff[f"{prefix}.ln2.weight"] = d_ln2_w
            d_weight_eff[f"{prefix}.ln2.bias"] = d_ln2_b
            if f"{prefix}.resid_mid" in self._taps:
                activation_gradients[f"{prefix}.resid_mid"] = np.array(
                    d_resid_mid_ln2 + d_resid_post, copy=True
                )
            # resid_mid = resid_pre + attn_out
            d_resid_mid = d_resid_mid_ln2 + d_resid_post
            d_attn_out = d_resid_mid
            if f"{prefix}.attn_out" in self._taps:
                activation_gradients[f"{prefix}.attn_out"] = np.array(d_attn_out, copy=True)
            d_ln1_out, attn_weight_grads = _attention_backward_impl(
                layer_index, layer, d_attn_out, weights, config, dtype
            )
            for key, value in attn_weight_grads.items():
                d_weight_eff[key] = d_weight_eff[key] + value
            if f"{prefix}.ln1_out" in self._taps:
                activation_gradients[f"{prefix}.ln1_out"] = np.array(d_ln1_out, copy=True)
            d_resid_pre_ln1, d_ln1_w, d_ln1_b = _layernorm_backward(
                d_ln1_out,
                layer.ln1_in,
                weights[f"{prefix}.ln1.weight"],
                config.layer_norm_eps,
            )
            d_weight_eff[f"{prefix}.ln1.weight"] = d_ln1_w
            d_weight_eff[f"{prefix}.ln1.bias"] = d_ln1_b
            d_resid = d_resid_mid + d_resid_pre_ln1
            if f"{prefix}.resid_pre" in self._taps:
                activation_gradients[f"{prefix}.resid_pre"] = np.array(d_resid, copy=True)

        # input embedding gradients
        d_embedding = d_resid
        d_wte = cast(FloatArray, np.zeros_like(weights["wte"], dtype=dtype))
        np.add.at(
            d_wte,
            trace.model_ids.reshape(-1),
            d_embedding.reshape(-1, config.d_model),
        )
        if config.tie_embeddings:
            d_wte = cast(FloatArray, d_wte + d_wte_lm)
        d_wpe = cast(FloatArray, np.zeros_like(weights["wpe"], dtype=dtype))
        for local_index, abs_pos in enumerate(trace.local_positions):
            d_wpe[abs_pos] += np.sum(d_embedding[:, local_index, :], axis=0)
        if "embedding" in self._taps:
            activation_gradients["embedding"] = np.array(d_embedding, copy=True)

        # Combine effective weight gradients into base parameter grads + LoRA grads.
        grad_params = {
            key: cast(FloatArray, np.array(value, copy=True))
            for key, value in d_weight_eff.items()
        }
        if config.tie_embeddings:
            grad_params.pop("lm_head.weight", None)
        grad_params["wte"] = d_wte
        grad_params["wpe"] = d_wpe

        lora_grads: dict[str, dict[str, FloatArray]] = {
            adapter.spec.adapter_id: {} for adapter in adapters
        }

        for adapter in adapters:
            scale = adapter.scale
            for module_key in sorted(adapter.a):
                layer_index, module = _split_module_key(module_key)
                param_key = backend._linear_param_key(layer_index, module)
                g = d_weight_eff[param_key]
                a_matrix = adapter.a[module_key]
                b_matrix = adapter.b[module_key]
                d_a = cast(FloatArray, (scale * (g @ b_matrix.T)).astype(dtype, copy=False))
                d_b = cast(FloatArray, (scale * (a_matrix.T @ g)).astype(dtype, copy=False))
                lora_grads[adapter.spec.adapter_id][f"{module_key}.A"] = d_a
                lora_grads[adapter.spec.adapter_id][f"{module_key}.B"] = d_b

        return GradientResult(
            loss=loss,
            parameter_gradients=grad_params,
            lora_gradients=lora_grads,
            activation_gradients=activation_gradients,
            input_embedding_gradients=d_embedding,
            adapter_ids=tuple(adapter.spec.adapter_id for adapter in adapters),
            weights_sha256=backend.base_weights_sha256,
            dtype=config.dtype,
        )

def _attention_backward_impl(
    layer_index: int,
    layer: _LayerTrace,
    d_attn_out: FloatArray,
    weights: Mapping[str, FloatArray],
    config: ReferenceTransformerConfig,
    dtype: np.dtype[Any],
) -> tuple[FloatArray, dict[str, FloatArray]]:
    prefix = f"blocks.{layer_index}"
    batch_size, seq_len = int(d_attn_out.shape[0]), int(d_attn_out.shape[1])
    d_attn_out = d_attn_out.astype(dtype, copy=False)
    # attn_out = attn_concat @ W_o
    w_o = weights[f"{prefix}.attn.w_o"]
    d_attn_concat = cast(FloatArray, d_attn_out @ w_o.T)
    d_w_o = cast(FloatArray, np.einsum("bti,bto->io", layer.attn_concat, d_attn_out))
    # reshape to heads
    d_attn_heads = (
        d_attn_concat.reshape(batch_size, seq_len, config.n_heads, config.head_dim)
        .transpose(0, 2, 1, 3)
    )
    pattern = layer.pattern
    # attn_heads = pattern @ v ; v is layer.v (new tokens only in gradient context)
    d_v = cast(FloatArray, np.einsum("bhqk,bhqd->bhkd", pattern, d_attn_heads))
    d_pattern = cast(FloatArray, np.einsum("bhqd,bhkd->bhqk", d_attn_heads, layer.v))
    # softmax backward
    dot = np.sum(d_pattern * pattern, axis=-1, keepdims=True)
    d_scores = pattern * (d_pattern - dot)
    d_scores = d_scores / math.sqrt(config.head_dim)
    d_q = cast(FloatArray, np.einsum("bhqk,bhkd->bhqd", d_scores, layer.k))
    d_k = cast(FloatArray, np.einsum("bhqk,bhqd->bhkd", d_scores, layer.q))
    # reshape heads back to (B,T,D)
    d_q_flat = d_q.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, config.d_model)
    d_k_flat = d_k.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, config.d_model)
    d_v_flat = d_v.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, config.d_model)
    w_q = weights[f"{prefix}.attn.w_q"]
    w_k = weights[f"{prefix}.attn.w_k"]
    w_v = weights[f"{prefix}.attn.w_v"]
    x = layer.ln1_out
    d_x = cast(
        FloatArray,
        d_q_flat @ w_q.T + d_k_flat @ w_k.T + d_v_flat @ w_v.T,
    )
    grads: dict[str, FloatArray] = {
        f"{prefix}.attn.w_q": cast(FloatArray, np.einsum("bti,bto->io", x, d_q_flat)),
        f"{prefix}.attn.w_k": cast(FloatArray, np.einsum("bti,bto->io", x, d_k_flat)),
        f"{prefix}.attn.w_v": cast(FloatArray, np.einsum("bti,bto->io", x, d_v_flat)),
        f"{prefix}.attn.w_o": d_w_o,
    }
    return d_x, grads


def _mlp_backward_impl(
    layer_index: int,
    layer: _LayerTrace,
    d_mlp_out: FloatArray,
    weights: Mapping[str, FloatArray],
    config: ReferenceTransformerConfig,
    dtype: np.dtype[Any],
) -> tuple[FloatArray, dict[str, FloatArray]]:
    prefix = f"blocks.{layer_index}"
    d_mlp_out = d_mlp_out.astype(dtype, copy=False)
    x = layer.ln2_out
    if config.mlp_activation is MLPActivation.GELU:
        w2 = weights[f"{prefix}.mlp.fc2"]
        # Recompute activation a = gelu(h) from stored h
        h = layer.mlp_hidden
        a, _ = _gelu_forward(h)
        d_w2 = cast(FloatArray, np.einsum("bti,bto->io", a, d_mlp_out))
        d_a = cast(FloatArray, d_mlp_out @ w2.T)
        assert layer.mlp_gelu_tanh is not None
        d_h = _gelu_backward(d_a, h, layer.mlp_gelu_tanh)
        w1 = weights[f"{prefix}.mlp.fc1"]
        d_x = cast(FloatArray, d_h @ w1.T)
        d_w1 = cast(FloatArray, np.einsum("bti,bto->io", x, d_h))
        return d_x, {
            f"{prefix}.mlp.fc1": d_w1,
            f"{prefix}.mlp.fc2": d_w2,
        }
    # SwiGLU
    gate_pre = layer.mlp_hidden
    up = layer.mlp_up
    assert up is not None
    silu_gate, sigmoid = _silu_forward(gate_pre)
    a = cast(FloatArray, silu_gate * up)
    wd = weights[f"{prefix}.mlp.down"]
    d_wd = cast(FloatArray, np.einsum("bti,bto->io", a, d_mlp_out))
    d_a = cast(FloatArray, d_mlp_out @ wd.T)
    d_up = cast(FloatArray, d_a * silu_gate)
    d_gate_pre = _silu_backward(d_a * up, gate_pre, sigmoid)
    wg = weights[f"{prefix}.mlp.gate"]
    wu = weights[f"{prefix}.mlp.up"]
    d_x = cast(FloatArray, d_gate_pre @ wg.T + d_up @ wu.T)
    d_wg = cast(FloatArray, np.einsum("bti,bto->io", x, d_gate_pre))
    d_wu = cast(FloatArray, np.einsum("bti,bto->io", x, d_up))
    return d_x, {
        f"{prefix}.mlp.gate": d_wg,
        f"{prefix}.mlp.up": d_wu,
        f"{prefix}.mlp.down": d_wd,
    }


__all__ = [
    "ASSISTANT_TOKEN_ID",
    "BOS_TOKEN_ID",
    "BYTE_TOKENIZER",
    "BYTE_VOCAB_SIZE",
    "CHAT_TEMPLATE_HASH",
    "CHAT_TEMPLATE_VERSION",
    "END_TOKEN_ID",
    "EOS_TOKEN_ID",
    "NO_INTERVENTION_SIGNATURE",
    "REFERENCE_BACKEND_ID",
    "REFERENCE_BACKEND_REVISION",
    "REFERENCE_TOKENIZER_ID",
    "SYSTEM_TOKEN_ID",
    "TOKENIZER_VOCAB_SIZE",
    "USER_TOKEN_ID",
    "ActivationEdit",
    "ActivationSiteError",
    "AdapterSpec",
    "AdapterValidationError",
    "ByteTokenizer",
    "ChatMessage",
    "CheckpointIntegrityError",
    "CheckpointManifest",
    "EditOp",
    "ForwardResult",
    "GradientContext",
    "GradientContextClosedError",
    "GradientResult",
    "GreedyGenerationResult",
    "KVCacheState",
    "LoRAAdapter",
    "MLPActivation",
    "PromptEncoding",
    "ReferenceBackendError",
    "ReferenceCapabilityDisabledError",
    "ReferenceTransformer",
    "ReferenceTransformerConfig",
    "SequenceLengthError",
    "TokenConstraint",
    "activatable_sites",
    "array_contiguous_float",
    "canonical_sha256",
    "create_lora_adapter",
    "encode_assistant_prefix_continuation",
    "encode_chat",
    "intervention_signature",
    "weights_digest",
]
