"""MoE router-gate and expert top-k extension (M7·4).

A dense model, including the M5·3 dense reference transformer, can never claim
MoE support: availability stays disabled with the concrete reason code
``architecture_is_dense_not_moe`` and override attempts raise
:class:`MoEArchitectureError`. Real MoE overrides are demonstrated on a genuine
small sparse MoE transformer (:class:`ReferenceMoETransformer`) with real router
gate logits, top-k expert dispatch, expert FFN blocks, load-balance entropy and
exact baseline reset parity. That model is explicitly labeled
``evidence_class="deterministic_reference_moe"`` and never claims real
pretrained MoE verification.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.llm_internals.inspector import (
    CaptureBudget,
    CaptureBudgetSnapshot,
    CaptureRecord,
)
from pip_workbenches.llm_internals.model_math import (
    gelu_forward,
    layernorm_forward,
    softmax_rows,
)
from pip_workbenches.network_extensions.errors import (
    MoEArchitectureError,
)
from pip_workbenches.network_extensions.registry import (
    DENSE_NOT_MOE_REASON,
    ArchitectureSignature,
    ExtensionCompatibility,
    ExtensionKind,
    architecture_for_dense_backend,
    default_extension_registry,
)
from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.parity import (
    ArrayComparison,
    ParityTolerance,
    compare_arrays,
    tolerance_for,
)
from pip_workbenches.session.reference_backend import (
    BYTE_TOKENIZER,
    FloatArray,
    ReferenceTransformer,
    canonical_sha256,
    weights_digest,
)
from pip_workbenches.session.session import ModelSession

MOE_API_VERSION: Final = "m7.4.moe-router-lab.v1"
REFERENCE_MOE_EVIDENCE_CLASS: Final = "deterministic_reference_moe"
MOE_ROUTER_ENTRY_ID: Final = "moe_router_gate"
MOE_EXPERT_TOPK_ENTRY_ID: Final = "moe_expert_topk"


class ReferenceMoEConfig(StrictModel):
    """Architecture and determinism config for the synthetic reference MoE model."""

    checkpoint_id: str = Field(
        default="pip/reference-moe-tiny-numpy", min_length=1, max_length=200
    )
    checkpoint_revision: str = Field(default="m7.4-v1", min_length=1, max_length=128)
    vocab_size: int = Field(default=262, ge=16, le=4_096)
    d_model: int = Field(default=16, ge=8, le=512)
    n_layers: int = Field(default=2, ge=1, le=16)
    n_heads: int = Field(default=2, ge=1, le=32)
    d_ff: int = Field(default=24, ge=8, le=4_096)
    n_experts: int = Field(default=4, ge=2, le=64)
    top_k: int = Field(default=2, ge=1, le=32)
    max_seq_len: int = Field(default=128, ge=4, le=4_096)
    dtype: ResearchDtype = ResearchDtype.FLOAT64
    layer_norm_eps: float = Field(default=1e-5, gt=0.0, le=1e-2)
    init_scale: float = Field(default=0.1, gt=0.0, le=1.0)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _shape_is_valid(self) -> ReferenceMoEConfig:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.top_k > self.n_experts:
            raise ValueError("top_k must be <= n_experts")
        if self.dtype not in {ResearchDtype.FLOAT64, ResearchDtype.FLOAT32}:
            raise ValueError(
                "the NumPy reference MoE computes in float64 or float32 only"
            )
        return self

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def np_dtype(self) -> np.dtype[Any]:
        return np.dtype(self.dtype.numpy_dtype_name)

    @property
    def profile_key(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))

    @property
    def evidence_class(self) -> str:
        return REFERENCE_MOE_EVIDENCE_CLASS


@dataclass(frozen=True)
class MoERoutingOverride:
    """Per-layer routing override for router gate logits/forced top-k/ablation."""

    layer_index: int
    router_logits: npt.NDArray[np.float64] | None = None
    forced_experts: tuple[int, ...] | None = None
    forced_positions: tuple[int, ...] | None = None
    ablated_experts: tuple[int, ...] = ()


@dataclass(frozen=True)
class MoEForwardResult:
    """Exact sparse-MoE forward evidence (real router/top-k/expert dispatch)."""

    evidence_class: str
    token_ids: tuple[int, ...]
    raw_logits: FloatArray
    router_logits: tuple[FloatArray, ...]
    router_probs: tuple[FloatArray, ...]
    top_k_indices: tuple[npt.NDArray[np.int64], ...]
    top_k_weights: tuple[FloatArray, ...]
    expert_load_fractions: tuple[FloatArray, ...]
    router_entropy_nats: tuple[float, ...]
    load_balance_entropy_nats: tuple[float, ...]
    load_balance_entropy_normalized: tuple[float, ...]
    taps: Mapping[str, FloatArray]
    weights_sha256: str
    dtype: str
    checkpoint_id: str
    checkpoint_revision: str
    n_experts: int
    top_k: int

    @property
    def mean_load_balance_entropy_nats(self) -> float:
        values = self.load_balance_entropy_nats
        return float(sum(values) / len(values)) if values else 0.0

    @property
    def mean_router_entropy_nats(self) -> float:
        values = self.router_entropy_nats
        return float(sum(values) / len(values)) if values else 0.0

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": MOE_API_VERSION,
            "evidence_class": self.evidence_class,
            "token_ids": list(self.token_ids),
            "raw_logits_shape": list(self.raw_logits.shape),
            "weights_sha256": self.weights_sha256,
            "dtype": self.dtype,
            "checkpoint_id": self.checkpoint_id,
            "checkpoint_revision": self.checkpoint_revision,
            "n_experts": self.n_experts,
            "top_k": self.top_k,
            "router_logits_shapes": [list(item.shape) for item in self.router_logits],
            "top_k_indices_shape": (
                list(self.top_k_indices[0].shape) if self.top_k_indices else []
            ),
            "expert_load_fractions": [
                [float(value) for value in item] for item in self.expert_load_fractions
            ],
            "router_entropy_nats": list(self.router_entropy_nats),
            "load_balance_entropy_nats": list(self.load_balance_entropy_nats),
            "load_balance_entropy_normalized": [
                float(value) for value in self.load_balance_entropy_normalized
            ],
            "note": (
                "genuine sparse-MoE router/top-k/expert math on a deterministic "
                "reference MoE model; evidence_class=deterministic_reference_moe, "
                "never real pretrained MoE verification"
            ),
        }


def _masked_softmax(scores: FloatArray, mask: npt.NDArray[np.bool_]) -> FloatArray:
    masked = np.where(mask, scores, -np.inf)
    max_scores = np.max(masked, axis=-1, keepdims=True)
    shifted = np.where(mask, masked - max_scores, 0.0)
    exp_scores = np.where(mask, np.exp(shifted), 0.0)
    denom = np.sum(exp_scores, axis=-1, keepdims=True)
    return cast(FloatArray, (exp_scores / denom).astype(scores.dtype, copy=False))


def _entropy_rows(probs: npt.NDArray[np.float64]) -> float:
    clipped = np.clip(probs, 0.0, 1.0)
    safe = np.where(clipped > 0.0, clipped, 1.0)
    entropy = -np.sum(np.where(clipped > 0.0, clipped * np.log(safe), 0.0), axis=-1)
    return float(np.mean(entropy))


class ReferenceMoETransformer:
    """Genuine small sparse MoE transformer implemented in NumPy.

    Architecture: pre-norm causal attention blocks followed by sparse MoE blocks
    with real router gate logits ``ln2 @ router.weight + router.bias``, top-k
    expert dispatch with softmax-normalized gate weights, and per-expert GELU
    FFNs. Tracks per-expert load fractions and load-balance/router entropy.
    """

    def __init__(self, config: ReferenceMoEConfig | None = None) -> None:
        self._config = config if config is not None else ReferenceMoEConfig()
        self._np_dtype = self._config.np_dtype
        self._params = self._initial_parameters(self._config.seed)
        self._baseline_params = {
            key: np.array(value, copy=True) for key, value in self._params.items()
        }
        self._tokenizer = BYTE_TOKENIZER

    @property
    def config(self) -> ReferenceMoEConfig:
        return self._config

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def evidence_class(self) -> str:
        return REFERENCE_MOE_EVIDENCE_CLASS

    @property
    def parameters(self) -> Mapping[str, FloatArray]:
        return {key: np.array(value, copy=True) for key, value in self._params.items()}

    @property
    def base_weights_sha256(self) -> str:
        return weights_digest(self._params)

    @property
    def checkpoint_hash(self) -> str:
        return self.base_weights_sha256

    @property
    def identity_label(self) -> str:
        return (
            f"{self._config.checkpoint_id}@{self._config.checkpoint_revision} "
            f"[reference_moe_numpy, {self._config.dtype.value}, "
            f"evidence_class={REFERENCE_MOE_EVIDENCE_CLASS}]"
        )

    def architecture_signature(self) -> ArchitectureSignature:
        return ArchitectureSignature(
            architecture="sparse_moe_transformer",
            is_moe=True,
            checkpoint_id=self._config.checkpoint_id,
            checkpoint_hash=self.checkpoint_hash,
            n_layers=self._config.n_layers,
            d_model=self._config.d_model,
            n_heads=self._config.n_heads,
            d_ff=self._config.d_ff,
            vocab_size=self._config.vocab_size,
            max_seq_len=self._config.max_seq_len,
            mlp_activation="gelu",
            n_experts=self._config.n_experts,
            top_k=self._config.top_k,
            kv_head_ratio=1.0,
            evidence_class=REFERENCE_MOE_EVIDENCE_CLASS,
        )

    def _initial_parameters(self, seed: int) -> dict[str, FloatArray]:
        config = self._config
        rng = np.random.default_rng(seed)
        dtype = config.np_dtype
        init = config.init_scale

        def normal(shape: tuple[int, ...], scale: float = init) -> FloatArray:
            return cast(
                FloatArray, rng.normal(0.0, scale, size=shape).astype(dtype, copy=False)
            )

        params: dict[str, FloatArray] = {}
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
            params[f"{prefix}.router.weight"] = normal((config.d_model, config.n_experts))
            params[f"{prefix}.router.bias"] = np.zeros(config.n_experts, dtype=dtype)
            for expert in range(config.n_experts):
                eprefix = f"{prefix}.experts.{expert}"
                params[f"{eprefix}.fc1"] = normal((config.d_model, config.d_ff))
                params[f"{eprefix}.fc2"] = normal((config.d_ff, config.d_model))
        params["ln_final.weight"] = np.ones(config.d_model, dtype=dtype)
        params["ln_final.bias"] = np.zeros(config.d_model, dtype=dtype)
        params["lm_head.weight"] = normal((config.d_model, config.vocab_size))
        return params

    def _allowed_tap_sites(self) -> tuple[str, ...]:
        sites = ["embedding"]
        for layer in range(self._config.n_layers):
            prefix = f"blocks.{layer}"
            sites.extend(
                [
                    f"{prefix}.resid_pre",
                    f"{prefix}.attn_out",
                    f"{prefix}.resid_mid",
                    f"{prefix}.router_logits",
                    f"{prefix}.router_probs",
                    f"{prefix}.top_k_weights",
                    f"{prefix}.moe_out",
                    f"{prefix}.resid_post",
                ]
            )
        sites.append("ln_final")
        return tuple(sites)

    def _normalize_ids(
        self, token_ids: Sequence[int] | npt.NDArray[np.int64]
    ) -> npt.NDArray[np.int64]:
        raw = np.asarray(token_ids, dtype=np.int64)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        if raw.ndim != 2 or raw.shape[1] < 1:
            raise ValueError("token_ids must have shape (seq,) or (batch, seq)")
        if int(np.min(raw)) < 0 or int(np.max(raw)) >= self._config.vocab_size:
            raise ValueError("token id outside MoE model vocabulary")
        if int(raw.shape[1]) > self._config.max_seq_len:
            raise ValueError("sequence length exceeds MoE max_seq_len")
        return raw

    def forward(
        self,
        token_ids: Sequence[int] | npt.NDArray[np.int64],
        *,
        taps: Sequence[str] = (),
        routing_overrides: Mapping[int, MoERoutingOverride] | None = None,
    ) -> MoEForwardResult:
        """Run a real sparse-MoE forward pass with optional routing overrides."""

        config = self._config
        dtype = self._np_dtype
        ids = self._normalize_ids(token_ids)
        batch_size, seq_len = int(ids.shape[0]), int(ids.shape[1])
        allowed_sites = set(self._allowed_tap_sites())
        requested_taps = tuple(dict.fromkeys(str(site) for site in taps))
        for site in requested_taps:
            if site not in allowed_sites:
                raise ValueError(f"unknown MoE tap site {site!r}")
        overrides = dict(routing_overrides or {})
        for layer_key, routing_override in overrides.items():
            if not 0 <= int(layer_key) < config.n_layers:
                raise ValueError(f"routing override layer {layer_key} out of range")
            if routing_override.layer_index != int(layer_key):
                raise ValueError(
                    "routing override layer_index "
                    f"{routing_override.layer_index} disagrees with key {layer_key}"
                )
        weights = self._params
        positions = tuple(range(seq_len))
        mask = np.zeros((seq_len, seq_len), dtype=np.bool_)
        for query in range(seq_len):
            for key in range(seq_len):
                mask[query, key] = key <= query
        wte = np.asarray(weights["wte"], dtype=dtype)
        wpe = np.asarray(weights["wpe"], dtype=dtype)
        h = cast(
            FloatArray,
            (wte[ids] + wpe[np.asarray(positions, dtype=np.int64)][None, :, :]).astype(
                dtype, copy=False
            ),
        )
        taps_out: dict[str, FloatArray] = {}
        if "embedding" in requested_taps:
            taps_out["embedding"] = np.array(h, copy=True)
        layer_router_logits: list[FloatArray] = []
        layer_router_probs: list[FloatArray] = []
        layer_top_k_indices: list[npt.NDArray[np.int64]] = []
        layer_top_k_weights: list[FloatArray] = []
        layer_load_fractions: list[FloatArray] = []
        layer_router_entropy: list[float] = []
        layer_load_entropy: list[float] = []
        layer_load_entropy_norm: list[float] = []
        for layer_index in range(config.n_layers):
            prefix = f"blocks.{layer_index}"
            residual_pre = h
            if f"{prefix}.resid_pre" in requested_taps:
                taps_out[f"{prefix}.resid_pre"] = np.array(residual_pre, copy=True)
            ln1_w = np.asarray(weights[f"{prefix}.ln1.weight"], dtype=dtype)
            ln1_b = np.asarray(weights[f"{prefix}.ln1.bias"], dtype=dtype)
            ln1_out = layernorm_forward(h, ln1_w, ln1_b, config.layer_norm_eps)
            w_q = np.asarray(weights[f"{prefix}.attn.w_q"], dtype=dtype)
            w_k = np.asarray(weights[f"{prefix}.attn.w_k"], dtype=dtype)
            w_v = np.asarray(weights[f"{prefix}.attn.w_v"], dtype=dtype)
            w_o = np.asarray(weights[f"{prefix}.attn.w_o"], dtype=dtype)
            q = (ln1_out @ w_q).reshape(
                batch_size, seq_len, config.n_heads, config.head_dim
            ).transpose(0, 2, 1, 3)
            k = (ln1_out @ w_k).reshape(
                batch_size, seq_len, config.n_heads, config.head_dim
            ).transpose(0, 2, 1, 3)
            v = (ln1_out @ w_v).reshape(
                batch_size, seq_len, config.n_heads, config.head_dim
            ).transpose(0, 2, 1, 3)
            scores = np.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(config.head_dim)
            pattern = _masked_softmax(cast(FloatArray, scores), mask[None, None, :, :])
            attn_heads = np.einsum("bhqk,bhkd->bhqd", pattern, v)
            attn_concat = attn_heads.transpose(0, 2, 1, 3).reshape(
                batch_size, seq_len, config.d_model
            )
            attn_out = cast(FloatArray, (attn_concat @ w_o).astype(dtype, copy=False))
            if f"{prefix}.attn_out" in requested_taps:
                taps_out[f"{prefix}.attn_out"] = np.array(attn_out, copy=True)
            resid_mid = cast(FloatArray, (residual_pre + attn_out).astype(dtype, copy=False))
            if f"{prefix}.resid_mid" in requested_taps:
                taps_out[f"{prefix}.resid_mid"] = np.array(resid_mid, copy=True)
            ln2_w = np.asarray(weights[f"{prefix}.ln2.weight"], dtype=dtype)
            ln2_b = np.asarray(weights[f"{prefix}.ln2.bias"], dtype=dtype)
            ln2_out = layernorm_forward(resid_mid, ln2_w, ln2_b, config.layer_norm_eps)
            router_w = np.asarray(weights[f"{prefix}.router.weight"], dtype=dtype)
            router_b = np.asarray(weights[f"{prefix}.router.bias"], dtype=dtype)
            router_logits = cast(
                FloatArray, (ln2_out @ router_w + router_b).astype(dtype, copy=False)
            )
            override: MoERoutingOverride | None = overrides.get(layer_index)
            ablated_experts: set[int] = set()
            if override is not None:
                ablated_experts = set(int(item) for item in override.ablated_experts)
                if any(item < 0 or item >= config.n_experts for item in ablated_experts):
                    raise ValueError("ablated expert index outside expert range")
                if override.router_logits is not None:
                    raw_override = np.asarray(override.router_logits, dtype=np.float64)
                    if raw_override.ndim == 2:
                        raw_override = raw_override[None, :, :]
                    expected_single = (1, seq_len, config.n_experts)
                    expected_batch = (batch_size, seq_len, config.n_experts)
                    if raw_override.shape not in (expected_single, expected_batch):
                        raise ValueError(
                            "router_logits override shape must be (seq, n_experts), "
                            "(1, seq, n_experts) or (batch, seq, n_experts)"
                        )
                    if not bool(np.all(np.isfinite(raw_override))):
                        raise ValueError("router_logits override must be finite")
                    router_logits = cast(
                        FloatArray,
                        np.broadcast_to(raw_override, (batch_size, seq_len, config.n_experts))
                        .astype(dtype, copy=False),
                    )
            router_probs = cast(
                FloatArray,
                softmax_rows(cast(FloatArray, router_logits.astype(np.float64))).astype(
                    dtype, copy=False
                ),
            )
            top_k_indices = np.argsort(-router_logits, axis=-1, kind="stable")[
                ..., : config.top_k
            ].astype(np.int64)
            if override is not None and override.forced_experts is not None:
                forced = tuple(int(item) for item in override.forced_experts)
                if len(forced) != config.top_k:
                    raise ValueError(
                        f"forced_experts must contain exactly top_k={config.top_k} experts"
                    )
                if len(set(forced)) != len(forced) or any(
                    item < 0 or item >= config.n_experts for item in forced
                ):
                    raise ValueError("forced_experts must be unique valid expert indices")
                if override.forced_positions is None:
                    top_k_indices[:, :, :] = np.asarray(forced, dtype=np.int64)[None, None, :]
                else:
                    for position in override.forced_positions:
                        if not 0 <= int(position) < seq_len:
                            raise ValueError("forced_positions outside sequence length")
                        top_k_indices[:, int(position), :] = np.asarray(
                            forced, dtype=np.int64
                        )
            selected_logits = np.take_along_axis(router_logits, top_k_indices, axis=-1)
            top_k_weights = cast(
                FloatArray,
                softmax_rows(selected_logits.astype(np.float64)).astype(dtype, copy=False),
            )
            moe_out = np.zeros((batch_size, seq_len, config.d_model), dtype=np.float64)
            for expert in range(config.n_experts):
                expert_prefix = f"{prefix}.experts.{expert}"
                fc1 = np.asarray(weights[f"{expert_prefix}.fc1"], dtype=dtype)
                fc2 = np.asarray(weights[f"{expert_prefix}.fc2"], dtype=dtype)
                hidden = gelu_forward(
                    cast(FloatArray, (ln2_out @ fc1).astype(dtype, copy=False))
                )
                expert_out = np.asarray(
                    (hidden @ fc2).astype(dtype, copy=False), dtype=np.float64
                )
                slot_mask = top_k_indices == expert
                expert_weight = np.sum(
                    np.where(slot_mask, top_k_weights.astype(np.float64), 0.0),
                    axis=-1,
                )
                if expert in ablated_experts:
                    expert_weight = np.zeros_like(expert_weight)
                moe_out += expert_weight[..., None] * expert_out
            moe_out_typed = cast(FloatArray, moe_out.astype(dtype, copy=False))
            resid_post = cast(
                FloatArray, (resid_mid + moe_out_typed).astype(dtype, copy=False)
            )
            counts = np.asarray(
                [
                    int(np.count_nonzero(top_k_indices == expert))
                    for expert in range(config.n_experts)
                ],
                dtype=np.float64,
            )
            total_slots = max(1, int(counts.sum()))
            load_fractions = counts / float(total_slots)
            positive = load_fractions[load_fractions > 0.0]
            load_entropy = float(
                -np.sum(positive * np.log(positive))
            ) if positive.size > 0 else 0.0
            load_entropy_norm = (
                load_entropy / math.log(config.n_experts)
                if config.n_experts > 1
                else 0.0
            )
            router_entropy = _entropy_rows(router_probs.astype(np.float64))
            layer_router_logits.append(np.array(router_logits, copy=True))
            layer_router_probs.append(np.array(router_probs, copy=True))
            layer_top_k_indices.append(np.array(top_k_indices, copy=True))
            layer_top_k_weights.append(np.array(top_k_weights, copy=True))
            layer_load_fractions.append(cast(FloatArray, load_fractions))
            layer_router_entropy.append(router_entropy)
            layer_load_entropy.append(load_entropy)
            layer_load_entropy_norm.append(min(1.0, max(0.0, load_entropy_norm)))
            if f"{prefix}.router_logits" in requested_taps:
                taps_out[f"{prefix}.router_logits"] = np.array(router_logits, copy=True)
            if f"{prefix}.router_probs" in requested_taps:
                taps_out[f"{prefix}.router_probs"] = np.array(router_probs, copy=True)
            if f"{prefix}.top_k_weights" in requested_taps:
                taps_out[f"{prefix}.top_k_weights"] = np.array(top_k_weights, copy=True)
            if f"{prefix}.moe_out" in requested_taps:
                taps_out[f"{prefix}.moe_out"] = np.array(moe_out_typed, copy=True)
            if f"{prefix}.resid_post" in requested_taps:
                taps_out[f"{prefix}.resid_post"] = np.array(resid_post, copy=True)
            h = resid_post
        ln_final_w = np.asarray(weights["ln_final.weight"], dtype=dtype)
        ln_final_b = np.asarray(weights["ln_final.bias"], dtype=dtype)
        final_out = layernorm_forward(h, ln_final_w, ln_final_b, config.layer_norm_eps)
        if "ln_final" in requested_taps:
            taps_out["ln_final"] = np.array(final_out, copy=True)
        lm_head = np.asarray(weights["lm_head.weight"], dtype=dtype)
        logits = cast(FloatArray, (final_out @ lm_head).astype(dtype, copy=False))
        return MoEForwardResult(
            evidence_class=REFERENCE_MOE_EVIDENCE_CLASS,
            token_ids=tuple(int(token) for token in ids[0]),
            raw_logits=logits,
            router_logits=tuple(layer_router_logits),
            router_probs=tuple(layer_router_probs),
            top_k_indices=tuple(layer_top_k_indices),
            top_k_weights=tuple(layer_top_k_weights),
            expert_load_fractions=tuple(layer_load_fractions),
            router_entropy_nats=tuple(layer_router_entropy),
            load_balance_entropy_nats=tuple(layer_load_entropy),
            load_balance_entropy_normalized=tuple(layer_load_entropy_norm),
            taps=taps_out,
            weights_sha256=self.base_weights_sha256,
            dtype=config.dtype.value,
            checkpoint_id=config.checkpoint_id,
            checkpoint_revision=config.checkpoint_revision,
            n_experts=config.n_experts,
            top_k=config.top_k,
        )


def moe_architecture(model: object) -> ArchitectureSignature:
    """Architecture signature for a dense or sparse MoE model/session."""

    resolved = model.backend if isinstance(model, ModelSession) else model
    if isinstance(resolved, ReferenceMoETransformer):
        return resolved.architecture_signature()
    if isinstance(resolved, ReferenceTransformer):
        return architecture_for_dense_backend(resolved)
    signature_method = getattr(resolved, "architecture_signature", None)
    if callable(signature_method):
        signature = signature_method()
        if isinstance(signature, ArchitectureSignature):
            return signature
    raise MoEArchitectureError(
        "object is not a recognized dense or sparse MoE checkpoint",
        reason_code="architecture_is_not_moe",
    )


def moe_extension_availability(
    model: object, *, kind: ExtensionKind = ExtensionKind.MOE_ROUTER_GATE
) -> ExtensionCompatibility:
    """Honest MoE availability: dense models stay disabled with exact reason code."""

    if kind not in (ExtensionKind.MOE_ROUTER_GATE, ExtensionKind.MOE_EXPERT_TOPK):
        raise ValueError("kind must be a MoE extension kind")
    resolved = model.backend if isinstance(model, ModelSession) else model
    signature = moe_architecture(resolved)
    checkpoint_hash = (
        resolved.checkpoint_hash
        if isinstance(resolved, ReferenceMoETransformer)
        else signature.checkpoint_hash
    )
    entry_id = (
        MOE_ROUTER_ENTRY_ID
        if kind is ExtensionKind.MOE_ROUTER_GATE
        else MOE_EXPERT_TOPK_ENTRY_ID
    )
    return default_extension_registry().compatibility_for_architecture(
        entry_id,
        checkpoint_hash=checkpoint_hash,
        architecture=signature,
    )


class MoERoutingSnapshot(StrictModel):
    """JSON-safe routing state for one layer of one MoE forward pass."""

    layer_index: int = Field(ge=0)
    expert_load_fractions: tuple[float, ...]
    load_balance_entropy_nats: float = Field(ge=0.0)
    load_balance_entropy_normalized: float = Field(ge=0.0, le=1.0)
    router_entropy_nats: float = Field(ge=0.0)
    top_k_indices_by_position: tuple[tuple[int, ...], ...]
    top_k_weights_by_position: tuple[tuple[float, ...], ...]

    def descriptor(self) -> dict[str, object]:
        return self.model_dump(mode="json")


def _routing_snapshot(result: MoEForwardResult, layer_index: int) -> MoERoutingSnapshot:
    indices = result.top_k_indices[layer_index][0]
    weights = result.top_k_weights[layer_index][0]
    return MoERoutingSnapshot(
        layer_index=layer_index,
        expert_load_fractions=tuple(
            float(value) for value in result.expert_load_fractions[layer_index]
        ),
        load_balance_entropy_nats=float(result.load_balance_entropy_nats[layer_index]),
        load_balance_entropy_normalized=float(
            result.load_balance_entropy_normalized[layer_index]
        ),
        router_entropy_nats=float(result.router_entropy_nats[layer_index]),
        top_k_indices_by_position=tuple(
            tuple(int(item) for item in row) for row in indices.tolist()
        ),
        top_k_weights_by_position=tuple(
            tuple(float(item) for item in row) for row in weights.tolist()
        ),
    )


class MoEInterventionResult(StrictModel):
    """Isolated MoE routing intervention outcome with restoration parity evidence."""

    api_version: str = MOE_API_VERSION
    operation: Literal[
        "router_gate_override", "force_expert_topk", "ablate_expert"
    ]
    evidence_class: Literal["deterministic_reference_moe"] = (
        "deterministic_reference_moe"
    )
    checkpoint_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    layer_index: int = Field(ge=0)
    token_ids: tuple[int, ...] = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    baseline_routing: MoERoutingSnapshot
    intervened_routing: MoERoutingSnapshot
    restored_routing: MoERoutingSnapshot
    baseline_logits_capture: CaptureRecord
    intervened_logits_capture: CaptureRecord
    restored_logits_capture: CaptureRecord
    baseline_router_capture: CaptureRecord
    intervened_router_capture: CaptureRecord
    baseline_vs_intervened: ArrayComparison
    restoration_comparison: ArrayComparison
    changed: bool
    restoration_passed: bool
    base_weights_preserved: bool
    base_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dtype: str
    tolerance: ParityTolerance
    budget: CaptureBudgetSnapshot
    notes: tuple[str, ...] = (
        "MoE overrides execute on a genuine deterministic reference sparse-MoE "
        "transformer (evidence_class=deterministic_reference_moe); base weights are "
        "immutable and clean re-forward restores baseline within declared dtype tolerance",
        "this deterministic_reference_moe evidence is not verification of a real "
        "pretrained open-weight MoE checkpoint",
    )

    def descriptor(self) -> dict[str, object]:
        return {
            **self.model_dump(
                mode="json",
                exclude={
                    "baseline_logits_capture",
                    "intervened_logits_capture",
                    "restored_logits_capture",
                    "baseline_router_capture",
                    "intervened_router_capture",
                    "baseline_vs_intervened",
                    "restoration_comparison",
                },
            ),
            "baseline_logits_capture": self.baseline_logits_capture.descriptor(),
            "intervened_logits_capture": self.intervened_logits_capture.descriptor(),
            "restored_logits_capture": self.restored_logits_capture.descriptor(),
            "baseline_router_capture": self.baseline_router_capture.descriptor(),
            "intervened_router_capture": self.intervened_router_capture.descriptor(),
            "baseline_vs_intervened": self.baseline_vs_intervened.model_dump(mode="json"),
            "restoration_comparison": self.restoration_comparison.model_dump(mode="json"),
        }


class MoERestorationCheck(StrictModel):
    """Clean baseline reset parity check after an MoE routing override."""

    api_version: str = MOE_API_VERSION
    evidence_class: Literal["deterministic_reference_moe"] = (
        "deterministic_reference_moe"
    )
    passed: bool
    comparison: ArrayComparison
    base_weights_preserved: bool
    base_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tolerance: ParityTolerance
    detail: str


class MoERouterLab:
    """MoE router gate/top-k/ablation lab gated against dense checkpoints."""

    def __init__(
        self,
        model: ReferenceMoETransformer | ReferenceTransformer | ModelSession,
        *,
        budget: CaptureBudget | None = None,
    ) -> None:
        resolved: object = model.backend if isinstance(model, ModelSession) else model
        if not isinstance(resolved, ReferenceMoETransformer):
            signature = moe_architecture(resolved)
            if not signature.is_moe:
                raise MoEArchitectureError(
                    f"{DENSE_NOT_MOE_REASON}: dense checkpoint "
                    f"{signature.checkpoint_id!r} cannot claim MoE support; MoE router "
                    "gate/expert top-k overrides require a sparse MoE model",
                    reason_code=DENSE_NOT_MOE_REASON,
                )
            raise MoEArchitectureError(
                "object does not expose a supported sparse MoE forward implementation",
                reason_code="unsupported_moe_backend",
            )
        self._model = resolved
        self._budget = (
            budget
            if budget is not None
            else CaptureBudget(dtype=resolved.config.dtype, session_id="m7.4-moe-router")
        )

    @property
    def model(self) -> ReferenceMoETransformer:
        return self._model

    @property
    def config(self) -> ReferenceMoEConfig:
        return self._model.config

    @property
    def budget(self) -> CaptureBudget:
        return self._budget

    @property
    def architecture_signature(self) -> ArchitectureSignature:
        return self._model.architecture_signature()

    def availability(
        self, *, kind: ExtensionKind = ExtensionKind.MOE_ROUTER_GATE
    ) -> ExtensionCompatibility:
        return moe_extension_availability(self._model, kind=kind)

    def _validate_tokens(self, token_ids: Sequence[int]) -> tuple[int, ...]:
        tokens = tuple(int(token) for token in token_ids)
        if not tokens:
            raise ValueError("token_ids must be non-empty")
        return tokens

    def _capture(
        self, label: str, array: npt.NDArray[np.generic], axes: tuple[str, ...]
    ) -> CaptureRecord:
        return self._budget.capture(label, array, axes=axes)

    def _finish_result(
        self,
        *,
        operation: Literal["router_gate_override", "force_expert_topk", "ablate_expert"],
        layer_index: int,
        tokens: tuple[int, ...],
        parameters: Mapping[str, Any],
        baseline: MoEForwardResult,
        intervened: MoEForwardResult,
        restored: MoEForwardResult,
        weights_before: str,
    ) -> MoEInterventionResult:
        tolerance = tolerance_for(self.config.dtype)
        baseline_logits_capture = self._capture(
            f"{operation}:baseline:logits",
            baseline.raw_logits,
            ("batch", "seq", "vocab"),
        )
        intervened_logits_capture = self._capture(
            f"{operation}:intervened:logits",
            intervened.raw_logits,
            ("batch", "seq", "vocab"),
        )
        restored_logits_capture = self._capture(
            f"{operation}:restored:logits",
            restored.raw_logits,
            ("batch", "seq", "vocab"),
        )
        baseline_router_capture = self._capture(
            f"{operation}:baseline:router_probs",
            baseline.router_probs[layer_index],
            ("batch", "seq", "n_experts"),
        )
        intervened_router_capture = self._capture(
            f"{operation}:intervened:router_probs",
            intervened.router_probs[layer_index],
            ("batch", "seq", "n_experts"),
        )
        baseline_logits = np.asarray(baseline.raw_logits, dtype=np.float64)
        intervened_logits = np.asarray(intervened.raw_logits, dtype=np.float64)
        restored_logits = np.asarray(restored.raw_logits, dtype=np.float64)
        intervention_comparison = compare_arrays(
            intervened_logits, baseline_logits, tolerance
        )
        restoration_comparison = compare_arrays(
            restored_logits, baseline_logits, tolerance
        )
        weights_after = self._model.base_weights_sha256
        weights_preserved = weights_before == weights_after
        changed = float(np.max(np.abs(intervened_logits - baseline_logits))) > (
            tolerance.max_abs_error
        )
        return MoEInterventionResult(
            operation=operation,
            checkpoint_hash=weights_after,
            layer_index=layer_index,
            token_ids=tokens,
            parameters=dict(parameters),
            baseline_routing=_routing_snapshot(baseline, layer_index),
            intervened_routing=_routing_snapshot(intervened, layer_index),
            restored_routing=_routing_snapshot(restored, layer_index),
            baseline_logits_capture=baseline_logits_capture,
            intervened_logits_capture=intervened_logits_capture,
            restored_logits_capture=restored_logits_capture,
            baseline_router_capture=baseline_router_capture,
            intervened_router_capture=intervened_router_capture,
            baseline_vs_intervened=intervention_comparison,
            restoration_comparison=restoration_comparison,
            changed=changed,
            restoration_passed=restoration_comparison.passed and weights_preserved,
            base_weights_preserved=weights_preserved,
            base_weights_sha256=weights_after,
            dtype=self.config.dtype.value,
            tolerance=tolerance,
            budget=self._budget.snapshot(),
        )

    def _validate_layer(self, layer_index: int) -> int:
        if not 0 <= layer_index < self.config.n_layers:
            raise ValueError(
                f"layer_index {layer_index} outside [0, {self.config.n_layers})"
            )
        return int(layer_index)

    def _run_triplet(
        self,
        tokens: tuple[int, ...],
        *,
        override: MoERoutingOverride,
    ) -> tuple[MoEForwardResult, MoEForwardResult, MoEForwardResult, str]:
        weights_before = self._model.base_weights_sha256
        baseline = self._model.forward(tokens)
        intervened = self._model.forward(
            tokens, routing_overrides={override.layer_index: override}
        )
        restored = self._model.forward(tokens)
        return baseline, intervened, restored, weights_before

    def router_gate_override(
        self,
        token_ids: Sequence[int],
        *,
        layer_index: int,
        positions: Sequence[int] | None = None,
        logit_delta: Mapping[int, float] | Sequence[float] | None = None,
        replacement_logits: Sequence[float] | None = None,
        replacement_by_position: Mapping[int, Sequence[float]] | None = None,
    ) -> MoEInterventionResult:
        tokens = self._validate_tokens(token_ids)
        layer = self._validate_layer(layer_index)
        seq_len = len(tokens)
        if positions is None:
            target_positions = tuple(range(seq_len))
        else:
            target_positions = tuple(int(position) for position in positions)
            if not target_positions or len(set(target_positions)) != len(target_positions):
                raise ValueError("positions must be non-empty and unique")
            if any(position < 0 or position >= seq_len for position in target_positions):
                raise ValueError("positions outside sequence length")
        baseline_probe = self._model.forward(tokens)
        baseline_router = np.asarray(
            baseline_probe.router_logits[layer][0], dtype=np.float64
        )
        modified = np.array(baseline_router, copy=True)
        if replacement_by_position is not None:
            for position, vector in replacement_by_position.items():
                if not 0 <= int(position) < seq_len:
                    raise ValueError("replacement_by_position key outside sequence length")
                values = np.asarray(vector, dtype=np.float64)
                if values.shape != (self.config.n_experts,):
                    raise ValueError(
                        f"replacement_by_position[{position}] must have length n_experts"
                    )
                if not bool(np.all(np.isfinite(values))):
                    raise ValueError("replacement router logits must be finite")
                modified[int(position), :] = values
        elif replacement_logits is not None:
            values = np.asarray(replacement_logits, dtype=np.float64)
            if values.shape != (self.config.n_experts,):
                raise ValueError("replacement_logits must have length n_experts")
            if not bool(np.all(np.isfinite(values))):
                raise ValueError("replacement_logits must be finite")
            for position in target_positions:
                modified[position, :] = values
        elif logit_delta is not None:
            if isinstance(logit_delta, Mapping):
                deltas = np.zeros(self.config.n_experts, dtype=np.float64)
                for raw_key, raw_value in logit_delta.items():
                    expert_key = int(raw_key)
                    if not 0 <= expert_key < self.config.n_experts:
                        raise ValueError("logit_delta expert index outside range")
                    value = float(raw_value)
                    if not math.isfinite(value):
                        raise ValueError("logit_delta values must be finite")
                    deltas[expert_key] = value
            else:
                values = np.asarray(logit_delta, dtype=np.float64)
                if values.shape != (self.config.n_experts,):
                    raise ValueError("logit_delta sequence must have length n_experts")
                if not bool(np.all(np.isfinite(values))):
                    raise ValueError("logit_delta values must be finite")
                deltas = values
            for position in target_positions:
                modified[position, :] = modified[position, :] + deltas
        else:
            raise ValueError(
                "router_gate_override requires logit_delta, replacement_logits or "
                "replacement_by_position"
            )
        override = MoERoutingOverride(layer_index=layer, router_logits=modified)
        baseline, intervened, restored, weights_before = self._run_triplet(
            tokens, override=override
        )
        params: dict[str, Any] = {
            "positions": list(target_positions),
            "modified_positions": len(target_positions),
            "logit_delta": (
                {str(key): float(value) for key, value in logit_delta.items()}
                if isinstance(logit_delta, Mapping)
                else None
            ),
        }
        return self._finish_result(
            operation="router_gate_override",
            layer_index=layer,
            tokens=tokens,
            parameters=params,
            baseline=baseline,
            intervened=intervened,
            restored=restored,
            weights_before=weights_before,
        )

    def force_expert_topk(
        self,
        token_ids: Sequence[int],
        *,
        layer_index: int,
        expert_ids: Sequence[int],
        position: int | None = None,
        positions: Sequence[int] | None = None,
    ) -> MoEInterventionResult:
        tokens = self._validate_tokens(token_ids)
        layer = self._validate_layer(layer_index)
        forced = tuple(int(item) for item in expert_ids)
        if len(forced) != self.config.top_k:
            raise ValueError(
                f"force_expert_topk requires exactly top_k={self.config.top_k} expert ids"
            )
        if len(set(forced)) != len(forced) or any(
            item < 0 or item >= self.config.n_experts for item in forced
        ):
            raise ValueError("expert_ids must be unique valid expert indices")
        seq_len = len(tokens)
        if position is not None and positions is not None:
            raise ValueError("provide either position or positions, not both")
        if position is not None:
            resolved_positions: tuple[int, ...] | None = (int(position),)
        elif positions is not None:
            resolved_positions = tuple(int(item) for item in positions)
        else:
            resolved_positions = None
        if resolved_positions is not None:
            if not resolved_positions or len(set(resolved_positions)) != len(resolved_positions):
                raise ValueError("positions must be non-empty and unique")
            if any(pos < 0 or pos >= seq_len for pos in resolved_positions):
                raise ValueError("forced position outside sequence length")
        override = MoERoutingOverride(
            layer_index=layer,
            forced_experts=forced,
            forced_positions=resolved_positions,
        )
        baseline, intervened, restored, weights_before = self._run_triplet(
            tokens, override=override
        )
        return self._finish_result(
            operation="force_expert_topk",
            layer_index=layer,
            tokens=tokens,
            parameters={
                "forced_experts": list(forced),
                "positions": (
                    list(resolved_positions) if resolved_positions is not None else "all"
                ),
            },
            baseline=baseline,
            intervened=intervened,
            restored=restored,
            weights_before=weights_before,
        )

    def ablate_expert(
        self,
        token_ids: Sequence[int],
        *,
        layer_index: int,
        expert_id: int,
    ) -> MoEInterventionResult:
        tokens = self._validate_tokens(token_ids)
        layer = self._validate_layer(layer_index)
        if not 0 <= int(expert_id) < self.config.n_experts:
            raise ValueError(f"expert_id {expert_id} outside [0, {self.config.n_experts})")
        override = MoERoutingOverride(
            layer_index=layer, ablated_experts=(int(expert_id),)
        )
        baseline, intervened, restored, weights_before = self._run_triplet(
            tokens, override=override
        )
        return self._finish_result(
            operation="ablate_expert",
            layer_index=layer,
            tokens=tokens,
            parameters={"expert_id": int(expert_id)},
            baseline=baseline,
            intervened=intervened,
            restored=restored,
            weights_before=weights_before,
        )

    def verify_baseline_reset(
        self, token_ids: Sequence[int], *, layer_index: int = 0
    ) -> MoERestorationCheck:
        tokens = self._validate_tokens(token_ids)
        layer = self._validate_layer(layer_index)
        weights_before = self._model.base_weights_sha256
        baseline = self._model.forward(tokens)
        override = MoERoutingOverride(layer_index=layer, ablated_experts=(0,))
        _ = self._model.forward(tokens, routing_overrides={layer: override})
        restored = self._model.forward(tokens)
        weights_after = self._model.base_weights_sha256
        tolerance = tolerance_for(self.config.dtype)
        comparison = compare_arrays(
            np.asarray(restored.raw_logits, dtype=np.float64),
            np.asarray(baseline.raw_logits, dtype=np.float64),
            tolerance,
        )
        weights_preserved = weights_before == weights_after
        return MoERestorationCheck(
            passed=comparison.passed and weights_preserved,
            comparison=comparison,
            base_weights_preserved=weights_preserved,
            base_weights_sha256=weights_after,
            tolerance=tolerance,
            detail=(
                f"clean forward after {REFERENCE_MOE_EVIDENCE_CLASS} override matches "
                f"baseline within {self.config.dtype.value} tolerance "
                f"(max_abs={comparison.max_abs_error:.3e}); base weights preserved="
                f"{weights_preserved}"
            ),
        )


__all__ = [
    "MOE_API_VERSION",
    "MOE_EXPERT_TOPK_ENTRY_ID",
    "MOE_ROUTER_ENTRY_ID",
    "REFERENCE_MOE_EVIDENCE_CLASS",
    "MoEArchitectureError",
    "MoEForwardResult",
    "MoEInterventionResult",
    "MoERestorationCheck",
    "MoERouterLab",
    "MoERoutingOverride",
    "MoERoutingSnapshot",
    "ReferenceMoEConfig",
    "ReferenceMoETransformer",
    "moe_architecture",
    "moe_extension_availability",
]
