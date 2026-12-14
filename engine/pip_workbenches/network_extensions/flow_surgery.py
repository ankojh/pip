"""Attention-mask, layer-skip/reorder and early-exit flow surgery (M7·4).

The four operations register cleanly with the M7·1
:class:`~pip_workbenches.llm_internals.surgery.InternalsPluginRegistry` without
modifying any M7·1 file. :class:`FlowSurgeryEngine` executes the real isolated
flow modifications on a predict-only M5·3 session, captures named axes into the
M7·1 :class:`~pip_workbenches.llm_internals.inspector.CaptureBudget` with bounded
tensor handles, honors cooperative cancellation and verifies exact baseline
restoration parity within the M5·3 dtype tolerance with immutable base weights.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.llm_internals.inspector import (
    CaptureBudget,
    CaptureBudgetSnapshot,
    CaptureCancelledError,
    CaptureRecord,
)
from pip_workbenches.llm_internals.model_math import (
    axes_for_site,
    gelu_forward,
    layernorm_forward,
    silu_forward,
)
from pip_workbenches.llm_internals.surgery import (
    InternalsInterventionPlugin,
    InternalsPluginContext,
    InternalsPluginRegistry,
    InternalsPluginSpec,
    InterventionPlan,
    PluginAvailability,
    register_internals_plugin,
    shared_internals_registry,
)
from pip_workbenches.network_extensions.errors import FlowSurgeryError
from pip_workbenches.network_extensions.registry import ExtensionKind
from pip_workbenches.session.parity import (
    ArrayComparison,
    ParityTolerance,
    compare_arrays,
    tolerance_for,
)
from pip_workbenches.session.probes import ResearchCapability
from pip_workbenches.session.reference_backend import (
    ActivationEdit,
    FloatArray,
    MLPActivation,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    activatable_sites,
)
from pip_workbenches.session.session import ModelSession

FLOW_SURGERY_API_VERSION: Final = "m7.4.flow-surgery.v1"
ATTENTION_MASK_PLUGIN_ID: Final = "attention_mask_override"
LAYER_SKIP_PLUGIN_ID: Final = "layer_skip"
LAYER_REORDER_PLUGIN_ID: Final = "layer_reorder"
EARLY_EXIT_PLUGIN_ID: Final = "early_exit"
FLOW_SURGERY_PLUGIN_IDS: Final = (
    ATTENTION_MASK_PLUGIN_ID,
    LAYER_SKIP_PLUGIN_ID,
    LAYER_REORDER_PLUGIN_ID,
    EARLY_EXIT_PLUGIN_ID,
)
_REQUIRED_CAPABILITIES: Final = (
    ResearchCapability.RAW_LOGITS,
    ResearchCapability.ACTIVATION_TAP,
    ResearchCapability.ACTIVATION_EDIT,
    ResearchCapability.BASELINE_RESET,
)

_FLOW_OPERATION_FOR_PLUGIN: Final[dict[str, ExtensionKind]] = {
    ATTENTION_MASK_PLUGIN_ID: ExtensionKind.ATTENTION_MASK_OVERRIDE,
    LAYER_SKIP_PLUGIN_ID: ExtensionKind.LAYER_SKIP,
    LAYER_REORDER_PLUGIN_ID: ExtensionKind.LAYER_REORDER,
    EARLY_EXIT_PLUGIN_ID: ExtensionKind.EARLY_EXIT,
}


def default_causal_mask(seq_len: int) -> npt.NDArray[np.bool_]:
    """Standard lower-triangular causal ``(query, key)`` attention mask."""

    if seq_len < 1:
        raise FlowSurgeryError("seq_len must be positive")
    mask = np.zeros((seq_len, seq_len), dtype=np.bool_)
    for query in range(seq_len):
        for key in range(seq_len):
            mask[query, key] = key <= query
    return mask


def sliding_window_mask(
    seq_len: int, window: int
) -> npt.NDArray[np.bool_]:
    """Causal sliding-window mask allowing the last ``window`` keys per query."""

    if seq_len < 1:
        raise FlowSurgeryError("seq_len must be positive")
    if window < 1:
        raise FlowSurgeryError("window must be positive")
    mask = np.zeros((seq_len, seq_len), dtype=np.bool_)
    for query in range(seq_len):
        for key in range(seq_len):
            mask[query, key] = key <= query and (query - key) < window
    return mask


def diagonal_only_mask(seq_len: int) -> npt.NDArray[np.bool_]:
    """Diagonal-only attention mask where each query attends only to itself."""

    if seq_len < 1:
        raise FlowSurgeryError("seq_len must be positive")
    return np.eye(seq_len, dtype=np.bool_)


@dataclass(frozen=True)
class AttentionMaskOverride:
    """Explicit boolean attention-mask override for selected layers/heads.

    ``allowed`` has shape ``(query, key)`` or ``(n_heads, query, key)``; selected
    entries replace the default causal mask for the selected layers/heads. Every
    query row must allow at least one key so softmax never produces ``-inf`` rows.
    """

    allowed: npt.NDArray[np.bool_]
    layers: tuple[int, ...] | None = None
    heads: tuple[int, ...] | None = None
    label: str = "custom_attention_mask"

    def __post_init__(self) -> None:
        array = np.asarray(self.allowed)
        if array.dtype != np.bool_:
            array = array.astype(np.bool_)
        object.__setattr__(self, "allowed", np.array(array, copy=True))
        if array.ndim not in (2, 3):
            raise FlowSurgeryError(
                "attention mask override must have shape (query, key) or "
                "(n_heads, query, key)",
                reason_code="invalid_attention_mask_shape",
            )
        if array.shape[-2] != array.shape[-1]:
            raise FlowSurgeryError(
                "attention mask override must be square in (query, key)",
                reason_code="invalid_attention_mask_shape",
            )
        for field_name in ("layers", "heads"):
            value = getattr(self, field_name)
            if value is None:
                continue
            if len(value) != len(set(value)):
                raise FlowSurgeryError(
                    f"attention mask {field_name} must be unique",
                    reason_code="invalid_attention_mask_selection",
                )
            if any(item < 0 for item in value):
                raise FlowSurgeryError(
                    f"attention mask {field_name} must be non-negative",
                    reason_code="invalid_attention_mask_selection",
                )
        if not self.label.strip():
            raise FlowSurgeryError("attention mask label must be non-empty")

    @classmethod
    def sliding_window(
        cls,
        seq_len: int,
        window: int,
        *,
        layers: tuple[int, ...] | None = None,
        heads: tuple[int, ...] | None = None,
        label: str | None = None,
    ) -> AttentionMaskOverride:
        return cls(
            allowed=sliding_window_mask(seq_len, window),
            layers=layers,
            heads=heads,
            label=label or f"sliding_window_{window}",
        )

    @classmethod
    def diagonal_only(
        cls,
        seq_len: int,
        *,
        layers: tuple[int, ...] | None = None,
        heads: tuple[int, ...] | None = None,
        label: str | None = None,
    ) -> AttentionMaskOverride:
        return cls(
            allowed=diagonal_only_mask(seq_len),
            layers=layers,
            heads=heads,
            label=label or "diagonal_only",
        )

    def descriptor(self) -> dict[str, object]:
        array = self.allowed
        return {
            "label": self.label,
            "shape": [int(dim) for dim in array.shape],
            "allowed_entries": int(np.count_nonzero(array)),
            "layers": list(self.layers) if self.layers is not None else "all",
            "heads": list(self.heads) if self.heads is not None else "all",
        }


def _masked_softmax(
    scores: FloatArray, mask: npt.NDArray[np.bool_]
) -> FloatArray:
    masked = np.where(mask, scores, -np.inf)
    max_scores = np.max(masked, axis=-1, keepdims=True)
    shifted = masked - max_scores
    exp_scores = np.where(
        mask, np.exp(np.where(mask, shifted, 0.0)), 0.0
    )
    denom = np.sum(exp_scores, axis=-1, keepdims=True)
    return cast(FloatArray, (exp_scores / denom).astype(scores.dtype, copy=False))


def _normalize_layer_order(
    layer_order: Sequence[int] | None, n_layers: int
) -> tuple[int, ...]:
    if layer_order is None:
        return tuple(range(n_layers))
    order = tuple(int(item) for item in layer_order)
    if len(order) != n_layers or set(order) != set(range(n_layers)):
        raise FlowSurgeryError(
            f"layer_order must be a permutation of 0..{n_layers - 1}; got {list(order)}",
            reason_code="invalid_layer_order",
        )
    return order


def _validate_mask_overrides(
    overrides: Sequence[AttentionMaskOverride],
    *,
    config: ReferenceTransformerConfig,
    seq_len: int,
) -> tuple[AttentionMaskOverride, ...]:
    for override in overrides:
        if override.layers is not None:
            if not override.layers:
                raise FlowSurgeryError(
                    "attention mask override layers must be non-empty when provided",
                    reason_code="invalid_attention_mask_selection",
                )
            if any(layer >= config.n_layers for layer in override.layers):
                raise FlowSurgeryError(
                    f"attention mask override layer outside [0, {config.n_layers})",
                    reason_code="layer_index_mismatch",
                )
        if override.heads is not None:
            if not override.heads:
                raise FlowSurgeryError(
                    "attention mask override heads must be non-empty when provided",
                    reason_code="invalid_attention_mask_selection",
                )
            if any(head >= config.n_heads for head in override.heads):
                raise FlowSurgeryError(
                    f"attention mask override head outside [0, {config.n_heads})",
                    reason_code="invalid_head_index",
                )
        allowed = override.allowed
        if allowed.shape[-1] != seq_len or allowed.shape[-2] != seq_len:
            raise FlowSurgeryError(
                f"attention mask override shape {allowed.shape} does not match "
                f"sequence length {seq_len}",
                reason_code="attention_mask_shape_mismatch",
            )
        if allowed.ndim == 3 and allowed.shape[0] != config.n_heads:
            raise FlowSurgeryError(
                f"per-head attention mask must have {config.n_heads} heads; got "
                f"{allowed.shape[0]}",
                reason_code="attention_mask_shape_mismatch",
            )
    return tuple(overrides)


def _layer_mask_for(
    *,
    layer_index: int,
    n_heads: int,
    seq_len: int,
    default_mask: npt.NDArray[np.bool_],
    overrides: Sequence[AttentionMaskOverride],
) -> npt.NDArray[np.bool_]:
    mask = np.zeros((1, n_heads, seq_len, seq_len), dtype=np.bool_)
    mask[0, :, :, :] = default_mask[None, :, :]
    for override in overrides:
        if override.layers is not None and layer_index not in override.layers:
            continue
        allowed = override.allowed
        if allowed.ndim == 2:
            heads = range(n_heads) if override.heads is None else override.heads
            for head in heads:
                mask[0, head, :, :] = allowed
        else:
            heads = range(n_heads) if override.heads is None else override.heads
            for head in heads:
                mask[0, head, :, :] = allowed[head, :, :]
    if not bool(np.all(np.any(mask, axis=-1))):
        raise FlowSurgeryError(
            f"attention mask override for layer {layer_index} has a query row with "
            "no allowed keys (would produce all -inf softmax)",
            reason_code="attention_mask_empty_row",
        )
    return mask


def _flow_forward(
    backend: ReferenceTransformer,
    token_ids: Sequence[int],
    *,
    mask_overrides: Sequence[AttentionMaskOverride] = (),
    skipped_layers: frozenset[int] = frozenset(),
    layer_order: Sequence[int] | None = None,
    early_exit_layer: int | None = None,
    taps: Sequence[str] = (),
    cancel_check: Callable[[], None] | None = None,
) -> tuple[FloatArray, dict[str, FloatArray]]:
    config = backend.config
    dtype = config.np_dtype
    ids = tuple(int(token) for token in token_ids)
    if not ids:
        raise FlowSurgeryError("token_ids must be non-empty")
    if len(ids) > config.max_seq_len:
        raise FlowSurgeryError(
            f"sequence length {len(ids)} exceeds max_seq_len {config.max_seq_len}",
            reason_code="sequence_too_long",
        )
    if any(token < 0 or token >= config.vocab_size for token in ids):
        raise FlowSurgeryError("token id outside model vocabulary")
    seq_len = len(ids)
    order = _normalize_layer_order(layer_order, config.n_layers)
    for layer in skipped_layers:
        if layer < 0 or layer >= config.n_layers:
            raise FlowSurgeryError(
                f"skipped layer {layer} outside [0, {config.n_layers})",
                reason_code="layer_index_mismatch",
            )
    if early_exit_layer is not None and not 0 <= early_exit_layer < config.n_layers:
        raise FlowSurgeryError(
            f"early_exit_layer {early_exit_layer} outside [0, {config.n_layers})",
            reason_code="layer_index_mismatch",
        )
    validated_overrides = _validate_mask_overrides(
        mask_overrides, config=config, seq_len=seq_len
    )
    allowed_sites = set(activatable_sites(config))
    requested = tuple(dict.fromkeys(str(site) for site in taps))
    for site in requested:
        if site not in allowed_sites:
            raise FlowSurgeryError(
                f"unknown flow tap site {site!r}", reason_code="unknown_tap_site"
            )
    weights = backend.parameters
    wte = np.asarray(weights["wte"], dtype=dtype)
    wpe = np.asarray(weights["wpe"], dtype=dtype)
    id_array = np.asarray([ids], dtype=np.int64)
    position_array = np.asarray(range(seq_len), dtype=np.int64)
    h = cast(
        FloatArray,
        (wte[id_array] + wpe[position_array][None, :, :]).astype(dtype, copy=False),
    )
    default_mask = default_causal_mask(seq_len)
    taps_out: dict[str, FloatArray] = {}
    if "embedding" in requested:
        taps_out["embedding"] = np.array(h, copy=True)
    for layer in order:
        if cancel_check is not None:
            cancel_check()
        prefix = f"blocks.{layer}"
        if layer in skipped_layers:
            if f"{prefix}.resid_pre" in requested:
                taps_out[f"{prefix}.resid_pre"] = np.array(h, copy=True)
            if f"{prefix}.resid_post" in requested:
                taps_out[f"{prefix}.resid_post"] = np.array(h, copy=True)
            if f"{prefix}.resid_mid" in requested:
                taps_out[f"{prefix}.resid_mid"] = np.array(h, copy=True)
            for zero_site in (
                f"{prefix}.ln1_out",
                f"{prefix}.attn_out",
                f"{prefix}.ln2_out",
                f"{prefix}.mlp_out",
            ):
                if zero_site in requested:
                    taps_out[zero_site] = np.zeros_like(h)
            if f"{prefix}.attn_pattern" in requested:
                pattern_zero = np.zeros((1, config.n_heads, seq_len, seq_len), dtype=dtype)
                taps_out[f"{prefix}.attn_pattern"] = cast(FloatArray, pattern_zero)
            if early_exit_layer == layer:
                break
            continue
        resid_pre = h
        if f"{prefix}.resid_pre" in requested:
            taps_out[f"{prefix}.resid_pre"] = np.array(resid_pre, copy=True)
        ln1_out = layernorm_forward(
            resid_pre,
            np.asarray(weights[f"{prefix}.ln1.weight"], dtype=dtype),
            np.asarray(weights[f"{prefix}.ln1.bias"], dtype=dtype),
            config.layer_norm_eps,
        )
        if f"{prefix}.ln1_out" in requested:
            taps_out[f"{prefix}.ln1_out"] = np.array(ln1_out, copy=True)
        w_q = np.asarray(weights[f"{prefix}.attn.w_q"], dtype=dtype)
        w_k = np.asarray(weights[f"{prefix}.attn.w_k"], dtype=dtype)
        w_v = np.asarray(weights[f"{prefix}.attn.w_v"], dtype=dtype)
        w_o = np.asarray(weights[f"{prefix}.attn.w_o"], dtype=dtype)
        q = (ln1_out @ w_q).reshape(1, seq_len, config.n_heads, config.head_dim).transpose(
            0, 2, 1, 3
        )
        k = (ln1_out @ w_k).reshape(1, seq_len, config.n_heads, config.head_dim).transpose(
            0, 2, 1, 3
        )
        v = (ln1_out @ w_v).reshape(1, seq_len, config.n_heads, config.head_dim).transpose(
            0, 2, 1, 3
        )
        scores = np.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(config.head_dim)
        layer_mask = _layer_mask_for(
            layer_index=layer,
            n_heads=config.n_heads,
            seq_len=seq_len,
            default_mask=default_mask,
            overrides=validated_overrides,
        )
        pattern = _masked_softmax(cast(FloatArray, scores), layer_mask)
        attn_heads = np.einsum("bhqk,bhkd->bhqd", pattern, v)
        attn_concat = attn_heads.transpose(0, 2, 1, 3).reshape(1, seq_len, config.d_model)
        attn_out = cast(FloatArray, (attn_concat @ w_o).astype(dtype, copy=False))
        if f"{prefix}.attn_pattern" in requested:
            taps_out[f"{prefix}.attn_pattern"] = np.array(pattern, copy=True)
        if f"{prefix}.attn_out" in requested:
            taps_out[f"{prefix}.attn_out"] = np.array(attn_out, copy=True)
        resid_mid = cast(FloatArray, (resid_pre + attn_out).astype(dtype, copy=False))
        if f"{prefix}.resid_mid" in requested:
            taps_out[f"{prefix}.resid_mid"] = np.array(resid_mid, copy=True)
        ln2_out = layernorm_forward(
            resid_mid,
            np.asarray(weights[f"{prefix}.ln2.weight"], dtype=dtype),
            np.asarray(weights[f"{prefix}.ln2.bias"], dtype=dtype),
            config.layer_norm_eps,
        )
        if f"{prefix}.ln2_out" in requested:
            taps_out[f"{prefix}.ln2_out"] = np.array(ln2_out, copy=True)
        if config.mlp_activation is MLPActivation.GELU:
            mlp_hidden = cast(
                FloatArray,
                (ln2_out @ np.asarray(weights[f"{prefix}.mlp.fc1"], dtype=dtype)).astype(
                    dtype, copy=False
                ),
            )
            mlp_activation = gelu_forward(mlp_hidden)
            mlp_out = cast(
                FloatArray,
                (
                    mlp_activation
                    @ np.asarray(weights[f"{prefix}.mlp.fc2"], dtype=dtype)
                ).astype(dtype, copy=False),
            )
        else:
            gate_pre = cast(
                FloatArray,
                (ln2_out @ np.asarray(weights[f"{prefix}.mlp.gate"], dtype=dtype)).astype(
                    dtype, copy=False
                ),
            )
            up = cast(
                FloatArray,
                (ln2_out @ np.asarray(weights[f"{prefix}.mlp.up"], dtype=dtype)).astype(
                    dtype, copy=False
                ),
            )
            mlp_activation = cast(FloatArray, (silu_forward(gate_pre) * up).astype(dtype))
            mlp_out = cast(
                FloatArray,
                (
                    mlp_activation
                    @ np.asarray(weights[f"{prefix}.mlp.down"], dtype=dtype)
                ).astype(dtype, copy=False),
            )
        if f"{prefix}.mlp_out" in requested:
            taps_out[f"{prefix}.mlp_out"] = np.array(mlp_out, copy=True)
        resid_post = cast(FloatArray, (resid_mid + mlp_out).astype(dtype, copy=False))
        if f"{prefix}.resid_post" in requested:
            taps_out[f"{prefix}.resid_post"] = np.array(resid_post, copy=True)
        h = resid_post
        if early_exit_layer == layer:
            break
    final_out = layernorm_forward(
        h,
        np.asarray(weights["ln_final.weight"], dtype=dtype),
        np.asarray(weights["ln_final.bias"], dtype=dtype),
        config.layer_norm_eps,
    )
    if "ln_final" in requested:
        taps_out["ln_final"] = np.array(final_out, copy=True)
    if config.tie_embeddings:
        lm_head = np.asarray(weights["wte"], dtype=dtype).T
    else:
        lm_head = np.asarray(weights["lm_head.weight"], dtype=dtype)
    logits = cast(FloatArray, (final_out @ lm_head).astype(dtype, copy=False))
    if not bool(np.all(np.isfinite(logits))):
        raise FlowSurgeryError(
            "flow surgery produced non-finite logits",
            reason_code="non_finite_logits",
        )
    return logits, taps_out


class FlowCaptureSnapshot(StrictModel):
    """Bounded named-axis capture snapshot for one flow forward pass."""

    api_version: str = FLOW_SURGERY_API_VERSION
    label: str = Field(min_length=1, max_length=200)
    token_ids: tuple[int, ...] = Field(min_length=1)
    positions: tuple[int, ...] = Field(min_length=1)
    captures: tuple[CaptureRecord, ...] = Field(min_length=1)
    named_axes: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    dtype: str
    tolerance: ParityTolerance
    budget: CaptureBudgetSnapshot

    def capture_for(self, label: str) -> CaptureRecord:
        for record in self.captures:
            if record.label == label:
                return record
        raise KeyError(f"no flow capture labelled {label!r}")

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": self.api_version,
            "label": self.label,
            "token_ids": list(self.token_ids),
            "positions": list(self.positions),
            "captures": [record.descriptor() for record in self.captures],
            "named_axes": {key: list(value) for key, value in self.named_axes.items()},
            "dtype": self.dtype,
            "tolerance": self.tolerance.model_dump(mode="json"),
            "budget": self.budget.descriptor(),
        }


class FlowSurgeryResult(StrictModel):
    """Isolated flow-surgery outcome with restoration parity and named axes."""

    api_version: str = FLOW_SURGERY_API_VERSION
    operation: Literal[
        "attention_mask_override", "layer_skip", "layer_reorder", "early_exit"
    ]
    plugin_id: str
    token_ids: tuple[int, ...] = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    named_axes: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    baseline_capture: FlowCaptureSnapshot
    intervened_capture: FlowCaptureSnapshot
    restored_capture: FlowCaptureSnapshot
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
        "flow surgery runs on an isolated predict-only M5·3 session; base weights "
        "stay immutable and restored forward matches baseline within declared dtype "
        "tolerance",
        "attention-mask/reorder/early-exit operations are explicit isolated flow "
        "modifications, not weight mutations or pretrained-model claims",
    )

    def descriptor(self) -> dict[str, object]:
        return {
            **self.model_dump(
                mode="json",
                exclude={
                    "baseline_capture",
                    "intervened_capture",
                    "restored_capture",
                    "baseline_vs_intervened",
                    "restoration_comparison",
                },
            ),
            "baseline_capture": self.baseline_capture.descriptor(),
            "intervened_capture": self.intervened_capture.descriptor(),
            "restored_capture": self.restored_capture.descriptor(),
            "baseline_vs_intervened": self.baseline_vs_intervened.model_dump(mode="json"),
            "restoration_comparison": self.restoration_comparison.model_dump(mode="json"),
        }


class FlowSurgeryEngine:
    """Executes flow-modifying extensions with CaptureBudget and restoration parity."""

    def __init__(
        self,
        session: ModelSession,
        *,
        budget: CaptureBudget | None = None,
        stop_event: Any | None = None,
        measure_peak: bool = False,
    ) -> None:
        if session.has_live_actuator:  # pragma: no cover - literal False
            raise RuntimeError("flow surgery requires an isolated predict-only session")
        self._session = session
        self._stop_event = stop_event
        self._budget = (
            budget
            if budget is not None
            else CaptureBudget(
                dtype=session.identity.dtype,
                session_id="m7.4-flow-surgery",
                stop_event=stop_event,
            )
        )
        self._measure_peak = measure_peak

    @property
    def session(self) -> ModelSession:
        return self._session

    @property
    def backend(self) -> ReferenceTransformer:
        return self._session.backend

    @property
    def config(self) -> ReferenceTransformerConfig:
        return self._session.backend.config

    @property
    def budget(self) -> CaptureBudget:
        return self._budget

    def _check_cancelled(self) -> None:
        if self._stop_event is not None and self._stop_event.is_set():
            raise CaptureCancelledError(
                "flow surgery cancelled cooperatively; UI and Stop path remain responsive"
            )

    def _capture_arrays(
        self,
        label: str,
        token_ids: tuple[int, ...],
        logits: FloatArray,
        taps: Mapping[str, FloatArray],
        requested_sites: Sequence[str],
    ) -> FlowCaptureSnapshot:
        created: list[CaptureRecord] = []
        named_axes: dict[str, tuple[str, ...]] = {}
        try:
            self._check_cancelled()
            logits_record = self._budget.capture(
                f"{label}:raw_logits", logits, axes=("batch", "seq", "vocab")
            )
            created.append(logits_record)
            named_axes["raw_logits"] = ("batch", "seq", "vocab")
            for site in requested_sites:
                axes = axes_for_site(site)
                record = self._budget.capture(
                    f"{label}:{site}", taps[site], axes=axes
                )
                created.append(record)
                named_axes[site] = axes
        except Exception:
            for record in created:
                self._budget.release(record)
            raise
        tolerance = tolerance_for(self._session.identity.dtype)
        return FlowCaptureSnapshot(
            label=label,
            token_ids=token_ids,
            positions=tuple(range(len(token_ids))),
            captures=tuple(created),
            named_axes=named_axes,
            dtype=self._session.identity.dtype.value,
            tolerance=tolerance,
            budget=self._budget.snapshot(),
        )

    def _run_single(
        self,
        tokens: tuple[int, ...],
        *,
        label: str,
        mask_overrides: Sequence[AttentionMaskOverride],
        skipped_layers: frozenset[int],
        layer_order: tuple[int, ...] | None,
        early_exit_layer: int | None,
        capture_sites: Sequence[str],
    ) -> tuple[FlowCaptureSnapshot, FloatArray]:
        logits, taps = _flow_forward(
            self.backend,
            tokens,
            mask_overrides=mask_overrides,
            skipped_layers=skipped_layers,
            layer_order=layer_order,
            early_exit_layer=early_exit_layer,
            taps=capture_sites,
            cancel_check=self._check_cancelled,
        )
        snapshot = self._capture_arrays(label, tokens, logits, taps, capture_sites)
        return snapshot, logits

    def _execute(
        self,
        *,
        operation: Literal[
            "attention_mask_override", "layer_skip", "layer_reorder", "early_exit"
        ],
        tokens: tuple[int, ...],
        parameters: Mapping[str, Any],
        mask_overrides: Sequence[AttentionMaskOverride] = (),
        skipped_layers: frozenset[int] = frozenset(),
        layer_order: tuple[int, ...] | None = None,
        early_exit_layer: int | None = None,
        capture_sites: Sequence[str] = (),
    ) -> FlowSurgeryResult:
        sites = tuple(dict.fromkeys(str(site) for site in capture_sites))
        weights_before = self.backend.base_weights_sha256
        self._check_cancelled()
        baseline, baseline_logits = self._run_single(
            tokens,
            label=f"{operation}:baseline",
            mask_overrides=(),
            skipped_layers=frozenset(),
            layer_order=None,
            early_exit_layer=None,
            capture_sites=sites,
        )
        self._check_cancelled()
        intervened, intervened_logits = self._run_single(
            tokens,
            label=f"{operation}:intervened",
            mask_overrides=mask_overrides,
            skipped_layers=skipped_layers,
            layer_order=layer_order,
            early_exit_layer=early_exit_layer,
            capture_sites=sites,
        )
        self._check_cancelled()
        restored, restored_logits = self._run_single(
            tokens,
            label=f"{operation}:restored",
            mask_overrides=(),
            skipped_layers=frozenset(),
            layer_order=None,
            early_exit_layer=None,
            capture_sites=sites,
        )
        tolerance = tolerance_for(self._session.identity.dtype)
        baseline_vs_intervened = compare_arrays(
            np.asarray(intervened_logits, dtype=np.float64),
            np.asarray(baseline_logits, dtype=np.float64),
            tolerance,
        )
        restoration = compare_arrays(
            np.asarray(restored_logits, dtype=np.float64),
            np.asarray(baseline_logits, dtype=np.float64),
            tolerance,
        )
        weights_after = self.backend.base_weights_sha256
        weights_preserved = weights_before == weights_after
        changed = float(
            np.max(
                np.abs(
                    np.asarray(intervened_logits, dtype=np.float64)
                    - np.asarray(baseline_logits, dtype=np.float64)
                )
            )
        ) > tolerance.max_abs_error
        named_axes = dict(baseline.named_axes)
        return FlowSurgeryResult(
            operation=operation,
            plugin_id=operation,
            token_ids=tokens,
            parameters=dict(parameters),
            named_axes=named_axes,
            baseline_capture=baseline,
            intervened_capture=intervened,
            restored_capture=restored,
            baseline_vs_intervened=baseline_vs_intervened,
            restoration_comparison=restoration,
            changed=changed,
            restoration_passed=restoration.passed and weights_preserved,
            base_weights_preserved=weights_preserved,
            base_weights_sha256=weights_after,
            dtype=self._session.identity.dtype.value,
            tolerance=tolerance,
            budget=self._budget.snapshot(),
        )

    @staticmethod
    def _normalize_tokens(token_ids: Sequence[int]) -> tuple[int, ...]:
        tokens = tuple(int(token) for token in token_ids)
        if not tokens:
            raise FlowSurgeryError("token_ids must be non-empty")
        return tokens

    def run_attention_mask_override(
        self,
        token_ids: Sequence[int],
        override: AttentionMaskOverride,
        *,
        capture_sites: Sequence[str] = (),
    ) -> FlowSurgeryResult:
        tokens = self._normalize_tokens(token_ids)
        return self._execute(
            operation="attention_mask_override",
            tokens=tokens,
            parameters={"attention_mask": override.descriptor()},
            mask_overrides=(override,),
            capture_sites=capture_sites,
        )

    def run_layer_skip(
        self,
        token_ids: Sequence[int],
        layers: Sequence[int],
        *,
        capture_sites: Sequence[str] = (),
    ) -> FlowSurgeryResult:
        tokens = self._normalize_tokens(token_ids)
        skipped = tuple(sorted(set(int(layer) for layer in layers)))
        if not skipped:
            raise FlowSurgeryError("layer skip requires at least one layer")
        if any(layer < 0 or layer >= self.config.n_layers for layer in skipped):
            raise FlowSurgeryError(
                f"skipped layer outside [0, {self.config.n_layers})",
                reason_code="layer_index_mismatch",
            )
        return self._execute(
            operation="layer_skip",
            tokens=tokens,
            parameters={"skipped_layers": list(skipped)},
            skipped_layers=frozenset(skipped),
            capture_sites=capture_sites,
        )

    def run_layer_reorder(
        self,
        token_ids: Sequence[int],
        layer_order: Sequence[int],
        *,
        capture_sites: Sequence[str] = (),
    ) -> FlowSurgeryResult:
        tokens = self._normalize_tokens(token_ids)
        order = _normalize_layer_order(layer_order, self.config.n_layers)
        return self._execute(
            operation="layer_reorder",
            tokens=tokens,
            parameters={"layer_order": list(order)},
            layer_order=order,
            capture_sites=capture_sites,
        )

    def run_early_exit(
        self,
        token_ids: Sequence[int],
        layer_index: int,
        *,
        capture_sites: Sequence[str] = (),
    ) -> FlowSurgeryResult:
        tokens = self._normalize_tokens(token_ids)
        layer = int(layer_index)
        if not 0 <= layer < self.config.n_layers:
            raise FlowSurgeryError(
                f"early exit layer {layer} outside [0, {self.config.n_layers})",
                reason_code="layer_index_mismatch",
            )
        return self._execute(
            operation="early_exit",
            tokens=tokens,
            parameters={"early_exit_layer": layer},
            early_exit_layer=layer,
            capture_sites=capture_sites,
        )

    def early_exit_logits(
        self, token_ids: Sequence[int], layer_index: int
    ) -> FloatArray:
        """Project the residual after ``layer_index`` through ln_final + LM head."""

        tokens = self._normalize_tokens(token_ids)
        logits, _ = _flow_forward(
            self.backend,
            tokens,
            early_exit_layer=int(layer_index),
            cancel_check=self._check_cancelled,
        )
        return logits

    def run_plan(
        self,
        token_ids: Sequence[int],
        plan: InterventionPlan,
        *,
        capture_sites: Sequence[str] = (),
    ) -> FlowSurgeryResult:
        """Execute a plan returned by one of the registered flow-surgery plugins."""

        flow_operation = plan.metadata.get("flow_operation")
        if flow_operation == "attention_mask_override":
            mask_meta = plan.metadata.get("attention_mask")
            if not isinstance(mask_meta, Mapping):
                raise FlowSurgeryError(
                    "plan metadata is missing attention_mask", reason_code="invalid_plan"
                )
            allowed_raw = mask_meta.get("allowed")
            if not isinstance(allowed_raw, list):
                allowed_raw = list(cast(Sequence[Any], mask_meta.get("allowed", [])))
            allowed = np.asarray(allowed_raw, dtype=np.bool_)
            layers_raw = mask_meta.get("layers")
            heads_raw = mask_meta.get("heads")
            override = AttentionMaskOverride(
                allowed=allowed,
                layers=(
                    tuple(int(item) for item in cast(Sequence[int], layers_raw))
                    if isinstance(layers_raw, list)
                    else None
                ),
                heads=(
                    tuple(int(item) for item in cast(Sequence[int], heads_raw))
                    if isinstance(heads_raw, list)
                    else None
                ),
                label=str(mask_meta.get("label", "custom_attention_mask")),
            )
            return self.run_attention_mask_override(
                token_ids, override, capture_sites=capture_sites
            )
        if flow_operation == "layer_skip":
            return self.run_layer_skip(
                token_ids,
                cast(Sequence[int], plan.metadata.get("skipped_layers", [])),
                capture_sites=capture_sites,
            )
        if flow_operation == "layer_reorder":
            return self.run_layer_reorder(
                token_ids,
                cast(Sequence[int], plan.metadata.get("layer_order", [])),
                capture_sites=capture_sites,
            )
        if flow_operation == "early_exit":
            return self.run_early_exit(
                token_ids,
                int(plan.metadata.get("early_exit_layer", 0)),
                capture_sites=capture_sites,
            )
        raise FlowSurgeryError(
            f"plan for plugin {plan.plugin_id!r} is not a flow-surgery plan",
            reason_code="invalid_plan",
        )


# ----------------------------------------------------------------- M7·1 plugins


def _capability_availability(
    plugin_id: str, context: InternalsPluginContext
) -> PluginAvailability:
    report = context.session.capability_report
    missing: list[str] = []
    reasons: list[str] = []
    for capability in _REQUIRED_CAPABILITIES:
        blocked = report.blocked_report(capability, operation=plugin_id)
        if blocked is not None:
            missing.append(capability.value)
            reasons.append(f"{capability.value}: {blocked.reason}")
    if missing:
        return PluginAvailability(
            plugin_id=plugin_id,
            available=False,
            reason="; ".join(reasons),
            missing_capabilities=tuple(missing),
        )
    return PluginAvailability(
        plugin_id=plugin_id,
        available=True,
        reason="all required M5·3 capabilities are empirically supported on this session",
    )


def _plan_id(plugin_id: str, metadata: Mapping[str, Any]) -> str:
    payload = repr(sorted((str(key), repr(value)) for key, value in metadata.items()))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"{plugin_id}-{digest}"


def _normalize_int_tuple(
    value: Any, *, name: str, allow_scalar: bool = False
) -> tuple[int, ...]:
    if isinstance(value, bool):
        raise FlowSurgeryError(f"{name} must be integer(s), not bool")
    if isinstance(value, (int, np.integer)):
        if not allow_scalar:
            raise FlowSurgeryError(f"{name} must be a sequence of integers")
        return (int(value),)
    if isinstance(value, (list, tuple)):
        items = tuple(int(item) for item in cast(Sequence[Any], value))
        if not items:
            raise FlowSurgeryError(f"{name} must be non-empty")
        if len(set(items)) != len(items):
            raise FlowSurgeryError(f"{name} must be unique")
        return items
    raise FlowSurgeryError(f"{name} must be an integer sequence")


class AttentionMaskOverridePlugin:
    """M7·1 registry plugin declaring an isolated attention-mask override."""

    _SPEC = InternalsPluginSpec(
        plugin_id=ATTENTION_MASK_PLUGIN_ID,
        kind="attention_mask_override",
        version="1.0",
        description=(
            "Override causal/head attention masks for selected layers/heads on an "
            "isolated flow forward; executed by the M7·4 FlowSurgeryEngine with named "
            "axes, CaptureBudget handles and baseline restoration parity."
        ),
        requires_capabilities=_REQUIRED_CAPABILITIES,
        implemented_by_ticket="M7·4",
    )

    @property
    def spec(self) -> InternalsPluginSpec:
        return self._SPEC

    def availability(self, context: InternalsPluginContext) -> PluginAvailability:
        return _capability_availability(self._SPEC.plugin_id, context)

    def build(
        self,
        context: InternalsPluginContext,
        parameters: Mapping[str, Any] | None = None,
    ) -> InterventionPlan:
        params = dict(parameters or {})
        allowed_raw = params.get("allowed")
        if allowed_raw is None:
            raise FlowSurgeryError(
                "attention_mask_override requires an 'allowed' boolean matrix"
            )
        allowed = np.asarray(allowed_raw, dtype=np.bool_)
        if allowed.ndim not in (2, 3) or allowed.shape[-2] != allowed.shape[-1]:
            raise FlowSurgeryError(
                "attention mask override 'allowed' must be square (query, key) or "
                "(n_heads, query, key)",
                reason_code="invalid_attention_mask_shape",
            )
        seq_len = int(allowed.shape[-1])
        token_ids_raw = params.get("token_ids")
        if token_ids_raw is not None and len(cast(Sequence[int], token_ids_raw)) != seq_len:
            raise FlowSurgeryError(
                "attention mask override shape must match token_ids length",
                reason_code="attention_mask_shape_mismatch",
            )
        layers = (
            _normalize_int_tuple(params["layers"], name="layers")
            if params.get("layers") is not None
            else None
        )
        heads = (
            _normalize_int_tuple(params["heads"], name="heads")
            if params.get("heads") is not None
            else None
        )
        if layers is not None and any(layer >= context.config.n_layers for layer in layers):
            raise FlowSurgeryError(
                f"attention mask layer outside [0, {context.config.n_layers})",
                reason_code="layer_index_mismatch",
            )
        if heads is not None and any(head >= context.config.n_heads for head in heads):
            raise FlowSurgeryError(
                f"attention mask head outside [0, {context.config.n_heads})",
                reason_code="invalid_head_index",
            )
        override = AttentionMaskOverride(
            allowed=allowed,
            layers=layers,
            heads=heads,
            label=str(params.get("label", "custom_attention_mask")),
        )
        metadata: dict[str, Any] = {
            "flow_operation": "attention_mask_override",
            "attention_mask": {
                "allowed": allowed.tolist(),
                "layers": list(layers) if layers is not None else None,
                "heads": list(heads) if heads is not None else None,
                "label": override.label,
                "shape": list(allowed.shape),
            },
            "requires_flow_runtime": True,
            "token_ids_length": seq_len,
            "parameter_changes": 0,
        }
        return InterventionPlan(
            intervention_id=_plan_id(self._SPEC.plugin_id, metadata),
            plugin_id=self._SPEC.plugin_id,
            description=(
                f"Override attention mask ({override.label}) for layers="
                f"{list(layers) if layers is not None else 'all'} heads="
                f"{list(heads) if heads is not None else 'all'}"
            ),
            edits=(),
            metadata=metadata,
        )


class LayerSkipPlugin:
    """M7·1 registry plugin building exact residual-bypass layer skip edits."""

    _SPEC = InternalsPluginSpec(
        plugin_id=LAYER_SKIP_PLUGIN_ID,
        kind="layer_skip",
        version="1.0",
        description=(
            "Skip selected transformer layers by zeroing their attention and MLP "
            "outputs so the pre-norm residual bypasses the block exactly; also "
            "executable through the M7·4 FlowSurgeryEngine."
        ),
        requires_capabilities=_REQUIRED_CAPABILITIES,
        implemented_by_ticket="M7·4",
    )

    @property
    def spec(self) -> InternalsPluginSpec:
        return self._SPEC

    def availability(self, context: InternalsPluginContext) -> PluginAvailability:
        return _capability_availability(self._SPEC.plugin_id, context)

    def build(
        self,
        context: InternalsPluginContext,
        parameters: Mapping[str, Any] | None = None,
    ) -> InterventionPlan:
        params = dict(parameters or {})
        if "layers" in params:
            layers = _normalize_int_tuple(params["layers"], name="layers")
        elif "layer" in params:
            layers = _normalize_int_tuple(params["layer"], name="layer", allow_scalar=True)
        else:
            raise FlowSurgeryError("layer_skip requires 'layers' or 'layer'")
        if any(layer < 0 or layer >= context.config.n_layers for layer in layers):
            raise FlowSurgeryError(
                f"skipped layer outside [0, {context.config.n_layers})",
                reason_code="layer_index_mismatch",
            )
        edits: list[ActivationEdit] = []
        for layer in sorted(layers):
            edits.append(ActivationEdit.zero(f"blocks.{layer}.attn_out"))
            edits.append(ActivationEdit.zero(f"blocks.{layer}.mlp_out"))
        metadata: dict[str, Any] = {
            "flow_operation": "layer_skip",
            "skipped_layers": sorted(layers),
            "requires_flow_runtime": False,
            "residual_bypass_sites": [
                site
                for layer in sorted(layers)
                for site in (f"blocks.{layer}.attn_out", f"blocks.{layer}.mlp_out")
            ],
            "parameter_changes": 0,
        }
        return InterventionPlan(
            intervention_id=_plan_id(
                self._SPEC.plugin_id,
                {"skipped_layers": sorted(layers), "token_ids": params.get("token_ids")},
            ),
            plugin_id=self._SPEC.plugin_id,
            description=(
                f"Skip layer(s) {sorted(layers)} by zeroing attention and MLP outputs "
                "on the isolated residual stream"
            ),
            edits=tuple(edits),
            metadata=metadata,
        )


class LayerReorderPlugin:
    """M7·1 registry plugin declaring a validated transformer block reorder."""

    _SPEC = InternalsPluginSpec(
        plugin_id=LAYER_REORDER_PLUGIN_ID,
        kind="layer_reorder",
        version="1.0",
        description=(
            "Execute transformer blocks in a validated permutation of layer order on "
            "an isolated flow forward; executed by the M7·4 FlowSurgeryEngine."
        ),
        requires_capabilities=_REQUIRED_CAPABILITIES,
        implemented_by_ticket="M7·4",
    )

    @property
    def spec(self) -> InternalsPluginSpec:
        return self._SPEC

    def availability(self, context: InternalsPluginContext) -> PluginAvailability:
        return _capability_availability(self._SPEC.plugin_id, context)

    def build(
        self,
        context: InternalsPluginContext,
        parameters: Mapping[str, Any] | None = None,
    ) -> InterventionPlan:
        params = dict(parameters or {})
        raw_order = params.get("layer_order")
        if not isinstance(raw_order, (list, tuple)):
            raise FlowSurgeryError("layer_reorder requires a 'layer_order' sequence")
        order = tuple(int(item) for item in cast(Sequence[Any], raw_order))
        if len(order) != context.config.n_layers or set(order) != set(
            range(context.config.n_layers)
        ):
            raise FlowSurgeryError(
                f"layer_order must be a permutation of 0..{context.config.n_layers - 1}",
                reason_code="invalid_layer_order",
            )
        metadata: dict[str, Any] = {
            "flow_operation": "layer_reorder",
            "layer_order": list(order),
            "requires_flow_runtime": True,
            "parameter_changes": 0,
        }
        return InterventionPlan(
            intervention_id=_plan_id(
                self._SPEC.plugin_id,
                {"layer_order": list(order), "token_ids": params.get("token_ids")},
            ),
            plugin_id=self._SPEC.plugin_id,
            description=f"Execute transformer blocks in layer order {list(order)}",
            edits=(),
            metadata=metadata,
        )


class EarlyExitPlugin:
    """M7·1 registry plugin declaring an early-exit residual projection."""

    _SPEC = InternalsPluginSpec(
        plugin_id=EARLY_EXIT_PLUGIN_ID,
        kind="early_exit",
        version="1.0",
        description=(
            "Exit after a named layer and project the residual stream through ln_final "
            "and the LM head on an isolated flow forward; executed by the M7·4 "
            "FlowSurgeryEngine."
        ),
        requires_capabilities=_REQUIRED_CAPABILITIES,
        implemented_by_ticket="M7·4",
    )

    @property
    def spec(self) -> InternalsPluginSpec:
        return self._SPEC

    def availability(self, context: InternalsPluginContext) -> PluginAvailability:
        return _capability_availability(self._SPEC.plugin_id, context)

    def build(
        self,
        context: InternalsPluginContext,
        parameters: Mapping[str, Any] | None = None,
    ) -> InterventionPlan:
        params = dict(parameters or {})
        raw_layer = params.get("early_exit_layer", params.get("layer_index"))
        if raw_layer is None or isinstance(raw_layer, bool):
            raise FlowSurgeryError(
                "early_exit requires integer 'early_exit_layer' (or 'layer_index')"
            )
        layer = int(cast(Any, raw_layer))
        if not 0 <= layer < context.config.n_layers:
            raise FlowSurgeryError(
                f"early_exit_layer {layer} outside [0, {context.config.n_layers})",
                reason_code="layer_index_mismatch",
            )
        metadata: dict[str, Any] = {
            "flow_operation": "early_exit",
            "early_exit_layer": layer,
            "requires_flow_runtime": True,
            "projection": "ln_final -> lm_head",
            "parameter_changes": 0,
        }
        return InterventionPlan(
            intervention_id=_plan_id(
                self._SPEC.plugin_id,
                {"early_exit_layer": layer, "token_ids": params.get("token_ids")},
            ),
            plugin_id=self._SPEC.plugin_id,
            description=(
                f"Early-exit projection after layer {layer} through ln_final and LM head"
            ),
            edits=(),
            metadata=metadata,
        )


def flow_surgery_plugins() -> tuple[InternalsInterventionPlugin, ...]:
    """Fresh instances of the four M7·4 flow-surgery M7·1 plugins."""

    return (
        AttentionMaskOverridePlugin(),
        LayerSkipPlugin(),
        LayerReorderPlugin(),
        EarlyExitPlugin(),
    )


def register_flow_surgery_plugins(
    registry: InternalsPluginRegistry | None = None,
) -> tuple[InternalsPluginSpec, ...]:
    """Idempotently register all flow-surgery plugins with the M7·1 registry."""

    target = registry if registry is not None else shared_internals_registry()
    specs: list[InternalsPluginSpec] = []
    for plugin in flow_surgery_plugins():
        if plugin.spec.plugin_id in target:
            specs.append(target.get(plugin.spec.plugin_id).spec)
        else:
            registered = (
                target.register(plugin)
                if registry is not None
                else register_internals_plugin(plugin)
            )
            specs.append(registered.spec)
    return tuple(specs)


# Register with the shared M7·1 registry at import time without touching M7·1 files.
register_flow_surgery_plugins()

__all__ = [
    "ATTENTION_MASK_PLUGIN_ID",
    "EARLY_EXIT_PLUGIN_ID",
    "FLOW_SURGERY_API_VERSION",
    "FLOW_SURGERY_PLUGIN_IDS",
    "LAYER_REORDER_PLUGIN_ID",
    "LAYER_SKIP_PLUGIN_ID",
    "AttentionMaskOverride",
    "AttentionMaskOverridePlugin",
    "EarlyExitPlugin",
    "FlowCaptureSnapshot",
    "FlowSurgeryEngine",
    "FlowSurgeryResult",
    "LayerReorderPlugin",
    "LayerSkipPlugin",
    "default_causal_mask",
    "diagonal_only_mask",
    "flow_surgery_plugins",
    "register_flow_surgery_plugins",
    "sliding_window_mask",
]
