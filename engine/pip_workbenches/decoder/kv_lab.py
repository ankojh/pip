"""KV cache inspection and editing lab built on M5·3 sessions (M7·3).

M5·3 remains the single owner of model sessions, cache binding keys, suffix
invalidation and tensor-handle storage. This module consumes a
:class:`~pip_workbenches.session.session.ModelSession` and its immutable
:class:`~pip_workbenches.session.reference_backend.KVCacheState`, never
creating a second session manager or cache-binding registry.

Every KV operation is explicitly gated on the empirically probed M5·3
``kv_fork_edit`` capability. When the probe failed or the capability is
disabled, feature statuses carry a concrete reason and operations raise the
typed :class:`~pip_workbenches.session.probes.UnsupportedOperationError`.
Inspection stores named K/V tensor views through the M5·3
:class:`~pip_workbenches.session.handles.TensorHandleStore` with explicit dtype,
shape, axes and byte size. Edits always operate on an isolated fork; the
baseline bound cache stays untouched and can be snapshotted/restored via
M5·3 session APIs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal, Self, cast

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_workbenches.session.handles import HandleLifetime, TensorHandle
from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.parity import (
    ParityTolerance,
    compare_arrays,
    tolerance_for,
)
from pip_workbenches.session.probes import ResearchCapability
from pip_workbenches.session.reference_backend import (
    FloatArray,
    KVCacheState,
)
from pip_workbenches.session.session import (
    ModelSession,
    PrefixState,
    SessionForwardResult,
)

KV_LAB_API_VERSION: Final = "m7.3.kv-cache-lab.v1"
ATTENTION_SINK_CITATION: Final = (
    "Xiao et al., 2024, Efficient Streaming Language Models with Attention Sinks "
    "(StreamingLLM)"
)
ATTENTION_SINK_REVISION: Final = "m7.3.attention-sink-retention.v1"
KV_TENSOR_AXES: Final[tuple[str, ...]] = (
    "batch",
    "kv_head",
    "sequence_pos",
    "head_dim",
)


class KVLabError(RuntimeError):
    """Base error for KV lab coordinate/edit/quantization failures."""


class KVCoordinateError(KVLabError):
    """A named K/V coordinate is outside the live cache shape."""


class KVLabFeature(StrEnum):
    """Operation-gated KV lab features mirrored by Swift L4 views."""

    PREFIX_REUSE = "prefix_reuse"
    SELECTIVE_EVICTION = "selective_eviction"
    KV_QUANTIZATION = "kv_quantization"
    ATTENTION_SINK_RETENTION = "attention_sink_retention"
    RAW_KV_EDIT = "raw_kv_edit"


KV_FEATURE_ORDER: Final[tuple[KVLabFeature, ...]] = tuple(KVLabFeature)


class KVLabFeatureStatus(StrictModel):
    """Enabled/disabled state and exact reason for one KV lab operation."""

    feature: KVLabFeature
    enabled: bool
    reason: str = Field(min_length=1, max_length=1_200)
    required_capability: ResearchCapability = ResearchCapability.KV_FORK_EDIT
    backend_id: str = Field(min_length=1, max_length=200)


class KVCoordinates(StrictModel):
    """Named K/V tensor coordinate ``(layer, kv_head, sequence_pos, head_dim)``."""

    kind: Literal["k", "v"]
    layer: int = Field(ge=0)
    kv_head: int = Field(ge=0)
    sequence_pos: int = Field(ge=0)
    head_dim: int = Field(ge=0)


class KVEdit(StrictModel):
    """One named K/V tensor edit operation."""

    coordinates: KVCoordinates
    operation: Literal["set", "add", "scale", "zero"]
    value: float = 0.0

    @model_validator(mode="after")
    def _value_is_valid(self) -> Self:
        if not math.isfinite(self.value):
            raise ValueError("KV edit value must be finite")
        if self.operation in {"add", "scale"} and not math.isfinite(self.value):
            raise ValueError("KV edit delta/scale must be finite")
        return self


class KVInspectionResult(StrictModel):
    """Named K/V tensor inspection with M5·3 TensorHandleStore metadata."""

    api_version: str = KV_LAB_API_VERSION
    cache_id: str
    coordinates: KVCoordinates
    sequence_index: int = Field(ge=0)
    batch_index: int = Field(default=0, ge=0)
    value: float
    handle: TensorHandle
    axes: tuple[str, ...] = KV_TENSOR_AXES
    shape: tuple[int, ...]
    dtype: str
    byte_size: int = Field(ge=0)
    layer_count: int = Field(ge=0)
    n_heads: int = Field(ge=0)
    head_dim: int = Field(ge=0)
    seq_len: int = Field(ge=0)

    @property
    def tensor_descriptor(self) -> dict[str, object]:
        """JSON-safe metadata only (dtype/shape/axes/byte_size, no raw tensor)."""

        return self.handle.descriptor()


class KVEditRecord(StrictModel):
    """One applied edit result for evidence/tracing."""

    coordinates: KVCoordinates
    operation: Literal["set", "add", "scale", "zero"]
    value: float
    before: float
    after: float
    changed: bool


class KVEditedCache:
    """Isolated editable copy of a M5·3-owned cache with provenance metadata."""

    def __init__(
        self,
        *,
        cache_id: str,
        baseline_digest: str,
        edited_digest: str,
        cache: KVCacheState,
        edits: tuple[KVEditRecord, ...],
        changed_element_count: int,
        feature: KVLabFeature,
    ) -> None:
        self.cache_id = cache_id
        self.baseline_digest = baseline_digest
        self.edited_digest = edited_digest
        self.cache = cache
        self.edits = edits
        self.changed_element_count = changed_element_count
        self.feature = feature

    @property
    def positions(self) -> tuple[int, ...]:
        """Absolute cached token positions retained by this fork."""

        return self.cache.positions

    @property
    def byte_size(self) -> int:
        """Exact bytes occupied by the edited cache."""

        return self.cache.byte_size

    def descriptor(self) -> dict[str, JsonValue]:
        """JSON-safe metadata (no raw tensors)."""

        return {
            "api_version": KV_LAB_API_VERSION,
            "cache_id": self.cache_id,
            "feature": self.feature.value,
            "baseline_digest": self.baseline_digest,
            "edited_digest": self.edited_digest,
            "baseline_unchanged": self.baseline_digest != self.edited_digest
            or self.changed_element_count == 0,
            "changed_element_count": self.changed_element_count,
            "byte_size": self.byte_size,
            "positions": list(self.positions),
            "layer_count": self.cache.layer_count,
            "n_heads": self.cache.n_heads,
            "head_dim": self.cache.head_dim,
            "dtype": self.cache.dtype.value,
            "edits": [edit.model_dump(mode="json") for edit in self.edits],
        }


class KVQuantizationReport(StrictModel):
    """Symmetric int8 quantization error readout and compressed byte ledger."""

    api_version: str = KV_LAB_API_VERSION
    granularity: Literal["per_token", "per_head"]
    quantized_dtype: Literal["int8"] = "int8"
    original_dtype: str
    original_byte_size: int = Field(ge=0)
    quantized_byte_size: int = Field(ge=0)
    scale_byte_size: int = Field(ge=0)
    compression_ratio: float = Field(ge=0.0)
    max_abs_error: float = Field(ge=0.0)
    mean_abs_error: float = Field(ge=0.0)
    rmse: float = Field(ge=0.0)
    per_layer_max_abs_errors: tuple[float, ...] = ()
    layer_count: int = Field(ge=0)
    n_heads: int = Field(ge=0)
    seq_len: int = Field(ge=0)
    head_dim: int = Field(ge=0)
    formula: str = "q = round(x / scale).clip(-127, 127); x_hat = q * scale"

    @property
    def total_quantized_bytes(self) -> int:
        """Quantized int8 data bytes plus per-token/head scale bytes."""

        return self.quantized_byte_size + self.scale_byte_size


class KVQuantizedCache:
    """Dequantized cache for decoding plus honest quantization error report."""

    def __init__(
        self,
        *,
        cache: KVCacheState,
        report: KVQuantizationReport,
        quantized_layers: tuple[npt.NDArray[np.int8], ...] | None = None,
        cache_id: str | None = None,
    ) -> None:
        self.cache = cache
        self.report = report
        self.quantized_layers = quantized_layers or ()
        self.cache_id = cache_id

    @property
    def positions(self) -> tuple[int, ...]:
        """Retained cache positions."""

        return self.cache.positions


class KVSinkRetentionResult:
    """Attention-sink retention result: sink tokens + sliding recent window."""

    def __init__(
        self,
        *,
        cache: KVCacheState,
        original_positions: tuple[int, ...],
        retained_positions: tuple[int, ...],
        sink_tokens: int,
        recent_window: int,
        citation: str = ATTENTION_SINK_CITATION,
        implementation_revision: str = ATTENTION_SINK_REVISION,
        cache_id: str | None = None,
    ) -> None:
        self.cache = cache
        self.original_positions = original_positions
        self.retained_positions = retained_positions
        self.sink_tokens = sink_tokens
        self.recent_window = recent_window
        self.citation = citation
        self.implementation_revision = implementation_revision
        self.cache_id = cache_id

    @property
    def removed_token_count(self) -> int:
        """Number of cached positions evicted from the middle."""

        return len(self.original_positions) - len(self.retained_positions)

    def descriptor(self) -> dict[str, JsonValue]:
        """JSON-safe descriptor including paper citation and revision."""

        return {
            "api_version": KV_LAB_API_VERSION,
            "citation": self.citation,
            "implementation_revision": self.implementation_revision,
            "sink_tokens": self.sink_tokens,
            "recent_window": self.recent_window,
            "original_positions": list(self.original_positions),
            "retained_positions": list(self.retained_positions),
            "removed_token_count": self.removed_token_count,
            "retained_byte_size": self.cache.byte_size,
            "retained_digest": self.cache.digest(),
        }


class KVComparisonResult(StrictModel):
    """Declared-tolerance comparison of cached/edited decode vs uncached reference."""

    api_version: str = KV_LAB_API_VERSION
    passed: bool
    dtype: ResearchDtype
    tolerance: ParityTolerance
    prefix_len: int = Field(ge=0)
    compared_positions: tuple[int, ...] = ()
    max_abs_error: float = Field(ge=0.0)
    max_rel_error: float = Field(ge=0.0)
    element_count: int = Field(ge=0)
    source: Literal["bound_cache", "edited_cache"]
    baseline_digest: str | None = None
    edited_digest: str | None = None
    detail: str = Field(min_length=1, max_length=1_000)


class KVBoundCacheSnapshot(StrictModel):
    """M5·3 snapshot/restore evidence with cache digests and binding."""

    api_version: str = KV_LAB_API_VERSION
    cache_id: str
    snapshot_cache_id: str
    snapshot_digest: str
    restored_digest: str
    restored_identity_matches: bool
    binding: dict[str, JsonValue]
    detail: str = Field(min_length=1, max_length=1_000)


@dataclass(frozen=True)
class KVPrefixReuseResult:
    """Decoded logits from a bound M5·3 prefix plus child cache identity."""

    cache_id: str
    child_cache_id: str
    suffix_token_ids: tuple[int, ...]
    positions: tuple[int, ...]
    raw_logits: npt.NDArray[np.float64]
    binding_descriptor: dict[str, JsonValue]


def _cache_from_session(session: ModelSession, cache_id: str) -> KVCacheState:
    """Read M5·3's live bound cache after validating it through M5·3 APIs.

    M5·3 owns binding validity and cache identity. We first call the public
    ``bound_prefix`` API so stale/missing caches raise the M5·3
    :class:`StaleCacheBindingError`; then we read the immutable state only to
    fork/inspect a copy. We never assign back to or own the binding record.
    """

    session.bound_prefix(cache_id)
    record = session._caches.get(cache_id)
    if record is None or record.cache is None:
        # Public API above normally raises; keep an explicit fail-closed guard.
        raise KVLabError(f"bound cache {cache_id!r} has no live KV state")
    return record.cache


def _json_mapping(values: Mapping[str, object]) -> dict[str, JsonValue]:
    return {str(key): cast(JsonValue, value) for key, value in values.items()}


def _tensor_for_kind(cache: KVCacheState, kind: str, layer: int) -> FloatArray:
    if layer < 0 or layer >= cache.layer_count:
        raise KVCoordinateError(
            f"layer {layer} is outside [0, {cache.layer_count})"
        )
    return cache.k[layer] if kind == "k" else cache.v[layer]


def _resolve_coordinate(
    cache: KVCacheState, coordinates: KVCoordinates
) -> tuple[int, int, int]:
    if coordinates.layer >= cache.layer_count:
        raise KVCoordinateError(
            f"layer {coordinates.layer} is outside [0, {cache.layer_count})"
        )
    if coordinates.kv_head >= cache.n_heads:
        raise KVCoordinateError(
            f"kv_head {coordinates.kv_head} is outside [0, {cache.n_heads})"
        )
    if coordinates.head_dim >= cache.head_dim:
        raise KVCoordinateError(
            f"head_dim {coordinates.head_dim} is outside [0, {cache.head_dim})"
        )
    try:
        sequence_index = cache.positions.index(coordinates.sequence_pos)
    except ValueError as exc:
        raise KVCoordinateError(
            f"sequence_pos {coordinates.sequence_pos} is not present in cached positions "
            f"{list(cache.positions)}"
        ) from exc
    return coordinates.layer, coordinates.kv_head, sequence_index


def _replace_tensor(
    cache: KVCacheState, *, kind: str, layer: int, array: FloatArray
) -> KVCacheState:
    new_k = list(cache.k)
    new_v = list(cache.v)
    if kind == "k":
        new_k[layer] = array
    else:
        new_v[layer] = array
    return KVCacheState(
        k=tuple(new_k),
        v=tuple(new_v),
        positions=cache.positions,
        dtype=cache.dtype,
    )


def inspect_kv_tensor(
    session: ModelSession,
    cache_id: str,
    coordinates: KVCoordinates,
) -> KVInspectionResult:
    """Inspect one named K/V coordinate and store the named layer tensor handle."""

    session.require_capability(
        ResearchCapability.KV_FORK_EDIT, operation="kv_lab.inspect_tensor"
    )
    cache = _cache_from_session(session, cache_id)
    layer, head, seq_index = _resolve_coordinate(cache, coordinates)
    tensor = _tensor_for_kind(cache, coordinates.kind, layer)
    value = float(tensor[0, head, seq_index, coordinates.head_dim])
    handle = session.tensor_store.put(
        tensor,
        session_id=session.session_id,
        axes=KV_TENSOR_AXES,
        lifetime_scope=HandleLifetime.STEP,
    )
    return KVInspectionResult(
        cache_id=cache_id,
        coordinates=coordinates,
        sequence_index=seq_index,
        value=value,
        handle=handle,
        axes=KV_TENSOR_AXES,
        shape=tuple(int(dim) for dim in tensor.shape),
        dtype=str(tensor.dtype),
        byte_size=int(tensor.nbytes),
        layer_count=cache.layer_count,
        n_heads=cache.n_heads,
        head_dim=cache.head_dim,
        seq_len=cache.seq_len,
    )


def edit_kv_cache(
    session: ModelSession,
    cache_id: str,
    edits: Sequence[KVEdit],
) -> KVEditedCache:
    """Apply named K/V edits to an isolated fork; baseline stays immutable."""

    session.require_capability(
        ResearchCapability.KV_FORK_EDIT, operation="kv_lab.edit_kv_cache"
    )
    baseline = _cache_from_session(session, cache_id)
    baseline_digest = baseline.digest()
    work = baseline.fork()
    records: list[KVEditRecord] = []
    changed_count = 0
    for edit in edits:
        layer, head, seq_index = _resolve_coordinate(work, edit.coordinates)
        tensor = _tensor_for_kind(work, edit.coordinates.kind, layer)
        array = np.array(tensor, copy=True)
        before = float(array[0, head, seq_index, edit.coordinates.head_dim])
        if edit.operation == "set":
            after = float(edit.value)
        elif edit.operation == "add":
            after = before + float(edit.value)
        elif edit.operation == "scale":
            after = before * float(edit.value)
        else:
            after = 0.0
        array[0, head, seq_index, edit.coordinates.head_dim] = after
        work = _replace_tensor(
            work,
            kind=edit.coordinates.kind,
            layer=layer,
            array=array.astype(tensor.dtype, copy=False),
        )
        changed = after != before
        if changed:
            changed_count += 1
        records.append(
            KVEditRecord(
                coordinates=edit.coordinates,
                operation=edit.operation,
                value=edit.value,
                before=before,
                after=float(array[0, head, seq_index, edit.coordinates.head_dim]),
                changed=changed,
            )
        )
    # Check the M5·3-owned baseline was never mutated by our fork edit.
    baseline_after = _cache_from_session(session, cache_id)
    if baseline_after.digest() != baseline_digest:
        raise KVLabError("baseline bound cache changed during isolated fork edit")
    return KVEditedCache(
        cache_id=cache_id,
        baseline_digest=baseline_digest,
        edited_digest=work.digest(),
        cache=work,
        edits=tuple(records),
        changed_element_count=changed_count,
        feature=KVLabFeature.RAW_KV_EDIT,
    )


def selective_eviction(
    cache: KVCacheState,
    *,
    evict_positions: Sequence[int] = (),
    keep_positions: Sequence[int] | None = None,
) -> KVCacheState:
    """Return a cache keeping only selected absolute positions (immutable copy)."""

    positions = list(cache.positions)
    if keep_positions is not None and evict_positions:
        raise KVLabError("provide either keep_positions or evict_positions, not both")
    if keep_positions is not None:
        requested = [int(pos) for pos in keep_positions]
        unknown = [pos for pos in requested if pos not in positions]
        if unknown:
            raise KVCoordinateError(
                f"keep_positions contains positions not in cache: {unknown}"
            )
        keep = sorted(set(requested))
    else:
        evicted = {int(pos) for pos in evict_positions}
        unknown = sorted(evicted - set(positions))
        if unknown:
            raise KVCoordinateError(
                f"evict_positions contains positions not in cache: {unknown}"
            )
        keep = [pos for pos in positions if pos not in evicted]
    if not keep:
        raise KVLabError("selective eviction cannot remove every cached position")
    indices = np.asarray([positions.index(pos) for pos in keep], dtype=np.int64)
    new_k = tuple(
        np.array(layer[:, :, indices, :], copy=True) for layer in cache.k
    )
    new_v = tuple(
        np.array(layer[:, :, indices, :], copy=True) for layer in cache.v
    )
    return KVCacheState(
        k=new_k,
        v=new_v,
        positions=tuple(keep),
        dtype=cache.dtype,
    )


def retain_attention_sinks(
    cache: KVCacheState,
    *,
    sink_tokens: int = 4,
    recent_window: int = 4,
) -> KVSinkRetentionResult:
    """Keep initial attention-sink tokens plus a sliding recent window (Xiao 2024)."""

    if sink_tokens < 1:
        raise KVLabError("attention-sink retention requires at least one sink token")
    if recent_window < 1:
        raise KVLabError("attention-sink retention requires recent_window >= 1")
    positions = list(cache.positions)
    if len(positions) <= sink_tokens + recent_window:
        retained = list(positions)
    else:
        head = positions[:sink_tokens]
        window = positions[-recent_window:]
        retained = list(dict.fromkeys([*head, *window]))
    new_cache = selective_eviction(cache, keep_positions=retained)
    return KVSinkRetentionResult(
        cache=new_cache,
        original_positions=tuple(positions),
        retained_positions=tuple(retained),
        sink_tokens=sink_tokens,
        recent_window=recent_window,
    )


def quantize_kv_cache(
    cache: KVCacheState,
    *,
    granularity: Literal["per_token", "per_head"] = "per_token",
) -> KVQuantizedCache:
    """Symmetric int8 KV quantization with dequantized cache and error readout."""

    if granularity not in ("per_token", "per_head"):
        raise KVLabError(f"unsupported KV quantization granularity {granularity!r}")
    target_dtype = np.dtype(cache.dtype.numpy_dtype_name)
    original_byte_size = cache.byte_size
    quantized_tensors: list[npt.NDArray[np.int8]] = []
    scale_byte_size = 0
    quantized_byte_size = 0
    max_abs_error = 0.0
    abs_error_sum = 0.0
    squared_error_sum = 0.0
    error_count = 0
    per_layer_max: list[float] = []
    new_k: list[FloatArray] = []
    new_v: list[FloatArray] = []
    for layer_k, layer_v in zip(cache.k, cache.v, strict=True):
        layer_errors: list[float] = []
        deq_pair: list[FloatArray] = []
        for source in (layer_k, layer_v):
            array = np.asarray(source, dtype=np.float64)
            if granularity == "per_token":
                # Scale per (batch, head, sequence_pos) over head_dim.
                max_abs = np.max(np.abs(array), axis=-1, keepdims=True)
                scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0)
            else:
                # Scale per (batch, head) over sequence and head_dim.
                max_abs = np.max(
                    np.abs(array), axis=(2, 3), keepdims=True
                )
                scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0)
            quantized = np.clip(np.round(array / scales), -127, 127).astype(np.int8)
            dequantized = (quantized.astype(np.float64) * scales).astype(
                target_dtype, copy=False
            )
            appended_obj = quantized
            quantized_tensors.append(appended_obj)
            quantized_byte_size += int(quantized.nbytes)
            scale_byte_size += int(np.asarray(scales, dtype=np.float32).nbytes)
            error = np.abs(
                dequantized.astype(np.float64) - array
            )
            layer_errors.append(float(np.max(error)) if error.size else 0.0)
            max_abs_error = max(max_abs_error, float(np.max(error)) if error.size else 0.0)
            abs_error_sum += float(np.sum(error))
            squared_error_sum += float(np.sum(np.square(error)))
            error_count += int(error.size)
            deq_pair.append(dequantized)
        new_k.append(deq_pair[0])
        new_v.append(deq_pair[1])
        per_layer_max.append(max(layer_errors) if layer_errors else 0.0)
    dequantized_cache = KVCacheState(
        k=tuple(new_k),
        v=tuple(new_v),
        positions=cache.positions,
        dtype=cache.dtype,
    )
    total_quantized = quantized_byte_size + scale_byte_size
    report = KVQuantizationReport(
        granularity=granularity,
        original_dtype=str(cache.dtype.value),
        original_byte_size=original_byte_size,
        quantized_byte_size=quantized_byte_size,
        scale_byte_size=scale_byte_size,
        compression_ratio=(
            original_byte_size / total_quantized if total_quantized > 0 else 0.0
        ),
        max_abs_error=max_abs_error,
        mean_abs_error=(abs_error_sum / error_count if error_count else 0.0),
        rmse=(math.sqrt(squared_error_sum / error_count) if error_count else 0.0),
        per_layer_max_abs_errors=tuple(per_layer_max),
        layer_count=cache.layer_count,
        n_heads=cache.n_heads,
        seq_len=cache.seq_len,
        head_dim=cache.head_dim,
    )
    return KVQuantizedCache(
        cache=dequantized_cache,
        report=report,
        quantized_layers=tuple(quantized_tensors),
    )


def _read_session_forward_raw_logits(
    session: ModelSession, result: SessionForwardResult
) -> npt.NDArray[np.float64]:
    try:
        raw = session.read_tensor(result.raw_logits_handle, copy=True)
    finally:
        session.release_handle(result.raw_logits_handle)
        session.release_handle(result.constrained_logits_handle)
        for handle in result.tap_handles.values():
            session.release_handle(handle)
    return np.asarray(raw, dtype=np.float64)


class KVCacheLab:
    """Operation-gated KV cache lab wrapping one M5·3 :class:`ModelSession`."""

    def __init__(self, session: ModelSession) -> None:
        self._session = session

    @property
    def session(self) -> ModelSession:
        """The M5·3 session whose binding/cache identity this lab consumes."""

        return self._session

    def feature_statuses(self) -> tuple[KVLabFeatureStatus, ...]:
        """Explicit enabled/disabled status with concrete reasons for every feature."""

        report = self._session.capability_report
        blocked = report.blocked_report(
            ResearchCapability.KV_FORK_EDIT, operation="kv_lab"
        )
        if blocked is not None:
            statuses: list[KVLabFeatureStatus] = []
            for feature in KV_FEATURE_ORDER:
                statuses.append(
                    KVLabFeatureStatus(
                        feature=feature,
                        enabled=False,
                        reason=(
                            f"kv_fork_edit capability is not demonstrated on backend "
                            f"{report.backend_id!r}: {blocked.reason}"
                        ),
                        backend_id=report.backend_id,
                    )
                )
            return tuple(statuses)
        return tuple(
            KVLabFeatureStatus(
                feature=feature,
                enabled=True,
                reason=(
                    "M5·3 kv_fork_edit capability demonstrated; edits operate on "
                    "isolated forks and M5·3 owns cache binding/invalidation"
                ),
                backend_id=report.backend_id,
            )
            for feature in KV_FEATURE_ORDER
        )

    def feature_status(self, feature: KVLabFeature) -> KVLabFeatureStatus:
        """Status for one feature."""

        for status in self.feature_statuses():
            if status.feature is feature:
                return status
        raise KeyError(feature)  # pragma: no cover - enum complete

    def require_feature(self, feature: KVLabFeature) -> None:
        """Raise M5·3 UnsupportedOperationError with the exact probe reason."""

        report = self._session.capability_report
        blocked = report.blocked_report(
            ResearchCapability.KV_FORK_EDIT,
            operation=f"kv_lab.{feature.value}",
        )
        if blocked is not None:
            raise blocked.to_error()

    def snapshot_baseline(self, cache_id: str) -> PrefixState:
        """Create an M5·3 independent snapshot for later baseline restoration."""

        self.require_feature(KVLabFeature.PREFIX_REUSE)
        return self._session.snapshot_cache(cache_id)

    def restore_baseline(
        self,
        cache_id: str,
        *,
        snapshot_cache_id: str,
        expected_snapshot_digest: str | None = None,
    ) -> KVBoundCacheSnapshot:
        """Restore a bound cache from an M5·3 snapshot and verify digest parity."""

        self.require_feature(KVLabFeature.PREFIX_REUSE)
        snapshot_state = self._session.bound_prefix(snapshot_cache_id)
        if (
            expected_snapshot_digest is not None
            and snapshot_state.kv_digest != expected_snapshot_digest
        ):
            raise KVLabError("snapshot digest changed before restore")
        restored = self._session.restore_cache(
            cache_id, from_cache_id=snapshot_cache_id
        )
        identity_matches = restored.binding == snapshot_state.binding
        passed = (
            restored.kv_digest == snapshot_state.kv_digest and identity_matches
        )
        return KVBoundCacheSnapshot(
            cache_id=cache_id,
            snapshot_cache_id=snapshot_cache_id,
            snapshot_digest=snapshot_state.kv_digest,
            restored_digest=restored.kv_digest,
            restored_identity_matches=identity_matches,
            binding=_json_mapping(restored.binding.descriptor()),
            detail=(
                f"restored cache {cache_id!r} from snapshot {snapshot_cache_id!r}; "
                f"digest_match={restored.kv_digest == snapshot_state.kv_digest} "
                f"binding_match={identity_matches} passed={passed}"
            ),
        )

    def inspect(
        self, cache_id: str, coordinates: KVCoordinates
    ) -> KVInspectionResult:
        """Inspect a named K/V element with TensorHandleStore metadata."""

        self.require_feature(KVLabFeature.RAW_KV_EDIT)
        return inspect_kv_tensor(self._session, cache_id, coordinates)

    def edit(self, cache_id: str, edits: Sequence[KVEdit]) -> KVEditedCache:
        """Apply named tensor edits to an isolated fork of the bound cache."""

        self.require_feature(KVLabFeature.RAW_KV_EDIT)
        result = edit_kv_cache(self._session, cache_id, edits)
        return KVEditedCache(
            cache_id=result.cache_id,
            baseline_digest=result.baseline_digest,
            edited_digest=result.edited_digest,
            cache=result.cache,
            edits=result.edits,
            changed_element_count=result.changed_element_count,
            feature=KVLabFeature.RAW_KV_EDIT,
        )

    def evict(self, cache_id: str, *, evict_positions: Sequence[int]) -> KVEditedCache:
        """Selectively evict cached positions into an isolated fork."""

        self.require_feature(KVLabFeature.SELECTIVE_EVICTION)
        baseline = _cache_from_session(self._session, cache_id)
        original_digest = baseline.digest()
        edited = selective_eviction(baseline, evict_positions=evict_positions)
        return KVEditedCache(
            cache_id=cache_id,
            baseline_digest=original_digest,
            edited_digest=edited.digest(),
            cache=edited,
            edits=(),
            changed_element_count=len(baseline.positions) - len(edited.positions),
            feature=KVLabFeature.SELECTIVE_EVICTION,
        )

    def quantize(
        self,
        cache_id: str,
        *,
        granularity: Literal["per_token", "per_head"] = "per_token",
    ) -> KVQuantizedCache:
        """Quantize a bound cache fork to symmetric int8 and dequantize for decode."""

        self.require_feature(KVLabFeature.KV_QUANTIZATION)
        baseline = _cache_from_session(self._session, cache_id)
        result = quantize_kv_cache(baseline, granularity=granularity)
        return KVQuantizedCache(
            cache=result.cache,
            report=result.report,
            quantized_layers=result.quantized_layers,
            cache_id=cache_id,
        )

    def retain_sinks(
        self,
        cache_id: str,
        *,
        sink_tokens: int = 4,
        recent_window: int = 4,
    ) -> KVSinkRetentionResult:
        """Apply attention-sink retention to an isolated cache fork."""

        self.require_feature(KVLabFeature.ATTENTION_SINK_RETENTION)
        baseline = _cache_from_session(self._session, cache_id)
        result = retain_attention_sinks(
            baseline, sink_tokens=sink_tokens, recent_window=recent_window
        )
        return KVSinkRetentionResult(
            cache=result.cache,
            original_positions=result.original_positions,
            retained_positions=result.retained_positions,
            sink_tokens=result.sink_tokens,
            recent_window=result.recent_window,
            citation=result.citation,
            implementation_revision=result.implementation_revision,
            cache_id=cache_id,
        )

    def reuse_prefix(
        self, cache_id: str, suffix_token_ids: Sequence[int]
    ) -> KVPrefixReuseResult:
        """Continue a bound M5·3 prefix through the session decode API."""

        self.require_feature(KVLabFeature.PREFIX_REUSE)
        suffix = tuple(int(token) for token in suffix_token_ids)
        if not suffix:
            raise KVLabError("prefix reuse requires at least one suffix token")
        prefix_state = self._session.bound_prefix(cache_id)
        result = self._session.decode_with_cache(cache_id, suffix)
        raw = _read_session_forward_raw_logits(self._session, result)
        if result.cache_id is None or result.binding is None:
            raise KVLabError("M5·3 prefix decode returned no child cache binding")
        return KVPrefixReuseResult(
            cache_id=cache_id,
            child_cache_id=result.cache_id,
            suffix_token_ids=suffix,
            positions=result.positions,
            raw_logits=raw,
            binding_descriptor=_json_mapping(
                result.binding.descriptor()
                | {"prefix_cache_id": cache_id, "prefix_seq_len": prefix_state.seq_len}
            ),
        )

    def decode_edited(
        self,
        edited: KVEditedCache | KVQuantizedCache | KVSinkRetentionResult,
        new_token_ids: Sequence[int],
        *,
        positions: Sequence[int] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Decode suffix tokens from an isolated edited/quantized cache copy."""

        self.require_feature(KVLabFeature.RAW_KV_EDIT)
        tokens = tuple(int(token) for token in new_token_ids)
        if not tokens:
            raise KVLabError("decode_edited requires at least one token")
        cache = edited.cache
        if positions is None:
            next_position = (
                cache.positions[-1] + 1 if cache.positions else 0
            )
            resolved_positions = tuple(
                range(next_position, next_position + len(tokens))
            )
        else:
            resolved_positions = tuple(int(pos) for pos in positions)
            if len(resolved_positions) != len(tokens):
                raise KVLabError("positions length must match new_token_ids")
        source_cache_id = edited_cache_id_of(edited)
        _cache_from_session(self._session, source_cache_id)
        self._session.require_capability(
            ResearchCapability.KV_FORK_EDIT, operation="kv_lab.decode_edited"
        )
        result = self._session.backend.forward(
            tokens,
            positions=resolved_positions,
            kv_cache=cache,
        )
        return np.asarray(result.raw_logits, dtype=np.float64)

    def compare_cached_vs_uncached(
        self,
        cache_id: str,
        token_ids: Sequence[int],
        *,
        edited_cache: (
            KVCacheState
            | KVEditedCache
            | KVQuantizedCache
            | KVSinkRetentionResult
            | None
        ) = None,
        prefix_len: int | None = None,
        tolerance: ParityTolerance | None = None,
    ) -> KVComparisonResult:
        """Compare cached/edited decode logits with an uncached full forward.

        ``token_ids`` is the full input token sequence whose prefix was cached.
        Comparison covers suffix positions ``[prefix_len:]`` against the uncached
        reference under the declared M5·3 dtype tolerance (or an explicit
        declared tolerance). Quantized caches are reported honestly and may
        fail strict float dtype tolerance with their exact error measured.
        """

        self.require_feature(KVLabFeature.PREFIX_REUSE)
        if isinstance(edited_cache, KVEditedCache):
            cache_state = edited_cache.cache
            source: Literal["bound_cache", "edited_cache"] = "edited_cache"
            baseline = _cache_from_session(self._session, cache_id)
            baseline_digest = edited_cache.baseline_digest
            edited_digest = edited_cache.edited_digest
        elif isinstance(edited_cache, (KVQuantizedCache, KVSinkRetentionResult)):
            cache_state = edited_cache.cache
            source = "edited_cache"
            baseline = _cache_from_session(self._session, cache_id)
            baseline_digest = baseline.digest()
            edited_digest = edited_cache.cache.digest()
        elif edited_cache is not None:
            cache_state = edited_cache
            source = "edited_cache"
            baseline = _cache_from_session(self._session, cache_id)
            baseline_digest = baseline.digest()
            edited_digest = edited_cache.digest()
        else:
            baseline = _cache_from_session(self._session, cache_id)
            cache_state = baseline
            source = "bound_cache"
            baseline_digest = baseline.digest()
            edited_digest = None
        full_tokens = tuple(int(token) for token in token_ids)
        if len(full_tokens) < 2:
            raise KVLabError("cached-vs-uncached comparison needs at least two tokens")
        resolved_prefix = (
            int(prefix_len)
            if prefix_len is not None
            else (max(cache_state.positions) + 1 if cache_state.positions else 0)
        )
        if resolved_prefix < 1 or resolved_prefix >= len(full_tokens):
            raise KVLabError(
                f"prefix_len must satisfy 1 <= prefix_len < len(token_ids) "
                f"({len(full_tokens)}), got {resolved_prefix}"
            )
        if not cache_state.positions:
            raise KVLabError("cannot compare with an empty KV cache")
        suffix = full_tokens[resolved_prefix:]
        suffix_positions = tuple(range(resolved_prefix, len(full_tokens)))
        if source == "bound_cache":
            cached_result = self._session.decode_with_cache(cache_id, suffix)
            cached_logits = _read_session_forward_raw_logits(
                self._session, cached_result
            )
        else:
            cached_forward = self._session.backend.forward(
                suffix,
                positions=suffix_positions,
                kv_cache=cache_state,
            )
            cached_logits = np.asarray(cached_forward.raw_logits, dtype=np.float64)
        uncached_result = self._session.forward(full_tokens)
        uncached_full = _read_session_forward_raw_logits(
            self._session, uncached_result
        )[:, resolved_prefix:, :]
        if cached_logits.shape != uncached_full.shape:
            raise KVLabError(
                f"cached logits shape {cached_logits.shape} differs from uncached "
                f"suffix shape {uncached_full.shape}"
            )
        declared = tolerance if tolerance is not None else tolerance_for(baseline.dtype)
        comparison = compare_arrays(cached_logits, uncached_full, declared)
        return KVComparisonResult(
            passed=comparison.passed,
            dtype=baseline.dtype,
            tolerance=declared,
            prefix_len=resolved_prefix,
            compared_positions=suffix_positions,
            max_abs_error=comparison.max_abs_error,
            max_rel_error=comparison.max_rel_error,
            element_count=comparison.element_count,
            source=source,
            baseline_digest=baseline_digest,
            edited_digest=edited_digest,
            detail=(
                f"cached({source}) prefix={resolved_prefix} suffix positions "
                f"{list(suffix_positions)} vs uncached full forward in "
                f"{baseline.dtype.value}: passed={comparison.passed} "
                f"max_abs={comparison.max_abs_error:.3e} "
                f"max_rel={comparison.max_rel_error:.3e} "
                f"atol={declared.max_abs_error} rtol={declared.max_rel_error}"
            ),
        )


def edited_cache_id_of(
    edited: KVEditedCache | KVQuantizedCache | KVSinkRetentionResult,
) -> str:
    """Resolve the source bound cache id for an edited cache artifact."""

    cache_id = edited.cache_id
    if cache_id is None:
        raise KVLabError(
            "edited cache artifact has no source cache_id; create it through "
            "KVCacheLab so M5·3 binding/invalidation still applies"
        )
    return cache_id


__all__ = [
    "ATTENTION_SINK_CITATION",
    "ATTENTION_SINK_REVISION",
    "KV_FEATURE_ORDER",
    "KV_LAB_API_VERSION",
    "KV_TENSOR_AXES",
    "KVBoundCacheSnapshot",
    "KVCacheLab",
    "KVComparisonResult",
    "KVCoordinateError",
    "KVCoordinates",
    "KVEdit",
    "KVEditRecord",
    "KVEditedCache",
    "KVInspectionResult",
    "KVLabError",
    "KVLabFeature",
    "KVLabFeatureStatus",
    "KVPrefixReuseResult",
    "KVQuantizationReport",
    "KVQuantizedCache",
    "KVSinkRetentionResult",
    "edit_kv_cache",
    "inspect_kv_tensor",
    "quantize_kv_cache",
    "retain_attention_sinks",
    "selective_eviction",
]
