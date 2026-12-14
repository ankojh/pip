"""Bounded forward-pass capture and inspection for the LLM internals lab (M7·1).

Every tensor captured here is stored in a bounded M5·3
:class:`~pip_workbenches.session.handles.TensorHandleStore` behind a small
:class:`CaptureRecord` carrying explicit axes, dtype, shape, byte size and the
declared per-dtype parity tolerance. :class:`CaptureBudget` enforces a hard
total/single/handle cap with deterministic LRU eviction or rejection, supports
cooperative cancellation so Stop/UI never wait on capture work, and records
overhead plus peak memory through M5·3 :func:`measure_peak_memory`.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any, Final, Literal, TypeVar

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.llm_internals.model_math import axes_for_site, parse_activation_site
from pip_workbenches.session.handles import (
    HandleLifetime,
    TensorHandle,
    TensorHandleCapacityError,
    TensorHandleError,
    TensorHandleStore,
)
from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.parity import (
    ArrayComparison,
    ParityTolerance,
    compare_arrays,
    tolerance_for,
)
from pip_workbenches.session.preflight import (
    PeakMemoryMeasurement,
    measure_peak_memory,
)
from pip_workbenches.session.reference_backend import (
    ActivationEdit,
    ReferenceTransformerConfig,
    activatable_sites,
    intervention_signature,
)
from pip_workbenches.session.session import ModelSession

CAPTURE_API_VERSION: Final = "m7.1.internals-capture.v1"
DEFAULT_CAPTURE_MAX_BYTES: Final = 8 * 1024 * 1024
DEFAULT_CAPTURE_MAX_HANDLES: Final = 256
T = TypeVar("T")


class CaptureBudgetExceededError(RuntimeError):
    """A tensor capture would breach an explicit byte or handle cap."""

    code: str = "capture_budget_exceeded"

    def __init__(
        self,
        message: str,
        *,
        requested_bytes: int,
        used_bytes: int,
        max_total_bytes: int,
        reason: str,
        label: str | None = None,
    ) -> None:
        super().__init__(message)
        self.requested_bytes = int(requested_bytes)
        self.used_bytes = int(used_bytes)
        self.max_total_bytes = int(max_total_bytes)
        self.reason = reason
        self.label = label

    def to_dict(self) -> dict[str, object]:
        """JSON-safe error description for evidence/UI."""

        return {
            "error_code": self.code,
            "reason": self.reason,
            "label": self.label,
            "requested_bytes": self.requested_bytes,
            "used_bytes": self.used_bytes,
            "max_total_bytes": self.max_total_bytes,
            "message": str(self),
        }


class CaptureCancelledError(RuntimeError):
    """A capture was cooperatively cancelled (e.g. by Stop/UI)."""

    code: str = "capture_cancelled"

    def to_dict(self) -> dict[str, object]:
        return {"error_code": self.code, "message": str(self)}


class CaptureRecord(StrictModel):
    """Bounded metadata for one captured tensor; raw values stay in the store."""

    api_version: str = CAPTURE_API_VERSION
    capture_id: str = Field(min_length=1, max_length=128)
    label: str = Field(min_length=1, max_length=200)
    handle: TensorHandle
    axes: tuple[str, ...] = Field(max_length=16)
    dtype: str = Field(min_length=1, max_length=32)
    shape: tuple[int, ...] = Field(max_length=16)
    byte_size: int = Field(ge=0)
    tolerance: ParityTolerance
    lifetime_scope: HandleLifetime = HandleLifetime.SESSION

    def descriptor(self) -> dict[str, object]:
        """JSON-safe metadata only; raw tensor values never cross this descriptor."""

        return {
            "api_version": self.api_version,
            "capture_id": self.capture_id,
            "label": self.label,
            "handle": self.handle.descriptor(),
            "axes": list(self.axes),
            "dtype": self.dtype,
            "shape": list(self.shape),
            "byte_size": self.byte_size,
            "tolerance": self.tolerance.model_dump(mode="json"),
            "lifetime_scope": self.lifetime_scope.value,
        }


class CaptureBudgetSnapshot(StrictModel):
    """Point-in-time capture budget gauge for UI and evidence."""

    api_version: str = CAPTURE_API_VERSION
    max_total_bytes: int = Field(ge=1)
    used_bytes: int = Field(ge=0)
    remaining_bytes: int = Field(ge=0)
    peak_captured_bytes: int = Field(ge=0)
    capture_count: int = Field(ge=0)
    evicted_count: int = Field(ge=0)
    released_count: int = Field(ge=0)
    overflow_policy: Literal["evict_lru", "reject"]
    hard_cap_enforced: Literal[True] = True
    cancellation_supported: Literal[True] = True

    @property
    def gauge_fraction(self) -> float:
        """Used fraction of the byte cap in ``[0, 1]``."""

        return min(1.0, self.used_bytes / self.max_total_bytes)

    def descriptor(self) -> dict[str, object]:
        return {
            **self.model_dump(mode="json"),
            "gauge_fraction": self.gauge_fraction,
        }


class CaptureBudget:
    """Hard byte/handle cap over a bounded M5·3 TensorHandleStore.

    ``overflow_policy="reject"`` fails closed with
    :class:`CaptureBudgetExceededError` and leaves existing captures untouched.
    ``overflow_policy="evict_lru"`` deterministically releases the oldest
    non-pinned captures until the incoming tensor fits; if a single tensor or
    pinned captures still cannot fit, it raises the same typed cap error.
    ``stop_event`` lets a caller cancel capture cooperatively without blocking
    the UI or the native Stop path.
    """

    def __init__(
        self,
        *,
        max_total_bytes: int = DEFAULT_CAPTURE_MAX_BYTES,
        max_single_capture_bytes: int | None = None,
        max_handles: int = DEFAULT_CAPTURE_MAX_HANDLES,
        overflow_policy: Literal["evict_lru", "reject"] = "reject",
        dtype: ResearchDtype | None = None,
        session_id: str = "llm-internals-capture",
        stop_event: threading.Event | None = None,
    ) -> None:
        if max_total_bytes < 1:
            raise ValueError("max_total_bytes must be positive")
        if max_handles < 1:
            raise ValueError("max_handles must be positive")
        if overflow_policy not in ("evict_lru", "reject"):
            raise ValueError("overflow_policy must be 'evict_lru' or 'reject'")
        single = (
            max_total_bytes
            if max_single_capture_bytes is None
            else int(max_single_capture_bytes)
        )
        if single < 1:
            raise ValueError("max_single_capture_bytes must be positive")
        self._max_total_bytes = int(max_total_bytes)
        self._max_single_capture_bytes = min(single, self._max_total_bytes)
        self._max_handles = int(max_handles)
        self._overflow_policy = overflow_policy
        self._dtype = dtype
        self._session_id = session_id
        self._stop_event = stop_event
        self._store = TensorHandleStore(
            max_bytes=self._max_total_bytes,
            max_handles=self._max_handles,
        )
        self._records: OrderedDict[str, CaptureRecord] = OrderedDict()
        self._lock = threading.RLock()
        self._counter = 0
        self._peak_captured_bytes = 0
        self._evicted_count = 0
        self._released_count = 0
        self._last_measurement: PeakMemoryMeasurement[Any] | None = None

    @property
    def max_total_bytes(self) -> int:
        return self._max_total_bytes

    @property
    def max_single_capture_bytes(self) -> int:
        return self._max_single_capture_bytes

    @property
    def overflow_policy(self) -> Literal["evict_lru", "reject"]:
        return self._overflow_policy

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._store.total_bytes

    @property
    def remaining_bytes(self) -> int:
        with self._lock:
            return max(0, self._max_total_bytes - self._store.total_bytes)

    @property
    def peak_captured_bytes(self) -> int:
        with self._lock:
            return self._peak_captured_bytes

    @property
    def capture_count(self) -> int:
        with self._lock:
            return len(self._records)

    @property
    def evicted_count(self) -> int:
        with self._lock:
            return self._evicted_count

    @property
    def released_count(self) -> int:
        with self._lock:
            return self._released_count

    @property
    def store(self) -> TensorHandleStore:
        """Underlying bounded M5·3 tensor handle store."""

        return self._store

    @property
    def last_measurement(self) -> PeakMemoryMeasurement[Any] | None:
        """Most recent M5·3 peak-memory measurement recorded by :meth:`measure`."""

        return self._last_measurement

    def last_measurement_descriptor(self) -> dict[str, Any] | None:
        """JSON-safe summary of the last peak memory measurement."""

        if self._last_measurement is None:
            return None
        return dict(self._last_measurement.descriptor())

    def _check_cancelled(self) -> None:
        if self._stop_event is not None and self._stop_event.is_set():
            raise CaptureCancelledError(
                "capture cancelled cooperatively; UI and native Stop remain responsive"
            )

    def _tolerance_for(self, dtype_name: str, override: ParityTolerance | None) -> ParityTolerance:
        if override is not None:
            return override
        if self._dtype is not None:
            return tolerance_for(self._dtype)
        try:
            return tolerance_for(ResearchDtype(dtype_name))
        except ValueError:
            return tolerance_for(ResearchDtype.FLOAT32)

    def _evict_oldest(self) -> bool:
        for capture_id, record in list(self._records.items()):
            if record.lifetime_scope is HandleLifetime.PINNED:
                continue
            self._records.pop(capture_id, None)
            self._store.release(record.handle.handle_id)
            self._evicted_count += 1
            return True
        return False

    def capture(
        self,
        label: str,
        array: npt.ArrayLike,
        *,
        axes: tuple[str, ...],
        lifetime_scope: HandleLifetime = HandleLifetime.SESSION,
        tolerance: ParityTolerance | None = None,
    ) -> CaptureRecord:
        """Capture one tensor copy, enforcing the hard budget or raising."""

        self._check_cancelled()
        source = np.asarray(array)
        if len(axes) != source.ndim:
            raise ValueError(
                f"capture {label!r} has rank {source.ndim} but {len(axes)} axes"
            )
        byte_size = int(source.nbytes)
        if byte_size > self._max_single_capture_bytes:
            raise CaptureBudgetExceededError(
                f"capture {label!r} requires {byte_size} bytes, above the single-capture "
                f"cap {self._max_single_capture_bytes}",
                requested_bytes=byte_size,
                used_bytes=self.used_bytes,
                max_total_bytes=self._max_total_bytes,
                reason="single_capture_exceeds_cap",
                label=label,
            )
        with self._lock:
            self._check_cancelled()
            while (
                self._store.total_bytes + byte_size > self._max_total_bytes
                or len(self._records) >= self._max_handles
            ):
                if self._overflow_policy == "reject":
                    reason = (
                        "total_capture_budget_exceeded"
                        if self._store.total_bytes + byte_size > self._max_total_bytes
                        else "capture_handle_limit_exceeded"
                    )
                    raise CaptureBudgetExceededError(
                        f"capture {label!r} ({byte_size} bytes) would exceed the hard "
                        f"capture budget ({self._store.total_bytes}/{self._max_total_bytes} "
                        f"bytes, {len(self._records)}/{self._max_handles} handles)",
                        requested_bytes=byte_size,
                        used_bytes=self._store.total_bytes,
                        max_total_bytes=self._max_total_bytes,
                        reason=reason,
                        label=label,
                    )
                if not self._evict_oldest():
                    raise CaptureBudgetExceededError(
                        f"capture {label!r} cannot fit within {self._max_total_bytes} bytes "
                        "because no evictable non-pinned capture remains",
                        requested_bytes=byte_size,
                        used_bytes=self._store.total_bytes,
                        max_total_bytes=self._max_total_bytes,
                        reason="pinned_capture_capacity_exhausted",
                        label=label,
                    )
            self._counter += 1
            capture_id = f"cap-{self._counter:08d}"
            try:
                handle = self._store.put(
                    source,
                    session_id=self._session_id,
                    axes=axes,
                    lifetime_scope=lifetime_scope,
                    handle_id=f"{self._session_id}-{capture_id}",
                )
            except TensorHandleCapacityError as exc:
                raise CaptureBudgetExceededError(
                    f"tensor handle store rejected capture {label!r}: {exc}",
                    requested_bytes=byte_size,
                    used_bytes=self._store.total_bytes,
                    max_total_bytes=self._max_total_bytes,
                    reason="tensor_handle_store_capacity",
                    label=label,
                ) from exc
            except TensorHandleError as exc:
                raise CaptureBudgetExceededError(
                    f"invalid tensor capture {label!r}: {exc}",
                    requested_bytes=byte_size,
                    used_bytes=self._store.total_bytes,
                    max_total_bytes=self._max_total_bytes,
                    reason="tensor_handle_error",
                    label=label,
                ) from exc
            record = CaptureRecord(
                capture_id=capture_id,
                label=label,
                handle=handle,
                axes=axes,
                dtype=handle.dtype,
                shape=handle.shape,
                byte_size=handle.byte_size,
                tolerance=self._tolerance_for(handle.dtype, tolerance),
                lifetime_scope=lifetime_scope,
            )
            self._records[capture_id] = record
            self._peak_captured_bytes = max(
                self._peak_captured_bytes, self._store.total_bytes
            )
            return record

    def _resolve_record(self, record_or_id: CaptureRecord | str) -> CaptureRecord:
        capture_id = (
            record_or_id.capture_id
            if isinstance(record_or_id, CaptureRecord)
            else record_or_id
        )
        record = self._records.get(capture_id)
        if record is None:
            raise TensorHandleError(
                f"capture {capture_id!r} is unknown, released, or evicted"
            )
        return record

    def read(
        self,
        record_or_id: CaptureRecord | str,
        *,
        copy: bool = False,
    ) -> npt.NDArray[np.generic]:
        """Read a captured tensor view or independent copy."""

        with self._lock:
            record = self._resolve_record(record_or_id)
        if copy:
            return self._store.read_copy(record.handle, session_id=self._session_id)
        return self._store.get(record.handle, session_id=self._session_id)

    def read_copy(
        self, record_or_id: CaptureRecord | str
    ) -> npt.NDArray[np.generic]:
        return self.read(record_or_id, copy=True)

    def release(self, record_or_id: CaptureRecord | str) -> bool:
        """Release one capture; returns False when it was already gone."""

        capture_id = (
            record_or_id.capture_id
            if isinstance(record_or_id, CaptureRecord)
            else record_or_id
        )
        with self._lock:
            record = self._records.pop(capture_id, None)
            if record is None:
                return False
            self._store.release(record.handle.handle_id)
            self._released_count += 1
            return True

    def clear(self) -> int:
        """Release every live capture owned by this budget."""

        with self._lock:
            count = 0
            for record in self._records.values():
                if self._store.release(record.handle.handle_id):
                    count += 1
            self._records.clear()
            self._released_count += count
            return count

    def records(self) -> tuple[CaptureRecord, ...]:
        """Live capture records in deterministic creation order."""

        with self._lock:
            return tuple(self._records.values())

    def snapshot(self) -> CaptureBudgetSnapshot:
        """JSON-safe budget gauge snapshot."""

        with self._lock:
            used = self._store.total_bytes
            return CaptureBudgetSnapshot(
                max_total_bytes=self._max_total_bytes,
                used_bytes=used,
                remaining_bytes=max(0, self._max_total_bytes - used),
                peak_captured_bytes=self._peak_captured_bytes,
                capture_count=len(self._records),
                evicted_count=self._evicted_count,
                released_count=self._released_count,
                overflow_policy=self._overflow_policy,
            )

    def measure(self, fn: Callable[[], T]) -> tuple[T, PeakMemoryMeasurement[T]]:
        """Run ``fn`` under M5·3 ``measure_peak_memory`` and retain the descriptor."""

        self._check_cancelled()
        measurement = measure_peak_memory(
            fn, planned_bytes=self._max_total_bytes
        )
        with self._lock:
            self._last_measurement = measurement
        return measurement.result, measurement


class ForwardSnapshot(StrictModel):
    """Bounded capture of one forward pass (raw logits + requested taps)."""

    api_version: str = CAPTURE_API_VERSION
    label: str = Field(min_length=1, max_length=200)
    token_ids: tuple[int, ...] = Field(min_length=1, max_length=1_000_000)
    positions: tuple[int, ...] = Field(min_length=1, max_length=1_000_000)
    requested_sites: tuple[str, ...] = Field(default_factory=tuple, max_length=256)
    edits_signature: str = Field(min_length=1, max_length=128)
    captures: tuple[CaptureRecord, ...] = Field(min_length=1, max_length=512)
    dtype: str = Field(min_length=1, max_length=32)
    tolerance: ParityTolerance
    budget: CaptureBudgetSnapshot
    measurement: dict[str, Any] | None = None
    capture_overhead_ms: float = Field(ge=0.0)

    def capture_for(self, label: str) -> CaptureRecord:
        """Capture record by label/site name; raises KeyError when absent."""

        for record in self.captures:
            if record.label == label:
                return record
        raise KeyError(f"no capture labelled {label!r}")

    @property
    def logits_capture(self) -> CaptureRecord:
        """The raw-logits capture record."""

        return self.capture_for("raw_logits")

    def capture_map(self) -> dict[str, CaptureRecord]:
        return {record.label: record for record in self.captures}

    def descriptor(self) -> dict[str, object]:
        """JSON-safe descriptor (no raw arrays)."""

        return {
            "api_version": self.api_version,
            "label": self.label,
            "token_ids": list(self.token_ids),
            "positions": list(self.positions),
            "requested_sites": list(self.requested_sites),
            "edits_signature": self.edits_signature,
            "captures": [record.descriptor() for record in self.captures],
            "dtype": self.dtype,
            "tolerance": self.tolerance.model_dump(mode="json"),
            "budget": self.budget.descriptor(),
            "measurement": self.measurement,
            "capture_overhead_ms": self.capture_overhead_ms,
        }


def capture_forward(
    session: ModelSession,
    budget: CaptureBudget,
    token_ids: Sequence[int],
    *,
    edits: Sequence[ActivationEdit] = (),
    taps: Sequence[str] = (),
    positions: Sequence[int] | None = None,
    label: str = "forward",
    measure_peak: bool = False,
) -> ForwardSnapshot:
    """Run one isolated session forward and capture logits+taps into ``budget``.

    Session-owned handles are copied into the budget and released in a finally
    block. On a capture overflow under the reject policy, captures created by
    this call are rolled back before the typed cap error propagates.
    """

    token_tuple = tuple(int(token) for token in token_ids)
    if not token_tuple:
        raise ValueError("token_ids must be non-empty")
    tap_tuple = tuple(dict.fromkeys(str(site) for site in taps))
    edit_tuple = tuple(edits)
    started = time.perf_counter()
    created: list[CaptureRecord] = []
    measurement_descriptor: dict[str, Any] | None = None

    def _run_and_capture() -> tuple[int, ...]:
        result = session.forward(
            token_tuple,
            positions=positions,
            taps=tap_tuple,
            edits=edit_tuple,
        )
        try:
            raw = session.read_tensor(result.raw_logits_handle)
            created.append(
                budget.capture(
                    "raw_logits",
                    raw,
                    axes=("batch", "seq", "vocab"),
                )
            )
            for site in tap_tuple:
                handle = result.handle_for(site)
                tensor = session.read_tensor(handle)
                created.append(
                    budget.capture(site, tensor, axes=axes_for_site(site))
                )
            return tuple(result.positions)
        finally:
            session.release_handle(result.raw_logits_handle)
            session.release_handle(result.constrained_logits_handle)
            for handle in result.tap_handles.values():
                session.release_handle(handle)

    try:
        if measure_peak:
            (resolved_positions, measurement) = budget.measure(_run_and_capture)
            measurement_descriptor = dict(measurement.descriptor())
        else:
            resolved_positions = _run_and_capture()
    except Exception:
        for record in created:
            budget.release(record)
        raise
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1_000.0
    dtype_name = session.identity.dtype.value
    tolerance = tolerance_for(session.identity.dtype)
    return ForwardSnapshot(
        label=label,
        token_ids=token_tuple,
        positions=resolved_positions,
        requested_sites=tap_tuple,
        edits_signature=intervention_signature(edit_tuple),
        captures=tuple(created),
        dtype=dtype_name,
        tolerance=tolerance,
        budget=budget.snapshot(),
        measurement=measurement_descriptor,
        capture_overhead_ms=max(0.0, elapsed_ms),
    )


def default_inspection_sites(config: ReferenceTransformerConfig) -> tuple[str, ...]:
    """Every named activation site offered by a reference configuration."""

    return activatable_sites(config)


class PositionalEncodingInspection(StrictModel):
    """Honest positional-encoding capture (learned additive wpe reference model)."""

    api_version: str = CAPTURE_API_VERSION
    kind: Literal["learned_additive_wpe"] = "learned_additive_wpe"
    positions: tuple[int, ...] = Field(min_length=1, max_length=1_000_000)
    capture: CaptureRecord
    rope_supported: Literal[False] = False
    rope_reason: str = (
        "the reference transformer adds a learned positional embedding table (wpe); "
        "it has no rotary (RoPE) attention encoding to inspect on this checkpoint"
    )
    budget: CaptureBudgetSnapshot
    descriptor_format: str = (
        "captured wpe rows with axes (positions, d_model); no RoPE angles are fabricated"
    )

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": self.api_version,
            "kind": self.kind,
            "positions": list(self.positions),
            "capture": self.capture.descriptor(),
            "rope_supported": self.rope_supported,
            "rope_reason": self.rope_reason,
            "budget": self.budget.descriptor(),
            "descriptor_format": self.descriptor_format,
        }


class AttentionHeadInspection(StrictModel):
    """Per-head attention summary computed from a captured causal pattern."""

    layer: int = Field(ge=0)
    head: int = Field(ge=0)
    query_position: int = Field(ge=0)
    top_key_position: int = Field(ge=0)
    top_weight: float = Field(ge=0.0, le=1.0)
    entropy_nats: float = Field(ge=0.0)
    causal_leak_max_abs: float = Field(ge=0.0)

    def descriptor(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class AttentionHeadsInspection(StrictModel):
    """Captured attention patterns plus per-head summaries for one forward pass."""

    api_version: str = CAPTURE_API_VERSION
    token_ids: tuple[int, ...]
    positions: tuple[int, ...]
    query_position: int = Field(ge=0)
    captures: tuple[CaptureRecord, ...] = Field(min_length=1, max_length=512)
    heads: tuple[AttentionHeadInspection, ...] = Field(min_length=1, max_length=4096)
    dtype: str
    tolerance: ParityTolerance
    budget: CaptureBudgetSnapshot
    measurement: dict[str, Any] | None = None
    capture_overhead_ms: float = Field(ge=0.0)

    def pattern_capture(self, layer: int) -> CaptureRecord:
        return self.capture_for(f"blocks.{layer}.attn_pattern")

    def capture_for(self, label: str) -> CaptureRecord:
        for record in self.captures:
            if record.label == label:
                return record
        raise KeyError(f"no attention capture labelled {label!r}")

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": self.api_version,
            "token_ids": list(self.token_ids),
            "positions": list(self.positions),
            "query_position": self.query_position,
            "captures": [record.descriptor() for record in self.captures],
            "heads": [head.descriptor() for head in self.heads],
            "dtype": self.dtype,
            "tolerance": self.tolerance.model_dump(mode="json"),
            "budget": self.budget.descriptor(),
            "measurement": self.measurement,
            "capture_overhead_ms": self.capture_overhead_ms,
        }


class ForwardInspector:
    """Captures embeddings, residuals, norms, attention, MLP and logits under caps."""

    def __init__(
        self,
        session: ModelSession,
        *,
        budget: CaptureBudget | None = None,
        measure_peak: bool = True,
    ) -> None:
        if session.has_live_actuator:  # pragma: no cover - literal False
            raise RuntimeError("LLM internals inspection requires zero live input")
        self._session = session
        self._budget = (
            budget
            if budget is not None
            else CaptureBudget(dtype=session.identity.dtype)
        )
        self._measure_peak = measure_peak

    @property
    def session(self) -> ModelSession:
        return self._session

    @property
    def budget(self) -> CaptureBudget:
        return self._budget

    @property
    def config(self) -> ReferenceTransformerConfig:
        return self._session.backend.config

    def available_sites(self) -> tuple[str, ...]:
        """Named tap sites on this checkpoint."""

        return default_inspection_sites(self.config)

    def inspect(
        self,
        token_ids: Sequence[int],
        *,
        sites: Sequence[str] | None = None,
        edits: Sequence[ActivationEdit] = (),
        positions: Sequence[int] | None = None,
        measure_peak: bool | None = None,
    ) -> ForwardSnapshot:
        """Run one isolated forward pass capturing raw logits and named taps."""

        resolved_sites = (
            self.available_sites()
            if sites is None
            else tuple(dict.fromkeys(str(site) for site in sites))
        )
        use_measure = self._measure_peak if measure_peak is None else measure_peak
        return capture_forward(
            self._session,
            self._budget,
            token_ids,
            edits=edits,
            taps=resolved_sites,
            positions=positions,
            label="forward_inspection",
            measure_peak=use_measure,
        )

    def inspect_embeddings(
        self, token_ids: Sequence[int], *, positions: Sequence[int] | None = None
    ) -> ForwardSnapshot:
        """Capture only the input embedding tensor (embedding site)."""

        return self.inspect(
            token_ids,
            sites=("embedding",),
            positions=positions,
        )

    def inspect_positional_encoding(
        self,
        token_ids: Sequence[int],
        *,
        positions: Sequence[int] | None = None,
    ) -> PositionalEncodingInspection:
        """Capture learned ``wpe`` rows for the requested token positions."""

        token_tuple = tuple(int(token) for token in token_ids)
        if not token_tuple:
            raise ValueError("token_ids must be non-empty")
        resolved_positions = (
            tuple(range(len(token_tuple)))
            if positions is None
            else tuple(int(pos) for pos in positions)
        )
        if not resolved_positions:
            raise ValueError("positions must be non-empty")
        if tuple(sorted(set(resolved_positions))) != resolved_positions:
            raise ValueError("positions must be strictly increasing and unique")
        params = self._session.backend.parameters
        if "wpe" not in params:
            raise KeyError(
                "this checkpoint exposes no learned wpe positional embedding table"
            )
        wpe = params["wpe"]
        if any(
            pos < 0 or pos >= int(wpe.shape[0]) for pos in resolved_positions
        ):
            raise ValueError("position outside the checkpoint positional table")
        rows = np.array(wpe[list(resolved_positions)], copy=True)
        record = self._budget.capture(
            "positional_encoding.wpe",
            rows,
            axes=("positions", "d_model"),
        )
        return PositionalEncodingInspection(
            positions=resolved_positions,
            capture=record,
            budget=self._budget.snapshot(),
        )

    def inspect_attention_heads(
        self,
        token_ids: Sequence[int],
        *,
        layers: Sequence[int] | None = None,
        query_position: int | None = None,
    ) -> AttentionHeadsInspection:
        """Capture attention patterns and summarize each layer's heads."""

        config = self.config
        token_tuple = tuple(int(token) for token in token_ids)
        if not token_tuple:
            raise ValueError("token_ids must be non-empty")
        resolved_layers = (
            tuple(range(config.n_layers))
            if layers is None
            else tuple(int(layer) for layer in layers)
        )
        if not resolved_layers:
            raise ValueError("layers must be non-empty")
        if any(layer < 0 or layer >= config.n_layers for layer in resolved_layers):
            raise ValueError(f"layer outside [0, {config.n_layers})")
        query_pos = (
            len(token_tuple) - 1
            if query_position is None
            else query_position
        )
        if query_pos < 0 or query_pos >= len(token_tuple):
            raise ValueError("query_position outside the token sequence")
        sites = tuple(f"blocks.{layer}.attn_pattern" for layer in resolved_layers)
        snapshot = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            taps=sites,
            label="attention_heads_inspection",
            measure_peak=self._measure_peak,
        )
        heads: list[AttentionHeadInspection] = []
        for layer in resolved_layers:
            record = snapshot.capture_for(f"blocks.{layer}.attn_pattern")
            pattern = np.asarray(self._budget.read(record), dtype=np.float64)
            # pattern axes: (batch, heads, query, key)
            pattern_2d = pattern[0]
            key_count = int(pattern_2d.shape[-1])
            upper = np.triu(np.ones((len(token_tuple), len(token_tuple))), k=1)
            if len(token_tuple) > 1:
                window = pattern_2d[:, : len(token_tuple), : len(token_tuple)]
                causal_leak = float(np.max(np.abs(window[:, upper.astype(bool)])))
            else:
                causal_leak = 0.0
            for head in range(int(pattern_2d.shape[0])):
                weights = pattern_2d[head, query_pos, :]
                if key_count == 0:
                    continue
                top_key = int(np.argmax(weights))
                top_weight = float(weights[top_key])
                clipped = np.clip(weights, 1e-300, 1.0)
                entropy = float(-np.sum(weights * np.log(clipped)))
                heads.append(
                    AttentionHeadInspection(
                        layer=layer,
                        head=head,
                        query_position=query_pos,
                        top_key_position=top_key,
                        top_weight=min(1.0, max(0.0, top_weight)),
                        entropy_nats=max(0.0, entropy),
                        causal_leak_max_abs=max(0.0, causal_leak),
                    )
                )
        return AttentionHeadsInspection(
            token_ids=token_tuple,
            positions=snapshot.positions,
            query_position=query_pos,
            captures=snapshot.captures,
            heads=tuple(heads),
            dtype=snapshot.dtype,
            tolerance=snapshot.tolerance,
            budget=snapshot.budget,
            measurement=snapshot.measurement,
            capture_overhead_ms=snapshot.capture_overhead_ms,
        )

    def read_head_pattern(
        self,
        inspection: AttentionHeadsInspection,
        *,
        layer: int,
        head: int,
    ) -> npt.NDArray[np.generic]:
        """Read one head's attention weights from a captured full pattern."""

        record = inspection.pattern_capture(layer)
        pattern = self._budget.read(record)
        if head < 0 or head >= int(pattern.shape[1]):
            raise ValueError("head index outside captured attention pattern")
        return np.array(pattern[0, head], copy=True)


def parity_tolerance_for_dtype(dtype: ResearchDtype) -> ParityTolerance:
    """Re-export M5·3 tolerance lookup for consumers."""

    return tolerance_for(dtype)


def compare_captured(
    budget: CaptureBudget,
    actual: CaptureRecord,
    expected: CaptureRecord,
    *,
    tolerance: ParityTolerance | None = None,
) -> ArrayComparison:
    """Compare two captured tensors under their declared tolerance."""

    tol = tolerance if tolerance is not None else actual.tolerance
    return compare_arrays(budget.read(actual), budget.read(expected), tol)


def activation_site_parts(site: str) -> tuple[int, str] | None:
    """Public helper mirroring site name parsing (used by surgery/lens)."""

    return parse_activation_site(site)
