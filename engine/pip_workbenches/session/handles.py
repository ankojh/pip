"""Bounded private tensor handles for research sessions (M5·3).

Large logits, activations and gradients stay behind bounded private handles with
explicit axes, dtype, shape, byte size, lifetime scope and session ownership.
Only small metadata descriptors cross IPC/UI boundaries; raw arrays never leak
into payloads and bounded capacity/LRU eviction/release keep large captures from
leaking or blocking Stop/UI.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_core.store.evidence import monotonic_ms

TENSOR_HANDLE_API_VERSION: Final = "m5.3.tensor-handles.v1"
DEFAULT_MAX_HANDLE_BYTES: Final = 64 * 1024 * 1024
DEFAULT_MAX_HANDLES: Final = 512


class HandleLifetime(StrEnum):
    """How long a private tensor handle is expected to live."""

    STEP = "step"
    SESSION = "session"
    PINNED = "pinned"


class TensorHandleError(RuntimeError):
    """Base class for tensor-handle contract failures."""


class TensorHandleCapacityError(TensorHandleError):
    """A tensor cannot fit without exceeding the bounded store capacity."""


class TensorHandleNotFoundError(TensorHandleError):
    """A handle id is unknown, released, or belongs to another session."""


class TensorHandle(StrictModel):
    """Small metadata record for one bounded private tensor handle."""

    api_version: str = TENSOR_HANDLE_API_VERSION
    handle_id: str = Field(min_length=1, max_length=128)
    session_id: str = Field(min_length=1, max_length=128)
    shape: tuple[int, ...] = Field(max_length=16)
    dtype: str = Field(min_length=1, max_length=32)
    axes: tuple[str, ...] = Field(max_length=16)
    byte_size: int = Field(ge=0)
    lifetime_scope: HandleLifetime = HandleLifetime.SESSION
    created_at_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _axes_match_shape(self) -> Self:
        if len(self.axes) != len(self.shape):
            raise ValueError(
                f"tensor handle has {len(self.shape)} shape dimensions but "
                f"{len(self.axes)} named axes"
            )
        if any(dim < 0 for dim in self.shape):
            raise ValueError("tensor handle shape dimensions must be non-negative")
        if any(not axis or len(axis) > 64 for axis in self.axes):
            raise ValueError("tensor handle axes must be non-empty names of <=64 chars")
        if len(set(self.axes)) != len(self.axes):
            raise ValueError("tensor handle axes must be unique")
        return self

    def descriptor(self) -> dict[str, object]:
        """JSON-safe metadata only, with no tensor values."""

        return {
            "api_version": self.api_version,
            "handle_id": self.handle_id,
            "session_id": self.session_id,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "axes": list(self.axes),
            "byte_size": self.byte_size,
            "lifetime_scope": self.lifetime_scope.value,
            "created_at_ms": self.created_at_ms,
        }


@dataclass
class _StoredTensor:
    handle: TensorHandle
    array: npt.NDArray[np.generic]
    access_order: int


class TensorHandleStore:
    """Thread-safe bounded private tensor store with explicit release and LRU eviction."""

    def __init__(
        self,
        *,
        max_bytes: int = DEFAULT_MAX_HANDLE_BYTES,
        max_handles: int = DEFAULT_MAX_HANDLES,
    ) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        if max_handles < 1:
            raise ValueError("max_handles must be positive")
        self._max_bytes = max_bytes
        self._max_handles = max_handles
        self._lock = threading.RLock()
        self._records: OrderedDict[str, _StoredTensor] = OrderedDict()
        self._total_bytes = 0
        self._peak_bytes = 0
        self._access_counter = 0
        self._evicted_count = 0
        self._released_count = 0

    @property
    def max_bytes(self) -> int:
        """Configured byte capacity."""

        return self._max_bytes

    @property
    def max_handles(self) -> int:
        """Configured maximum number of live handles."""

        return self._max_handles

    @property
    def total_bytes(self) -> int:
        """Bytes currently held by live handles."""

        with self._lock:
            return self._total_bytes

    @property
    def peak_bytes(self) -> int:
        """Highest total bytes held since store creation."""

        with self._lock:
            return self._peak_bytes

    @property
    def handle_count(self) -> int:
        """Number of live handles."""

        with self._lock:
            return len(self._records)

    @property
    def evicted_count(self) -> int:
        """Number of handles evicted by capacity/LRU pressure."""

        with self._lock:
            return self._evicted_count

    @property
    def released_count(self) -> int:
        """Number of handles explicitly released."""

        with self._lock:
            return self._released_count

    def put(
        self,
        array: npt.NDArray[np.generic] | npt.ArrayLike,
        *,
        session_id: str,
        axes: tuple[str, ...],
        lifetime_scope: HandleLifetime = HandleLifetime.SESSION,
        handle_id: str | None = None,
    ) -> TensorHandle:
        """Store a private copy of ``array`` and return small metadata only."""

        if not session_id or len(session_id) > 128:
            raise TensorHandleError("a tensor handle requires a valid session_id")
        if not isinstance(axes, tuple):
            raise TensorHandleError("axes must be a tuple of explicit axis names")
        source = np.asarray(array)
        if source.size == 0 and source.dtype == np.float64 and not source.flags.writeable:
            # np.asarray of an empty Python list; keep shape/dtype explicit
            pass
        stored = np.array(source, copy=True)
        stored.setflags(write=False)
        if len(axes) != stored.ndim:
            raise TensorHandleError(
                f"axes length {len(axes)} does not match tensor rank {stored.ndim}"
            )
        byte_size = int(stored.nbytes)
        if byte_size > self._max_bytes:
            raise TensorHandleCapacityError(
                f"tensor of {byte_size} bytes exceeds store capacity {self._max_bytes} bytes"
            )
        new_id = handle_id if handle_id is not None else f"tensor-{uuid.uuid4().hex[:16]}"
        handle = TensorHandle(
            handle_id=new_id,
            session_id=session_id,
            shape=tuple(int(dim) for dim in stored.shape),
            dtype=str(stored.dtype),
            axes=axes,
            byte_size=byte_size,
            lifetime_scope=lifetime_scope,
            created_at_ms=monotonic_ms(),
        )
        with self._lock:
            if new_id in self._records:
                raise TensorHandleError(f"tensor handle {new_id!r} already exists")
            self._make_room(byte_size, pinned=lifetime_scope is HandleLifetime.PINNED)
            self._access_counter += 1
            self._records[new_id] = _StoredTensor(
                handle=handle,
                array=stored,
                access_order=self._access_counter,
            )
            self._total_bytes += byte_size
            self._peak_bytes = max(self._peak_bytes, self._total_bytes)
        return handle

    def _make_room(self, incoming_bytes: int, *, pinned: bool) -> None:
        _ = pinned
        # Pinned handles are never evicted; capacity pressure evicts LRU non-pinned.
        while (
            len(self._records) >= self._max_handles
            or self._total_bytes + incoming_bytes > self._max_bytes
        ):
            evictable_id: str | None = None
            for candidate_id, record in self._records.items():
                if record.handle.lifetime_scope is HandleLifetime.PINNED:
                    continue
                evictable_id = candidate_id
                break
            if evictable_id is None:
                raise TensorHandleCapacityError(
                    "tensor handle store capacity exhausted by pinned handles"
                )
            record = self._records.pop(evictable_id)
            self._total_bytes -= record.handle.byte_size
            self._evicted_count += 1

    def _record(
        self, handle_id: str, *, session_id: str | None
    ) -> _StoredTensor:
        record = self._records.get(handle_id)
        if record is None:
            raise TensorHandleNotFoundError(
                f"tensor handle {handle_id!r} is unknown, released, or evicted"
            )
        if session_id is not None and record.handle.session_id != session_id:
            raise TensorHandleNotFoundError(
                f"tensor handle {handle_id!r} belongs to another session"
            )
        return record

    def get(
        self,
        handle_or_id: TensorHandle | str,
        *,
        session_id: str | None = None,
    ) -> npt.NDArray[np.generic]:
        """Read-only view of a stored tensor; access refreshes its LRU position."""

        handle_id = (
            handle_or_id.handle_id
            if isinstance(handle_or_id, TensorHandle)
            else handle_or_id
        )
        with self._lock:
            record = self._record(handle_id, session_id=session_id)
            self._access_counter += 1
            record.access_order = self._access_counter
            self._records.move_to_end(handle_id)
            return record.array

    def read_copy(
        self,
        handle_or_id: TensorHandle | str,
        *,
        session_id: str | None = None,
    ) -> npt.NDArray[np.generic]:
        """Return an independent writable copy of the stored tensor."""

        return np.array(self.get(handle_or_id, session_id=session_id), copy=True)

    def metadata(
        self,
        handle_id: str,
        *,
        session_id: str | None = None,
    ) -> TensorHandle:
        """Metadata record for one live handle."""

        with self._lock:
            return self._record(handle_id, session_id=session_id).handle

    def contains(
        self,
        handle_id: str,
        *,
        session_id: str | None = None,
    ) -> bool:
        """Whether a live handle exists (and optionally belongs to ``session_id``)."""

        with self._lock:
            record = self._records.get(handle_id)
            if record is None:
                return False
            return session_id is None or record.handle.session_id == session_id

    def list_handles(self, *, session_id: str | None = None) -> tuple[TensorHandle, ...]:
        """Live handles in deterministic creation order."""

        with self._lock:
            handles = [
                record.handle
                for record in sorted(
                    self._records.values(), key=lambda item: item.handle.created_at_ms
                )
                if session_id is None or record.handle.session_id == session_id
            ]
            return tuple(handles)

    def release(self, handle_id: str) -> bool:
        """Release one handle; returns False when it was already absent."""

        with self._lock:
            record = self._records.pop(handle_id, None)
            if record is None:
                return False
            self._total_bytes -= record.handle.byte_size
            self._released_count += 1
            return True

    def release_session(self, session_id: str) -> int:
        """Release every handle owned by ``session_id``; returns count released."""

        with self._lock:
            ids = [
                handle_id
                for handle_id, record in self._records.items()
                if record.handle.session_id == session_id
            ]
            for handle_id in ids:
                record = self._records.pop(handle_id)
                self._total_bytes -= record.handle.byte_size
                self._released_count += 1
            return len(ids)

    def release_all(self) -> int:
        """Release every live handle; returns count released."""

        with self._lock:
            count = len(self._records)
            self._records.clear()
            self._total_bytes = 0
            self._released_count += count
            return count


__all__ = [
    "DEFAULT_MAX_HANDLES",
    "DEFAULT_MAX_HANDLE_BYTES",
    "TENSOR_HANDLE_API_VERSION",
    "HandleLifetime",
    "TensorHandle",
    "TensorHandleCapacityError",
    "TensorHandleError",
    "TensorHandleNotFoundError",
    "TensorHandleStore",
]
