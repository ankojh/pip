"""Recording-depth policy and the bounded in-memory transient-frame buffer.

PLAN §05 fixes three recording depths:

* ``MINIMAL`` keeps timings, redacted summaries and outcomes only. Transient
  frames live in a bounded *in-memory* buffer and are never written to a
  temporary file. :meth:`BoundedTransientBuffer.clear` is called after
  verification, cancellation and crash cleanup.
* ``INSPECT`` may keep masked captures, context, reasoning and proposals on disk.
* ``DEEP`` may keep raw bounded payloads (tensors, logprobs) with explicit
  truncation markers.

Artifact *sensitivity* is separate from recording depth: a policy decides which
sensitivities may reach disk. ``MINIMAL`` never accepts raw or masked payloads,
even if the caller asks for them.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

MIB = 1024 * 1024


class RecordingDepth(StrEnum):
    """How much of a step is retained (PLAN §05)."""

    MINIMAL = "minimal"
    INSPECT = "inspect"
    DEEP = "deep"


class ArtifactSensitivity(StrEnum):
    """How sensitive an artifact payload is, independent of recording depth."""

    RAW = "raw"
    MASKED = "masked"
    REDACTED = "redacted"
    METADATA_ONLY = "metadata_only"


MINIMAL_SENSITIVITIES = frozenset(
    {ArtifactSensitivity.REDACTED, ArtifactSensitivity.METADATA_ONLY}
)
INSPECT_SENSITIVITIES = frozenset(
    {
        ArtifactSensitivity.MASKED,
        ArtifactSensitivity.REDACTED,
        ArtifactSensitivity.METADATA_ONLY,
    }
)
DEEP_SENSITIVITIES = frozenset(ArtifactSensitivity)


@dataclass(frozen=True)
class RecordingPolicy:
    """Bounded retention limits for one recording depth.

    ``transient_capacity_bytes`` bounds the in-memory frame buffer.
    ``deep_byte_cap_bytes`` is the hard per-payload cap applied to Deep artifacts;
    a larger payload is truncated and marked rather than silently dropped.
    """

    depth: RecordingDepth = RecordingDepth.MINIMAL
    transient_capacity_bytes: int = 8 * MIB
    deep_byte_cap_bytes: int = 4 * MIB

    def __post_init__(self) -> None:
        if self.transient_capacity_bytes < 0:
            raise ValueError("transient_capacity_bytes must be non-negative")
        if self.deep_byte_cap_bytes < 0:
            raise ValueError("deep_byte_cap_bytes must be non-negative")

    def allows(self, sensitivity: ArtifactSensitivity) -> bool:
        """True when this depth may persist a payload of ``sensitivity``."""

        if self.depth is RecordingDepth.MINIMAL:
            return sensitivity in MINIMAL_SENSITIVITIES
        if self.depth is RecordingDepth.INSPECT:
            return sensitivity in INSPECT_SENSITIVITIES
        return sensitivity in DEEP_SENSITIVITIES

    @property
    def keeps_transient_frames_on_disk(self) -> bool:
        """Minimal mode never spills a raw transient frame to disk."""

        return self.depth is not RecordingDepth.MINIMAL


@dataclass(frozen=True)
class TransientFrame:
    """One ephemeral capture held only in process memory."""

    run_id: str
    step_id: str
    frame_id: str
    media_type: str
    data: bytes = field(repr=False)
    captured_at_ms: int

    @property
    def size_bytes(self) -> int:
        """Size of the in-memory payload."""

        return len(self.data)


class BoundedTransientBuffer:
    """A byte-bounded in-memory frame buffer with deterministic FIFO eviction.

    The buffer deliberately has no file handle and no temporary directory: there
    is no code path that can write a raw frame to disk. When the capacity is
    exceeded the oldest frames are evicted and counted, so a caller can prove the
    buffer stayed bounded.
    """

    def __init__(self, capacity_bytes: int = 8 * MIB) -> None:
        if capacity_bytes < 0:
            raise ValueError("capacity_bytes must be non-negative")
        self._capacity_bytes = capacity_bytes
        self._frames: dict[str, deque[TransientFrame]] = {}
        self._total_bytes = 0
        self._dropped_frames = 0
        self._lock = threading.Lock()

    @property
    def capacity_bytes(self) -> int:
        """Configured maximum number of retained payload bytes."""

        return self._capacity_bytes

    @property
    def total_bytes(self) -> int:
        """Current retained payload size across every run."""

        with self._lock:
            return self._total_bytes

    @property
    def dropped_frames(self) -> int:
        """How many frames were evicted because the buffer was full."""

        with self._lock:
            return self._dropped_frames

    def add(self, frame: TransientFrame) -> bool:
        """Append ``frame``, evicting oldest frames to respect the byte cap.

        Returns ``True`` when the frame was retained and ``False`` when even an
        empty buffer could not hold it (the frame is dropped and counted).
        """

        size = frame.size_bytes
        with self._lock:
            if size > self._capacity_bytes:
                self._dropped_frames += 1
                return False
            bucket = self._frames.setdefault(frame.run_id, deque())
            bucket.append(frame)
            self._total_bytes += size
            self._evict_locked()
            return True

    def frames(
        self, *, run_id: str | None = None, step_id: str | None = None
    ) -> tuple[TransientFrame, ...]:
        """Retained frames in insertion order, optionally filtered."""

        with self._lock:
            collected: list[TransientFrame] = []
            for owner_run, bucket in self._frames.items():
                if run_id is not None and owner_run != run_id:
                    continue
                for frame in bucket:
                    if step_id is not None and frame.step_id != step_id:
                        continue
                    collected.append(frame)
            return tuple(collected)

    def bytes_for(self, *, run_id: str | None = None, step_id: str | None = None) -> int:
        """Retained bytes for an optional run/step filter."""

        return sum(frame.size_bytes for frame in self.frames(run_id=run_id, step_id=step_id))

    def clear(
        self, *, run_id: str | None = None, step_id: str | None = None
    ) -> int:
        """Discard matching frames and return how many were released."""

        with self._lock:
            if run_id is None and step_id is None:
                released = sum(len(bucket) for bucket in self._frames.values())
                self._frames.clear()
                self._total_bytes = 0
                return released
            released = 0
            for owner_run in list(self._frames):
                if run_id is not None and owner_run != run_id:
                    continue
                bucket = self._frames[owner_run]
                kept: deque[TransientFrame] = deque()
                for frame in bucket:
                    if step_id is None or frame.step_id == step_id:
                        self._total_bytes -= frame.size_bytes
                        released += 1
                    else:
                        kept.append(frame)
                if kept:
                    self._frames[owner_run] = kept
                else:
                    del self._frames[owner_run]
            return released

    def _evict_locked(self) -> None:
        while self._total_bytes > self._capacity_bytes:
            oldest_run: str | None = None
            for owner_run, bucket in self._frames.items():
                if bucket:
                    oldest_run = owner_run
                    break
            if oldest_run is None:
                self._total_bytes = 0
                return
            bucket = self._frames[oldest_run]
            frame = bucket.popleft()
            self._total_bytes -= frame.size_bytes
            self._dropped_frames += 1
            if not bucket:
                del self._frames[oldest_run]


__all__ = [
    "DEEP_SENSITIVITIES",
    "INSPECT_SENSITIVITIES",
    "MIB",
    "MINIMAL_SENSITIVITIES",
    "ArtifactSensitivity",
    "BoundedTransientBuffer",
    "RecordingDepth",
    "RecordingPolicy",
    "TransientFrame",
]
