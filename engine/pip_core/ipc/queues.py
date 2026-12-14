"""Bounded, priority-aware outbound queues with explicit backpressure.

Control traffic and artifact/event traffic are separate queues with hard item and
byte caps, so a flood of artifact metadata can never delay Stop-related control
messages or grow memory without bound. Overflow is never silent: the queue either
rejects (control) or drops its lowest-priority, oldest item (artifacts) and counts
exactly what it dropped.
"""

from __future__ import annotations

import heapq
import threading
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

from pip_core.ipc.envelope import Envelope, MessagePriority
from pip_core.ipc.errors import BackpressureError

CONTROL_QUEUE_MAX_ITEMS: Final = 256
CONTROL_QUEUE_MAX_BYTES: Final = 256 * 1024
ARTIFACT_QUEUE_MAX_ITEMS: Final = 1024
ARTIFACT_QUEUE_MAX_BYTES: Final = 8 * 1024 * 1024


class QueuePolicy(StrEnum):
    """What happens when a bounded queue is full."""

    REJECT = "reject"
    DROP_LOWEST = "drop_lowest"


@dataclass(frozen=True)
class QueuedMessage:
    """One envelope plus its encoded size for byte accounting."""

    envelope: Envelope
    size_bytes: int
    enqueue_sequence: int


@dataclass
class QueueStats:
    """Observable queue health, surfaced in diagnostics rather than guessed."""

    name: str
    accepted: int = 0
    rejected: int = 0
    dropped: int = 0
    delivered: int = 0
    max_items_seen: int = 0
    max_bytes_seen: int = 0


@dataclass(order=True)
class _HeapEntry:
    negative_rank: int
    sequence: int
    message: QueuedMessage = field(compare=False)


class BoundedQueue:
    """Item- and byte-bounded priority queue, safe for one producer and one consumer."""

    def __init__(
        self,
        *,
        name: str,
        max_items: int,
        max_bytes: int,
        policy: QueuePolicy = QueuePolicy.REJECT,
    ) -> None:
        if max_items < 1 or max_bytes < 1:
            raise ValueError("queue bounds must be positive")
        self._name = name
        self._max_items = max_items
        self._max_bytes = max_bytes
        self._policy = policy
        self._heap: list[_HeapEntry] = []
        self._bytes = 0
        self._next_sequence = 0
        self._lock = threading.Lock()
        self._stats = QueueStats(name=name)

    @property
    def name(self) -> str:
        """Queue name, used in errors and stats."""

        return self._name

    @property
    def policy(self) -> QueuePolicy:
        """Configured overflow policy."""

        return self._policy

    @property
    def stats(self) -> QueueStats:
        """Snapshot of counters (copy, safe to serialize)."""

        with self._lock:
            return QueueStats(**vars(self._stats))

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    @property
    def byte_count(self) -> int:
        """Bytes currently held."""

        with self._lock:
            return self._bytes

    @property
    def max_items(self) -> int:
        """Hard item cap."""

        return self._max_items

    @property
    def max_bytes(self) -> int:
        """Hard byte cap."""

        return self._max_bytes

    def put(self, envelope: Envelope, size_bytes: int) -> QueuedMessage | None:
        """Enqueue one message.

        Returns the stored message, or ``None`` when the configured policy dropped
        it. Raises :class:`BackpressureError` when the policy is ``REJECT``.
        """

        if size_bytes < 0:
            raise ValueError("size_bytes cannot be negative")
        with self._lock:
            if len(self._heap) < self._max_items and self._bytes + size_bytes <= self._max_bytes:
                return self._insert_locked(envelope, size_bytes)
            if self._policy is QueuePolicy.REJECT:
                self._stats.rejected += 1
                raise BackpressureError(
                    self._name,
                    f"{len(self._heap)}/{self._max_items} items and "
                    f"{self._bytes}/{self._max_bytes} bytes in use",
                )
            rank = envelope.priority.rank
            if size_bytes > self._max_bytes:
                self._stats.dropped += 1
                return None
            # Drop the lowest-priority, oldest item(s) until the new one fits. If
            # the incoming message is itself less important than everything queued,
            # drop the arrival instead of losing a more important message.
            while self._heap and (
                len(self._heap) >= self._max_items
                or self._bytes + size_bytes > self._max_bytes
            ):
                worst_index = self._lowest_index_locked()
                if self._heap[worst_index].message.envelope.priority.rank > rank:
                    self._stats.dropped += 1
                    return None
                self._pop_index_locked(worst_index)
                self._stats.dropped += 1
            return self._insert_locked(envelope, size_bytes)

    def get(self) -> QueuedMessage:
        """Dequeue the highest-priority, oldest message (blocks if empty)."""

        while True:
            with self._lock:
                if self._heap:
                    entry = heapq.heappop(self._heap)
                    self._bytes -= entry.message.size_bytes
                    self._stats.delivered += 1
                    return entry.message
            # Release the lock and let another thread produce.
            threading.Event().wait(0.001)

    def try_get(self) -> QueuedMessage | None:
        """Non-blocking dequeue."""

        with self._lock:
            if not self._heap:
                return None
            entry = heapq.heappop(self._heap)
            self._bytes -= entry.message.size_bytes
            self._stats.delivered += 1
            return entry.message

    def clear(self) -> int:
        """Drop everything; returns how many messages were discarded."""

        with self._lock:
            count = len(self._heap)
            self._heap.clear()
            self._bytes = 0
            return count

    def _insert_locked(self, envelope: Envelope, size_bytes: int) -> QueuedMessage:
        message = QueuedMessage(
            envelope=envelope,
            size_bytes=size_bytes,
            enqueue_sequence=self._next_sequence,
        )
        self._next_sequence += 1
        heapq.heappush(
            self._heap,
            _HeapEntry(
                negative_rank=-envelope.priority.rank,
                sequence=message.enqueue_sequence,
                message=message,
            ),
        )
        self._bytes += size_bytes
        self._stats.accepted += 1
        self._stats.max_items_seen = max(self._stats.max_items_seen, len(self._heap))
        self._stats.max_bytes_seen = max(self._stats.max_bytes_seen, self._bytes)
        return message

    def _pop_lowest_locked(self) -> QueuedMessage:
        return self._pop_index_locked(self._lowest_index_locked())

    def _lowest_index_locked(self) -> int:
        return max(
            range(len(self._heap)),
            key=lambda index: (self._heap[index].negative_rank, -self._heap[index].sequence),
        )

    def _pop_index_locked(self, index: int) -> QueuedMessage:
        entry = self._heap.pop(index)
        if index < len(self._heap):
            heapq.heapify(self._heap)
        self._bytes -= entry.message.size_bytes
        return entry.message


def make_control_queue(
    *,
    max_items: int = CONTROL_QUEUE_MAX_ITEMS,
    max_bytes: int = CONTROL_QUEUE_MAX_BYTES,
) -> BoundedQueue:
    """Control traffic: small, bounded and never silently dropped."""

    return BoundedQueue(
        name="control",
        max_items=max_items,
        max_bytes=max_bytes,
        policy=QueuePolicy.REJECT,
    )


def make_artifact_queue(
    *,
    max_items: int = ARTIFACT_QUEUE_MAX_ITEMS,
    max_bytes: int = ARTIFACT_QUEUE_MAX_BYTES,
) -> BoundedQueue:
    """Artifact/event traffic: may shed its own low-priority backlog under flood."""

    return BoundedQueue(
        name="artifact",
        max_items=max_items,
        max_bytes=max_bytes,
        policy=QueuePolicy.DROP_LOWEST,
    )


def message_size(envelope: Envelope) -> int:
    """Encoded size of an envelope, used for byte accounting."""

    from pip_core.ipc.framing import encode_frame

    return len(encode_frame(envelope.model_dump(mode="json")))


__all__ = [
    "ARTIFACT_QUEUE_MAX_BYTES",
    "ARTIFACT_QUEUE_MAX_ITEMS",
    "CONTROL_QUEUE_MAX_BYTES",
    "CONTROL_QUEUE_MAX_ITEMS",
    "BoundedQueue",
    "MessagePriority",
    "QueuePolicy",
    "QueueStats",
    "QueuedMessage",
    "make_artifact_queue",
    "make_control_queue",
    "message_size",
]
