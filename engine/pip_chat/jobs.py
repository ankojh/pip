"""Thread-safe background job registry and SSE fan-out for Pip Labs.

Long-running local Lab operations (RAG indexing, LoRA/DPO/GRPO training,
Compare sweeps, white-box probes) execute off the HTTP request thread and
report progress through :class:`LabJobRegistry`. Each job owns:

* a validated lifecycle state machine
  (``queued`` -> ``running`` / ``paused`` -> ``completed`` / ``cancelled`` / ``failed``),
* a bounded ring buffer of :class:`LabJobEvent` records so late-joining SSE
  subscribers can replay recent events deterministically,
* cooperative ``pause`` / ``resume`` and ``cancel`` events & callbacks, and
* non-blocking subscriber fan-out that terminates cleanly once the job reaches
  a terminal status or the daemon shuts down.
"""

from __future__ import annotations

import contextlib
import json
import logging
import queue
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

DEFAULT_MAX_EVENTS_PER_JOB = 512
DEFAULT_MAX_JOBS = 200
SUBSCRIBER_QUEUE_MAXSIZE = 1_024
_logger = logging.getLogger(__name__)


class LabJobStatus(StrEnum):
    """Lifecycle states for a background Lab job."""

    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in TERMINAL_JOB_STATUSES


TERMINAL_JOB_STATUSES: frozenset[LabJobStatus] = frozenset(
    {
        LabJobStatus.COMPLETED,
        LabJobStatus.CANCELLED,
        LabJobStatus.FAILED,
    }
)

ALLOWED_TRANSITIONS: dict[LabJobStatus, frozenset[LabJobStatus]] = {
    LabJobStatus.QUEUED: frozenset(
        {
            LabJobStatus.RUNNING,
            LabJobStatus.PAUSED,
            LabJobStatus.CANCELLED,
            LabJobStatus.FAILED,
        }
    ),
    LabJobStatus.RUNNING: frozenset(
        {
            LabJobStatus.PAUSED,
            LabJobStatus.COMPLETED,
            LabJobStatus.CANCELLED,
            LabJobStatus.FAILED,
        }
    ),
    LabJobStatus.PAUSED: frozenset(
        {
            LabJobStatus.RUNNING,
            LabJobStatus.CANCELLED,
            LabJobStatus.FAILED,
        }
    ),
    LabJobStatus.COMPLETED: frozenset(),
    LabJobStatus.CANCELLED: frozenset(),
    LabJobStatus.FAILED: frozenset(),
}


def _now_ms() -> int:
    return int(time.time() * 1_000)


def _clamp_progress(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass(frozen=True)
class LabJobEvent:
    """One timestamped, sequence-numbered SSE event emitted by a Lab job."""

    seq: int
    job_id: str
    event: str
    timestamp_ms: int
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "job_id": self.job_id,
            "event": self.event,
            "timestamp_ms": self.timestamp_ms,
            "data": dict(self.data),
        }

    def to_sse_frame(self) -> str:
        payload = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))
        return f"id: {self.seq}\nevent: {self.event}\ndata: {payload}\n\n"


@dataclass(frozen=True)
class LabJob:
    """Immutable snapshot of a Lab job's metadata, progress, and outcome."""

    id: str
    kind: str
    title: str
    status: LabJobStatus
    progress: float
    created_at_ms: int
    updated_at_ms: int
    started_at_ms: int | None = None
    finished_at_ms: int | None = None
    model_id: str | None = None
    provenance: str = "live_mlx"
    metadata: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    event_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "status": self.status.value,
            "progress": round(self.progress, 4),
            "created_at_ms": self.created_at_ms,
            "started_at_ms": self.started_at_ms,
            "finished_at_ms": self.finished_at_ms,
            "updated_at_ms": self.updated_at_ms,
            "model_id": self.model_id,
            "provenance": self.provenance,
            "metadata": dict(self.metadata),
            "result": dict(self.result) if self.result is not None else None,
            "error": self.error,
            "event_count": self.event_count,
        }


class LabJobContext:
    """Execution handle passed to background workers launched via the registry."""

    def __init__(
        self,
        registry: LabJobRegistry,
        job_id: str,
        cancel_event: threading.Event,
        pause_event: threading.Event | None = None,
    ) -> None:
        self._registry = registry
        self.job_id = job_id
        self.cancel_event = cancel_event
        self.pause_event = pause_event if pause_event is not None else threading.Event()

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    @property
    def is_paused(self) -> bool:
        return self.pause_event.is_set()

    def emit(
        self,
        event: str,
        data: dict[str, Any] | None = None,
        *,
        progress: float | None = None,
    ) -> LabJobEvent:
        return self._registry.emit(self.job_id, event, data, progress=progress)

    def set_progress(self, progress: float, *, message: str | None = None) -> LabJobEvent:
        payload: dict[str, Any] = {"progress": round(_clamp_progress(progress), 4)}
        if message:
            payload["message"] = message
        return self._registry.emit(self.job_id, "progress", payload, progress=progress)

    def update_metadata(self, updates: dict[str, Any]) -> LabJob:
        return self._registry.update_metadata(self.job_id, updates)


class _ManagedJob:
    """Mutable internal state for one tracked job. Guarded by registry lock."""

    def __init__(
        self,
        *,
        job_id: str,
        kind: str,
        title: str,
        created_at_ms: int,
        model_id: str | None,
        provenance: str,
        metadata: dict[str, Any],
        max_events: int,
        on_cancel: Callable[[], None] | None,
        on_pause: Callable[[], None] | None,
        on_resume: Callable[[], None] | None,
        on_finish: Callable[[], None] | None,
    ) -> None:
        self.id = job_id
        self.kind = kind
        self.title = title or kind
        self.status = LabJobStatus.QUEUED
        self.progress = 0.0
        self.created_at_ms = created_at_ms
        self.started_at_ms: int | None = None
        self.finished_at_ms: int | None = None
        self.updated_at_ms = created_at_ms
        self.model_id = model_id
        self.provenance = provenance
        self.metadata = dict(metadata)
        self.result: dict[str, Any] | None = None
        self.error: str | None = None
        self.next_seq = 0
        self.ring: deque[LabJobEvent] = deque(maxlen=max_events)
        self.subscribers: list[queue.Queue[LabJobEvent | None]] = []
        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()
        self.on_cancel = on_cancel
        self.on_pause = on_pause
        self.on_resume = on_resume
        self.on_finish = on_finish
        self.active_background_runners = 0
        self.resume_in_progress = False

    def take_finish_callback(self) -> Callable[[], None] | None:
        if not self.status.is_terminal or self.active_background_runners:
            return None
        callback = self.on_finish
        self.on_finish = None
        return callback

    def snapshot(self) -> LabJob:
        return LabJob(
            id=self.id,
            kind=self.kind,
            title=self.title,
            status=self.status,
            progress=self.progress,
            created_at_ms=self.created_at_ms,
            started_at_ms=self.started_at_ms,
            finished_at_ms=self.finished_at_ms,
            updated_at_ms=self.updated_at_ms,
            model_id=self.model_id,
            provenance=self.provenance,
            metadata=dict(self.metadata),
            result=dict(self.result) if self.result is not None else None,
            error=self.error,
            event_count=self.next_seq,
        )

    def append_event(
        self,
        event_name: str,
        data: dict[str, Any],
        *,
        timestamp_ms: int,
    ) -> LabJobEvent:
        self.next_seq += 1
        record = LabJobEvent(
            seq=self.next_seq,
            job_id=self.id,
            event=event_name,
            timestamp_ms=timestamp_ms,
            data=dict(data),
        )
        self.ring.append(record)
        self.updated_at_ms = timestamp_ms
        self._fan_out(record)
        return record

    def close_subscribers(self) -> None:
        self._fan_out(None)

    def _fan_out(self, item: LabJobEvent | None) -> None:
        for subscriber in list(self.subscribers):
            try:
                subscriber.put_nowait(item)
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    subscriber.get_nowait()
                with contextlib.suppress(queue.Full):
                    subscriber.put_nowait(item)


class LabJobRegistry:
    """Thread-safe registry for background Lab jobs and their SSE streams."""

    def __init__(
        self,
        *,
        max_events_per_job: int = DEFAULT_MAX_EVENTS_PER_JOB,
        max_jobs: int = DEFAULT_MAX_JOBS,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        if max_events_per_job < 1:
            raise ValueError("max_events_per_job must be at least 1")
        if max_jobs < 1:
            raise ValueError("max_jobs must be at least 1")
        self._max_events_per_job = max_events_per_job
        self._max_jobs = max_jobs
        self._clock_ms = clock_ms
        self._lock = threading.RLock()
        self._state_cond = threading.Condition(self._lock)
        self._jobs: dict[str, _ManagedJob] = {}
        self._order: list[str] = []
        self._shutdown_event = threading.Event()

    def create_job(
        self,
        kind: str,
        *,
        title: str = "",
        job_id: str | None = None,
        model_id: str | None = None,
        provenance: str = "live_mlx",
        metadata: dict[str, Any] | None = None,
        on_cancel: Callable[[], None] | None = None,
        on_pause: Callable[[], None] | None = None,
        on_resume: Callable[[], None] | None = None,
        on_finish: Callable[[], None] | None = None,
    ) -> LabJob:
        """Queue a job with optional cleanup after its terminal runner exits."""

        if not kind or not kind.strip():
            raise ValueError("job kind must be non-empty")
        now = self._clock_ms()
        resolved_id = job_id or f"job_{uuid.uuid4().hex[:12]}"
        with self._lock:
            if self._shutdown_event.is_set():
                raise RuntimeError("the Labs job registry is shutting down")
            if resolved_id in self._jobs:
                raise ValueError(f"job already exists: {resolved_id}")
            managed = _ManagedJob(
                job_id=resolved_id,
                kind=kind.strip(),
                title=title.strip() if title else kind.strip(),
                created_at_ms=now,
                model_id=model_id,
                provenance=provenance,
                metadata=dict(metadata or {}),
                max_events=self._max_events_per_job,
                on_cancel=on_cancel,
                on_pause=on_pause,
                on_resume=on_resume,
                on_finish=on_finish,
            )
            managed.append_event(
                "job_status",
                {"status": LabJobStatus.QUEUED.value, "progress": 0.0, "kind": managed.kind},
                timestamp_ms=now,
            )
            self._jobs[resolved_id] = managed
            self._order.append(resolved_id)
            self._prune_locked()
            return managed.snapshot()

    def get_job(self, job_id: str) -> LabJob | None:
        with self._lock:
            managed = self._jobs.get(job_id)
            return managed.snapshot() if managed is not None else None

    def list_jobs(
        self,
        *,
        status: LabJobStatus | None = None,
        kind: str | None = None,
    ) -> list[LabJob]:
        """Return job snapshots ordered newest-first."""

        with self._lock:
            results: list[LabJob] = []
            for jid in reversed(self._order):
                managed = self._jobs.get(jid)
                if managed is None:
                    continue
                if status is not None and managed.status is not status:
                    continue
                if kind is not None and managed.kind != kind:
                    continue
                results.append(managed.snapshot())
            return results

    def buffered_events(self, job_id: str, *, after_seq: int = 0) -> list[LabJobEvent]:
        """Return currently buffered events with ``seq > after_seq``."""

        with self._lock:
            managed = self._require_locked(job_id)
            return [ev for ev in managed.ring if ev.seq > after_seq]

    def set_cancel_callback(
        self, job_id: str, callback: Callable[[], None] | None
    ) -> None:
        with self._lock:
            managed = self._require_locked(job_id)
            managed.on_cancel = callback

    def set_pause_callback(
        self, job_id: str, callback: Callable[[], None] | None
    ) -> None:
        with self._lock:
            managed = self._require_locked(job_id)
            managed.on_pause = callback

    def set_resume_callback(
        self, job_id: str, callback: Callable[[], None] | None
    ) -> None:
        with self._lock:
            managed = self._require_locked(job_id)
            managed.on_resume = callback

    def update_metadata(self, job_id: str, updates: dict[str, Any]) -> LabJob:
        with self._lock:
            managed = self._require_locked(job_id)
            managed.metadata.update(updates)
            managed.updated_at_ms = self._clock_ms()
            return managed.snapshot()

    def cancel_event(self, job_id: str) -> threading.Event | None:
        with self._lock:
            managed = self._jobs.get(job_id)
            return managed.cancel_event if managed is not None else None

    def pause_event(self, job_id: str) -> threading.Event | None:
        with self._lock:
            managed = self._jobs.get(job_id)
            return managed.pause_event if managed is not None else None

    def transition(
        self,
        job_id: str,
        new_status: LabJobStatus,
        *,
        progress: float | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        message: str | None = None,
    ) -> LabJob:
        """Advance a job to ``new_status``, emit its status event, and close streams if terminal."""

        now = self._clock_ms()
        with self._state_cond:
            managed = self._require_locked(job_id)
            allowed = ALLOWED_TRANSITIONS[managed.status]
            if new_status not in allowed:
                raise ValueError(
                    f"invalid job transition for {job_id}: "
                    f"{managed.status.value} -> {new_status.value}"
                )
            managed.status = new_status
            if new_status is LabJobStatus.RUNNING and managed.started_at_ms is None:
                managed.started_at_ms = now
            if progress is not None:
                managed.progress = _clamp_progress(progress)
            elif new_status is LabJobStatus.COMPLETED:
                managed.progress = 1.0
            if result is not None:
                managed.result = dict(result)
            if error is not None:
                managed.error = error
            if new_status.is_terminal:
                managed.finished_at_ms = now

            payload: dict[str, Any] = {
                "status": new_status.value,
                "progress": round(managed.progress, 4),
            }
            if message:
                payload["message"] = message
            if result is not None:
                payload["result"] = dict(result)
            if error is not None:
                payload["error"] = error

            event_name = _event_name_for_status(new_status)
            managed.append_event(event_name, payload, timestamp_ms=now)
            if new_status.is_terminal:
                managed.close_subscribers()
            callback = managed.take_finish_callback()
            self._state_cond.notify_all()
            snapshot = managed.snapshot()
        _finish_job(job_id, callback)
        return snapshot

    def emit(
        self,
        job_id: str,
        event: str,
        data: dict[str, Any] | None = None,
        *,
        progress: float | None = None,
    ) -> LabJobEvent:
        """Record an event in the job's bounded ring buffer and fan out to SSE subscribers."""

        if not event or not event.strip():
            raise ValueError("event name must be non-empty")
        now = self._clock_ms()
        with self._lock:
            managed = self._require_locked(job_id)
            if progress is not None:
                managed.progress = _clamp_progress(progress)
            payload = dict(data or {})
            if progress is not None and "progress" not in payload:
                payload["progress"] = round(managed.progress, 4)
            return managed.append_event(event.strip(), payload, timestamp_ms=now)

    def complete_with_action(
        self, job_id: str, action: Callable[[], None], result: dict[str, Any]
    ) -> LabJob:
        """Publish a completed artifact atomically with respect to cancellation."""
        with self._state_cond:
            managed = self._require_locked(job_id)
            if managed.status is not LabJobStatus.RUNNING or managed.cancel_event.is_set():
                raise ValueError("job is no longer eligible to publish")
            action()
            return self.transition(job_id, LabJobStatus.COMPLETED, progress=1.0, result=result)

    def pause_job(
        self,
        job_id: str,
        *,
        reason: str = "paused by user",
        wait_timeout_s: float = 15.0,
    ) -> LabJob | None:
        """Request a graceful pause (checkpoint + transition to ``paused``)."""

        callback: Callable[[], None] | None = None
        wait_for_runner = False
        with self._state_cond:
            managed = self._jobs.get(job_id)
            if managed is None:
                return None
            if managed.status is LabJobStatus.PAUSED:
                return managed.snapshot()
            if managed.status.is_terminal:
                raise ValueError(
                    f"cannot pause terminal job {job_id} (status={managed.status.value})"
                )
            managed.pause_event.set()
            callback = managed.on_pause
            wait_for_runner = managed.active_background_runners > 0

        if callback is not None:
            with contextlib.suppress(Exception):
                callback()

        if wait_for_runner:
            deadline = time.monotonic() + max(0.0, wait_timeout_s)
            with self._state_cond:
                while True:
                    current = self._jobs.get(job_id)
                    if current is None:
                        return None
                    if (
                        current.status is LabJobStatus.PAUSED
                        or current.status.is_terminal
                    ):
                        return current.snapshot()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return current.snapshot()
                    self._state_cond.wait(min(0.1, remaining))

        return self.transition(job_id, LabJobStatus.PAUSED, message=reason)

    def resume_job(
        self,
        job_id: str,
        *,
        fn: Callable[[LabJobContext], dict[str, Any] | None] | None = None,
    ) -> LabJob | None:
        """Resume a ``paused`` job via ``fn``, ``on_resume``, or a direct transition."""

        resume_cb: Callable[[], None] | None = None
        with self._state_cond:
            managed = self._jobs.get(job_id)
            if managed is None:
                return None
            if managed.status is not LabJobStatus.PAUSED:
                raise ValueError(
                    f"cannot resume job {job_id}: status is "
                    f"{managed.status.value!r}, expected 'paused'"
                )
            if managed.resume_in_progress or managed.cancel_event.is_set():
                raise ValueError(f"job {job_id} is already resuming or being cancelled")
            managed.resume_in_progress = True
            managed.pause_event.clear()
            resume_cb = managed.on_resume

        try:
            if fn is not None:
                self.run_in_background(job_id, fn)
                return self.get_job(job_id)
            if resume_cb is not None:
                resume_cb()
                return self.get_job(job_id)
            return self.transition(job_id, LabJobStatus.RUNNING, message="resumed by user")
        finally:
            with self._state_cond:
                managed.resume_in_progress = False

    def cancel_job(
        self,
        job_id: str,
        *,
        reason: str = "cancelled by user",
    ) -> LabJob | None:
        """Cancel a non-terminal job, firing its cancel callback outside the lock."""

        callback: Callable[[], None] | None = None
        with self._state_cond:
            managed = self._jobs.get(job_id)
            if managed is None:
                return None
            if managed.status.is_terminal:
                return managed.snapshot()
            managed.cancel_event.set()
            callback = managed.on_cancel

        if callback is not None:
            with contextlib.suppress(Exception):
                callback()

        now = self._clock_ms()
        with self._state_cond:
            managed = self._jobs.get(job_id)
            if managed is None:
                return None
            if not managed.status.is_terminal:
                managed.status = LabJobStatus.CANCELLED
                managed.finished_at_ms = now
                managed.append_event(
                    "cancelled",
                    {
                        "status": LabJobStatus.CANCELLED.value,
                        "progress": round(managed.progress, 4),
                        "reason": reason,
                    },
                    timestamp_ms=now,
                )
                managed.close_subscribers()
                self._state_cond.notify_all()
            finish_callback = managed.take_finish_callback()
            snapshot = managed.snapshot()
        _finish_job(job_id, finish_callback)
        return snapshot

    def iter_events(
        self,
        job_id: str,
        *,
        after_seq: int = 0,
        stop_event: threading.Event | None = None,
        poll_interval_s: float = 0.25,
    ) -> Iterator[LabJobEvent]:
        """Replay buffered events and stream live events until the job finishes.

        Raises :class:`KeyError` if ``job_id`` is unknown.
        """

        sub_queue: queue.Queue[LabJobEvent | None] | None = None
        with self._lock:
            managed = self._require_locked(job_id)
            replay = [ev for ev in managed.ring if ev.seq > after_seq]
            already_terminal = managed.status.is_terminal
            if not already_terminal:
                sub_queue = queue.Queue(maxsize=SUBSCRIBER_QUEUE_MAXSIZE)
                managed.subscribers.append(sub_queue)

        last_seq = after_seq
        try:
            for item in replay:
                yield item
                last_seq = max(last_seq, item.seq)
            if already_terminal or sub_queue is None:
                return

            while True:
                if self._shutdown_event.is_set() or (
                    stop_event is not None and stop_event.is_set()
                ):
                    return
                try:
                    live = sub_queue.get(timeout=poll_interval_s)
                except queue.Empty:
                    with self._lock:
                        current = self._jobs.get(job_id)
                        if current is None or current.status.is_terminal:
                            return
                    continue
                if live is None:
                    return
                if live.seq <= last_seq:
                    continue
                last_seq = live.seq
                yield live
        finally:
            if sub_queue is not None:
                with self._lock:
                    managed_final = self._jobs.get(job_id)
                    if managed_final is not None and sub_queue in managed_final.subscribers:
                        managed_final.subscribers.remove(sub_queue)

    def run_in_background(
        self,
        job_id: str,
        fn: Callable[[LabJobContext], dict[str, Any] | None],
        *,
        on_exit: Callable[[], None] | None = None,
    ) -> threading.Thread:
        """Execute ``fn`` on a daemon thread with automatic status transitions."""

        with self._state_cond:
            managed = self._require_locked(job_id)
            if managed.status not in {LabJobStatus.QUEUED, LabJobStatus.PAUSED}:
                raise ValueError(
                    f"cannot start job {job_id}: status is {managed.status.value!r}"
                )
            cancel_ev = managed.cancel_event
            pause_ev = managed.pause_event
            managed.active_background_runners += 1
            self.transition(job_id, LabJobStatus.RUNNING)

        ctx = LabJobContext(self, job_id, cancel_ev, pause_ev)

        def _worker() -> None:
            try:
                try:
                    result = None if cancel_ev.is_set() else fn(ctx)
                finally:
                    if on_exit is not None:
                        on_exit()
                current = self.get_job(job_id)
                if current is None or current.status.is_terminal:
                    return
                if current.status is LabJobStatus.PAUSED:
                    return
                if cancel_ev.is_set():
                    self.cancel_job(job_id, reason="cancelled during execution")
                    return
                if isinstance(result, dict) and result.get("status") == "paused":
                    self.transition(
                        job_id,
                        LabJobStatus.PAUSED,
                        result=result,
                        message="paused with checkpoint",
                    )
                    return
                self.transition(
                    job_id,
                    LabJobStatus.COMPLETED,
                    progress=1.0,
                    result=result or {},
                )
            except Exception as exc:
                current = self.get_job(job_id)
                if current is not None and not current.status.is_terminal:
                    if cancel_ev.is_set():
                        self.cancel_job(job_id, reason="cancelled during execution")
                    else:
                        self.transition(
                            job_id,
                            LabJobStatus.FAILED,
                            error=f"{type(exc).__name__}: {exc}",
                        )
            finally:
                with self._state_cond:
                    managed.active_background_runners -= 1
                    finish_callback = managed.take_finish_callback()
                    self._state_cond.notify_all()
                _finish_job(job_id, finish_callback)

        thread = threading.Thread(
            target=_worker,
            name=f"pip-lab-job-{job_id}",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError as exc:
            try:
                if on_exit is not None:
                    on_exit()
                with self._state_cond:
                    if not managed.status.is_terminal:
                        self.transition(job_id, LabJobStatus.FAILED, error=str(exc))
            finally:
                with self._state_cond:
                    managed.active_background_runners -= 1
                    finish_callback = managed.take_finish_callback()
                _finish_job(job_id, finish_callback)
            raise
        return thread

    def shutdown(self) -> None:
        """Cancel all active jobs and close every waiting SSE subscriber."""

        self._shutdown_event.set()
        with self._lock:
            active_ids = [
                jid
                for jid, managed in self._jobs.items()
                if not managed.status.is_terminal
            ]
        for jid in active_ids:
            self.cancel_job(jid, reason="daemon shutting down")
        with self._lock:
            for managed in self._jobs.values():
                managed.close_subscribers()

    def _require_locked(self, job_id: str) -> _ManagedJob:
        managed = self._jobs.get(job_id)
        if managed is None:
            raise KeyError(f"job not found: {job_id}")
        return managed

    def _prune_locked(self) -> None:
        if len(self._order) <= self._max_jobs:
            return
        survivors: list[str] = []
        excess = len(self._order) - self._max_jobs
        for jid in self._order:
            managed = self._jobs.get(jid)
            if (
                excess > 0
                and managed is not None
                and managed.status.is_terminal
                and not managed.active_background_runners
            ):
                self._jobs.pop(jid, None)
                excess -= 1
            else:
                survivors.append(jid)
        self._order = survivors


def _finish_job(job_id: str, callback: Callable[[], None] | None) -> None:
    if callback is not None:
        try:
            callback()
        except Exception:
            _logger.exception("Failed to release resources for Lab job %s", job_id)


def _event_name_for_status(status: LabJobStatus) -> str:
    if status is LabJobStatus.COMPLETED:
        return "completed"
    if status is LabJobStatus.CANCELLED:
        return "cancelled"
    if status is LabJobStatus.FAILED:
        return "error"
    return "job_status"


__all__ = [
    "ALLOWED_TRANSITIONS",
    "DEFAULT_MAX_EVENTS_PER_JOB",
    "DEFAULT_MAX_JOBS",
    "TERMINAL_JOB_STATUSES",
    "LabJob",
    "LabJobContext",
    "LabJobEvent",
    "LabJobRegistry",
    "LabJobStatus",
]
