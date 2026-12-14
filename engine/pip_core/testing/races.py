"""Monotonic cancellation-generation race harness (M0·3).

Every run carries a monotonic generation counter. Advancing or cancelling the
generation makes any in-flight response from an older generation stale. Delivery
is a pure comparison: a stale response is dropped *before* its callback runs and
the drop is recorded as an audit event, never as a dispatch or outcome. No thread
timing is involved, so the race outcome is deterministic.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

from pip_core.schemas import EventType, JsonValue
from pip_core.store import CleanupReport, EvidenceStore, UnknownRunError

T = TypeVar("T")


class DeliveryStatus(StrEnum):
    """Result of delivering one generation-bound response."""

    DELIVERED = "delivered"
    DROPPED_STALE = "dropped_stale_generation"
    DROPPED_CANCELLED = "dropped_cancelled"
    DROPPED_UNKNOWN_RUN = "dropped_unknown_run"


@dataclass(frozen=True)
class GenerationState:
    """Monotonic generation state for one run."""

    run_id: str
    generation: int
    cancelled: bool
    reason: str | None


@dataclass(frozen=True)
class DeliveryReceipt:
    """Deterministic delivery decision for one response."""

    run_id: str
    generation: int
    current_generation: int
    status: DeliveryStatus
    reason: str
    event_seq: int | None = None


class CancellationRaceHarness:
    """Track per-run generations and drop superseded responses deterministically."""

    def __init__(self, store: EvidenceStore | None = None) -> None:
        self._store = store
        self._states: dict[str, GenerationState] = {}
        self._receipts: list[DeliveryReceipt] = []

    @property
    def store(self) -> EvidenceStore | None:
        """Optional store used for audit events and transient cleanup."""

        return self._store

    @property
    def receipts(self) -> tuple[DeliveryReceipt, ...]:
        """Every delivery decision in order."""

        return tuple(self._receipts)

    @property
    def dropped_receipts(self) -> tuple[DeliveryReceipt, ...]:
        """Only the responses that were dropped for being stale/cancelled."""

        return tuple(
            receipt
            for receipt in self._receipts
            if receipt.status is not DeliveryStatus.DELIVERED
        )

    def register(self, run_id: str, *, generation: int = 0) -> GenerationState:
        """Register a run's initial generation (idempotent)."""

        existing = self._states.get(run_id)
        if existing is not None:
            return existing
        state = GenerationState(
            run_id=run_id,
            generation=generation,
            cancelled=False,
            reason=None,
        )
        self._states[run_id] = state
        return state

    def state(self, run_id: str) -> GenerationState | None:
        """Current generation state, or ``None`` for an unregistered run."""

        return self._states.get(run_id)

    def advance(self, run_id: str, *, reason: str = "superseded") -> GenerationState:
        """Bump the generation, invalidating every older response."""

        state = self._states.get(run_id) or self.register(run_id)
        if state.cancelled:
            raise RuntimeError(f"run {run_id!r} is cancelled; its generation is frozen")
        next_state = GenerationState(
            run_id=run_id,
            generation=state.generation + 1,
            cancelled=False,
            reason=reason,
        )
        self._states[run_id] = next_state
        return next_state

    def cancel(self, run_id: str, *, reason: str = "user_stop") -> GenerationState:
        """Cancel a run, bump its generation and discard transient frames.

        When a store is attached, the run is marked terminal there too, so a new
        dispatch cannot be recorded after cancellation. Any later delivery is
        dropped before its callback and recorded as an audit event only.
        """

        state = self._states.get(run_id) or self.register(run_id)
        if state.cancelled:
            return state
        next_state = GenerationState(
            run_id=run_id,
            generation=state.generation + 1,
            cancelled=True,
            reason=reason,
        )
        self._states[run_id] = next_state
        if self._store is not None and self._store.get_run(run_id) is not None:
            self._store.cancel_run(run_id, reason=reason)
        return next_state

    def deliver(self, run_id: str, generation: int, *, reason: str = "") -> DeliveryReceipt:
        """Deliver or drop one response based on the current generation."""

        state = self._states.get(run_id)
        if state is None:
            receipt = DeliveryReceipt(
                run_id=run_id,
                generation=generation,
                current_generation=-1,
                status=DeliveryStatus.DROPPED_UNKNOWN_RUN,
                reason=reason or "run was never registered",
            )
            self._receipts.append(receipt)
            return receipt
        if state.cancelled:
            receipt = DeliveryReceipt(
                run_id=run_id,
                generation=generation,
                current_generation=state.generation,
                status=DeliveryStatus.DROPPED_CANCELLED,
                reason=reason or state.reason or "run cancelled",
            )
        elif generation != state.generation:
            receipt = DeliveryReceipt(
                run_id=run_id,
                generation=generation,
                current_generation=state.generation,
                status=DeliveryStatus.DROPPED_STALE,
                reason=reason or "superseded generation",
            )
        else:
            receipt = DeliveryReceipt(
                run_id=run_id,
                generation=generation,
                current_generation=state.generation,
                status=DeliveryStatus.DELIVERED,
                reason=reason or "current generation",
            )
        event_seq: int | None = None
        if receipt.status is not DeliveryStatus.DELIVERED:
            event_seq = self._append_audit(
                run_id,
                {
                    "kind": "late_response_dropped",
                    "scope": "generation",
                    "generation": generation,
                    "current_generation": state.generation,
                    "status": receipt.status.value,
                    "reason": receipt.reason,
                },
            )
            receipt = DeliveryReceipt(
                run_id=receipt.run_id,
                generation=receipt.generation,
                current_generation=receipt.current_generation,
                status=receipt.status,
                reason=receipt.reason,
                event_seq=event_seq,
            )
        self._receipts.append(receipt)
        return receipt

    def deliver_and_apply(
        self,
        run_id: str,
        generation: int,
        apply: Callable[[], T],
        *,
        reason: str = "",
    ) -> tuple[DeliveryReceipt, T | None]:
        """Run ``apply`` only when the response's generation is still current."""

        receipt = self.deliver(run_id, generation, reason=reason)
        if receipt.status is not DeliveryStatus.DELIVERED:
            return receipt, None
        return receipt, apply()

    def cleanup(self) -> CleanupReport:
        """Prove crash/cancel cleanup: no transient frames, temp files or orphans."""

        if self._store is None:
            raise RuntimeError("no evidence store is attached to the harness")
        return self._store.cleanup_interrupted_commits()

    def _append_audit(self, run_id: str, payload: Mapping[str, JsonValue]) -> int | None:
        if self._store is None:
            return None
        if self._store.get_run(run_id) is None:
            return None
        try:
            event = self._store.append_event(
                run_id,
                EventType.CANCELLED,
                payload=payload,
            )
        except UnknownRunError:
            return None
        return event.seq


__all__ = [
    "CancellationRaceHarness",
    "DeliveryReceipt",
    "DeliveryStatus",
    "GenerationState",
]
