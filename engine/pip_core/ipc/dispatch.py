"""Dispatch ledger: ``prepare → posted ack → verified outcome`` with explicit gaps.

The ledger is the audit anchor demanded by PLAN §04/§10. It records the intent
*before* any effect, stores the native acknowledgement, and records the verified
outcome. A record with no acknowledgement is reported as ``unresolved``; it is
never retried automatically, and a second acknowledgement for the same dispatch is
rejected instead of being merged.

This module contains no actuator and no simulation. Tests may drive it with
synthetic acks, which must be labelled synthetic evidence.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.ipc.messages import IntentStatusPayload
from pip_core.ipc.session import monotonic_ms
from pip_core.schemas import (
    AbsentReason,
    DispatchAck,
    DispatchIntent,
    DispatchStatus,
    Outcome,
    is_absent,
    resolved_text,
)

DEFAULT_ACK_DEADLINE_MS = 2_000
MAX_LEDGER_ENTRIES = 4_096


class NativeTransport(Protocol):
    """The native shell's side of prepare_dispatch.

    The engine calls this exactly once per intent. Implementations live in the
    native bridge (M3); in-process contract tests inject a synthetic transport.
    """

    def post(self, intent: DispatchIntent) -> DispatchAck:
        """Post one intent natively, or refuse it with a typed ack."""


class UnboundNativeTransport:
    """Default transport when no native actuator exists in this process.

    It refuses every intent with an explicit ``not_run`` pre-dispatch check. This
    is the honest state of a Linux contract host: nothing is posted and nothing is
    simulated.
    """

    def __init__(self, *, clock: Callable[[], int] = monotonic_ms) -> None:
        self._clock = clock

    def post(self, intent: DispatchIntent) -> DispatchAck:
        return DispatchAck(
            dispatch_id=intent.dispatch_id,
            posted_at_ms=self._clock(),
            status=DispatchStatus.REJECTED,
            detail=(
                "no native actuator is bound in this process; the intent was recorded "
                "and refused before any desktop effect"
            ),
            pre_dispatch_check="not_run",
        )


@dataclass
class DispatchRecord:
    """Recorded state for one dispatch ID."""

    intent: DispatchIntent
    status: DispatchStatus
    prepared_at_monotonic_ms: int
    ack_deadline_ms: int = DEFAULT_ACK_DEADLINE_MS
    ack: DispatchAck | None = None
    outcome: Outcome | None = None
    ack_expired: bool = False


class DispatchLedger:
    """Bounded, insertion-ordered dispatch state machine."""

    def __init__(
        self,
        *,
        clock: Callable[[], int] = monotonic_ms,
        max_entries: int = MAX_LEDGER_ENTRIES,
        ack_deadline_ms: int = DEFAULT_ACK_DEADLINE_MS,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._clock = clock
        self._max_entries = max_entries
        self._ack_deadline_ms = ack_deadline_ms
        self._records: OrderedDict[str, DispatchRecord] = OrderedDict()

    def __len__(self) -> int:
        return len(self._records)

    def prepare(
        self, intent: DispatchIntent, *, ack_deadline_ms: int | None = None
    ) -> DispatchRecord:
        """Register an intent before any effect. Duplicate IDs are rejected."""

        if intent.dispatch_id in self._records:
            raise ProtocolError(
                ErrorCode.DUPLICATE_DISPATCH_ID,
                f"dispatch_id {intent.dispatch_id!r} was already prepared",
            )
        if len(self._records) >= self._max_entries:
            self._evict_one()
        record = DispatchRecord(
            intent=intent,
            status=DispatchStatus.PREPARED,
            prepared_at_monotonic_ms=self._clock(),
            ack_deadline_ms=ack_deadline_ms or self._ack_deadline_ms,
        )
        self._records[intent.dispatch_id] = record
        return record

    def acknowledge(self, ack: DispatchAck) -> DispatchRecord:
        """Record exactly one native acknowledgement."""

        record = self._require(ack.dispatch_id)
        if record.ack is not None:
            raise ProtocolError(
                ErrorCode.DUPLICATE_DISPATCH_ID,
                f"dispatch {ack.dispatch_id!r} already has an acknowledgement; "
                "unresolved effects are never replayed",
            )
        if record.status in {
            DispatchStatus.CANCELED,
            DispatchStatus.UNRESOLVED,
            DispatchStatus.VERIFIED,
        }:
            raise ProtocolError(
                ErrorCode.INVALID_ENVELOPE,
                f"dispatch {ack.dispatch_id!r} is already {record.status.value}",
            )
        record.ack = ack
        record.status = _STATUS_FROM_ACK[ack.status]
        return record

    def record_outcome(self, outcome: Outcome) -> DispatchRecord:
        """Attach a verified outcome; without a posted ack the record stays unresolved."""

        dispatch_id = resolved_text(outcome.dispatch_id)
        if dispatch_id is None:
            raise ProtocolError(
                ErrorCode.INVALID_ENVELOPE, "outcome must name its dispatch_id"
            )
        record = self._require(dispatch_id)
        if record.outcome is not None:
            raise ProtocolError(
                ErrorCode.INVALID_ENVELOPE,
                f"dispatch {dispatch_id!r} already has an outcome",
            )
        record.outcome = outcome
        if record.ack is None or record.ack.status is not DispatchStatus.POSTED:
            record.status = DispatchStatus.UNRESOLVED
            record.ack_expired = record.ack is None
        elif outcome.unresolved or outcome.verdict.value == "unknown":
            record.status = DispatchStatus.UNRESOLVED
        else:
            record.status = DispatchStatus.VERIFIED
        return record

    def cancel(self, dispatch_id: str, *, reason: str = "user cancel") -> DispatchAck:
        """Cancel a dispatch.

        A posted effect is audited rather than retracted, so cancelling it returns a
        refusal ack. Nothing posted means the cancel is a no-op success.
        """

        record = self._require(dispatch_id)
        if record.status is DispatchStatus.POSTED:
            return DispatchAck(
                dispatch_id=dispatch_id,
                posted_at_ms=self._clock(),
                status=DispatchStatus.REJECTED,
                detail=(
                    "already posted: posted effects are audited, not retracted; "
                    f"native Stop inhibits new events ({reason})"
                ),
                pre_dispatch_check="passed",
            )
        if record.status in {DispatchStatus.PREPARED, DispatchStatus.CANCELED}:
            record.status = DispatchStatus.CANCELED
            record.ack_expired = False
        return DispatchAck(
            dispatch_id=dispatch_id,
            posted_at_ms=self._clock(),
            status=DispatchStatus.CANCELED,
            detail=f"no posted effect to retract; prior status {record.status.value} ({reason})",
            pre_dispatch_check="not_run",
        )

    def sweep_unacked(self) -> list[DispatchRecord]:
        """Mark prepared intents whose acknowledgement window elapsed as unresolved."""

        now = self._clock()
        expired: list[DispatchRecord] = []
        for record in self._records.values():
            if record.status is DispatchStatus.PREPARED and (
                now - record.prepared_at_monotonic_ms > record.ack_deadline_ms
            ):
                record.status = DispatchStatus.UNRESOLVED
                record.ack_expired = True
                expired.append(record)
        return expired

    def status(self, dispatch_id: str) -> IntentStatusPayload | None:
        """Serializable status for one dispatch, or ``None`` when unknown."""

        record = self._records.get(dispatch_id)
        if record is None:
            return None
        if record.status is DispatchStatus.PREPARED and (
            self._clock() - record.prepared_at_monotonic_ms > record.ack_deadline_ms
        ):
            record.status = DispatchStatus.UNRESOLVED
            record.ack_expired = True
        ack_missing_reason = None
        if record.ack is None:
            ack_missing_reason = (
                AbsentReason.EXPIRED if record.ack_expired else AbsentReason.NOT_EXPOSED
            )
        return IntentStatusPayload(
            dispatch_id=dispatch_id,
            status=record.status,
            unresolved=record.status is DispatchStatus.UNRESOLVED,
            ack_present=record.ack is not None,
            ack_missing_reason=ack_missing_reason,
            outcome=record.outcome,
        )

    def record(self, dispatch_id: str) -> DispatchRecord | None:
        """Read-only access to the stored record for assertions and diagnostics."""

        return self._records.get(dispatch_id)

    def _require(self, dispatch_id: str) -> DispatchRecord:
        record = self._records.get(dispatch_id)
        if record is None:
            raise ProtocolError(
                ErrorCode.UNKNOWN_DISPATCH_ID,
                f"dispatch_id {dispatch_id!r} is not recorded",
            )
        return record

    def _evict_one(self) -> None:
        for dispatch_id, record in self._records.items():
            if record.status in {
                DispatchStatus.VERIFIED,
                DispatchStatus.REJECTED,
                DispatchStatus.CANCELED,
                DispatchStatus.UNRESOLVED,
            }:
                del self._records[dispatch_id]
                return
        raise ProtocolError(
            ErrorCode.BACKPRESSURE_REJECTED,
            "dispatch ledger is full of in-flight intents; refusing new work",
        )


_STATUS_FROM_ACK = {
    DispatchStatus.POSTED: DispatchStatus.POSTED,
    DispatchStatus.REJECTED: DispatchStatus.REJECTED,
    DispatchStatus.CANCELED: DispatchStatus.CANCELED,
}


def acknowledgement_detail_present(ack: DispatchAck) -> bool:
    """True when the native ack carried an explanatory detail string."""

    return not is_absent(ack.detail)


__all__ = [
    "DEFAULT_ACK_DEADLINE_MS",
    "MAX_LEDGER_ENTRIES",
    "DispatchLedger",
    "DispatchRecord",
    "NativeTransport",
    "UnboundNativeTransport",
    "acknowledgement_detail_present",
]
