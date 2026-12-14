"""Dispatch ledger tests.

The ledger never retries. A synthetic posted ack below is clearly labelled: it is
NOT native actuation evidence and nothing here touches a desktop.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from pip_core.ipc.dispatch import (
    DispatchLedger,
    UnboundNativeTransport,
    acknowledgement_detail_present,
)
from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.ipc.samples import sample_dispatch_intent, sha256_hex
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    DispatchAck,
    DispatchStatus,
    Outcome,
    OutcomeVerdict,
    VerifierSignal,
    VerifierSignalType,
)
from pip_core.schemas.jsonio import validate_json


class Clock:
    def __init__(self, now: int = 1_000) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now

    def advance(self, delta: int) -> None:
        self.now += delta


def synthetic_posted_ack(
    dispatch_id: str, *, clock: Callable[[], int] = lambda: 1_000
) -> DispatchAck:
    """SYNTHETIC evidence only: no native transport exists in this test process."""

    return DispatchAck(
        dispatch_id=dispatch_id,
        posted_at_ms=clock(),
        status=DispatchStatus.POSTED,
        detail="synthetic posted ack (not native actuation evidence)",
        pre_dispatch_check="passed",
    )


def synthetic_outcome(
    dispatch_id: str,
    *,
    verdict: OutcomeVerdict = OutcomeVerdict.CONFIRMED,
    unresolved: bool = False,
) -> Outcome:
    return Outcome(
        outcome_id="outc_synthetic_020",
        run_id="run_synthetic_001",
        step_id="step_synthetic_002",
        dispatch_id=dispatch_id,
        verdict=verdict,
        verifier_evidence=[
            VerifierSignal(
                signal_id="sig_pixels",
                signal_type=VerifierSignalType.PIXEL_DIFF,
                verdict=verdict,
                weight=0.8,
                detail="synthetic pixel difference (not a screen capture)",
                verifier_version="0.1.0",
            )
        ],
        settling_time_ms=250,
        ack_received=True,
        unresolved=unresolved,
        before_observation_id="obs_synthetic_003",
        after_observation_id="obs_synthetic_004",
        human_correction=AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE),
        verifier_version="0.1.0",
    )


def test_prepare_registers_before_any_effect() -> None:
    clock = Clock()
    ledger = DispatchLedger(clock=clock)
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    record = ledger.record(intent.dispatch_id)
    assert record is not None
    assert record.status is DispatchStatus.PREPARED
    assert record.ack is None
    status = ledger.status(intent.dispatch_id)
    assert status is not None
    assert status.ack_present is False
    assert status.ack_missing_reason is AbsentReason.NOT_EXPOSED
    assert status.unresolved is False


def test_duplicate_dispatch_id_is_rejected() -> None:
    ledger = DispatchLedger()
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    with pytest.raises(ProtocolError) as caught:
        ledger.prepare(intent)
    assert caught.value.code is ErrorCode.DUPLICATE_DISPATCH_ID


def test_acknowledgement_is_recorded_once() -> None:
    clock = Clock()
    ledger = DispatchLedger(clock=clock)
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    ack = synthetic_posted_ack(intent.dispatch_id, clock=clock)
    record = ledger.acknowledge(ack)
    assert record.status is DispatchStatus.POSTED
    assert acknowledgement_detail_present(ack) is True
    status = ledger.status(intent.dispatch_id)
    assert status is not None
    assert status.ack_present is True
    assert status.ack_missing_reason is None
    with pytest.raises(ProtocolError) as caught:
        ledger.acknowledge(ack)
    assert caught.value.code is ErrorCode.DUPLICATE_DISPATCH_ID


def test_acknowledging_an_unknown_dispatch_is_rejected() -> None:
    ledger = DispatchLedger()
    with pytest.raises(ProtocolError) as caught:
        ledger.acknowledge(synthetic_posted_ack("dsp_unknown"))
    assert caught.value.code is ErrorCode.UNKNOWN_DISPATCH_ID


def test_acknowledging_a_canceled_dispatch_is_rejected() -> None:
    ledger = DispatchLedger()
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    ledger.cancel(intent.dispatch_id)
    with pytest.raises(ProtocolError) as caught:
        ledger.acknowledge(synthetic_posted_ack(intent.dispatch_id))
    assert caught.value.code is ErrorCode.INVALID_ENVELOPE


def test_cancel_before_posting_is_a_no_op_success() -> None:
    ledger = DispatchLedger()
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    ack = ledger.cancel(intent.dispatch_id, reason="test cancel")
    assert ack.status is DispatchStatus.CANCELED
    assert ack.pre_dispatch_check == "not_run"
    assert "test cancel" in (ack.detail or "")


def test_cancel_after_posting_is_audited_not_retracted() -> None:
    clock = Clock()
    ledger = DispatchLedger(clock=clock)
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    ledger.acknowledge(synthetic_posted_ack(intent.dispatch_id, clock=clock))
    ack = ledger.cancel(intent.dispatch_id)
    assert ack.status is DispatchStatus.REJECTED
    assert ack.pre_dispatch_check == "passed"
    assert "audited" in (ack.detail or "")


def test_cancelling_an_unknown_dispatch_is_rejected() -> None:
    ledger = DispatchLedger()
    with pytest.raises(ProtocolError) as caught:
        ledger.cancel("dsp_unknown")
    assert caught.value.code is ErrorCode.UNKNOWN_DISPATCH_ID


def test_outcome_without_acknowledgement_stays_unresolved() -> None:
    ledger = DispatchLedger()
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    record = ledger.record_outcome(synthetic_outcome(intent.dispatch_id))
    assert record.status is DispatchStatus.UNRESOLVED
    assert record.ack_expired is True
    status = ledger.status(intent.dispatch_id)
    assert status is not None
    assert status.unresolved is True
    assert status.ack_present is False


def test_verified_outcome_requires_a_posted_acknowledgement() -> None:
    clock = Clock()
    ledger = DispatchLedger(clock=clock)
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    ledger.acknowledge(synthetic_posted_ack(intent.dispatch_id, clock=clock))
    record = ledger.record_outcome(synthetic_outcome(intent.dispatch_id))
    assert record.status is DispatchStatus.VERIFIED
    status = ledger.status(intent.dispatch_id)
    assert status is not None
    assert status.status is DispatchStatus.VERIFIED
    assert status.outcome is not None


def test_outcome_after_rejection_is_unresolved_not_verified() -> None:
    ledger = DispatchLedger()
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    ledger.acknowledge(
        DispatchAck(
            dispatch_id=intent.dispatch_id,
            posted_at_ms=1_000,
            status=DispatchStatus.REJECTED,
            detail="no native actuator bound",
            pre_dispatch_check="not_run",
        )
    )
    record = ledger.record_outcome(synthetic_outcome(intent.dispatch_id))
    assert record.status is DispatchStatus.UNRESOLVED


def test_outcome_cannot_be_recorded_twice() -> None:
    clock = Clock()
    ledger = DispatchLedger(clock=clock)
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    ledger.acknowledge(synthetic_posted_ack(intent.dispatch_id, clock=clock))
    ledger.record_outcome(synthetic_outcome(intent.dispatch_id))
    with pytest.raises(ProtocolError) as caught:
        ledger.record_outcome(synthetic_outcome(intent.dispatch_id))
    assert caught.value.code is ErrorCode.INVALID_ENVELOPE


def test_outcome_must_name_its_dispatch() -> None:
    ledger = DispatchLedger()
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    outcome = synthetic_outcome(intent.dispatch_id)
    raw = outcome.model_dump(mode="json")
    raw["dispatch_id"] = AbsentField[str](
        absent_reason=AbsentReason.NOT_EXPOSED
    ).model_dump(mode="json")
    anonymous_outcome = validate_json(Outcome, raw)
    with pytest.raises(ProtocolError) as caught:
        ledger.record_outcome(anonymous_outcome)
    assert caught.value.code is ErrorCode.INVALID_ENVELOPE


def test_sweep_marks_late_acknowledgements_unresolved() -> None:
    clock = Clock()
    ledger = DispatchLedger(clock=clock, ack_deadline_ms=500)
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    clock.advance(501)
    expired = ledger.sweep_unacked()
    assert [record.intent.dispatch_id for record in expired] == [intent.dispatch_id]
    status = ledger.status(intent.dispatch_id)
    assert status is not None
    assert status.unresolved is True
    assert status.ack_missing_reason is AbsentReason.EXPIRED


def test_status_reports_expiry_without_a_sweep() -> None:
    clock = Clock()
    ledger = DispatchLedger(clock=clock, ack_deadline_ms=500)
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    clock.advance(501)
    status = ledger.status(intent.dispatch_id)
    assert status is not None
    assert status.status is DispatchStatus.UNRESOLVED
    assert status.ack_missing_reason is AbsentReason.EXPIRED


def test_a_fresh_prepared_intent_is_not_swept() -> None:
    clock = Clock()
    ledger = DispatchLedger(clock=clock, ack_deadline_ms=500)
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    clock.advance(100)
    assert ledger.sweep_unacked() == []


def test_unknown_status_is_absent_not_invented() -> None:
    ledger = DispatchLedger()
    assert ledger.status("dsp_unknown") is None
    assert ledger.record("dsp_unknown") is None


def test_ledger_evicts_a_finished_entry_stays_bounded() -> None:
    ledger = DispatchLedger(max_entries=1)
    first = sample_dispatch_intent(dispatch_id="dsp_001")
    ledger.prepare(first)
    ledger.cancel(first.dispatch_id)
    second = sample_dispatch_intent(dispatch_id="dsp_002")
    ledger.prepare(second)
    assert len(ledger) == 1
    assert ledger.record("dsp_001") is None
    assert ledger.record("dsp_002") is not None


def test_ledger_refuses_new_work_when_full_of_in_flight_intents() -> None:
    ledger = DispatchLedger(max_entries=1)
    ledger.prepare(sample_dispatch_intent(dispatch_id="dsp_001"))
    with pytest.raises(ProtocolError) as caught:
        ledger.prepare(sample_dispatch_intent(dispatch_id="dsp_002"))
    assert caught.value.code is ErrorCode.BACKPRESSURE_REJECTED


def test_unbound_transport_refuses_honestly() -> None:
    transport = UnboundNativeTransport()
    intent = sample_dispatch_intent()
    ack = transport.post(intent)
    assert ack.status is DispatchStatus.REJECTED
    assert ack.pre_dispatch_check == "not_run"
    assert ack.dispatch_id == intent.dispatch_id
    assert "no native actuator" in (ack.detail or "")


def test_ledger_records_the_honest_refusal() -> None:
    ledger = DispatchLedger()
    intent = sample_dispatch_intent()
    ledger.prepare(intent)
    ledger.acknowledge(UnboundNativeTransport().post(intent))
    status = ledger.status(intent.dispatch_id)
    assert status is not None
    assert status.status is DispatchStatus.REJECTED
    assert status.ack_present is True


def test_absent_detail_is_distinguished_from_empty_detail() -> None:
    ack = DispatchAck(
        dispatch_id="dsp_001",
        posted_at_ms=1,
        status=DispatchStatus.CANCELED,
        detail=AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE),
        pre_dispatch_check="not_run",
    )
    assert acknowledgement_detail_present(ack) is False
    assert sha256_hex("x") != sha256_hex("y")
