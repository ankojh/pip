"""Two-phase action persistence, crash recovery and unresolved-intent tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    DispatchAck,
    DispatchStatus,
    EventType,
    OutcomeVerdict,
    is_absent,
)
from pip_core.store import (
    DuplicateAckError,
    DuplicateDispatchError,
    DuplicateOutcomeError,
    EvidenceStore,
    EvidenceStoreError,
    RecordingDepth,
    RunRecord,
    RunTerminalError,
    StepState,
    UnknownDispatchOutcomeError,
)
from pip_core.testing import (
    FakeClock,
    make_intent,
    make_outcome,
    make_proposal,
)


def test_intent_before_outcome_pairs_and_updates_step_state(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal()
    intent = make_intent(proposal)
    store.record_dispatch_intent(intent)
    step = store.get_step("run_test", proposal.step_id)
    assert step is not None
    assert step.state is StepState.INTENT_RECORDED
    assert step.dispatch_id == intent.dispatch_id
    assert [item.intent_id for item in store.unresolved_intents("run_test")] == [
        intent.intent_id
    ]

    stored = store.record_outcome(make_outcome(proposal))
    assert stored.paired is True
    assert stored.intent_id == intent.intent_id
    assert store.unresolved_intents("run_test") == []
    step = store.get_step("run_test", proposal.step_id)
    assert step is not None and step.state is StepState.OUTCOME_RECORDED
    assert [event.event_type for event in store.events("run_test")] == [
        EventType.RUN_STARTED,
        EventType.DISPATCH_PREPARED,
        EventType.OUTCOME_VERIFIED,
    ]


def test_crash_between_intent_and_outcome_is_unresolved_on_reload_without_replay(
    store: EvidenceStore, clock: FakeClock
) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal()
    store.record_dispatch_intent(make_intent(proposal))
    event_count = store.event_count("run_test")
    store.close()

    reopened = EvidenceStore(store.db_path, clock=clock)
    try:
        unresolved = reopened.unresolved_intents("run_test")
        assert len(unresolved) == 1
        first = unresolved[0]
        assert first.intent_id == "intent_001"
        assert first.intent is not None
        plan = reopened.recover("run_test")
        assert plan.newly_marked == ("intent_001",)
        assert plan.transient_frames_discarded == 0
        assert reopened.event_count("run_test") == event_count + 1
        assert reopened.events("run_test")[-1].event_type is EventType.UNRESOLVED
        step = reopened.get_step("run_test", proposal.step_id)
        assert step is not None and step.state is StepState.UNRESOLVED
        assert reopened.unresolved_intents("run_test")[0].intent_id == "intent_001"
        # Recovery surfaces the interrupted action; it never invents a second one.
        assert reopened._connection.execute(
            "SELECT COUNT(*) AS total FROM dispatch_intents WHERE run_id = 'run_test'"
        ).fetchone()[0] == 1
        second = reopened.recover("run_test")
        assert second.newly_marked == ()
        assert second.already_marked == ("intent_001",)
        assert reopened.event_count("run_test") == event_count + 1
    finally:
        reopened.close()


def test_recovery_is_idempotent_across_multiple_restarts(
    store: EvidenceStore, clock: FakeClock
) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal()
    store.record_dispatch_intent(make_intent(proposal))
    store.close()
    for _ in range(3):
        reopened = EvidenceStore(store.db_path, clock=clock)
        try:
            report = reopened.recover("run_test")
            assert report.unresolved
            assert report.newly_marked in {("intent_001",), ()}
        finally:
            reopened.close()
    final = EvidenceStore(store.db_path, clock=clock)
    try:
        assert final.event_count("run_test") == 3
        assert [event.event_type for event in final.events("run_test")][-1] is (
            EventType.UNRESOLVED
        )
    finally:
        final.close()


def test_dispatch_ack_is_persisted_and_audited(store: EvidenceStore) -> None:
    store.start_run(
        RunRecord(run_id="run_test", recording_depth=RecordingDepth.INSPECT)
    )
    proposal = make_proposal()
    store.record_dispatch_intent(make_intent(proposal))
    ack = DispatchAck(
        dispatch_id="dispatch_001",
        posted_at_ms=1_001,
        status=DispatchStatus.POSTED,
        detail="native shell accepted the event",
        pre_dispatch_check="passed",
    )
    assert store.record_dispatch_ack(ack) == ack
    assert store.get_dispatch_ack("dispatch_001") == ack
    events = store.events("run_test")
    assert events[-1].event_type is EventType.DISPATCH_POSTED
    assert events[-1].payload["pre_dispatch_check"] == "passed"
    # An acknowledgement alone never resolves the action.
    assert [item.intent_id for item in store.unresolved_intents("run_test")] == [
        "intent_001"
    ]


def test_delete_run_removes_acknowledgements_with_their_intent(
    store: EvidenceStore,
) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal()
    store.record_dispatch_intent(make_intent(proposal))
    store.record_dispatch_ack(
        DispatchAck(
            dispatch_id="dispatch_001",
            posted_at_ms=1_001,
            status=DispatchStatus.POSTED,
            detail="posted",
            pre_dispatch_check="passed",
        )
    )
    report = store.delete_run("run_test")
    assert report.deleted_acks == 1
    assert report.deleted_intents == 1
    assert store.get_dispatch_ack("dispatch_001") is None


def test_minimal_ack_detail_is_redacted(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_min", recording_depth=RecordingDepth.MINIMAL))
    proposal = make_proposal(run_id="run_min")
    store.record_dispatch_intent(make_intent(proposal))
    store.record_dispatch_ack(
        DispatchAck(
            dispatch_id="dispatch_001",
            posted_at_ms=1_001,
            status=DispatchStatus.POSTED,
            detail="secret-ack-detail",
            pre_dispatch_check="passed",
        )
    )
    stored = store.get_dispatch_ack("dispatch_001")
    assert stored is not None
    assert is_absent(stored.detail)
    raw = store._connection.execute(
        "SELECT ack_json FROM dispatch_acks WHERE dispatch_id = 'dispatch_001'"
    ).fetchone()[0]
    assert "secret-ack-detail" not in raw


def test_duplicate_or_orphan_acknowledgements_are_rejected(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal()
    store.record_dispatch_intent(make_intent(proposal))
    ack = DispatchAck(
        dispatch_id="dispatch_001",
        posted_at_ms=1_001,
        status=DispatchStatus.POSTED,
        detail=AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE,
            type_hint="str",
            field_hint="detail",
        ),
        pre_dispatch_check="not_run",
    )
    store.record_dispatch_ack(ack)
    with pytest.raises(DuplicateAckError):
        store.record_dispatch_ack(ack)
    with pytest.raises(EvidenceStoreError, match="unknown dispatch"):
        store.record_dispatch_ack(
            DispatchAck(
                dispatch_id="dispatch_unknown",
                posted_at_ms=1_001,
                status=DispatchStatus.REJECTED,
                detail="not posted",
                pre_dispatch_check="failed",
            )
        )


def test_rejected_acknowledgement_is_recorded_as_its_own_event(
    store: EvidenceStore,
) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal()
    store.record_dispatch_intent(make_intent(proposal))
    store.record_dispatch_ack(
        DispatchAck(
            dispatch_id="dispatch_001",
            posted_at_ms=1_001,
            status=DispatchStatus.REJECTED,
            detail="pre-dispatch target moved",
            pre_dispatch_check="failed",
        )
    )
    assert store.events("run_test")[-1].event_type is EventType.DISPATCH_REJECTED


def test_duplicate_dispatch_is_rejected(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal()
    store.record_dispatch_intent(make_intent(proposal))
    with pytest.raises(DuplicateDispatchError):
        store.record_dispatch_intent(make_intent(proposal, intent_id="intent_002"))
    with pytest.raises(DuplicateDispatchError):
        store.record_dispatch_intent(
            make_intent(proposal, intent_id="intent_003", dispatch_id="dispatch_003")
        )


def test_outcome_with_unknown_dispatch_is_rejected(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal()
    store.record_dispatch_intent(make_intent(proposal))
    with pytest.raises(UnknownDispatchOutcomeError):
        store.record_outcome(make_outcome(proposal, dispatch_id="dispatch_unknown"))


def test_duplicate_outcomes_are_rejected(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal()
    store.record_dispatch_intent(make_intent(proposal))
    store.record_outcome(make_outcome(proposal))
    with pytest.raises(DuplicateOutcomeError):
        store.record_outcome(make_outcome(proposal, outcome_id="outcome_002"))
    with pytest.raises(DuplicateOutcomeError):
        store.record_outcome(make_outcome(proposal, outcome_id="outcome_003"))


def test_no_new_dispatch_after_cancel(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    store.cancel_run("run_test", reason="take_over")
    proposal = make_proposal()
    with pytest.raises(RunTerminalError):
        store.record_dispatch_intent(make_intent(proposal))
    with pytest.raises(RunTerminalError):
        store.record_dispatch_intent(
            make_intent(
                make_proposal(step_id="step_001"),
                intent_id="intent_002",
                dispatch_id="dispatch_002",
            )
        )


def test_outcome_without_intent_is_allowed_for_wait_or_finish(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal(step_id="step_finish")
    outcome = make_outcome(proposal, dispatch_id=None, detail="verified goal state")
    stored = store.record_outcome(outcome)
    assert stored.paired is False
    assert stored.intent_id is None
    step = store.get_step("run_test", proposal.step_id)
    assert step is not None and step.state is StepState.OUTCOME_RECORDED
    assert store.unresolved_intents("run_test") == []


def test_unresolved_outcome_keeps_unknown_verdict_and_marks_step(
    store: EvidenceStore,
) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal()
    store.record_dispatch_intent(make_intent(proposal))
    store.record_outcome(
        make_outcome(
            proposal,
            verdict=OutcomeVerdict.UNKNOWN,
            unresolved=True,
            detail="lost acknowledgement",
        )
    )
    step = store.get_step("run_test", proposal.step_id)
    assert step is not None and step.state is StepState.UNRESOLVED
    assert store.unresolved_intents("run_test") == []
    outcome = store.get_outcome_for_step("run_test", proposal.step_id)
    assert outcome is not None and outcome.unresolved is True


def test_recover_clears_transient_frames_temp_and_orphan_blobs(
    store: EvidenceStore,
) -> None:
    store.start_run(RunRecord(run_id="run_test", recording_depth=RecordingDepth.MINIMAL))
    proposal = make_proposal()
    store.stage_transient_frame(run_id="run_test", step_id=proposal.step_id, data=b"frame")
    store.record_dispatch_intent(make_intent(proposal))
    orphan = store.blob_store.put_bytes(b"metadata commit was interrupted")
    temp = store.blob_store.root / ".tmp-interrupted"
    temp.write_bytes(b"partial")
    report = store.recover("run_test")
    assert report.newly_marked == ("intent_001",)
    assert report.transient_frames_discarded == 1
    assert report.temp_files_removed == 1
    assert report.orphan_blobs_removed == (orphan.sha256,)
    assert store.transient_frames(run_id="run_test") == ()
    assert store.blob_store.scan_temp_files() == ()
    assert store.blob_store.has(orphan.sha256) is False


def test_recover_after_cancel_links_unresolved_intent_without_dispatch(
    store: EvidenceStore, tmp_path: Path, clock: FakeClock
) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal()
    store.record_dispatch_intent(make_intent(proposal))
    store.cancel_run("run_test", reason="user_stop")
    reopen = EvidenceStore(store.db_path, clock=clock)
    try:
        report = reopen.recover("run_test")
        assert report.newly_marked == ("intent_001",)
        assert [event.event_type for event in reopen.events("run_test")][-1] is (
            EventType.UNRESOLVED
        )
        assert reopen._connection.execute(
            "SELECT COUNT(*) AS total FROM outcomes"
        ).fetchone()[0] == 0
    finally:
        reopen.close()
