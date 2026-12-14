"""MockPredictor scenarios and deterministic cancellation-race harness tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from pip_core.schemas import ActionType, OutcomeVerdict
from pip_core.store import (
    ArtifactSensitivity,
    DuplicateDispatchError,
    EvidenceStore,
    RecordingDepth,
    RunRecord,
    RunTerminalError,
    StepState,
)
from pip_core.testing import (
    CancellationRaceHarness,
    DeliveryStatus,
    FakeClock,
    MockObservation,
    MockPredictor,
    MockScenario,
    MockScenarioKind,
    build_outcome,
    dispatch_id_for,
    make_intent,
)

RUN = "run_mock"
OBS = MockObservation(observation_id="obs_000", observation_hash="a" * 64, run_id=RUN)


def predictor(*kinds: MockScenarioKind) -> MockPredictor:
    return MockPredictor([MockScenario(kind) for kind in kinds], run_id=RUN)


def test_valid_action_scenario_produces_a_typed_proposal() -> None:
    prediction = predictor(MockScenarioKind.VALID_ACTION).predict(OBS)
    assert prediction.validation_error is None
    assert prediction.proposal is not None
    assert prediction.proposal.action_type is ActionType.CLICK
    assert prediction.proposal.target is not None
    assert prediction.stale is False
    assert prediction.crash_after_intent is False
    assert prediction.expected_outcome is OutcomeVerdict.CONFIRMED


def test_out_of_bounds_scenario_fails_schema_validation() -> None:
    prediction = predictor(MockScenarioKind.OUT_OF_BOUNDS).predict(OBS)
    assert prediction.proposal is None
    assert prediction.validation_error is not None
    assert prediction.raw_proposal is not None
    point = prediction.raw_proposal["target"]["coordinates"]["point"]
    assert point["x"] > OBS.display_bounds.width
    assert point["y"] > OBS.display_bounds.height


def test_stale_observation_scenario_uses_the_old_hash() -> None:
    stale_hash = "b" * 64
    predictor_instance = MockPredictor(
        [
            MockScenario(
                MockScenarioKind.STALE_OBSERVATION,
                stale_observation_hash=stale_hash,
            )
        ],
        run_id=RUN,
    )
    prediction = predictor_instance.predict(OBS)
    assert prediction.stale is True
    assert prediction.proposal is not None
    assert prediction.proposal.observation_hash == stale_hash
    assert prediction.expected_outcome is OutcomeVerdict.CONTRADICTED


def test_crash_scenario_flags_the_intent_outcome_gap() -> None:
    prediction = predictor(MockScenarioKind.CRASH_MID_STEP).predict(OBS)
    assert prediction.proposal is not None
    assert prediction.crash_after_intent is True


def test_unknown_outcome_scenario_builds_an_unresolved_outcome() -> None:
    prediction = predictor(MockScenarioKind.UNKNOWN_OUTCOME).predict(OBS)
    assert prediction.expected_outcome is OutcomeVerdict.UNKNOWN
    outcome = build_outcome(prediction)
    assert outcome.verdict is OutcomeVerdict.UNKNOWN
    assert outcome.unresolved is True


def test_delayed_response_scenario_reports_its_delay() -> None:
    predictor_instance = MockPredictor(
        [MockScenario(MockScenarioKind.DELAYED_RESPONSE, delay_ms=250)], run_id=RUN
    )
    prediction = predictor_instance.predict(OBS)
    assert prediction.delayed_ms == 250


def test_finish_and_abort_are_targetless() -> None:
    for kind in (MockScenarioKind.FINISH, MockScenarioKind.ABORT):
        prediction = predictor(kind).predict(OBS)
        assert prediction.proposal is not None
        assert prediction.proposal.target is None
        if kind is MockScenarioKind.FINISH:
            assert prediction.proposal.action_type is ActionType.FINISH
        else:
            assert prediction.proposal.action_type is ActionType.ABORT


def test_predictor_is_deterministic_and_resettable() -> None:
    predictor_instance = predictor(
        MockScenarioKind.VALID_ACTION, MockScenarioKind.FINISH
    )
    first = predictor_instance.predict(OBS)
    second = predictor_instance.predict(OBS)
    assert first.kind is MockScenarioKind.VALID_ACTION
    assert second.kind is MockScenarioKind.FINISH
    assert predictor_instance.exhausted is True
    with pytest.raises(IndexError):
        predictor_instance.predict(OBS)
    predictor_instance.reset()
    repeated = predictor_instance.predict(OBS)
    assert repeated.raw_proposal == first.raw_proposal
    assert repeated.proposal == first.proposal


def test_crash_between_intent_and_outcome_is_recovered_without_replay(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    prediction = predictor(MockScenarioKind.CRASH_MID_STEP).predict(OBS)
    assert prediction.proposal is not None
    intent = make_intent(prediction.proposal, dispatch_id=dispatch_id_for(prediction))
    try:
        store.start_run(RunRecord(run_id=RUN))
        store.record_dispatch_intent(intent)
        store.close()
        reopened = EvidenceStore(store.db_path, clock=clock)
        try:
            report = reopened.recover(RUN)
            assert report.newly_marked == (intent.intent_id,)
            assert len(report.unresolved) == 1
            assert reopened.events(RUN)[-1].event_type.value == "unresolved"
            assert reopened.unresolved_intents(RUN)[0].intent is not None
            assert reopened._connection.execute(
                "SELECT COUNT(*) FROM outcomes"
            ).fetchone()[0] == 0
            with pytest.raises(DuplicateDispatchError):
                reopened.record_dispatch_intent(intent)
        finally:
            reopened.close()
    finally:
        store.close()


def test_unknown_outcome_is_recorded_but_never_claims_success(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        store.start_run(RunRecord(run_id=RUN))
        prediction = predictor(MockScenarioKind.UNKNOWN_OUTCOME).predict(OBS)
        assert prediction.proposal is not None
        store.record_dispatch_intent(
            make_intent(prediction.proposal, dispatch_id=dispatch_id_for(prediction))
        )
        stored = store.record_outcome(build_outcome(prediction))
        assert stored.paired is True
        assert stored.outcome.verdict is OutcomeVerdict.UNKNOWN
        step = store.get_step(RUN, prediction.proposal.step_id)
        assert step is not None and step.state is StepState.UNRESOLVED
        assert store.unresolved_intents(RUN) == []
    finally:
        store.close()


def test_late_response_from_a_superseded_generation_is_dropped(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        store.start_run(RunRecord(run_id=RUN))
        harness = CancellationRaceHarness(store)
        state = harness.register(RUN)
        assert state.generation == 0
        harness.advance(RUN, reason="new_observation")
        applied: list[str] = []
        receipt, value = harness.deliver_and_apply(
            RUN, 0, lambda: applied.append("side effect")
        )
        assert receipt.status is DeliveryStatus.DROPPED_STALE
        assert receipt.current_generation == 1
        assert receipt.event_seq is not None
        assert applied == []
        assert value is None
        assert store.unresolved_intents(RUN) == []
        assert store._connection.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0] == 0
        events = store.events(RUN)
        assert events[-1].payload["kind"] == "late_response_dropped"
        assert events[-1].payload["generation"] == 0
        delivered, result = harness.deliver_and_apply(RUN, 1, lambda: "applied")
        assert delivered.status is DeliveryStatus.DELIVERED
        assert result == "applied"
    finally:
        store.close()


def test_cancellation_generation_drops_even_current_old_responses(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        store.start_run(RunRecord(run_id=RUN))
        harness = CancellationRaceHarness(store)
        harness.register(RUN)
        prediction = predictor(MockScenarioKind.VALID_ACTION).predict(OBS)
        assert prediction.proposal is not None
        cancelled = harness.cancel(RUN, reason="take_over")
        assert cancelled.cancelled is True
        assert cancelled.generation == 1
        cancelled_run = store.get_run(RUN)
        assert cancelled_run is not None
        assert cancelled_run.terminal_status == "cancelled"
        with pytest.raises(RuntimeError, match="cancelled"):
            harness.advance(RUN)
        with pytest.raises(RunTerminalError):
            store.record_dispatch_intent(
                make_intent(
                    prediction.proposal,
                    intent_id="intent_after_cancel",
                    dispatch_id="dispatch_after_cancel",
                )
            )
        applied: list[str] = []
        for generation in (0, 1):
            receipt, result = harness.deliver_and_apply(
                RUN, generation, lambda: applied.append("must not run")
            )
            assert receipt.status is DeliveryStatus.DROPPED_CANCELLED
            assert result is None
        assert applied == []
        assert len(harness.dropped_receipts) == 2
        assert store.unresolved_intents(RUN) == []
        assert [event.timestamp_monotonic_ms for event in store.events(RUN)] == sorted(
            event.timestamp_monotonic_ms for event in store.events(RUN)
        )
    finally:
        store.close()


def test_unknown_run_delivery_is_explicitly_dropped() -> None:
    harness = CancellationRaceHarness()
    receipt = harness.deliver("run_unknown", 0, reason="no such run")
    assert receipt.status is DeliveryStatus.DROPPED_UNKNOWN_RUN
    assert receipt.current_generation == -1
    assert receipt.event_seq is None


def test_minimal_crash_and_cancel_cleanup_leaves_no_transient_files(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        store.start_run(
            RunRecord(run_id=RUN, recording_depth=RecordingDepth.MINIMAL)
        )
        prediction = predictor(MockScenarioKind.DELAYED_RESPONSE).predict(OBS)
        assert prediction.proposal is not None
        store.stage_transient_frame(
            run_id=RUN, step_id=prediction.proposal.step_id, data=b"frame" * 100
        )
        harness = CancellationRaceHarness(store)
        harness.register(RUN)
        harness.cancel(RUN, reason="crash_cleanup")
        assert store.transient_frames(run_id=RUN) == ()
        report = harness.cleanup()
        assert report.transient_frames_discarded == 0
        assert not list(tmp_path.rglob("*.tmp-*"))
        assert not list(tmp_path.rglob("*.png"))
        assert list(store.blob_store.iter_shas()) == []
        # A late response cannot create evidence after cancellation.
        harness.deliver(RUN, 0)
        assert store.unresolved_intents(RUN) == []
    finally:
        store.close()


def test_minimal_frame_cleanup_never_writes_a_blob(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        store.start_run(RunRecord(run_id=RUN, recording_depth=RecordingDepth.MINIMAL))
        store.stage_transient_frame(run_id=RUN, step_id="step_1", data=b"pixels")
        assert list(store.blob_store.iter_shas()) == []
        artifact = store.record_artifact(
            run_id=RUN,
            step_id="step_1",
            content=None,
            media_type="application/json",
            sensitivity=ArtifactSensitivity.METADATA_ONLY,
            metadata={"summary": "frame discarded"},
        )
        assert artifact.has_content is False
        assert list(store.blob_store.iter_shas()) == []
    finally:
        store.close()
