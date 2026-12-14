"""Ordered event/replay reader and deterministic fixture contract tests."""

from __future__ import annotations

import json
from pathlib import Path

from pip_core.replay import EventReader, ReplayReader, replay_fixture_json
from pip_core.schemas import AbsentReason, EventType, OutcomeVerdict
from pip_core.store import (
    ArtifactSensitivity,
    EvidenceStore,
    RecordingDepth,
    RunRecord,
    RunStatus,
    StepState,
)
from pip_core.testing import (
    HASH_A,
    FakeClock,
    make_intent,
    make_outcome,
    make_proposal,
    make_type_text_proposal,
)

GOLDEN = Path(__file__).parent / "goldens" / "replay_fixture.json"


def build_golden_run(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_golden", goal_id="goal_1", mode="step"))
    proposal = make_proposal(
        run_id="run_golden",
        step_id="step_golden",
        observation_id="obs_golden",
        observation_hash=HASH_A,
        generation=3,
    )
    store.append_event(
        "run_golden",
        EventType.OBSERVATION_CAPTURED,
        {
            "observation_id": "obs_golden",
            "observation_hash": HASH_A,
            "captured_at_monotonic_ms": 1_234,
        },
        step_id=proposal.step_id,
        generation=3,
    )
    store.record_dispatch_intent(
        make_intent(
            proposal,
            intent_id="intent_golden",
            dispatch_id="dispatch_golden",
            created_at_ms=1_000,
        )
    )
    store.record_outcome(
        make_outcome(
            proposal,
            outcome_id="outcome_golden",
            dispatch_id="dispatch_golden",
        )
    )


def test_event_reader_returns_strict_order_across_restart(
    store: EvidenceStore, clock: FakeClock
) -> None:
    store.start_run(RunRecord(run_id="run_replay"))
    for event_type in (
        EventType.OBSERVATION_CAPTURED,
        EventType.PROPOSAL_CREATED,
        EventType.POLICY_DECIDED,
    ):
        store.append_event("run_replay", event_type)
    store.close()
    reopened = EvidenceStore(store.db_path, clock=clock)
    try:
        reader = EventReader(reopened)
        assert [event.seq for event in reader.events("run_replay")] == [0, 1, 2, 3]
        page = reader.event_page("run_replay", after_seq=1, limit=2)
        assert [event.seq for event in page] == [2, 3]
        assert [event.event_type for event in reader.iter_events("run_replay")] == [
            EventType.RUN_STARTED,
            EventType.OBSERVATION_CAPTURED,
            EventType.PROPOSAL_CREATED,
            EventType.POLICY_DECIDED,
        ]
    finally:
        reopened.close()


def test_step_summaries_and_intent_availability(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    unresolved = make_proposal(step_id="step_unresolved")
    store.record_dispatch_intent(make_intent(unresolved))
    finished = make_proposal(step_id="step_finished", observation_id="obs_2")
    store.record_dispatch_intent(
        make_intent(finished, intent_id="intent_002", dispatch_id="dispatch_002")
    )
    store.record_outcome(
        make_outcome(finished, dispatch_id="dispatch_002", outcome_id="outcome_002")
    )

    reader = ReplayReader(store)
    summaries = reader.step_summaries("run_test")
    assert [summary.step_id for summary in summaries] == ["step_unresolved", "step_finished"]
    assert summaries[0].unresolved is True
    assert summaries[0].intent_available is True
    assert summaries[0].outcome_available is False
    assert summaries[1].unresolved is False
    assert summaries[1].outcome_verdict is OutcomeVerdict.CONFIRMED
    assert summaries[1].state is StepState.OUTCOME_RECORDED
    assert reader.unresolved_intents("run_test")[0].intent_id == "intent_001"

    first = reader.intent_availability("run_test", "step_unresolved")
    assert first.intent is not None
    assert first.unresolved is True
    assert first.absent_reason is AbsentReason.NOT_EXPOSED
    second = reader.intent_availability("run_test", "step_finished")
    assert second.outcome is not None
    assert second.absent_reason is None
    missing = reader.intent_availability("run_test", "step_absent")
    assert missing.intent is None
    assert missing.absent_reason is AbsentReason.NOT_APPLICABLE


def test_redacted_intent_is_surfaced_without_inventing_a_proposal(
    store: EvidenceStore,
) -> None:
    store.start_run(RunRecord(run_id="run_min", recording_depth=RecordingDepth.MINIMAL))
    proposal = make_type_text_proposal(text="secret text", run_id="run_min")
    store.record_dispatch_intent(
        make_intent(proposal, intent_id="intent_text", dispatch_id="dispatch_text")
    )
    reader = ReplayReader(store)
    availability = reader.intent_availability("run_min", proposal.step_id)
    assert availability.intent is None
    assert availability.redacted is True
    assert availability.unresolved is True
    assert availability.absent_reason is AbsentReason.REDACTED_BY_POLICY
    summary = reader.step_summaries("run_min")[0]
    assert summary.intent_redacted is True
    assert summary.unresolved is True


def test_replay_frames_return_explicit_absence_reasons(tmp_path: Path, clock: FakeClock) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        store.start_run(RunRecord(run_id="run_min"))
        minimal_proposal = make_proposal(run_id="run_min", step_id="step_min")
        store.ensure_step("run_min", minimal_proposal.step_id)
        store.append_event(
            "run_min",
            EventType.OBSERVATION_CAPTURED,
            {"observation_id": "obs_min", "observation_hash": HASH_A},
            step_id=minimal_proposal.step_id,
        )
        reader = EventReader(store)
        frame = reader.replay_frames("run_min")[0]
        assert frame.artifact is None
        assert frame.absent_reason is AbsentReason.PRUNED
        assert frame.observation_id == "obs_min"

        store.start_run(
            RunRecord(run_id="run_ins", recording_depth=RecordingDepth.INSPECT)
        )
        inspect_proposal = make_proposal(run_id="run_ins", step_id="step_ins")
        store.ensure_step("run_ins", inspect_proposal.step_id)
        retained = store.record_artifact(
            run_id="run_ins",
            step_id=inspect_proposal.step_id,
            content=b"masked-frame",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.MASKED,
            artifact_id="art_frame",
        )
        store.append_event(
            "run_ins",
            EventType.OBSERVATION_CAPTURED,
            {"observation_id": "obs_ins", "observation_hash": HASH_A},
            step_id=inspect_proposal.step_id,
        )
        retained_frame = reader.replay_frames("run_ins")[0]
        assert retained_frame.artifact is not None
        assert retained_frame.artifact.artifact_id == retained.artifact_id
        assert retained_frame.absent_reason is None

        no_artifact = make_proposal(
            run_id="run_ins", step_id="step_no_artifact", observation_id="obs_missing"
        )
        store.ensure_step("run_ins", no_artifact.step_id)
        store.append_event(
            "run_ins",
            EventType.OBSERVATION_CAPTURED,
            {"observation_id": "obs_missing", "observation_hash": HASH_A},
            step_id=no_artifact.step_id,
        )
        no_artifact_frame = reader.replay_frames("run_ins")[1]
        assert no_artifact_frame.absent_reason is AbsentReason.NOT_EXPOSED

        redacted = store.record_artifact(
            run_id="run_ins",
            step_id="step_redacted",
            content=None,
            media_type="image/png",
            sensitivity=ArtifactSensitivity.METADATA_ONLY,
            artifact_id="art_redacted",
            metadata={"absent_reason": "redacted_by_policy"},
        )
        store.ensure_step("run_ins", "step_redacted")
        store.append_event(
            "run_ins",
            EventType.OBSERVATION_CAPTURED,
            {"observation_id": "obs_redacted", "observation_hash": HASH_A},
            step_id="step_redacted",
        )
        redacted_frame = reader.replay_frames("run_ins")[2]
        assert redacted_frame.artifact is None
        assert redacted_frame.absent_reason is AbsentReason.REDACTED_BY_POLICY
        assert redacted.artifact_id == "art_redacted"

        store.execute_content_purge(retained.sha256)
        purged_frame = reader.replay_frames("run_ins")[0]
        assert purged_frame.absent_reason is AbsentReason.PRUNED

        missing = store.record_artifact(
            run_id="run_ins",
            step_id="step_missing",
            content=b"vanishing",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.MASKED,
            artifact_id="art_missing",
        )
        store.ensure_step("run_ins", "step_missing")
        store.append_event(
            "run_ins",
            EventType.OBSERVATION_CAPTURED,
            {"observation_id": "obs_missing_artifact", "observation_hash": HASH_A},
            step_id="step_missing",
        )
        store.blob_store.delete(missing.sha256)
        store.reconcile_blobs()
        missing_frame = reader.replay_frames("run_ins")[3]
        assert missing_frame.absent_reason is AbsentReason.MISSING_ARTIFACT
    finally:
        store.close()


def test_replay_fixture_matches_the_published_golden(
    store: EvidenceStore, clock: FakeClock
) -> None:
    build_golden_run(store)
    reader = ReplayReader(store)
    actual = json.loads(replay_fixture_json(reader, "run_golden"))
    assert GOLDEN.is_file(), (
        "missing replay fixture golden; run the generator documented in M0.3"
    )
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert actual == expected


def test_replay_fixture_is_stable_across_restart(
    store: EvidenceStore, clock: FakeClock
) -> None:
    build_golden_run(store)
    before = replay_fixture_json(ReplayReader(store), "run_golden")
    store.close()
    reopened = EvidenceStore(store.db_path, clock=clock)
    try:
        after = replay_fixture_json(ReplayReader(reopened), "run_golden")
        assert after == before
        fixture = ReplayReader(reopened).replay_fixture("run_golden")
        assert fixture["counts"] == {
            "steps": 1,
            "events": 4,
            "frames": 1,
            "frames_absent": 1,
            "unresolved_intents": 0,
        }
    finally:
        reopened.close()


def test_replay_fixture_marks_unresolved_intents(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    proposal = make_proposal()
    store.record_dispatch_intent(make_intent(proposal))
    fixture = ReplayReader(store).replay_fixture("run_test")
    assert fixture["counts"]["unresolved_intents"] == 1
    assert fixture["unresolved_intents"][0]["intent_id"] == "intent_001"
    assert fixture["steps"][0]["unresolved"] is True


def test_finished_run_status_is_visible_to_replay(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    store.finish_run("run_test", status=RunStatus.COMPLETED, reason="goal_met")
    run = ReplayReader(store).run("run_test")
    assert run.terminal_status == RunStatus.COMPLETED.value
    assert run.terminal_reason == "goal_met"
