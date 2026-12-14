"""Recording-depth enforcement, Minimal in-memory frames and Deep truncation."""

from __future__ import annotations

from pathlib import Path

import pytest

from pip_core.schemas import AbsentReason, EventType, OutcomeVerdict, is_absent
from pip_core.store import (
    ArtifactSensitivity,
    ArtifactState,
    EvidenceStore,
    RecordingDepth,
    RecordingDepthViolation,
    RunRecord,
)
from pip_core.testing import (
    FakeClock,
    make_intent,
    make_outcome,
    make_proposal,
    make_type_text_proposal,
)


def run_with_depth(store: EvidenceStore, depth: RecordingDepth) -> RunRecord:
    return store.start_run(RunRecord(run_id=f"run_{depth.value}", recording_depth=depth))


def test_minimal_rejects_raw_and_masked_artifacts(store: EvidenceStore) -> None:
    run_with_depth(store, RecordingDepth.MINIMAL)
    with pytest.raises(RecordingDepthViolation):
        store.record_artifact(
            run_id="run_minimal",
            content=b"raw pixels",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.RAW,
        )
    with pytest.raises(RecordingDepthViolation):
        store.record_artifact(
            run_id="run_minimal",
            content=b"masked pixels",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.MASKED,
        )
    artifact = store.record_artifact(
        run_id="run_minimal",
        content=b'{"summary":"redacted"}',
        media_type="application/json",
        sensitivity=ArtifactSensitivity.REDACTED,
    )
    assert artifact.state is ArtifactState.PRESENT
    metadata_only = store.record_artifact(
        run_id="run_minimal",
        content=None,
        media_type="application/json",
        sensitivity=ArtifactSensitivity.METADATA_ONLY,
        metadata={"summary": "no pixels retained"},
    )
    assert metadata_only.has_content is False
    assert metadata_only.missing_reason is AbsentReason.NOT_EXPOSED
    with pytest.raises(RecordingDepthViolation):
        store.record_artifact(
            run_id="run_minimal",
            content=b"must not persist",
            media_type="application/json",
            sensitivity=ArtifactSensitivity.METADATA_ONLY,
        )


def test_minimal_transient_buffer_is_bounded_and_clears_after_verification(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(
        tmp_path / "evidence.sqlite3", clock=clock, transient_capacity_bytes=1_024
    )
    try:
        store.start_run(RunRecord(run_id="run_test", recording_depth=RecordingDepth.MINIMAL))
        proposal = make_proposal()
        store.stage_transient_frame(
            run_id="run_test", step_id=proposal.step_id, data=b"a" * 600
        )
        store.stage_transient_frame(
            run_id="run_test", step_id=proposal.step_id, data=b"b" * 600
        )
        assert store.transient_bytes(run_id="run_test") <= 1_024
        assert store.dropped_transient_frames >= 1
        store.record_dispatch_intent(make_intent(proposal))
        store.record_outcome(make_outcome(proposal))
        assert store.transient_frames(run_id="run_test") == ()
        assert store.transient_bytes(run_id="run_test") == 0
        assert list(store.blob_store.iter_shas()) == []
        assert not list(tmp_path.rglob("*.tmp-*"))
        assert not list(tmp_path.rglob("*.png"))
    finally:
        store.close()


def test_minimal_cancel_and_crash_cleanup_leave_zero_raw_frame_files(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        store.start_run(RunRecord(run_id="run_cancel", recording_depth=RecordingDepth.MINIMAL))
        store.stage_transient_frame(
            run_id="run_cancel", step_id="step_1", data=b"frame" * 10
        )
        store.cancel_run("run_cancel", reason="take_over")
        assert store.transient_frames(run_id="run_cancel") == ()
        report = store.cleanup_interrupted_commits()
        assert report.transient_frames_discarded == 0
        assert report.temp_files_removed == 0
        assert report.orphan_blobs_removed == ()
        assert not list(tmp_path.rglob("*.tmp-*"))
        assert not list(tmp_path.rglob("*.png"))
        assert list(store.blob_store.iter_shas()) == []
    finally:
        store.close()


def test_minimal_redacts_sensitive_event_and_intent_text(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test", recording_depth=RecordingDepth.MINIMAL))
    event = store.append_event(
        "run_test",
        EventType.ERROR,
        {"text": "hunter2", "note": "visible", "nested": {"password": "swordfish"}},
    )
    assert event.payload["text"] == {
        "absent_reason": "redacted_by_policy",
        "type_hint": "redacted",
        "field_hint": None,
    }
    assert event.payload["note"] == "visible"
    assert event.payload["_redaction"]["redacted_fields"] == 2
    raw_db = store._connection.execute(
        "SELECT payload_json FROM events WHERE run_id = 'run_test'"
    ).fetchone()[0]
    assert "hunter2" not in raw_db
    assert "swordfish" not in raw_db

    proposal = make_type_text_proposal(text="type-this-secret")
    store.record_dispatch_intent(
        make_intent(proposal, intent_id="intent_text", dispatch_id="dispatch_text")
    )
    stored = store.get_intent_for_step("run_test", proposal.step_id)
    assert stored is not None
    assert stored.redacted is True
    assert stored.intent is None
    assert stored.absent_reason is AbsentReason.REDACTED_BY_POLICY
    raw_intent = store._connection.execute(
        "SELECT intent_json FROM dispatch_intents WHERE intent_id = 'intent_text'"
    ).fetchone()[0]
    assert "type-this-secret" not in raw_intent


def test_minimal_outcome_detail_is_redacted_but_inspect_keeps_it(
    tmp_path: Path, clock: FakeClock
) -> None:
    minimal = EvidenceStore(tmp_path / "minimal.sqlite3", clock=clock)
    try:
        minimal.start_run(
            RunRecord(run_id="run_min", recording_depth=RecordingDepth.MINIMAL)
        )
        proposal = make_proposal(run_id="run_min")
        minimal.record_dispatch_intent(make_intent(proposal, dispatch_id="dispatch_1"))
        minimal.record_outcome(
            make_outcome(proposal, dispatch_id="dispatch_1", detail="secret-detail")
        )
        outcome = minimal.get_outcome_for_step("run_min", proposal.step_id)
        assert outcome is not None
        assert is_absent(outcome.verifier_evidence[0].detail)
    finally:
        minimal.close()

    inspect = EvidenceStore(tmp_path / "inspect.sqlite3", clock=clock)
    try:
        inspect.start_run(
            RunRecord(run_id="run_ins", recording_depth=RecordingDepth.INSPECT)
        )
        proposal = make_proposal(run_id="run_ins")
        inspect.record_dispatch_intent(make_intent(proposal, dispatch_id="dispatch_1"))
        inspect.record_outcome(
            make_outcome(proposal, dispatch_id="dispatch_1", detail="retained-detail")
        )
        outcome = inspect.get_outcome_for_step("run_ins", proposal.step_id)
        assert outcome is not None
        assert outcome.verifier_evidence[0].detail == "retained-detail"
    finally:
        inspect.close()


def test_inspect_allows_masked_captures_but_not_raw(store: EvidenceStore) -> None:
    run_with_depth(store, RecordingDepth.INSPECT)
    masked = store.record_artifact(
        run_id="run_inspect",
        content=b"masked-bytes",
        media_type="image/png",
        sensitivity=ArtifactSensitivity.MASKED,
    )
    assert masked.state is ArtifactState.PRESENT
    with pytest.raises(RecordingDepthViolation):
        store.record_artifact(
            run_id="run_inspect",
            content=b"raw-bytes",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.RAW,
        )


def test_deep_truncates_tensors_with_explicit_markers(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(
        tmp_path / "deep.sqlite3", clock=clock, deep_byte_cap_bytes=64
    )
    try:
        store.start_run(RunRecord(run_id="run_deep", recording_depth=RecordingDepth.DEEP))
        payload = bytes(range(100))
        artifact = store.record_tensor(
            run_id="run_deep",
            step_id="step_deep",
            tensor=payload,
            artifact_id="art_tensor",
        )
        assert artifact.truncated is True
        assert artifact.original_bytes == 100
        assert artifact.retained_bytes == 64
        assert artifact.size_bytes == 64
        assert artifact.metadata["kind"] == "tensor"
        assert store.artifact_bytes("art_tensor") == payload[:64]
        logprobs = store.record_logprobs(
            run_id="run_deep",
            step_id="step_deep",
            logprobs=b"logprob" * 20,
            artifact_id="art_logprobs",
        )
        assert logprobs.truncated is True
        assert logprobs.original_bytes == 140
        assert logprobs.retained_bytes == 64
    finally:
        store.close()


def test_deep_requires_deep_depth_for_tensors(store: EvidenceStore) -> None:
    run_with_depth(store, RecordingDepth.INSPECT)
    with pytest.raises(RecordingDepthViolation):
        store.record_tensor(run_id="run_inspect", step_id="step", tensor=b"123")
    with pytest.raises(RecordingDepthViolation):
        store.record_logprobs(run_id="run_inspect", step_id="step", logprobs=b"123")


def test_transient_frames_require_minimal_depth(store: EvidenceStore) -> None:
    run_with_depth(store, RecordingDepth.INSPECT)
    with pytest.raises(RecordingDepthViolation):
        store.stage_transient_frame(run_id="run_inspect", step_id="step", data=b"x")


def test_minimal_outcome_with_unknown_verdict_still_clears_frames(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test", recording_depth=RecordingDepth.MINIMAL))
    proposal = make_proposal()
    store.stage_transient_frame(run_id="run_test", step_id=proposal.step_id, data=b"x")
    store.record_dispatch_intent(make_intent(proposal))
    store.record_outcome(
        make_outcome(proposal, verdict=OutcomeVerdict.UNKNOWN, unresolved=True)
    )
    assert store.transient_bytes(run_id="run_test") == 0
