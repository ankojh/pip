"""Artifact ownership, derivation, deletion and honest full-content purge tests."""

from __future__ import annotations

from pathlib import Path

from pip_core.schemas import AbsentReason
from pip_core.store import (
    ArtifactSensitivity,
    ArtifactState,
    EvidenceStore,
    ExperimentRecord,
    OwnerRelation,
    RecordingDepth,
    RunRecord,
)
from pip_core.testing import FakeClock


def make_run(store: EvidenceStore, run_id: str, *, depth: RecordingDepth) -> None:
    store.start_run(RunRecord(run_id=run_id, recording_depth=depth, mode="step"))


def test_two_runs_share_one_blob_and_deleting_one_keeps_it(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        make_run(store, "run_a", depth=RecordingDepth.INSPECT)
        make_run(store, "run_b", depth=RecordingDepth.INSPECT)
        first = store.record_artifact(
            run_id="run_a",
            content=b"identical pixels",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.MASKED,
            artifact_id="art_a",
        )
        second = store.record_artifact(
            run_id="run_b",
            content=b"identical pixels",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.MASKED,
            artifact_id="art_b",
        )
        assert first.sha256 == second.sha256
        assert len(list(store.blob_store.iter_shas())) == 1

        report = store.delete_run("run_a")
        assert report.deleted_artifact_ids == ("art_a",)
        assert report.removed_blob_shas == ()
        assert first.sha256 in report.retained_blob_shas
        assert store.get_artifact("art_a") is None
        assert store.artifact_bytes("art_b") == b"identical pixels"
        assert store.blob_store.has(first.sha256) is True

        report = store.delete_run("run_b")
        assert report.removed_blob_shas == (first.sha256,)
        assert store.blob_store.has(first.sha256) is False
        assert store.get_artifact("art_b") is None
    finally:
        store.close()


def test_co_owned_artifact_survives_until_its_last_owner_is_deleted(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        make_run(store, "run_a", depth=RecordingDepth.INSPECT)
        make_run(store, "run_b", depth=RecordingDepth.INSPECT)
        artifact = store.record_artifact(
            run_id="run_a",
            content=b"shared mask",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.MASKED,
            artifact_id="art_shared",
        )
        store.add_artifact_owner("art_shared", "run_b")
        assert store.get_artifact("art_shared") is not None
        owners = store.owners_for_artifact("art_shared")
        assert {owner.owner_id for owner in owners} == {"run_a", "run_b"}

        report = store.delete_run("run_a")
        assert report.retained_artifact_ids == ("art_shared",)
        retained = store.get_artifact("art_shared")
        assert retained is not None
        assert retained.owner_run_ids == ("run_b",)
        assert store.artifact_bytes("art_shared") == b"shared mask"

        report = store.delete_run("run_b")
        assert report.deleted_artifact_ids == ("art_shared",)
        assert store.blob_store.has(artifact.sha256) is False
    finally:
        store.close()


def test_run_deletion_removes_thumbnails_and_unreachable_blobs(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        make_run(store, "run_a", depth=RecordingDepth.INSPECT)
        full = store.record_artifact(
            run_id="run_a",
            step_id="step_1",
            content=b"full frame",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.MASKED,
        )
        thumb = store.record_artifact(
            run_id="run_a",
            step_id="step_1",
            content=b"thumbnail",
            media_type="image/thumbnail",
            sensitivity=ArtifactSensitivity.REDACTED,
        )
        assert len(list(store.blob_store.iter_shas())) == 2
        report = store.delete_run("run_a")
        assert {full.artifact_id, thumb.artifact_id} <= set(report.deleted_artifact_ids)
        assert list(store.blob_store.iter_shas()) == []
        assert store.get_run("run_a") is None
    finally:
        store.close()


def test_derived_artifact_purge_preview_lists_retained_descendants(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        make_run(store, "run_source", depth=RecordingDepth.INSPECT)
        make_run(store, "run_derived", depth=RecordingDepth.INSPECT)
        source = store.record_artifact(
            run_id="run_source",
            step_id="step_1",
            content=b"source pixels with a secret",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.MASKED,
            artifact_id="art_source",
        )
        derived = store.record_artifact(
            run_id="run_derived",
            step_id="step_2",
            content=b"cropped pixels",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.MASKED,
            artifact_id="art_derived",
            derived_from_artifact_id="art_source",
        )
        owners = store.owners_for_artifact("art_derived")
        assert any(owner.relation is OwnerRelation.DERIVED_FROM for owner in owners)
        assert all(
            owner.derived_from_artifact_id == "art_source"
            for owner in owners
            if owner.relation is OwnerRelation.DERIVED_FROM
        )

        preview = store.preview_content_purge(source.sha256)
        assert preview.artifact_ids == ("art_source",)
        assert preview.content_erasure_complete_if_executed is False
        assert [item.artifact_id for item in preview.retained_descendants] == [
            "art_derived"
        ]
        assert preview.retained_descendants[0].derivation_chain == (
            "art_source",
            "art_derived",
        )

        result = store.execute_content_purge(source.sha256)
        assert result.blob_removed is True
        assert result.content_erasure_complete is False
        assert result.retained_descendants == preview.retained_descendants
        assert store.artifact_bytes("art_source") is None
        assert store.artifact_ref("art_source").missing_reason == "pruned"
        assert store.artifact_bytes("art_derived") == b"cropped pixels"
        retained_derived = store.get_artifact("art_derived")
        assert retained_derived is not None
        assert retained_derived.state is ArtifactState.PRESENT

        final = store.execute_content_purge(derived.sha256)
        assert final.content_erasure_complete is True
        assert store.artifact_bytes("art_derived") is None
        assert store.artifact_ref("art_derived").missing_reason == "pruned"
    finally:
        store.close()


def test_purge_preview_without_descendants_claims_complete_erasure(
    store: EvidenceStore,
) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    artifact = store.record_artifact(
        run_id="run_test",
        content=b"standalone",
        media_type="image/png",
        sensitivity=ArtifactSensitivity.REDACTED,
    )
    preview = store.preview_content_purge(artifact.sha256)
    assert preview.content_erasure_complete_if_executed is True
    assert preview.retained_descendants == ()
    result = store.execute_content_purge(artifact.sha256)
    assert result.content_erasure_complete is True
    assert result.blob_removed is True


def test_full_content_purge_covers_every_run_sharing_the_same_blob(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        make_run(store, "run_a", depth=RecordingDepth.INSPECT)
        make_run(store, "run_b", depth=RecordingDepth.INSPECT)
        first = store.record_artifact(
            run_id="run_a",
            content=b"shared secret pixels",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.MASKED,
            artifact_id="art_shared_a",
        )
        second = store.record_artifact(
            run_id="run_b",
            content=b"shared secret pixels",
            media_type="image/png",
            sensitivity=ArtifactSensitivity.MASKED,
            artifact_id="art_shared_b",
        )
        assert first.sha256 == second.sha256
        preview = store.preview_content_purge(first.sha256)
        assert preview.artifact_ids == ("art_shared_a", "art_shared_b")
        assert preview.owner_run_ids == ("run_a", "run_b")
        result = store.execute_content_purge(first.sha256)
        assert result.content_erasure_complete is True
        assert result.blob_removed is True
        assert store.artifact_bytes("art_shared_a") is None
        assert store.artifact_bytes("art_shared_b") is None
        assert store.artifact_ref("art_shared_a").missing_reason == "pruned"
        assert store.artifact_ref("art_shared_b").missing_reason == "pruned"
    finally:
        store.close()


def test_missing_blob_is_reconciled_to_an_explicit_missing_artifact(
    store: EvidenceStore,
) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    artifact = store.record_artifact(
        run_id="run_test",
        content=b"will vanish",
        media_type="image/png",
        sensitivity=ArtifactSensitivity.REDACTED,
    )
    store.blob_store.delete(artifact.sha256)
    missing = store.reconcile_blobs()
    assert missing == (artifact.artifact_id,)
    resolved = store.get_artifact(artifact.artifact_id)
    assert resolved is not None and resolved.state is ArtifactState.MISSING
    assert store.artifact_bytes(artifact.artifact_id) is None
    ref = store.artifact_ref(artifact.artifact_id)
    assert ref.missing_reason == "missing_artifact"
    assert store.resolve_artifact(artifact.artifact_id).absent_reason is (
        AbsentReason.MISSING_ARTIFACT
    )


def test_metadata_only_artifact_is_not_exposed(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_test"))
    artifact = store.record_artifact(
        run_id="run_test",
        content=None,
        media_type="application/json",
        sensitivity=ArtifactSensitivity.METADATA_ONLY,
        metadata={"summary": "frame withheld"},
    )
    assert artifact.has_content is False
    ref = store.artifact_ref(artifact.artifact_id)
    assert ref.missing_reason == "not_exposed"
    assert store.artifact_bytes(artifact.artifact_id) is None
    assert store.resolve_artifact(artifact.artifact_id).absent_reason is (
        AbsentReason.NOT_EXPOSED
    )


def test_orphan_blob_after_interrupted_metadata_commit_is_removed(
    tmp_path: Path, clock: FakeClock
) -> None:
    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        make_run(store, "run_a", depth=RecordingDepth.INSPECT)
        orphan = store.blob_store.put_bytes(b"metadata commit never happened")
        assert store.blob_store.has(orphan.sha256) is True
        report = store.cleanup_interrupted_commits()
        assert report.orphan_blobs_removed == (orphan.sha256,)
        assert store.blob_store.has(orphan.sha256) is False
    finally:
        store.close()


def test_delete_run_cascades_intents_outcomes_and_events(
    tmp_path: Path, clock: FakeClock
) -> None:
    from pip_core.schemas import EventType

    store = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        make_run(store, "run_a", depth=RecordingDepth.INSPECT)
        store.record_experiment(
            ExperimentRecord(
                experiment_id="exp_1", run_id="run_a", status="planned", manifest={}
            )
        )
        store.append_event("run_a", EventType.OBSERVATION_CAPTURED)
        report = store.delete_run("run_a")
        assert report.deleted_events == 2
        assert report.deleted_experiments == 1
        assert store.list_experiments("run_a") == []
        assert store.get_run("run_a") is None
        assert store.list_runs() == []
    finally:
        store.close()
