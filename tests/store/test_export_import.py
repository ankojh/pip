"""Redacted manifest export and strict non-executing import tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ConfigSnapshot,
    EventType,
)
from pip_core.store import (
    ArtifactSensitivity,
    EvidenceStore,
    ManifestValidation,
    ManifestValidationError,
    RunRecord,
)
from pip_core.testing import FakeClock, make_intent, make_outcome, make_proposal


def prepare_exportable_run(store: EvidenceStore) -> dict[str, Any]:
    store.start_run(
        RunRecord(
            run_id="run_export",
            goal_id="goal_1",
            goal_summary="private goal text",
            mode="step",
            metadata={"note": "visible", "token": "secret-token"},
        )
    )
    snapshot = ConfigSnapshot(
        snapshot_id="snap_1",
        catalog_version="1.0.0",
        profile_id=AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str", field_hint="profile"
        ),
        created_at_monotonic_ms=1_000,
        requested_values={"prompt.system": "system secret", "perception.scale": 2.0},
        effective_values={"prompt.system": "system secret", "perception.scale": 2.0},
    )
    store.record_config_snapshot("run_export", snapshot)
    proposal = make_proposal(run_id="run_export")
    store.record_dispatch_intent(make_intent(proposal))
    store.record_outcome(make_outcome(proposal))
    store.record_artifact(
        run_id="run_export",
        step_id=proposal.step_id,
        content=b"super-secret-pixels",
        media_type="image/png",
        sensitivity=ArtifactSensitivity.REDACTED,
    )
    store.append_event(
        "run_export",
        EventType.ERROR,
        {"text": "event-secret", "note": "visible"},
        step_id=proposal.step_id,
    )
    store.finish_run("run_export", reason="private stop reason")
    return store.export_manifest("run_export")


def test_export_is_redacted_and_never_contains_blob_bytes_or_paths(
    store: EvidenceStore,
) -> None:
    manifest = prepare_exportable_run(store)
    serialized = json.dumps(manifest)
    assert manifest["run"]["goal_summary"] is None
    assert manifest["run"]["goal_summary_redacted"] is True
    assert manifest["run"]["terminal_reason"] is None
    assert manifest["run"]["terminal_reason_redacted"] is True
    assert manifest["run"]["metadata"]["token"] == {
        "absent_reason": "redacted_by_policy",
        "type_hint": "redacted",
        "field_hint": None,
    }
    assert "private goal text" not in serialized
    assert "super-secret-pixels" not in serialized
    assert "event-secret" not in serialized
    assert "secret-token" not in serialized
    assert "private stop reason" not in serialized
    assert "artifact://" not in serialized
    assert ".blobs" not in serialized
    assert "storage_uri" not in serialized
    assert manifest["redaction"]["includes_blob_bytes"] is False
    assert manifest["redaction"]["includes_private_paths"] is False
    assert manifest["redaction"]["redacted_field_count"] > 0
    prompt_values = manifest["config_snapshots"][0]["effective_values"]
    assert prompt_values["prompt.system"]["absent_reason"] == "redacted_by_policy"
    assert prompt_values["perception.scale"] == 2.0


def test_exported_manifest_passes_its_own_validation(store: EvidenceStore) -> None:
    manifest = prepare_exportable_run(store)
    validation = store.validate_manifest(manifest)
    assert isinstance(validation, ManifestValidation)
    assert validation.valid is True
    assert validation.errors == ()
    assert validation.executable_content_detected is False


def test_safe_import_stores_inert_metadata_only(store: EvidenceStore) -> None:
    manifest = prepare_exportable_run(store)
    original_events = store.events("run_export")
    report = store.import_manifest(manifest)
    assert report.hooks_executed == 0
    assert report.code_executed is False
    assert report.permissions_granted == 0
    assert report.imported_events == len(original_events)
    assert report.imported_steps == 1
    assert report.imported_artifact_metadata == 1
    assert report.skipped_unresolved_intents == 0
    imported = store.get_run(report.run_id)
    assert imported is not None
    assert imported.terminal_status == "imported"
    imported_events = store.events(report.run_id)
    assert [event.seq for event in imported_events] == [
        event.seq for event in original_events
    ]
    assert [event.event_type for event in imported_events] == [
        event.event_type for event in original_events
    ]
    imported_artifacts = store.artifacts_for_run(report.run_id)
    assert len(imported_artifacts) == 1
    assert imported_artifacts[0].has_content is False
    assert store.artifact_bytes(imported_artifacts[0].artifact_id) is None
    assert store.unresolved_intents(report.run_id) == []


def test_import_rejects_executable_or_permission_content(store: EvidenceStore) -> None:
    manifest = prepare_exportable_run(store)
    bad = copy.deepcopy(manifest)
    bad["hooks"] = [{"hook_id": "hook.evil", "code": "import os"}]
    validation = store.validate_manifest(bad)
    assert validation.valid is False
    assert validation.executable_content_detected is True
    with pytest.raises(ManifestValidationError):
        store.import_manifest(bad)

    bad_payload = copy.deepcopy(manifest)
    bad_payload["events"][0]["payload"] = {"shell_command": "rm -rf /"}
    validation = store.validate_manifest(bad_payload)
    assert validation.valid is False
    assert validation.executable_content_detected is True
    with pytest.raises(ManifestValidationError):
        store.import_manifest(bad_payload)

    bad_permissions = copy.deepcopy(manifest)
    bad_permissions["run"]["permissions"] = ["screen_recording"]
    with pytest.raises(ManifestValidationError):
        store.import_manifest(bad_permissions)


def test_import_rejects_private_paths_and_broken_ordering(store: EvidenceStore) -> None:
    manifest = prepare_exportable_run(store)
    bad_path = copy.deepcopy(manifest)
    bad_path["artifacts"][0]["storage_uri"] = "artifact://secret"
    validation = store.validate_manifest(bad_path)
    assert validation.valid is False
    assert any("private blob paths" in error for error in validation.errors)

    bad_order = copy.deepcopy(manifest)
    bad_order["events"] = list(reversed(bad_order["events"]))
    validation = store.validate_manifest(bad_order)
    assert validation.valid is False
    assert any("append-only order" in error for error in validation.errors)

    bad_type = copy.deepcopy(manifest)
    bad_type["events"][0]["event_type"] = "run_shell_command"
    validation = store.validate_manifest(bad_type)
    assert validation.valid is False


def test_import_rejects_an_unknown_top_level_key(store: EvidenceStore) -> None:
    manifest = prepare_exportable_run(store)
    bad = copy.deepcopy(manifest)
    bad["exec"] = "print('not allowed')"
    validation = store.validate_manifest(bad)
    assert validation.valid is False
    assert validation.executable_content_detected is True


def test_import_does_not_reuse_artifact_ids_across_runs(
    tmp_path: Path, clock: FakeClock
) -> None:
    first = EvidenceStore(tmp_path / "one.sqlite3", clock=clock)
    try:
        manifest = prepare_exportable_run(first)
    finally:
        first.close()
    second = EvidenceStore(tmp_path / "two.sqlite3", clock=clock)
    try:
        report = second.import_manifest(manifest)
        imported = second.artifacts_for_run(report.run_id)
        assert len(imported) == 1
        assert imported[0].artifact_id.startswith("imp_")
        assert imported[0].artifact_id != manifest["artifacts"][0]["artifact_id"]
    finally:
        second.close()
