"""Redacted reproducible export bundle: self-contained, deterministic, safe."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from compare_support import build_compare_spec

from pip_eval.experiments.io import (
    import_experiment_manifest,
    validate_experiment_manifest,
)
from pip_workbenches.compare import (
    SAFE_COMPARE_ADAPTER_IDS,
    CompareRunner,
    ConclusionRecord,
    ExportBundleError,
    RetainedDataCatalog,
    UnsafeExportError,
    assert_no_unsafe_text,
    export_bundle_sha256,
    export_compare_bundle,
    export_lesson_bundle,
    load_export_bundle,
    validate_export_bundle,
    write_export_bundle,
)
from pip_workbenches.compare.lesson_plugin import LessonExecution


def test_lesson_bundle_is_self_contained_reproducible_and_importable(
    context_lesson_execution: LessonExecution, tmp_path: Path
) -> None:
    execution = context_lesson_execution
    bundle = export_lesson_bundle(execution)
    assert validate_export_bundle(bundle) == ()
    assert bundle["bundle_kind"] == "pip.compare.lesson.bundle"
    assert bundle["bundle_version"] == "1.0"
    assert bundle["owned_by"] == "M5·4"
    assert bundle["bundle_sha256"] == export_bundle_sha256(bundle)
    assert export_lesson_bundle(execution) == bundle  # deterministic

    compare = bundle["compare"]
    spec = execution.compare_run.compare_spec
    assert compare["baseline_hash"] == spec.baseline_hash
    assert compare["input_hash"] == spec.experiment_spec.pins.input_hash
    assert compare["config_hash"] == spec.experiment_spec.pins.config_hash
    assert compare["requested_settings"] == spec.requested_settings
    assert compare["effective_settings"] == spec.effective_settings
    assert compare["frozen_inputs"] == [
        {
            "input_id": item.input_id,
            "kind": item.kind.value,
            "sha256": item.sha256,
            "label": item.label,
            "required": item.required,
        }
        for item in spec.frozen_inputs
    ]
    assert compare["retained_input_hashes"] == execution.compare_run.retained_input_hashes
    assert compare["stochastic"] is False
    assert compare["cross_model"] is False
    assert compare["determinism_limits"] == list(spec.determinism_limits)

    manifest = bundle["experiment_manifest"]
    validation = validate_experiment_manifest(
        manifest, allowed_adapter_ids=SAFE_COMPARE_ADAPTER_IDS
    )
    assert validation.valid is True, validation.errors
    imported_spec = import_experiment_manifest(
        manifest, allowed_adapter_ids=SAFE_COMPARE_ADAPTER_IDS
    )
    assert imported_spec.declaration_hash == execution.compare_run.declaration_hash
    assert manifest["result"]["result_hash"] == execution.compare_run.result_hash
    assert bundle["reproducibility"]["manifest_sha256"] == (
        execution.compare_run.manifest_sha256
    )
    assert bundle["reproducibility"]["trial_ids"] == list(
        execution.compare_run.trial_ids
    )
    assert bundle["reproducibility"]["lesson_spec_sha256"] == (
        execution.lesson_spec.spec_sha256
    )
    assert len(bundle["conclusions"]) == 1
    conclusion = bundle["conclusions"][0]
    assert conclusion["trial_ids"] == list(execution.compare_run.trial_ids)
    assert conclusion["experiment_manifest_hash"] == (
        execution.compare_run.manifest_sha256
    )
    assert conclusion["null_result_is_valid"] is True
    assert bundle["lesson"]["lesson_id"] == execution.lesson_id
    assert bundle["lesson"]["execution"]["restoration_passed"] is True
    assert bundle["redaction"]["includes_raw_secrets"] is False
    assert bundle["redaction"]["includes_private_paths"] is False
    assert bundle["redaction"]["includes_artifact_bytes"] is False
    assert bundle["redaction"]["includes_runtime_captures"] is False
    assert_no_unsafe_text(bundle)

    bundle_path = tmp_path / "bundle.json"
    json_path = write_export_bundle(bundle_path, bundle)
    loaded = load_export_bundle(bundle_path)
    assert loaded == bundle
    assert json.loads(json_path.read_text(encoding="utf-8")) == bundle


def test_bundle_redacts_secret_settings_conclusions_and_spec_descriptions(
    context_lesson_execution: LessonExecution,
) -> None:
    execution = context_lesson_execution
    compare_spec = build_compare_spec(
        compare_id="compare-secret-fixture",
        requested_settings={
            "api_key": "sk-live-secret-1234567890",
            "temperature": 0.0,
        },
        effective_settings={
            "api_key": "sk-live-secret-1234567890",
            "temperature": 0.0,
        },
    )
    run = CompareRunner().run(
        compare_spec,
        retained_data=RetainedDataCatalog.from_frozen_inputs(
            compare_spec.frozen_inputs
        ),
    )
    secret_conclusion = ConclusionRecord.create(
        conclusion_id="concl-secret-fixture",
        prediction=(
            "Leaked api_key=sk-live-secret-1234567890 and password=hunter2 "
            "by person@example.com"
        ),
        observed_effect="Observed token=raw-token-secret; bearer=alpha-beta",
        interpretation_limits=(
            "stochastic seed limit; cross-model limit does not reveal hidden internals",
            "secret leak fixed by redaction password=another-secret",
        ),
        follow_up_hypothesis="Retest without secret=abc12345; email second@example.com",
        trial_ids=run.trial_ids,
        experiment_manifest_hash=run.manifest_sha256,
        experiment_result_hash=run.result_hash,
        compare_id=compare_spec.compare_id,
    )
    dirty_spec = execution.lesson_spec.model_copy(
        update={
            "description": (
                "Leaked api_key=sk-live-secret-1234567890 password=hunter2 "
                "contact person@example.com path /home/private/data"
            )
        }
    )
    bundle = export_compare_bundle(
        compare_run=run,
        conclusion_records=(secret_conclusion,),
        lesson_spec=dirty_spec,
    )
    assert validate_export_bundle(bundle) == ()
    encoded = json.dumps(bundle, sort_keys=True)
    for raw in (
        "sk-live-secret-1234567890",
        "hunter2",
        "person@example.com",
        "raw-token-secret",
        "alpha-beta",
        "another-secret",
        "abc12345",
        "second@example.com",
        "/home/private/data",
    ):
        assert raw not in encoded, f"raw secret/PII leaked: {raw!r}"
    assert "<redacted>" in encoded
    assert bundle["redaction"]["redacted_field_count"] > 0
    # Ordinary requested/effective settings values are preserved unchanged.
    assert bundle["compare"]["requested_settings"]["temperature"] == 0.0
    assert bundle["compare"]["effective_settings"]["temperature"] == 0.0
    assert "api_key" in bundle["compare"]["requested_settings"]
    assert bundle["compare"]["requested_settings"]["api_key"] != (
        "sk-live-secret-1234567890"
    )


_REDACTION_AUDIT_INPUTS = [
    r"C:\Users\alice\notes.txt",
    "/Volumes/Backup/alice/secret.txt",
    "/Library/Keychains/login.keychain",
    "ghp_" + "a" * 36,
    "github_pat_" + "b" * 36,
    "xoxb-" + "c" * 24,
    "AKIAIOSFODNN7EXAMPLE",
    (
        "eyJhbGciOiJIUzI1NiJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    ),
    "alice@example.com",
    "/Users/alice/notes.txt",
]


@pytest.mark.parametrize("text", _REDACTION_AUDIT_INPUTS)
def test_compare_redaction_covers_paths_bare_secrets_and_pii(text: str) -> None:
    from pip_workbenches.compare.redaction import (
        find_unsafe_text,
        redact_text,
        sanitize_text,
    )

    assert find_unsafe_text(text)
    sanitized, count = sanitize_text(text)
    assert count >= 1
    assert sanitized == "<redacted>"
    assert redact_text(text) == "<redacted>"
    assert find_unsafe_text(sanitized) == []


def test_bundle_validation_fails_closed_on_tamper_or_missing_run(
    context_lesson_execution: LessonExecution,
) -> None:
    bundle = export_lesson_bundle(context_lesson_execution)
    tampered = copy.deepcopy(bundle)
    tampered["compare"]["baseline_hash"] = "0" * 64
    errors = validate_export_bundle(tampered)
    assert any("bundle_sha256" in error for error in errors)
    with pytest.raises(ExportBundleError):
        write_export_bundle("/tmp/pip-should-not-write.json", tampered)

    # Secret inserted after export is caught by the unsafe-text screen.
    unsafe = copy.deepcopy(bundle)
    unsafe["compare"]["hypothesis"] = "leaked api_key=sk-unsafe-1234567890"
    unsafe["bundle_sha256"] = export_bundle_sha256(unsafe)
    errors = validate_export_bundle(unsafe)
    assert any("unsafe text" in error for error in errors)

    with pytest.raises(ExportBundleError):
        export_compare_bundle()
    with pytest.raises(UnsafeExportError):
        assert_no_unsafe_text({"note": "password=raw-secret"})
    with pytest.raises(UnsafeExportError):
        assert_no_unsafe_text({"note": "mail person@example.com"})
