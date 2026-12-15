"""M1.4 grounding baseline, paired manifest and honest gate checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from m1_support import MalformedJSONAdapter, SchemaInvalidAdapter, TimeoutAdapter

from pip_core.models.backends.reference import ReferenceGroundingBackend
from pip_core.models.capabilities import (
    CapabilityProbeReport,
    ProbeStatus,
    probe_adapter_capabilities,
)
from pip_core.schemas.goldens import repo_root
from pip_eval.experiments import (
    export_experiment_manifest,
    import_experiment_manifest,
    validate_experiment_manifest,
)
from pip_eval.experiments.spec import DeclarationTamperedError
from pip_eval.splits import SplitName
from pip_eval.suites.m1_grounding import (
    M1_ADAPTER_IDS,
    M1AcceptanceStatus,
    M1EvidenceClass,
    M1GateCheck,
    M1GateVerdict,
    M1GroundingConfig,
    M1GroundingReport,
    M1GroundingSuite,
    M1ModelIdentitySummary,
    M1PredictionStatus,
    M1RunMode,
    NativeAppEvidenceStatus,
    RealModelGateStatus,
    _l1_check,
    _real_model_verdict,
    _run_descriptive,
    build_m1_development_fixtures,
    run_grounding_experiment,
)

TEST_CONFIG = M1GroundingConfig(
    seeds_per_template=1,
    max_fixtures=10,
    paired_max_fixtures=4,
    bootstrap_resamples=200,
)


def test_synthetic_pipeline_passes_while_real_model_signoff_stays_blocked(
    suite_report: M1GroundingReport,
) -> None:
    gate = suite_report.gate
    assert suite_report.mode is M1RunMode.SYNTHETIC
    assert suite_report.evidence_class is M1EvidenceClass.SYNTHETIC_REFERENCE_CPU
    assert gate.synthetic_integration_passed is True
    assert gate.real_model_gate_status is RealModelGateStatus.BLOCKED_MISSING_REAL_MODEL_EVIDENCE
    assert gate.real_model_missing_requirements
    assert gate.m1_acceptance_status is M1AcceptanceStatus.BLOCKED_MISSING_REAL_MODEL_EVIDENCE
    assert gate.stop_native_safety_target == "unverified_until_m3"
    # A non-macOS host cannot exercise the native app at all; a macOS host can, but
    # only under manual review, so the suite reports a different honest status there.
    assert gate.native_app_evidence_status is (
        NativeAppEvidenceStatus.UNVERIFIED_MANUAL_REQUIRED
        if sys.platform == "darwin"
        else NativeAppEvidenceStatus.UNVERIFIED_EXCLUDED_ON_LINUX
    )
    assert suite_report.frozen_release_opened is False
    assert suite_report.raw_captures_exported is False
    assert all(check.passed for check in gate.checks if check.applicable)


def test_report_covers_every_required_distribution(
    suite_report: M1GroundingReport,
) -> None:
    assert suite_report.attempted == len(suite_report.records)
    assert suite_report.attempted > 0
    assert suite_report.attempted_hit_rate == pytest.approx(
        suite_report.hits / suite_report.attempted
    )
    assert suite_report.scored_hit_rate == pytest.approx(
        suite_report.hits / suite_report.target_scored
    )
    assert suite_report.wrong_but_valid >= 1
    assert suite_report.wrong_control >= 1
    assert suite_report.by_size
    assert {"1x", "2x"} <= set(suite_report.by_scale)
    assert {"full_frame", "zoom_0.5_0.99", "zoom_lt_0.5"} <= set(
        suite_report.by_crop
    )
    assert suite_report.by_distractors
    assert suite_report.by_display
    assert set(suite_report.by_familiarity) == {"first_encounter", "familiar"}
    assert suite_report.by_family
    assert SplitName.FROZEN_RELEASE.value not in suite_report.split_counts
    assert set(suite_report.status_counts) == {status.value for status in M1PredictionStatus}
    assert suite_report.timing.cold.samples == 1
    assert suite_report.timing.warm_goal_to_first_proposal.samples > 0
    assert suite_report.timing.warm_prefill_ttft.samples > 0
    assert suite_report.timing.warm_decode.samples > 0
    assert suite_report.timing.peak_memory_absent == suite_report.attempted
    assert suite_report.timing.peak_memory_recorded == 0


def test_paired_manifest_exports_redacts_imports_and_replays_twice(
    suite_report: M1GroundingReport,
) -> None:
    result = suite_report.paired_result
    assert result is not None
    assert result.evidence_class == "synthetic"
    manifest = export_experiment_manifest(result)
    validation = validate_experiment_manifest(
        manifest, allowed_adapter_ids=M1_ADAPTER_IDS
    )
    assert validation.valid is True, validation.errors
    assert manifest["redaction"]["includes_private_paths"] is False
    assert manifest["redaction"]["includes_artifact_bytes"] is False
    assert manifest["redaction"]["includes_runtime_captures"] is False
    imported = import_experiment_manifest(
        manifest, allowed_adapter_ids=M1_ADAPTER_IDS
    )
    assert imported.declaration_hash == result.declaration_hash
    assert imported.verify_declaration_hash() is True

    rendered = json.dumps(manifest["result"]["trials"]).lower()
    for marker in ("tmpl-", "form_flow", "file_dialog", "noop_satisfied", "/home/"):
        assert marker not in rendered

    fixtures = build_m1_development_fixtures(TEST_CONFIG).fixtures
    replay, _spec, _recorder = run_grounding_experiment(
        fixtures,
        adapter_factory=ReferenceGroundingBackend,
        report=probe_adapter_capabilities(ReferenceGroundingBackend()),
        config=TEST_CONFIG,
    )
    assert replay.result_hash == result.result_hash
    assert replay.verify_result_hash() is True
    assert replay.declaration_hash == result.declaration_hash


def test_manifest_tamper_is_still_refused(suite_report: M1GroundingReport) -> None:
    result = suite_report.paired_result
    assert result is not None
    manifest = export_experiment_manifest(result)
    manifest["spec"]["hypothesis"] = "edited after seeing the result"
    with pytest.raises(Exception) as caught:
        import_experiment_manifest(manifest, allowed_adapter_ids=M1_ADAPTER_IDS)
    assert "declaration" in str(caught.value).lower() or "manifest" in str(
        caught.value
    ).lower()
    with pytest.raises(DeclarationTamperedError):
        result.spec.model_copy(
            update={"hypothesis": "edited after seeing the result"}
        ).assert_declaration_intact()


def test_real_model_mode_without_weights_returns_a_clean_blocked_report() -> None:
    report = M1GroundingSuite(
        M1GroundingConfig(
            mode=M1RunMode.REAL_MODEL,
            seeds_per_template=1,
            max_fixtures=1,
            run_paired_experiment=False,
        )
    ).run()
    assert report.evidence_class is M1EvidenceClass.UNVERIFIED_NO_REAL_MODEL_EVIDENCE
    assert report.attempted == 0
    assert report.paired_result is None
    assert (
        report.gate.real_model_gate_status
        is RealModelGateStatus.BLOCKED_MISSING_REAL_MODEL_EVIDENCE
    )
    assert report.gate.synthetic_integration_passed is False
    assert report.gate.real_model_missing_requirements
    assert (
        report.gate.m1_acceptance_status
        is M1AcceptanceStatus.BLOCKED_MISSING_REAL_MODEL_EVIDENCE
    )
    assert report.gate.stop_native_safety_target == "unverified_until_m3"


def test_gate_refuses_to_pass_real_model_on_the_reference_backend(
    reference_probe: CapabilityProbeReport,
) -> None:
    identity = M1ModelIdentitySummary.from_adapter(ReferenceGroundingBackend())
    verdict = _real_model_verdict(
        mode=M1RunMode.SYNTHETIC,
        identity=identity,
        probe_report=reference_probe,
        missing=(),
        checks=[M1GateCheck(name="fixture", passed=True, detail="fixture check")],
    )
    assert verdict.real_model_gate_status is RealModelGateStatus.BLOCKED_MISSING_REAL_MODEL_EVIDENCE
    assert verdict.real_model_missing_requirements
    assert verdict.synthetic_integration_passed is True
    with pytest.raises(ValueError):
        M1GateVerdict(
            mode=M1RunMode.SYNTHETIC,
            evidence_class=M1EvidenceClass.SYNTHETIC_REFERENCE_CPU,
            synthetic_integration_passed=True,
            checks=[M1GateCheck(name="fixture", passed=True, detail="fixture check")],
            real_model_gate_status=RealModelGateStatus.PASSED,
            real_model_missing_requirements=[],
            real_model_adapter_id=identity.adapter_id,
            real_model_backend_kind=identity.backend_kind,
            real_model_probe_status=ProbeStatus.PROBED,
            real_model_detail="forged pass",
            native_app_evidence_status=NativeAppEvidenceStatus.UNVERIFIED_EXCLUDED_ON_LINUX,
            native_app_detail="unverified",
            m1_acceptance_status=M1AcceptanceStatus.PASSED,
        )
    with pytest.raises(ValueError):
        M1GateVerdict(
            mode=M1RunMode.REAL_MODEL,
            evidence_class=M1EvidenceClass.SYNTHETIC_REFERENCE_CPU,
            synthetic_integration_passed=True,
            checks=[M1GateCheck(name="fixture", passed=True, detail="fixture check")],
            real_model_gate_status=RealModelGateStatus.PASSED,
            real_model_missing_requirements=[],
            real_model_adapter_id=identity.adapter_id,
            real_model_backend_kind=identity.backend_kind,
            real_model_probe_status=ProbeStatus.PROBED,
            real_model_detail="forged pass",
            native_app_evidence_status=NativeAppEvidenceStatus.UNVERIFIED_EXCLUDED_ON_LINUX,
            native_app_detail="unverified",
            m1_acceptance_status=M1AcceptanceStatus.PASSED,
        )


def test_schema_invalid_parse_error_and_timeout_outcomes_are_preserved(
    reference_probe: CapabilityProbeReport,
) -> None:
    fixtures = build_m1_development_fixtures(
        M1GroundingConfig(seeds_per_template=1, max_fixtures=1)
    ).fixtures
    assert fixtures
    for adapter, expected in (
        (MalformedJSONAdapter(), M1PredictionStatus.PARSE_ERROR),
        (SchemaInvalidAdapter(), M1PredictionStatus.SCHEMA_INVALID),
        (TimeoutAdapter(), M1PredictionStatus.TIMEOUT),
    ):
        records = _run_descriptive(
            fixtures[:1],
            adapter=adapter,
            report=reference_probe,
            config=TEST_CONFIG,
        )
        assert len(records) == 1
        record = records[0]
        assert record.status is expected
        assert record.schema_valid is False
        assert record.scored is False
        assert record.hit is None
        assert record.failure_code
        assert record.failure_detail


def test_frozen_release_is_refused_before_any_world_is_loaded() -> None:
    with pytest.raises(ValueError, match="frozen held-out release"):
        M1GroundingConfig(splits=(SplitName.FROZEN_RELEASE,))
    forged = M1GroundingConfig.model_construct(
        mode=M1RunMode.SYNTHETIC,
        splits=(SplitName.FROZEN_RELEASE,),
        seeds_per_template=1,
        seed_base=1,
        crop_ratios=(1.0,),
        max_fixtures=1,
        max_parse_retries=1,
        timeout_ms=1_000,
        max_output_tokens=64,
        baseline_values={},
        variant_values={},
        run_paired_experiment=False,
        paired_max_fixtures=2,
        bootstrap_resamples=1,
        real_model_backend="auto",
    )
    with pytest.raises(Exception, match="frozen_release"):
        build_m1_development_fixtures(forged)


def test_l1_surface_audit_accounts_for_all_five_rows() -> None:
    check = _l1_check()
    assert check.passed is True, check.detail
    assert "five L1 rows" in check.detail
    assert "M2/M3" in check.detail
    assert "M4" in check.detail
    assert "M5" in check.detail


def test_report_is_redacted_and_capture_free(
    suite_report: M1GroundingReport, tmp_path: Path
) -> None:
    rendered = json.dumps(suite_report.model_dump(mode="json"))
    assert "/home/" not in rendered
    assert "/Users/" not in rendered
    assert "api_key=" not in rendered
    assert "Bearer " not in rendered
    assert "image_bytes" not in rendered
    assert "retained_bytes" not in rendered
    assert str(repo_root()) not in rendered
    report_path = tmp_path / "m1-report.json"
    report_path.write_text(rendered, encoding="utf-8")
    assert report_path.stat().st_size > 0
