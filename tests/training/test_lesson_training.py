"""Executable M5·4 Training-family SFT lesson tests (M8·1)."""

from __future__ import annotations

import json

import pytest

from pip_eval.experiments.io import (
    export_experiment_manifest,
    import_experiment_manifest,
    validate_experiment_manifest,
)
from pip_workbenches.compare import (
    LessonExecution,
    LessonExecutionError,
    LessonFamily,
    LessonPlugin,
    LessonRegistrationError,
    LessonRunContext,
    LessonSpecError,
    assert_no_unsafe_text,
    get_lesson,
    list_lessons,
    register_lesson,
    reset_shared_registry_for_tests,
)
from pip_workbenches.training import (
    TRAINING_LESSON_ADAPTER_ID,
    TRAINING_LESSON_ID,
    TRAINING_SAFE_ADAPTER_IDS,
    build_training_lesson,
    export_training_lesson_bundle,
    register_training_lesson,
)


def test_training_lesson_spec_complete_versioned_and_redacted() -> None:
    lesson = build_training_lesson()
    spec = lesson.spec
    assert isinstance(lesson, LessonPlugin)
    assert spec.lesson_id == TRAINING_LESSON_ID
    assert spec.family is LessonFamily.TRAINING
    assert spec.schema_version == "1.0"
    assert spec.version == "1.0"
    assert spec.title
    assert spec.predeclared_prediction
    assert spec.frozen_example.input_sha256
    assert spec.frozen_example.baseline_hash
    assert spec.frozen_example.model_identity is not None
    assert spec.frozen_example.model_identity.evidence_class.value == (
        "deterministic_reference_transformer"
    )
    fresh = spec.fresh_input_transfer.fresh_example
    assert fresh.example_id != spec.frozen_example.example_id
    assert fresh.input_sha256 != spec.frozen_example.input_sha256
    assert spec.intervention_arm.role.value == "variant"
    assert spec.noop_control_arm.role.value == "no_op_control"
    assert spec.matched_unrelated_control_arm.role.value == "matched_control"
    assert spec.intervention_arm.parameters["target_response"] == "W"
    assert spec.noop_control_arm.parameters["learning_rate"] == 0.0
    assert spec.matched_unrelated_control_arm.parameters["target_response"] == "Z"
    assert spec.named_equation.expression
    assert spec.named_equation.axes
    assert spec.named_equation.units
    assert spec.restoration_check.description
    assert spec.learner_prediction.capture_fields
    limits_text = " ".join(spec.limits).lower()
    assert "reference transformer" in limits_text
    assert "not a pretrained" in limits_text
    assert "qlora" in limits_text
    assert "quantized-backward" in limits_text or "quantized backward" in limits_text
    exported = spec.redacted_export()
    assert exported["spec_sha256"] == spec.spec_sha256
    assert exported["redaction"]["includes_raw_secrets"] is False
    assert_no_unsafe_text(exported)
    capture = spec.capture_prediction(
        "One masked SFT LoRA update supervising W should lower the C-W margin.",
        fields={
            "expected_direction": "baseline_higher",
            "expected_margin_sign": "negative",
        },
    )
    assert capture.fields["expected_direction"] == "baseline_higher"
    with pytest.raises(LessonSpecError, match="one of"):
        spec.capture_prediction(
            "Bad choice",
            fields={
                "expected_direction": "sideways",
                "expected_margin_sign": "negative",
            },
        )


def test_training_lesson_registers_through_public_m5_4_registry() -> None:
    reset_shared_registry_for_tests()
    try:
        plugin = build_training_lesson()
        assert register_lesson(plugin) is plugin
        specs = list_lessons(family=LessonFamily.TRAINING)
        assert [spec.lesson_id for spec in specs] == [TRAINING_LESSON_ID]
        assert list_lessons(family="training")[0].family is LessonFamily.TRAINING
        assert isinstance(get_lesson(TRAINING_LESSON_ID), LessonPlugin)
        with pytest.raises(LessonRegistrationError, match="already registered"):
            register_lesson(build_training_lesson())
        assert register_training_lesson().spec.lesson_id == TRAINING_LESSON_ID
    finally:
        reset_shared_registry_for_tests()
        register_training_lesson()
        assert TRAINING_LESSON_ID in {
            spec.lesson_id for spec in list_lessons(family=LessonFamily.TRAINING)
        }


@pytest.fixture(scope="session")
def training_lesson_execution() -> LessonExecution:
    lesson = build_training_lesson()
    return lesson.run(LessonRunContext(seeds=(0, 1), bootstrap_resamples=5))


def test_registered_training_lesson_runs_restores_and_transfers(
    training_lesson_execution: LessonExecution,
) -> None:
    execution = training_lesson_execution
    assert execution.lesson_id == TRAINING_LESSON_ID
    assert execution.family is LessonFamily.TRAINING
    assert execution.evidence_class == "deterministic_reference_transformer"
    assert execution.compare_run is not None
    assert execution.compare_run.result.verdict.value == "regressed"
    assert execution.compare_run.result.finalist_arm_id == "baseline"
    assert execution.summary is not None
    arms = {arm.arm_id: arm for arm in execution.summary.arms}
    assert arms["baseline"].primary_metric_value == 1.0
    assert arms["noop"].primary_metric_value == 1.0
    assert arms["matched_control"].primary_metric_value == 1.0
    assert arms["intervention"].primary_metric_value == 0.0
    assert arms["intervention"].denominator_label == "0/2"
    comparison = next(
        item
        for item in execution.summary.comparisons
        if item.variant_arm_id == "intervention"
    )
    assert comparison.direction.value == "regressed"
    assert comparison.mean_delta == pytest.approx(-1.0)

    assert execution.restoration_passed is True
    assert "M5·3 no-op parity passed=True" in execution.restoration_detail
    assert "base weights digest preserved=True" in execution.restoration_detail
    assert "base immutable hash verified=True" in execution.restoration_detail
    assert "lr=0 control weights unchanged=True" in execution.restoration_detail
    assert "restored base forward parity=True" in execution.restoration_detail
    assert execution.fresh_transfer.effect_replicated is True
    assert execution.fresh_transfer.transfer_manifest_hash is not None
    evidence = execution.lesson_evidence
    assert float(evidence["baseline_margin"]) > 0.0
    assert float(evidence["intervention_margin"]) < 0.0
    assert float(evidence["matched_control_margin"]) > 0.0
    assert evidence["noop_margin"] == evidence["baseline_margin"]
    assert evidence["no_op_parity_passed"] is True
    assert evidence["noop_weights_unchanged"] is True
    assert evidence["clone_discard_restoration_passed"] is True
    assert evidence["fresh_transfer_replicated"] is True
    assert evidence["fresh_matched_control_proceeded"] is True
    assert evidence["intervention_weights_sha256"] != evidence["base_weights_sha256"]
    assert evidence["matched_control_weights_sha256"] != evidence["base_weights_sha256"]
    assert "disabled" in str(evidence["qlora_gate"])
    assert execution.null_result_observed is False
    assert execution.null_result_is_valid is True
    assert execution.conclusion.null_result_is_valid is True
    assert execution.conclusion.trial_ids == execution.compare_run.trial_ids
    assert execution.conclusion.experiment_manifest_hash == (
        execution.compare_run.manifest_sha256
    )

    limit_text = " ".join(execution.limits).lower()
    assert "reference transformer" in limit_text
    assert "synthetic file-dialog worlds" in limit_text
    assert "qlora" in limit_text

    manifest = export_experiment_manifest(execution.compare_run.result)
    imported = import_experiment_manifest(
        manifest, allowed_adapter_ids=TRAINING_SAFE_ADAPTER_IDS
    )
    assert imported.declaration_hash == execution.compare_run.declaration_hash
    validation = validate_experiment_manifest(
        manifest, allowed_adapter_ids=TRAINING_SAFE_ADAPTER_IDS
    )
    assert validation.valid is True
    assert validation.errors == ()
    armed_ids = {arm.adapter_id for arm in imported.arms}
    assert armed_ids == {TRAINING_LESSON_ADAPTER_ID}

    bundle = export_training_lesson_bundle(execution)
    assert bundle["bundle_kind"] == "pip.compare.lesson.bundle"
    assert bundle["lesson"]["lesson_id"] == TRAINING_LESSON_ID
    assert bundle["lesson"]["execution"]["restoration_passed"] is True
    assert bundle["redaction"]["includes_raw_secrets"] is False
    assert bundle["redaction"]["includes_private_paths"] is False
    encoded = json.dumps(bundle, sort_keys=True)
    assert TRAINING_LESSON_ADAPTER_ID in encoded
    assert_no_unsafe_text(bundle)


def test_training_lesson_rejects_invalid_run_context() -> None:
    lesson = build_training_lesson()
    with pytest.raises(LessonExecutionError):
        lesson.run(LessonRunContext(seeds=(), bootstrap_resamples=5))
    with pytest.raises(LessonExecutionError):
        lesson.run(LessonRunContext(seeds=(0, 0), bootstrap_resamples=5))
    with pytest.raises(LessonExecutionError):
        lesson.run(LessonRunContext(seeds=(0,), bootstrap_resamples=0))
