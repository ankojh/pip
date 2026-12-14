"""Executable Weights-family M5·4 lesson, registration, restoration and export tests."""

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
from pip_workbenches.weights import (
    WEIGHTS_LESSON_ADAPTER_ID,
    WEIGHTS_LESSON_ID,
    WEIGHTS_SAFE_ADAPTER_IDS,
    build_weights_lesson,
    export_weights_lesson_bundle,
    register_weights_lesson,
)


def test_weights_lesson_spec_is_complete_versioned_and_redacted() -> None:
    lesson = build_weights_lesson()
    spec = lesson.spec
    assert isinstance(lesson, LessonPlugin)
    assert spec.lesson_id == WEIGHTS_LESSON_ID
    assert spec.family is LessonFamily.WEIGHTS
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
    assert spec.intervention_arm.parameters["tensor"] == "lm_head.weight"
    assert spec.intervention_arm.parameters["column_token"] == ord("C")
    assert spec.matched_unrelated_control_arm.parameters["column_token"] == ord("A")
    assert spec.named_equation.expression
    assert spec.named_equation.axes
    assert spec.named_equation.units
    assert spec.restoration_check.description
    assert spec.learner_prediction.capture_fields

    limits_text = " ".join(spec.limits).lower()
    assert "alpha=0" in limits_text and "alpha=1" in limits_text
    assert "interpolation endpoint assumptions" in limits_text
    assert "not assumed for ties, dare or task-vector" in limits_text
    assert "reference transformer" in limits_text
    assert "not a pretrained" in limits_text
    assert "never evidence" in limits_text

    exported = spec.redacted_export()
    assert exported["spec_sha256"] == spec.spec_sha256
    assert exported["redaction"]["includes_raw_secrets"] is False
    assert exported["redaction"]["reproducible"] is True
    assert_no_unsafe_text(exported)

    capture = spec.capture_prediction(
        "Scaling the token-C lm_head column lowers the C-W margin below zero.",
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


def test_weights_lesson_registers_through_public_m5_4_registry() -> None:
    reset_shared_registry_for_tests()
    try:
        plugin = build_weights_lesson()
        assert register_lesson(plugin) is plugin
        specs = list_lessons(family=LessonFamily.WEIGHTS)
        assert [spec.lesson_id for spec in specs] == [WEIGHTS_LESSON_ID]
        assert list_lessons(family="weights")[0].family is LessonFamily.WEIGHTS
        assert isinstance(get_lesson(WEIGHTS_LESSON_ID), LessonPlugin)
        with pytest.raises(LessonRegistrationError, match="already registered"):
            register_lesson(build_weights_lesson())
        # Idempotent helper reuses an existing registration.
        assert register_weights_lesson().spec.lesson_id == WEIGHTS_LESSON_ID
    finally:
        reset_shared_registry_for_tests()
        register_weights_lesson()
        assert WEIGHTS_LESSON_ID in {
            spec.lesson_id for spec in list_lessons(family=LessonFamily.WEIGHTS)
        }


def test_registered_weights_lesson_runs_end_to_end_and_restores(
    weights_lesson_execution: LessonExecution,
) -> None:
    execution = weights_lesson_execution
    assert execution.lesson_id == WEIGHTS_LESSON_ID
    assert execution.family is LessonFamily.WEIGHTS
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
    assert "restored forward parity=True" in execution.restoration_detail
    assert "base immutable hash verified=True" in execution.restoration_detail
    assert execution.fresh_transfer.effect_replicated is True
    assert execution.fresh_transfer.transfer_manifest_hash is not None
    assert float(execution.lesson_evidence["baseline_margin"]) > 0.0
    assert float(execution.lesson_evidence["intervention_margin"]) < 0.0
    assert execution.lesson_evidence["matched_control_margin"] == (
        execution.lesson_evidence["baseline_margin"]
    )
    assert execution.lesson_evidence["no_op_parity_passed"] is True
    assert execution.lesson_evidence["noop_weights_unchanged"] is True
    assert execution.lesson_evidence["clone_discard_restoration_passed"] is True
    assert execution.lesson_evidence["fresh_transfer_replicated"] is True
    endpoint_note = str(execution.lesson_evidence["interpolation_endpoint_limit"])
    assert "alpha=0" in endpoint_note and "linear/SLERP" in endpoint_note
    assert "TIES" in endpoint_note and "DARE" in endpoint_note
    assert "do not inherit" in endpoint_note
    assert execution.null_result_observed is False
    assert execution.null_result_is_valid is True
    assert execution.conclusion.null_result_is_valid is True
    assert execution.conclusion.trial_ids == execution.compare_run.trial_ids
    assert execution.conclusion.experiment_manifest_hash == (
        execution.compare_run.manifest_sha256
    )

    limit_text = " ".join(execution.limits).lower()
    assert "interpolation endpoint assumptions" in limit_text
    assert "reference transformer" in limit_text
    assert "synthetic file-dialog worlds" in limit_text

    manifest = export_experiment_manifest(execution.compare_run.result)
    imported = import_experiment_manifest(
        manifest, allowed_adapter_ids=WEIGHTS_SAFE_ADAPTER_IDS
    )
    assert imported.declaration_hash == execution.compare_run.declaration_hash
    validation = validate_experiment_manifest(
        manifest, allowed_adapter_ids=WEIGHTS_SAFE_ADAPTER_IDS
    )
    assert validation.valid is True
    assert validation.errors == ()
    armed_ids = {arm.adapter_id for arm in imported.arms}
    assert armed_ids == {WEIGHTS_LESSON_ADAPTER_ID}

    bundle = export_weights_lesson_bundle(execution)
    assert bundle["bundle_kind"] == "pip.compare.lesson.bundle"
    assert bundle["lesson"]["lesson_id"] == WEIGHTS_LESSON_ID
    assert bundle["lesson"]["execution"]["restoration_passed"] is True
    assert bundle["redaction"]["includes_raw_secrets"] is False
    assert bundle["redaction"]["includes_private_paths"] is False
    encoded = json.dumps(bundle, sort_keys=True)
    assert WEIGHTS_LESSON_ADAPTER_ID in encoded
    assert_no_unsafe_text(bundle)


def test_lesson_rejects_invalid_run_context() -> None:
    lesson = build_weights_lesson()
    with pytest.raises(LessonExecutionError):
        lesson.run(LessonRunContext(seeds=(), bootstrap_resamples=5))
    with pytest.raises(LessonExecutionError):
        lesson.run(LessonRunContext(seeds=(0, 0), bootstrap_resamples=5))
    with pytest.raises(LessonExecutionError):
        lesson.run(LessonRunContext(seeds=(0,), bootstrap_resamples=0))
