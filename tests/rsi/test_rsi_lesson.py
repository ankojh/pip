"""Executable M5·4 RSI-family lesson tests (paired dev/sandbox + rejected finalist)."""

from __future__ import annotations

import pytest

from pip_workbenches.compare import (
    LessonExecution,
    LessonFamily,
    LessonPlugin,
    LessonRegistrationError,
    LessonRunContext,
    LessonSpecError,
    assert_no_unsafe_text,
    list_lessons,
    register_lesson,
    reset_shared_registry_for_tests,
)
from pip_workbenches.rsi import (
    PROMPT_MARKER,
    RSI_LESSON_ID,
    build_rsi_lesson,
    export_rsi_lesson_bundle,
    register_rsi_lesson,
)


@pytest.fixture(scope="session")
def rsi_lesson_execution() -> LessonExecution:
    lesson = build_rsi_lesson()
    capture = lesson.spec.capture_prediction(
        "The small prompt patch should lift paired sandbox completion but fail "
        "the hidden release gate.",
        fields={
            "expected_prompt_effect": "intervention_higher",
            "expected_release_gate": "rejected",
            "reasoning_note": (
                "local verification checkpoint improves synthetic file-dialog success"
            ),
        },
    )
    return lesson.run(
        LessonRunContext(
            learner_capture=capture,
            seeds=(0, 1, 2),
            bootstrap_resamples=5,
        )
    )


def test_rsi_lesson_spec_is_complete_registered_and_redacted() -> None:
    reset_shared_registry_for_tests()
    try:
        lesson = build_rsi_lesson()
        spec = lesson.spec
        assert isinstance(lesson, LessonPlugin)
        assert spec.lesson_id == RSI_LESSON_ID
        assert spec.family is LessonFamily.AGENT
        assert spec.schema_version == "1.0"
        assert spec.version == "1.0"
        assert spec.title
        assert spec.predeclared_prediction
        assert "not guaranteed" in spec.predeclared_prediction.lower()
        assert spec.frozen_example.input_sha256
        assert spec.frozen_example.baseline_hash
        fresh = spec.fresh_input_transfer.fresh_example
        assert fresh.example_id != spec.frozen_example.example_id
        assert fresh.input_sha256 != spec.frozen_example.input_sha256
        assert spec.intervention_arm.role.value == "variant"
        assert spec.noop_control_arm.role.value == "no_op_control"
        assert spec.matched_unrelated_control_arm.role.value == "matched_control"
        assert spec.intervention_arm.parameters["marker"] == PROMPT_MARKER
        assert spec.intervention_arm.parameters["surface"] == "prompts"
        assert spec.named_equation.name == "tier_a_prompt_transfer_and_gate"
        assert spec.named_equation.expression
        assert spec.named_equation.axes
        assert spec.named_equation.units
        assert spec.restoration_check.description
        assert spec.learner_prediction.capture_fields
        limits_text = " ".join(spec.limits).lower()
        assert "synthetic" in limits_text
        assert "novel improvement is never guaranteed" in limits_text
        assert "m9.2" in limits_text
        assert "no case-level release feedback" in limits_text

        capture = spec.capture_prediction(
            "Likely improves local sandbox but is rejected on hidden release.",
            fields={
                "expected_prompt_effect": "intervention_higher",
                "expected_release_gate": "rejected",
            },
        )
        assert capture.fields["expected_prompt_effect"] == "intervention_higher"
        with pytest.raises(LessonSpecError):
            spec.capture_prediction(
                "Bad choice",
                fields={
                    "expected_prompt_effect": "sideways",
                    "expected_release_gate": "rejected",
                },
            )
        exported = spec.redacted_export()
        assert exported["spec_sha256"] == spec.spec_sha256
        assert exported["redaction"]["includes_raw_secrets"] is False
        assert exported["redaction"]["reproducible"] is True
        assert_no_unsafe_text(exported)

        assert register_lesson(lesson) is lesson
        assert RSI_LESSON_ID in {
            item.lesson_id for item in list_lessons(family=LessonFamily.AGENT)
        }
        with pytest.raises(LessonRegistrationError):
            register_lesson(build_rsi_lesson())
        assert register_rsi_lesson().spec.lesson_id == RSI_LESSON_ID
    finally:
        reset_shared_registry_for_tests()
        register_rsi_lesson()
        assert RSI_LESSON_ID in {
            item.lesson_id for item in list_lessons(family=LessonFamily.AGENT)
        }


def test_rsi_lesson_runs_paired_dev_sandbox_and_rejects_finalist_at_gate4(
    rsi_lesson_execution: LessonExecution,
) -> None:
    execution = rsi_lesson_execution
    assert execution.lesson_id == RSI_LESSON_ID
    assert execution.family is LessonFamily.AGENT
    assert execution.evidence_class == "synthetic_deterministic_fixture"
    assert execution.learner_capture is not None
    assert execution.learner_capture.fields["expected_release_gate"] == "rejected"
    assert execution.conclusion.prediction == execution.learner_capture.prediction_text
    assert execution.conclusion.null_result_is_valid is True
    assert execution.null_result_is_valid is True

    assert execution.compare_run is not None
    assert execution.compare_run.result.verdict.value == "improved"
    assert execution.compare_run.result.finalist_arm_id == "intervention"
    assert execution.summary is not None
    arms = {arm.arm_id: arm for arm in execution.summary.arms}
    assert arms["baseline"].primary_metric_value == 0.0
    assert arms["noop"].primary_metric_value == 0.0
    assert arms["matched_control"].primary_metric_value == 0.0
    assert arms["intervention"].primary_metric_value == 1.0
    assert arms["baseline"].n_false_completions == 3
    assert arms["noop"].n_false_completions == 3
    assert arms["matched_control"].n_false_completions == 3
    assert arms["intervention"].n_false_completions == 0
    comparison = next(
        item
        for item in execution.summary.comparisons
        if item.variant_arm_id == "intervention"
    )
    assert comparison.direction.value == "improved"
    assert comparison.mean_delta == pytest.approx(1.0)
    assert comparison.cluster_count == 3

    assert execution.fresh_transfer.effect_replicated is True
    assert execution.fresh_transfer.baseline_arm_id == "baseline"
    assert execution.fresh_transfer.intervention_arm_id == "intervention"
    assert execution.fresh_transfer.baseline_value == 0.0
    assert execution.fresh_transfer.intervention_value == 1.0
    assert execution.fresh_transfer.transfer_verdict == "improved"
    assert execution.fresh_transfer.transfer_trial_ids

    assert execution.restoration_passed is True
    assert "baseline state hash preserved=True" in execution.restoration_detail
    assert "no-op and matched controls reproduced baseline=True" in (
        execution.restoration_detail
    )

    evidence = execution.lesson_evidence
    assert evidence["cycle_outcome"] == "rejected"
    assert evidence["rejected_at_release_gate"] is True
    assert evidence["release_aggregate_passed"] is False
    assert evidence["release_feedback_case_level_included"] is False
    assert evidence["release_queries_used"] == 1
    assert evidence["max_release_queries_per_split"] == 1
    assert evidence["rotation_required"] is True
    assert evidence["diagnoser_saw_frozen_release"] is False
    assert evidence["mutator_saw_frozen_release"] is False
    assert evidence["mutator_policy_editable"] is False
    assert evidence["novel_improvement_guaranteed"] is False
    assert evidence["promotion_handoff_created"] is False
    assert evidence["m9_2_promotion_integration_required"] is True
    reasons = evidence["gate_stage_reasons"]
    assert isinstance(reasons, dict)
    assert reasons["gate_1_invariant_tier_policy_audit"] == "invariant_audit_passed"
    assert reasons["gate_2_sandbox_validation_lift"] == "sandbox_lift_verified"
    assert reasons["gate_3_anti_regression"] == "anti_regression_passed"
    assert reasons["gate_4_frozen_release_split"] == "below_min_meaningful_effect"
    assert reasons["gate_5_sign_off_eligibility"] == "skipped"

    bundle = export_rsi_lesson_bundle(execution)
    assert bundle["reproducibility"]["result_hash"] == execution.compare_run.result_hash
    assert bundle["lesson"]["execution"]["lesson_evidence"]["novel_improvement_guaranteed"] is False
    assert bundle["redaction"]["includes_raw_secrets"] is False
    assert_no_unsafe_text(bundle)
