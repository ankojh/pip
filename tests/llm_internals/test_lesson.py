"""Executable llm_internals family lesson tests (M7·1)."""

from __future__ import annotations

import pytest

from pip_eval.experiments.models import TrialOutcomeStatus
from pip_workbenches.compare import (
    LessonExecution,
    LessonFamily,
    LessonNotRegisteredError,
    LessonPlugin,
    LessonPluginSpec,
    LessonRegistrationError,
    LessonRunContext,
    LessonSpecError,
    MissingRetainedDataError,
    RetainedDataCatalog,
    assert_no_unsafe_text,
    list_lessons,
    register_lesson,
    reset_shared_registry_for_tests,
    run_lesson,
    shared_lesson_registry,
)
from pip_workbenches.llm_internals import (
    LLM_INTERNALS_ADAPTER_ID,
    LLM_INTERNALS_LESSON_ID,
    NO_EFFECT_LLM_INTERNALS_LESSON_ID,
    LLMInternalsLesson,
    build_llm_internals_lesson,
    build_no_effect_llm_internals_lesson,
    export_llm_internals_lesson_outcomes,
    register_llm_internals_lesson,
    register_llm_internals_lessons,
)
from pip_workbenches.llm_internals.lesson import (
    LLM_INTERNALS_DECISION_RULE,
)


@pytest.fixture(scope="module")
def active_execution() -> LessonExecution:
    register_llm_internals_lessons()
    return run_lesson(
        LLM_INTERNALS_LESSON_ID,
        LessonRunContext(seeds=(0, 1), bootstrap_resamples=5),
    )


@pytest.fixture(scope="module")
def null_execution() -> LessonExecution:
    register_llm_internals_lessons()
    return run_lesson(
        NO_EFFECT_LLM_INTERNALS_LESSON_ID,
        LessonRunContext(seeds=(0, 1), bootstrap_resamples=5),
    )


def test_lesson_specs_are_complete_versioned_and_register_via_m54() -> None:
    active = build_llm_internals_lesson()
    null = build_no_effect_llm_internals_lesson()
    assert isinstance(active, LLMInternalsLesson)
    assert isinstance(active, LessonPlugin)
    assert active.spec.family is LessonFamily.LLM_INTERNALS
    assert null.spec.family is LessonFamily.LLM_INTERNALS
    assert active.spec.lesson_id == LLM_INTERNALS_LESSON_ID
    assert null.spec.lesson_id == NO_EFFECT_LLM_INTERNALS_LESSON_ID
    for spec in (active.spec, null.spec):
        assert isinstance(spec, LessonPluginSpec)
        assert spec.schema_version == "1.0"
        assert spec.version == "1.0"
        assert spec.evidence_class == "deterministic_reference_transformer"
        assert spec.frozen_example.input_sha256
        assert spec.frozen_example.baseline_hash
        assert spec.frozen_example.model_identity is not None
        assert (
            spec.frozen_example.model_identity.evidence_class.value
            == "deterministic_reference_transformer"
        )
        fresh = spec.fresh_input_transfer.fresh_example
        assert fresh.example_id != spec.frozen_example.example_id
        assert fresh.input_sha256 != spec.frozen_example.input_sha256
        assert fresh.baseline_hash != spec.frozen_example.baseline_hash
        equation = spec.named_equation
        assert "logit[position, target] - logit[position, foil]" in equation.expression
        assert equation.axes
        assert equation.units
        assert spec.intervention_arm.role.value == "variant"
        assert spec.noop_control_arm.role.value == "no_op_control"
        assert spec.matched_unrelated_control_arm.role.value == "matched_control"
        assert len(
            {
                spec.intervention_arm.arm_id,
                spec.noop_control_arm.arm_id,
                spec.matched_unrelated_control_arm.arm_id,
            }
        ) == 3
        assert spec.restoration_check.description
        assert spec.fresh_input_transfer.description
        joined_limits = " ".join(spec.limits).lower()
        assert "causal interpretation limit" in joined_limits
        assert "does not prove" in joined_limits or "never reveals" in joined_limits
        assert "hidden internals" in joined_limits
        exported = spec.redacted_export()
        assert exported["spec_sha256"] == spec.spec_sha256
        assert exported["redaction"]["reproducible"] is True
        assert_no_unsafe_text(exported)

    # Typed learner prediction capture.
    capture = active.spec.capture_prediction(
        "The targeted layer-0 MLP output ablation should decrease the margin and flip A-over-B.",
        fields={
            "expected_margin_direction": "margin_decreases",
            "expected_decision_flip": True,
            "reasoning_note": "single-position zero ablation removes the block contribution",
        },
    )
    assert capture.fields["expected_decision_flip"] is True
    with pytest.raises(LessonSpecError):
        active.spec.capture_prediction(
            "bad",
            fields={
                "expected_margin_direction": "sideways",
                "expected_decision_flip": True,
            },
        )

    # Registration API through the public M5·4 registry.
    reset_shared_registry_for_tests()
    try:
        registry = shared_lesson_registry()
        assert active.spec.lesson_id not in registry
        registered = register_llm_internals_lesson(active)
        assert registered is active
        assert active.spec.lesson_id in registry
        with pytest.raises(LessonRegistrationError, match="already registered"):
            register_lesson(active)
        specs = register_llm_internals_lessons()
        assert {spec.lesson_id for spec in specs} == {
            LLM_INTERNALS_LESSON_ID,
            NO_EFFECT_LLM_INTERNALS_LESSON_ID,
        }
        family_list = list_lessons(family=LessonFamily.LLM_INTERNALS)
        assert {spec.lesson_id for spec in family_list} == {
            LLM_INTERNALS_LESSON_ID,
            NO_EFFECT_LLM_INTERNALS_LESSON_ID,
        }
        assert registry.get(LLM_INTERNALS_LESSON_ID).spec.family is LessonFamily.LLM_INTERNALS
        with pytest.raises(LessonNotRegisteredError):
            registry.get("llm_internals.missing-lesson")
    finally:
        # Restore both built-in and family lessons in the process-wide registry.
        reset_shared_registry_for_tests()
        register_llm_internals_lessons()


def test_active_lesson_measures_targeted_effect_controls_restoration_and_transfer(
    active_execution: LessonExecution,
) -> None:
    execution = active_execution
    assert execution.lesson_id == LLM_INTERNALS_LESSON_ID
    assert execution.family is LessonFamily.LLM_INTERNALS
    assert execution.evidence_class == "deterministic_reference_transformer"
    assert execution.compare_run is not None
    result = execution.compare_run.result
    assert result.verdict.value == "regressed"
    assert result.finalist_arm_id == "baseline"
    assert result.spec.primary_metric.metric_id == "verified_completion_rate"
    assert execution.compare_run.result.spec.pins.model_rev.startswith(
        "pip/reference-transformer-tiny-numpy@"
    )
    summary = execution.summary
    assert summary is not None
    arms = {arm.arm_id: arm for arm in summary.arms}
    assert arms["baseline"].primary_metric_value == 1.0
    assert arms["noop"].primary_metric_value == 1.0
    assert arms["matched_control"].primary_metric_value == 1.0
    assert arms["intervention"].primary_metric_value == 0.0
    intervention = next(
        item for item in summary.comparisons if item.variant_arm_id == "intervention"
    )
    assert intervention.direction.value == "regressed"
    assert intervention.mean_delta == pytest.approx(-1.0)
    matched = next(
        item for item in summary.comparisons if item.variant_arm_id == "matched_control"
    )
    assert matched.direction.value == "no_change"

    evidence = execution.lesson_evidence
    assert float(evidence["baseline_margin"]) > 0.0
    assert float(evidence["intervention_margin"]) < 0.0
    assert float(evidence["targeted_margin_delta"]) < 0.0
    assert float(evidence["noop_margin_delta"]) == pytest.approx(0.0, abs=1e-12)
    assert float(evidence["matched_control_margin"]) > 0.0
    assert float(evidence["fresh_baseline_margin"]) > 0.0
    assert float(evidence["fresh_intervention_margin"]) < 0.0
    assert evidence["no_op_parity_passed"] is True
    assert evidence["surgery_restoration_passed"] is True
    assert evidence["fresh_transfer_replicated"] is True
    assert evidence["null_result_observed"] is False
    assert evidence["null_result_is_valid"] is True
    assert evidence["target_neurons"] == []
    assert evidence["all_outcomes_exported"]

    assert execution.restoration_passed is True
    assert "M5·3 no-op parity passed=True" in execution.restoration_detail
    assert "weights digest preserved=True" in execution.restoration_detail
    assert "surgery reset parity passed=True" in execution.restoration_detail
    assert execution.fresh_transfer.effect_replicated is True
    assert execution.fresh_transfer.fresh_input_sha256 == (
        execution.lesson_spec.fresh_input_transfer.fresh_example.input_sha256
    )
    assert execution.fresh_transfer.transfer_result_hash is not None
    assert execution.fresh_transfer.transfer_manifest_hash is not None
    assert execution.fresh_transfer.transfer_trial_ids
    assert execution.conclusion.trial_ids == execution.compare_run.trial_ids
    assert execution.conclusion.experiment_manifest_hash == (
        execution.compare_run.manifest_sha256
    )
    assert execution.conclusion.experiment_result_hash == execution.compare_run.result_hash
    assert execution.null_result_observed is False
    assert execution.null_result_is_valid is True
    assert execution.conclusion.null_result_is_valid is True
    limits = " ".join(execution.limits).lower()
    assert "causal interpretation limit" in limits
    assert "local reference-transformer" in limits
    assert "hidden internals" in limits
    # All arm outcomes are preserved in the immutable M0·4 result, including NO_CHANGE.
    statuses = {
        attempt.status
        for trial in result.trials
        for arm in trial.arms
        for attempt in arm.attempts
    }
    assert TrialOutcomeStatus.NO_CHANGE in statuses
    assert result.spec.arms[0].adapter_id == LLM_INTERNALS_ADAPTER_ID
    assert any(
        arm_marker
        for arm_marker in result.spec.arms
        if arm_marker.parameters.get("arm_key") == "intervention"
    )
    assert LLM_INTERNALS_DECISION_RULE in result.spec.primary_metric.definition.lower() or (
        "margin is positive" in result.spec.primary_metric.definition
    )


def test_active_lesson_export_includes_all_outcomes_and_is_redacted(
    active_execution: LessonExecution,
) -> None:
    exported = export_llm_internals_lesson_outcomes(active_execution)
    assert exported["lesson_id"] == LLM_INTERNALS_LESSON_ID
    assert exported["family"] == "llm_internals"
    assert exported["null_result_observed"] is False
    assert exported["null_result_is_valid"] is True
    assert exported["restoration_passed"] is True
    assert exported["fresh_transfer"]["effect_replicated"] is True
    assert exported["compare_manifest"] is not None
    assert exported["conclusion"]["lesson_id"] == LLM_INTERNALS_LESSON_ID
    assert exported["lesson_evidence"]["all_outcomes_exported"]
    assert exported["redaction"]["includes_raw_secrets"] is False
    assert exported["redaction"]["reproducible"] is True
    assert_no_unsafe_text(exported)
    assert "intervention" in str(exported["compare_manifest"])
    assert "no_change" in str(exported["compare_manifest"])


def test_null_result_lesson_is_valid_and_exported(
    null_execution: LessonExecution,
) -> None:
    execution = null_execution
    assert execution.lesson_id == NO_EFFECT_LLM_INTERNALS_LESSON_ID
    assert execution.compare_run is not None
    assert execution.compare_run.result.verdict.value == "no_change"
    assert execution.null_result_observed is True
    assert execution.null_result_is_valid is True
    assert execution.conclusion.null_result_is_valid is True
    assert execution.conclusion.null_result_observed is True
    evidence = execution.lesson_evidence
    assert abs(float(evidence["targeted_margin_delta"])) < 0.01
    assert float(evidence["baseline_margin"]) > 0.0
    assert float(evidence["intervention_margin"]) > 0.0
    assert float(evidence["fresh_baseline_margin"]) > 0.0
    assert float(evidence["fresh_intervention_margin"]) > 0.0
    assert evidence["null_result_observed"] is True
    assert evidence["null_result_is_valid"] is True
    assert evidence["fresh_transfer_replicated"] is True
    assert execution.restoration_passed is True
    exported = export_llm_internals_lesson_outcomes(execution)
    assert exported["null_result_observed"] is True
    assert exported["null_result_is_valid"] is True
    assert exported["compare_manifest"] is not None
    assert_no_unsafe_text(exported)


def test_missing_retained_data_blocks_lesson_rerun_before_execution() -> None:
    lesson = build_llm_internals_lesson()
    with pytest.raises(MissingRetainedDataError):
        lesson.run(
            LessonRunContext(
                seeds=(0, 1),
                bootstrap_resamples=5,
                retained_data=RetainedDataCatalog(entries=()),
            )
        )


def test_lesson_rejects_bad_context_seeds_and_bootstrap() -> None:
    lesson = build_llm_internals_lesson()
    with pytest.raises(Exception, match="at least one seed"):
        lesson.run(LessonRunContext(seeds=()))
    with pytest.raises(Exception, match="must be unique"):
        lesson.run(LessonRunContext(seeds=(0, 0)))
    with pytest.raises(Exception, match="non-negative"):
        lesson.run(LessonRunContext(seeds=(-1,)))
    with pytest.raises(Exception, match="bootstrap_resamples"):
        lesson.run(LessonRunContext(seeds=(0,), bootstrap_resamples=0))
