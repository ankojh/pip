"""Executable reasoning-family lesson plugin tests (M6·1)."""

from __future__ import annotations

from pip_workbenches.compare import (
    LessonFamily,
    LessonRegistry,
    LessonRunContext,
    assert_no_unsafe_text,
    export_lesson_bundle,
    validate_export_bundle,
)
from pip_workbenches.reasoning import (
    CAUSAL_CLAIM_SCOPE,
    REASONING_LESSON_ID,
    build_reasoning_lesson,
    register_reasoning_lesson,
)


def test_reasoning_lesson_spec_is_complete_registered_and_redacted() -> None:
    plugin = build_reasoning_lesson()
    spec = plugin.spec
    assert spec.lesson_id == REASONING_LESSON_ID
    assert spec.family is LessonFamily.REASONING
    assert spec.intervention_arm.role.value == "variant"
    assert spec.noop_control_arm.role.value == "no_op_control"
    assert spec.matched_unrelated_control_arm.role.value == "matched_control"
    assert "emitted scratchpad" in spec.description
    assert "hidden reasoning" in " ".join(spec.limits).lower()
    assert "force-prefill" in " ".join(spec.limits).lower()
    exported = spec.redacted_export()
    assert exported["spec_sha256"] == spec.spec_sha256
    assert exported["redaction"]["includes_raw_secrets"] is False
    assert_no_unsafe_text(exported)
    registry = LessonRegistry()
    registered = registry.register(plugin)
    assert registered.spec.lesson_id == REASONING_LESSON_ID
    assert REASONING_LESSON_ID in registry
    assert registry.list_lessons(LessonFamily.REASONING)[0].lesson_id == REASONING_LESSON_ID
    # Public shared registry registration is idempotent.
    first = register_reasoning_lesson()
    second = register_reasoning_lesson()
    assert first.lesson_id == second.lesson_id == REASONING_LESSON_ID


def test_reasoning_lesson_runs_arms_restoration_fresh_transfer_and_export() -> None:
    plugin = build_reasoning_lesson()
    spec = plugin.spec
    capture = spec.capture_prediction(
        "The targeted edit changes the next-token distribution; no-op restores baseline.",
        fields={"expected_direction": "same", "top_token_changed": False},
    )
    execution = plugin.run(
        LessonRunContext(
            learner_capture=capture,
            seeds=(0,),
            bootstrap_resamples=5,
        )
    )
    assert execution.lesson_id == REASONING_LESSON_ID
    assert execution.family is LessonFamily.REASONING
    assert execution.lesson_spec.spec_sha256 == spec.spec_sha256
    assert execution.compare_run is not None
    arm_ids = {arm.arm_id for arm in execution.compare_run.compare_spec.experiment_spec.arms}
    assert arm_ids == {"baseline", "noop", "matched_control", "intervention"}
    assert execution.summary is not None
    assert execution.restoration_passed is True
    assert "M5.3 no-op parity passed=True" in execution.restoration_detail
    assert execution.fresh_transfer.fresh_input_sha256 == (
        spec.fresh_input_transfer.fresh_example.input_sha256
    )
    assert execution.fresh_transfer.fresh_input_sha256 != (
        spec.frozen_example.input_sha256
    )
    assert execution.fresh_transfer.transfer_trial_ids
    assert execution.fresh_transfer.detail
    assert execution.null_result_is_valid is True
    assert isinstance(execution.null_result_observed, bool)
    assert execution.lesson_evidence["causal_claim_scope"] == CAUSAL_CLAIM_SCOPE
    assert "hidden model reasoning" in str(execution.lesson_evidence["causal_claim_notice"]).lower()
    assert execution.lesson_evidence["arm_readouts"]
    assert execution.learner_capture is not None
    assert execution.learner_capture.fields["expected_direction"] == "same"
    execution.compare_run.assert_intact()
    bundle = export_lesson_bundle(execution)
    assert validate_export_bundle(bundle) == ()
    assert bundle["bundle_kind"] == "pip.compare.lesson.bundle"
    assert bundle["lesson"]["lesson_id"] == REASONING_LESSON_ID
    assert bundle["redaction"]["includes_raw_secrets"] is False
    assert_no_unsafe_text(bundle)
    execution2, bundle2 = plugin.run_and_export(
        LessonRunContext(seeds=(0,), bootstrap_resamples=5)
    )
    assert validate_export_bundle(bundle2) == ()
    assert execution2.restoration_passed is True
