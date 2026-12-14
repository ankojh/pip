"""Executable network-extension family lessons, controls, restoration and export."""

from __future__ import annotations

import pytest

from pip_workbenches.compare import (
    LessonExecution,
    LessonExecutionError,
    LessonFamily,
    LessonRunContext,
    LessonSpecError,
    list_lessons,
    shared_lesson_registry,
)
from pip_workbenches.network_extensions import (
    ATTENTION_MASK_LESSON_ID,
    DENSE_NOT_MOE_REASON,
    LAYER_SKIP_LESSON_ID,
    MOE_ROUTER_LESSON_ID,
    NETWORK_EXTENSION_LESSON_IDS,
    REFERENCE_MOE_EVIDENCE_CLASS,
    SCRATCH_ONLY_TOPOLOGY_BADGE,
    SCRATCH_TOPOLOGY_LESSON_ID,
    TUNED_LENS_SAE_LESSON_ID,
    FlowSurgeryLesson,
    MoERouterLesson,
    ScratchTopologyLesson,
    TunedLensSAELesson,
    build_network_extension_lessons,
    export_network_extension_lesson,
    register_network_extension_lessons,
)


@pytest.fixture(scope="module")
def executions() -> dict[str, LessonExecution]:
    context = LessonRunContext(seeds=(0, 1), bootstrap_resamples=10)
    return {
        plugin.spec.lesson_id: plugin.run(context)
        for plugin in build_network_extension_lessons()
    }


def test_lessons_register_through_m5_4_public_registry() -> None:
    specs = register_network_extension_lessons()
    assert {spec.lesson_id for spec in specs} == set(NETWORK_EXTENSION_LESSON_IDS)
    register_network_extension_lessons()  # idempotent
    listed = list_lessons(family=LessonFamily.LLM_INTERNALS)
    listed_ids = {spec.lesson_id for spec in listed}
    for lesson_id in NETWORK_EXTENSION_LESSON_IDS:
        assert lesson_id in listed_ids
        plugin = shared_lesson_registry().get(lesson_id)
        assert plugin.spec.lesson_id == lesson_id
        assert plugin.spec.family is LessonFamily.LLM_INTERNALS
        assert plugin.spec.version == "1.0"


def test_lesson_specs_are_complete_versioned_redacted_and_typed() -> None:
    plugins = (
        FlowSurgeryLesson(operation="layer_skip"),
        FlowSurgeryLesson(operation="attention_mask"),
        TunedLensSAELesson(),
        ScratchTopologyLesson(),
        MoERouterLesson(),
    )
    assert [plugin.spec.lesson_id for plugin in plugins] == list(
        NETWORK_EXTENSION_LESSON_IDS
    )
    for plugin in plugins:
        spec = plugin.spec
        assert spec.schema_version == "1.0"
        assert spec.family is LessonFamily.LLM_INTERNALS
        assert spec.title
        assert spec.predeclared_prediction
        assert spec.frozen_example.input_sha256
        assert spec.frozen_example.baseline_hash
        fresh = spec.fresh_input_transfer.fresh_example
        assert fresh.example_id != spec.frozen_example.example_id
        assert fresh.input_sha256 != spec.frozen_example.input_sha256
        assert spec.named_equation.expression
        assert spec.named_equation.axes
        assert spec.named_equation.units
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
        assert spec.limits
        exported = spec.redacted_export()
        assert exported["spec_sha256"] == spec.spec_sha256
        assert exported["redaction"]["includes_raw_secrets"] is False
        assert exported["redaction"]["reproducible"] is True

    flow_spec = plugins[0].spec
    capture = flow_spec.capture_prediction(
        "Skipping layer 0 may change the margin.",
        fields={
            "expected_margin_direction": "margin_decreases",
            "expected_decision_flip": True,
        },
    )
    assert capture.fields["expected_decision_flip"] is True
    with pytest.raises(LessonSpecError):
        flow_spec.capture_prediction(
            "bad",
            fields={
                "expected_margin_direction": "sideways",
                "expected_decision_flip": True,
            },
        )
    with pytest.raises(LessonSpecError):
        flow_spec.capture_prediction(
            "missing", fields={"expected_margin_direction": "margin_decreases"}
        )


def test_every_lesson_execution_preserves_controls_restoration_and_transfer(
    executions: dict[str, LessonExecution],
) -> None:
    assert set(executions) == set(NETWORK_EXTENSION_LESSON_IDS)
    for lesson_id, execution in executions.items():
        assert execution.lesson_id == lesson_id
        assert execution.family is LessonFamily.LLM_INTERNALS
        assert execution.compare_run is not None
        assert execution.compare_run.assert_intact() is None
        assert execution.summary is not None
        assert execution.restoration_passed is True
        assert execution.fresh_transfer.baseline_arm_id == "baseline"
        assert execution.fresh_transfer.intervention_arm_id == "intervention"
        assert execution.fresh_transfer.fresh_example_id.endswith("-frozen")
        assert execution.fresh_transfer.transfer_manifest_hash is not None
        assert execution.conclusion.verify_record_hash() is True
        assert execution.conclusion.lesson_id == lesson_id
        assert execution.conclusion.null_result_is_valid is True
        assert execution.conclusion.trial_ids == execution.compare_run.trial_ids
        assert execution.conclusion.experiment_manifest_hash == (
            execution.compare_run.manifest_sha256
        )
        verdict = execution.compare_run.result.verdict.value
        if verdict == "no_change":
            assert execution.null_result_observed is True
        assert execution.lesson_evidence["null_result_is_valid"] is True
        assert execution.lesson_evidence["honest_reporting_note"]
        assert execution.lesson_evidence["restoration_passed"] is True
        for key in (
            "baseline_margin",
            "noop_margin",
            "matched_control_margin",
            "intervention_margin",
            "fresh_baseline_margin",
            "fresh_intervention_margin",
        ):
            assert isinstance(execution.lesson_evidence[key], float)
        assert abs(float(execution.lesson_evidence["noop_margin_delta"])) < 1e-9
        assert abs(
            float(execution.lesson_evidence["matched_control_margin_delta"])
        ) < 50.0
        assert isinstance(execution.lesson_evidence["fresh_transfer_replicated"], bool)
        assert isinstance(execution.fresh_transfer.effect_replicated, bool)


def test_flow_and_tuned_lens_and_scratch_and_moe_evidence_specifics(
    executions: dict[str, LessonExecution],
) -> None:
    for lesson_id in (LAYER_SKIP_LESSON_ID, ATTENTION_MASK_LESSON_ID):
        execution = executions[lesson_id]
        assert "flow restoration passed=True" in execution.restoration_detail
        assert execution.lesson_evidence["flow_restored_parity_passed"] is True
        assert execution.lesson_evidence["no_op_parity_passed"] is True
        assert execution.lesson_evidence["base_weights_preserved"] is True

    tuned = executions[TUNED_LENS_SAE_LESSON_ID]
    assert "SAE ablation restoration passed=True" in tuned.restoration_detail
    assert "tuned lens uses verified asset=" in tuned.restoration_detail
    tuned_result = tuned.lesson_evidence["tuned_lens_result"]
    assert isinstance(tuned_result, dict)
    assert tuned_result["lens_kind"] == "tuned_lens"
    assert tuned_result["baseline_logit_lens_substituted"] is False
    assert tuned_result["asset_hash"]
    assert isinstance(tuned.lesson_evidence["sae_sparsity"], float)
    assert isinstance(tuned.lesson_evidence["sae_asset_hash"], str)
    assert "not pretrained probes" in " ".join(tuned.limits)

    scratch = executions[SCRATCH_TOPOLOGY_LESSON_ID]
    assert "scratch reinitialization restored parity passed=True" in (
        scratch.restoration_detail
    )
    assert "residual files=0" in scratch.restoration_detail
    assert scratch.lesson_evidence["residual_file_count"] == 0
    assert scratch.lesson_evidence["live_profile_mutated"] is False
    assert scratch.lesson_evidence["pretrained_topology_edit_forbidden"] is True
    assert scratch.lesson_evidence["topology_badge"] == SCRATCH_ONLY_TOPOLOGY_BADGE
    assert scratch.evidence_class == "scratch_reinitialized"

    moe = executions[MOE_ROUTER_LESSON_ID]
    assert "MoE clean baseline reset parity passed=True" in moe.restoration_detail
    assert "dense gate disabled=True" in moe.restoration_detail
    assert moe.lesson_evidence["dense_moe_disabled"] is True
    assert moe.lesson_evidence["dense_moe_reason_code"] == DENSE_NOT_MOE_REASON
    assert moe.lesson_evidence["moe_evidence_class"] == REFERENCE_MOE_EVIDENCE_CLASS
    assert moe.lesson_evidence["real_pretrained_moe_verified"] is False
    assert moe.evidence_class == REFERENCE_MOE_EVIDENCE_CLASS
    assert "never verification of a real pretrained MoE checkpoint" in " ".join(
        moe.limits
    )


def test_network_extension_lesson_export_is_redacted_and_reproducible(
    executions: dict[str, LessonExecution],
) -> None:
    execution = executions[TUNED_LENS_SAE_LESSON_ID]
    bundle = export_network_extension_lesson(execution)
    assert bundle["redaction"]["includes_raw_secrets"] is False
    assert bundle["redaction"]["includes_private_paths"] is False
    assert bundle["redaction"]["reproducible"] is True
    assert execution.lesson_id in str(bundle)


def test_lesson_rejects_invalid_run_context() -> None:
    lesson = build_network_extension_lessons()[0]
    with pytest.raises(LessonExecutionError):
        lesson.run(LessonRunContext(seeds=(), bootstrap_resamples=5))
    with pytest.raises(LessonExecutionError):
        lesson.run(LessonRunContext(seeds=(0, 0), bootstrap_resamples=5))
    with pytest.raises(LessonExecutionError):
        lesson.run(LessonRunContext(seeds=(0,), bootstrap_resamples=0))
