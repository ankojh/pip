"""Executable decoder-family lessons, control arms, restoration and export tests."""

from __future__ import annotations

import json

import pytest

from pip_workbenches.compare import (
    LessonExecution,
    LessonFamily,
    LessonRunContext,
    LessonSpecError,
    list_lessons,
    reset_shared_registry_for_tests,
    shared_lesson_registry,
)
from pip_workbenches.decoder import (
    COST_MATCHED_PROTOCOL_LESSON_ID,
    DECODER_LESSON_IDS,
    GRAMMAR_BIAS_LESSON_ID,
    KV_LAB_LESSON_ID,
    MARGIN_DISCLAIMER,
    PIPELINE_STAGE_ORDER,
    ControlledGrammarBiasLesson,
    CostMatchedProtocolLesson,
    KVCacheLabLesson,
    export_decoder_lesson,
    register_decoder_lessons,
)


@pytest.fixture(scope="module")
def executions() -> dict[str, LessonExecution]:
    context = LessonRunContext(seeds=(0, 1), bootstrap_resamples=20)
    return {
        GRAMMAR_BIAS_LESSON_ID: ControlledGrammarBiasLesson().run(context),
        KV_LAB_LESSON_ID: KVCacheLabLesson().run(context),
        COST_MATCHED_PROTOCOL_LESSON_ID: CostMatchedProtocolLesson().run(context),
    }


def test_decoder_lessons_register_through_m5_4_public_registry() -> None:
    register_decoder_lessons()
    register_decoder_lessons()  # idempotent
    specs = list_lessons(family=LessonFamily.DECODER)
    ids = [spec.lesson_id for spec in specs]
    for lesson_id in DECODER_LESSON_IDS:
        assert lesson_id in ids
        plugin = shared_lesson_registry().get(lesson_id)
        assert plugin.spec.lesson_id == lesson_id
        assert plugin.spec.family is LessonFamily.DECODER
        assert plugin.spec.version == "1.0"
    assert [plugin.spec.lesson_id for plugin in (
        ControlledGrammarBiasLesson(),
        KVCacheLabLesson(),
        CostMatchedProtocolLesson(),
    )] == list(DECODER_LESSON_IDS)
    # Shared registry reset remains safe; decoder plugins can re-register.
    reset_shared_registry_for_tests()
    re_registered = register_decoder_lessons()
    assert {spec.lesson_id for spec in re_registered} >= set(DECODER_LESSON_IDS)
    assert {spec.lesson_id for spec in list_lessons("decoder")} >= set(DECODER_LESSON_IDS)


def test_lesson_specs_are_complete_versioned_redacted_and_have_typed_capture() -> None:
    plugins = (
        ControlledGrammarBiasLesson(),
        KVCacheLabLesson(),
        CostMatchedProtocolLesson(),
    )
    for plugin in plugins:
        spec = plugin.spec
        assert spec.schema_version == "1.0"
        assert spec.family is LessonFamily.DECODER
        assert spec.predeclared_prediction
        fresh = spec.fresh_input_transfer.fresh_example
        assert spec.frozen_example.input_sha256 != fresh.input_sha256
        assert spec.frozen_example.example_id != fresh.example_id
        assert spec.frozen_example.baseline_hash
        assert spec.named_equation.expression
        assert spec.named_equation.axes
        assert spec.named_equation.units
        assert spec.intervention_arm.role.value == "variant"
        assert spec.noop_control_arm.role.value == "no_op_control"
        assert spec.matched_unrelated_control_arm.role.value == "matched_control"
        assert len({
            spec.intervention_arm.arm_id,
            spec.noop_control_arm.arm_id,
            spec.matched_unrelated_control_arm.arm_id,
        }) == 3
        assert spec.restoration_check.description
        assert spec.fresh_input_transfer.description
        assert spec.evidence_class == "deterministic_reference_transformer"
        assert any(limit == MARGIN_DISCLAIMER for limit in spec.limits)
        exported = spec.redacted_export()
        assert exported["spec_sha256"] == spec.spec_sha256
        assert exported["redaction"]["includes_raw_secrets"] is False
        assert exported["redaction"]["reproducible"] is True

    grammar_spec = plugins[0].spec
    capture = grammar_spec.capture_prediction(
        "Intervention should raise completion and require final validation.",
        fields={
            "expected_grammar_effect": "intervention_higher",
            "needs_runtime_validation": True,
        },
    )
    assert capture.fields["needs_runtime_validation"] is True
    with pytest.raises(LessonSpecError):
        grammar_spec.capture_prediction(
            "bad",
            fields={
                "expected_grammar_effect": "sideways",
                "needs_runtime_validation": True,
            },
        )
    with pytest.raises(LessonSpecError):
        grammar_spec.capture_prediction(
            "missing", fields={"expected_grammar_effect": "intervention_higher"}
        )


def test_controlled_grammar_bias_lesson_has_effect_controls_restoration_and_transfer(
    executions: dict[str, LessonExecution],
) -> None:
    execution = executions[GRAMMAR_BIAS_LESSON_ID]
    assert execution.lesson_id == GRAMMAR_BIAS_LESSON_ID
    assert execution.family is LessonFamily.DECODER
    assert execution.lesson_spec.spec_sha256 == ControlledGrammarBiasLesson().spec.spec_sha256
    assert execution.compare_run is not None
    assert execution.compare_run.assert_intact() is None
    assert execution.compare_run.result.verdict.value == "improved"
    assert execution.restoration_passed is True
    assert "M5·3 no-op parity passed=True" in execution.restoration_detail
    assert execution.fresh_transfer.effect_replicated is True
    assert execution.null_result_observed is False
    assert execution.conclusion.verify_record_hash() is True
    assert execution.conclusion.lesson_id == GRAMMAR_BIAS_LESSON_ID

    summary = execution.summary
    assert summary is not None
    arms = {arm.arm_id: arm for arm in summary.arms}
    assert arms["baseline"].primary_metric_value == 0.0
    assert arms["noop"].primary_metric_value == 0.0
    assert arms["matched_control"].primary_metric_value == 0.0
    assert arms["intervention"].primary_metric_value == 1.0
    directions = {
        comparison.variant_arm_id: comparison.direction.value
        for comparison in summary.comparisons
    }
    assert directions["noop"] == "no_change"
    assert directions["matched_control"] == "no_change"
    assert directions["intervention"] == "improved"

    evidence = execution.lesson_evidence
    assert evidence["baseline_generated_text"] != '{"decision":"proceed"}'
    trace = evidence["intervention_trace"]
    assert isinstance(trace, dict)
    assert trace["generated_text"] == '{"decision":"proceed"}'
    assert trace["stage_order"] == list(PIPELINE_STAGE_ORDER)
    assert trace["grammar_validation"]["valid"] is True  # type: ignore[index]
    assert trace["margin_disclaimer"] == MARGIN_DISCLAIMER
    assert trace["bounded_capture"]["raw_tensors_included"] is False  # type: ignore[index]
    assert trace["bounded_capture"]["raw_logits_included"] is False  # type: ignore[index]
    assert evidence["grammar_runtime_validation_required"] is True
    assert evidence["no_op_parity_passed"] is True
    assert evidence["fresh_transfer_replicated"] is True

    bundle = export_decoder_lesson(execution)
    assert bundle["lesson"]["lesson_id"] == GRAMMAR_BIAS_LESSON_ID  # type: ignore[index]
    encoded = json.dumps(bundle, sort_keys=True)
    assert MARGIN_DISCLAIMER not in encoded or "margin" in encoded.lower()
    assert "sk-test-secret" not in encoded


def test_kv_cache_lab_lesson_covers_parity_quantization_sinks_and_invalidation(
    executions: dict[str, LessonExecution],
) -> None:
    execution = executions[KV_LAB_LESSON_ID]
    assert execution.lesson_id == KV_LAB_LESSON_ID
    assert execution.restoration_passed is True
    assert "restore digest match=True" in execution.restoration_detail
    assert "StaleCacheBindingError=True" in execution.restoration_detail
    assert execution.fresh_transfer.effect_replicated is True
    assert execution.null_result_is_valid is True
    assert execution.conclusion.verify_record_hash() is True

    evidence = execution.lesson_evidence
    cached_parity = evidence["cached_parity"]
    assert isinstance(cached_parity, dict)
    assert cached_parity["passed"] is True
    assert cached_parity["source"] == "bound_cache"
    assert cached_parity["max_abs_error"] <= cached_parity["tolerance"]["max_abs_error"]

    edited_descriptor = evidence["edited_descriptor"]
    assert isinstance(edited_descriptor, dict)
    assert edited_descriptor["feature"] == "raw_kv_edit"
    assert edited_descriptor["baseline_digest"] != edited_descriptor["edited_digest"]
    assert edited_descriptor["changed_element_count"] == 2
    edited_comparison = evidence["edited_comparison"]
    assert isinstance(edited_comparison, dict)
    assert edited_comparison["source"] == "edited_cache"
    assert edited_comparison["passed"] is False
    assert edited_comparison["max_abs_error"] > 0.0

    quantization = evidence["quantization_report"]
    assert isinstance(quantization, dict)
    assert quantization["granularity"] == "per_token"
    assert quantization["quantized_dtype"] == "int8"
    assert quantization["max_abs_error"] > 0.0
    assert (
        quantization["quantized_byte_size"] + quantization["scale_byte_size"]
        < quantization["original_byte_size"]
    )
    quantized_comparison = evidence["quantized_comparison"]
    assert isinstance(quantized_comparison, dict)
    assert quantized_comparison["source"] == "edited_cache"
    assert quantized_comparison["passed"] is False
    assert quantized_comparison["tolerance"]["max_abs_error"] == pytest.approx(1e-9)

    sink = evidence["sink_retention"]
    assert isinstance(sink, dict)
    assert "Xiao et al., 2024" in sink["citation"]  # type: ignore[operator]
    assert sink["sink_tokens"] == 4
    assert sink["recent_window"] == 4
    assert sink["removed_token_count"] > 0
    assert evidence["stale_cache_rejected"] is True
    assert evidence["no_op_parity_passed"] is True
    assert evidence["fresh_transfer_replicated"] is True
    assert evidence["margin_disclaimer"] == MARGIN_DISCLAIMER
    assert export_decoder_lesson(execution)["lesson"]["lesson_id"] == KV_LAB_LESSON_ID  # type: ignore[index]


def test_cost_matched_protocol_lesson_counts_all_draft_and_target_work(
    executions: dict[str, LessonExecution],
) -> None:
    execution = executions[COST_MATCHED_PROTOCOL_LESSON_ID]
    assert execution.lesson_id == COST_MATCHED_PROTOCOL_LESSON_ID
    assert execution.restoration_passed is True
    assert execution.fresh_transfer.effect_replicated is True
    assert execution.null_result_is_valid is True
    assert execution.null_result_observed is True
    assert execution.conclusion.verify_record_hash() is True

    summary = execution.summary
    assert summary is not None
    directions = {
        comparison.variant_arm_id: comparison.direction.value
        for comparison in summary.comparisons
    }
    assert directions["intervention"] == "no_change"
    arms = {arm.arm_id: arm for arm in summary.arms}
    assert arms["baseline"].primary_metric_value == arms["intervention"].primary_metric_value
    assert arms["intervention"].total_tokens > arms["baseline"].total_tokens
    assert arms["intervention"].total_tokens > arms["matched_control"].total_tokens

    evidence = execution.lesson_evidence
    speculative = evidence["speculative_cost"]
    assert isinstance(speculative, dict)
    assert speculative["draft_forward_steps"] > 0
    assert speculative["target_forward_steps"] > 0
    assert speculative["total_forward_steps"] == (
        speculative["draft_forward_steps"] + speculative["target_forward_steps"]
    )
    assert speculative["total_tokens_processed"] == (
        speculative["draft_tokens_processed"] + speculative["target_tokens_processed"]
    )
    assert speculative["accepted_draft_tokens"] + speculative["rejected_draft_tokens"] == (
        speculative["draft_tokens_proposed"]
    )
    assert speculative["total_forward_steps"] > speculative["target_only_forward_steps"]
    assert speculative["speedup_status"] in {"faster", "slower", "equal", "null_unmeasured"}
    assert speculative["speedup_status"] == "slower"
    assert speculative["cost_note"].startswith("Total cost includes ALL draft AND target")
    assert evidence["slower_or_null_reported"] is True
    assert evidence["speculative_tokens_match_target_greedy"] is True
    assert evidence["target_tokens_match_cfg_gamma_one"] is True
    assert evidence["baseline_cost"]["forward_steps"] > 0  # type: ignore[index]
    assert evidence["no_op_parity_passed"] is True
    assert evidence["fresh_transfer_replicated"] is True
    assert evidence["margin_disclaimer"] == MARGIN_DISCLAIMER
    bundle = export_decoder_lesson(execution)
    assert bundle["lesson"]["lesson_id"] == COST_MATCHED_PROTOCOL_LESSON_ID  # type: ignore[index]
