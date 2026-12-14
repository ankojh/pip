"""Versioned lesson plugin format, public registry and built-in executable lessons."""

from __future__ import annotations

import json

import pytest

from pip_eval.experiments.io import (
    export_experiment_manifest,
    import_experiment_manifest,
)
from pip_workbenches.compare import (
    COMPARE_LESSON_ADAPTER_IDS,
    CONTEXT_LESSON_ID,
    MEMORY_LESSON_ID,
    NULL_CONTEXT_LESSON_ID,
    ConclusionRecord,
    FreshInputTransferResult,
    LessonExecution,
    LessonExecutionError,
    LessonFamily,
    LessonNotRegisteredError,
    LessonPlugin,
    LessonPluginSpec,
    LessonRegistrationError,
    LessonRegistry,
    LessonRunContext,
    LessonSpecError,
    assert_no_unsafe_text,
    build_context_ablation_lesson,
    build_memory_lesson,
    build_no_effect_context_lesson,
    default_lesson_registry,
    get_lesson,
    list_lessons,
    register_compare_workbench,
    register_lesson,
    reset_shared_registry_for_tests,
    run_lesson,
)


def test_builtin_lesson_specs_are_complete_versioned_and_redacted() -> None:
    specs = [lesson.spec for lesson in (
        build_context_ablation_lesson(),
        build_no_effect_context_lesson(),
        build_memory_lesson(),
    )]
    assert [spec.lesson_id for spec in specs] == [
        CONTEXT_LESSON_ID,
        NULL_CONTEXT_LESSON_ID,
        MEMORY_LESSON_ID,
    ]
    for spec in specs:
        assert spec.schema_version == "1.0"
        assert spec.version
        assert spec.title
        assert spec.frozen_example.input_sha256
        assert spec.frozen_example.baseline_hash
        assert spec.fresh_input_transfer.fresh_example.input_sha256 != (
            spec.frozen_example.input_sha256
        )
        assert spec.fresh_input_transfer.fresh_example.example_id != (
            spec.frozen_example.example_id
        )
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
        exported = spec.redacted_export()
        assert exported["spec_sha256"] == spec.spec_sha256
        assert exported["redaction"]["includes_raw_secrets"] is False
        assert exported["redaction"]["reproducible"] is True
        assert spec.redacted_export() == exported
        assert_no_unsafe_text(exported)

    # A spec description with secrets/PII is stripped by redacted_export.
    dirty = specs[0].model_copy(
        update={
            "description": (
                "Leaked api_key=sk-test-secret-9876543210, password=hunter2, "
                "owner person@example.com, path /home/private/user/file"
            )
        }
    )
    cleaned = dirty.redacted_export()
    encoded = json.dumps(cleaned, sort_keys=True)
    for raw in (
        "sk-test-secret-9876543210",
        "hunter2",
        "person@example.com",
        "/home/private/user/file",
    ):
        assert raw not in encoded
    assert "<redacted>" in encoded
    assert cleaned["redaction"]["redacted_field_count"] >= 3
    assert_no_unsafe_text(cleaned)


def test_typed_learner_prediction_capture() -> None:
    memory_spec = build_memory_lesson().spec
    capture = memory_spec.capture_prediction(
        "Warm reuse should cut steps and stale preconditions are rejected.",
        fields={
            "warm_reduces_steps": True,
            "stale_safely_rejected": True,
            "completion_non_regression": True,
            "reasoning_note": "validated procedure avoids planning",
        },
    )
    assert capture.fields["warm_reduces_steps"] is True
    assert capture.prediction_text.startswith("Warm reuse")

    with pytest.raises(LessonSpecError):
        memory_spec.capture_prediction("", fields={
            "warm_reduces_steps": True,
            "stale_safely_rejected": True,
            "completion_non_regression": True,
        })
    with pytest.raises(LessonSpecError, match="missing required"):
        memory_spec.capture_prediction("partial", fields={"warm_reduces_steps": True})
    with pytest.raises(LessonSpecError, match="unknown"):
        memory_spec.capture_prediction(
            "bad",
            fields={
                "warm_reduces_steps": True,
                "stale_safely_rejected": True,
                "completion_non_regression": True,
                "not_a_field": "x",
            },
        )
    with pytest.raises(LessonSpecError, match="boolean"):
        memory_spec.capture_prediction(
            "bad",
            fields={
                "warm_reduces_steps": "yes",
                "stale_safely_rejected": True,
                "completion_non_regression": True,
            },
        )
    context_spec = build_context_ablation_lesson().spec
    with pytest.raises(LessonSpecError, match="one of"):
        context_spec.capture_prediction(
            "bad choice",
            fields={
                "expected_direction": "sideways",
                "expected_margin_sign": "positive",
            },
        )
    valid_context = context_spec.capture_prediction(
        "Targeted block is load-bearing.",
        fields={
            "expected_direction": "baseline_higher",
            "expected_margin_sign": "negative",
        },
    )
    assert valid_context.fields["expected_direction"] == "baseline_higher"


class _FamilyLessonPlugin:
    def __init__(self, spec: LessonPluginSpec) -> None:
        self._spec = spec
        self.calls = 0

    @property
    def spec(self) -> LessonPluginSpec:
        return self._spec

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        del context
        self.calls += 1
        conclusion = ConclusionRecord.create(
            conclusion_id=f"concl-{self._spec.family.value}-fixture",
            prediction="Family lesson prediction",
            observed_effect="verdict=no_change; invented family fixture",
            interpretation_limits=("invented family fixture limit",),
            trial_ids=("trial-reasoning-fixture",),
            experiment_manifest_hash="a" * 64,
            lesson_id=self._spec.lesson_id,
        )
        transfer = FreshInputTransferResult(
            fresh_example_id=self._spec.fresh_input_transfer.fresh_example.example_id,
            fresh_input_sha256=(
                self._spec.fresh_input_transfer.fresh_example.input_sha256
            ),
            baseline_arm_id="baseline",
            intervention_arm_id="intervention",
            effect_replicated=True,
            detail="invented family fresh-transfer result",
        )
        return LessonExecution(
            lesson_id=self._spec.lesson_id,
            family=self._spec.family,
            plugin_version=self._spec.version,
            lesson_spec=self._spec,
            restoration_passed=True,
            restoration_detail="invented restoration passed",
            fresh_transfer=transfer,
            conclusion=conclusion,
            null_result_observed=True,
            null_result_is_valid=True,
            evidence_class=self._spec.evidence_class,
            limits=("invented family fixture limit",),
        )


def test_public_registry_lets_downstream_families_register_without_editing_m54() -> None:
    base_spec = build_memory_lesson().spec
    registry = LessonRegistry()
    registered_specs = []
    for family in ("reasoning", "llm_internals", "training"):
        spec = base_spec.model_copy(
            update={
                "lesson_id": f"{family}.family-lesson-v1",
                "family": LessonFamily(family),
                "title": f"Invented {family} family lesson",
                "predeclared_prediction": f"Invented prediction for {family}",
            }
        )
        plugin = _FamilyLessonPlugin(spec)
        assert registry.register(plugin) is plugin
        assert isinstance(plugin, LessonPlugin)
        registered_specs.append(spec)
    assert [s.lesson_id for s in registry.list_lessons(family="reasoning")] == [
        "reasoning.family-lesson-v1"
    ]
    assert len(registry.list_lessons()) == 3
    assert registry.get("training.family-lesson-v1").spec.title == (
        "Invented training family lesson"
    )
    execution = registry.run_lesson("reasoning.family-lesson-v1")
    assert execution.lesson_id == "reasoning.family-lesson-v1"
    assert execution.family is LessonFamily.REASONING
    assert execution.null_result_observed is True
    assert execution.null_result_is_valid is True
    plugin = registry.get("reasoning.family-lesson-v1")
    assert isinstance(plugin, _FamilyLessonPlugin)
    assert plugin.calls == 1

    with pytest.raises(LessonRegistrationError, match="already registered"):
        registry.register(plugin)
    with pytest.raises(LessonNotRegisteredError):
        registry.get("missing-lesson")
    with pytest.raises(LessonRegistrationError, match="unknown lesson family"):
        registry.list_lessons(family="not-a-family")
    with pytest.raises(LessonRegistrationError, match="LessonPluginSpec"):
        registry.register(object())  # type: ignore[arg-type]
    assert "reasoning.family-lesson-v1" in registry
    registry.unregister("reasoning.family-lesson-v1")
    assert len(registry) == 2

    # Module-level shared registration API (M6/M7/M8 runtime/import-time path).
    reset_shared_registry_for_tests()
    try:
        builtin_ids = {spec.lesson_id for spec in list_lessons()}
        assert {CONTEXT_LESSON_ID, NULL_CONTEXT_LESSON_ID, MEMORY_LESSON_ID} <= builtin_ids
        shared_plugin = _FamilyLessonPlugin(registered_specs[0])
        assert register_lesson(shared_plugin) is shared_plugin
        assert any(
            spec.lesson_id == "reasoning.family-lesson-v1"
            for spec in list_lessons(family=LessonFamily.REASONING)
        )
        shared_execution = run_lesson("reasoning.family-lesson-v1")
        assert shared_execution.lesson_id == "reasoning.family-lesson-v1"
        assert get_lesson("reasoning.family-lesson-v1") is shared_plugin
    finally:
        reset_shared_registry_for_tests()


def test_compare_tab_registers_through_m51_registry_without_editing_shell() -> None:
    from pip_workbenches.agent.isolation import (
        WorkbenchId,
        WorkbenchPluginRegistry,
        WorkbenchRegistrationError,
    )

    registry = WorkbenchPluginRegistry()
    plugin = register_compare_workbench(registry)
    assert plugin.workbench_id is WorkbenchId.COMPARE
    assert plugin.owning_ticket == "M5·4"
    assert plugin.display_name == "Compare & Lessons"
    availability = registry.availability(WorkbenchId.COMPARE)
    assert availability.available is True
    assert availability.owning_ticket == "M5·4"
    assert registry.available_ids() == (WorkbenchId.COMPARE,)
    with pytest.raises(WorkbenchRegistrationError):
        register_compare_workbench(registry)


def test_default_registry_lists_and_runs_builtin_lessons() -> None:
    registry = default_lesson_registry()
    assert [spec.lesson_id for spec in registry.list_lessons(LessonFamily.AGENT)] == [
        NULL_CONTEXT_LESSON_ID,
        CONTEXT_LESSON_ID,
    ]
    assert [spec.lesson_id for spec in registry.list_lessons("memory")] == [
        MEMORY_LESSON_ID
    ]
    with pytest.raises(LessonExecutionError):
        # Bad context seeds fail cleanly before any expensive run.
        registry.run_lesson(
            CONTEXT_LESSON_ID, LessonRunContext(seeds=(), bootstrap_resamples=5)
        )


def test_context_ablation_reference_lesson_runs_on_m53_and_m04(
    context_lesson_execution: LessonExecution,
) -> None:
    execution = context_lesson_execution
    assert execution.lesson_id == CONTEXT_LESSON_ID
    assert execution.family is LessonFamily.AGENT
    assert execution.evidence_class == "deterministic_reference_transformer"
    assert execution.compare_run is not None
    assert execution.compare_run.result.verdict.value == "regressed"
    assert execution.compare_run.result.finalist_arm_id == "baseline"
    summary = execution.summary
    assert summary is not None
    arms = {arm.arm_id: arm for arm in summary.arms}
    assert arms["baseline"].primary_metric_value == 1.0
    assert arms["noop"].primary_metric_value == 1.0
    assert arms["matched_control"].primary_metric_value == 1.0
    assert arms["intervention"].primary_metric_value == 0.0
    assert arms["intervention"].denominator_label == "0/2"
    intervention_comparison = next(
        item for item in summary.comparisons if item.variant_arm_id == "intervention"
    )
    assert intervention_comparison.direction.value == "regressed"
    assert intervention_comparison.mean_delta == pytest.approx(-1.0)
    assert execution.restoration_passed is True
    assert "M5·3 no-op parity passed=True" in execution.restoration_detail
    assert execution.fresh_transfer.effect_replicated is True
    assert execution.fresh_transfer.fresh_input_sha256 == (
        execution.lesson_spec.fresh_input_transfer.fresh_example.input_sha256
    )
    assert execution.lesson_evidence["m51_prediction_held"] is True
    assert float(execution.lesson_evidence["baseline_margin"]) > 0.0
    assert float(execution.lesson_evidence["intervention_margin"]) < 0.0
    assert execution.lesson_evidence["no_op_parity_passed"] is True
    assert execution.null_result_observed is False
    assert execution.null_result_is_valid is True
    assert execution.conclusion.null_result_is_valid is True
    assert execution.conclusion.trial_ids == execution.compare_run.trial_ids
    assert execution.conclusion.experiment_manifest_hash == (
        execution.compare_run.manifest_sha256
    )
    assert "reference transformer" in " ".join(execution.limits).lower()
    identity = execution.lesson_spec.frozen_example.model_identity
    assert identity is not None
    assert identity.evidence_class.value == "deterministic_reference_transformer"
    assert execution.compare_run.result.spec.pins.model_rev == (
        f"{identity.checkpoint_id}@{identity.checkpoint_revision}"[:120]
    )
    # Result manifest re-imports safely via the M0·4 firewall.
    manifest = export_experiment_manifest(execution.compare_run.result)
    imported = import_experiment_manifest(
        manifest, allowed_adapter_ids=COMPARE_LESSON_ADAPTER_IDS
    )
    assert imported.declaration_hash == execution.compare_run.declaration_hash
    assert execution.compare_run.result.spec.primary_metric.metric_id == (
        "verified_completion_rate"
    )


def test_no_effect_context_lesson_is_a_valid_null_result(
    null_lesson_execution: LessonExecution,
) -> None:
    execution = null_lesson_execution
    assert execution.lesson_id == NULL_CONTEXT_LESSON_ID
    assert execution.compare_run is not None
    assert execution.compare_run.result.verdict.value == "no_change"
    summary = execution.summary
    assert summary is not None
    assert summary.null_results_present is True
    assert all(arm.primary_metric_value == 1.0 for arm in summary.arms)
    intervention_comparison = next(
        item for item in summary.comparisons if item.variant_arm_id == "intervention"
    )
    assert intervention_comparison.direction.value == "no_change"
    assert intervention_comparison.mean_delta == pytest.approx(0.0)
    assert execution.null_result_observed is True
    assert execution.null_result_is_valid is True
    assert execution.conclusion.null_result_is_valid is True
    assert execution.conclusion.null_result_observed is True
    assert execution.restoration_passed is True
    assert execution.fresh_transfer.effect_replicated is True
    assert execution.lesson_evidence["m51_prediction_held"] is False
    assert "null finding" in str(execution.lesson_evidence["m51_conclusion_summary"])
    assert float(execution.lesson_evidence["baseline_margin"]) > 0.0
    assert float(execution.lesson_evidence["intervention_margin"]) > 0.0


def test_memory_lesson_wires_m52_cold_warm_stale_through_m04(
    memory_lesson_execution: LessonExecution,
) -> None:
    execution = memory_lesson_execution
    assert execution.lesson_id == MEMORY_LESSON_ID
    assert execution.family is LessonFamily.MEMORY
    assert execution.evidence_class == "synthetic"
    assert execution.compare_run is not None
    assert execution.compare_run.result.verdict.value == "improved"
    assert execution.compare_run.result.finalist_arm_id == "warm"
    summary = execution.summary
    assert summary is not None
    arms = {arm.arm_id: arm for arm in summary.arms}
    assert arms["cold"].mean_steps > arms["warm"].mean_steps
    assert arms["cold"].n_verified_successes == arms["cold"].n_total
    assert arms["warm"].n_verified_successes == arms["warm"].n_total
    assert arms["stale"].n_verified_successes == arms["stale"].n_total
    comparisons = {item.variant_arm_id: item for item in summary.comparisons}
    assert comparisons["warm"].direction.value == "improved"
    assert comparisons["warm"].improvement_delta > 0.0
    assert comparisons["stale"].direction.value == "no_change"
    assert comparisons["kv_warm_cold"].direction.value == "no_change"
    assert execution.restoration_passed is True
    assert execution.lesson_evidence["stale_safely_rejected"] is True
    assert execution.lesson_evidence["no_op_matches_baseline"] is True
    assert execution.fresh_transfer.effect_replicated is True
    assert execution.fresh_transfer.transfer_manifest_hash is not None
    assert any("synthetic" in limit.lower() for limit in execution.limits)
    assert execution.conclusion.trial_ids == execution.compare_run.trial_ids
    assert execution.conclusion.experiment_manifest_hash == (
        execution.compare_run.manifest_sha256
    )
    assert execution.null_result_is_valid is True


def test_builtin_lesson_retained_data_missing_blocks_lesson_rerun() -> None:
    from pip_workbenches.compare import MissingRetainedDataError, RetainedDataCatalog

    lesson = build_context_ablation_lesson()
    with pytest.raises(MissingRetainedDataError):
        lesson.run(
            LessonRunContext(
                seeds=(0, 1),
                bootstrap_resamples=5,
                retained_data=RetainedDataCatalog(entries=()),
            )
        )
