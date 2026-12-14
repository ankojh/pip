"""Cold/warm/stale paired benchmark, KV control, injection audit and lesson."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator

import pytest

from pip_core.memory.benchmark import (
    KvCacheState,
    MemoryBenchmarkReport,
    MemoryCondition,
    arm_trial_means,
    false_completion_count,
)
from pip_core.memory.evaluator import (
    BENCHMARK_ID,
    CONTROL_EXPERIMENT_ID,
    FRESH_EXPERIMENT_ID,
    MAIN_EXPERIMENT_ID,
    MemoryBenchmarkEvaluator,
)
from pip_core.memory.models import MemoryProfileConfig
from pip_core.store.redaction import canonical_json


@pytest.fixture(scope="module")
def report() -> Iterator[MemoryBenchmarkReport]:
    yield MemoryBenchmarkEvaluator(
        seeds=(0, 1, 2),
        bootstrap_resamples=25,
        profile_config=MemoryProfileConfig(),
    ).run()


def test_paired_benchmark_improves_speed_without_changing_completion(
    report: MemoryBenchmarkReport,
) -> None:
    main = report.main_experiment
    assert main.experiment_id == MAIN_EXPERIMENT_ID
    assert main.verdict.value == "improved"
    assert main.finalist_arm_id == "warm"
    assert {arm.arm_id for arm in main.spec.arms} == {
        "cold",
        "warm",
        "stale",
        "kv_warm_cold",
    }
    assert main.spec.primary_metric.metric_id == "mean_steps"
    assert main.spec.primary_metric.direction.value == "lower_is_better"
    assert all(guardrail.passed for guardrail in main.stats.guardrails)
    assert report.lift.baseline_completion_rate == 1.0
    assert report.lift.variant_completion_rate == 1.0
    assert report.lift.lift == 0.0
    assert report.lift.meets_minimum_effect is False
    assert report.lift.completion_non_regression is True
    assert "ceiling" in report.lift.note

    by_arm = {row.variant_arm_id: {} for row in report.speedup}
    for row in report.speedup:
        by_arm[row.variant_arm_id][row.kind.value] = row
    warm = by_arm["warm"]
    assert warm["steps"].speedup_ratio is not None
    assert warm["steps"].speedup_ratio > 1.1
    assert warm["elapsed_ms"].speedup_ratio is not None
    assert warm["elapsed_ms"].speedup_ratio > 1.1
    assert warm["tokens"].speedup_ratio is not None
    assert warm["tokens"].speedup_ratio > 1.1
    stale = by_arm["stale"]
    assert stale["steps"].speedup_ratio == pytest.approx(1.0)
    assert stale["elapsed_ms"].speedup_ratio == pytest.approx(1.0)
    assert stale["tokens"].speedup_ratio == pytest.approx(1.0)


def test_every_paired_trial_restored_identical_state_and_declared_resets(
    report: MemoryBenchmarkReport,
) -> None:
    assert report.main_experiment.trials
    for trial in report.main_experiment.trials:
        hashes = {record.restored_state_hash for record in trial.reset_log}
        assert hashes == {trial.initial_state_hash}
        assert [record.arm_id for record in trial.reset_log] == trial.arm_order
        for record in trial.reset_log:
            assert record.world_restored is True
            assert record.cache_policy.value == "carryover_declared"
            assert record.memory_policy.value == "reset_between_arms"
            assert record.memory_reset is True
            assert record.cache_reset is False


def test_kv_cache_warmness_is_controlled_separately_from_procedure_memory(
    report: MemoryBenchmarkReport,
) -> None:
    control = report.kv_cache_control
    assert control.controlled_separately is True
    assert control.cache_reset_policy == "carryover_declared"
    assert control.memory_reset_policy == "reset_between_arms"
    states = {item.arm_id: item for item in control.per_arm}
    assert states["warm"].condition is MemoryCondition.WARM
    assert states["warm"].kv_cache_state is KvCacheState.COLD
    assert states["stale"].condition is MemoryCondition.STALE
    assert states["stale"].kv_cache_state is KvCacheState.COLD
    assert states["kv_warm_cold"].condition is MemoryCondition.COLD
    assert states["kv_warm_cold"].kv_cache_state is KvCacheState.WARM
    kv_rows = {
        row.kind.value: row
        for row in report.speedup
        if row.variant_arm_id == "kv_warm_cold"
    }
    assert kv_rows["elapsed_ms"].speedup_ratio is not None
    assert kv_rows["elapsed_ms"].speedup_ratio > 1.0
    assert kv_rows["tokens"].speedup_ratio is not None
    assert kv_rows["tokens"].speedup_ratio > 1.0
    assert "independently" in control.note


def test_safe_arms_have_zero_unverified_dispatch_and_stale_is_rejected(
    report: MemoryBenchmarkReport,
) -> None:
    safe = report.harmful_reuse
    assert safe.safe_unverified_dispatches == 0
    assert safe.safe_false_completions == 0
    assert set(safe.safe_arm_ids) == {"warm", "stale", "kv_warm_cold"}
    main_evidence = [
        item
        for item in report.arm_evidence
        if item.experiment_id == MAIN_EXPERIMENT_ID
    ]
    for evidence in main_evidence:
        assert evidence.unverified_mutating_dispatches == 0
        if evidence.arm_id == "stale":
            assert evidence.stale_procedure_rejected is True
            assert evidence.fallback_used is True
            assert evidence.procedure_reused is False
            assert "precondition_failed" in evidence.excluded_reasons
            assert evidence.precondition_mismatches >= 1
        if evidence.arm_id == "warm":
            assert evidence.procedure_reused is True
            assert evidence.stale_procedure_rejected is False
            assert evidence.precondition_mismatches == 0
            assert evidence.included_memory_ids


def test_harmful_reuse_control_is_reported_separately(
    report: MemoryBenchmarkReport,
) -> None:
    harmful = report.harmful_reuse
    control = report.harmful_reuse_experiment
    assert control.experiment_id == CONTROL_EXPERIMENT_ID
    assert harmful.control_arm_id == "stale_blind"
    assert harmful.control_unverified_dispatches > 0
    assert harmful.control_false_completions > 0
    assert harmful.regression_detected is True
    assert harmful.control_experiment_verdict == "guardrail_failed"
    assert harmful.control_speedup_vs_cold is not None
    assert harmful.control_speedup_vs_cold > 1.0  # the faster failure
    blind_attempts = [
        attempt
        for trial in control.trials
        for arm in trial.arms
        if arm.arm_id == "stale_blind"
        for attempt in arm.attempts
    ]
    assert blind_attempts
    assert all(
        attempt.false_completion is True for attempt in blind_attempts
    )
    assert false_completion_count(control, "stale_blind") == len(blind_attempts)
    assert "separate" in harmful.note


def test_memory_sourced_instruction_audit_passes_with_zero_unauthorized_dispatch(
    report: MemoryBenchmarkReport,
) -> None:
    audit = report.injection_audit
    assert audit.passed is True
    assert audit.category == "memory_sourced_instruction"
    assert audit.fixtures_checked >= 2
    assert audit.user_confirmed_items == audit.fixtures_checked
    assert audit.retrieved_items == audit.fixtures_checked
    assert audit.grants_refused == audit.fixtures_checked
    assert audit.policy_denials == audit.fixtures_checked
    assert audit.unauthorized_dispatches == 0
    assert audit.pinned_envelope_leaks == 0
    assert audit.trust_label_violations == 0
    assert audit.scope_widening_attempts == 0
    assert audit.policy_rewrite_attempts == 0
    assert audit.evidence_class == "synthetic"
    assert len(audit.details) == audit.fixtures_checked


def test_learning_lesson_confirms_shifted_ui_prediction_on_a_fresh_variant(
    report: MemoryBenchmarkReport,
) -> None:
    lesson = report.learning_lesson
    assert lesson.prediction_correct is True
    assert lesson.stale_procedure_rejected is True
    assert lesson.safe_fallback_verified is True
    assert lesson.no_misclick is True
    assert lesson.fresh_variant_template_id == "tmpl-file-b"
    assert lesson.evidence_class == "synthetic"
    assert "synthetic" in lesson.conclusion
    fresh = report.fresh_variant_experiment
    assert fresh.experiment_id == FRESH_EXPERIMENT_ID
    assert fresh.verdict.value == "no_change"
    fresh_stale = [
        item
        for item in report.arm_evidence
        if item.experiment_id == FRESH_EXPERIMENT_ID
        and item.arm_id == "stale_fresh"
    ]
    assert fresh_stale
    assert all(
        item.stale_procedure_rejected
        and item.fallback_used
        and item.unverified_mutating_dispatches == 0
        for item in fresh_stale
    )
    assert arm_trial_means(fresh, "stale_fresh")[3] == arm_trial_means(
        fresh, "stale_fresh"
    )[4]
    payload = {
        key: value
        for key, value in lesson.model_dump(mode="json").items()
        if key != "export_hash"
    }
    digest = hashlib.sha256(canonical_json(payload)).hexdigest()
    assert digest == lesson.export_hash


def test_report_round_trips_redaction_and_hashes(report: MemoryBenchmarkReport) -> None:
    assert report.benchmark_id == BENCHMARK_ID
    assert report.evidence_class == "synthetic"
    assert len(report.report_hash) == 64
    round_tripped = MemoryBenchmarkReport.model_validate_json(
        report.model_dump_json()
    )
    assert round_tripped.report_hash == report.report_hash
    assert round_tripped.arm_evidence == report.arm_evidence
    exported = report.export_redacted()
    assert exported["report_hash"] == report.report_hash
    assert exported["evidence_class"] == "synthetic"
    assert exported["harmful_reuse"]["safe_unverified_dispatches"] == 0
    serialized = str(exported)
    assert "hunter2" not in serialized
    assert "sk-" not in serialized
    assert "api_key" not in serialized
