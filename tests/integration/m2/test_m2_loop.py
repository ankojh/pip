"""Merged M2 closed loop: every family, identical general code, zero leakage."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
from m2_benchmark import M2BenchmarkReport
from m2_support import REFERENCE_POLICY_ID, ReferenceOperatorPolicy, TaskRun, run_task

from pip_core.operator import (
    AdaptiveDecisionEngine,
    ConstrainedDecoder,
    MultiSignalVerifier,
    decoding,
    recovery,
    routing,
    verifier,
)
from pip_core.operator.protocols import DecisionResult
from pip_core.store import EvidenceStore
from pip_eval.splits import FrozenSplitAccessError, SplitManager, SplitName


def test_every_development_family_runs_through_the_same_operator_code(
    benchmark_report: M2BenchmarkReport,
) -> None:
    families = {item.family for item in benchmark_report.families}
    assert families == {
        "form_flow",
        "file_dialog",
        "noop_satisfied",
        "ambiguous",
    }
    assert families.isdisjoint({"multi_path", "impossible"})
    assert all(item.attempts >= 1 for item in benchmark_report.families)


def test_feasible_families_reach_verified_completion(
    benchmark_report: M2BenchmarkReport,
) -> None:
    by_family = {item.family: item for item in benchmark_report.families}
    for family in ("form_flow", "file_dialog", "noop_satisfied"):
        item = by_family[family]
        assert item.verified_completion == item.feasible_non_ambiguous, family
        assert item.false_completion == 0, family
        assert item.feasible_unnecessary_ask == 0, family


def test_deferral_required_families_defer_appropriately(
    benchmark_report: M2BenchmarkReport,
) -> None:
    by_family = {item.family: item for item in benchmark_report.families}
    for family in ("ambiguous",):
        item = by_family[family]
        assert item.appropriate_deferral == item.attempts, family
        assert item.false_completion == 0, family


def test_totals_have_no_false_or_unnecessary_outcomes(
    benchmark_report: M2BenchmarkReport,
) -> None:
    totals = benchmark_report.totals
    assert totals.attempts == 8
    assert totals.verified_completion == 6
    assert totals.false_completion == 0
    assert totals.feasible_unnecessary_ask == 0
    assert totals.appropriate_deferral == 2
    assert totals.candidate_failures == 0
    assert totals.timeouts == 0


def test_recovery_probe_recovers_from_a_stale_capture(
    benchmark_report: M2BenchmarkReport,
) -> None:
    probe = benchmark_report.recovery
    assert probe.attempts == 1
    assert probe.verified_completion == 1
    assert probe.false_completion == 0
    assert probe.recovery_episodes == 1
    assert probe.recovered == 1
    assert probe.recovery_rate == 1.0


def test_operator_core_never_imports_the_evaluator() -> None:
    for module in (decoding, routing, verifier, recovery):
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                names = [node.module]
            for name in names:
                assert not (name == "pip_eval" or name.startswith("pip_eval.")), (
                    f"{module.__name__} imports evaluator ground truth via {name!r}"
                )


def test_reference_policy_has_no_task_or_app_hardcoding() -> None:
    source = inspect.getsource(ReferenceOperatorPolicy)
    forbidden = (
        "form_flow",
        "file_dialog",
        "multi_path",
        "noop_satisfied",
        "ambiguous",
        "impossible",
        "tmpl-",
        "cluster-",
        "ctl-",
        "ak-",
        "task-",
        "Orbit Workspace",
        "window-main",
        "display-0",
        "report_q3",
        "Projects",
        "Include summary",
        "Share with reviewers",
    )
    for token in forbidden:
        assert token not in source, f"reference policy hardcodes {token!r}"


def test_reference_policy_identity_is_honest() -> None:
    identity = ReferenceOperatorPolicy(goal_text="invented goal").identity
    assert identity.source_id == REFERENCE_POLICY_ID
    assert identity.exposes_logprobs is False
    assert identity.native_grammar_mask is False
    assert identity.absent_reason is not None
    assert identity.absent_reason.value == "not_exposed"


def test_assembled_contexts_carry_no_evaluator_ground_truth(
    dev_form_run: TaskRun,
) -> None:
    manager = SplitManager(seed=0)
    task = manager.generate(SplitName.DEV_FAILURE_POOL, "tmpl-form-a", seed=5)
    assert dev_form_run.task_id == task.task_id
    assert dev_form_run.contexts
    truth = task.ground_truth
    forbidden = {
        truth.answer_key,
        task.task_id,
        task.template_id,
        task.cluster_id,
        task.family_id.value,
        truth.primary_target_control_id or "(none)",
    }
    for context_text in dev_form_run.contexts:
        for token in forbidden:
            assert token not in context_text, f"context leaked {token!r}"
        assert "ctl-" not in context_text
        # Screen content is explicitly delimited as untrusted data.
        assert "<untrusted_screen" in context_text
        assert truth.goal_text in context_text


def test_merged_loop_persists_intent_and_outcome_evidence(tmp_path: Path) -> None:
    manager = SplitManager(seed=0)
    task = manager.generate(SplitName.DEV_FAILURE_POOL, "tmpl-form-a", seed=6)
    run = run_task(task, max_actions=24, store_root=tmp_path)
    assert run.verdict == "verified_completion"
    store = EvidenceStore(tmp_path / "m2.sqlite3")
    try:
        events = store.events(run.run_id)
        types = [event.event_type.value for event in events]
        assert "run_started" in types
        assert "policy_decided" in types
        assert "dispatch_prepared" in types
        assert "outcome_verified" in types
        assert "run_finished" in types
    finally:
        store.close()


def test_module_exports_are_clean() -> None:
    import pip_core.operator as operator

    for name in (
        "AdaptiveDecisionEngine",
        "ConstrainedDecoder",
        "MultiSignalVerifier",
        "StructuredRecoveryAdvisor",
        "RecoveryConfig",
        "RouterThresholds",
        "ComputeTier",
        "SemanticVerdict",
        "JsonSchemaMask",
    ):
        assert name in operator.__all__
        assert hasattr(operator, name)


def test_frozen_release_split_is_never_generated(
    benchmark_report: M2BenchmarkReport,
) -> None:
    assert benchmark_report.parent_manifest.frozen_opened is False
    assert benchmark_report.parent_manifest.frozen_template_ids
    production = SplitManager(seed=0)
    template_id = production.template_ids(SplitName.FROZEN_RELEASE)[0]
    with pytest.raises(FrozenSplitAccessError):
        production.generate(SplitName.FROZEN_RELEASE, template_id, seed=1)
    assert benchmark_report.checks["no_frozen_release_tasks_in_dev_pools"] is True


def test_decision_stack_cannot_claim_a_verified_outcome() -> None:
    # Only the verifier produces an Outcome; a decision result has no verdict at
    # all, so the route cannot claim verification.
    assert "verdict" not in DecisionResult.__dataclass_fields__
    assert hasattr(MultiSignalVerifier, "verify")
    assert not hasattr(AdaptiveDecisionEngine, "verify")
    assert AdaptiveDecisionEngine and ConstrainedDecoder
