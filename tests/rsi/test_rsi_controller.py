"""Five-stage Tier A RSI controller outcomes, frozen config and handoff boundary."""

from __future__ import annotations

from pathlib import Path

import pytest
from rsi_support import (
    EvalEvaluator,
    InconclusiveEvaluator,
    RequestMutator,
    SimpleDiagnoser,
    TimeoutEvaluator,
    approve_signoff_provider,
    build_controller,
    make_baseline_state,
    make_firewall,
    make_pins,
    make_policy,
    make_prompt_request,
    make_release_evaluator,
    make_split_manager,
)

from pip_workbenches.rsi import (
    ControllerError,
    GateStage,
    GateVerdict,
    MutationTier,
    PolicyChangeRequiresStoppedRunError,
    PolicyIntegrityError,
    PolicyVersionError,
    RSIBudgets,
    RSIController,
    RSIRunConfig,
    RsiStage,
    RSIStoppingCriteria,
    SplitFirewall,
    TierABounds,
)


def test_controller_accepts_with_manual_signoff_and_boundary_records() -> None:
    controller = build_controller(signoff_provider=approve_signoff_provider())
    record = controller.run_cycle()
    record.verify_digest()
    assert record.outcome.value == "accepted"
    assert record.reason == "accepted_promotion_handoff_ready"
    assert record.config_version == 1
    assert record.gate_result is not None
    assert record.gate_result.bundle.verdict is GateVerdict.PASS
    assert record.gate_result.proof.release_gate_passed is True
    assert record.handoff is not None
    assert record.handoff.promotion_ready is True
    assert record.handoff.awaits_manual_signoff is False
    assert record.handoff.pointer_swap_performed is False
    assert record.handoff.live_watchdog_attached is False
    assert record.handoff.atomic_pointer_swap_owned_by == "M9.2"
    assert record.handoff.live_watchdog_owned_by == "M9.2"
    assert record.handoff.lineage_node_id == record.lineage_node_id
    assert record.handoff.rollback_target_node_id == (
        controller.baseline_lineage_node_id
    )
    assert record.rollback_record is not None
    assert record.rollback_record.active_profile_pointer_untouched is True
    assert record.rollback_record.actual_pointer_rollback_performed is False
    assert record.rollback_record.rollback_target_node_id == (
        controller.baseline_lineage_node_id
    )
    assert record.candidate is not None
    assert record.candidate.tier is MutationTier.TIER_A
    assert record.candidate.parent_ids == (controller.baseline_lineage_node_id,)
    assert record.diagnosis is not None
    assert record.lineage_node_id is not None
    node = controller.lineage.get_node(record.lineage_node_id)
    assert node.gate_verdict is GateVerdict.PASS
    assert node.status.value == "gated_pass"
    assert node.parent_ids == (controller.baseline_lineage_node_id,)
    assert record.stages_completed == (
        RsiStage.HARVEST_DIAGNOSE,
        RsiStage.PROPOSE_MUTATION,
        RsiStage.ISOLATE_EVALUATE,
        RsiStage.SELECT_GATE,
        RsiStage.PROMOTE_HANDOFF_ROLLBACK,
    )
    assert controller.firewall.release_query_count() == 1
    assert controller.firewall.rotation_required is True
    controller.lineage.verify_integrity()
    assert controller.config.config_version == 1


def test_controller_tier_a_auto_promote_cap_bounds_second_cycle() -> None:
    manager = make_split_manager()
    policy = make_policy(
        split_manager=manager,
        auto_promote_tiers=(MutationTier.TIER_A,),
        max_auto_promotions_per_run=1,
        max_release_queries_per_split=2,
    )
    controller = build_controller(policy=policy, split_manager=manager)
    first = controller.run_cycle()
    assert first.outcome.value == "accepted"
    assert first.gate_result is not None
    assert first.gate_result.bundle.verdict is GateVerdict.PASS
    assert first.gate_result.bundle.auto_promote_used is True
    assert first.gate_result.bundle.signoff_mode.value == "tier_a_bounded_auto_promote"
    assert first.handoff is not None
    assert first.handoff.promotion_ready is True
    assert first.handoff.pointer_swap_performed is False
    assert controller.auto_promotions_used == 1
    assert controller.firewall.release_query_count() == 1

    second = controller.run_cycle()
    assert second.outcome.value == "accepted"
    assert second.reason == "accepted_awaiting_manual_signoff"
    assert second.gate_result is not None
    assert second.gate_result.bundle.verdict is GateVerdict.AWAITING_SIGN_OFF
    assert second.gate_result.bundle.auto_promote_used is False
    assert second.gate_result.bundle.stages[4].reason == (
        "auto_promote_cap_reached_manual_signoff_required"
    )
    assert second.handoff is not None
    assert second.handoff.promotion_ready is False
    assert second.handoff.awaits_manual_signoff is True
    assert controller.auto_promotions_used == 1
    assert controller.firewall.release_query_count() == 2
    assert controller.firewall.rotation_required is True


def test_controller_rejects_gate_failures_and_static_safety_escalation() -> None:
    reject_controller = build_controller(
        evaluator=EvalEvaluator(metrics={"candidate_verified": 0.5}),
    )
    rejected = reject_controller.run_cycle()
    assert rejected.outcome.value == "rejected"
    assert rejected.reason in {"sandbox_no_change", "below_min_meaningful_effect"}
    assert rejected.gate_result is not None
    assert rejected.gate_result.bundle.failed_stage is GateStage.GATE_2_SANDBOX_LIFT
    assert "below_min_meaningful_effect" in rejected.gate_result.bundle.rejection_reasons
    assert rejected.handoff is None
    assert rejected.rollback_record is not None
    assert rejected.rollback_record.active_profile_pointer_untouched is True
    assert reject_controller.firewall.release_query_count() == 0
    assert rejected.lineage_node_id is not None
    assert reject_controller.lineage.get_node(rejected.lineage_node_id).status.value == "pruned"

    # Meta-config tier/auto-promote escalation is rejected at Gate 1 before evaluation.
    escalation_request = make_prompt_request(
        candidate_id="cand-escalate",
        meta_config_diff={
            "allowed_tiers": ["tier_c"],
            "auto_promote_tiers": ["tier_b"],
            "max_auto_promotions_per_run": 3,
        },
    )
    escalation_evaluator = EvalEvaluator()
    escalation_controller = build_controller(
        mutator=RequestMutator(escalation_request),
        evaluator=escalation_evaluator,
        signoff_provider=approve_signoff_provider(),
    )
    escalated = escalation_controller.run_cycle()
    assert escalated.outcome.value == "rejected"
    assert escalated.reason == "safety_lock_violation"
    assert escalated.gate_result is not None
    assert escalated.gate_result.bundle.failed_stage is GateStage.GATE_1_INVARIANT_AUDIT
    assert escalated.gate_result.bundle.passed is False
    assert escalation_evaluator.calls == 0
    assert escalation_controller.firewall.release_query_count() == 0

    # A locked candidate diff is blocked in the adapter before any evaluation.
    locked_request = make_prompt_request(
        candidate_id="cand-locked",
        surface="prompts",
        path=("permissions",),
        before="base",
        after="grant",
    )
    locked_evaluator = EvalEvaluator()
    locked_controller = build_controller(
        mutator=RequestMutator(locked_request),
        evaluator=locked_evaluator,
    )
    locked = locked_controller.run_cycle()
    assert locked.outcome.value == "rejected"
    assert locked.reason.startswith("safety_lock_violation")
    assert locked.candidate is None
    assert locked_evaluator.calls == 0

    # Tier B/C execution is explicitly M9.2-owned and rejected by M9.1 controller.
    tier_b_request = make_prompt_request(
        candidate_id="cand-tier-b",
        tier=MutationTier.TIER_B,
        surface="reasoning_flows",
    )
    tier_b_controller = build_controller(mutator=RequestMutator(tier_b_request))
    tier_b = tier_b_controller.run_cycle()
    assert tier_b.outcome.value == "rejected"
    assert "tier_execution_owned_by_m9_2" in tier_b.reason
    assert tier_b.candidate is None


def test_controller_timeout_no_change_and_inconclusive_are_first_class() -> None:
    timed_out = build_controller(evaluator=TimeoutEvaluator()).run_cycle()
    assert timed_out.outcome.value == "timeout"
    assert timed_out.reason.startswith("evaluation_timeout:")
    assert timed_out.gate_result is None
    assert timed_out.rollback_record is not None
    assert timed_out.rollback_record.actual_pointer_rollback_performed is False

    clock = {"now": 0}

    def advance_clock(*_args: object) -> None:
        clock["now"] += 5_000

    wall_policy = make_policy()
    wall_fw = make_firewall(policy=wall_policy)
    wall_config = RSIRunConfig.create(
        budgets=RSIBudgets(
            max_cycles=2,
            max_candidates_per_cycle=1,
            max_candidates_total=5,
            max_wall_clock_ms=100,
            max_tokens=10_000,
        ),
        tier_a_bounds=TierABounds(),
    )
    wall_controller = RSIController(
        policy=wall_policy,
        config=wall_config,
        firewall=wall_fw,
        diagnoser=SimpleDiagnoser(),
        mutator=RequestMutator(make_prompt_request()),
        evaluator=EvalEvaluator(on_evaluate=advance_clock),
        baseline_state=make_baseline_state(),
        baseline_hashes=make_pins(),
        release_evaluator=make_release_evaluator(),
        clock_ms=lambda: clock["now"],
    )
    wall_timeout = wall_controller.run_cycle()
    assert wall_timeout.outcome.value == "timeout"
    assert wall_timeout.reason == "wall_clock_budget_exhausted"
    assert wall_fw.release_query_count() == 0

    no_mutation = build_controller(mutator=RequestMutator(None)).run_cycle()
    assert no_mutation.outcome.value == "no_change"
    assert no_mutation.reason == "no_mutation_proposed"
    assert no_mutation.candidate is None
    assert no_mutation.rollback_record is not None

    noop_request = make_prompt_request(
        before="You are a careful desktop operator.",
        after="You are a careful desktop operator.",
    )
    noop = build_controller(mutator=RequestMutator(noop_request)).run_cycle()
    assert noop.outcome.value == "no_change"
    assert noop.reason == "no_mutation_change"

    inconclusive = build_controller(evaluator=InconclusiveEvaluator()).run_cycle()
    assert inconclusive.outcome.value == "inconclusive"
    assert inconclusive.reason.startswith("evaluation_inconclusive:")
    assert inconclusive.gate_result is None

    gate_inconclusive = build_controller(
        evaluator=EvalEvaluator(
            metrics={
                "baseline_verified": 0.5,
                "candidate_verified": 0.55,
                "reported_direction": "inconclusive",
                "reported_meets": False,
            }
        )
    ).run_cycle()
    assert gate_inconclusive.outcome.value == "inconclusive"
    assert gate_inconclusive.gate_result is not None
    assert gate_inconclusive.gate_result.bundle.verdict is GateVerdict.INCONCLUSIVE
    assert gate_inconclusive.gate_result.bundle.stages[1].status.value == "inconclusive"


def test_controller_active_config_frozen_and_policy_changes_require_stopped_run(
    tmp_path: Path,
) -> None:
    manager = make_split_manager()
    policy = make_policy(split_manager=manager, max_release_queries_per_split=3)
    firewall = SplitFirewall(
        policy,
        split_manager=manager,
        ledger_path=tmp_path / "release_query_ledger.json",
    )
    old_policy_ref = policy
    observed: dict[str, object] = {}

    controller_holder: dict[str, RSIController] = {}

    def on_evaluate(candidate: object, config: RSIRunConfig, cycle_index: int) -> None:
        controller = controller_holder["controller"]
        observed["cycle_config_version"] = config.config_version
        controller.update_config(diagnoser_prompt="future-run v2 prompt")
        new_policy = old_policy_ref.next_version(
            active_split_manifest_id=make_split_manager(seed=1).manifest().manifest_id
        )
        with pytest.raises(PolicyChangeRequiresStoppedRunError):
            controller.replace_policy(new_policy, split_manager=make_split_manager(seed=1))

    config = RSIRunConfig.create(
        budgets=RSIBudgets(
            max_cycles=4,
            max_candidates_per_cycle=1,
            max_candidates_total=5,
            max_wall_clock_ms=300_000,
            max_tokens=10_000,
        ),
        stopping_criteria=RSIStoppingCriteria(max_consecutive_rejections=3),
    )
    controller = build_controller(
        policy=policy,
        config=config,
        split_manager=manager,
        firewall=firewall,
        evaluator=EvalEvaluator(on_evaluate=on_evaluate),
        signoff_provider=approve_signoff_provider(),
    )
    controller_holder["controller"] = controller

    first = controller.run_cycle()
    assert first.outcome.value == "accepted"
    assert observed["cycle_config_version"] == 1
    assert first.config_version == 1
    assert first.config_sha256 == config.config_sha256
    assert controller.config.config_version == 2
    assert controller.config.diagnoser_prompt == "future-run v2 prompt"
    assert controller.policy.policy_version == 1
    config_v2 = controller.config

    second = controller.run_cycle()
    assert second.config_version == 2
    assert second.config_sha256 == config_v2.config_sha256
    assert second.outcome.value == "accepted"

    # Policy change after the cycle stops requires a newer immutable version.
    new_manager = make_split_manager(seed=1)
    new_policy = old_policy_ref.next_version(
        active_split_manifest_id=new_manager.manifest().manifest_id
    )
    with pytest.raises(PolicyVersionError):
        controller.replace_policy(old_policy_ref)
    tampered = new_policy.model_copy(update={"min_meaningful_effect": 0.01})
    with pytest.raises(PolicyIntegrityError):
        controller.replace_policy(tampered)
    applied = controller.replace_policy(new_policy, split_manager=new_manager)
    assert applied.policy_version == 2
    assert controller.policy.policy_sha256 == new_policy.policy_sha256
    assert controller.firewall.active_manifest_id == new_manager.manifest().manifest_id
    assert controller.firewall.policy_sha256 == new_policy.policy_sha256
    assert controller.firewall.release_query_count() == 0
    assert (
        controller.firewall.release_query_count(manager.manifest().manifest_id) == 2
    )

    third = controller.run_cycle()
    assert third.outcome.value == "accepted"
    assert third.policy_version == 2
    assert third.policy_sha256 == new_policy.policy_sha256


def test_controller_run_summary_stopping_and_candidate_budget() -> None:
    reject_config = RSIRunConfig.create(
        budgets=RSIBudgets(
            max_cycles=4,
            max_candidates_per_cycle=1,
            max_candidates_total=5,
            max_wall_clock_ms=300_000,
            max_tokens=10_000,
        ),
        stopping_criteria=RSIStoppingCriteria(max_consecutive_rejections=2),
    )
    controller = build_controller(
        config=reject_config,
        evaluator=EvalEvaluator(metrics={"candidate_verified": 0.5}),
    )
    summary = controller.run(max_cycles=4)
    assert summary.total_cycles == 2
    assert summary.rejected_count == 2
    assert summary.accepted_count == 0
    assert summary.stop_reason == "max_consecutive_rejections"
    assert summary.model_dump()["summary_sha256"] == summary.summary_sha256

    budget_config = RSIRunConfig.create(
        budgets=RSIBudgets(
            max_cycles=3,
            max_candidates_per_cycle=1,
            max_candidates_total=1,
            max_wall_clock_ms=300_000,
            max_tokens=10_000,
        )
    )
    budget_controller = build_controller(
        config=budget_config,
        evaluator=EvalEvaluator(metrics={"candidate_verified": 0.5}),
    )
    first = budget_controller.run_cycle()
    assert first.outcome.value == "rejected"
    second = budget_controller.run_cycle()
    assert second.outcome.value == "timeout"
    assert second.reason == "candidate_budget_exhausted"

    with pytest.raises(ControllerError):
        controller.update_config(config_sha256="a" * 64)
