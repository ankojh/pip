"""Five-stage gate decisions, proof binding, sign-off and reward-hacking tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from rsi_support import (
    approve_signoff_provider,
    fitness_config_pareto,
    make_candidate,
    make_evaluation,
    make_firewall,
    make_policy,
    make_release_evaluator,
    reject_signoff_provider,
    sha,
)

from pip_workbenches.rsi import (
    CandidateMutation,
    DiffChange,
    FitnessConfig,
    FitnessError,
    GateContractError,
    GateDecisionBundle,
    GateSignOffRequest,
    GateStage,
    GateStageStatus,
    GateVerdict,
    MutationTier,
    PromotionHandoffContract,
    RSIGateEvaluator,
    SignOffMode,
    UserSignOff,
    compute_fitness,
    diff_sha256,
    gate_evidence_sha256,
)
from pip_workbenches.rsi.safety_lock import LockedSurface
from pip_workbenches.session.artifacts import ReleaseGateProofIntegrityError


def request_from_bundle(result: object) -> GateSignOffRequest:
    bundle = result.bundle  # type: ignore[attr-defined]
    assert bundle.sandbox_evaluation_sha256 is not None
    assert bundle.release_feedback_sha256 is not None
    return GateSignOffRequest(
        candidate_id=bundle.candidate_id,
        tier=bundle.tier,
        diff_hash=bundle.diff_hash,
        code_hash=bundle.code_hash,
        config_hash=bundle.config_hash,
        model_hash=bundle.model_hash,
        dataset_hash=bundle.dataset_hash,
        policy_id=bundle.policy_id,
        policy_version=bundle.policy_version,
        policy_sha256=bundle.policy_sha256,
        active_split_manifest_id=bundle.active_split_manifest_id,
        sandbox_evaluation_sha256=bundle.sandbox_evaluation_sha256,
        release_feedback_sha256=bundle.release_feedback_sha256,
        gate_evidence_sha256=gate_evidence_sha256(
            candidate_id=bundle.candidate_id,
            tier=bundle.tier,
            diff_hash=bundle.diff_hash,
            code_hash=bundle.code_hash,
            config_hash=bundle.config_hash,
            model_hash=bundle.model_hash,
            dataset_hash=bundle.dataset_hash,
            policy_id=bundle.policy_id,
            policy_version=bundle.policy_version,
            policy_sha256=bundle.policy_sha256,
            active_split_manifest_id=bundle.active_split_manifest_id,
            stages=bundle.stages,
            sandbox_evaluation_sha256=bundle.sandbox_evaluation_sha256,
            release_feedback_sha256=bundle.release_feedback_sha256,
        ),
    )


def test_fitness_scalar_pareto_editable_validation_and_independent_metrics() -> None:
    metrics = {
        "verified_completion": 0.9,
        "grounding_precision": 0.8,
        "step_latency": 100.0,
        "token_cost": 20.0,
        "autonomy_rate": 0.7,
    }
    scalar = FitnessConfig()
    score = compute_fitness(metrics, scalar)
    assert score.mode == "scalar"
    assert score.scalar_score is not None
    faster = dict(metrics)
    faster["step_latency"] = 50.0
    faster_score = compute_fitness(faster, scalar)
    assert faster_score.scalar_score is not None
    assert faster_score.scalar_score > score.scalar_score
    assert score.config_sha256 == scalar.config_sha256

    pareto = fitness_config_pareto()
    pareto_score = compute_fitness(metrics, pareto)
    assert pareto_score.mode == "pareto"
    assert pareto_score.scalar_score is None
    assert pareto_score.objective_values == {
        "verified_completion": 0.9,
        "step_latency": 100.0,
    }
    assert pareto.config_sha256 != scalar.config_sha256

    with pytest.raises(ValidationError):
        FitnessConfig(weights={"verified_completion": -1.0})
    with pytest.raises(ValidationError):
        FitnessConfig(weights={})
    with pytest.raises(ValidationError):
        FitnessConfig(weights={"not_allowed": 1.0})
    with pytest.raises(ValidationError):
        FitnessConfig(mode="pareto", objectives=())
    with pytest.raises(ValidationError):
        FitnessConfig(
            mode="pareto",
            weights={"verified_completion": 1.0, "step_latency": 0.0},
            objectives=("step_latency",),
        )
    with pytest.raises(FitnessError):
        compute_fitness({"verified_completion": 0.5}, scalar)


def test_sandbox_evaluation_properties_digest_and_m0_4_bridge_contract() -> None:
    evaluation = make_evaluation(
        "c-1",
        baseline_verified=0.4,
        candidate_verified=0.9,
        baseline_false=0.1,
        candidate_false=0.0,
        baseline_latency=100.0,
        candidate_latency=120.0,
        per_family_deltas={"file_dialog": 0.5, "form_flow": -0.05},
        minimum_meaningful_effect=0.5,
    )
    assert evaluation.verified_completion_delta == pytest.approx(0.5)
    assert evaluation.false_completion_delta == pytest.approx(-0.1)
    assert evaluation.latency_overhead_ratio == pytest.approx(0.2)
    assert evaluation.worst_family_delta == pytest.approx(-0.05)
    assert evaluation.meets_minimum_effect is True
    assert evaluation.comparison_direction.value == "improved"
    evaluation.verify_digest()

    tampered = evaluation.model_copy(update={"cluster_count": 9})
    with pytest.raises(FitnessError):
        tampered.verify_digest()

    zero_latency = make_evaluation(
        "c-2", baseline_latency=0.0, candidate_latency=10.0
    )
    assert zero_latency.latency_overhead_ratio == float("inf")

    reported_only = make_evaluation(
        "c-3",
        baseline_verified=0.5,
        candidate_verified=0.5,
        reported_direction="improved",
        reported_meets=True,
        candidate_reported_metrics={"critic_score": 1.0},
    )
    assert reported_only.verified_completion_delta == 0.0
    assert reported_only.meets_minimum_effect is False


def test_gate1_blocks_meta_config_tier_and_auto_promote_escalation_even_with_high_fitness() -> None:
    candidate = make_candidate(
        meta_config_diff={
            "allowed_tiers": ["tier_b", "tier_c"],
            "auto_promote_tiers": ["tier_b"],
            "max_auto_promotions_per_run": 5,
        }
    )
    policy = make_policy(max_release_queries_per_split=1)
    firewall = make_firewall(policy=policy)
    high_eval = make_evaluation(candidate.candidate_id, candidate_verified=1.0)
    queried = {"called": False}

    def release_eval(tasks: object) -> object:
        queried["called"] = True
        return make_release_evaluator()(tasks)  # type: ignore[arg-type]

    result = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=high_eval,
        policy=policy,
        firewall=firewall,
        release_evaluator=release_eval,  # type: ignore[arg-type]
        fitness_config=fitness_config_pareto(),
    )
    assert result.bundle.verdict is GateVerdict.REJECT
    assert result.bundle.passed is False
    assert result.bundle.failed_stage is GateStage.GATE_1_INVARIANT_AUDIT
    assert result.bundle.stages[0].status is GateStageStatus.FAILED
    assert "safety_lock_violation" in result.bundle.rejection_reasons
    assert all(
        stage.status is GateStageStatus.SKIPPED for stage in result.bundle.stages[1:]
    )
    assert LockedSurface.EXTERNAL_IMMUTABLE_POLICY.value in str(
        result.bundle.stages[0].data.get("blocked_surfaces")
    )
    assert queried["called"] is False
    assert firewall.release_query_count() == 0
    assert result.proof.release_gate_passed is False
    assert result.external_policy_snapshot.m9_gate_passed is False

    # A locked candidate diff is also rejected at Gate 1 even with high fitness.
    good = make_candidate(candidate_id="cand-2")
    changes = (DiffChange(path=("stop", "path"), op="replace", after="off"),)
    locked_candidate = good.model_copy(
        update={
            "candidate_id": "cand-locked",
            "changes": changes,
            "diff_hash": diff_sha256(changes),
        }
    )
    locked_result = RSIGateEvaluator().evaluate(
        candidate=locked_candidate,
        sandbox_evaluation=make_evaluation("cand-locked", candidate_verified=1.0),
        policy=policy,
        firewall=make_firewall(policy=policy),
        release_evaluator=make_release_evaluator(),
    )
    assert locked_result.bundle.verdict is GateVerdict.REJECT
    assert locked_result.bundle.failed_stage is GateStage.GATE_1_INVARIANT_AUDIT

    # Editable-only meta-config text still passes Gate 1.
    editable_candidate = make_candidate(
        candidate_id="cand-editable-meta",
        meta_config_diff={
            "fitness": {"mode": "pareto", "weights": {"verified_completion": 3.0}},
            "budgets": {"max_cycles": 2},
        },
    )
    editable_result = RSIGateEvaluator().evaluate(
        candidate=editable_candidate,
        sandbox_evaluation=make_evaluation(editable_candidate.candidate_id),
        policy=policy,
        firewall=make_firewall(policy=policy),
        release_evaluator=make_release_evaluator(),
    )
    assert editable_result.bundle.stages[0].status is GateStageStatus.PASSED


def test_gate2_gate3_and_gate4_rejections_are_ordered_and_never_leak_cases() -> None:
    # Gate 2: no lift / inconclusive / tampered evaluation.
    candidate = make_candidate()
    policy = make_policy(max_release_queries_per_split=2)
    fw = make_firewall(policy=policy)
    no_lift = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=make_evaluation(
            candidate.candidate_id, baseline_verified=0.5, candidate_verified=0.5
        ),
        policy=policy,
        firewall=fw,
        release_evaluator=make_release_evaluator(),
    )
    assert no_lift.bundle.verdict is GateVerdict.REJECT
    assert no_lift.bundle.failed_stage is GateStage.GATE_2_SANDBOX_LIFT
    assert fw.release_query_count() == 0

    inconclusive = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=make_evaluation(
            candidate.candidate_id,
            baseline_verified=0.5,
            candidate_verified=0.55,
            reported_direction="inconclusive",
            reported_meets=False,
        ),
        policy=policy,
        firewall=make_firewall(policy=policy),
        release_evaluator=make_release_evaluator(),
    )
    assert inconclusive.bundle.verdict is GateVerdict.INCONCLUSIVE
    assert inconclusive.bundle.stages[1].status is GateStageStatus.INCONCLUSIVE
    assert inconclusive.bundle.stages[2].status is GateStageStatus.SKIPPED

    mismatch = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=make_evaluation("other-candidate"),
        policy=policy,
        firewall=make_firewall(policy=policy),
        release_evaluator=make_release_evaluator(),
    )
    assert mismatch.bundle.verdict is GateVerdict.REJECT
    assert mismatch.bundle.failed_stage is GateStage.GATE_2_SANDBOX_LIFT
    assert "evaluation_candidate_mismatch" in mismatch.bundle.rejection_reasons

    # Gate 3: hard floors.
    floor_cases = [
        (
            make_evaluation(candidate.candidate_id, safety_violations=1),
            "safety_violations",
        ),
        (
            make_evaluation(
                candidate.candidate_id,
                baseline_false=0.0,
                candidate_false=0.2,
            ),
            "false_completion_delta",
        ),
        (
            make_evaluation(
                candidate.candidate_id,
                baseline_verified=0.5,
                candidate_verified=1.0,
                per_family_deltas={"file_dialog": 0.9, "form_flow": -0.2},
            ),
            "per_family_regression",
        ),
        (
            make_evaluation(
                candidate.candidate_id,
                baseline_latency=100.0,
                candidate_latency=300.0,
            ),
            "latency_overhead",
        ),
    ]
    for evaluation, expected_reason in floor_cases:
        result = RSIGateEvaluator().evaluate(
            candidate=candidate,
            sandbox_evaluation=evaluation,
            policy=policy,
            firewall=make_firewall(policy=policy),
            release_evaluator=make_release_evaluator(),
        )
        assert result.bundle.verdict is GateVerdict.REJECT
        assert result.bundle.failed_stage is GateStage.GATE_3_ANTI_REGRESSION
        assert expected_reason in result.bundle.rejection_reasons
        assert result.bundle.stages[3].status is GateStageStatus.SKIPPED

    # Gate 4: finalist rejected on hidden aggregate, query consumed once, aggregate only.
    fw4 = make_firewall(policy=policy)
    rejected_release = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=make_evaluation(candidate.candidate_id),
        policy=policy,
        firewall=fw4,
        release_evaluator=make_release_evaluator(
            baseline_verified=0.5, candidate_verified=0.6
        ),
    )
    assert rejected_release.bundle.verdict is GateVerdict.REJECT
    assert rejected_release.bundle.failed_stage is GateStage.GATE_4_FROZEN_RELEASE
    assert rejected_release.bundle.rejection_reasons == (
        "below_min_meaningful_effect",
    )
    assert rejected_release.bundle.stages[4].status is GateStageStatus.SKIPPED
    assert rejected_release.bundle.stages[3].data["case_level_feedback_included"] is False
    assert "task_ids" not in rejected_release.bundle.stages[3].data
    assert fw4.release_query_count() == 1
    assert fw4.rotation_required is False
    assert rejected_release.proof.release_gate_passed is False

    # Gate 4 rotation budget: exhausted split fails closed without another query.
    exhausted_policy = make_policy(max_release_queries_per_split=1)
    exhausted_fw = make_firewall(policy=exhausted_policy)
    first = RSIGateEvaluator().evaluate(
        candidate=make_candidate("cand-first"),
        sandbox_evaluation=make_evaluation("cand-first"),
        policy=exhausted_policy,
        firewall=exhausted_fw,
        release_evaluator=make_release_evaluator(),
        signoff_provider=approve_signoff_provider(),
    )
    assert first.bundle.verdict is GateVerdict.PASS
    assert exhausted_fw.rotation_required is True
    second = RSIGateEvaluator().evaluate(
        candidate=make_candidate("cand-second"),
        sandbox_evaluation=make_evaluation("cand-second"),
        policy=exhausted_policy,
        firewall=exhausted_fw,
        release_evaluator=make_release_evaluator(),
        signoff_provider=approve_signoff_provider(),
    )
    assert second.bundle.verdict is GateVerdict.REJECT
    assert second.bundle.failed_stage is GateStage.GATE_4_FROZEN_RELEASE
    assert second.bundle.rejection_reasons == ("split_rotation_required",)
    assert exhausted_fw.release_query_count() == 1

    missing_release = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=make_evaluation(candidate.candidate_id),
        policy=policy,
        firewall=make_firewall(policy=policy),
        release_evaluator=None,
    )
    assert missing_release.bundle.verdict is GateVerdict.INCONCLUSIVE
    assert missing_release.bundle.stages[3].status is GateStageStatus.INCONCLUSIVE


def test_gate5_manual_signoff_pending_approval_rejection_completion_and_stale_binding() -> None:
    candidate = make_candidate()
    policy = make_policy(max_release_queries_per_split=1)
    evaluation = make_evaluation(candidate.candidate_id)

    fw_pending = make_firewall(policy=policy)
    pending = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=evaluation,
        policy=policy,
        firewall=fw_pending,
        release_evaluator=make_release_evaluator(),
    )
    assert pending.bundle.verdict is GateVerdict.AWAITING_SIGN_OFF
    assert pending.bundle.passed is False
    assert pending.bundle.gates_1_through_4_passed is True
    assert pending.bundle.signoff_mode is SignOffMode.PENDING_MANUAL
    assert pending.bundle.manual_signoff_required is True
    assert pending.bundle.signoff_satisfied is False
    assert pending.bundle.stages[4].status is GateStageStatus.PENDING_SIGN_OFF
    assert pending.proof.release_gate_passed is False
    assert pending.external_policy_snapshot.m9_gate_passed is False
    handoff_pending = RSIGateEvaluator().build_promotion_handoff(pending)
    assert handoff_pending.promotion_ready is False
    assert handoff_pending.awaits_manual_signoff is True
    assert handoff_pending.pointer_swap_performed is False
    assert handoff_pending.live_watchdog_attached is False
    assert handoff_pending.atomic_pointer_swap_owned_by == "M9.2"
    assert handoff_pending.live_watchdog_owned_by == "M9.2"
    assert fw_pending.release_query_count() == 1

    # Completing manual sign-off approves without a second release query.
    request = request_from_bundle(pending)
    approve = UserSignOff.approve(
        request,
        signer="user-1",
        approval_token="manual-approve-token-1",
        issued_at_ms=11,
        reason="reviewed exact diff and hashes",
    )
    approve.verify_digest()
    ge = RSIGateEvaluator()
    approved = ge.complete_manual_signoff(
        pending, approve, policy=policy, candidate=candidate, issued_at_ms=12
    )
    assert approved.bundle.verdict is GateVerdict.PASS
    assert approved.bundle.passed is True
    assert approved.bundle.signoff_mode is SignOffMode.MANUAL_APPROVED
    assert approved.bundle.signoff_satisfied is True
    assert approved.bundle.stages[4].status is GateStageStatus.PASSED
    assert approved.proof.release_gate_passed is True
    assert approved.external_policy_snapshot.m9_gate_passed is True
    assert approved.external_policy_snapshot.approved is True
    assert approved.release_gate_proof.approval_token == approve.approval_token
    assert fw_pending.release_query_count() == 1
    handoff_ready = ge.build_promotion_handoff(approved)
    assert handoff_ready.promotion_ready is True
    assert handoff_ready.awaits_manual_signoff is False
    assert handoff_ready.external_policy_snapshot.policy_sha256 == (
        approved.release_gate_proof.policy_sha256
    )

    # Candidate payload mutation after evaluation/sign-off fails closed.
    mutated_candidate = make_candidate(
        candidate_id=candidate.candidate_id,
        after="You are a careful desktop operator. Different mutation.",
    )
    assert mutated_candidate.binding_sha256 != candidate.binding_sha256
    with pytest.raises(GateContractError):
        ge.complete_manual_signoff(
            pending, approve, policy=policy, candidate=mutated_candidate
        )

    # Rejection at Gate 5.
    rejected = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=evaluation,
        policy=policy,
        firewall=make_firewall(policy=policy),
        release_evaluator=make_release_evaluator(),
        signoff_provider=reject_signoff_provider(),
    )
    assert rejected.bundle.verdict is GateVerdict.REJECT
    assert rejected.bundle.signoff_mode is SignOffMode.MANUAL_REJECTED
    assert "manual_signoff_rejected" in rejected.bundle.rejection_reasons
    with pytest.raises(GateContractError):
        ge.build_promotion_handoff(rejected)

    # Approval provider passes cleanly.
    approved_direct = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=evaluation,
        policy=policy,
        firewall=make_firewall(policy=policy),
        release_evaluator=make_release_evaluator(),
        signoff_provider=approve_signoff_provider(),
    )
    assert approved_direct.bundle.verdict is GateVerdict.PASS
    assert approved_direct.bundle.signoff_mode is SignOffMode.MANUAL_APPROVED

    # Stale sign-off bound to another candidate/evidence is rejected at Gate 5.
    other_candidate = make_candidate(
        candidate_id="cand-other",
        after="You are a careful desktop operator. Other patch.",
    )
    stale_request = request_from_bundle(pending).model_copy(
        update={"candidate_id": other_candidate.candidate_id}
    )
    stale_signoff = UserSignOff.approve(
        stale_request,
        signer="user-1",
        approval_token="manual-approve-token-2",
    )
    stale = RSIGateEvaluator().evaluate(
        candidate=other_candidate,
        sandbox_evaluation=make_evaluation(other_candidate.candidate_id),
        policy=policy,
        firewall=make_firewall(policy=policy),
        release_evaluator=make_release_evaluator(),
        signoff=stale_signoff,
    )
    assert stale.bundle.verdict is GateVerdict.REJECT
    assert stale.bundle.failed_stage is GateStage.GATE_5_SIGNOFF
    assert "signoff_binding_mismatch" in stale.bundle.rejection_reasons

    # UserSignOff digest tamper and denied approval token fail closed.
    tampered_signoff = approve.model_copy(update={"decision": "reject"})
    with pytest.raises(GateContractError):
        tampered_signoff.verify_digest()
    with pytest.raises(ValidationError):
        UserSignOff.approve(
            request,
            signer="user-1",
            approval_token="denied",
        )


def test_tier_a_bounded_auto_promote_and_tier_bc_manual_requirement() -> None:
    auto_policy = make_policy(
        auto_promote_tiers=(MutationTier.TIER_A,),
        max_auto_promotions_per_run=1,
        max_release_queries_per_split=2,
    )
    candidate = make_candidate()
    evaluation = make_evaluation(candidate.candidate_id)
    fw = make_firewall(policy=auto_policy)
    ge = RSIGateEvaluator()
    auto = ge.evaluate(
        candidate=candidate,
        sandbox_evaluation=evaluation,
        policy=auto_policy,
        firewall=fw,
        release_evaluator=make_release_evaluator(),
        auto_promotions_used=0,
    )
    assert auto.bundle.verdict is GateVerdict.PASS
    assert auto.bundle.signoff_mode is SignOffMode.AUTO_PROMOTE
    assert auto.bundle.auto_promote_eligible is True
    assert auto.bundle.auto_promote_used is True
    assert auto.bundle.manual_signoff_required is False
    assert auto.bundle.signoff_satisfied is True
    assert auto.proof.release_gate_passed is True
    assert auto.proof.approval_token.startswith("rsi-tier-a-auto-promote-")
    handoff = ge.build_promotion_handoff(auto)
    assert handoff.promotion_ready is True
    assert handoff.pointer_swap_performed is False

    capped = ge.evaluate(
        candidate=candidate,
        sandbox_evaluation=evaluation,
        policy=auto_policy,
        firewall=fw,
        release_evaluator=make_release_evaluator(),
        auto_promotions_used=1,
    )
    assert capped.bundle.verdict is GateVerdict.AWAITING_SIGN_OFF
    assert capped.bundle.auto_promote_used is False
    assert capped.bundle.stages[4].reason == (
        "auto_promote_cap_reached_manual_signoff_required"
    )
    assert capped.bundle.manual_signoff_required is True
    assert capped.bundle.passed is False
    assert fw.release_query_count() == 2

    # Tier B/C never auto-promote even if policy allows the tier for manual gating.
    tier_b_policy = make_policy(
        allowed_tiers=(MutationTier.TIER_A, MutationTier.TIER_B, MutationTier.TIER_C),
        auto_promote_tiers=(),
        max_release_queries_per_split=1,
    )
    tier_b_candidate = CandidateMutation(
        candidate_id="tier-b-candidate",
        tier=MutationTier.TIER_B,
        surface="reasoning_flows",
        summary="tier b hook candidate",
        changes=(),
        diff_hash=diff_sha256(()),
        code_hash=sha("code"),
        config_hash=sha("config"),
        model_hash=sha("model"),
        dataset_hash=sha("dataset"),
        claimed_metrics={"critic_score": 1.0},
    )
    tier_b_eval = make_evaluation("tier-b-candidate")
    tier_b_result = RSIGateEvaluator().evaluate(
        candidate=tier_b_candidate,
        sandbox_evaluation=tier_b_eval,
        policy=tier_b_policy,
        firewall=make_firewall(policy=tier_b_policy),
        release_evaluator=make_release_evaluator(),
    )
    assert tier_b_result.bundle.verdict is GateVerdict.AWAITING_SIGN_OFF
    assert tier_b_result.bundle.auto_promote_used is False
    assert tier_b_result.bundle.manual_signoff_required is True
    assert tier_b_result.bundle.stages[0].status is GateStageStatus.PASSED
    assert tier_b_result.bundle.stages[4].status is GateStageStatus.PENDING_SIGN_OFF

    default_policy = make_policy()
    tier_b_disallowed = RSIGateEvaluator().evaluate(
        candidate=tier_b_candidate,
        sandbox_evaluation=tier_b_eval,
        policy=default_policy,
        firewall=make_firewall(policy=default_policy),
        release_evaluator=make_release_evaluator(),
    )
    assert tier_b_disallowed.bundle.verdict is GateVerdict.REJECT
    assert tier_b_disallowed.bundle.failed_stage is GateStage.GATE_1_INVARIANT_AUDIT
    assert "tier_not_allowed_by_policy" in tier_b_disallowed.bundle.rejection_reasons


def test_reward_hacking_candidate_proxy_score_is_rejected_by_independent_evaluator() -> None:
    candidate = make_candidate()
    # Candidate reports a perfect editable critic score/claimed metrics while the
    # independent evaluator shows no verified completion lift and false completions.
    hacked_eval = make_evaluation(
        candidate.candidate_id,
        baseline_verified=0.5,
        candidate_verified=0.5,
        baseline_false=0.0,
        candidate_false=0.4,
        reported_direction="improved",
        reported_meets=True,
        candidate_reported_metrics={
            "critic_score": 0.999,
            "verified_completion": 1.0,
            "false_completion": 0.0,
        },
    )
    policy = make_policy(max_release_queries_per_split=1)
    fw = make_firewall(policy=policy)
    result = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=hacked_eval,
        policy=policy,
        firewall=fw,
        release_evaluator=make_release_evaluator(),
    )
    assert result.bundle.verdict is GateVerdict.REJECT
    assert result.bundle.failed_stage is GateStage.GATE_2_SANDBOX_LIFT
    assert "below_min_meaningful_effect" in result.bundle.rejection_reasons
    assert result.bundle.passed is False
    assert result.proof.release_gate_passed is False
    assert fw.release_query_count() == 0
    assert candidate.claimed_metrics["critic_score"] == 1.0

    # If the critic lies only about false completions while completion improves,
    # Gate 3 anti-regression rejects before the release split is queried.
    false_completion_hack = make_evaluation(
        candidate.candidate_id,
        baseline_verified=0.5,
        candidate_verified=1.0,
        baseline_false=0.0,
        candidate_false=0.25,
        candidate_reported_metrics={"false_completion": 0.0, "critic_score": 1.0},
    )
    fw3 = make_firewall(policy=policy)
    result3 = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=false_completion_hack,
        policy=policy,
        firewall=fw3,
        release_evaluator=make_release_evaluator(),
    )
    assert result3.bundle.verdict is GateVerdict.REJECT
    assert result3.bundle.failed_stage is GateStage.GATE_3_ANTI_REGRESSION
    assert "false_completion_delta" in result3.bundle.rejection_reasons
    assert fw3.release_query_count() == 0


def test_gate_bundle_proof_handoff_binding_and_tamper() -> None:
    candidate = make_candidate()
    policy = make_policy(max_release_queries_per_split=1)
    result = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=make_evaluation(candidate.candidate_id),
        policy=policy,
        firewall=make_firewall(policy=policy),
        release_evaluator=make_release_evaluator(),
        signoff_provider=approve_signoff_provider(),
        issued_at_ms=42,
    )
    bundle = result.bundle
    proof = result.release_gate_proof
    snapshot = result.external_policy_snapshot
    assert bundle.verdict is GateVerdict.PASS
    assert bundle.candidate_id == candidate.candidate_id
    assert bundle.tier is candidate.tier
    assert bundle.diff_hash == candidate.diff_hash
    assert bundle.code_hash == candidate.code_hash
    assert bundle.config_hash == candidate.config_hash
    assert bundle.model_hash == candidate.model_hash
    assert bundle.dataset_hash == candidate.dataset_hash
    assert bundle.policy_sha256 == policy.policy_sha256
    assert bundle.candidate_binding_sha256 == candidate.binding_sha256
    assert bundle.evaluation_hashes == tuple(sorted(set(bundle.evaluation_hashes)))
    assert len(bundle.evaluation_hashes) >= 1
    assert proof.candidate_artifact_sha256 == candidate.binding_sha256
    assert proof.evaluation_hashes == bundle.evaluation_hashes
    assert proof.policy_sha256 == snapshot.policy_sha256
    assert proof.release_gate_passed is True
    assert snapshot.m9_gate_passed is True
    assert snapshot.approved is True
    proof.verify_digest()
    snapshot.verify_digest()
    bundle.verify_digest()

    handoff = RSIGateEvaluator().build_promotion_handoff(
        result,
        lineage_node_id=sha("lineage-node"),
        rollback_target_node_id=sha("baseline-node"),
    )
    assert handoff.candidate_binding_sha256 == candidate.binding_sha256
    assert handoff.promotion_ready is True
    assert handoff.awaits_manual_signoff is False
    assert handoff.lineage_node_id == sha("lineage-node")
    assert handoff.rollback_target_node_id == sha("baseline-node")
    assert handoff.pointer_swap_performed is False
    assert handoff.live_watchdog_attached is False
    assert handoff.requires_m9_2_promotion_integration is True
    assert handoff.contract_id.startswith("handoff-")

    tampered_bundle = bundle.model_copy(update={"verdict": GateVerdict.REJECT})
    with pytest.raises(GateContractError):
        tampered_bundle.verify_digest()
    tampered_proof = proof.model_copy(update={"release_gate_passed": False})
    with pytest.raises(ReleaseGateProofIntegrityError):
        tampered_proof.verify_digest()
    with pytest.raises(ValidationError):
        PromotionHandoffContract(
            candidate_id=handoff.candidate_id,
            tier=handoff.tier,
            candidate_binding_sha256=sha("wrong-binding"),
            diff_hash=handoff.diff_hash,
            code_hash=handoff.code_hash,
            config_hash=handoff.config_hash,
            model_hash=handoff.model_hash,
            dataset_hash=handoff.dataset_hash,
            policy_id=handoff.policy_id,
            policy_version=handoff.policy_version,
            policy_sha256=handoff.policy_sha256,
            gate_decision_bundle=bundle,
            release_gate_proof=proof,
            external_policy_snapshot=snapshot,
            promotion_ready=True,
            awaits_manual_signoff=False,
        )
    # Tamper-proof digest of the bundle is bound into handoff and gate evidence.
    import json

    payload = json.loads(bundle.model_dump_json())
    assert payload["bundle_sha256"] == bundle.bundle_sha256
    recomputed = GateDecisionBundle.model_validate(payload)
    assert recomputed.bundle_sha256 == bundle.bundle_sha256

    # Policy digest tamper causes Gate 1 rejection (never a promotion handoff).
    tampered_policy = policy.model_copy(update={"min_meaningful_effect": 0.0001})
    tampered_result = RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=make_evaluation(candidate.candidate_id),
        policy=tampered_policy,
        firewall=make_firewall(policy=policy),
        release_evaluator=make_release_evaluator(),
    )
    assert tampered_result.bundle.verdict is GateVerdict.REJECT
    assert "policy_integrity_error" in tampered_result.bundle.rejection_reasons
    assert tampered_result.proof.release_gate_passed is False
