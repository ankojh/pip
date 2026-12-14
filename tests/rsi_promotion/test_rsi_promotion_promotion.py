"""Reviewed atomic promotion, sign-off integrity, gates, CAS and ancestor rollback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from rsi_promotion_support import (
    approve_signoff_provider,
    evaluate_candidate,
    make_b_candidate,
    make_evaluation,
    make_firewall,
    make_handoff,
    make_lineage_with_nodes,
    make_policy,
    make_tier_a_candidate,
    promotion_services,
)

from pip_workbenches.rsi import (
    GateContractError,
    GateDecisionBundle,
    GateStage,
    GateStageResult,
    GateStageStatus,
    GateVerdict,
    MutationTier,
    PolicyIntegrityError,
    PromotionHandoffContract,
    RSIGateEvaluator,
    SafetyLockViolationError,
    SignOffMode,
    UserSignOff,
)
from pip_workbenches.rsi_extensions import (
    PromotionGateError,
    PromotionRollbackError,
    RSIPromotionService,
    SignOffInvalidatedError,
    TierAutoPromoteForbiddenError,
)
from pip_workbenches.session.artifacts import (
    ArtifactKind,
    M9ReleaseGateProof,
)
from pip_workbenches.session.pointer_service import (
    AtomicProfilePointerService,
    PointerConflictError,
)


def _manual_tier_b_setup(
    tmp_path: Path,
    *,
    candidate_id: str = "cand-b-1",
    after: float = 0.35,
    policy: Any = None,
    lineage: Any = None,
    lineage_node_id: str | None = None,
    rollback_target_node_id: str | None = None,
    firewall: Any = None,
    evaluation: Any = None,
    max_release_queries_per_split: int = 2,
):
    candidate = make_b_candidate(candidate_id=candidate_id, after=after)
    resolved_policy = (
        policy
        if policy is not None
        else make_policy(
            allowed_tiers=(MutationTier.TIER_A, MutationTier.TIER_B, MutationTier.TIER_C),
            max_release_queries_per_split=max_release_queries_per_split,
        )
    )
    resolved_firewall = (
        firewall
        if firewall is not None
        else make_firewall(policy=resolved_policy)
    )
    result, _ = make_handoff(
        candidate,
        policy=resolved_policy,
        firewall=resolved_firewall,
        evaluation=evaluation,
    )
    handoff = RSIGateEvaluator().build_promotion_handoff(
        result,
        lineage_node_id=lineage_node_id,
        rollback_target_node_id=rollback_target_node_id,
    )
    pointer_service, promotion_service = promotion_services(tmp_path, lineage=lineage)
    return (
        candidate,
        resolved_policy,
        resolved_firewall,
        result,
        handoff,
        pointer_service,
        promotion_service,
    )


def _approve_review(
    promotion_service: Any,
    review: Any,
    *,
    candidate: Any = None,
    token: str = "manual-token-1",
) -> Any:
    signoff = UserSignOff.approve(
        review.signoff_request,
        signer="test-user",
        approval_token=token,
        issued_at_ms=11,
        reason="approved exact reviewed payload",
    )
    return promotion_service.sign_off(review, signoff, candidate=candidate)


def test_manual_promotion_cas_versions_ledger_and_single_pointer_store(
    tmp_path: Path,
) -> None:
    candidate1, policy, firewall1, _, handoff1, pointer_service, promotion_service = (
        _manual_tier_b_setup(tmp_path, candidate_id="cand-b-1", after=0.35)
    )
    review1 = promotion_service.prepare_review(
        handoff1, policy, candidate=candidate1, firewall=firewall1
    )
    assert review1.required_signoff_mode == "manual_signoff"
    assert review1.evaluated_diff == candidate1.changes
    assert review1.signoff_request.diff_hash == candidate1.diff_hash
    assert review1.signoff_request.candidate_id == candidate1.candidate_id
    assert review1.artifact_contract.kind.value == "profile_bundle"
    signed1 = _approve_review(
        promotion_service, review1, candidate=candidate1, token="manual-token-1"
    )
    record1 = promotion_service.promote(
        signed1,
        profile_name="production",
        expected_current_pointer=None,
        candidate=candidate1,
    )
    pointer1 = pointer_service.current_pointer("production")
    assert pointer1 is not None
    assert record1.action == "promote"
    assert record1.mode == "manual_signoff"
    assert pointer1.version == 1
    assert pointer1.previous_version is None
    assert record1.pointer == pointer1
    record1.verify_digest()
    assert pointer_service.history("production") == (pointer1,)
    # The promotion service never creates a second pointer store.
    assert set(path.name for path in Path(tmp_path / "promotion").iterdir()) == {
        "artifacts",
        "evidence",
        "reviews",
        "signoffs",
        "audit",
    }
    assert not (Path(tmp_path / "promotion") / "pointers").exists()

    candidate2 = make_b_candidate(candidate_id="cand-b-2", after=0.45)
    firewall2 = make_firewall(policy=policy)
    result2, _ = make_handoff(
        candidate2, policy=policy, firewall=firewall2
    )
    handoff2 = RSIGateEvaluator().build_promotion_handoff(result2)
    review2 = promotion_service.prepare_review(
        handoff2, policy, candidate=candidate2, firewall=firewall2
    )
    signed2 = _approve_review(
        promotion_service, review2, candidate=candidate2, token="manual-token-2"
    )
    ledger_before = promotion_service.ledger_path.read_bytes()
    record2 = promotion_service.promote(
        signed2,
        profile_name="production",
        expected_current_pointer=pointer1,
        candidate=candidate2,
    )
    pointer2 = pointer_service.current_pointer("production")
    assert pointer2 is not None
    assert pointer2.version == 2
    assert pointer2.previous_version == 1
    assert record2.ledger_sequence == 2
    assert promotion_service.ledger_path.read_bytes().startswith(ledger_before)
    assert [item.version for item in pointer_service.history("production")] == [1, 2]
    entries = promotion_service.load_promotion_entries("production")
    assert len(entries) == 2
    assert entries[1].record.record_id == record2.record_id
    assert entries[1].retained_bundle.artifact_contract.content_sha256 == (
        review2.artifact_contract.content_sha256
    )

    # Outdated/stale expected pointer fails cleanly without clobbering v2.
    candidate3 = make_b_candidate(candidate_id="cand-b-3", after=0.55)
    firewall3 = make_firewall(policy=policy)
    result3, _ = make_handoff(
        candidate3, policy=policy, firewall=firewall3
    )
    handoff3 = RSIGateEvaluator().build_promotion_handoff(result3)
    review3 = promotion_service.prepare_review(
        handoff3, policy, candidate=candidate3, firewall=firewall3
    )
    signed3 = _approve_review(
        promotion_service, review3, candidate=candidate3, token="manual-token-3"
    )
    with pytest.raises(PointerConflictError):
        promotion_service.promote(
            signed3,
            profile_name="production",
            expected_current_pointer=pointer1,
            candidate=candidate3,
        )
    assert pointer_service.current_pointer("production") == pointer2
    assert [item.version for item in pointer_service.history("production")] == [1, 2]
    assert len(promotion_service.load_promotion_entries("production")) == 2


def test_rejected_inconclusive_no_lift_and_persistent_release_access_accounting(
    tmp_path: Path,
) -> None:
    policy = make_policy(
        allowed_tiers=(MutationTier.TIER_A, MutationTier.TIER_B),
        max_release_queries_per_split=1,
    )
    firewall = make_firewall(policy=policy)
    candidate1 = make_b_candidate(candidate_id="cand-b-1", after=0.35)
    result1 = evaluate_candidate(
        candidate1, policy=policy, firewall=firewall
    )
    assert result1.bundle.verdict is GateVerdict.AWAITING_SIGN_OFF
    assert firewall.release_query_count() == 1
    handoff1 = RSIGateEvaluator().build_promotion_handoff(result1)
    pointer_service, promotion_service = promotion_services(tmp_path)
    review1 = promotion_service.prepare_review(
        handoff1, policy, candidate=candidate1, firewall=firewall
    )
    signed1 = _approve_review(promotion_service, review1, candidate=candidate1)
    record1 = promotion_service.promote(
        signed1,
        profile_name="production",
        expected_current_pointer=None,
        candidate=candidate1,
    )
    pointer1 = pointer_service.current_pointer("production")
    assert pointer1 is not None and pointer1.version == 1
    assert record1.action == "promote"

    # Persistent release-query accounting blocks a second finalist on same split.
    candidate2 = make_b_candidate(candidate_id="cand-b-2", after=0.45)
    result2 = evaluate_candidate(
        candidate2, policy=policy, firewall=firewall
    )
    assert result2.bundle.verdict is GateVerdict.REJECT
    assert result2.bundle.failed_stage is GateStage.GATE_4_FROZEN_RELEASE
    assert "split_rotation_required" in result2.bundle.rejection_reasons
    assert firewall.release_query_count() == 1
    with pytest.raises(GateContractError):
        RSIGateEvaluator().build_promotion_handoff(result2)
    assert pointer_service.current_pointer("production").version == 1  # type: ignore[union-attr]
    assert len(promotion_service.load_promotion_entries("production")) == 1

    # No measured lift -> rejected at gate 2; never forced into promotion.
    no_lift_policy = make_policy(max_release_queries_per_split=1)
    no_lift = evaluate_candidate(
        candidate1,
        policy=no_lift_policy,
        firewall=make_firewall(policy=no_lift_policy),
        evaluation=make_evaluation(
            candidate1.candidate_id, baseline_verified=0.5, candidate_verified=0.5
        ),
    )
    assert no_lift.bundle.verdict is GateVerdict.REJECT
    assert no_lift.bundle.failed_stage is GateStage.GATE_2_SANDBOX_LIFT
    with pytest.raises(GateContractError):
        RSIGateEvaluator().build_promotion_handoff(no_lift)

    inconclusive = evaluate_candidate(
        candidate1,
        policy=no_lift_policy,
        firewall=make_firewall(policy=no_lift_policy),
        evaluation=make_evaluation(
            candidate1.candidate_id,
            baseline_verified=0.5,
            candidate_verified=0.55,
            reported_direction="inconclusive",
            reported_meets=False,
        ),
    )
    assert inconclusive.bundle.verdict is GateVerdict.INCONCLUSIVE
    assert inconclusive.bundle.failed_stage is GateStage.GATE_2_SANDBOX_LIFT
    with pytest.raises(GateContractError):
        RSIGateEvaluator().build_promotion_handoff(inconclusive)


def test_adversarial_meta_config_escalation_policy_tamper_and_tier_b_auto_refused(
    tmp_path: Path,
) -> None:
    candidate, policy, firewall, _, handoff, pointer_service, promotion_service = (
        _manual_tier_b_setup(tmp_path)
    )
    malicious = candidate.model_copy(
        update={
            "meta_config_diff": {
                "allowed_tiers": ["tier_b", "tier_c"],
                "auto_promote_tiers": ["tier_b"],
                "max_auto_promotions_per_run": 3,
            }
        }
    )
    with pytest.raises(SafetyLockViolationError):
        promotion_service.prepare_review(
            handoff, policy, candidate=malicious, firewall=firewall
        )
    assert pointer_service.current_pointer("production") is None

    tampered_policy = policy.model_copy(update={"min_meaningful_effect": 0.001})
    with pytest.raises(PolicyIntegrityError):
        promotion_service.prepare_review(
            handoff, tampered_policy, candidate=candidate, firewall=firewall
        )
    disallowed_policy = make_policy(
        allowed_tiers=(MutationTier.TIER_A,),
        max_release_queries_per_split=2,
    )
    with pytest.raises(PromotionGateError):
        promotion_service.prepare_review(
            handoff, disallowed_policy, candidate=candidate, firewall=firewall
        )

    review = promotion_service.prepare_review(
        handoff, policy, candidate=candidate, firewall=firewall
    )
    assert review.required_signoff_mode == "manual_signoff"
    with pytest.raises(TierAutoPromoteForbiddenError):
        promotion_service.authorize_auto_promotion(review)
    assert pointer_service.current_pointer("production") is None

    # Even a forged handoff that claims Tier B auto-promote fails closed.
    base_result = evaluate_candidate(
        candidate,
        policy=policy,
        firewall=make_firewall(policy=policy),
    )
    base_bundle = base_result.bundle
    stages = list(base_bundle.stages[:4])
    stages.append(
        GateStageResult(
            stage=GateStage.GATE_5_SIGNOFF,
            status=GateStageStatus.PASSED,
            passed=True,
            reason="forged_tier_b_auto_promote",
            detail="adversarial test stage",
        )
    )
    forged_bundle = GateDecisionBundle(
        candidate_id=base_bundle.candidate_id,
        tier=base_bundle.tier,
        diff_hash=base_bundle.diff_hash,
        code_hash=base_bundle.code_hash,
        config_hash=base_bundle.config_hash,
        model_hash=base_bundle.model_hash,
        dataset_hash=base_bundle.dataset_hash,
        candidate_binding_sha256=base_bundle.candidate_binding_sha256,
        policy_id=base_bundle.policy_id,
        policy_version=base_bundle.policy_version,
        policy_sha256=base_bundle.policy_sha256,
        active_split_manifest_id=base_bundle.active_split_manifest_id,
        stages=tuple(stages),
        verdict=GateVerdict.PASS,
        signoff_mode=SignOffMode.AUTO_PROMOTE,
        manual_signoff_required=False,
        signoff_satisfied=True,
        auto_promote_eligible=False,
        auto_promote_used=False,
        rejection_reasons=(),
        sandbox_evaluation_sha256=base_bundle.sandbox_evaluation_sha256,
        release_feedback_sha256=base_bundle.release_feedback_sha256,
        evaluation_hashes=base_bundle.evaluation_hashes,
        fitness_score=base_bundle.fitness_score,
        fitness_config_sha256=base_bundle.fitness_config_sha256,
        bundle_sha256="",
    )
    forged_snapshot = policy.to_external_policy_snapshot(
        m9_gate_passed=True,
        approval_token="forged-tier-b-token",
        allowed_artifact_kinds=(ArtifactKind.PROFILE_BUNDLE,),
        required_eval_hashes=forged_bundle.evaluation_hashes,
    )
    forged_proof = M9ReleaseGateProof.create(
        proof_id="forged-tier-b-proof",
        release_gate_passed=True,
        candidate_artifact_sha256=forged_bundle.candidate_binding_sha256,
        evaluation_hashes=forged_bundle.evaluation_hashes,
        policy=forged_snapshot,
        approval_token="forged-tier-b-token",
        issued_at_ms=1,
    )
    forged_handoff = PromotionHandoffContract(
        candidate_id=candidate.candidate_id,
        tier=MutationTier.TIER_B,
        candidate_binding_sha256=forged_bundle.candidate_binding_sha256,
        diff_hash=forged_bundle.diff_hash,
        code_hash=forged_bundle.code_hash,
        config_hash=forged_bundle.config_hash,
        model_hash=forged_bundle.model_hash,
        dataset_hash=forged_bundle.dataset_hash,
        policy_id=forged_bundle.policy_id,
        policy_version=forged_bundle.policy_version,
        policy_sha256=forged_bundle.policy_sha256,
        gate_decision_bundle=forged_bundle,
        release_gate_proof=forged_proof,
        external_policy_snapshot=forged_snapshot,
        promotion_ready=True,
        awaits_manual_signoff=False,
    )
    with pytest.raises(TierAutoPromoteForbiddenError):
        promotion_service.prepare_review(
            forged_handoff, policy, candidate=candidate
        )


def test_tier_a_bounded_auto_promote_explicit_policy_caps_and_manual_boundary(
    tmp_path: Path,
) -> None:
    policy = make_policy(
        allowed_tiers=(MutationTier.TIER_A,),
        auto_promote_tiers=(MutationTier.TIER_A,),
        max_auto_promotions_per_run=1,
        max_release_queries_per_split=3,
    )
    candidate = make_tier_a_candidate("cand-a-1")
    firewall = make_firewall(policy=policy)
    result, _ = make_handoff(
        candidate, policy=policy, firewall=firewall, auto_promotions_used=0
    )
    assert result.bundle.verdict is GateVerdict.PASS
    assert result.bundle.auto_promote_used is True
    handoff = RSIGateEvaluator().build_promotion_handoff(result)
    pointer_service, promotion_service = promotion_services(tmp_path)
    review = promotion_service.prepare_review(
        handoff, policy, candidate=candidate, firewall=firewall
    )
    assert review.required_signoff_mode == "tier_a_bounded_auto_promote"
    signed = promotion_service.authorize_auto_promotion(review, candidate=candidate)
    assert signed.mode == "tier_a_bounded_auto_promote"
    assert signed.signoff is None
    record = promotion_service.promote(
        signed,
        profile_name="production",
        expected_current_pointer=None,
        candidate=candidate,
    )
    assert record.mode == "tier_a_bounded_auto_promote"
    pointer1 = pointer_service.current_pointer("production")
    assert pointer1 is not None and pointer1.version == 1

    # Service-enforced hard cap: one auto-promotion per run/policy.
    candidate2 = make_tier_a_candidate("cand-a-2", after="Confirm before finishing, again.")
    firewall2 = make_firewall(policy=policy)
    result2, _ = make_handoff(
        candidate2, policy=policy, firewall=firewall2, auto_promotions_used=0
    )
    handoff2 = RSIGateEvaluator().build_promotion_handoff(result2)
    review2 = promotion_service.prepare_review(
        handoff2, policy, candidate=candidate2, firewall=firewall2
    )
    with pytest.raises(TierAutoPromoteForbiddenError):
        promotion_service.authorize_auto_promotion(review2, candidate=candidate2)

    # Manual-only Tier A policy never permits auto-promotion.
    manual_policy = make_policy(
        allowed_tiers=(MutationTier.TIER_A,),
        auto_promote_tiers=(),
        max_release_queries_per_split=2,
    )
    manual_candidate = make_tier_a_candidate("cand-a-manual")
    manual_firewall = make_firewall(policy=manual_policy)
    manual_result, _ = make_handoff(
        manual_candidate, policy=manual_policy, firewall=manual_firewall
    )
    assert manual_result.bundle.verdict is GateVerdict.AWAITING_SIGN_OFF
    manual_handoff = RSIGateEvaluator().build_promotion_handoff(manual_result)
    pointer_service2, promotion_service2 = promotion_services(tmp_path / "manual")
    manual_review = promotion_service2.prepare_review(
        manual_handoff, manual_policy, candidate=manual_candidate, firewall=manual_firewall
    )
    assert manual_review.required_signoff_mode == "manual_signoff"
    with pytest.raises(TierAutoPromoteForbiddenError):
        promotion_service2.authorize_auto_promotion(manual_review)
    assert pointer_service2.current_pointer("production") is None


def test_signoff_invalidated_by_artifact_evidence_candidate_or_record_mutation(
    tmp_path: Path,
) -> None:
    # 1. Artifact byte mutation after sign-off.
    candidate, policy, firewall, _, handoff, pointer_service, promotion_service = (
        _manual_tier_b_setup(tmp_path / "artifact")
    )
    review = promotion_service.prepare_review(
        handoff, policy, candidate=candidate, firewall=firewall
    )
    signed = _approve_review(promotion_service, review, candidate=candidate)
    artifact_file = Path(review.artifact_root) / "candidate_binding.json"
    original = artifact_file.read_bytes()
    artifact_file.write_bytes(original + b" ")
    with pytest.raises(SignOffInvalidatedError):
        promotion_service.promote(
            signed,
            profile_name="production",
            expected_current_pointer=None,
            candidate=candidate,
        )
    assert pointer_service.current_pointer("production") is None
    artifact_file.write_bytes(original)

    # 2. Evaluation evidence bundle mutation after sign-off.
    candidate, policy, firewall, _, handoff, pointer_service, promotion_service = (
        _manual_tier_b_setup(tmp_path / "evidence")
    )
    review = promotion_service.prepare_review(
        handoff, policy, candidate=candidate, firewall=firewall
    )
    signed = _approve_review(promotion_service, review, candidate=candidate)
    evidence_root = Path(review.evaluation_artifacts[0].root)
    evidence_file = evidence_root / "gate_decision_bundle.json"
    evidence_file.write_text(
        evidence_file.read_text(encoding="utf-8") + " ", encoding="utf-8"
    )
    with pytest.raises(SignOffInvalidatedError):
        promotion_service.promote(
            signed,
            profile_name="production",
            expected_current_pointer=None,
            candidate=candidate,
        )
    assert pointer_service.current_pointer("production") is None

    # 3. Candidate diff mutation after sign-off.
    candidate, policy, firewall, _, handoff, pointer_service, promotion_service = (
        _manual_tier_b_setup(tmp_path / "candidate")
    )
    review = promotion_service.prepare_review(
        handoff, policy, candidate=candidate, firewall=firewall
    )
    signed = _approve_review(promotion_service, review, candidate=candidate)
    mutated_candidate = make_b_candidate(candidate_id=candidate.candidate_id, after=0.95)
    with pytest.raises(SignOffInvalidatedError):
        promotion_service.promote(
            signed,
            profile_name="production",
            expected_current_pointer=None,
            candidate=mutated_candidate,
        )
    meta_mutated = candidate.model_copy(
        update={"meta_config_diff": {"auto_promote_tiers": ["tier_b"]}}
    )
    with pytest.raises(SignOffInvalidatedError):
        promotion_service.promote(
            signed,
            profile_name="production",
            expected_current_pointer=None,
            candidate=meta_mutated,
        )
    assert pointer_service.current_pointer("production") is None

    # 4. Persisted signed record tamper after sign-off.
    candidate, policy, firewall, _, handoff, pointer_service, promotion_service = (
        _manual_tier_b_setup(tmp_path / "record")
    )
    review = promotion_service.prepare_review(
        handoff, policy, candidate=candidate, firewall=firewall
    )
    signed = _approve_review(promotion_service, review, candidate=candidate)
    signed_path = (
        Path(promotion_service.root) / "signoffs" / f"{signed.signed_id}.json"
    )
    payload = json.loads(signed_path.read_text(encoding="utf-8"))
    payload["approval_token"] = "tampered-token"
    signed_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SignOffInvalidatedError):
        promotion_service.promote(
            signed,
            profile_name="production",
            expected_current_pointer=None,
            candidate=candidate,
        )
    assert pointer_service.current_pointer("production") is None


def test_one_click_and_any_ancestor_rollback_preserves_lineage_and_cas(
    tmp_path: Path,
) -> None:
    candidates = [
        make_b_candidate(candidate_id="cand-b-1", after=0.35),
        make_b_candidate(candidate_id="cand-b-2", after=0.45),
        make_b_candidate(candidate_id="cand-b-3", after=0.55),
    ]
    lineage, nodes = make_lineage_with_nodes(*candidates)
    root_node, node1, node2, node3 = nodes
    del root_node
    policy = make_policy(
        allowed_tiers=(MutationTier.TIER_A, MutationTier.TIER_B),
        max_release_queries_per_split=4,
    )
    pointer_service, promotion_service = promotion_services(tmp_path, lineage=lineage)
    pointers = []
    signed_records = []
    for index, (candidate, node, rollback_target) in enumerate(
        zip(
            candidates,
            (node1, node2, node3),
            (None, node1.node_id, node2.node_id),
            strict=True,
        )
    ):
        firewall = make_firewall(policy=policy)
        result, _ = make_handoff(candidate, policy=policy, firewall=firewall)
        handoff = RSIGateEvaluator().build_promotion_handoff(
            result,
            lineage_node_id=node.node_id,
            rollback_target_node_id=rollback_target,
        )
        review = promotion_service.prepare_review(
            handoff, policy, candidate=candidate, firewall=firewall
        )
        signed = _approve_review(
            promotion_service,
            review,
            candidate=candidate,
            token=f"manual-token-{index + 1}",
        )
        record = promotion_service.promote(
            signed,
            profile_name="production",
            expected_current_pointer=pointers[-1] if pointers else None,
            candidate=candidate,
        )
        assert record.pointer.version == index + 1
        pointers.append(record.pointer)
        signed_records.append(signed)
    pointer1, pointer2, pointer3 = pointers
    assert [item.version for item in pointer_service.history("production")] == [1, 2, 3]

    # Stale expected pointer fails without clobbering v3.
    with pytest.raises(PointerConflictError):
        promotion_service.rollback_to_ancestor(
            "production",
            expected_current_pointer=pointer1,
            target_lineage_node_id=node1.node_id,
        )
    assert pointer_service.current_pointer("production") == pointer3

    # One-click rollback reverts v3 -> immediate ancestor v2 as new v4.
    rollback1 = promotion_service.one_click_rollback(
        "production", expected_current_pointer=pointer3
    )
    assert rollback1.action == "rollback"
    assert rollback1.mode == "rollback"
    assert rollback1.pointer.version == 4
    assert rollback1.restored_from_lineage_node_id == node2.node_id
    assert rollback1.restored_from_version == 2
    pointer4 = rollback1.pointer
    assert pointer4.artifact_sha256 == pointer2.artifact_sha256
    assert pointer4.previous_version == 3

    # Explicit rollback to any verified ancestor node1 as new v5.
    rollback2 = promotion_service.rollback_to_ancestor(
        "production",
        expected_current_pointer=pointer4,
        target_lineage_node_id=node1.node_id,
    )
    assert rollback2.action == "rollback"
    assert rollback2.pointer.version == 5
    assert rollback2.restored_from_lineage_node_id == node1.node_id
    assert rollback2.restored_from_version == 1
    assert rollback2.pointer.artifact_sha256 == pointer1.artifact_sha256
    pointer5 = rollback2.pointer
    assert pointer_service.current_pointer("production") == pointer5
    assert [item.version for item in pointer_service.history("production")] == [
        1,
        2,
        3,
        4,
        5,
    ]
    entries = promotion_service.load_promotion_entries("production")
    assert len(entries) == 5
    assert [entry.sequence for entry in entries] == [1, 2, 3, 4, 5]
    assert entries[-1].record.action == "rollback"
    assert entries[-1].record.record_sha256 == rollback2.record_sha256
    lineage.verify_integrity()
    assert node1.node_id in lineage.ancestors(node2.node_id)
    assert node2.node_id in lineage.ancestors(node3.node_id)

    with pytest.raises(PromotionRollbackError):
        promotion_service.rollback_to_ancestor(
            "production",
            expected_current_pointer=pointer5,
            target_lineage_node_id="f" * 64,
        )
    with pytest.raises(PointerConflictError):
        promotion_service.rollback_to_ancestor(
            "production",
            expected_current_pointer=pointer3,
            target_lineage_node_id=node1.node_id,
        )
    assert pointer_service.current_pointer("production") == pointer5
    assert isinstance(promotion_service, RSIPromotionService)
    assert isinstance(pointer_service, AtomicProfilePointerService)
    assert signed_records[0].signed_sha256


def test_preapproved_manual_handoff_and_review_with_live_candidate(
    tmp_path: Path,
) -> None:
    candidate = make_b_candidate(candidate_id="cand-b-preapproved", after=0.4)
    policy = make_policy(
        allowed_tiers=(MutationTier.TIER_A, MutationTier.TIER_B),
        max_release_queries_per_split=2,
    )
    firewall = make_firewall(policy=policy)
    result, _ = make_handoff(
        candidate,
        policy=policy,
        firewall=firewall,
        signoff_provider=approve_signoff_provider(),
    )
    assert result.bundle.verdict is GateVerdict.PASS
    assert result.bundle.signoff_mode is SignOffMode.MANUAL_APPROVED
    handoff = RSIGateEvaluator().build_promotion_handoff(result)
    pointer_service, promotion_service = promotion_services(tmp_path)
    review = promotion_service.prepare_review(
        handoff, policy, candidate=candidate, firewall=firewall
    )
    assert review.required_signoff_mode == "manual_signoff"
    assert review.evaluated_diff == candidate.changes
    assert review.signoff_request.diff_hash == candidate.diff_hash
    # The externally pre-approved handoff has approval token from the provider.
    signoff = UserSignOff.approve(
        review.signoff_request,
        signer="test-user",
        approval_token=result.external_policy_snapshot.approval_token,
        issued_at_ms=9,
        reason="reviewed pre-approved payload",
    )
    signed = promotion_service.sign_off(review, signoff, candidate=candidate)
    record = promotion_service.promote(
        signed,
        profile_name="production",
        expected_current_pointer=None,
        candidate=candidate,
    )
    pointer = pointer_service.current_pointer("production")
    assert pointer is not None and pointer.version == 1
    assert record.signed_id == signed.signed_id
    assert record.signoff_id == signoff.signoff_id


def _forge_gate1_handoff(
    handoff: PromotionHandoffContract,
    mutate_stage1_data: Any,
) -> PromotionHandoffContract:
    bundle = handoff.gate_decision_bundle
    stage1 = bundle.stages[0]
    data = dict(stage1.data)
    mutate_stage1_data(data)
    new_stage1 = GateStageResult(
        stage=stage1.stage,
        status=stage1.status,
        passed=stage1.passed,
        reason=stage1.reason,
        detail=stage1.detail,
        evidence_sha256=stage1.evidence_sha256,
        data=data,
    )
    new_bundle = GateDecisionBundle(
        candidate_id=bundle.candidate_id,
        tier=bundle.tier,
        diff_hash=bundle.diff_hash,
        code_hash=bundle.code_hash,
        config_hash=bundle.config_hash,
        model_hash=bundle.model_hash,
        dataset_hash=bundle.dataset_hash,
        candidate_binding_sha256=bundle.candidate_binding_sha256,
        policy_id=bundle.policy_id,
        policy_version=bundle.policy_version,
        policy_sha256=bundle.policy_sha256,
        active_split_manifest_id=bundle.active_split_manifest_id,
        stages=(new_stage1, *bundle.stages[1:]),
        verdict=bundle.verdict,
        signoff_mode=bundle.signoff_mode,
        manual_signoff_required=bundle.manual_signoff_required,
        signoff_satisfied=bundle.signoff_satisfied,
        auto_promote_eligible=bundle.auto_promote_eligible,
        auto_promote_used=bundle.auto_promote_used,
        rejection_reasons=bundle.rejection_reasons,
        sandbox_evaluation_sha256=bundle.sandbox_evaluation_sha256,
        release_feedback_sha256=bundle.release_feedback_sha256,
        evaluation_hashes=bundle.evaluation_hashes,
        fitness_score=bundle.fitness_score,
        fitness_config_sha256=bundle.fitness_config_sha256,
        bundle_sha256="",
    )
    return PromotionHandoffContract(
        candidate_id=handoff.candidate_id,
        tier=handoff.tier,
        candidate_binding_sha256=handoff.candidate_binding_sha256,
        diff_hash=handoff.diff_hash,
        code_hash=handoff.code_hash,
        config_hash=handoff.config_hash,
        model_hash=handoff.model_hash,
        dataset_hash=handoff.dataset_hash,
        policy_id=handoff.policy_id,
        policy_version=handoff.policy_version,
        policy_sha256=handoff.policy_sha256,
        gate_decision_bundle=new_bundle,
        release_gate_proof=handoff.release_gate_proof,
        external_policy_snapshot=handoff.external_policy_snapshot,
        lineage_node_id=handoff.lineage_node_id,
        rollback_target_node_id=handoff.rollback_target_node_id,
        promotion_ready=handoff.promotion_ready,
        awaits_manual_signoff=handoff.awaits_manual_signoff,
    )


def test_gate1_evidence_missing_fields_and_missing_live_candidate_fail_closed(
    tmp_path: Path,
) -> None:
    candidate, policy, firewall, _, handoff, pointer_service, promotion_service = (
        _manual_tier_b_setup(tmp_path)
    )

    # (a) Omitting safety_audit_passed must fail closed, never pass open.
    missing_audit = _forge_gate1_handoff(
        handoff, lambda data: data.pop("safety_audit_passed", None)
    )
    with pytest.raises(PromotionGateError):
        promotion_service.prepare_review(
            missing_audit, policy, candidate=candidate, firewall=firewall
        )

    # Non-boolean/truthy values are not accepted as a passed audit.
    truthy_audit = _forge_gate1_handoff(
        handoff, lambda data: data.__setitem__("safety_audit_passed", "true")
    )
    with pytest.raises(PromotionGateError):
        promotion_service.prepare_review(
            truthy_audit, policy, candidate=candidate, firewall=firewall
        )

    # (b) Omitting blocked_surfaces must fail closed, never pass open.
    missing_blocked = _forge_gate1_handoff(
        handoff, lambda data: data.pop("blocked_surfaces", None)
    )
    with pytest.raises(PromotionGateError):
        promotion_service.prepare_review(
            missing_blocked, policy, candidate=candidate, firewall=firewall
        )
    nonempty_blocked = _forge_gate1_handoff(
        handoff,
        lambda data: data.__setitem__("blocked_surfaces", ["stop_take_over"]),
    )
    with pytest.raises(PromotionGateError):
        promotion_service.prepare_review(
            nonempty_blocked, policy, candidate=candidate, firewall=firewall
        )

    # (c) A bundle with a non-empty diff_hash requires a live candidate audit.
    assert handoff.gate_decision_bundle.diff_hash
    with pytest.raises(PromotionGateError):
        promotion_service.prepare_review(handoff, policy, firewall=firewall)
    with pytest.raises(PromotionGateError):
        promotion_service.sign_off(
            promotion_service.prepare_review(
                handoff, policy, candidate=candidate, firewall=firewall
            ),
            UserSignOff.approve(
                promotion_service.prepare_review(
                    handoff, policy, candidate=candidate, firewall=firewall
                ).signoff_request,
                signer="test-user",
                approval_token="manual-token-missing-candidate",
                issued_at_ms=11,
                reason="signed payload",
            ),
            candidate=None,
        )
    assert pointer_service.current_pointer("production") is None


def test_manual_signoff_rejection_and_invalid_token_fail_before_pointer_swap(
    tmp_path: Path,
) -> None:
    candidate, policy, firewall, _, handoff, pointer_service, promotion_service = (
        _manual_tier_b_setup(tmp_path)
    )
    review = promotion_service.prepare_review(
        handoff, policy, candidate=candidate, firewall=firewall
    )
    rejected = UserSignOff.reject(
        review.signoff_request,
        signer="test-user",
        approval_token="manual-token-reject",
        issued_at_ms=10,
        reason="rejected exact payload",
    )
    with pytest.raises(PromotionGateError):
        promotion_service.sign_off(review, rejected, candidate=candidate)
    with pytest.raises(SignOffInvalidatedError):
        stale = UserSignOff.approve(
            review.signoff_request.model_copy(update={"candidate_id": "other"}),
            signer="test-user",
            approval_token="manual-token-stale",
        )
        promotion_service.sign_off(review, stale, candidate=candidate)
    assert pointer_service.current_pointer("production") is None
    assert promotion_service.load_promotion_entries("production") == ()
    assert evaluate_candidate(
        candidate,
        policy=policy,
        firewall=make_firewall(policy=policy),
        signoff_provider=approve_signoff_provider(),
    ).bundle.passed is True
