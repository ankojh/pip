"""Bounded Tier B/C adapters: caps, hashes, lineage, safety lock and real artifacts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from rsi_promotion_support import (
    approve_signoff_provider,
    artifact_contract_for,
    evaluate_candidate,
    make_b_request,
    make_baseline_state_b,
    make_firewall,
    make_handoff,
    make_merged_weight_artifact,
    make_pins_b,
    make_policy,
    make_sft_trained_artifact,
    make_tier_c_request,
    promotion_services,
    sha,
    tier_c_pins,
)

from pip_workbenches.rsi import (
    CandidatePins,
    DiffChange,
    LineageDAG,
    MutationRequest,
    MutationTier,
    NoMutationChangeError,
    SafetyLockViolationError,
    TierBoundaryError,
    UserSignOff,
    diff_sha256,
)
from pip_workbenches.rsi_extensions import (
    ArtifactDigestMismatchError,
    IncompatibleParentLineageError,
    PartialCheckpointError,
    TierBBounds,
    TierBMutationAdapter,
    TierBudgetExceededError,
    TierBValidationError,
    TierCBounds,
    TierCMutationAdapter,
    TierCValidationError,
)


def test_tier_b_adapter_validates_surfaces_bounds_audit_and_never_mutates_base() -> None:
    baseline = make_baseline_state_b()
    pins = make_pins_b(baseline)
    adapter = TierBMutationAdapter()
    candidate = adapter.propose(
        make_b_request(after=0.45),
        base_state=baseline,
        baseline_hashes=pins,
    )
    assert candidate.tier is MutationTier.TIER_B
    assert candidate.surface == "reasoning_flows"
    assert candidate.parent_ids == ()
    assert candidate.diff_hash == diff_sha256(candidate.changes)
    assert candidate.mutated_state is not None
    assert candidate.mutated_state["reasoning_flows"]["escalation_margin"] == 0.45  # type: ignore[index]
    assert baseline["reasoning_flows"]["escalation_margin"] == 0.2
    assert adapter.budget_report()["candidates_proposed"] == 1

    # All Tier B surfaces consume reasoning/routing/hook/verifier configs.
    routing = adapter.propose(
        MutationRequest(
            candidate_id="cand-routing",
            tier=MutationTier.TIER_B,
            surface="routing",
            summary="Route grounder",
            changes=(
                DiffChange(
                    path=("routing", "grounder"),
                    op="replace",
                    before="baseline",
                    after="retina",
                ),
            ),
        ),
        base_state=baseline,
        baseline_hashes=pins,
    )
    assert routing.surface == "routing"
    hooks = adapter.propose(
        MutationRequest(
            candidate_id="cand-hooks",
            tier=MutationTier.TIER_B,
            surface="stage_hooks",
            summary="Add middleware hook",
            changes=(
                DiffChange(
                    path=("stage_hooks", "on_verify"),
                    op="add",
                    after="read_only_tap",
                ),
            ),
        ),
        base_state=baseline,
        baseline_hashes=pins,
    )
    assert hooks.surface == "stage_hooks"
    verifiers = adapter.propose(
        MutationRequest(
            candidate_id="cand-verifiers",
            tier=MutationTier.TIER_B,
            surface="verifiers",
            summary="Tune verifier threshold",
            changes=(
                DiffChange(
                    path=("verifiers", "threshold"),
                    op="replace",
                    before=0.7,
                    after=0.8,
                ),
            ),
        ),
        base_state=baseline,
        baseline_hashes=pins,
    )
    assert verifiers.surface == "verifiers"

    # Locked diff and adversarial meta-config escalation fail via SafetyLockAuditor.
    with pytest.raises(SafetyLockViolationError):
        adapter.propose(
            MutationRequest(
                candidate_id="bad-locked-diff",
                tier=MutationTier.TIER_B,
                surface="verifiers",
                summary="grant permission",
                changes=(
                    DiffChange(
                        path=("permissions", "screen_recording"),
                        op="replace",
                        after=True,
                    ),
                ),
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )
    with pytest.raises(SafetyLockViolationError):
        adapter.propose(
            make_b_request(
                candidate_id="bad-meta",
                path=("routing", "planner"),
                before="deterministic",
                after="planner-v2",
                surface="routing",
                meta_config_diff={
                    "allowed_tiers": ["tier_b", "tier_c"],
                    "auto_promote_tiers": ["tier_c"],
                },
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )
    with pytest.raises(SafetyLockViolationError):
        adapter.propose(
            MutationRequest(
                candidate_id="bad-source",
                tier=MutationTier.TIER_B,
                surface="reasoning_flows",
                summary="locked source",
                changes=(
                    DiffChange(
                        path=("reasoning_flows", "critic_threshold"),
                        op="replace",
                        before=0.7,
                        after=0.8,
                    ),
                ),
                source_code="import pip_core.approval\nApprovalGrant(scope='all')",
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )

    with pytest.raises(TierBoundaryError):
        adapter.propose(
            MutationRequest(
                candidate_id="wrong-tier",
                tier=MutationTier.TIER_C,
                surface="reasoning_flows",
                summary="wrong tier",
                changes=(DiffChange(path=("reasoning_flows", "best_of_n"), before=1, after=2),),
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )
    with pytest.raises(TierBValidationError):
        adapter.propose(
            MutationRequest(
                candidate_id="outside-surface",
                tier=MutationTier.TIER_B,
                surface="verifiers",
                summary="wrong path root",
                changes=(
                    DiffChange(
                        path=("reasoning_flows", "best_of_n"),
                        op="replace",
                        before=1,
                        after=2,
                    ),
                ),
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )
    with pytest.raises(NoMutationChangeError):
        adapter.propose(
            make_b_request(candidate_id="no-change", before=0.2, after=0.2),
            base_state=baseline,
            baseline_hashes=pins,
        )


def test_tier_b_caps_parent_lineage_verification() -> None:
    baseline = make_baseline_state_b()
    pins = make_pins_b(baseline)

    with pytest.raises(TierBudgetExceededError):
        capped = TierBMutationAdapter(bounds=TierBBounds(max_candidates=1))
        capped.propose(make_b_request(), base_state=baseline, baseline_hashes=pins)
        capped.propose(
            make_b_request(candidate_id="cand-2", after=0.5),
            base_state=baseline,
            baseline_hashes=pins,
        )
    with pytest.raises(TierBudgetExceededError):
        gen_capped = TierBMutationAdapter(bounds=TierBBounds(max_generations=1))
        gen_capped.propose(make_b_request(), base_state=baseline, baseline_hashes=pins)
        gen_capped.propose(
            make_b_request(candidate_id="cand-2", after=0.5),
            base_state=baseline,
            baseline_hashes=pins,
        )
    with pytest.raises(TierBudgetExceededError):
        compute_capped = TierBMutationAdapter(
            bounds=TierBBounds(max_compute_units=5)
        )
        compute_capped.propose(
            make_b_request(parameters={"compute_units": 10}),
            base_state=baseline,
            baseline_hashes=pins,
        )
    clock = {"now": 0}
    with pytest.raises(TierBudgetExceededError):
        time_capped = TierBMutationAdapter(
            bounds=TierBBounds(max_wall_clock_ms=100),
            clock_ms=lambda: clock["now"],
        )
        clock["now"] = 101
        time_capped.propose(
            make_b_request(), base_state=baseline, baseline_hashes=pins
        )
    with pytest.raises(TierBudgetExceededError):
        declared = TierBMutationAdapter(bounds=TierBBounds(max_generations=2))
        declared.propose(
            make_b_request(parameters={"generation": 5}),
            base_state=baseline,
            baseline_hashes=pins,
        )

    # Parent lineage requires a verifiable oracle and compatible baseline pins.
    with pytest.raises(IncompatibleParentLineageError):
        TierBMutationAdapter().propose(
            make_b_request(parent_ids=(sha("unknown-parent"),)),
            base_state=baseline,
            baseline_hashes=pins,
        )
    lineage = LineageDAG()
    root = lineage.add_baseline(
        candidate_id="baseline",
        tier=MutationTier.TIER_A,
        diff_hash=sha("baseline-diff"),
        code_hash=pins.code_hash,
        config_hash=sha("baseline-config"),
        model_hash=pins.model_hash,
        dataset_hash=pins.dataset_hash,
    )
    linked = TierBMutationAdapter(lineage=lineage)
    linked_candidate = linked.propose(
        make_b_request(candidate_id="linked", parent_ids=(root.node_id,)),
        base_state=baseline,
        baseline_hashes=pins,
    )
    assert linked_candidate.parent_ids == (root.node_id,)

    incompatible_lineage = LineageDAG()
    other_root = incompatible_lineage.add_baseline(
        candidate_id="other-baseline",
        tier=MutationTier.TIER_A,
        diff_hash=sha("other-diff"),
        code_hash=pins.code_hash,
        config_hash=sha("other-config"),
        model_hash=sha("other-model"),
        dataset_hash=pins.dataset_hash,
    )
    with pytest.raises(IncompatibleParentLineageError):
        TierBMutationAdapter(lineage=incompatible_lineage).propose(
            make_b_request(candidate_id="bad-parent", parent_ids=(other_root.node_id,)),
            base_state=baseline,
            baseline_hashes=pins,
        )
    pinned = TierBMutationAdapter(parent_pins={"parent-1": pins})
    assert pinned.propose(
        make_b_request(candidate_id="pinned-parent", parent_ids=("parent-1",)),
        base_state=baseline,
        baseline_hashes=pins,
    ).parent_ids == ("parent-1",)
    with pytest.raises(IncompatibleParentLineageError):
        TierBMutationAdapter(
            parent_pins={
                "parent-2": CandidatePins(
                    code_hash=sha("other-code"),
                    config_hash=pins.config_hash,
                    model_hash=pins.model_hash,
                    dataset_hash=pins.dataset_hash,
                )
            }
        ).propose(
            make_b_request(candidate_id="bad-pin", parent_ids=("parent-2",)),
            base_state=baseline,
            baseline_hashes=pins,
        )


def test_tier_c_real_merged_artifact_verifies_exact_hashes_and_blocks_partial(
    tmp_path: Path,
) -> None:
    manager, base, merged = make_merged_weight_artifact(tmp_path / "weights")
    pins = tier_c_pins(base)
    adapter = TierCMutationAdapter()
    candidate = adapter.propose(
        make_tier_c_request(merged, base),
        base_state={},
        baseline_hashes=pins,
    )
    assert candidate.tier is MutationTier.TIER_C
    assert candidate.surface == "merged_checkpoints"
    assert candidate.model_hash == merged.weights_sha256
    assert candidate.dataset_hash == pins.dataset_hash
    assert candidate.code_hash == pins.code_hash
    assert candidate.config_hash
    assert candidate.changes[0].path == ("merged_checkpoints", "merge-c")
    assert candidate.changes[0].after["artifact_hash"] == merged.manifest.artifact_hash  # type: ignore[index]
    assert candidate.mutated_state is not None
    assert candidate.mutated_state["artifact"]["base_weights_sha256"] == base.weights_sha256  # type: ignore[index]
    assert manager.verify_base(base.weights_sha256).passed

    # Exact expected artifact digest mismatch.
    with pytest.raises(ArtifactDigestMismatchError):
        adapter.propose(
            make_tier_c_request(
                merged,
                base,
                candidate_id="bad-hash",
                expected_artifact_hash=sha("wrong-artifact"),
            ),
            base_state={},
            baseline_hashes=pins,
        )
    # Base-weight lineage mismatch.
    with pytest.raises(IncompatibleParentLineageError):
        TierCMutationAdapter().propose(
            make_tier_c_request(merged, base, candidate_id="bad-base"),
            base_state={},
            baseline_hashes=CandidatePins(
                code_hash=pins.code_hash,
                config_hash=pins.config_hash,
                model_hash=sha("wrong-base-weights"),
                dataset_hash=pins.dataset_hash,
            ),
        )
    # Wrong method/operation pairing.
    with pytest.raises(TierCValidationError):
        TierCMutationAdapter().propose(
            make_tier_c_request(merged, base, candidate_id="bad-method", method="slerp"),
            base_state={},
            baseline_hashes=pins,
        )
    # Merge artifact dataset hash must equal baseline dataset hash when requested.
    with pytest.raises(ArtifactDigestMismatchError):
        TierCMutationAdapter().propose(
            make_tier_c_request(
                merged,
                base,
                candidate_id="bad-dataset",
                extra_parameters={"dataset_hash": sha("other-dataset")},
            ),
            base_state={},
            baseline_hashes=pins,
        )
    # Raw base artifact is rejected as a candidate.
    base_contract = base.to_artifact_contract()
    with pytest.raises(TierCValidationError):
        TierCMutationAdapter().propose(
            make_tier_c_request(base, base, candidate_id="raw-base"),
            base_state={},
            baseline_hashes=pins,
        )
    assert base_contract.artifact_id == base.artifact_id

    # Partial/incomplete checkpoints fail closed before verification.
    partial_copy = tmp_path / "partial-missing-weights"
    shutil.copytree(merged.root, partial_copy)
    (partial_copy / "weights.npz").unlink()
    with pytest.raises(PartialCheckpointError):
        TierCMutationAdapter().propose(
            MutationRequest(
                candidate_id="partial-1",
                tier=MutationTier.TIER_C,
                surface="merged_checkpoints",
                summary="partial",
                parameters={
                    "artifact_root": str(partial_copy),
                    "expected_artifact_hash": merged.manifest.artifact_hash,
                    "method": "linear",
                },
            ),
            base_state={},
            baseline_hashes=pins,
        )
    marker_copy = tmp_path / "partial-marker"
    shutil.copytree(merged.root, marker_copy)
    (marker_copy / "upload.partial").write_text("staged", encoding="utf-8")
    with pytest.raises(PartialCheckpointError):
        TierCMutationAdapter().propose(
            make_tier_c_request(
                type(merged)(
                    artifact_id=merged.artifact_id,
                    root=marker_copy,
                    manifest=merged.manifest,
                    is_base=False,
                ),
                base,
                candidate_id="partial-2",
            ),
            base_state={},
            baseline_hashes=pins,
        )
    incomplete_metadata_copy = tmp_path / "partial-metadata"
    shutil.copytree(merged.root, incomplete_metadata_copy)
    manifest_json_path = incomplete_metadata_copy / "manifest.json"
    payload = json.loads(manifest_json_path.read_text(encoding="utf-8"))
    payload.setdefault("extra_metadata", {})["complete"] = "false"
    manifest_json_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PartialCheckpointError):
        TierCMutationAdapter().propose(
            make_tier_c_request(
                type(merged)(
                    artifact_id=merged.artifact_id,
                    root=incomplete_metadata_copy,
                    manifest=merged.manifest,
                    is_base=False,
                ),
                base,
                candidate_id="partial-3",
            ),
            base_state={},
            baseline_hashes=pins,
        )
    missing_manifest_copy = tmp_path / "partial-no-manifest"
    shutil.copytree(merged.root, missing_manifest_copy)
    (missing_manifest_copy / "artifact_manifest.json").unlink()
    with pytest.raises(PartialCheckpointError):
        TierCMutationAdapter().propose(
            make_tier_c_request(
                type(merged)(
                    artifact_id=merged.artifact_id,
                    root=missing_manifest_copy,
                    manifest=merged.manifest,
                    is_base=False,
                ),
                base,
                candidate_id="partial-4",
            ),
            base_state={},
            baseline_hashes=pins,
        )
    with pytest.raises(PartialCheckpointError):
        TierCMutationAdapter().propose(
            MutationRequest(
                candidate_id="missing-root",
                tier=MutationTier.TIER_C,
                surface="merged_checkpoints",
                summary="missing root",
                parameters={
                    "artifact_root": str(tmp_path / "does-not-exist"),
                    "expected_artifact_hash": merged.manifest.artifact_hash,
                },
            ),
            base_state={},
            baseline_hashes=pins,
        )

    # Tampered checkpoint file fails closed on exact digest verification.
    tampered_copy = tmp_path / "tampered-weights"
    shutil.copytree(merged.root, tampered_copy)
    weights_path = tampered_copy / "weights.npz"
    original_bytes = weights_path.read_bytes()
    weights_path.write_bytes(original_bytes[:-1] + bytes([original_bytes[-1] ^ 0xFF]))
    with pytest.raises((ArtifactDigestMismatchError, PartialCheckpointError)):
        TierCMutationAdapter().propose(
            make_tier_c_request(
                type(merged)(
                    artifact_id=merged.artifact_id,
                    root=tampered_copy,
                    manifest=merged.manifest,
                    is_base=False,
                ),
                base,
                candidate_id="tampered",
            ),
            base_state={},
            baseline_hashes=pins,
        )


def test_tier_c_real_trained_sft_artifact_parent_lineage_and_caps(tmp_path: Path) -> None:
    _, base, sft_artifact, dataset_sha = make_sft_trained_artifact(tmp_path / "sft")
    pins = tier_c_pins(base, dataset_hash=dataset_sha)

    def sft_request(
        candidate_id: str,
        *,
        parent_ids: tuple[str, ...] = (),
        extra_parameters: dict[str, object] | None = None,
    ) -> MutationRequest:
        parameters: dict[str, object] = {
            "artifact_root": str(sft_artifact.root),
            "expected_artifact_hash": sft_artifact.manifest.artifact_hash,
            "expected_weights_sha256": sft_artifact.weights_sha256,
            "expected_base_weights_sha256": base.weights_sha256,
            "expected_dataset_hash": dataset_sha,
            "method": "sft",
        }
        if extra_parameters:
            parameters.update(extra_parameters)
        return MutationRequest(
            candidate_id=candidate_id,
            parent_ids=parent_ids,
            tier=MutationTier.TIER_C,
            surface="cloned_checkpoints",
            summary="Real SFT trained artifact",
            changes=(),
            parameters=parameters,  # type: ignore[arg-type]
        )

    candidate = TierCMutationAdapter().propose(
        sft_request("sft-candidate"),
        base_state={},
        baseline_hashes=pins,
    )
    assert candidate.tier is MutationTier.TIER_C
    assert candidate.dataset_hash == dataset_sha
    assert candidate.model_hash == sft_artifact.weights_sha256
    assert sft_artifact.manifest.operation_parameters["dataset_sha256"] == dataset_sha
    # Training dataset hash mismatch fails closed.
    with pytest.raises(ArtifactDigestMismatchError):
        TierCMutationAdapter().propose(
            MutationRequest(
                candidate_id="sft-bad-dataset",
                tier=MutationTier.TIER_C,
                surface="cloned_checkpoints",
                summary="wrong dataset",
                parameters={
                    "artifact_root": str(sft_artifact.root),
                    "expected_artifact_hash": sft_artifact.manifest.artifact_hash,
                    "expected_dataset_hash": sha("other-dataset"),
                    "method": "sft",
                },
            ),
            base_state={},
            baseline_hashes=pins,
        )

    # Compatible baseline parent lineage and incompatible Tier B parent rejected.
    lineage = LineageDAG()
    baseline_node = lineage.add_baseline(
        candidate_id="baseline",
        tier=MutationTier.TIER_A,
        diff_hash=sha("baseline-diff"),
        code_hash=pins.code_hash,
        config_hash=sha("baseline-config"),
        model_hash=base.weights_sha256,
        dataset_hash=pins.dataset_hash,
    )
    linked = TierCMutationAdapter(lineage=lineage).propose(
        sft_request("sft-linked", parent_ids=(baseline_node.node_id,)),
        base_state={},
        baseline_hashes=pins,
    )
    assert linked.parent_ids == (baseline_node.node_id,)
    tier_b_node = lineage.add_node(
        candidate_id="tier-b-parent",
        parent_ids=(baseline_node.node_id,),
        tier=MutationTier.TIER_B,
        diff_hash=sha("tier-b-diff"),
        code_hash=pins.code_hash,
        config_hash=sha("tier-b-config"),
        model_hash=base.weights_sha256,
        dataset_hash=pins.dataset_hash,
    )
    with pytest.raises(IncompatibleParentLineageError):
        TierCMutationAdapter(lineage=lineage).propose(
            sft_request("sft-bad-parent", parent_ids=(tier_b_node.node_id,)),
            base_state={},
            baseline_hashes=pins,
        )
    with pytest.raises(IncompatibleParentLineageError):
        TierCMutationAdapter().propose(
            sft_request(
                "sft-unverified-parent", parent_ids=(sha("unverifiable-parent"),)
            ),
            base_state={},
            baseline_hashes=pins,
        )

    # Candidate/generation/time/compute/artifact caps.
    with pytest.raises(TierBudgetExceededError):
        TierCMutationAdapter(bounds=TierCBounds(max_artifact_bytes=10)).propose(
            sft_request("too-large"),
            base_state={},
            baseline_hashes=pins,
        )
    with pytest.raises(TierBudgetExceededError):
        capped = TierCMutationAdapter(bounds=TierCBounds(max_candidates=1))
        capped.propose(
            sft_request("first"),
            base_state={},
            baseline_hashes=pins,
        )
        capped.propose(
            sft_request("second"),
            base_state={},
            baseline_hashes=pins,
        )
    with pytest.raises(TierBudgetExceededError):
        TierCMutationAdapter(bounds=TierCBounds(max_generations=1)).propose(
            sft_request("gen-too-high", extra_parameters={"generation": 4}),
            base_state={},
            baseline_hashes=pins,
        )
    with pytest.raises(TierBudgetExceededError):
        TierCMutationAdapter(bounds=TierCBounds(max_compute_units=1)).propose(
            sft_request("compute-too-high", extra_parameters={"compute_units": 100}),
            base_state={},
            baseline_hashes=pins,
        )
    clock = {"now": 0}
    with pytest.raises(TierBudgetExceededError):
        timed = TierCMutationAdapter(
            bounds=TierCBounds(max_wall_clock_ms=50),
            clock_ms=lambda: clock["now"],
        )
        clock["now"] = 51
        timed.propose(
            sft_request("late"),
            base_state={},
            baseline_hashes=pins,
        )


def test_real_tier_c_merged_artifact_end_to_end_gate_review_and_atomic_promotion(
    tmp_path: Path,
) -> None:
    _, base, merged = make_merged_weight_artifact(tmp_path / "weights")
    pins = tier_c_pins(base)
    candidate = TierCMutationAdapter().propose(
        make_tier_c_request(merged, base),
        base_state={},
        baseline_hashes=pins,
    )
    policy = make_policy(
        allowed_tiers=(MutationTier.TIER_A, MutationTier.TIER_C),
        max_release_queries_per_split=2,
        min_meaningful_effect=0.5,
    )
    firewall = make_firewall(policy=policy)
    result, handoff = make_handoff(
        candidate, policy=policy, firewall=firewall
    )
    assert result.bundle.tier is MutationTier.TIER_C
    assert handoff.awaits_manual_signoff is True
    assert handoff.tier is MutationTier.TIER_C

    pointer_service, promotion_service = promotion_services(tmp_path)
    artifact_contract = artifact_contract_for(merged)
    review = promotion_service.prepare_review(
        handoff,
        policy,
        candidate=candidate,
        artifact_contract=artifact_contract,
        artifact_root=merged.root,
        firewall=firewall,
    )
    assert review.required_signoff_mode == "manual_signoff"
    assert review.artifact_contract.artifact_id == merged.artifact_id
    assert review.signoff_request.model_hash == merged.weights_sha256
    signoff = UserSignOff.approve(
        review.signoff_request,
        signer="test-user",
        approval_token="tier-c-manual-token",
        issued_at_ms=7,
        reason="reviewed real merged artifact hashes",
    )
    signed = promotion_service.sign_off(review, signoff, candidate=candidate)
    record = promotion_service.promote(
        signed,
        profile_name="rsi_profile",
        expected_current_pointer=None,
        candidate=candidate,
    )
    pointer = pointer_service.current_pointer("rsi_profile")
    assert pointer is not None
    assert record.action == "promote"
    assert record.tier is MutationTier.TIER_C
    assert pointer.version == 1
    assert pointer.artifact_id == merged.artifact_id
    assert pointer.artifact_kind.value == "merged_checkpoint"
    assert pointer.artifact_sha256 == artifact_contract.content_sha256
    assert pointer.model_checkpoint_hash == merged.weights_sha256
    assert pointer.gate_proof_sha256 == signed.derived_gate_proof.proof_sha256
    merged.verify_on_disk()
    assert record.candidate_binding_sha256 == candidate.binding_sha256
    assert evaluate_candidate(
        candidate,
        policy=policy,
        firewall=make_firewall(policy=policy),
        signoff_provider=approve_signoff_provider(),
    ).bundle.passed is True
    _ = review, signed, artifact_contract
