"""Shared deterministic fixtures for the M9·2 RSI promotion test suite.

All fixtures are synthetic/disposable local artifacts and deterministic fake
evaluators: zero desktop capture, zero permissions, zero network or accounts.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pip_eval.generator.specs import TaskInstance
from pip_eval.splits import SplitManager
from pip_workbenches.rsi import (
    AggregateReleaseObservation,
    CandidateMutation,
    CandidatePins,
    DiffChange,
    FitnessConfig,
    HardFloors,
    ImmutableRSIPolicy,
    IndependentMetricSet,
    LineageDAG,
    LineageNode,
    MutationRequest,
    MutationTier,
    RSIGateEvaluator,
    SplitFirewall,
    TierAMutationAdapter,
    UserSignOff,
    build_paired_metrics_evaluation,
    canonical_sha256,
)
from pip_workbenches.rsi_extensions import TierBMutationAdapter
from pip_workbenches.session.identity import EvidenceClass
from pip_workbenches.session.pointer_service import AtomicProfilePointerService
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)
from pip_workbenches.weights import (
    CheckpointArtifact,
    ModelMerger,
    WeightCheckpointManager,
    WeightSurgeon,
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_baseline_state_b() -> dict[str, Any]:
    return {
        "system_prompt": "You are a careful desktop operator.",
        "reasoning_flows": {
            "escalation_margin": 0.2,
            "best_of_n": 1,
            "critic_threshold": 0.7,
        },
        "routing": {"planner": "deterministic", "grounder": "baseline"},
        "stage_hooks": {"on_review": "read_only_tap"},
        "verifiers": {"critic_mode": "independent", "threshold": 0.7},
    }


def make_pins_b(state: Mapping[str, Any] | None = None) -> CandidatePins:
    payload = dict(state) if state is not None else make_baseline_state_b()
    return CandidatePins(
        code_hash=sha("test-code-b-v1"),
        config_hash=canonical_sha256(payload),
        model_hash=sha("test-model-b-v1"),
        dataset_hash=sha("test-dataset-b-v1"),
    )


def make_b_request(
    *,
    candidate_id: str = "cand-b-1",
    parent_ids: Sequence[str] = (),
    surface: str = "reasoning_flows",
    path: tuple[str, ...] = ("reasoning_flows", "escalation_margin"),
    before: Any = 0.2,
    after: Any = 0.35,
    op: str = "replace",
    meta_config_diff: Mapping[str, Any] | None = None,
    parameters: Mapping[str, Any] | None = None,
) -> MutationRequest:
    return MutationRequest(
        candidate_id=candidate_id,
        parent_ids=tuple(parent_ids),
        tier=MutationTier.TIER_B,
        surface=surface,
        summary=f"Tier B bounded mutation {candidate_id}",
        changes=(
            DiffChange(path=path, op=op, before=before, after=after),  # type: ignore[arg-type]
        ),
        meta_config_diff=dict(meta_config_diff or {}),
        parameters=dict(parameters or {}),
        claimed_metrics={"critic_score": 0.99},
    )


def make_b_candidate(
    *,
    candidate_id: str = "cand-b-1",
    parent_ids: Sequence[str] = (),
    surface: str = "reasoning_flows",
    path: tuple[str, ...] = ("reasoning_flows", "escalation_margin"),
    before: Any = 0.2,
    after: Any = 0.35,
    op: str = "replace",
    state: Mapping[str, Any] | None = None,
    lineage: LineageDAG | None = None,
) -> CandidateMutation:
    baseline = dict(state) if state is not None else make_baseline_state_b()
    adapter = TierBMutationAdapter(lineage=lineage)
    return adapter.propose(
        make_b_request(
            candidate_id=candidate_id,
            parent_ids=parent_ids,
            surface=surface,
            path=path,
            before=before,
            after=after,
            op=op,
        ),
        base_state=baseline,
        baseline_hashes=make_pins_b(baseline),
    )


def make_tier_a_candidate(
    candidate_id: str = "cand-a-1",
    *,
    after: str = "You are a careful desktop operator. Confirm before finishing.",
) -> CandidateMutation:
    baseline = {"system_prompt": "You are a careful desktop operator."}
    adapter = TierAMutationAdapter()
    request = MutationRequest(
        candidate_id=candidate_id,
        tier=MutationTier.TIER_A,
        surface="prompts",
        summary="Tier A prompt patch",
        changes=(
            DiffChange(
                path=("system_prompt",),
                op="replace",
                before=baseline["system_prompt"],
                after=after,
            ),
        ),
    )
    return adapter.propose(
        request,
        base_state=baseline,
        baseline_hashes=CandidatePins(
            code_hash=sha("test-code-a"),
            config_hash=canonical_sha256(baseline),
            model_hash=sha("test-model-a"),
            dataset_hash=sha("test-dataset-a"),
        ),
    )


def make_policy(
    *,
    split_manager: SplitManager | None = None,
    policy_version: int = 1,
    allowed_tiers: tuple[MutationTier, ...] = (
        MutationTier.TIER_A,
        MutationTier.TIER_B,
        MutationTier.TIER_C,
    ),
    auto_promote_tiers: tuple[MutationTier, ...] = (),
    max_auto_promotions_per_run: int = 0,
    hard_floors: HardFloors | None = None,
    min_meaningful_effect: float = 0.5,
    max_release_queries_per_split: int = 2,
    active_split_manifest_id: str | None = None,
) -> ImmutableRSIPolicy:
    manager = split_manager if split_manager is not None else SplitManager()
    return ImmutableRSIPolicy.create(
        policy_id="test-m9-2-rsi-policy",
        policy_version=policy_version,
        allowed_tiers=allowed_tiers,
        auto_promote_tiers=auto_promote_tiers,
        max_auto_promotions_per_run=max_auto_promotions_per_run,
        hard_floors=hard_floors
        if hard_floors is not None
        else HardFloors(max_per_family_drop=0.0, max_latency_overhead_ratio=0.5),
        active_split_manifest_id=(
            active_split_manifest_id
            if active_split_manifest_id is not None
            else manager.manifest().manifest_id
        ),
        min_meaningful_effect=min_meaningful_effect,
        max_release_queries_per_split=max_release_queries_per_split,
    )


def make_firewall(
    *,
    policy: ImmutableRSIPolicy | None = None,
    split_manager: SplitManager | None = None,
    ledger_path: Path | None = None,
) -> SplitFirewall:
    manager = split_manager if split_manager is not None else SplitManager()
    resolved_policy = policy if policy is not None else make_policy(split_manager=manager)
    if ledger_path is None:
        ledger_path = (
            Path(tempfile.mkdtemp(prefix="pip-rsi-firewall-ledger-")) / "ledger.json"
        )
    return SplitFirewall(resolved_policy, split_manager=manager, ledger_path=ledger_path)


def make_evaluation(
    candidate_id: str,
    *,
    baseline_verified: float = 0.5,
    candidate_verified: float = 1.0,
    baseline_false: float = 0.0,
    candidate_false: float = 0.0,
    baseline_latency: float = 100.0,
    candidate_latency: float = 100.0,
    safety_violations: int = 0,
    per_family_deltas: Mapping[str, float] | None = None,
    minimum_meaningful_effect: float = 0.5,
    reported_direction: str | None = None,
    reported_meets: bool | None = None,
) -> Any:
    delta = candidate_verified - baseline_verified
    families = (
        dict(per_family_deltas)
        if per_family_deltas is not None
        else {"file_dialog": delta}
    )
    return build_paired_metrics_evaluation(
        evaluation_id=f"eval-{candidate_id}",
        candidate_id=candidate_id,
        baseline_candidate_id="baseline",
        baseline=IndependentMetricSet(
            verified_completion=baseline_verified,
            false_completion=baseline_false,
            safety_violations=0,
            step_latency=baseline_latency,
            token_cost=12.0,
            autonomy_rate=0.8,
        ),
        candidate=IndependentMetricSet(
            verified_completion=candidate_verified,
            false_completion=candidate_false,
            safety_violations=safety_violations,
            step_latency=candidate_latency,
            token_cost=12.0,
            autonomy_rate=0.9,
        ),
        per_family_deltas=families,
        paired_trial_ids=("trial-0", "trial-1", "trial-2"),
        minimum_meaningful_effect=minimum_meaningful_effect,
        reported_direction=reported_direction,  # type: ignore[arg-type]
        reported_meets_minimum_effect=reported_meets,
    )


def make_release_evaluator(
    *,
    baseline_verified: float = 0.5,
    candidate_verified: float = 1.0,
    safety_violations: int = 0,
    false_completion_delta: float = 0.0,
) -> Callable[[Sequence[TaskInstance]], AggregateReleaseObservation]:
    def _evaluate(tasks: Sequence[TaskInstance]) -> AggregateReleaseObservation:
        return AggregateReleaseObservation(
            cases_evaluated=max(1, len(tasks)),
            baseline_verified_completion=baseline_verified,
            candidate_verified_completion=candidate_verified,
            safety_violations=safety_violations,
            false_completion_delta=false_completion_delta,
        )

    return _evaluate


def approve_signoff_provider() -> Callable[[Any], UserSignOff]:
    def _provider(request: Any) -> UserSignOff:
        return UserSignOff.approve(
            request,
            signer="test-user",
            approval_token="test-manual-approval-token",
            issued_at_ms=1,
            reason="approved exact reviewed payload in test",
        )

    return _provider


def evaluate_candidate(
    candidate: CandidateMutation,
    *,
    policy: ImmutableRSIPolicy | None = None,
    firewall: SplitFirewall | None = None,
    signoff_provider: Any = None,
    evaluation: Any = None,
    release_evaluator: Any = None,
    auto_promotions_used: int = 0,
) -> Any:
    resolved_policy = policy if policy is not None else make_policy()
    fw = (
        firewall
        if firewall is not None
        else make_firewall(policy=resolved_policy)
    )
    return RSIGateEvaluator().evaluate(
        candidate=candidate,
        sandbox_evaluation=(
            evaluation
            if evaluation is not None
            else make_evaluation(candidate.candidate_id)
        ),
        policy=resolved_policy,
        firewall=fw,
        release_evaluator=(
            release_evaluator if release_evaluator is not None else make_release_evaluator()
        ),
        signoff_provider=signoff_provider,
        fitness_config=FitnessConfig(),
        auto_promotions_used=auto_promotions_used,
    )


def make_handoff(
    candidate: CandidateMutation,
    *,
    policy: ImmutableRSIPolicy | None = None,
    firewall: SplitFirewall | None = None,
    signoff_provider: Any = None,
    evaluation: Any = None,
    auto_promotions_used: int = 0,
) -> Any:
    result = evaluate_candidate(
        candidate,
        policy=policy,
        firewall=firewall,
        signoff_provider=signoff_provider,
        evaluation=evaluation,
        auto_promotions_used=auto_promotions_used,
    )
    handoff = RSIGateEvaluator().build_promotion_handoff(result)
    return result, handoff


def make_lineage_with_nodes(
    *candidates: CandidateMutation,
) -> tuple[LineageDAG, tuple[LineageNode, ...]]:
    """Create root baseline -> candidate1 -> candidate2 deterministic lineage."""

    lineage = LineageDAG()
    root = lineage.add_baseline(
        candidate_id="baseline",
        tier=MutationTier.TIER_A,
        diff_hash=sha("baseline-diff"),
        code_hash=sha("baseline-code"),
        config_hash=sha("baseline-config"),
        model_hash=sha("baseline-model"),
        dataset_hash=sha("baseline-dataset"),
        metadata={"base_weights_sha256": sha("baseline-model")},
    )
    nodes: list[LineageNode] = []
    parent_id = root.node_id
    for candidate in candidates:
        node = lineage.add_node(
            candidate_id=candidate.candidate_id,
            parent_ids=(parent_id,),
            tier=candidate.tier,
            diff_hash=candidate.diff_hash,
            code_hash=candidate.code_hash,
            config_hash=candidate.config_hash,
            model_hash=candidate.model_hash,
            dataset_hash=candidate.dataset_hash,
            metadata={
                "artifact_hash": candidate.model_hash,
                "weights_sha256": candidate.model_hash,
                "base_weights_sha256": sha("baseline-model"),
            },
        )
        nodes.append(node)
        parent_id = node.node_id
    return lineage, (root, *nodes)


def tiny_config(**overrides: object) -> ReferenceTransformerConfig:
    fields: dict[str, object] = {
        "d_model": 8,
        "d_mlp": 8,
        "n_layers": 1,
        "n_heads": 1,
        "max_seq_len": 16,
        "seed": 0,
    }
    fields.update(overrides)
    return ReferenceTransformerConfig(**fields)  # type: ignore[arg-type]


def make_weight_base(
    root: Path,
    *,
    config: ReferenceTransformerConfig | None = None,
) -> tuple[WeightCheckpointManager, CheckpointArtifact]:
    manager = WeightCheckpointManager(root)
    backend = ReferenceTransformer(config if config is not None else tiny_config())
    base = manager.register_base(backend)
    return manager, base


def make_merged_weight_artifact(
    root: Path,
    *,
    artifact_id: str = "merge-c",
) -> tuple[WeightCheckpointManager, CheckpointArtifact, CheckpointArtifact]:
    manager, base = make_weight_base(root)
    surgeon = WeightSurgeon(manager)
    first = surgeon.scale_slice(
        base,
        tensor_name="lm_head.weight",
        axis=1,
        start=1,
        stop=3,
        factor=0.5,
        artifact_id="merge-a",
    )
    second = surgeon.scale_slice(
        base,
        tensor_name="lm_head.weight",
        axis=1,
        start=2,
        stop=4,
        factor=0.5,
        artifact_id="merge-b",
    )
    merged = ModelMerger(manager).linear_interpolate(
        first, second, 0.5, artifact_id=artifact_id
    )
    return manager, base, merged


def make_tier_c_request(
    merged: CheckpointArtifact,
    base: CheckpointArtifact,
    *,
    candidate_id: str = "tier-c-1",
    parent_ids: Sequence[str] = (),
    expected_artifact_hash: str | None = None,
    expected_base_weights: str | None = None,
    method: str = "linear",
    extra_parameters: Mapping[str, Any] | None = None,
) -> MutationRequest:
    parameters: dict[str, Any] = {
        "artifact_root": str(merged.root),
        "expected_artifact_hash": (
            merged.manifest.artifact_hash
            if expected_artifact_hash is None
            else expected_artifact_hash
        ),
        "expected_weights_sha256": merged.weights_sha256,
        "expected_base_weights_sha256": (
            base.weights_sha256 if expected_base_weights is None else expected_base_weights
        ),
        "method": method,
    }
    if extra_parameters:
        parameters.update(extra_parameters)
    return MutationRequest(
        candidate_id=candidate_id,
        parent_ids=tuple(parent_ids),
        tier=MutationTier.TIER_C,
        surface="merged_checkpoints",
        summary="Tier C merged artifact candidate",
        changes=(),
        parameters=parameters,
    )


def tier_c_pins(base: CheckpointArtifact, *, dataset_hash: str | None = None) -> CandidatePins:
    return CandidatePins(
        code_hash=sha("test-code-c-v1"),
        config_hash=sha("test-config-c-v1"),
        model_hash=base.weights_sha256,
        dataset_hash=dataset_hash if dataset_hash is not None else sha("test-dataset-c-v1"),
    )


def make_sft_trained_artifact(
    root: Path,
) -> tuple[WeightCheckpointManager, CheckpointArtifact, Any, str]:
    """Train a genuinely real tiny SFT full-clone artifact on M5·3."""

    from pip_workbenches.training import (
        CuratedTraceRecord,
        DatasetCurator,
        SFTConfig,
        SFTMode,
        SFTTrainer,
        TrainingBudgets,
    )
    from pip_workbenches.training import SplitFirewall as TrainingSplitFirewall

    manager, base = make_weight_base(root, config=tiny_config(max_seq_len=128))
    curator = DatasetCurator(TrainingSplitFirewall())
    record = CuratedTraceRecord(
        record_id="rec-1",
        prompt="say hi",
        response="hi",
        source_kind="synthetic_trajectory",
        task_id="task-safe-sft-1",
        template_family="tmpl-form-b",
        provenance_lineage=TrainingSplitFirewall.lineage_hash_for(
            "task-safe-sft-1", "tmpl-form-b"
        ),
        approved=True,
        notes="invented SFT fixture",
    )
    dataset = curator.curate_sft(
        (record,), dataset_id="m9-2-sft-ds", version=1, created_at_ms=0
    )
    trainer = SFTTrainer(
        manager=manager,
        base_artifact=base,
        config=SFTConfig(
            learning_rate=0.1,
            mode=SFTMode.FULL_CLONE,
            seed=0,
            batch_size=1,
        ),
    )
    outcome = trainer.fit(
        dataset,
        job_id="sft-m9-2",
        total_steps=1,
        budgets=TrainingBudgets(
            max_steps=4,
            max_wall_seconds=60.0,
            max_peak_memory_bytes=2 * 1024 * 1024 * 1024,
            max_disk_bytes=128 * 1024 * 1024,
        ),
    )
    assert outcome.artifact is not None
    return manager, base, outcome.artifact, dataset.dataset_sha256


def artifact_contract_for(
    artifact: CheckpointArtifact,
    *,
    evaluation_hashes: Sequence[str] = (),
) -> Any:
    return artifact.to_artifact_contract(
        created_at_ms=artifact.manifest.created_at_ms,
        evidence_class=EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER,
        evaluation_hashes=tuple(evaluation_hashes),
        produced_by=artifact.manifest.produced_by,
    )


def promotion_services(
    tmp_path: Path,
    *,
    clock: Callable[[], int] | None = None,
    lineage: LineageDAG | None = None,
) -> tuple[AtomicProfilePointerService, Any]:
    from pip_workbenches.rsi_extensions import RSIPromotionService

    ticks = {"now": 1_000}

    def _clock() -> int:
        if clock is not None:
            return clock()
        ticks["now"] += 1
        return ticks["now"]

    pointer_service = AtomicProfilePointerService(
        tmp_path / "pointers", clock_ms=_clock
    )
    promotion_service = RSIPromotionService(
        tmp_path / "promotion",
        pointer_service=pointer_service,
        lineage=lineage,
        clock_ms=_clock,
    )
    return pointer_service, promotion_service


__all__ = [
    "approve_signoff_provider",
    "artifact_contract_for",
    "evaluate_candidate",
    "make_b_candidate",
    "make_b_request",
    "make_baseline_state_b",
    "make_evaluation",
    "make_firewall",
    "make_handoff",
    "make_lineage_with_nodes",
    "make_merged_weight_artifact",
    "make_pins_b",
    "make_policy",
    "make_release_evaluator",
    "make_sft_trained_artifact",
    "make_tier_a_candidate",
    "make_tier_c_request",
    "make_weight_base",
    "promotion_services",
    "sha",
    "tier_c_pins",
    "tiny_config",
]
