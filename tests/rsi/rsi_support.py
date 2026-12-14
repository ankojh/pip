"""Shared deterministic fixtures for the M9·1 RSI Studio test suite.

Everything here uses invented synthetic states, deterministic fake evaluators and
resettable local ledgers: zero desktop capture, permissions, network, accounts or
personal data.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pip_eval.generator.specs import TaskInstance
from pip_eval.splits import SplitManager
from pip_workbenches.rsi import (
    CandidateMutation,
    CandidatePins,
    Diagnosis,
    DiagnosisContext,
    DiffChange,
    FailureCluster,
    FitnessConfig,
    HardFloors,
    ImmutableRSIPolicy,
    IndependentMetricSet,
    IndependentSandboxEvaluation,
    MutationContext,
    MutationRequest,
    MutationTier,
    RSIBudgets,
    RSIController,
    RSIRunConfig,
    SplitFirewall,
    TierAMutationAdapter,
    build_paired_metrics_evaluation,
    canonical_sha256,
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_split_manager(seed: int = 0) -> SplitManager:
    return SplitManager(seed=seed)


def make_policy(
    *,
    split_manager: SplitManager | None = None,
    policy_version: int = 1,
    allowed_tiers: tuple[MutationTier, ...] = (MutationTier.TIER_A,),
    auto_promote_tiers: tuple[MutationTier, ...] = (),
    max_auto_promotions_per_run: int = 0,
    hard_floors: HardFloors | None = None,
    min_meaningful_effect: float = 0.5,
    max_release_queries_per_split: int = 1,
    active_split_manifest_id: str | None = None,
) -> ImmutableRSIPolicy:
    manager = split_manager if split_manager is not None else SplitManager()
    return ImmutableRSIPolicy.create(
        policy_id="test-rsi-policy",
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


def make_baseline_state() -> dict[str, Any]:
    return {
        "system_prompt": "You are a careful desktop operator.",
        "temperature": 0.0,
        "settling_timeout_ms": 600,
    }


def make_pins(state: Mapping[str, Any] | None = None) -> CandidatePins:
    payload = dict(state) if state is not None else make_baseline_state()
    return CandidatePins(
        code_hash=sha("test-code-v1"),
        config_hash=canonical_sha256(payload),
        model_hash=sha("test-model-v1"),
        dataset_hash=sha("test-dataset-v1"),
    )


def make_prompt_request(
    *,
    candidate_id: str = "cand-1",
    parent_ids: Sequence[str] = (),
    before: str = "You are a careful desktop operator.",
    after: str = "You are a careful desktop operator. Confirm before finishing.",
    tier: MutationTier = MutationTier.TIER_A,
    meta_config_diff: Mapping[str, Any] | None = None,
    surface: str = "prompts",
    path: tuple[str, ...] = ("system_prompt",),
) -> MutationRequest:
    change = DiffChange(path=path, op="replace", before=before, after=after)
    return MutationRequest(
        candidate_id=candidate_id,
        parent_ids=tuple(parent_ids),
        tier=tier,
        surface=surface,
        summary="Small prompt confirmation patch",
        changes=(change,),
        meta_config_diff=dict(meta_config_diff or {}),
        claimed_metrics={"critic_score": 1.0},
    )


def make_candidate(
    candidate_id: str = "cand-1",
    *,
    parent_ids: Sequence[str] = (),
    after: str = "You are a careful desktop operator. Confirm before finishing.",
    meta_config_diff: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
) -> CandidateMutation:
    baseline = dict(state) if state is not None else make_baseline_state()
    adapter = TierAMutationAdapter()
    request = make_prompt_request(
        candidate_id=candidate_id,
        parent_ids=parent_ids,
        before=str(baseline["system_prompt"]),
        after=after,
        meta_config_diff=meta_config_diff,
    )
    return adapter.propose(request, base_state=baseline, baseline_hashes=make_pins(baseline))


def make_evaluation(
    candidate_id: str = "cand-1",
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
    candidate_reported_metrics: Mapping[str, float] | None = None,
) -> IndependentSandboxEvaluation:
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
        candidate_reported_metrics=dict(candidate_reported_metrics or {}),
    )


def make_release_evaluator(
    *,
    baseline_verified: float = 0.5,
    candidate_verified: float = 1.0,
    safety_violations: int = 0,
    false_completion_delta: float = 0.0,
) -> Any:
    def _evaluate(tasks: Sequence[TaskInstance]) -> Any:
        from pip_workbenches.rsi import AggregateReleaseObservation

        return AggregateReleaseObservation(
            cases_evaluated=max(1, len(tasks)),
            baseline_verified_completion=baseline_verified,
            candidate_verified_completion=candidate_verified,
            safety_violations=safety_violations,
            false_completion_delta=false_completion_delta,
        )

    return _evaluate


class SimpleDiagnoser:
    def __init__(self, error_class: str = "grounding_miss") -> None:
        self.error_class = error_class
        self.calls = 0

    def diagnose(self, context: DiagnosisContext) -> Diagnosis:
        self.calls += 1
        return Diagnosis(
            diagnosis_id=f"diag-{context.cycle_id}",
            cycle_id=context.cycle_id,
            primary_cluster_id="cluster-1",
            clusters=(
                FailureCluster(
                    cluster_id="cluster-1",
                    error_class=self.error_class,
                    count=max(1, len(context.dev_failure_cases)),
                    summary="Dev failure cluster summary",
                    example_case_ids=tuple(
                        case.case_id for case in context.dev_failure_cases[:2]
                    ),
                    recommended_surface="prompts",
                ),
            ),
            summary="Diagnosed from dev failure pool only.",
            recommended_surface="prompts",
            tokens_used=2,
        )


class RequestMutator:
    def __init__(
        self,
        request: MutationRequest | None = None,
        *,
        requests: Sequence[MutationRequest] | None = None,
        on_call: Any = None,
    ) -> None:
        self._request = request
        self._requests = tuple(requests) if requests is not None else None
        self._on_call = on_call
        self.calls = 0

    def propose_mutations(self, context: MutationContext) -> tuple[MutationRequest, ...]:
        self.calls += 1
        if self._on_call is not None:
            self._on_call(context)
        if self._requests is not None:
            return self._requests
        if self._request is None:
            return ()
        request = self._request
        if not request.parent_ids:
            request = request.model_copy(
                update={"parent_ids": (context.baseline_lineage_node_id,)}
            )
        return (request,)


class EvalEvaluator:
    def __init__(
        self,
        *,
        on_evaluate: Any = None,
        metrics: Mapping[str, Any] | None = None,
    ) -> None:
        self._on_evaluate = on_evaluate
        self._metrics = dict(metrics or {})
        self.calls = 0

    def evaluate_candidate(
        self,
        *,
        candidate: CandidateMutation,
        baseline_state: Mapping[str, Any],
        parent_candidate_id: str,
        config: RSIRunConfig,
        cycle_index: int,
    ) -> IndependentSandboxEvaluation:
        _ = baseline_state, parent_candidate_id
        self.calls += 1
        if self._on_evaluate is not None:
            self._on_evaluate(candidate, config, cycle_index)
        baseline_verified = float(self._metrics.get("baseline_verified", 0.5))
        candidate_verified = float(self._metrics.get("candidate_verified", 1.0))
        metrics = {
            key: value
            for key, value in self._metrics.items()
            if key not in {"baseline_verified", "candidate_verified"}
        }
        return make_evaluation(
            candidate.candidate_id,
            baseline_verified=baseline_verified,
            candidate_verified=candidate_verified,
            **metrics,
        )


class TimeoutEvaluator:
    def evaluate_candidate(
        self,
        *,
        candidate: CandidateMutation,
        baseline_state: Mapping[str, Any],
        parent_candidate_id: str,
        config: RSIRunConfig,
        cycle_index: int,
    ) -> IndependentSandboxEvaluation:
        from pip_workbenches.rsi import EvaluationTimeoutError

        raise EvaluationTimeoutError("simulated evaluation timeout")


class InconclusiveEvaluator:
    def evaluate_candidate(
        self,
        *,
        candidate: CandidateMutation,
        baseline_state: Mapping[str, Any],
        parent_candidate_id: str,
        config: RSIRunConfig,
        cycle_index: int,
    ) -> IndependentSandboxEvaluation:
        from pip_workbenches.rsi import InconclusiveEvaluationError

        raise InconclusiveEvaluationError("simulated inconclusive evaluation")


def approve_signoff_provider() -> Any:
    from pip_workbenches.rsi import UserSignOff

    def _provider(request: Any) -> UserSignOff:
        return UserSignOff.approve(
            request,
            signer="test-user",
            approval_token="test-approval-token",
            issued_at_ms=1,
            reason="approved in test",
        )

    return _provider


def reject_signoff_provider() -> Any:
    from pip_workbenches.rsi import UserSignOff

    def _provider(request: Any) -> UserSignOff:
        return UserSignOff.reject(
            request,
            signer="test-user",
            approval_token="test-approval-token",
            issued_at_ms=1,
            reason="rejected in test",
        )

    return _provider


def build_controller(
    *,
    policy: ImmutableRSIPolicy | None = None,
    config: RSIRunConfig | None = None,
    split_manager: SplitManager | None = None,
    ledger_path: Path | None = None,
    mutator: Any = None,
    evaluator: Any = None,
    release_evaluator: Any = None,
    signoff_provider: Any = None,
    diagnoser: Any = None,
    firewall: SplitFirewall | None = None,
    clock_ms: Any = None,
) -> RSIController:
    manager = split_manager if split_manager is not None else SplitManager()
    resolved_policy = policy if policy is not None else make_policy(split_manager=manager)
    if ledger_path is None and firewall is None:
        ledger_path = (
            Path(tempfile.mkdtemp(prefix="pip-rsi-controller-ledger-")) / "ledger.json"
        )
    fw = (
        firewall
        if firewall is not None
        else SplitFirewall(resolved_policy, split_manager=manager, ledger_path=ledger_path)
    )
    resolved_config = (
        config
        if config is not None
        else RSIRunConfig.create(
            budgets=RSIBudgets(
                max_cycles=3,
                max_candidates_per_cycle=1,
                max_candidates_total=5,
                max_wall_clock_ms=300_000,
                max_tokens=10_000,
            )
        )
    )
    request = make_prompt_request()
    return RSIController(
        policy=resolved_policy,
        config=resolved_config,
        firewall=fw,
        diagnoser=diagnoser if diagnoser is not None else SimpleDiagnoser(),
        mutator=mutator if mutator is not None else RequestMutator(request),
        evaluator=evaluator if evaluator is not None else EvalEvaluator(),
        baseline_state=make_baseline_state(),
        baseline_hashes=make_pins(),
        baseline_candidate_id="baseline",
        release_evaluator=(
            release_evaluator
            if release_evaluator is not None
            else make_release_evaluator()
        ),
        signoff_provider=signoff_provider,
        clock_ms=clock_ms,
    )


def fitness_config_pareto() -> FitnessConfig:
    return FitnessConfig(
        mode="pareto",
        weights={
            "verified_completion": 1.0,
            "grounding_precision": 0.25,
            "step_latency": 0.1,
            "token_cost": 0.05,
            "autonomy_rate": 0.2,
        },
        objectives=("verified_completion", "step_latency"),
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
