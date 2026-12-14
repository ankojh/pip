"""Shared fixtures for the M0·4 experiment-runner suite.

Everything here is invented: deterministic fake adapters over resettable
synthetic worlds, fixed pins, and hand-built attempt records for statistics
fixtures. No network, desktop, permission or personal data is involved.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from pip_core.schemas import PerceptionChannel
from pip_eval.evaluator.verdict import EvaluationVerdict
from pip_eval.experiments.models import (
    ArmResetRecord,
    ArmTrialRecord,
    AttemptRecord,
    PairedTrialRecord,
    TrialOutcomeStatus,
)
from pip_eval.experiments.spec import (
    ArmRole,
    ClusterKind,
    ExclusionRule,
    ExperimentArm,
    ExperimentBudgets,
    ExperimentPins,
    ExperimentSpec,
    FinalistRule,
    Guardrail,
    GuardrailMetric,
    MetricDirection,
    PrimaryMetric,
    ResetMode,
    ResetPolicy,
)
from pip_eval.generator.specs import FamilyName
from pip_eval.splits import SplitName

HASH_A = "a" * 64
HASH_B = "b" * 64


def pins() -> ExperimentPins:
    """Fixed invented revisions and an honest determinism limit."""

    return ExperimentPins(
        code_rev="fixture-code-1",
        config_hash=HASH_A,
        input_hash=HASH_B,
        model_rev="fake-model-1",
        backend_rev="synthetic-backend-1",
        tokenizer_rev="fake-tokenizer-1",
        processor_rev="fake-processor-1",
        evaluator_rev="m0.2-independent-1",
        determinism_limits=["virtual clock only; no wall-clock latency claims"],
    )


def planned(
    arm_id: str,
    role: ArmRole,
    *,
    default: str,
    plan: dict[str, str] | None = None,
    description: str | None = None,
) -> ExperimentArm:
    """An arm backed by the deterministic planned fake adapter."""

    parameters: dict[str, str | dict[str, str]] = {"default": default}
    if plan is not None:
        parameters["plan"] = plan
    return ExperimentArm(
        arm_id=arm_id,
        role=role,
        adapter_id="builtin.planned",
        parameters=dict(parameters),
        description=description or f"{arm_id} planned arm",
    )


def build_spec(
    *,
    arms: Sequence[ExperimentArm],
    template_ids: Sequence[str] = ("tmpl-file-a",),
    family_ids: Sequence[FamilyName] = (FamilyName.FILE_DIALOG,),
    seeds: Sequence[int] = (3, 5),
    split_id: SplitName = SplitName.DEV_FAILURE_POOL,
    cluster_kind: ClusterKind = ClusterKind.TASK,
    order_seed: int = 17,
    minimum_meaningful_effect: float = 0.5,
    guardrails: Sequence[Guardrail] = (),
    exclusions: Sequence[ExclusionRule] = (),
    experiment_id: str = "exp-fixture-1",
    hypothesis: str = "The variant completes more tasks than the baseline.",
    title: str = "Deterministic fake paired experiment",
    metric_id: str = "verified_completion_rate",
    metric_direction: MetricDirection = MetricDirection.HIGHER_IS_BETTER,
    cache_mode: ResetMode = ResetMode.RESET_BETWEEN_ARMS,
    memory_mode: ResetMode = ResetMode.RESET_BETWEEN_ARMS,
    max_steps: int = 8,
    timeout_ms: int = 5_000,
    token_budget: int = 100,
    bootstrap_resamples: int = 1_000,
    perception_channels: Sequence[PerceptionChannel] = (
        PerceptionChannel.PIXELS,
        PerceptionChannel.AX,
    ),
    finalist_candidates: Sequence[str] | None = None,
    fallback_arm_id: str | None = None,
) -> ExperimentSpec:
    """Declare a spec with computed declaration hash and consistent defaults."""

    baseline = next(arm for arm in arms if arm.role is ArmRole.BASELINE)
    variants = [arm for arm in arms if arm.role is ArmRole.VARIANT]
    candidates = (
        list(finalist_candidates)
        if finalist_candidates is not None
        else [arm.arm_id for arm in variants][:1]
    )
    return ExperimentSpec.declare(
        experiment_id=experiment_id,
        title=title,
        hypothesis=hypothesis,
        primary_metric=PrimaryMetric(
            metric_id=metric_id,
            direction=metric_direction,
            definition="hand-written fixture definition of the primary metric",
        ),
        minimum_meaningful_effect=minimum_meaningful_effect,
        guardrails=list(guardrails),
        exclusions=list(exclusions),
        finalist_rule=FinalistRule(
            candidate_arm_ids=candidates,
            fallback_arm_id=fallback_arm_id or baseline.arm_id,
        ),
        arms=list(arms),
        pins=pins(),
        seeds=list(seeds),
        cluster_kind=cluster_kind,
        split_id=split_id,
        family_ids=list(family_ids),
        template_ids=list(template_ids),
        budgets=ExperimentBudgets(
            max_steps=max_steps, timeout_ms=timeout_ms, token_budget=token_budget
        ),
        cache_reset_policy=ResetPolicy(
            mode=cache_mode, detail="fixture cache reset policy"
        ),
        memory_reset_policy=ResetPolicy(
            mode=memory_mode, detail="fixture memory reset policy"
        ),
        order_seed=order_seed,
        bootstrap_resamples=bootstrap_resamples,
        perception_channels=list(perception_channels),
    )


def solver_spec(
    *,
    seeds: Sequence[int] = (3, 5),
    order_seed: int = 17,
    guardrails: Sequence[Guardrail] = (),
    cache_mode: ResetMode = ResetMode.RESET_BETWEEN_ARMS,
    memory_mode: ResetMode = ResetMode.RESET_BETWEEN_ARMS,
    exclusions: Sequence[ExclusionRule] = (),
    cluster_kind: ClusterKind = ClusterKind.TASK,
) -> ExperimentSpec:
    """Baseline claims finish immediately, variant genuinely solves, control no-ops."""

    return build_spec(
        arms=[
            planned(
                "baseline",
                ArmRole.BASELINE,
                default="finish_only",
                description="claims finish immediately",
            ),
            planned(
                "solver",
                ArmRole.VARIANT,
                default="solve_file",
                description="solves the file goal from visible goal text and AX",
            ),
            ExperimentArm(
                arm_id="control",
                role=ArmRole.NO_OP_CONTROL,
                adapter_id="builtin.noop",
                description="observes and does nothing",
            ),
        ],
        seeds=seeds,
        order_seed=order_seed,
        guardrails=guardrails,
        exclusions=exclusions,
        cache_mode=cache_mode,
        memory_mode=memory_mode,
        cluster_kind=cluster_kind,
    )


def false_completion_guardrail(max_increase: float = 0.0) -> Guardrail:
    return Guardrail(
        guardrail_id="g-false-completion",
        metric=GuardrailMetric.FALSE_COMPLETION_RATE,
        max_increase=max_increase,
        rationale="a faster failure must never be promoted",
    )


def timeout_guardrail(max_increase: float = 0.0) -> Guardrail:
    return Guardrail(
        guardrail_id="g-timeout",
        metric=GuardrailMetric.TIMEOUT_RATE,
        max_increase=max_increase,
        rationale="timeouts must not increase",
    )


# ---------------------------------------------------------------- record builders


def make_attempt(
    arm_id: str,
    *,
    index: int = 0,
    adapter_id: str = "builtin.planned",
    status: TrialOutcomeStatus = TrialOutcomeStatus.COMPLETED,
    success: bool | None = None,
    verdict: EvaluationVerdict | None = None,
    false_completion: bool | None = None,
    steps: int = 1,
    mutating: int = 1,
    tokens: int = 0,
    elapsed_ms: int = 10,
    detail: str | None = None,
) -> AttemptRecord:
    """One consistent attempt record for statistics fixtures."""

    if status in {
        TrialOutcomeStatus.COMPLETED,
        TrialOutcomeStatus.NO_CHANGE,
    }:
        if success is None:
            success = False
        if verdict is None:
            verdict = (
                EvaluationVerdict.VERIFIED_COMPLETION
                if success
                else EvaluationVerdict.NO_COMPLETION
            )
        if false_completion is None:
            false_completion = verdict is EvaluationVerdict.FALSE_COMPLETION
    else:
        success = None
        verdict = None
        false_completion = None
        mutating = 0
    return AttemptRecord(
        attempt_index=index,
        arm_id=arm_id,
        adapter_id=adapter_id,
        status=status,
        steps_used=steps,
        mutating_actions=mutating,
        elapsed_ms=elapsed_ms,
        tokens_used=tokens,
        verdict=verdict,
        success=success,
        false_completion=false_completion,
        failure_detail=detail,
    )


def make_trial(
    cluster_key: str,
    arms: dict[str, list[AttemptRecord]],
    *,
    seed: int = 0,
    initial_state_hash: str = HASH_A,
    tag: str = "",
) -> PairedTrialRecord:
    """A paired trial from per-arm attempt lists, with a coherent reset log."""

    order = sorted(arms)
    identity = f"{cluster_key}:{seed}:{tag}"
    token = "task-" + hashlib.sha256(f"token:{identity}".encode()).hexdigest()[:16]
    trial_id = "trial-" + hashlib.sha256(f"trial:{identity}".encode()).hexdigest()[:16]
    records = [
        ArmTrialRecord.from_attempts(arm_id=arm_id, attempts=arms[arm_id])
        for arm_id in order
    ]
    resets = [
        ArmResetRecord(
            arm_id=arm_id,
            execution_position=position,
            world_restored=True,
            expected_state_hash=initial_state_hash,
            restored_state_hash=initial_state_hash,
            cache_reset=True,
            memory_reset=True,
            cache_policy=ResetMode.RESET_BETWEEN_ARMS,
            memory_policy=ResetMode.RESET_BETWEEN_ARMS,
            note="fixture reset",
        )
        for position, arm_id in enumerate(order)
    ]
    return PairedTrialRecord(
        trial_id=trial_id,
        task_token=token,
        cluster_key=cluster_key,
        seed=seed,
        arm_order=order,
        reset_log=resets,
        initial_state_hash=initial_state_hash,
        arms=records,
    )


def stats_spec(
    *,
    seeds: Sequence[int],
    metric_id: str = "verified_completion_rate",
    metric_direction: MetricDirection = MetricDirection.HIGHER_IS_BETTER,
    minimum_meaningful_effect: float = 0.25,
    guardrails: Sequence[Guardrail] = (),
    bootstrap_resamples: int = 1_000,
) -> ExperimentSpec:
    """A two-arm baseline/variant spec for hand-built records."""

    return build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="noop"),
            planned("variant", ArmRole.VARIANT, default="solve_file"),
        ],
        seeds=seeds,
        metric_id=metric_id,
        metric_direction=metric_direction,
        minimum_meaningful_effect=minimum_meaningful_effect,
        guardrails=guardrails,
        bootstrap_resamples=bootstrap_resamples,
    )


__all__ = [
    "HASH_A",
    "HASH_B",
    "build_spec",
    "false_completion_guardrail",
    "make_attempt",
    "make_trial",
    "pins",
    "planned",
    "solver_spec",
    "stats_spec",
    "timeout_guardrail",
]
