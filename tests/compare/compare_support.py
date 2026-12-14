"""Deterministic invented fixtures for the M5·4 Compare/lesson test suite.

Everything here uses invented content and resettable synthetic worlds: no
desktop, permission, network, account or personal data is involved.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
    ExperimentArm,
    ExperimentBudgets,
    ExperimentPins,
    ExperimentSpec,
    FinalistRule,
    Guardrail,
    MetricDirection,
    PrimaryMetric,
    ResetMode,
    ResetPolicy,
)
from pip_eval.generator.specs import FamilyName
from pip_eval.splits import SplitName
from pip_workbenches.compare.retention import FrozenInput, FrozenInputKind
from pip_workbenches.compare.spec import CompareSpec

HASH_A = "a" * 64
HASH_B = "b" * 64


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def planned_arm(
    arm_id: str,
    role: ArmRole,
    *,
    default: str = "noop",
    plan: dict[str, str] | None = None,
    description: str | None = None,
) -> ExperimentArm:
    parameters: dict[str, Any] = {"default": default}
    if plan is not None:
        parameters["plan"] = plan
    return ExperimentArm(
        arm_id=arm_id,
        role=role,
        adapter_id="builtin.planned",
        parameters=parameters,
        description=description or f"{arm_id} planned synthetic arm",
    )


def build_experiment_spec(
    *,
    arms: Sequence[ExperimentArm] | None = None,
    seeds: Sequence[int] = (0,),
    experiment_id: str = "compare-fixture-exp-1",
    title: str = "Invented Compare fixture experiment",
    hypothesis: str = "The variant arm changes verified completion versus baseline.",
    metric_id: str = "verified_completion_rate",
    metric_direction: MetricDirection = MetricDirection.HIGHER_IS_BETTER,
    minimum_meaningful_effect: float = 0.5,
    guardrails: Sequence[Guardrail] = (),
    template_ids: Sequence[str] = ("tmpl-file-a",),
    split_id: SplitName = SplitName.DEV_FAILURE_POOL,
    bootstrap_resamples: int = 50,
    order_seed: int = 17,
    candidate_arm_ids: Sequence[str] | None = None,
    fallback_arm_id: str | None = None,
) -> ExperimentSpec:
    resolved_arms = list(
        arms
        if arms is not None
        else [
            planned_arm("baseline", ArmRole.BASELINE, default="noop"),
            planned_arm(
                "variant", ArmRole.VARIANT, default="noop", description="variant noop"
            ),
            planned_arm(
                "control",
                ArmRole.NO_OP_CONTROL,
                default="noop",
                description="no-op control",
            ),
        ]
    )
    baseline = next(arm for arm in resolved_arms if arm.role is ArmRole.BASELINE)
    variants = [arm for arm in resolved_arms if arm.role is ArmRole.VARIANT]
    candidates = (
        list(candidate_arm_ids)
        if candidate_arm_ids is not None
        else [arm.arm_id for arm in variants][:1]
    )
    return ExperimentSpec.declare(
        experiment_id=experiment_id,
        title=title,
        hypothesis=hypothesis,
        primary_metric=PrimaryMetric(
            metric_id=metric_id,
            direction=metric_direction,
            definition="hand-written invented fixture primary metric definition",
        ),
        minimum_meaningful_effect=minimum_meaningful_effect,
        guardrails=list(guardrails),
        finalist_rule=FinalistRule(
            candidate_arm_ids=candidates,
            fallback_arm_id=fallback_arm_id or baseline.arm_id,
        ),
        arms=resolved_arms,
        pins=ExperimentPins(
            code_rev="m5.4-compare-fixture-v1",
            config_hash=HASH_A,
            input_hash=HASH_B,
            model_rev="invented-fixture-model-1",
            backend_rev="invented-synthetic-backend-1",
            tokenizer_rev="invented-tokenizer-1",
            processor_rev="invented-processor-1",
            evaluator_rev="m0.2-independent-1",
            determinism_limits=["invented deterministic fixture only; no real-model claim"],
        ),
        seeds=list(seeds),
        cluster_kind=ClusterKind.TASK,
        split_id=split_id,
        family_ids=[FamilyName.FILE_DIALOG],
        template_ids=list(template_ids),
        budgets=ExperimentBudgets(max_steps=8, timeout_ms=5_000, token_budget=200),
        cache_reset_policy=ResetPolicy(
            mode=ResetMode.RESET_BETWEEN_ARMS,
            detail="fixture cache reset between arms",
        ),
        memory_reset_policy=ResetPolicy(
            mode=ResetMode.RESET_BETWEEN_ARMS,
            detail="fixture memory reset between arms",
        ),
        order_seed=order_seed,
        bootstrap_resamples=bootstrap_resamples,
        perception_channels=[PerceptionChannel.PIXELS, PerceptionChannel.AX],
    )


def frozen_inputs_for(
    *,
    input_sha: str = HASH_B,
    baseline_hash: str = HASH_A,
) -> tuple[FrozenInput, ...]:
    return (
        FrozenInput(
            input_id="fixture-snapshot",
            kind=FrozenInputKind.WORLD_SNAPSHOT,
            sha256=input_sha,
            label="invented frozen synthetic world snapshot",
        ),
        FrozenInput(
            input_id="fixture-baseline",
            kind=FrozenInputKind.BASELINE_HASH,
            sha256=baseline_hash,
            label="invented frozen baseline hash",
        ),
    )


def build_compare_spec(
    *,
    compare_id: str = "compare-fixture-1",
    experiment_spec: ExperimentSpec | None = None,
    seeds: Sequence[int] | None = None,
    extra_arms: Sequence[ExperimentArm] | None = None,
    frozen_inputs: Sequence[FrozenInput] | None = None,
    baseline_hash: str = HASH_A,
    requested_settings: dict[str, Any] | None = None,
    effective_settings: dict[str, Any] | None = None,
    determinism_limits: Sequence[str] = (
        "invented deterministic fixture; fixed seed only",
    ),
    stochastic: bool = False,
    cross_model: bool = False,
    cross_model_disclosure: Any = None,
) -> CompareSpec:
    if experiment_spec is None:
        arms = [
            planned_arm("baseline", ArmRole.BASELINE, default="noop"),
            planned_arm("variant", ArmRole.VARIANT, default="noop"),
            planned_arm("control", ArmRole.NO_OP_CONTROL, default="noop"),
        ]
        if extra_arms is not None:
            arms.extend(extra_arms)
        experiment_spec = build_experiment_spec(
            arms=arms,
            seeds=seeds if seeds is not None else (0,),
        )
    requested = requested_settings or {
        "temperature": 0.0,
        "seed": 0,
        "max_seq_len": 512,
    }
    effective = effective_settings or {
        "temperature": 0.0,
        "seed": 0,
        "max_seq_len": 512,
    }
    return CompareSpec.declare(
        compare_id=compare_id,
        experiment_spec=experiment_spec,
        frozen_inputs=(
            frozen_inputs
            if frozen_inputs is not None
            else frozen_inputs_for(baseline_hash=baseline_hash)
        ),
        baseline_hash=baseline_hash,
        requested_settings=requested,
        effective_settings=effective,
        determinism_limits=determinism_limits,
        stochastic=stochastic,
        cross_model=cross_model,
        cross_model_disclosure=cross_model_disclosure,
    )


def make_attempt(
    arm_id: str,
    *,
    index: int = 0,
    status: TrialOutcomeStatus = TrialOutcomeStatus.COMPLETED,
    success: bool | None = None,
    verdict: EvaluationVerdict | None = None,
    false_completion: bool | None = None,
    steps: int = 1,
    mutating: int | None = None,
    tokens: int = 0,
    elapsed_ms: int = 10,
    detail: str | None = None,
) -> AttemptRecord:
    evaluated = status in {
        TrialOutcomeStatus.COMPLETED,
        TrialOutcomeStatus.NO_CHANGE,
    }
    if evaluated:
        if success is None:
            success = True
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
    if mutating is None:
        mutating = 0 if status is TrialOutcomeStatus.NO_CHANGE else 1 if evaluated else 0
    return AttemptRecord(
        attempt_index=index,
        arm_id=arm_id,
        adapter_id="builtin.planned",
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
) -> PairedTrialRecord:
    order = sorted(arms)
    token = "task-" + sha(f"task:{cluster_key}:{seed}")[:16]
    trial_id = "trial-" + sha(f"trial:{cluster_key}:{seed}")[:16]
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


def make_lesson_inputs() -> tuple[str, str]:
    return ("invented placeholder", "invented placeholder two")


def write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path
