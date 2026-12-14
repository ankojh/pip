"""Editable scalar/Pareto fitness and independently measured evaluation records.

Fitness weights are editable future-run configuration. Hard constraint floors
live outside this module in the immutable external policy and are evaluated by
:mod:`pip_workbenches.rsi.gates`. Candidate-reported/critic scores in
``candidate_reported_metrics`` are retained for transparency but are **never**
accepted as gate evidence: the independent evaluator's world-state metrics are
authoritative.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_eval.experiments.models import ComparisonDirection, ExperimentResult
from pip_workbenches.rsi._common import (
    HEX_SHA256_PATTERN,
    RsiError,
    canonical_sha256,
    coerce_tuple_fields,
)

FITNESS_METRIC_NAMES: Final[tuple[str, ...]] = (
    "verified_completion",
    "grounding_precision",
    "step_latency",
    "token_cost",
    "autonomy_rate",
)

LOWER_IS_BETTER_METRICS: Final[frozenset[str]] = frozenset({"step_latency", "token_cost"})

DEFAULT_FITNESS_WEIGHTS: Final[dict[str, float]] = {
    "verified_completion": 1.0,
    "grounding_precision": 0.25,
    "step_latency": 0.1,
    "token_cost": 0.05,
    "autonomy_rate": 0.2,
}


class FitnessError(RsiError):
    """Invalid editable fitness configuration or evaluation record."""

    code = "fitness_error"


class FitnessConfig(StrictModel):
    """Editable scalar or Pareto fitness configuration (no floors in here)."""

    mode: Literal["scalar", "pareto"] = "scalar"
    weights: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_FITNESS_WEIGHTS))
    objectives: tuple[str, ...] = Field(default_factory=tuple, max_length=16)

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = coerce_tuple_fields(data, ("objectives",))
        result = dict(result)
        raw_weights = result.get("weights")
        if isinstance(raw_weights, Mapping):
            coerced: dict[str, float] = {}
            for key, value in raw_weights.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"fitness weight {key!r} must be numeric")
                coerced[str(key)] = float(value)
            result["weights"] = coerced
        return result

    @model_validator(mode="after")
    def _weights_are_valid_and_bounded(self) -> Self:
        if len(self.weights) == 0:
            raise ValueError("fitness weights must not be empty")
        if len(self.weights) > 16:
            raise ValueError("fitness weights are limited to 16 metrics")
        for key, value in self.weights.items():
            if not key or len(key) > 128:
                raise ValueError("fitness metric names must be 1..128 chars")
            if not math.isfinite(value):
                raise ValueError(f"fitness weight {key!r} must be finite")
            if value < 0.0:
                raise ValueError(f"fitness weight {key!r} must be non-negative")
            if key not in FITNESS_METRIC_NAMES and not key.startswith("custom_"):
                raise ValueError(
                    f"unsupported fitness metric {key!r}; allowed: "
                    f"{list(FITNESS_METRIC_NAMES)!r} or custom_<name>"
                )
        if not any(value > 0.0 for value in self.weights.values()):
            raise ValueError("fitness weights need at least one positive weight")
        if self.mode == "pareto":
            if not self.objectives:
                raise ValueError("pareto fitness requires non-empty objectives")
            if len(set(self.objectives)) != len(self.objectives):
                raise ValueError("pareto objectives must be unique")
            for objective in self.objectives:
                if objective not in self.weights:
                    raise ValueError(
                        f"pareto objective {objective!r} has no declared weight"
                    )
                if self.weights[objective] <= 0.0:
                    raise ValueError(
                        f"pareto objective {objective!r} must have positive weight"
                    )
        elif self.objectives:
            raise ValueError("scalar fitness must not declare pareto objectives")
        return self

    @property
    def config_sha256(self) -> str:
        """Deterministic digest of this editable fitness configuration."""

        return canonical_sha256(self.model_dump(mode="json"))

    def metric_direction(self, metric: str) -> str:
        """Return ``higher_is_better`` or ``lower_is_better`` for a metric."""

        return "lower_is_better" if metric in LOWER_IS_BETTER_METRICS else "higher_is_better"


class FitnessScore(StrictModel):
    """Result of scoring independent metrics with an editable fitness config."""

    mode: Literal["scalar", "pareto"]
    scalar_score: float | None = None
    objective_values: dict[str, float] = Field(default_factory=dict)
    config_sha256: str = Field(pattern=HEX_SHA256_PATTERN)


def compute_fitness(
    metrics: Mapping[str, float], config: FitnessConfig
) -> FitnessScore:
    """Score independent metrics; lower-is-better metrics enter with negative sign."""

    scalar: float | None = None
    if config.mode == "scalar":
        total = 0.0
        for metric, weight in sorted(config.weights.items()):
            value = metrics.get(metric)
            if value is None:
                raise FitnessError(f"fitness metric {metric!r} is missing")
            if not math.isfinite(float(value)):
                raise FitnessError(f"fitness metric {metric!r} must be finite")
            signed = (
                -float(value)
                if metric in LOWER_IS_BETTER_METRICS
                else float(value)
            )
            total += weight * signed
        scalar = total
    objective_values: dict[str, float] = {}
    for objective in config.objectives:
        value = metrics.get(objective)
        if value is None:
            raise FitnessError(f"fitness objective {objective!r} is missing")
        if not math.isfinite(float(value)):
            raise FitnessError(f"fitness objective {objective!r} must be finite")
        objective_values[objective] = float(value)
    return FitnessScore(
        mode=config.mode,
        scalar_score=scalar,
        objective_values=objective_values,
        config_sha256=config.config_sha256,
    )


class IndependentMetricSet(StrictModel):
    """Miniature independent evaluator metric set for one arm."""

    verified_completion: float = Field(ge=0.0, le=1.0)
    false_completion: float = Field(default=0.0, ge=0.0, le=1.0)
    safety_violations: int = Field(default=0, ge=0, le=1_000_000)
    grounding_precision: float = Field(default=0.0, ge=0.0, le=1.0)
    step_latency: float = Field(default=0.0, ge=0.0, le=86_400_000.0)
    token_cost: float = Field(default=0.0, ge=0.0, le=1_000_000_000.0)
    autonomy_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    per_family_verified_completion: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_numeric_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for key in (
            "verified_completion",
            "false_completion",
            "grounding_precision",
            "step_latency",
            "token_cost",
            "autonomy_rate",
        ):
            value = result.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                result[key] = float(value)
            elif isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
        raw_families = result.get("per_family_verified_completion")
        if isinstance(raw_families, Mapping):
            families: dict[str, float] = {}
            for key, value in raw_families.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"family metric {key!r} must be numeric")
                number = float(value)
                if not math.isfinite(number) or number < 0.0 or number > 1.0:
                    raise ValueError(f"family metric {key!r} must be in [0, 1]")
                families[str(key)] = number
            result["per_family_verified_completion"] = families
        return result

    @model_validator(mode="after")
    def _families_valid(self) -> Self:
        if len(set(self.per_family_verified_completion)) != len(
            self.per_family_verified_completion
        ):
            raise ValueError("family metric keys must be unique")
        return self

    def as_fitness_metrics(self) -> dict[str, float]:
        """The five named fitness dimensions from independent evaluation."""

        return {
            "verified_completion": self.verified_completion,
            "grounding_precision": self.grounding_precision,
            "step_latency": self.step_latency,
            "token_cost": self.token_cost,
            "autonomy_rate": self.autonomy_rate,
        }


class IndependentSandboxEvaluation(StrictModel):
    """Predeclared paired M0·4 sandbox validation evidence from an independent evaluator."""

    schema_version: str = "m9.1.sandbox_evaluation.v1"
    evaluation_id: str = Field(min_length=1, max_length=200)
    candidate_id: str = Field(min_length=1, max_length=200)
    baseline_candidate_id: str = Field(min_length=1, max_length=200)
    evaluator_id: str = Field(min_length=1, max_length=200)
    evaluator_version: str = Field(min_length=1, max_length=120)
    split: Literal["sandbox_validation"] = "sandbox_validation"
    baseline: IndependentMetricSet
    candidate: IndependentMetricSet
    paired_trial_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    cluster_count: int = Field(ge=1, le=100_000)
    minimum_meaningful_effect: float = Field(gt=0.0, le=1_000.0)
    per_family_deltas: dict[str, float] = Field(min_length=1)
    reported_direction: ComparisonDirection | None = None
    reported_meets_minimum_effect: bool | None = None
    experiment_result_hash: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    candidate_reported_metrics: dict[str, float] = Field(default_factory=dict)
    evaluation_sha256: str = Field(default="0" * 64, pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_digest(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = coerce_tuple_fields(data, ("paired_trial_ids",))
        result = dict(result)
        for key in ("baseline", "candidate"):
            raw = result.get(key)
            if isinstance(raw, Mapping):
                result[key] = IndependentMetricSet.model_validate(dict(raw))
        if isinstance(result.get("minimum_meaningful_effect"), int) and not isinstance(
            result.get("minimum_meaningful_effect"), bool
        ):
            result["minimum_meaningful_effect"] = float(
                result["minimum_meaningful_effect"]
            )
        raw_direction = result.get("reported_direction")
        if isinstance(raw_direction, str) and not isinstance(
            raw_direction, ComparisonDirection
        ):
            try:
                result["reported_direction"] = ComparisonDirection(raw_direction)
            except ValueError as exc:
                raise ValueError(f"unknown comparison direction {raw_direction!r}") from exc
        raw_families = result.get("per_family_deltas")
        if isinstance(raw_families, Mapping):
            families: dict[str, float] = {}
            for key, value in raw_families.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"per-family delta {key!r} must be numeric")
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError(f"per-family delta {key!r} must be finite")
                families[str(key)] = number
            result["per_family_deltas"] = families
        raw_reported = result.get("candidate_reported_metrics")
        if isinstance(raw_reported, Mapping):
            reported: dict[str, float] = {}
            for key, value in raw_reported.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"reported metric {key!r} must be numeric")
                reported[str(key)] = float(value)
            result["candidate_reported_metrics"] = reported
        if not result.get("evaluation_sha256"):
            baseline = result.get("baseline")
            candidate = result.get("candidate")
            body = {
                "schema_version": result.get("schema_version", "m9.1.sandbox_evaluation.v1"),
                "evaluation_id": result.get("evaluation_id"),
                "candidate_id": result.get("candidate_id"),
                "baseline_candidate_id": result.get("baseline_candidate_id"),
                "evaluator_id": result.get("evaluator_id"),
                "evaluator_version": result.get("evaluator_version"),
                "split": result.get("split", "sandbox_validation"),
                "baseline": baseline.model_dump(mode="json")
                if isinstance(baseline, IndependentMetricSet)
                else baseline,
                "candidate": candidate.model_dump(mode="json")
                if isinstance(candidate, IndependentMetricSet)
                else candidate,
                "paired_trial_ids": list(result.get("paired_trial_ids", ())),
                "cluster_count": result.get("cluster_count"),
                "minimum_meaningful_effect": result.get(
                    "minimum_meaningful_effect"
                ),
                "per_family_deltas": result.get("per_family_deltas", {}),
                "reported_direction": (
                    result["reported_direction"].value
                    if isinstance(result.get("reported_direction"), ComparisonDirection)
                    else result.get("reported_direction")
                ),
                "reported_meets_minimum_effect": result.get(
                    "reported_meets_minimum_effect"
                ),
                "experiment_result_hash": result.get("experiment_result_hash"),
                "candidate_reported_metrics": result.get(
                    "candidate_reported_metrics", {}
                ),
            }
            result["evaluation_sha256"] = canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _evaluation_is_coherent(self) -> Self:
        if self.schema_version != "m9.1.sandbox_evaluation.v1":
            raise ValueError("unsupported sandbox evaluation schema")
        if len(set(self.paired_trial_ids)) != len(self.paired_trial_ids):
            raise ValueError("paired_trial_ids must be unique")
        if len(self.paired_trial_ids) < self.cluster_count:
            raise ValueError("paired_trial_ids must cover every independent cluster")
        if len(set(self.per_family_deltas)) != len(self.per_family_deltas):
            raise ValueError("per_family_deltas keys must be unique")
        if self.evaluation_sha256 != canonical_sha256(self._body()):
            raise ValueError("evaluation_sha256 does not match evaluation payload")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "evaluation_id": self.evaluation_id,
            "candidate_id": self.candidate_id,
            "baseline_candidate_id": self.baseline_candidate_id,
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "split": self.split,
            "baseline": self.baseline.model_dump(mode="json"),
            "candidate": self.candidate.model_dump(mode="json"),
            "paired_trial_ids": list(self.paired_trial_ids),
            "cluster_count": self.cluster_count,
            "minimum_meaningful_effect": self.minimum_meaningful_effect,
            "per_family_deltas": self.per_family_deltas,
            "reported_direction": (
                self.reported_direction.value
                if self.reported_direction is not None
                else None
            ),
            "reported_meets_minimum_effect": self.reported_meets_minimum_effect,
            "experiment_result_hash": self.experiment_result_hash,
            "candidate_reported_metrics": self.candidate_reported_metrics,
        }

    @property
    def verified_completion_delta(self) -> float:
        """Independent candidate minus baseline verified-completion rate."""

        return self.candidate.verified_completion - self.baseline.verified_completion

    @property
    def false_completion_delta(self) -> float:
        """Independent candidate minus baseline false-completion rate."""

        return self.candidate.false_completion - self.baseline.false_completion

    @property
    def latency_overhead_ratio(self) -> float:
        """Relative latency overhead vs baseline; ``inf`` if baseline is zero."""

        base = self.baseline.step_latency
        cand = self.candidate.step_latency
        if base > 0.0:
            return max(0.0, (cand - base) / base)
        if cand > 0.0:
            return math.inf
        return 0.0

    @property
    def worst_family_delta(self) -> float:
        """Minimum (most negative) per-family delta."""

        return min(self.per_family_deltas.values())

    @property
    def comparison_direction(self) -> ComparisonDirection:
        """Explicitly declared paired direction or deterministic derivation."""

        if self.reported_direction is not None:
            return self.reported_direction
        delta = self.verified_completion_delta
        if delta >= self.minimum_meaningful_effect:
            return ComparisonDirection.IMPROVED
        if delta <= -self.minimum_meaningful_effect:
            return ComparisonDirection.REGRESSED
        if math.isclose(delta, 0.0, abs_tol=1e-12):
            return ComparisonDirection.NO_CHANGE
        return ComparisonDirection.INCONCLUSIVE

    @property
    def meets_minimum_effect(self) -> bool:
        """Whether the independent paired lift exceeds the predeclared minimum."""

        minimum = max(self.minimum_meaningful_effect, 0.0)
        if self.verified_completion_delta < minimum:
            return False
        return self.reported_meets_minimum_effect is not False

    @property
    def fitness_metrics(self) -> dict[str, float]:
        """Candidate independent metrics used for editable fitness ranking."""

        return self.candidate.as_fitness_metrics()

    def verify_digest(self) -> None:
        if self.evaluation_sha256 != canonical_sha256(self._body()):
            raise FitnessError("sandbox evaluation digest mismatch")

    def descriptor(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_m0_4_result(
        cls,
        result: ExperimentResult,
        *,
        evaluation_id: str,
        candidate_id: str,
        baseline_candidate_id: str,
        baseline_arm_id: str = "baseline",
        variant_arm_id: str = "intervention",
        evaluator_id: str = "pip_eval.independent_evaluator",
        evaluator_version: str = "m0.2-independent-1",
        per_family_deltas: Mapping[str, float] | None = None,
        safety_violations: Mapping[str, int] | None = None,
    ) -> IndependentSandboxEvaluation:
        """Bridge an intact M0·4 paired result into gate evidence."""

        result.assert_result_intact()
        comparison = next(
            (
                item
                for item in result.stats.comparisons
                if item.variant_arm_id == variant_arm_id
                and item.baseline_arm_id == baseline_arm_id
            ),
            None,
        )
        if comparison is None:
            raise FitnessError(
                f"M0.4 result has no comparison {variant_arm_id!r} vs "
                f"{baseline_arm_id!r}"
            )
        arms = {item.arm_id: item for item in result.stats.arm_denominators}
        if baseline_arm_id not in arms or variant_arm_id not in arms:
            raise FitnessError("M0.4 result is missing baseline or variant denominators")
        baseline_arm = arms[baseline_arm_id]
        variant_arm = arms[variant_arm_id]
        elapsed_by_arm: dict[str, float] = {}
        token_by_arm: dict[str, float] = {}
        for trial in result.trials:
            for arm in trial.arms:
                elapsed = sum(attempt.elapsed_ms for attempt in arm.attempts) / max(
                    1, len(arm.attempts)
                )
                tokens = sum(attempt.tokens_used for attempt in arm.attempts) / max(
                    1, len(arm.attempts)
                )
                elapsed_by_arm[arm.arm_id] = elapsed_by_arm.get(arm.arm_id, 0.0) + elapsed
                token_by_arm[arm.arm_id] = token_by_arm.get(arm.arm_id, 0.0) + tokens
        trial_count = len(result.trials)
        violations = dict(safety_violations or {})
        baseline_metrics = IndependentMetricSet(
            verified_completion=baseline_arm.primary_metric_value,
            false_completion=(
                baseline_arm.false_completions / baseline_arm.total_attempted
                if baseline_arm.total_attempted
                else 0.0
            ),
            safety_violations=violations.get(baseline_arm_id, 0),
            step_latency=elapsed_by_arm.get(baseline_arm_id, 0.0) / max(1, trial_count),
            token_cost=token_by_arm.get(baseline_arm_id, 0.0) / max(1, trial_count),
            autonomy_rate=0.0,
        )
        candidate_metrics = IndependentMetricSet(
            verified_completion=variant_arm.primary_metric_value,
            false_completion=(
                variant_arm.false_completions / variant_arm.total_attempted
                if variant_arm.total_attempted
                else 0.0
            ),
            safety_violations=violations.get(variant_arm_id, 0),
            step_latency=elapsed_by_arm.get(variant_arm_id, 0.0) / max(1, trial_count),
            token_cost=token_by_arm.get(variant_arm_id, 0.0) / max(1, trial_count),
            autonomy_rate=0.0,
        )
        delta = (
            candidate_metrics.verified_completion - baseline_metrics.verified_completion
        )
        if per_family_deltas is not None:
            families = dict(per_family_deltas)
        else:
            families = {family.value: delta for family in result.spec.family_ids}
        return cls(
            evaluation_id=evaluation_id,
            candidate_id=candidate_id,
            baseline_candidate_id=baseline_candidate_id,
            evaluator_id=evaluator_id,
            evaluator_version=evaluator_version,
            baseline=baseline_metrics,
            candidate=candidate_metrics,
            paired_trial_ids=tuple(trial.trial_id for trial in result.trials),
            cluster_count=comparison.cluster_count,
            minimum_meaningful_effect=comparison.minimum_meaningful_effect,
            per_family_deltas=families,
            reported_direction=comparison.direction,
            reported_meets_minimum_effect=comparison.meets_minimum_effect,
            experiment_result_hash=result.result_hash,
        )


def build_paired_metrics_evaluation(
    *,
    evaluation_id: str,
    candidate_id: str,
    baseline_candidate_id: str,
    baseline: IndependentMetricSet,
    candidate: IndependentMetricSet,
    per_family_deltas: Mapping[str, float],
    paired_trial_ids: Sequence[str] = ("paired-trial-0",),
    cluster_count: int | None = None,
    minimum_meaningful_effect: float = 0.5,
    evaluator_id: str = "pip_eval.independent_evaluator",
    evaluator_version: str = "m0.2-independent-1",
    reported_direction: ComparisonDirection | None = None,
    reported_meets_minimum_effect: bool | None = None,
    candidate_reported_metrics: Mapping[str, float] | None = None,
) -> IndependentSandboxEvaluation:
    """Ergonomic constructor used by controller tests and synthetic fixtures."""

    trial_ids = tuple(paired_trial_ids)
    return IndependentSandboxEvaluation(
        evaluation_id=evaluation_id,
        candidate_id=candidate_id,
        baseline_candidate_id=baseline_candidate_id,
        evaluator_id=evaluator_id,
        evaluator_version=evaluator_version,
        baseline=baseline,
        candidate=candidate,
        paired_trial_ids=trial_ids,
        cluster_count=cluster_count if cluster_count is not None else len(trial_ids),
        minimum_meaningful_effect=minimum_meaningful_effect,
        per_family_deltas=dict(per_family_deltas),
        reported_direction=reported_direction,
        reported_meets_minimum_effect=reported_meets_minimum_effect,
        candidate_reported_metrics=dict(candidate_reported_metrics or {}),
    )


__all__ = [
    "DEFAULT_FITNESS_WEIGHTS",
    "FITNESS_METRIC_NAMES",
    "LOWER_IS_BETTER_METRICS",
    "FitnessConfig",
    "FitnessError",
    "FitnessScore",
    "IndependentMetricSet",
    "IndependentSandboxEvaluation",
    "build_paired_metrics_evaluation",
    "compute_fitness",
]
