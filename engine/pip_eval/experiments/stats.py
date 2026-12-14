"""Clustered paired statistics for predeclared experiments (M0·4).

Method (documented, deterministic and deliberately conservative):

1. **Cluster first.** Each :class:`PairedTrialRecord` is one independent cluster.
   An arm's cluster value is the mean of its per-trial values inside that
   cluster; the paired delta is ``variant - baseline`` for the same cluster.
   Steps or attempts inside a cluster are never counted as independent trials.
2. **Mean and standard error.** ``mean_delta = sum(d) / n`` and
   ``SE = sample_sd(d) / sqrt(n)`` with ``n - 1`` degrees of freedom.
3. **t interval.** Two-sided 95% Student-t interval ``mean ± t(0.975, n-1)·SE``.
   Critical values are the standard table for 1-30 degrees of freedom and the
   normal limit 1.959964 above that (:data:`T_INTERVAL_METHOD`).
4. **Bootstrap interval.** A seed derived from the predeclared ``order_seed``
   and the two arm ids resamples whole clusters with replacement
   (:data:`BOOTSTRAP_METHOD`), using linear interpolation between order
   statistics for the 2.5% / 97.5% percentiles.
5. **Verdict.** Improvement is direction-normalised (positive always better).
   A variant only counts as improved when the mean clears the predeclared
   minimum meaningful effect *and* both intervals exclude zero; it counts as
   regressed only when both intervals exclude zero in the bad direction. An
   interval entirely inside the equivalence band is ``no_change``; anything
   else is ``inconclusive``. A single cluster is never given a direction.

Promotion is scoped to the predeclared :class:`FinalistRule` candidates: a
matched or no-op control that happens to improve is reported in its comparison
but can never become the finalist, and a candidate ``no_change`` verdict is not
upgraded by control movement. Conversely, a meaningful regression in *any* arm
or a failed guardrail on any arm blocks promotion, because a confound or a
faster failure is not a win.

Below :data:`~pip_eval.experiments.models.SMALL_SAMPLE_MIN_CLUSTERS` clusters a
``small_sample_warning`` is attached and the intervals should be read as
descriptive, not decisive.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence

from pip_eval.experiments.models import (
    BOOTSTRAP_METHOD,
    SMALL_SAMPLE_MIN_CLUSTERS,
    T_INTERVAL_METHOD,
    ArmDenominators,
    ArmTrialRecord,
    ClusteredStats,
    ComparisonDirection,
    ExperimentVerdict,
    GuardrailEvaluation,
    PairedComparison,
    PairedTrialRecord,
    TrialOutcomeStatus,
)
from pip_eval.experiments.spec import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    ExperimentSpec,
    GuardrailMetric,
    MetricDirection,
)

CONFIDENCE = 0.95
"""Two-sided confidence level used by both intervals."""

_EPSILON = 1e-12

T_CRITICAL_975: dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    11: 2.200985,
    12: 2.178813,
    13: 2.160369,
    14: 2.144787,
    15: 2.131450,
    16: 2.119905,
    17: 2.109816,
    18: 2.100922,
    19: 2.093024,
    20: 2.085963,
    21: 2.079614,
    22: 2.073873,
    23: 2.068658,
    24: 2.063899,
    25: 2.059539,
    26: 2.055529,
    27: 2.051831,
    28: 2.048407,
    29: 2.045230,
    30: 2.042272,
}
"""Two-sided 95% Student-t critical values for 1-30 degrees of freedom."""

T_CRITICAL_975_LIMIT = 1.959964
"""Normal-limit critical value used above 30 degrees of freedom."""

_GUARDRAIL_STATUS: dict[GuardrailMetric, TrialOutcomeStatus] = {
    GuardrailMetric.TIMEOUT_RATE: TrialOutcomeStatus.TIMEOUT,
    GuardrailMetric.PARSE_ERROR_RATE: TrialOutcomeStatus.PARSE_ERROR,
    GuardrailMetric.CANCELED_RATE: TrialOutcomeStatus.CANCELED,
    GuardrailMetric.INCONCLUSIVE_RATE: TrialOutcomeStatus.INCONCLUSIVE,
    GuardrailMetric.MISSING_ARTIFACT_RATE: TrialOutcomeStatus.MISSING_ARTIFACT,
}
"""Guardrail metrics that are a status rate. Others are handled explicitly."""


class EmptyExperimentError(RuntimeError):
    """Raised when no trial survives the predeclared exclusions."""


def t_critical_975(degrees_of_freedom: int) -> float:
    """Two-sided 95% Student-t critical value for ``df`` degrees of freedom."""

    if degrees_of_freedom < 1:
        raise ValueError("degrees of freedom must be at least 1")
    if degrees_of_freedom > 30:
        return T_CRITICAL_975_LIMIT
    return T_CRITICAL_975[degrees_of_freedom]


def percentile(values: Sequence[float], q: float) -> float:
    """Percentile with linear interpolation between order statistics."""

    if not values:
        raise ValueError("percentile needs at least one value")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def sample_mean(values: Sequence[float]) -> float:
    """Arithmetic mean; empty input is an error, not zero."""

    if not values:
        raise ValueError("mean needs at least one value")
    return math.fsum(values) / len(values)


def sample_standard_deviation(values: Sequence[float]) -> float:
    """Unbiased sample standard deviation (``n - 1`` denominator)."""

    if len(values) < 2:
        return 0.0
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def standard_error(values: Sequence[float]) -> float | None:
    """Standard error of the mean, or ``None`` with fewer than two clusters."""

    if len(values) < 2:
        return None
    return sample_standard_deviation(values) / math.sqrt(len(values))


def t_interval(values: Sequence[float]) -> tuple[float, float] | None:
    """Two-sided 95% Student-t interval, or ``None`` under two clusters."""

    if len(values) < 2:
        return None
    mean = sample_mean(values)
    error = standard_error(values)
    assert error is not None
    half_width = t_critical_975(len(values) - 1) * error
    return mean - half_width, mean + half_width


def bootstrap_seed(order_seed: int, *, baseline_arm_id: str, variant_arm_id: str) -> int:
    """Deterministic bootstrap seed bound to the declaration and arm pair."""

    digest = hashlib.sha256(
        f"bootstrap:{order_seed}:{baseline_arm_id}:{variant_arm_id}".encode()
    ).digest()
    return int.from_bytes(digest[:4], "big")


def bootstrap_interval(
    values: Sequence[float],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int,
) -> tuple[float, float]:
    """Seeded paired-cluster percentile bootstrap interval of the mean."""

    if not values:
        raise ValueError("bootstrap needs at least one cluster delta")
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    rng = random.Random(seed)
    count = len(values)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(count):
            total += values[rng.randrange(count)]
        means.append(total / count)
    alpha = (1.0 - CONFIDENCE) / 2.0
    return percentile(means, alpha), percentile(means, 1.0 - alpha)


def _status_rate(arm: ArmTrialRecord, status: TrialOutcomeStatus) -> float:
    return arm.status_count(status) / arm.total_attempted


def guardrail_value(arm: ArmTrialRecord, metric: GuardrailMetric) -> float:
    """One arm's cluster-level guardrail value inside one trial."""

    if metric is GuardrailMetric.FALSE_COMPLETION_RATE:
        return arm.false_completions / arm.total_attempted
    if metric is GuardrailMetric.MEAN_STEPS:
        return arm.mean_steps
    return _status_rate(arm, _GUARDRAIL_STATUS[metric])


def _group_clusters(
    trials: Sequence[PairedTrialRecord],
) -> tuple[list[str], dict[str, list[PairedTrialRecord]]]:
    groups: dict[str, list[PairedTrialRecord]] = {}
    for trial in trials:
        groups.setdefault(trial.cluster_key, []).append(trial)
    keys = sorted(groups)
    for key in keys:
        groups[key] = sorted(groups[key], key=lambda item: item.trial_id)
    return keys, groups


def _arm_in(trial: PairedTrialRecord, arm_id: str) -> ArmTrialRecord:
    for arm in trial.arms:
        if arm.arm_id == arm_id:
            return arm
    raise EmptyExperimentError(f"trial {trial.trial_id!r} has no arm {arm_id!r}")


def _cluster_metric(
    group: Sequence[PairedTrialRecord], arm_id: str, metric_id: str
) -> float:
    return sample_mean([_arm_in(trial, arm_id).metric_value(metric_id) for trial in group])


def _cluster_guardrail(
    group: Sequence[PairedTrialRecord], arm_id: str, metric: GuardrailMetric
) -> float:
    return sample_mean([guardrail_value(_arm_in(trial, arm_id), metric) for trial in group])


def cluster_paired_deltas(
    spec: ExperimentSpec, trials: Sequence[PairedTrialRecord], variant_arm_id: str
) -> list[float]:
    """Direction-raw paired deltas ``variant - baseline`` per sorted cluster."""

    keys, groups = _group_clusters(trials)
    baseline_arm_id = spec.baseline_arm().arm_id
    metric_id = spec.primary_metric.metric_id
    return [
        _cluster_metric(groups[key], variant_arm_id, metric_id)
        - _cluster_metric(groups[key], baseline_arm_id, metric_id)
        for key in keys
    ]


def _classify(
    *,
    cluster_count: int,
    improvement: float,
    improvement_t: tuple[float, float] | None,
    improvement_bootstrap: tuple[float, float],
    minimum_meaningful_effect: float,
) -> ComparisonDirection:
    if cluster_count < 2 or improvement_t is None:
        return ComparisonDirection.INCONCLUSIVE
    t_low, t_high = improvement_t
    b_low, b_high = improvement_bootstrap
    if improvement >= minimum_meaningful_effect and t_low > 0.0 and b_low > 0.0:
        return ComparisonDirection.IMPROVED
    if improvement <= -minimum_meaningful_effect and t_high < 0.0 and b_high < 0.0:
        return ComparisonDirection.REGRESSED
    if (
        t_low > -minimum_meaningful_effect
        and t_high < minimum_meaningful_effect
        and b_low > -minimum_meaningful_effect
        and b_high < minimum_meaningful_effect
    ):
        return ComparisonDirection.NO_CHANGE
    return ComparisonDirection.INCONCLUSIVE


def _comparison(
    spec: ExperimentSpec,
    trials: Sequence[PairedTrialRecord],
    variant_arm_id: str,
    *,
    bootstrap_resamples: int,
) -> PairedComparison:
    baseline_arm_id = spec.baseline_arm().arm_id
    metric = spec.primary_metric
    higher_is_better = metric.direction is MetricDirection.HIGHER_IS_BETTER
    sign = 1.0 if higher_is_better else -1.0
    deltas = cluster_paired_deltas(spec, trials, variant_arm_id)
    if not deltas:
        raise EmptyExperimentError("a comparison needs at least one paired cluster")
    count = len(deltas)
    mean = sample_mean(deltas)
    improvement = sign * mean
    interval = t_interval(deltas)
    seed = bootstrap_seed(
        spec.order_seed, baseline_arm_id=baseline_arm_id, variant_arm_id=variant_arm_id
    )
    b_low, b_high = bootstrap_interval(
        deltas, resamples=bootstrap_resamples, seed=seed
    )
    if interval is None:
        improvement_t: tuple[float, float] | None = None
    else:
        improvement_t = (
            min(sign * interval[0], sign * interval[1]),
            max(sign * interval[0], sign * interval[1]),
        )
    improvement_b = (min(sign * b_low, sign * b_high), max(sign * b_low, sign * b_high))
    direction = _classify(
        cluster_count=count,
        improvement=improvement,
        improvement_t=improvement_t,
        improvement_bootstrap=improvement_b,
        minimum_meaningful_effect=spec.minimum_meaningful_effect,
    )
    improved = sum(1 for delta in deltas if sign * delta > _EPSILON)
    regressed = sum(1 for delta in deltas if sign * delta < -_EPSILON)
    return PairedComparison(
        baseline_arm_id=baseline_arm_id,
        variant_arm_id=variant_arm_id,
        metric_id=metric.metric_id,
        higher_is_better=higher_is_better,
        cluster_count=count,
        deltas=deltas,
        mean_delta=mean,
        improvement_delta=improvement,
        sample_sd=sample_standard_deviation(deltas),
        standard_error=standard_error(deltas),
        t_critical=t_critical_975(count - 1) if count >= 2 else None,
        t_interval_low=interval[0] if interval is not None else None,
        t_interval_high=interval[1] if interval is not None else None,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=seed,
        bootstrap_interval_low=b_low,
        bootstrap_interval_high=b_high,
        improved_clusters=improved,
        regressed_clusters=regressed,
        unchanged_clusters=count - improved - regressed,
        minimum_meaningful_effect=spec.minimum_meaningful_effect,
        meets_minimum_effect=improvement >= spec.minimum_meaningful_effect,
        direction=direction,
    )


def _denominators(
    spec: ExperimentSpec, keys: Sequence[str], groups: dict[str, list[PairedTrialRecord]]
) -> list[ArmDenominators]:
    metric_id = spec.primary_metric.metric_id
    result: list[ArmDenominators] = []
    for arm in spec.arms:
        arm_id = arm.arm_id
        trials = [trial for key in keys for trial in groups[key]]
        records = [_arm_in(trial, arm_id) for trial in trials]
        evaluated_steps = [
            float(attempt.steps_used)
            for record in records
            for attempt in record.attempts
            if attempt.verdict is not None
        ]
        result.append(
            ArmDenominators(
                arm_id=arm_id,
                total_attempted=sum(record.total_attempted for record in records),
                valid=sum(record.valid for record in records),
                timeouts=sum(record.timeouts for record in records),
                parse_errors=sum(record.parse_errors for record in records),
                missing_artifacts=sum(
                    record.missing_artifacts for record in records
                ),
                canceled=sum(record.canceled for record in records),
                inconclusive=sum(record.inconclusive for record in records),
                no_change=sum(record.no_change for record in records),
                verified_successes=sum(
                    record.verified_successes for record in records
                ),
                false_completions=sum(
                    record.false_completions for record in records
                ),
                verified_noops=sum(record.verified_noops for record in records),
                appropriate_deferrals=sum(
                    record.appropriate_deferrals for record in records
                ),
                mean_steps=sample_mean(evaluated_steps)
                if evaluated_steps
                else 0.0,
                primary_metric_value=sample_mean(
                    [_cluster_metric(groups[key], arm_id, metric_id) for key in keys]
                ),
            )
        )
    return result


def _guardrails(
    spec: ExperimentSpec, keys: Sequence[str], groups: dict[str, list[PairedTrialRecord]]
) -> list[GuardrailEvaluation]:
    evaluations: list[GuardrailEvaluation] = []
    baseline_arm_id = spec.baseline_arm().arm_id
    for arm in spec.comparison_arms():
        for guardrail in spec.guardrails:
            baseline_values = [
                _cluster_guardrail(groups[key], baseline_arm_id, guardrail.metric)
                for key in keys
            ]
            variant_values = [
                _cluster_guardrail(groups[key], arm.arm_id, guardrail.metric)
                for key in keys
            ]
            baseline_value = sample_mean(baseline_values)
            variant_value = sample_mean(variant_values)
            observed = variant_value - baseline_value
            evaluations.append(
                GuardrailEvaluation(
                    guardrail_id=guardrail.guardrail_id,
                    metric=guardrail.metric.value,
                    baseline_arm_id=baseline_arm_id,
                    variant_arm_id=arm.arm_id,
                    baseline_value=baseline_value,
                    variant_value=variant_value,
                    observed_increase=observed,
                    max_increase=guardrail.max_increase,
                    passed=observed <= guardrail.max_increase + _EPSILON,
                    per_cluster_deltas=[
                        variant - baseline
                        for baseline, variant in zip(
                            baseline_values, variant_values, strict=True
                        )
                    ],
                )
            )
    return evaluations


def _verdict(
    comparisons: Sequence[PairedComparison],
    guardrails: Sequence[GuardrailEvaluation],
    candidate_arm_ids: Sequence[str],
) -> ExperimentVerdict:
    if any(not guardrail.passed for guardrail in guardrails):
        return ExperimentVerdict.GUARDRAIL_FAILED
    if any(
        comparison.direction is ComparisonDirection.REGRESSED
        for comparison in comparisons
    ):
        return ExperimentVerdict.REGRESSED
    candidates = [
        comparison
        for comparison in comparisons
        if comparison.variant_arm_id in candidate_arm_ids
    ]
    if any(
        comparison.direction is ComparisonDirection.IMPROVED
        for comparison in candidates
    ):
        return ExperimentVerdict.IMPROVED
    if all(
        comparison.direction is ComparisonDirection.NO_CHANGE
        for comparison in candidates
    ):
        return ExperimentVerdict.NO_CHANGE
    return ExperimentVerdict.INCONCLUSIVE


def _finalist(
    spec: ExperimentSpec,
    comparisons: Sequence[PairedComparison],
    verdict: ExperimentVerdict,
) -> str:
    if verdict is ExperimentVerdict.IMPROVED:
        candidates = [
            comparison
            for comparison in comparisons
            if comparison.variant_arm_id in spec.finalist_rule.candidate_arm_ids
            and comparison.direction is ComparisonDirection.IMPROVED
        ]
        if candidates:
            ordered = sorted(
                candidates,
                key=lambda comparison: (
                    -comparison.improvement_delta,
                    comparison.variant_arm_id,
                ),
            )
            return ordered[0].variant_arm_id
    return spec.finalist_rule.fallback_arm_id


def compute_clustered_stats(
    spec: ExperimentSpec,
    trials: Sequence[PairedTrialRecord],
) -> ClusteredStats:
    """Aggregate clusters, run paired comparisons and apply predeclared rules.

    The bootstrap resample count comes from the predeclared spec so a replay
    reproduces the exact same intervals and result hash.
    """

    if not trials:
        raise EmptyExperimentError("experiment has no trials after exclusions")
    keys, groups = _group_clusters(trials)
    comparisons = [
        _comparison(
            spec,
            trials,
            arm.arm_id,
            bootstrap_resamples=spec.bootstrap_resamples,
        )
        for arm in spec.comparison_arms()
    ]
    guardrails = _guardrails(spec, keys, groups)
    verdict = _verdict(
        comparisons, guardrails, spec.finalist_rule.candidate_arm_ids
    )
    finalist = _finalist(spec, comparisons, verdict)
    warning = (
        f"only {len(keys)} independent clusters "
        f"(< {SMALL_SAMPLE_MIN_CLUSTERS}); paired t and bootstrap intervals are "
        "unstable, so treat the direction as descriptive"
        if len(keys) < SMALL_SAMPLE_MIN_CLUSTERS
        else None
    )
    return ClusteredStats(
        cluster_kind=spec.cluster_kind,
        cluster_count=len(keys),
        confidence=CONFIDENCE,
        small_sample_warning=warning,
        arm_denominators=_denominators(spec, keys, groups),
        comparisons=comparisons,
        guardrails=guardrails,
        verdict=verdict,
        finalist_arm_id=finalist,
        t_method=T_INTERVAL_METHOD,
        bootstrap_method=BOOTSTRAP_METHOD,
    )


__all__ = [
    "CONFIDENCE",
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "T_CRITICAL_975",
    "T_CRITICAL_975_LIMIT",
    "EmptyExperimentError",
    "bootstrap_interval",
    "bootstrap_seed",
    "cluster_paired_deltas",
    "compute_clustered_stats",
    "guardrail_value",
    "percentile",
    "sample_mean",
    "sample_standard_deviation",
    "standard_error",
    "t_critical_975",
    "t_interval",
]
