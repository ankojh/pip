"""Hand-calculated paired statistics, cluster weighting and verdict rules."""

from __future__ import annotations

import math

import pytest
from experiment_helpers import (
    ArmRole,
    build_spec,
    false_completion_guardrail,
    make_attempt,
    make_trial,
    planned,
    stats_spec,
)

from pip_eval.evaluator.verdict import EvaluationVerdict
from pip_eval.experiments import (
    ClusterKind,
    ComparisonDirection,
    ExperimentVerdict,
    MetricDirection,
    TrialOutcomeStatus,
    bootstrap_interval,
    bootstrap_seed,
    compute_clustered_stats,
    percentile,
    sample_mean,
    sample_standard_deviation,
    standard_error,
    t_critical_975,
    t_interval,
)


def _success(arm_id: str, *, index: int = 0, steps: int = 3):
    return make_attempt(
        arm_id,
        index=index,
        success=True,
        verdict=EvaluationVerdict.VERIFIED_COMPLETION,
        steps=steps,
    )


def _failure(arm_id: str, *, index: int = 0, steps: int = 3):
    return make_attempt(
        arm_id,
        index=index,
        success=False,
        verdict=EvaluationVerdict.NO_COMPLETION,
        steps=steps,
    )


def _false_completion(arm_id: str, *, index: int = 0):
    return make_attempt(
        arm_id,
        index=index,
        success=False,
        verdict=EvaluationVerdict.FALSE_COMPLETION,
        false_completion=True,
        steps=1,
    )


def test_hand_calculated_paired_mean_sd_se_and_t_interval() -> None:
    deltas = [0.5, 0.25, 0.75, 0.5]
    assert sample_mean(deltas) == pytest.approx(0.5)
    expected_sd = math.sqrt(0.125 / 3)
    assert sample_standard_deviation(deltas) == pytest.approx(expected_sd)
    expected_se = expected_sd / 2.0
    assert standard_error(deltas) == pytest.approx(expected_se)

    assert t_critical_975(3) == pytest.approx(3.182446)
    half_width = 3.182446 * expected_se
    low, high = t_interval(deltas) or (0.0, 0.0)
    assert low == pytest.approx(0.5 - half_width)
    assert high == pytest.approx(0.5 + half_width)
    assert low == pytest.approx(0.175193, abs=1e-5)
    assert high == pytest.approx(0.824807, abs=1e-5)


def test_bootstrap_interval_is_seeded_twice_identically() -> None:
    deltas = [index / 20 for index in range(20)]
    seed = bootstrap_seed(17, baseline_arm_id="baseline", variant_arm_id="variant")
    assert seed == bootstrap_seed(
        17, baseline_arm_id="baseline", variant_arm_id="variant"
    )
    assert seed != bootstrap_seed(
        18, baseline_arm_id="baseline", variant_arm_id="variant"
    )
    first = bootstrap_interval(deltas, resamples=400, seed=seed)
    second = bootstrap_interval(deltas, resamples=400, seed=seed)
    assert first == second
    assert first[0] <= sample_mean(deltas) <= first[1]
    assert 0.0 <= first[0] <= first[1] <= 0.95
    other = bootstrap_interval(deltas, resamples=400, seed=seed + 1)
    assert other != first
    labels = [first[0], first[1], other[0], other[1]]
    assert all(isinstance(value, float) for value in labels)


def test_percentile_uses_linear_interpolation() -> None:
    assert percentile([0.0, 1.0], 0.25) == pytest.approx(0.25)
    assert percentile([0.0, 1.0, 2.0], 0.5) == pytest.approx(1.0)
    assert percentile([4.0], 0.9) == pytest.approx(4.0)
    with pytest.raises(ValueError):
        percentile([], 0.5)
    with pytest.raises(ValueError):
        percentile([1.0], 1.5)


def test_clustered_stats_match_the_hand_calculated_fixture() -> None:
    spec = stats_spec(
        seeds=(0, 1, 2, 3),
        minimum_meaningful_effect=0.25,
        bootstrap_resamples=400,
    )
    trials = [
        make_trial(
            "cluster-a",
            {
                "baseline": [_success("baseline", index=0), _failure("baseline", index=1)],
                "variant": [_success("variant")],
            },
            seed=0,
        ),
        make_trial(
            "cluster-b",
            {
                "baseline": [
                    _success("baseline", index=0),
                    _success("baseline", index=1),
                    _success("baseline", index=2),
                    _failure("baseline", index=3),
                ],
                "variant": [_success("variant")],
            },
            seed=1,
        ),
        make_trial(
            "cluster-c",
            {
                "baseline": [
                    _success("baseline", index=0),
                    _failure("baseline", index=1),
                    _failure("baseline", index=2),
                    _failure("baseline", index=3),
                ],
                "variant": [_success("variant")],
            },
            seed=2,
        ),
        make_trial(
            "cluster-d",
            {
                "baseline": [_success("baseline", index=0), _failure("baseline", index=1)],
                "variant": [_success("variant")],
            },
            seed=3,
        ),
    ]
    stats = compute_clustered_stats(spec, trials)
    assert stats.cluster_count == 4
    assert stats.cluster_kind.value == "task"
    comparison = stats.comparisons[0]
    assert comparison.variant_arm_id == "variant"
    assert comparison.deltas == pytest.approx([0.5, 0.25, 0.75, 0.5])
    assert comparison.mean_delta == pytest.approx(0.5)
    assert comparison.sample_sd == pytest.approx(math.sqrt(0.125 / 3))
    assert comparison.standard_error == pytest.approx(math.sqrt(0.125 / 3) / 2.0)
    assert comparison.t_interval_low == pytest.approx(0.175193, abs=1e-5)
    assert comparison.t_interval_high == pytest.approx(0.824807, abs=1e-5)
    assert comparison.direction is ComparisonDirection.IMPROVED
    assert comparison.meets_minimum_effect is True
    assert comparison.bootstrap_seed == bootstrap_seed(
        17, baseline_arm_id="baseline", variant_arm_id="variant"
    )
    assert stats.verdict is ExperimentVerdict.IMPROVED
    assert stats.finalist_arm_id == "variant"
    assert stats.small_sample_warning is not None
    assert "4" in stats.small_sample_warning

    baseline = next(
        item for item in stats.arm_denominators if item.arm_id == "baseline"
    )
    variant = next(item for item in stats.arm_denominators if item.arm_id == "variant")
    assert baseline.total_attempted == 12
    assert baseline.verified_successes == 6
    assert baseline.primary_metric_value == pytest.approx(0.5)
    assert variant.total_attempted == 4
    assert variant.primary_metric_value == pytest.approx(1.0)


def test_equal_cluster_weighting_never_pools_dependent_steps() -> None:
    spec = stats_spec(seeds=(0, 1), minimum_meaningful_effect=0.1)
    trials = [
        make_trial(
            "cluster-a",
            {
                "baseline": [_success("baseline")],
                "variant": [
                    _success("variant", index=0),
                    _failure("variant", index=1),
                    _failure("variant", index=2),
                    _failure("variant", index=3),
                ],
            },
            seed=0,
        ),
        make_trial(
            "cluster-b",
            {
                "baseline": [_success("baseline")],
                "variant": [_failure("variant")],
            },
            seed=1,
        ),
    ]
    stats = compute_clustered_stats(spec, trials)
    comparison = stats.comparisons[0]
    # Cluster-weighted mean of [-0.75, -1.0] is -0.875; pooling all five variant
    # attempts against two baseline attempts would report -0.8 instead.
    assert comparison.mean_delta == pytest.approx(-0.875)
    assert comparison.mean_delta != pytest.approx(-0.8)
    baseline = next(
        item for item in stats.arm_denominators if item.arm_id == "baseline"
    )
    variant = next(item for item in stats.arm_denominators if item.arm_id == "variant")
    assert baseline.primary_metric_value == pytest.approx(1.0)
    assert variant.primary_metric_value == pytest.approx(0.125)
    assert variant.total_attempted == 5
    assert baseline.total_attempted == 2


def test_small_sample_warning_appears_below_five_clusters_only() -> None:
    spec = stats_spec(seeds=(0, 1, 2, 3, 4))
    four = [
        make_trial(
            f"cluster-{index}",
            {
                "baseline": [_failure("baseline")],
                "variant": [_success("variant")],
            },
            seed=index,
        )
        for index in range(4)
    ]
    assert compute_clustered_stats(spec, four).small_sample_warning is not None
    five = [
        make_trial(
            f"cluster-{index}",
            {
                "baseline": [_failure("baseline")],
                "variant": [_success("variant")],
            },
            seed=index,
        )
        for index in range(5)
    ]
    assert compute_clustered_stats(spec, five).small_sample_warning is None


def test_seed_clustering_aggregates_trials_before_comparing() -> None:
    spec = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="noop"),
            planned("variant", ArmRole.VARIANT, default="solve_file"),
        ],
        seeds=(3, 5),
        cluster_kind=ClusterKind.SEED,
    )
    # Two tasks share the same seed cluster: their arm values are averaged
    # before the paired delta, so the cluster still counts once.
    first = make_trial(
        "seed:3",
        {"baseline": [_failure("baseline")], "variant": [_success("variant")]},
        seed=3,
        tag="first",
    )
    second = make_trial(
        "seed:3",
        {"baseline": [_success("baseline")], "variant": [_success("variant")]},
        seed=3,
        tag="second",
    )
    other = make_trial(
        "seed:5",
        {"baseline": [_failure("baseline")], "variant": [_success("variant")]},
        seed=5,
    )
    stats = compute_clustered_stats(spec, [first, second, other])
    assert stats.cluster_kind is ClusterKind.SEED
    assert stats.cluster_count == 2
    comparison = stats.comparisons[0]
    assert comparison.deltas == pytest.approx([0.5, 1.0])
    assert comparison.mean_delta == pytest.approx(0.75)


def test_non_candidate_control_improvement_never_promotes_itself() -> None:
    spec = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="noop"),
            planned("variant", ArmRole.VARIANT, default="noop"),
            planned("control", ArmRole.MATCHED_CONTROL, default="noop"),
        ],
        seeds=(0, 1, 2),
        minimum_meaningful_effect=0.25,
    )
    trials = [
        make_trial(
            f"cluster-{index}",
            {
                "baseline": [_failure("baseline")],
                "variant": [_failure("variant")],
                "control": [_success("control")],
            },
            seed=index,
        )
        for index in range(3)
    ]
    stats = compute_clustered_stats(spec, trials)
    assert stats.verdict is ExperimentVerdict.NO_CHANGE
    assert stats.finalist_arm_id == "baseline"
    control_comparison = next(
        comparison
        for comparison in stats.comparisons
        if comparison.variant_arm_id == "control"
    )
    assert control_comparison.direction is ComparisonDirection.IMPROVED


def test_single_cluster_is_inconclusive_and_falls_back() -> None:
    spec = stats_spec(seeds=(0,))
    trial = make_trial(
        "cluster-a",
        {"baseline": [_failure("baseline")], "variant": [_success("variant")]},
    )
    stats = compute_clustered_stats(spec, [trial])
    comparison = stats.comparisons[0]
    assert comparison.direction is ComparisonDirection.INCONCLUSIVE
    assert comparison.t_interval_low is None
    assert comparison.standard_error is None
    assert stats.verdict is ExperimentVerdict.INCONCLUSIVE
    assert stats.finalist_arm_id == "baseline"


def test_uniform_regression_is_reported_and_no_variant_is_promoted() -> None:
    spec = stats_spec(seeds=(0, 1, 2, 3, 4), minimum_meaningful_effect=0.1)
    trials = [
        make_trial(
            f"cluster-{index}",
            {"baseline": [_success("baseline")], "variant": [_failure("variant")]},
            seed=index,
        )
        for index in range(5)
    ]
    stats = compute_clustered_stats(spec, trials)
    comparison = stats.comparisons[0]
    assert comparison.deltas == pytest.approx([-1.0] * 5)
    assert comparison.direction is ComparisonDirection.REGRESSED
    assert stats.verdict is ExperimentVerdict.REGRESSED
    assert stats.finalist_arm_id == "baseline"


def test_guardrail_failure_dominates_and_blocks_promotion() -> None:
    spec = stats_spec(
        seeds=(0, 1, 2),
        minimum_meaningful_effect=0.1,
        guardrails=(false_completion_guardrail(0.0),),
    )
    trials = [
        make_trial(
            f"cluster-{index}",
            {
                "baseline": [_success("baseline", index=0), _failure("baseline", index=1)],
                "variant": [
                    _success("variant", index=0),
                    _false_completion("variant", index=1),
                ],
            },
            seed=index,
        )
        for index in range(3)
    ]
    stats = compute_clustered_stats(spec, trials)
    guardrail = stats.guardrails[0]
    assert guardrail.guardrail_id == "g-false-completion"
    assert guardrail.baseline_value == pytest.approx(0.0)
    assert guardrail.variant_value == pytest.approx(0.5)
    assert guardrail.passed is False
    assert stats.comparisons[0].direction is ComparisonDirection.NO_CHANGE
    assert stats.verdict is ExperimentVerdict.GUARDRAIL_FAILED
    assert stats.finalist_arm_id == "baseline"


def test_lower_is_better_metric_normalises_improvement() -> None:
    spec = stats_spec(
        seeds=(0, 1),
        metric_id="mean_steps",
        metric_direction=MetricDirection.LOWER_IS_BETTER,
        minimum_meaningful_effect=1.0,
    )
    trials = [
        make_trial(
            f"cluster-{index}",
            {
                "baseline": [
                    _success("baseline", index=0, steps=6),
                    _success("baseline", index=1, steps=4),
                ],
                "variant": [_success("variant", steps=2)],
            },
            seed=index,
        )
        for index in range(2)
    ]
    stats = compute_clustered_stats(spec, trials)
    comparison = stats.comparisons[0]
    assert comparison.mean_delta == pytest.approx(-3.0)
    assert comparison.improvement_delta == pytest.approx(3.0)
    assert comparison.direction is ComparisonDirection.IMPROVED
    assert stats.verdict is ExperimentVerdict.IMPROVED
    assert stats.finalist_arm_id == "variant"


def test_statuses_are_preserved_in_raw_denominators() -> None:
    spec = stats_spec(seeds=(0, 1, 2))
    planned_statuses = [
        TrialOutcomeStatus.TIMEOUT,
        TrialOutcomeStatus.PARSE_ERROR,
        TrialOutcomeStatus.CANCELED,
    ]
    trials = [
        make_trial(
            f"cluster-{index}",
            {
                "baseline": [make_attempt("baseline", status=status)],
                "variant": [_success("variant")],
            },
            seed=index,
        )
        for index, status in enumerate(planned_statuses)
    ]
    stats = compute_clustered_stats(spec, trials)
    baseline = next(
        item for item in stats.arm_denominators if item.arm_id == "baseline"
    )
    assert baseline.total_attempted == 3
    assert baseline.valid == 0
    assert baseline.timeouts == 1
    assert baseline.parse_errors == 1
    assert baseline.canceled == 1
    assert baseline.verified_successes == 0
