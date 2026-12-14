"""Matched-budget tier comparison, threshold fitting and the committed baseline."""

from __future__ import annotations

import re

import pytest
from m2_benchmark import M2BenchmarkReport
from m2_support import run_task

from pip_core.operator.decoding import ScoreUnit
from pip_core.operator.routing import (
    ComputeTier,
    FrozenSplitAccessError,
    MarginSample,
    RouterThresholds,
    fit_thresholds,
)
from pip_core.schemas.goldens import repo_root
from pip_eval.splits import SplitManager, SplitName


def test_tier_arms_use_matched_caps_and_report_every_call(
    benchmark_report: M2BenchmarkReport,
) -> None:
    assert len(benchmark_report.tiers) == 4
    for arm in benchmark_report.tiers:
        assert arm.attempts == 4
        assert arm.completion_attempts == 3
        assert arm.verified_completion == 3
        assert arm.false_completion == 0
        assert arm.timeouts == 0
        assert arm.candidate_failures == 0
        assert arm.candidate_calls >= arm.attempts


def test_tier_2_spends_more_candidates_for_the_same_outcome(
    benchmark_report: M2BenchmarkReport,
) -> None:
    arms = {arm.label: arm for arm in benchmark_report.tiers}
    tier0 = arms["Tier 0 forced single-pass"]
    tier1 = arms["Tier 1 forced critique"]
    tier2 = arms["Tier 2 forced Best-of-N"]
    adaptive = arms["Adaptive (fitted thresholds)"]
    assert tier0.thinking_tokens == 0
    assert tier1.thinking_tokens > 0
    assert tier2.thinking_tokens > tier1.thinking_tokens
    assert tier2.candidates > 2 * tier0.candidates
    assert tier2.candidate_calls == tier0.candidate_calls
    # Null finding: the extra compute bought no measured accuracy on this set.
    assert (
        tier0.verified_completion
        == tier1.verified_completion
        == tier2.verified_completion
        == adaptive.verified_completion
    )
    assert tier0.false_completion == tier2.false_completion == 0


def test_forced_tier_is_recorded_on_every_trace() -> None:
    manager = SplitManager(seed=0)
    task = manager.generate(SplitName.DEV_FAILURE_POOL, "tmpl-form-a", seed=1)
    run = run_task(
        task,
        thresholds=RouterThresholds(force_tier=ComputeTier.TIER_2),
        max_actions=24,
    )
    assert run.verdict == "verified_completion"
    assert set(run.tier_counts) == {"tier_2"}


def test_router_thresholds_are_fitted_on_development_data_only(
    benchmark_report: M2BenchmarkReport,
) -> None:
    fit = benchmark_report.thresholds.fit
    assert fit is not None
    assert fit.split == "dev_failure_pool"
    assert fit.sample_size == 4
    assert fit.method == "density_p50"
    assert 0.0 <= benchmark_report.thresholds.margin_floor <= 1.0
    assert 0.0 < benchmark_report.thresholds.density_floor <= 1.0


def test_fitting_refuses_the_frozen_release_split() -> None:
    with pytest.raises(FrozenSplitAccessError):
        fit_thresholds(
            [
                MarginSample(
                    split="frozen_release",
                    margin=0.9,
                    failed=False,
                    dense=True,
                    density=0.9,
                )
            ]
        )


def test_density_floor_uses_the_median_when_densities_are_present() -> None:
    samples = [
        MarginSample(split="dev_failure_pool", margin=None, failed=False, dense=False, density=0.1),
        MarginSample(split="dev_failure_pool", margin=None, failed=False, dense=False, density=0.3),
        MarginSample(split="dev_failure_pool", margin=None, failed=True, dense=True, density=0.8),
    ]
    thresholds = fit_thresholds(samples)
    assert thresholds.fit is not None
    assert thresholds.fit.method == "density_p50"
    assert thresholds.density_floor == pytest.approx(0.3)


def test_committed_baseline_matches_the_generated_report(
    benchmark_report: M2BenchmarkReport,
) -> None:
    committed = repo_root() / "docs" / "baselines" / "m2.md"
    assert committed.is_file()
    expected = benchmark_report.markdown()
    actual = committed.read_text(encoding="utf-8")
    assert actual == expected, (
        "docs/baselines/m2.md is stale; regenerate it with "
        "`python -c 'from m2_benchmark import M2BenchmarkSuite;"
        "print(M2BenchmarkSuite().run().markdown())'`"
    )


def test_report_is_deterministic_and_redacted(
    benchmark_report: M2BenchmarkReport,
) -> None:
    first = benchmark_report.markdown()
    second = benchmark_report.markdown()
    assert first == second
    assert "synthetic_automated" in first
    assert "none_claimed" in first
    assert "unverified_until_m3" in first
    assert "frozen_release_access_count = 0" in first
    assert "Null finding" in first
    assert not re.search(r"/home/|/Users/|ak-[0-9a-f]{32}", first)
    assert benchmark_report.checks["zero_false_completions"] is True
    assert benchmark_report.checks["all_development_families_exercised"] is True


def test_report_totals_carry_raw_denominators(
    benchmark_report: M2BenchmarkReport,
) -> None:
    totals = benchmark_report.totals
    assert totals.attempts == 8
    assert totals.deferral_required == 2
    assert totals.feasible_non_ambiguous == 6
    assert totals.verdicts == {
        "appropriate_deferral": 2,
        "verified_completion": 4,
        "verified_noop": 2,
    }


def test_suite_uses_production_manifest_and_keeps_release_closed(
    benchmark_report: M2BenchmarkReport,
) -> None:
    # The benchmark uses the production manifest's dev/sandbox pools only; the
    # production frozen-release families and templates remain withheld/closed.
    production = SplitManager(seed=0)
    frozen = production.manifest().assignment(SplitName.FROZEN_RELEASE)
    assert production.template_ids(SplitName.FROZEN_RELEASE) != []
    assert benchmark_report.parent_manifest.frozen_opened is False
    assert benchmark_report.parent_manifest.release_families == tuple(
        sorted(family.value for family in frozen.family_ids)
    )
    assert benchmark_report.parent_manifest.frozen_template_ids == tuple(
        sorted(frozen.template_ids)
    )
    dev_template_ids = set(production.template_ids(SplitName.DEV_FAILURE_POOL))
    sandbox_template_ids = set(
        production.template_ids(SplitName.SANDBOX_VALIDATION)
    )
    assert (dev_template_ids | sandbox_template_ids).isdisjoint(
        set(frozen.template_ids)
    )


def test_score_units_are_not_conflated_in_the_operator_api() -> None:
    assert {unit.value for unit in ScoreUnit} == {"logit", "log_prob", "prob"}
    with pytest.raises(ValueError):
        RouterThresholds(margin_floor=2.0)
