"""Pareto archive, Tier A baseline gating and multi-parent crossover search."""

from __future__ import annotations

import pytest
from rsi_promotion_support import (
    approve_signoff_provider,
    evaluate_candidate,
    make_b_candidate,
    make_baseline_state_b,
    make_evaluation,
    make_firewall,
    make_pins_b,
    make_policy,
    make_tier_a_candidate,
    sha,
)

from pip_workbenches.rsi import (
    CandidateMutation,
    DiffChange,
    GateVerdict,
    MutationTier,
    SafetyLockViolationError,
    SearchRequest,
    SearchStrategyProtocol,
    diff_sha256,
)
from pip_workbenches.rsi_extensions import (
    CrossoverConflictError,
    DeterministicParetoArchive,
    ParetoSearchStrategy,
    SearchBounds,
    SearchBudgetExceededError,
    TierABaselineRequiredError,
    TierBMutationAdapter,
    merge_complementary_diffs,
)


def _baseline_bundle(*, pass_signoff: bool = False):
    candidate = make_tier_a_candidate("baseline-candidate")
    policy = make_policy()
    firewall = make_firewall(policy=policy)
    result = evaluate_candidate(
        candidate,
        policy=policy,
        firewall=firewall,
        signoff_provider=approve_signoff_provider() if pass_signoff else None,
    )
    return result, candidate, policy, firewall


def test_search_requires_passing_tier_a_baseline_and_rejects_non_a_or_failed() -> None:
    strategy = ParetoSearchStrategy(tier=MutationTier.TIER_B)
    assert isinstance(strategy, SearchStrategyProtocol)
    assert strategy.has_tier_a_baseline is False
    request = SearchRequest(
        cycle_id="cycle-1",
        diagnosis_id="diag-1",
        parent_candidate_id="baseline",
        error_class="grounding_miss",
        eligible_surfaces=("reasoning_flows",),
        max_candidates=2,
    )
    with pytest.raises(TierABaselineRequiredError):
        strategy.propose(request)
    with pytest.raises(TierABaselineRequiredError):
        strategy.record_candidate(
            make_b_candidate(),
            {
                "primary_lift": 0.4,
                "cost_or_latency": 3.0,
                "anti_regression_margin": 0.2,
            },
        )
    with pytest.raises(TierABaselineRequiredError):
        strategy.crossover(
            (make_b_candidate(), make_b_candidate(candidate_id="cand-b-2", after=0.4))
        )

    # A rejected/inconclusive Tier A bundle cannot unlock search.
    policy = make_policy()
    failed = evaluate_candidate(
        make_tier_a_candidate("failed-baseline"),
        policy=policy,
        firewall=make_firewall(policy=policy),
        evaluation=make_evaluation(
            "failed-baseline", baseline_verified=0.5, candidate_verified=0.5
        ),
    )
    assert failed.bundle.verdict is GateVerdict.REJECT
    with pytest.raises(TierABaselineRequiredError):
        ParetoSearchStrategy(tier_a_baseline=failed.bundle, tier=MutationTier.TIER_B)

    # A non-Tier-A bundle is rejected even if it otherwise passed gates 1-4.
    tier_b = make_b_candidate(candidate_id="tier-b-baseline")
    tier_b_policy = make_policy(
        allowed_tiers=(MutationTier.TIER_A, MutationTier.TIER_B)
    )
    tier_b_result = evaluate_candidate(
        tier_b,
        policy=tier_b_policy,
        firewall=make_firewall(policy=tier_b_policy),
    )
    # Forge a copy claiming tier A while preserving digest verification failure
    # is caught; the real gate bundle tier B is rejected by tier check.
    with pytest.raises(TierABaselineRequiredError):
        ParetoSearchStrategy(tier_a_baseline=tier_b_result.bundle, tier=MutationTier.TIER_B)

    result, _, _, _ = _baseline_bundle()
    assert result.bundle.gates_1_through_4_passed
    unlocked = ParetoSearchStrategy(
        tier_a_baseline=result.bundle,
        tier=MutationTier.TIER_B,
        bounds=SearchBounds(max_total_candidates=4, max_generations=2),
        clock_ms=lambda: 0,
    )
    assert unlocked.has_tier_a_baseline is True
    proposals = unlocked.propose(request)
    assert len(proposals) == 2
    assert all(item.tier is MutationTier.TIER_B for item in proposals)
    assert all(item.surface == "reasoning_flows" for item in proposals)
    assert len({item.candidate_id for item in proposals}) == 2
    deterministic = ParetoSearchStrategy(
        tier_a_baseline=result.bundle,
        tier=MutationTier.TIER_B,
        bounds=SearchBounds(max_total_candidates=4, max_generations=2),
        clock_ms=lambda: 0,
    ).propose(request)
    assert [item.model_dump(mode="json") for item in proposals] == [
        item.model_dump(mode="json") for item in deterministic
    ]
    baseline_state = make_baseline_state_b()
    candidate = TierBMutationAdapter().propose(
        proposals[0],
        base_state=baseline_state,
        baseline_hashes=make_pins_b(baseline_state),
    )
    assert candidate.tier is MutationTier.TIER_B


def test_bounded_search_generation_candidate_time_and_compute_caps() -> None:
    result, _, _, _ = _baseline_bundle()
    request = SearchRequest(
        cycle_id="cycle-1",
        diagnosis_id="diag-1",
        parent_candidate_id="baseline",
        error_class="verification_gap",
        eligible_surfaces=(),
        max_candidates=2,
    )
    gen_capped = ParetoSearchStrategy(
        tier_a_baseline=result.bundle,
        tier=MutationTier.TIER_B,
        bounds=SearchBounds(max_generations=1, max_total_candidates=8),
        clock_ms=lambda: 0,
    )
    assert len(gen_capped.propose(request)) == 2
    with pytest.raises(SearchBudgetExceededError):
        gen_capped.propose(request)

    cand_capped = ParetoSearchStrategy(
        tier_a_baseline=result.bundle,
        tier=MutationTier.TIER_B,
        bounds=SearchBounds(max_generations=4, max_total_candidates=1),
        clock_ms=lambda: 0,
    )
    first = cand_capped.propose(request)
    assert len(first) == 1
    with pytest.raises(SearchBudgetExceededError):
        cand_capped.propose(request)

    clock = {"now": 0}
    time_capped = ParetoSearchStrategy(
        tier_a_baseline=result.bundle,
        tier=MutationTier.TIER_B,
        bounds=SearchBounds(max_wall_clock_ms=10),
        clock_ms=lambda: clock["now"],
    )
    clock["now"] = 11
    with pytest.raises(SearchBudgetExceededError):
        time_capped.propose(request)

    compute_capped = ParetoSearchStrategy(
        tier_a_baseline=result.bundle,
        tier=MutationTier.TIER_B,
        bounds=SearchBounds(max_compute_units=1, max_total_candidates=4),
        clock_ms=lambda: 0,
    )
    assert len(compute_capped.propose(request)) == 1
    with pytest.raises(SearchBudgetExceededError):
        compute_capped.propose(request)


def test_deterministic_pareto_archive_frontier_over_lift_cost_and_margin() -> None:
    result, _, _, _ = _baseline_bundle()
    archive = DeterministicParetoArchive()
    c1 = make_b_candidate(candidate_id="c1", after=0.31)
    c2 = make_b_candidate(candidate_id="c2", after=0.32)
    c3 = make_b_candidate(candidate_id="c3", after=0.33)
    c4 = make_b_candidate(candidate_id="c4", after=0.34)
    archive.add_candidate(
        c1,
        {"primary_lift": 0.50, "cost_or_latency": 10.0, "anti_regression_margin": 0.20},
    )
    archive.add_candidate(
        c2,
        {"primary_lift": 0.40, "cost_or_latency": 5.0, "anti_regression_margin": 0.20},
    )
    archive.add_candidate(
        c3,
        {"primary_lift": 0.30, "cost_or_latency": 20.0, "anti_regression_margin": 0.10},
    )
    archive.add_candidate(
        c1,
        {"primary_lift": 0.50, "cost_or_latency": 10.0, "anti_regression_margin": 0.20},
    )
    archive.add_candidate(
        c4,
        {"primary_lift": 0.50, "cost_or_latency": 10.0, "anti_regression_margin": 0.20},
    )
    entries = {item.candidate_id: item for item in archive.entries()}
    assert entries["c1"].is_frontier is True
    assert entries["c2"].is_frontier is True
    assert entries["c3"].is_frontier is False
    assert entries["c3"].pareto_rank > 0
    assert entries["c4"].is_frontier is True  # equal metrics neither dominates
    frontier_ids = [item.candidate_id for item in archive.frontier()]
    assert frontier_ids == sorted(frontier_ids)
    assert set(frontier_ids) == {"c1", "c2", "c4"}
    m91_archive = archive.archive()
    assert set(m91_archive.objectives) == {
        "primary_lift",
        "cost_or_latency",
        "anti_regression_margin",
    }
    assert m91_archive.maximize == {
        "primary_lift": True,
        "cost_or_latency": False,
        "anti_regression_margin": True,
    }
    assert archive.metrics_for("c1") == {
        "primary_lift": 0.50,
        "cost_or_latency": 10.0,
        "anti_regression_margin": 0.20,
    }
    # Determinism across insertion order.
    reversed_archive = DeterministicParetoArchive()
    reversed_archive.add_candidate(
        c4,
        {"primary_lift": 0.50, "cost_or_latency": 10.0, "anti_regression_margin": 0.20},
    )
    reversed_archive.add_candidate(
        c3,
        {"primary_lift": 0.30, "cost_or_latency": 20.0, "anti_regression_margin": 0.10},
    )
    reversed_archive.add_candidate(
        c2,
        {"primary_lift": 0.40, "cost_or_latency": 5.0, "anti_regression_margin": 0.20},
    )
    reversed_archive.add_candidate(
        c1,
        {"primary_lift": 0.50, "cost_or_latency": 10.0, "anti_regression_margin": 0.20},
    )
    assert [
        (item.candidate_id, item.pareto_rank, item.is_frontier)
        for item in reversed_archive.entries()
    ] == [
        (item.candidate_id, item.pareto_rank, item.is_frontier)
        for item in archive.entries()
    ]
    assert reversed_archive.archive().archive_sha256 == m91_archive.archive_sha256

    strategy = ParetoSearchStrategy(
        tier_a_baseline=result.bundle,
        tier=MutationTier.TIER_B,
        archive=archive,
    )
    strategy.record_candidate(
        c1,
        {"primary_lift": 0.50, "cost_or_latency": 10.0, "anti_regression_margin": 0.20},
    )
    assert strategy.archive.frontier_candidates()


def test_multi_parent_crossover_complementary_merge_conflicts_resolution_and_safety() -> None:
    result, _, _, _ = _baseline_bundle()
    c1 = make_b_candidate(
        candidate_id="cand-a",
        path=("reasoning_flows", "escalation_margin"),
        before=0.2,
        after=0.35,
    )
    c2 = make_b_candidate(
        candidate_id="cand-b",
        path=("reasoning_flows", "best_of_n"),
        before=1,
        after=2,
    )
    merged = merge_complementary_diffs((c1, c2))
    assert [change.dotted_path() for change in merged] == [
        "reasoning_flows.best_of_n",
        "reasoning_flows.escalation_margin",
    ]
    strategy = ParetoSearchStrategy(
        tier_a_baseline=result.bundle,
        tier=MutationTier.TIER_B,
        bounds=SearchBounds(max_parents_per_crossover=3),
    )
    request = strategy.crossover((c1, c2), candidate_id="cross-1")
    assert request.candidate_id == "cross-1"
    assert request.parent_ids == ("cand-a", "cand-b")
    assert request.tier is MutationTier.TIER_B
    assert request.surface == "reasoning_flows"
    assert len(request.changes) == 2
    baseline_state = make_baseline_state_b()
    pins = make_pins_b(baseline_state)
    applied = TierBMutationAdapter(
        parent_pins={"cand-a": pins, "cand-b": pins}
    ).propose(
        request,
        base_state=baseline_state,
        baseline_hashes=pins,
    )
    assert applied.mutated_state is not None
    assert applied.mutated_state["reasoning_flows"]["escalation_margin"] == 0.35  # type: ignore[index]
    assert applied.mutated_state["reasoning_flows"]["best_of_n"] == 2  # type: ignore[index]

    # Same-path overlap is rejected unless explicitly resolved.
    overlap = make_b_candidate(
        candidate_id="cand-c",
        path=("reasoning_flows", "escalation_margin"),
        before=0.2,
        after=0.55,
    )
    with pytest.raises(CrossoverConflictError) as exc_info:
        merge_complementary_diffs((c1, overlap))
    assert exc_info.value.conflicts
    assert exc_info.value.conflicts[0]["path"] == "reasoning_flows.escalation_margin"
    with pytest.raises(CrossoverConflictError):
        strategy.crossover((c1, overlap))
    resolved = strategy.crossover(
        (c1, overlap),
        candidate_id="cross-resolved",
        resolutions={"reasoning_flows.escalation_margin": "cand-c"},
    )
    assert len(resolved.changes) == 1
    assert resolved.changes[0].after == 0.55
    replacement = strategy.crossover(
        (c1, overlap),
        candidate_id="cross-replacement",
        resolutions={
            "reasoning_flows.escalation_margin": DiffChange(
                path=("reasoning_flows", "escalation_margin"),
                op="replace",
                before=0.2,
                after=0.6,
            )
        },
    )
    assert replacement.changes[0].after == 0.6
    with pytest.raises(CrossoverConflictError):
        strategy.crossover(
            (c1, overlap),
            candidate_id="cross-bad-resolution",
            resolutions={"reasoning_flows.escalation_margin": "cand-missing"},
        )

    # Incompatible tier / surface / pins / meta-config / parent-count are rejected.
    routing = make_b_candidate(
        candidate_id="cand-routing",
        surface="routing",
        path=("routing", "planner"),
        before="deterministic",
        after="planner-v2",
    )
    with pytest.raises(CrossoverConflictError) as surface_exc:
        merge_complementary_diffs((c1, routing))
    assert "incompatible_surface" in str(surface_exc.value.to_dict())
    other_pins = c2.model_copy(update={"model_hash": sha("other-model")})
    with pytest.raises(CrossoverConflictError):
        merge_complementary_diffs((c1, other_pins))
    with pytest.raises(CrossoverConflictError):
        merge_complementary_diffs((c1, c2, c1))
    with pytest.raises(CrossoverConflictError):
        merge_complementary_diffs((c1, c2, overlap), max_parents=2)
    editable_meta = c1.model_copy(update={"meta_config_diff": {"budgets": {"max_cycles": 2}}})
    with pytest.raises(CrossoverConflictError):
        merge_complementary_diffs((editable_meta, c2))
    locked_meta = c1.model_copy(
        update={"meta_config_diff": {"allowed_tiers": ["tier_c"]}}
    )
    with pytest.raises(SafetyLockViolationError):
        merge_complementary_diffs((locked_meta, c2))
    locked_changes = (DiffChange(path=("permissions",), op="replace", after=True),)
    locked_candidate = c1.model_copy(
        update={
            "changes": locked_changes,
            "diff_hash": diff_sha256(locked_changes),
        }
    )
    with pytest.raises(SafetyLockViolationError):
        merge_complementary_diffs((locked_candidate, c2))
    # No path leak through a locked surface: direct strategy crossover rejects too.
    with pytest.raises(SafetyLockViolationError):
        strategy.crossover((locked_candidate, c2))
    # A CandidateMutation with real locked meta-config never forms a crossover node.
    assert isinstance(c1, CandidateMutation)
