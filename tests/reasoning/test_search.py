"""Best-of-N, self-consistency, clustering, budget caps and M0.4 cost matching (M6·1)."""

from __future__ import annotations

from pip_workbenches.reasoning import (
    BestOfNSearch,
    BudgetTracker,
    CandidateSample,
    CriticVerifier,
    DeterministicSampler,
    SampleRequest,
    SearchBudget,
    SearchBudgetError,
    cluster_answers,
    normalize_answer_text,
    run_cost_matched_search_comparison,
)


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _AdvancingSampler:
    def __init__(self, clock: _Clock, advance: float = 2.0) -> None:
        self._clock = clock
        self._advance = advance
        self.calls = 0

    def sample(self, request: SampleRequest) -> CandidateSample:
        self.calls += 1
        self._clock.now += self._advance
        return CandidateSample(
            candidate_id=f"cand-{request.candidate_index:03d}",
            answer_text="Open the report",
            token_count=min(request.max_tokens, 4),
        )


def test_answer_clustering_and_self_consistency_selection() -> None:
    samples = [
        CandidateSample(candidate_id="c0", answer_text="Open the report", token_count=2),
        CandidateSample(candidate_id="c1", answer_text="open  the REPORT", token_count=2),
        CandidateSample(candidate_id="c2", answer_text="Cancel the dialog", token_count=2),
    ]
    assert normalize_answer_text("  Open  The   report ") == "open the report"
    clusters = cluster_answers(
        samples, scores={"c0": 0.5, "c1": 0.9, "c2": 0.8}
    )
    assert clusters[0].normalized_answer == "open the report"
    assert clusters[0].count == 2
    assert clusters[0].is_majority is True
    assert clusters[0].mean_critic_score == 0.7
    assert clusters[0].fraction == 2 / 3
    search = BestOfNSearch(
        sampler=DeterministicSampler(
            answers=("open the report", "open the report", "cancel"), tokens_per_answer=3
        ),
        critic=CriticVerifier(),
        budget=SearchBudget(
            max_nodes=3,
            max_depth=1,
            max_candidates=3,
            max_wall_seconds=5.0,
            max_total_tokens=30,
        ),
    )
    run = search.run(
        goal_text="Open the report in Documents",
        visible_evidence=("Documents", "report"),
        mode="self_consistency",
        n_candidates=3,
    )
    assert run.strategy == "self_consistency"
    assert run.selected_candidate_id == "cand-001"
    assert run.selected_cluster_id == "cluster-01"
    assert run.telemetry.nodes_used == 3
    assert run.telemetry.total_tokens == 9
    assert run.telemetry.within_budget is True
    assert len(run.answer_clusters) == 2


def test_best_of_n_selects_highest_critic_score_and_reports_usage() -> None:
    sampler = DeterministicSampler(
        answers=("unrelated chatter", "Open the report in Documents", "Cancel"),
        tokens_per_answer=5,
    )
    search = BestOfNSearch(
        sampler=sampler,
        critic=CriticVerifier(),
        budget=SearchBudget(
            max_nodes=4,
            max_depth=1,
            max_candidates=4,
            max_wall_seconds=5.0,
            max_total_tokens=20,
        ),
    )
    run = search.run(
        goal_text="Open the report in Documents",
        visible_evidence=("Documents", "report", "Open"),
        mode="best_of_n",
        n_candidates=3,
    )
    assert run.selected_candidate_id == "cand-001"
    assert run.selected_answer == "Open the report in Documents"
    assert run.selected_score is not None
    assert run.telemetry.stop_reason == "completed"
    assert run.telemetry.truncated is False
    assert all(candidate.critic is not None for candidate in run.candidates)


def test_hard_budget_caps_truncate_candidates_tokens_and_wall_time() -> None:
    sampler = DeterministicSampler(answers=("a", "b", "c", "d"), tokens_per_answer=10)
    budget = SearchBudget(
        max_nodes=4,
        max_depth=1,
        max_candidates=2,
        max_wall_seconds=5.0,
        max_total_tokens=100,
    )
    search = BestOfNSearch(sampler=sampler, budget=budget)
    run = search.run(
        goal_text="goal",
        mode="best_of_n",
        n_candidates=4,
    )
    assert len(run.candidates) == 2
    assert run.telemetry.candidates_used <= budget.max_candidates
    assert run.telemetry.nodes_used <= budget.max_nodes

    token_limited = BestOfNSearch(
        sampler=DeterministicSampler(answers=("a", "b", "c"), tokens_per_answer=10),
        budget=SearchBudget(
            max_nodes=4,
            max_depth=1,
            max_candidates=4,
            max_wall_seconds=5.0,
            max_total_tokens=2,
        ),
    ).run(goal_text="goal", mode="best_of_n", n_candidates=3)
    assert token_limited.telemetry.total_tokens <= 2
    assert token_limited.telemetry.truncated is True
    assert token_limited.telemetry.stop_reason == "max_total_tokens"
    assert len(token_limited.candidates) == 2

    clock = _Clock()
    wall_limited = BestOfNSearch(
        sampler=_AdvancingSampler(clock, advance=2.0),
        budget=SearchBudget(
            max_nodes=4,
            max_depth=1,
            max_candidates=4,
            max_wall_seconds=1.0,
            max_total_tokens=100,
        ),
        clock=clock,
    ).run(goal_text="goal", mode="best_of_n", n_candidates=4)
    assert wall_limited.telemetry.stop_reason == "max_wall_seconds"
    assert wall_limited.telemetry.truncated is True
    assert wall_limited.telemetry.wall_seconds <= 1.0
    assert len(wall_limited.candidates) <= 1

    tracker = BudgetTracker(
        SearchBudget(
            max_nodes=1,
            max_depth=0,
            max_candidates=1,
            max_wall_seconds=1.0,
            max_total_tokens=1,
        )
    )
    assert tracker.admit(depth=0, tokens=1, candidate=True, node=True) is None
    tracker2 = BudgetTracker(
        SearchBudget(
            max_nodes=1,
            max_depth=0,
            max_candidates=1,
            max_wall_seconds=10.0,
            max_total_tokens=1,
        )
    )
    assert tracker2.admit(depth=0, tokens=1, candidate=True, node=True) is None
    assert tracker2.admit(depth=0, tokens=1, candidate=True, node=True) == "max_total_tokens"
    assert tracker2.telemetry().truncated is True
    try:
        SearchBudget(max_nodes=0)
    except Exception as exc:
        assert "greater than or equal to 1" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("zero max_nodes must be rejected")


def test_cost_matched_comparison_uses_m04_and_reports_null_or_slower_honestly() -> None:
    comparison = run_cost_matched_search_comparison(
        experiment_id="reasoning-cost-compare-test",
        seeds=(0,),
        token_budget=24,
        wall_seconds=5.0,
        best_of_n_candidates=3,
        tier3_max_nodes=2,
        tier3_max_depth=1,
        bootstrap_resamples=10,
    )
    arm_ids = [arm.arm_id for arm in comparison.spec.arms]
    assert arm_ids == [
        "n1_baseline",
        "n1_cost_matched",
        "noop_edit_control",
        "best_of_n",
        "tier3_tree",
    ]
    assert comparison.result.verify_result_hash()
    assert comparison.summary.declared_token_budget == 24
    assert comparison.summary.declared_wall_seconds_cap == 5.0
    summary_ids = [item.arm_id for item in comparison.summary.arms]
    assert summary_ids == arm_ids
    by_id = {item.arm_id: item for item in comparison.summary.arms}
    assert by_id["n1_cost_matched"].total_tokens >= by_id["n1_baseline"].total_tokens
    assert by_id["noop_edit_control"].verified_completion_rate == (
        by_id["n1_baseline"].verified_completion_rate
    )
    assert comparison.summary.null_result_is_valid is True
    assert comparison.summary.experiment_id == "reasoning-cost-compare-test"
    assert isinstance(comparison.summary.null_result_observed, bool)
    assert isinstance(comparison.summary.best_of_n_not_better_than_baseline, bool)
    if "best_of_n" in comparison.summary.slower_arms:
        assert by_id["best_of_n"].mean_tokens > by_id["n1_baseline"].mean_tokens
    assert comparison.result.experiment_id == "reasoning-cost-compare-test"
    manifest = comparison.export_manifest()
    assert manifest["spec"]["experiment_id"] == "reasoning-cost-compare-test"
    assert comparison.summary.detail


def test_search_budget_error_for_invalid_candidate_count() -> None:
    search = BestOfNSearch(sampler=DeterministicSampler())
    try:
        search.run(goal_text="goal", n_candidates=0)
    except SearchBudgetError:
        pass
    else:  # pragma: no cover
        raise AssertionError("zero candidates must be rejected")
