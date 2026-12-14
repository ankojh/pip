"""Adaptive Tier 0-2 routing: triggers, deadlines, clusters and honest gaps."""

from __future__ import annotations

import pytest
from decision_support import (
    FakeClock,
    ScriptedCandidateSource,
    make_batch,
    make_candidate,
    make_context,
    no_logprob_identity,
    proposal_for_context,
)

from pip_core.operator.protocols import (
    CancellationToken,
    OperationCancelledError,
    OperatorProtocolError,
)
from pip_core.operator.routing import (
    AdaptiveDecisionEngine,
    CandidateBatch,
    CandidateFailure,
    CandidateFailureKind,
    CandidateProposal,
    ComputeTier,
    DecisionOutcome,
    FrozenSplitAccessError,
    HistorySignals,
    MarginSample,
    RouterThresholds,
    RoutingError,
    RubricScore,
    SourceIdentity,
    Stakes,
    StaticSignals,
    estimate_ui_density,
    fit_thresholds,
    probability_margin,
)
from pip_core.schemas import AbsentField, ActionType, OutcomeVerdict


def live_token() -> CancellationToken:
    return CancellationToken(run_id="run-decision", generation=0, deadline_ms=0)


def context(**kwargs):
    return make_context(**kwargs)


def click_candidate(
    context_value,
    *,
    candidate_id="cand-0001",
    target_key="target-a",
    probability=0.9,
    rubric=None,
    tier=0,
    action_type=ActionType.CLICK,
    proposal_id="prop-0001",
    x=60.0,
    y=40.0,
    logprobs=True,
    expected="the invented target shows its pressed state",
) -> CandidateProposal:
    return make_candidate(
        candidate_id=candidate_id,
        target_key=target_key,
        proposal=proposal_for_context(
            context_value,
            action_type=action_type,
            proposal_id=proposal_id,
            x=x,
            y=y,
            expected=expected,
        ),
        tier=tier,
        probability=probability,
        rubric=rubric,
        logprobs=logprobs,
    )


# --------------------------------------------------------------------------- #
# Tier triggers
# --------------------------------------------------------------------------- #


def test_high_margin_routine_step_uses_tier_0() -> None:
    context_value = context()
    source = ScriptedCandidateSource([make_batch(click_candidate(context_value))])
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock())
    result = engine.propose(context_value, 5_000, 0, live_token())
    assert result.proposal is not None
    assert source.requests[0].tier is ComputeTier.TIER_0
    assert source.requests[0].thinking_budget == 0
    trace = engine.last_trace
    assert trace is not None
    assert trace.tier is ComputeTier.TIER_0
    assert trace.outcome is DecisionOutcome.PROPOSED
    assert trace.forced_tier is False
    assert trace.candidate_calls == 1
    assert trace.timeouts == 0
    assert "tier=tier_0" in result.diagnostics.notes


def test_failure_escalates_to_tier_1_with_a_thinking_budget() -> None:
    context_value = context()
    source = ScriptedCandidateSource([make_batch(click_candidate(context_value))])
    engine = AdaptiveDecisionEngine(
        source=source,
        clock=FakeClock(),
        signals=StaticSignals(failure_count_value=1),
    )
    engine.propose(context_value, 5_000, 0, live_token())
    request = source.requests[0]
    assert request.tier is ComputeTier.TIER_1
    assert request.thinking_budget == RouterThresholds().tier1_thinking
    assert engine.last_trace is not None
    assert engine.last_trace.features.failure_count == 1


def test_low_margin_escalates_to_tier_2_best_of_n() -> None:
    context_value = context()
    first = make_batch(
        click_candidate(context_value, candidate_id="a", target_key="target-a", probability=0.51),
        click_candidate(
            context_value,
            candidate_id="b",
            target_key="target-b",
            probability=0.49,
            x=120.0,
        ),
    )
    second = make_batch(
        click_candidate(context_value, candidate_id="a2", target_key="target-a", probability=0.7),
        click_candidate(
            context_value, candidate_id="b2", target_key="target-b", probability=0.3, x=120.0
        ),
        click_candidate(context_value, candidate_id="a3", target_key="target-a", probability=0.6),
    )
    source = ScriptedCandidateSource([first, second])
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock())
    result = engine.propose(context_value, 9_000, 0, live_token())
    assert result.proposal is not None
    assert [request.tier for request in source.requests] == [
        ComputeTier.TIER_0,
        ComputeTier.TIER_2,
    ]
    assert source.requests[1].samples == RouterThresholds().best_of_n
    trace = engine.last_trace
    assert trace is not None
    assert trace.tier is ComputeTier.TIER_2
    assert trace.escalated is True
    assert trace.escalation_reason == "tier0_low_margin"
    assert trace.candidate_calls == 2


def test_high_stakes_starts_at_tier_2() -> None:
    context_value = context()
    source = ScriptedCandidateSource([make_batch(click_candidate(context_value))])
    engine = AdaptiveDecisionEngine(
        source=source, clock=FakeClock(), stakes=Stakes.HIGH
    )
    engine.propose(context_value, 9_000, 0, live_token())
    assert source.requests[0].tier is ComputeTier.TIER_2
    assert source.requests[0].samples == RouterThresholds().best_of_n


def test_completion_claim_is_corroborated_by_a_tier_2_pass() -> None:
    context_value = context()
    finish = make_batch(
        click_candidate(
            context_value, action_type=ActionType.FINISH, expected="the goal is complete"
        )
    )
    corroboration = make_batch(
        click_candidate(context_value, candidate_id="corroborate")
    )
    source = ScriptedCandidateSource([finish, corroboration])
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock())
    engine.propose(context_value, 9_000, 0, live_token())
    assert [request.tier for request in source.requests] == [
        ComputeTier.TIER_0,
        ComputeTier.TIER_2,
    ]
    assert engine.last_trace is not None
    assert engine.last_trace.escalation_reason == "high_stakes_completion_claim"


def test_forced_tier_is_recorded_as_a_comparison_mode() -> None:
    context_value = context()
    source = ScriptedCandidateSource([make_batch(click_candidate(context_value))])
    engine = AdaptiveDecisionEngine(
        source=source,
        clock=FakeClock(),
        thresholds=RouterThresholds(force_tier=ComputeTier.TIER_1),
    )
    result = engine.propose(context_value, 9_000, 0, live_token())
    assert source.requests[0].tier is ComputeTier.TIER_1
    assert engine.last_trace is not None
    assert engine.last_trace.forced_tier is True
    assert "forced_tier=tier_1" in result.diagnostics.notes


# --------------------------------------------------------------------------- #
# No-logprob fallback
# --------------------------------------------------------------------------- #


def test_no_logprob_source_records_an_absent_margin_with_a_reason() -> None:
    context_value = context()
    source = ScriptedCandidateSource(
        [make_batch(click_candidate(context_value, logprobs=False))],
        identity=no_logprob_identity(),
    )
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock())
    result = engine.propose(context_value, 5_000, 0, live_token())
    assert result.proposal is not None
    trace = engine.last_trace
    assert trace is not None
    assert isinstance(trace.margin, AbsentField)
    assert trace.margin_absent_reason is not None
    assert trace.margin_absent_reason.value == "unsupported_capability"
    assert trace.features.logprobs_available is False
    assert "margin_absent=unsupported_capability" in result.diagnostics.notes
    # Routing stays deterministic on the signals that do exist.
    assert trace.tier is ComputeTier.TIER_0


def test_no_logprob_source_escalates_on_failure_count_not_on_margin() -> None:
    context_value = context()
    source = ScriptedCandidateSource(
        [make_batch(click_candidate(context_value, logprobs=False))],
        identity=no_logprob_identity(),
    )
    engine = AdaptiveDecisionEngine(
        source=source,
        clock=FakeClock(),
        signals=StaticSignals(failure_count_value=2),
    )
    engine.propose(context_value, 9_000, 0, live_token())
    assert source.requests[0].tier is ComputeTier.TIER_2
    trace = engine.last_trace
    assert trace is not None
    assert trace.features.margin_absent_reason is not None
    assert trace.tier is ComputeTier.TIER_2


def test_dense_ui_alone_uses_tier_1() -> None:
    ax_text = "\n".join(
        f"ax-{index:04d} role=AXButton name='Control {index}' bounds=1,2,3,4 enabled=true"
        for index in range(40)
    )
    context_value = context(ax_text=ax_text, with_frame=True)
    source = ScriptedCandidateSource([make_batch(click_candidate(context_value))])
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock())
    engine.propose(context_value, 9_000, 0, live_token())
    assert source.requests[0].tier is ComputeTier.TIER_1
    assert estimate_ui_density(context_value) >= RouterThresholds().density_floor


def test_density_estimate_grows_with_observation_volume() -> None:
    sparse = context()
    dense = context(
        ax_text="\n".join(f"line {index}" for index in range(80)),
        ocr_text="\n".join(f"token {index}" for index in range(80)),
        with_frame=True,
    )
    assert estimate_ui_density(dense) > estimate_ui_density(sparse)


# --------------------------------------------------------------------------- #
# Clustering, rubric and candidate failures
# --------------------------------------------------------------------------- #


def test_tier_2_clusters_by_target_and_prefers_the_best_rubric_cluster() -> None:
    context_value = context()

    def candidate(
        candidate_id: str, target_key: str, rubric: RubricScore, probability: float, x: float
    ):
        return click_candidate(
            context_value,
            candidate_id=candidate_id,
            target_key=target_key,
            rubric=rubric,
            probability=probability,
            proposal_id=f"prop-{candidate_id}",
            x=x,
        )

    strong = RubricScore(0.9, 0.9, 1.0, 0.9)
    weak = RubricScore(0.3, 0.3, 0.5, 0.3)
    batch = make_batch(
        candidate("weak", "target-b", weak, 0.99, x=150.0),
        candidate("strong-1", "target-a", strong, 0.6, x=10.0),
        candidate("strong-2", "target-a", strong, 0.8, x=12.0),
    )
    source = ScriptedCandidateSource(
        [batch], identity=SourceIdentity(
            source_id="scripted-source",
            revision="v1",
            label="deterministic scripted candidate source",
            exposes_logprobs=True,
            native_grammar_mask=True,
        )
    )
    engine = AdaptiveDecisionEngine(
        source=source,
        clock=FakeClock(),
        thresholds=RouterThresholds(force_tier=ComputeTier.TIER_2),
    )
    result = engine.propose(context_value, 9_000, 0, live_token())
    assert result.proposal is not None
    assert result.proposal.proposal_id == "prop-strong-2"


def test_candidate_calls_timeouts_and_failures_are_all_recorded() -> None:
    context_value = context()
    failed = make_candidate(
        candidate_id="failed",
        proposal=None,
        failure=CandidateFailure(
            kind=CandidateFailureKind.TIMEOUT, detail="invented backend timeout"
        ),
    )
    batch = make_batch(failed, timed_out=True, note="invented timeout")
    source = ScriptedCandidateSource([batch])
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock(), max_retries=0)
    result = engine.propose(context_value, 9_000, 0, live_token())
    assert result.proposal is None
    assert result.diagnostics.timed_out is True
    assert any("timeouts=1" in note for note in result.diagnostics.notes)
    assert any("candidate_failures=1" in note for note in result.diagnostics.notes)
    trace = engine.last_trace
    assert trace is not None
    assert trace.outcome is DecisionOutcome.TIMEOUT
    assert trace.timeouts == 1
    assert trace.failure_count == 1


def test_one_bounded_retry_runs_when_every_candidate_failed() -> None:
    context_value = context()
    failed = make_candidate(
        candidate_id="failed",
        proposal=None,
        failure=CandidateFailure(
            kind=CandidateFailureKind.PARSE, detail="invented parse failure"
        ),
    )
    source = ScriptedCandidateSource(
        [make_batch(failed), make_batch(click_candidate(context_value))]
    )
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock(), max_retries=1)
    result = engine.propose(context_value, 9_000, 0, live_token())
    assert result.proposal is not None
    assert len(source.requests) == 2
    assert engine.last_trace is not None
    assert engine.last_trace.candidate_calls == 2
    assert engine.last_trace.failure_count == 1


def test_deferral_batch_returns_a_typed_clarification() -> None:
    context_value = context()
    source = ScriptedCandidateSource(
        [make_batch(deferral="Which of the two identical entries did you mean?")]
    )
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock())
    result = engine.propose(context_value, 9_000, 0, live_token())
    assert result.proposal is None
    assert result.diagnostics.timed_out is False
    assert any("clarification_required" in note for note in result.diagnostics.notes)
    trace = engine.last_trace
    assert trace is not None
    assert trace.outcome is DecisionOutcome.CLARIFY
    assert trace.deferral_question is not None


# --------------------------------------------------------------------------- #
# Deadlines, cancellation and identity
# --------------------------------------------------------------------------- #


def test_expired_deadline_never_calls_the_source() -> None:
    context_value = context()
    source = ScriptedCandidateSource([make_batch(click_candidate(context_value))])
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock(now=2_000))
    result = engine.propose(context_value, 1_000, 0, live_token())
    assert result.proposal is None
    assert result.diagnostics.timed_out is True
    assert source.requests == []
    assert any("deadline_expired" in note for note in result.diagnostics.notes)


def test_cancelled_generation_raises_before_any_call() -> None:
    context_value = context()
    source = ScriptedCandidateSource([make_batch(click_candidate(context_value))])
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock())
    token = live_token()
    token.cancel("invented stop")
    with pytest.raises(OperationCancelledError):
        engine.propose(context_value, 9_000, 0, token)


def test_candidate_must_bind_the_exact_context() -> None:
    context_value = context()
    stale = make_candidate(
        proposal=proposal_for_context(context_value, generation=3),
        tier=0,
    )
    source = ScriptedCandidateSource([make_batch(stale)])
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock())
    with pytest.raises(OperatorProtocolError):
        engine.propose(context_value, 9_000, 0, live_token())


def test_stale_observation_binding_is_rejected() -> None:
    context_value = context()
    candidate = click_candidate(context_value)
    from decision_support import make_proposal

    wrong = make_candidate(
        proposal=make_proposal(observation_id="obs-deadbeef"),
        tier=0,
    )
    source = ScriptedCandidateSource([make_batch(wrong)])
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock())
    with pytest.raises(OperatorProtocolError):
        engine.propose(context_value, 9_000, 0, live_token())
    assert candidate.proposal is not None


# --------------------------------------------------------------------------- #
# Threshold fitting and history signals
# --------------------------------------------------------------------------- #


def test_thresholds_fit_only_on_development_data() -> None:
    samples = [
        MarginSample(split="dev_failure_pool", margin=0.1, failed=False, dense=False),
        MarginSample(split="dev_failure_pool", margin=0.5, failed=True, dense=False),
        MarginSample(split="dev_failure_pool", margin=0.9, failed=False, dense=True),
    ]
    thresholds = fit_thresholds(samples)
    assert thresholds.fit is not None
    assert thresholds.fit.split == "dev_failure_pool"
    assert thresholds.fit.sample_size == 3
    assert 0.1 < thresholds.margin_floor < 0.9


def test_threshold_fit_refuses_the_frozen_release_split() -> None:
    samples = [MarginSample(split="frozen_release", margin=0.5, failed=False, dense=False)]
    with pytest.raises(FrozenSplitAccessError):
        fit_thresholds(samples)
    with pytest.raises(RoutingError):
        fit_thresholds([])


def test_history_signals_derive_the_failure_streak() -> None:
    from decision_support import make_history_entry


    history = (
        make_history_entry(index=1),
        make_history_entry(index=2, target_hash="0" * 64),
    )
    signals = HistorySignals(provider=lambda: history)
    # Two consecutive failures; a confirmed step would reset the streak.
    assert signals.failure_count() == 2
    assert signals.history() == history
    confirmed = (
        make_history_entry(index=1, verdict=OutcomeVerdict.CONFIRMED),
        make_history_entry(index=2),
    )
    assert HistorySignals(provider=lambda: confirmed).failure_count() == 1


def test_probability_margin_needs_two_clusters() -> None:
    context_value = context()
    single = [
        click_candidate(context_value, candidate_id="a", target_key="target-a")
    ]
    margin, reason = probability_margin(single)
    assert isinstance(margin, AbsentField)
    assert reason is None
    two = [
        click_candidate(context_value, candidate_id="a", target_key="target-a", probability=0.8),
        click_candidate(
            context_value, candidate_id="b", target_key="target-b", probability=0.5, x=90.0
        ),
    ]
    margin_two, reason_two = probability_margin(two)
    assert isinstance(margin_two, float)
    assert margin_two == pytest.approx(0.3)
    assert reason_two is None


def test_engine_never_claims_verification_for_a_high_margin_candidate() -> None:
    context_value = context()
    source = ScriptedCandidateSource(
        [make_batch(click_candidate(context_value, probability=0.999))]
    )
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock())
    result = engine.propose(context_value, 9_000, 0, live_token())
    assert result.proposal is not None
    # A DecisionResult carries no outcome/verdict field at all: verification is
    # structurally impossible to claim from the decision stack.
    assert not hasattr(result, "verdict")
    assert engine.last_trace is not None
    assert engine.last_trace.tier is ComputeTier.TIER_0


def test_empty_batch_returns_a_typed_failure_with_a_note() -> None:
    context_value = context()
    source = ScriptedCandidateSource([CandidateBatch(candidates=(), calls=())])
    engine = AdaptiveDecisionEngine(source=source, clock=FakeClock(), max_retries=0)
    result = engine.propose(context_value, 9_000, 0, live_token())
    assert result.proposal is None
    assert result.diagnostics.timed_out is False
    assert result.diagnostics.notes
    assert engine.last_trace is not None
    assert engine.last_trace.outcome is DecisionOutcome.FAILED
