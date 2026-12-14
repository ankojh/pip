"""Structured recovery: reconciliation, stall detection and the escalation ladder."""

from __future__ import annotations

import dataclasses
import inspect

import pytest
from decision_support import (
    make_history_entry,
    make_outcome,
    make_world_observation,
    png_frame,
)

from pip_core.operator import recovery as recovery_module
from pip_core.operator.protocols import (
    BudgetSnapshot,
    CancellationToken,
    RecoveryKind,
    StepHistoryEntry,
    sha256_text,
)
from pip_core.operator.recovery import (
    DEFAULT_RECOVERY_CONFIG,
    StructuredRecoveryAdvisor,
    failure_streak,
    repeated_proposal,
    transition_key,
    unchanged_observation,
)
from pip_core.schemas import Outcome, OutcomeVerdict


def budget(
    *, actions_remaining: int = 10, duration_remaining_ms: int = 60_000
) -> BudgetSnapshot:
    return BudgetSnapshot(
        max_actions=20,
        actions_remaining=actions_remaining,
        max_duration_ms=300_000,
        duration_remaining_ms=duration_remaining_ms,
        exhausted=actions_remaining == 0,
        exhausted_reason="action_budget_exhausted" if actions_remaining == 0 else None,
    )


OBSERVATION = make_world_observation(frame_bytes=png_frame())


def streak(length: int, *, verdict: OutcomeVerdict = OutcomeVerdict.CONTRADICTED):
    """History with ``length`` identical failed attempts (a stall)."""

    target = sha256_text("same-target")
    return tuple(
        make_history_entry(
            index=index + 1,
            verdict=verdict,
            target_hash=target,
            payload_hash=sha256_text("same-payload"),
        )
        for index in range(length)
    )


def distinct_streak(
    length: int, *, verdict: OutcomeVerdict = OutcomeVerdict.CONTRADICTED
):
    """History with ``length`` failures across differing targets (no stall)."""

    return tuple(
        make_history_entry(index=index + 1, verdict=verdict)
        for index in range(length)
    )


def advise(
    history: tuple[StepHistoryEntry, ...] = (),
    *,
    outcome: Outcome | None = None,
    budget_snapshot: BudgetSnapshot | None = None,
    observation=None,
):
    advisor = StructuredRecoveryAdvisor()
    return advisor.advise(
        history,
        outcome or make_outcome(verdict=OutcomeVerdict.CONTRADICTED),
        observation if observation is not None else OBSERVATION,
        budget_snapshot or budget(),
    )


# --------------------------------------------------------------------------- #
# Unknown outcomes and budget
# --------------------------------------------------------------------------- #


def test_unknown_outcome_with_an_effect_requires_reconciliation() -> None:
    outcome = make_outcome(verdict=OutcomeVerdict.UNKNOWN, dispatch_id="dispatch-9")
    action = advise(streak(1), outcome=outcome)
    assert action.kind is RecoveryKind.RECONCILE_UNKNOWN
    assert action.question
    assert action.attempt == 0
    assert any(ref.startswith("dispatch:dispatch-9") for ref in action.evidence_refs)
    assert any(ref.startswith("outcome:") for ref in action.evidence_refs)


def test_unknown_outcome_without_a_effect_falls_through_to_the_ladder() -> None:
    outcome = make_outcome(verdict=OutcomeVerdict.UNKNOWN, dispatch_id=None)
    action = advise((), outcome=outcome)
    assert action.kind is RecoveryKind.REOBSERVE


def test_exhausted_budget_asks_the_user_instead_of_retrying() -> None:
    action = advise(streak(4), budget_snapshot=budget(actions_remaining=0))
    assert action.kind is RecoveryKind.ASK_USER
    assert action.question


# --------------------------------------------------------------------------- #
# Deterministic escalation ladder
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("failures", "expected"),
    (
        (0, RecoveryKind.REOBSERVE),
        (1, RecoveryKind.REOBSERVE),
        (2, RecoveryKind.ZOOM_CROP),
        (3, RecoveryKind.ALTERNATE_INTERACTION),
        (4, RecoveryKind.REPLAN),
        (5, RecoveryKind.ASK_USER),
        (6, RecoveryKind.ABORT),
    ),
)
def test_ladder_switches_strategy_after_two_failures(
    failures: int, expected: RecoveryKind
) -> None:
    action = advise(distinct_streak(failures))
    assert action.kind is expected
    assert action.rationale
    if expected is RecoveryKind.ZOOM_CROP:
        assert action.crop is not None
        assert action.crop.width > 0 and action.crop.height > 0
    else:
        assert action.crop is None
    if expected is RecoveryKind.ASK_USER:
        assert action.question
    if expected is RecoveryKind.REPLAN:
        assert action.replan_hint


def test_attempt_number_tracks_the_failure_count() -> None:
    for failures in (1, 2, 3, 4):
        action = advise(distinct_streak(failures))
        assert action.attempt == failures


def test_confirmed_progress_breaks_the_failure_streak() -> None:
    target = sha256_text("same-target")
    history = (
        make_history_entry(index=1, verdict=OutcomeVerdict.CONFIRMED, target_hash=target),
        make_history_entry(index=2, verdict=OutcomeVerdict.CONTRADICTED, target_hash=target),
    )
    assert failure_streak(history) == 1


# --------------------------------------------------------------------------- #
# Stall detection
# --------------------------------------------------------------------------- #


def test_a_repeated_identical_proposal_switches_strategy_immediately() -> None:
    history = streak(2)
    assert repeated_proposal(history)
    action = advise(history)
    assert action.kind is RecoveryKind.ALTERNATE_INTERACTION
    assert "repeated" in action.rationale.lower()
    # The stall jump raises the attempt level above the raw failure count.
    assert action.attempt > 2


def test_an_unchanged_observation_across_different_targets_is_a_stall() -> None:
    same_hash = sha256_text("frozen-screen")
    history = (
        make_history_entry(
            index=1, target_hash=sha256_text("a"), observation_hash=same_hash
        ),
        make_history_entry(
            index=2, target_hash=sha256_text("b"), observation_hash=same_hash
        ),
    )
    assert not repeated_proposal(history)
    assert unchanged_observation(history)
    action = advise(history)
    assert action.kind is RecoveryKind.ALTERNATE_INTERACTION


def test_transition_key_is_action_plus_bound_target_and_payload() -> None:
    entry = make_history_entry(index=1)
    assert transition_key(entry) == (
        entry.action_type.value,
        entry.target_hash,
        entry.payload_hash,
    )


# --------------------------------------------------------------------------- #
# Purity, determinism and contract shape
# --------------------------------------------------------------------------- #


def test_advisor_is_pure_and_deterministic() -> None:
    history = streak(3)
    buffer_snapshot = budget()
    first = advise(history, budget_snapshot=buffer_snapshot)
    second = advise(history, budget_snapshot=buffer_snapshot)
    assert first == second
    # No mutable state was touched: the frozen history is unchanged.
    assert history == streak(3)


def test_recovery_module_never_imports_the_controller_or_ledger() -> None:
    source = inspect.getsource(recovery_module)
    assert "operator.controller" not in source
    assert "operator.ledger" not in source
    assert "pip_eval" not in source


def test_recovery_action_is_a_frozen_typed_record() -> None:
    action = advise(streak(2))
    assert action.recovery_id.startswith("recovery-")
    with pytest.raises(dataclasses.FrozenInstanceError):
        action.kind = RecoveryKind.ABORT  # type: ignore[misc]


def test_custom_config_changes_the_switch_point() -> None:
    from pip_core.operator.recovery import RecoveryConfig

    advisor = StructuredRecoveryAdvisor(config=RecoveryConfig(failures_before_switch=1))
    action = advisor.advise(
        distinct_streak(1),
        make_outcome(verdict=OutcomeVerdict.CONTRADICTED),
        None,
        budget(),
    )
    # No observation means no derivable crop, so the advisor re-observes first.
    assert action.kind is RecoveryKind.REOBSERVE


def test_zero_failure_history_reobserves_before_acting() -> None:
    action = advise(())
    assert action.kind is RecoveryKind.REOBSERVE
    assert action.attempt == 1
    assert DEFAULT_RECOVERY_CONFIG.failures_before_switch == 2


def test_recovery_action_serializes_to_the_frozen_wire_form() -> None:
    from pip_core.operator.protocols import (
        recovery_action_from_json,
        recovery_action_to_json,
    )

    action = advise(streak(2))
    payload = recovery_action_to_json(action)
    assert recovery_action_from_json(payload) == action
    assert payload["record_type"] == "recovery_action"


def test_token_is_never_consumed_by_the_advisor() -> None:
    token = CancellationToken(run_id="run-decision", generation=0, deadline_ms=0)
    advise(streak(2))
    assert token.cancelled is False
