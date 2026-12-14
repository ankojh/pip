"""Strict transition-table legality, terminal edges and dispatch impossibility."""

from __future__ import annotations

import pytest

from pip_core.operator import (
    LEGAL_TRANSITIONS,
    NO_DISPATCH_STATES,
    TERMINAL_STATES,
    OperatorState,
    OperatorStateMachine,
)
from pip_core.operator.controller import IllegalStateTransitionError

ALL_STATES = tuple(OperatorState)

EXPECTED_EDGES: dict[OperatorState, set[OperatorState]] = {
    OperatorState.READY: {OperatorState.OBSERVING, OperatorState.STOPPED, OperatorState.FAILED},
    OperatorState.OBSERVING: {
        OperatorState.REASONING,
        OperatorState.PAUSED,
        OperatorState.STOPPED,
        OperatorState.FAILED,
    },
    OperatorState.REASONING: {
        OperatorState.REVIEWING,
        OperatorState.PAUSED,
        OperatorState.WAITING_FOR_USER,
        OperatorState.STOPPED,
        OperatorState.FAILED,
    },
    OperatorState.REVIEWING: {
        OperatorState.WAITING_FOR_USER,
        OperatorState.EXECUTING,
        OperatorState.OBSERVING,
        OperatorState.PAUSED,
        OperatorState.COMPLETE,
        OperatorState.STOPPED,
        OperatorState.FAILED,
    },
    OperatorState.WAITING_FOR_USER: {
        OperatorState.REVIEWING,
        OperatorState.OBSERVING,
        OperatorState.PAUSED,
        OperatorState.STOPPED,
        OperatorState.FAILED,
    },
    OperatorState.EXECUTING: {
        OperatorState.VERIFYING,
        OperatorState.PAUSED,
        OperatorState.STOPPED,
        OperatorState.FAILED,
    },
    OperatorState.VERIFYING: {
        OperatorState.OBSERVING,
        OperatorState.WAITING_FOR_USER,
        OperatorState.PAUSED,
        OperatorState.COMPLETE,
        OperatorState.STOPPED,
        OperatorState.FAILED,
    },
    OperatorState.PAUSED: {
        OperatorState.OBSERVING,
        OperatorState.STOPPED,
        OperatorState.FAILED,
    },
    OperatorState.COMPLETE: set(),
    OperatorState.STOPPED: set(),
    OperatorState.FAILED: set(),
}


def test_transition_table_is_exactly_the_reviewed_edges() -> None:
    assert set(LEGAL_TRANSITIONS) == set(ALL_STATES)
    for state in ALL_STATES:
        assert set(LEGAL_TRANSITIONS[state]) == EXPECTED_EDGES[state], state


def test_every_other_pair_is_illegal() -> None:
    legal = {
        (source, target)
        for source, targets in EXPECTED_EDGES.items()
        for target in targets
    }
    for source in ALL_STATES:
        for target in ALL_STATES:
            sample = OperatorStateMachine()
            sample._state = source  # exercise the table without replaying paths
            if (source, target) in legal:
                transition = sample.transition(target)
                assert transition.from_state is source
                assert transition.to_state is target
            else:
                with pytest.raises(IllegalStateTransitionError):
                    sample.transition(target)


def test_no_self_transition_is_legal() -> None:
    for state in ALL_STATES:
        sample = OperatorStateMachine()
        sample._state = state
        with pytest.raises(IllegalStateTransitionError):
            sample.transition(state)


def test_paused_and_terminal_states_can_never_reach_an_effect_state() -> None:
    effect_states = {
        OperatorState.REASONING,
        OperatorState.REVIEWING,
        OperatorState.EXECUTING,
        OperatorState.VERIFYING,
    }
    assert {
        OperatorState.PAUSED,
        *TERMINAL_STATES,
    } == NO_DISPATCH_STATES
    for state in NO_DISPATCH_STATES:
        assert not (LEGAL_TRANSITIONS[state] & effect_states), state
    for terminal in TERMINAL_STATES:
        assert LEGAL_TRANSITIONS[terminal] == frozenset(), terminal


def test_operator_state_values_match_plan() -> None:
    assert {state.value for state in OperatorState} == {
        "ready",
        "observing",
        "reasoning",
        "reviewing",
        "waiting_for_user",
        "executing",
        "verifying",
        "paused",
        "complete",
        "stopped",
        "failed",
    }
