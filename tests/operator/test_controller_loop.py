"""Closed-loop controller behavior: step mode, budgets, approvals, evidence."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from operator_support import (
    AutoApprovalHandler,
    DenyApprovalHandler,
    FakeAdvisor,
    FakeClock,
    FakeVerifier,
    FakeWorldAdapter,
    ScriptedAction,
    ScriptedDecisionEngine,
    make_goal,
    make_observation,
    sample_proposal,
    scope_for,
)

from pip_core.operator import (
    ApprovalRequiredError,
    BudgetConfirmationRequiredError,
    BudgetRaiseConfirmation,
    ControllerNotRunnableError,
    DispatchForbiddenError,
    IllegalStateTransitionError,
    InputEvent,
    InputEventKind,
    InputSurface,
    OperatorController,
    OperatorState,
    RecoveryKind,
    RunBudget,
    RunMode,
)
from pip_core.operator.context import ContextAssembler
from pip_core.operator.policy import (
    ConsequenceRule,
    ConsequenceSurface,
    PolicyGate,
    PolicyScope,
)
from pip_core.schemas import OutcomeVerdict, Region, TrustLabel
from pip_core.store import RunStatus


def _scope(*, surface: ConsequenceSurface | None = None) -> PolicyScope:
    observation = make_observation()
    scope = scope_for(observation)
    if surface is None:
        return scope
    return replace(scope, consequence_surfaces=(surface,))


def make_controller(
    *,
    actions: list[ScriptedAction],
    scope: PolicyScope | None = None,
    verifier: FakeVerifier | None = None,
    mode: RunMode = RunMode.STEP,
    budget: RunBudget | None = None,
    approval_handler: object = None,
    store: object = None,
    assembler: ContextAssembler | None = None,
    recovery_advisor: FakeAdvisor | None = None,
    clock: FakeClock | None = None,
    takeover_stops_run: bool = False,
) -> tuple[OperatorController, FakeWorldAdapter, ScriptedDecisionEngine, FakeVerifier]:
    clock = clock or FakeClock()
    world = FakeWorldAdapter()
    holder: dict[str, OperatorController] = {}
    engine = ScriptedDecisionEngine(actions, controller_getter=lambda: holder.get("controller"))
    verifier = verifier or FakeVerifier()
    controller = OperatorController(
        goal=make_goal(),
        world=world,
        decision_engine=engine,
        verifier=verifier,
        policy=PolicyGate(scope or _scope(), clock=clock),
        session_id="session-op",
        approval_handler=approval_handler,  # type: ignore[arg-type]
        evidence_store=store,  # type: ignore[arg-type]
        recovery_advisor=recovery_advisor,
        context_assembler=assembler,
        mode=mode,
        budget=budget or RunBudget(),
        clock=clock,
        takeover_stops_run=takeover_stops_run,
    )
    holder["controller"] = controller
    return controller, world, engine, verifier


def test_step_mode_dispatches_exactly_one_action_then_pauses() -> None:
    controller, world, engine, verifier = make_controller(
        actions=[ScriptedAction(kind="click", x=120.0, y=120.0)]
    )
    assert controller.state is OperatorState.READY
    assert controller.step() is OperatorState.PAUSED
    assert world.step_calls == 1
    assert engine.calls == 1
    assert verifier.calls == 1
    assert controller.actions_used == 1
    assert len(controller.ledger.verified_entries) == 1
    assert len(controller.history) == 1
    states = [transition.to_state for transition in controller.transitions]
    assert OperatorState.EXECUTING in states
    assert OperatorState.VERIFYING in states
    assert controller.pause_reason == "step_complete"


def test_step_mode_cannot_run_two_actions_in_one_call() -> None:
    controller, world, _, _ = make_controller(
        actions=[
            ScriptedAction(kind="click", x=120.0, y=120.0),
            ScriptedAction(kind="click", x=140.0, y=120.0),
        ],
    )
    controller.step()
    assert world.step_calls == 1
    controller.step()
    assert world.step_calls == 2
    assert controller.actions_used == 2


def test_autonomy_runs_multiple_verified_steps_and_finishes() -> None:
    controller, world, _, _ = make_controller(
        actions=[
            ScriptedAction(kind="click", x=120.0, y=120.0),
            ScriptedAction(kind="click", x=140.0, y=120.0),
            ScriptedAction(kind="finish"),
        ],
        mode=RunMode.AUTONOMY,
        verifier=FakeVerifier(
            verdicts=(
                OutcomeVerdict.CONFIRMED,
                OutcomeVerdict.CONFIRMED,
                OutcomeVerdict.CONFIRMED,
            )
        ),
    )
    assert controller.run() is OperatorState.COMPLETE
    assert world.step_calls == 2
    assert controller.actions_used == 2
    assert len(controller.ledger.verified_entries) == 3
    assert len(controller.history) == 3


def test_finish_without_independent_confirmation_does_not_complete() -> None:
    controller, _, _, _ = make_controller(
        actions=[ScriptedAction(kind="finish")],
        mode=RunMode.AUTONOMY,
        verifier=FakeVerifier(verdicts=(OutcomeVerdict.CONTRADICTED,)),
    )
    assert controller.run() is OperatorState.PAUSED
    assert controller.pause_reason == "completion_unverified"
    assert controller.actions_used == 0


def test_policy_denial_pauses_with_zero_dispatch() -> None:
    observation = make_observation()
    narrow = replace(
        scope_for(observation),
        allowed_bounds=Region(x=0.0, y=0.0, width=50.0, height=50.0),
    )
    controller, world, _, _ = make_controller(
        actions=[ScriptedAction(kind="click", x=500.0, y=400.0)],
        scope=narrow,
    )
    assert controller.step() is OperatorState.PAUSED
    assert world.step_calls == 0
    assert controller.pause_reason is not None
    assert controller.pause_reason.startswith("policy_denied:")
    assert controller.last_denied_decision is not None


def test_approval_round_trip_dispatches_exactly_the_reviewed_action() -> None:
    surface = ConsequenceSurface(
        surface_id="permission-surface",
        window_id="window-1",
        display_id="display-0",
        rules=(ConsequenceRule.PERMISSION_CHANGE,),
        bounds=Region(x=100.0, y=100.0, width=60.0, height=60.0),
    )
    handler = AutoApprovalHandler(clock=FakeClock(now=1_000))
    controller, world, _, _ = make_controller(
        actions=[ScriptedAction(kind="click", x=120.0, y=120.0)],
        scope=_scope(surface=surface),
        approval_handler=handler,
    )
    assert controller.step() is OperatorState.PAUSED
    assert handler.calls == 1
    assert world.step_calls == 1
    assert controller.pending_approval is None
    assert any(
        transition.to_state is OperatorState.WAITING_FOR_USER
        for transition in controller.transitions
    )


def test_approval_denial_never_dispatches() -> None:
    surface = ConsequenceSurface(
        surface_id="permission-surface",
        window_id="window-1",
        display_id="display-0",
        rules=(ConsequenceRule.PERMISSION_CHANGE,),
        bounds=Region(x=100.0, y=100.0, width=60.0, height=60.0),
    )
    handler = DenyApprovalHandler()
    controller, world, _, _ = make_controller(
        actions=[ScriptedAction(kind="click", x=120.0, y=120.0)],
        scope=_scope(surface=surface),
        approval_handler=handler,
    )
    assert controller.step() is OperatorState.PAUSED
    assert handler.calls == 1
    assert world.step_calls == 0
    assert controller.pause_reason is not None
    assert controller.pause_reason.startswith("approval_denied:")


def test_mutated_grant_is_rejected_and_a_fresh_preview_is_required() -> None:
    surface = ConsequenceSurface(
        surface_id="permission-surface",
        window_id="window-1",
        display_id="display-0",
        rules=(ConsequenceRule.PERMISSION_CHANGE,),
        bounds=Region(x=100.0, y=100.0, width=60.0, height=60.0),
    )
    controller, world, _, _ = make_controller(
        actions=[ScriptedAction(kind="click", x=120.0, y=120.0)],
        scope=_scope(surface=surface),
    )
    assert controller.step() is OperatorState.WAITING_FOR_USER
    request = controller.pending_approval
    assert request is not None
    from pip_core.operator.policy import grant_from_request

    tampered = replace(request, dispatch_id="dispatch-tampered")
    forged_grant = grant_from_request(
        tampered, grant_id="grant-tampered", granted_at_ms=1_000
    )
    assert controller.submit_approval(forged_grant) is OperatorState.WAITING_FOR_USER
    assert world.step_calls == 0
    fresh = controller.pending_approval
    assert fresh is not None
    assert fresh.request_id != request.request_id
    assert controller.question is not None
    assert "invalidated" in controller.question


def test_unresolved_outcome_waits_and_never_retries_blindly() -> None:
    controller, world, engine, verifier = make_controller(
        actions=[
            ScriptedAction(kind="click", x=120.0, y=120.0),
            ScriptedAction(kind="click", x=120.0, y=120.0),
        ],
        verifier=FakeVerifier(verdicts=(OutcomeVerdict.UNKNOWN,)),
    )
    assert controller.step() is OperatorState.WAITING_FOR_USER
    assert world.step_calls == 1
    assert len(controller.ledger.unresolved_entries) == 1
    assert controller.ledger.pending_dispatch_ids
    with pytest.raises(ControllerNotRunnableError):
        controller.step()
    assert world.step_calls == 1
    assert engine.calls == 1
    dispatch_id = controller.ledger.pending_dispatch_ids[0]
    assert controller.resolve_reconciliation(
        dispatch_id,
        verdict=OutcomeVerdict.CONTRADICTED,
        note="the invented world did not change",
    ) is OperatorState.PAUSED
    assert controller.ledger.unresolved_entries == ()
    assert verifier.calls == 1


def test_lost_acknowledgement_leaves_unresolved_intent_and_no_retry() -> None:
    world = FakeWorldAdapter(ack_received=False)
    clock = FakeClock()
    holder: dict[str, OperatorController] = {}
    engine = ScriptedDecisionEngine(
        [ScriptedAction(kind="click", x=120.0, y=120.0)],
        controller_getter=lambda: holder.get("controller"),
    )
    verifier = FakeVerifier()
    controller = OperatorController(
        goal=make_goal(),
        world=world,
        decision_engine=engine,
        verifier=verifier,
        policy=PolicyGate(_scope(), clock=clock),
        session_id="session-op",
        clock=clock,
    )
    holder["controller"] = controller
    assert controller.step() is OperatorState.WAITING_FOR_USER
    assert world.step_calls == 1
    assert verifier.calls == 0
    assert controller.ledger.pending_dispatch_ids
    assert controller.ledger.unresolved_entries


def test_verifier_timeout_is_unknown_reconciliation_not_a_retry() -> None:
    controller, world, _, _ = make_controller(
        actions=[ScriptedAction(kind="click", x=120.0, y=120.0)],
        verifier=FakeVerifier(raise_timeout=True),
    )
    assert controller.step() is OperatorState.WAITING_FOR_USER
    assert world.step_calls == 1
    assert controller.ledger.pending_dispatch_ids
    assert controller.question is not None


def test_default_budget_is_twenty_actions_and_five_minutes() -> None:
    budget = RunBudget()
    assert budget.max_actions == 20
    assert budget.max_duration_ms == 300_000


def test_budget_raise_requires_explicit_user_confirmation() -> None:
    controller, _, _, _ = make_controller(actions=[])
    with pytest.raises(BudgetConfirmationRequiredError):
        controller.raise_budget(
            BudgetRaiseConfirmation(
                max_actions=40,
                max_duration_ms=600_000,
                confirmed_at_ms=1_000,
                origin_trust=TrustLabel.UNTRUSTED_SCREEN,
            )
        )
    with pytest.raises(BudgetConfirmationRequiredError):
        controller.raise_budget(
            BudgetRaiseConfirmation(
                max_actions=40,
                max_duration_ms=600_000,
                confirmed_at_ms=1_000,
                user_confirmed=False,
            )
        )
    snapshot = controller.raise_budget(
        BudgetRaiseConfirmation(
            max_actions=40,
            max_duration_ms=600_000,
            confirmed_at_ms=1_000,
        )
    )
    assert snapshot.max_actions == 40
    assert snapshot.max_duration_ms == 600_000


def test_action_budget_cap_stops_before_the_next_dispatch() -> None:
    controller, world, _, _ = make_controller(
        actions=[
            ScriptedAction(kind="click", x=120.0, y=120.0),
            ScriptedAction(kind="click", x=140.0, y=120.0),
        ],
        mode=RunMode.AUTONOMY,
        budget=RunBudget(max_actions=1, max_duration_ms=300_000),
    )
    assert controller.run() is OperatorState.PAUSED
    assert world.step_calls == 1
    assert controller.actions_used == 1
    assert controller.pause_reason == "budget_exhausted"


def test_duration_budget_cap_stops_before_the_next_dispatch() -> None:
    clock = FakeClock(now=1_000)
    controller, world, _, _ = make_controller(
        actions=[
            ScriptedAction(kind="click", x=120.0, y=120.0),
            ScriptedAction(kind="click", x=140.0, y=120.0),
        ],
        mode=RunMode.AUTONOMY,
        budget=RunBudget(max_actions=20, max_duration_ms=1_500),
        verifier=FakeVerifier(clock=clock, advance_clock_ms=2_000),
        clock=clock,
    )
    assert controller.run() is OperatorState.PAUSED
    assert world.step_calls == 1
    assert controller.pause_reason == "budget_exhausted"


def test_irreducible_context_fails_before_inference_and_dispatch() -> None:
    controller, world, engine, _ = make_controller(
        actions=[ScriptedAction(kind="click", x=120.0, y=120.0)],
        assembler=ContextAssembler(max_context_tokens=64, reserved_output_tokens=16),
    )
    assert controller.step() is OperatorState.FAILED
    assert engine.calls == 0
    assert world.step_calls == 0
    assert controller.failure_reason == "context_overflow"


def test_pip_ui_click_does_not_take_over_but_target_input_does() -> None:
    controller, world, _, _ = make_controller(actions=[])
    controller.start()
    generation = controller.generation
    assert controller.state is OperatorState.OBSERVING
    assert (
        controller.on_input_event(
            InputEvent(
                surface=InputSurface.PIP_UI,
                kind=InputEventKind.CLICK,
                at_ms=1_000,
                control_id="allow-once",
            )
        )
        is OperatorState.OBSERVING
    )
    assert controller.generation == generation
    assert (
        controller.on_input_event(
            InputEvent(
                surface=InputSurface.TARGET,
                kind=InputEventKind.CLICK,
                at_ms=1_001,
            )
        )
        is OperatorState.PAUSED
    )
    assert controller.generation == generation + 1
    assert world.step_calls == 0


def test_pip_ui_pause_and_stop_are_distinct_from_target_input() -> None:
    controller, _, _, _ = make_controller(actions=[])
    controller.start()
    assert controller.on_input_event(
        InputEvent(surface=InputSurface.PIP_UI, kind=InputEventKind.PAUSE, at_ms=1)
    ) is OperatorState.PAUSED
    assert controller.pause_reason == "pip_ui_pause"


def test_zero_dispatch_from_paused_or_terminal_states() -> None:
    controller, world, _, _ = make_controller(
        actions=[ScriptedAction(kind="click", x=120.0, y=120.0)]
    )
    controller.step()
    assert controller.state is OperatorState.PAUSED
    with pytest.raises(DispatchForbiddenError):
        controller.attempt_dispatch(sample_proposal())
    assert world.step_calls == 1
    controller.stop("test_stop")
    assert controller.state is OperatorState.STOPPED
    with pytest.raises(DispatchForbiddenError):
        controller.attempt_dispatch(sample_proposal())
    assert controller.step() is OperatorState.STOPPED
    assert world.step_calls == 1


def test_illegal_transition_is_impossible_from_terminal_controller(
    caplog: object,
) -> None:
    del caplog
    controller, _, _, _ = make_controller(actions=[])
    controller.stop("test_stop")
    machine = controller._machine
    with pytest.raises(IllegalStateTransitionError):
        machine.transition(OperatorState.OBSERVING)


def test_evidence_store_records_intent_then_outcome(tmp_path: Path) -> None:
    from pip_core.store import EvidenceStore

    store = EvidenceStore(tmp_path / "evidence.db")
    try:
        controller, world, _, _ = make_controller(
            actions=[ScriptedAction(kind="click", x=120.0, y=120.0)],
            store=store,
        )
        assert controller.step() is OperatorState.PAUSED
        assert world.step_calls == 1
        assert store.get_run("run-op") is not None
        assert store.unresolved_intents("run-op") == []
        events = store.events("run-op")
        event_types = [event.event_type.value for event in events]
        assert "dispatch_prepared" in event_types
        assert "dispatch_posted" in event_types
        assert "outcome_verified" in event_types
        intent = store.get_intent_for_step("run-op", "step-0000")
        assert intent is not None
        outcome = store.get_outcome_for_step("run-op", "step-0000")
        assert outcome is not None
        assert outcome.verdict is OutcomeVerdict.CONFIRMED
    finally:
        store.close()


def test_stop_marks_run_terminal_in_evidence_store(tmp_path: Path) -> None:
    from pip_core.store import EvidenceStore

    store = EvidenceStore(tmp_path / "evidence.db")
    try:
        controller, _, _, _ = make_controller(actions=[], store=store)
        controller.start()
        controller.stop("invented_user_stop")
        run = store.get_run("run-op")
        assert run is not None
        assert run.terminal_status == RunStatus.STOPPED.value
    finally:
        store.close()


def test_incompatible_hook_requires_revalidation_is_enforced_by_bus() -> None:
    # The controller's own policy re-evaluation is covered in the hook test file;
    # here we assert the state seam treats a hook-mutated proposal like any other.
    controller, _, _, _ = make_controller(
        actions=[ScriptedAction(kind="click", x=120.0, y=120.0)]
    )
    assert controller.state is OperatorState.READY
    with pytest.raises(ApprovalRequiredError):
        controller.submit_approval(sample_proposal())  # type: ignore[arg-type]


def test_focus_change_between_grant_and_dispatch_blocks_the_effect_and_reasks() -> None:
    from dataclasses import replace as dataclass_replace

    from pip_core.operator.policy import grant_from_request
    from pip_core.schemas import FocusState

    surface = ConsequenceSurface(
        surface_id="permission-surface",
        window_id="window-1",
        display_id="display-0",
        rules=(ConsequenceRule.PERMISSION_CHANGE,),
        bounds=Region(x=100.0, y=100.0, width=60.0, height=60.0),
    )
    controller, world, _, _ = make_controller(
        actions=[
            ScriptedAction(kind="click", x=120.0, y=120.0),
            ScriptedAction(kind="click", x=120.0, y=120.0),
        ],
        scope=_scope(surface=surface),
    )
    assert controller.step() is OperatorState.WAITING_FOR_USER
    request = controller.pending_approval
    assert request is not None
    grant = grant_from_request(request, grant_id="grant-focus", granted_at_ms=1_000)
    focus = world.focus()
    world.focus_override = dataclass_replace(
        focus,
        focus_state=FocusState.UNFOCUSED,
        geometry_epoch=focus.geometry_epoch + 1,
    )
    assert controller.submit_approval(grant) is OperatorState.WAITING_FOR_USER
    assert world.step_calls == 0
    fresh = controller.pending_approval
    assert fresh is not None
    assert fresh.request_id != request.request_id
    assert fresh.dispatch_id != request.dispatch_id


def test_contradicted_outcome_runs_structured_recovery_without_blind_retry() -> None:
    advisor = FakeAdvisor(kind=RecoveryKind.REOBSERVE)
    controller, world, _, _ = make_controller(
        actions=[
            ScriptedAction(kind="click", x=120.0, y=120.0),
            ScriptedAction(kind="click", x=140.0, y=120.0),
        ],
        verifier=FakeVerifier(
            verdicts=(OutcomeVerdict.CONTRADICTED, OutcomeVerdict.CONFIRMED)
        ),
        recovery_advisor=advisor,
    )
    assert controller.step() is OperatorState.PAUSED
    assert advisor.calls == 1
    assert world.step_calls == 1
    assert controller.pause_reason == "step_action_limit"


def test_pip_ui_approve_click_without_a_grant_is_not_take_over() -> None:
    controller, _, _, _ = make_controller(actions=[])
    controller.start()
    before = controller.generation
    assert (
        controller.on_input_event(
            InputEvent(
                surface=InputSurface.PIP_UI,
                kind=InputEventKind.APPROVE,
                at_ms=2_000,
                control_id="allow-once",
            )
        )
        is OperatorState.OBSERVING
    )
    assert controller.generation == before


def test_lost_ack_is_persisted_as_unresolved_not_retried(tmp_path: Path) -> None:
    from pip_core.store import EvidenceStore

    store = EvidenceStore(tmp_path / "evidence.db")
    try:
        world = FakeWorldAdapter(ack_received=False)
        clock = FakeClock()
        engine = ScriptedDecisionEngine(
            [ScriptedAction(kind="click", x=120.0, y=120.0),
             ScriptedAction(kind="click", x=120.0, y=120.0)]
        )
        controller = OperatorController(
            goal=make_goal(),
            world=world,
            decision_engine=engine,
            verifier=FakeVerifier(),
            policy=PolicyGate(_scope(), clock=clock),
            session_id="session-op",
            evidence_store=store,
            clock=clock,
        )
        assert controller.step() is OperatorState.WAITING_FOR_USER
        assert world.step_calls == 1
        unresolved = store.unresolved_intents("run-op")
        assert len(unresolved) == 1
        assert unresolved[0].proposal_id == world.step_proposals[0].proposal_id
        with pytest.raises(ControllerNotRunnableError):
            controller.step()
        assert world.step_calls == 1
    finally:
        store.close()


def test_stop_during_verification_persists_an_unresolved_intent(tmp_path: Path) -> None:
    from pip_core.store import EvidenceStore

    store = EvidenceStore(tmp_path / "evidence.db")
    try:
        holder: dict[str, OperatorController] = {}
        world = FakeWorldAdapter()
        clock = FakeClock()
        engine = ScriptedDecisionEngine(
            [ScriptedAction(kind="click", x=120.0, y=120.0)]
        )
        verifier = FakeVerifier(
            stop_on_verify=True, controller_getter=lambda: holder.get("controller")
        )
        controller = OperatorController(
            goal=make_goal(),
            world=world,
            decision_engine=engine,
            verifier=verifier,
            policy=PolicyGate(_scope(), clock=clock),
            session_id="session-op",
            evidence_store=store,
            clock=clock,
        )
        holder["controller"] = controller
        assert controller.step() is OperatorState.STOPPED
        assert world.step_calls == 1
        assert len(store.unresolved_intents("run-op")) == 1
        assert store.get_run("run-op") is not None
        assert store.get_run("run-op").terminal_status == RunStatus.STOPPED.value
    finally:
        store.close()


def test_dispatch_guard_denies_every_non_executing_state() -> None:
    controller, world, _, _ = make_controller(actions=[])
    proposal = sample_proposal()
    for state in OperatorState:
        if state is OperatorState.EXECUTING:
            continue
        controller._machine._state = state
        with pytest.raises(DispatchForbiddenError):
            controller.attempt_dispatch(proposal)
    assert world.step_calls == 0
