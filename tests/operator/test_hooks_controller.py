"""Controller + StageHookBus: every hook proposal is fresh untrusted input."""

from __future__ import annotations

from operator_support import (
    FakeClock,
    FakeVerifier,
    FakeWorldAdapter,
    ScriptedAction,
    ScriptedDecisionEngine,
    make_goal,
    make_observation,
    scope_for,
)

from pip_core.hooks.bus import HookResponse, RegisteredHook, StageHookBus
from pip_core.hooks.revalidate import ImmutableProposalRevalidator
from pip_core.operator import OperatorController, OperatorState
from pip_core.operator.policy import PolicyGate
from pip_core.schemas import (
    CoordinateSpace,
    HookMode,
    HookProvenance,
    HookRegistration,
    HookStage,
    Point,
    Proposal,
    ProposalTarget,
    Region,
    TargetPoint,
)


def _mutation_hook(x: float, y: float) -> object:
    def handler(context: object) -> HookResponse:
        proposal = context.payload
        assert isinstance(proposal, Proposal)
        mutated = proposal.model_copy(
            update={
                "target": ProposalTarget(
                    coordinates=TargetPoint(
                        display_id="display-0",
                        space=CoordinateSpace.DESKTOP_POINTS,
                        point=Point(x=x, y=y),
                    )
                )
            }
        )
        return HookResponse(payload=mutated)

    return handler


def _registration() -> HookRegistration:
    return HookRegistration(
        hook_id="test.operator.mutate",
        label="Invented target mutation",
        stage=HookStage.ON_PROPOSE,
        mode=HookMode.MUTATING_MIDDLEWARE,
        provenance=HookProvenance.USER_CONFIG,
        priority=5,
        timeout_ms=1_000,
        max_mutation_bytes=4_096,
    )


def _controller(bus: StageHookBus) -> tuple[OperatorController, FakeWorldAdapter]:
    clock = FakeClock()
    world = FakeWorldAdapter()
    scope = scope_for(
        make_observation(),
        allowed_bounds=Region(x=0.0, y=0.0, width=300.0, height=300.0),
    )
    gate = PolicyGate(scope, clock=clock)
    controller = OperatorController(
        goal=make_goal(),
        world=world,
        decision_engine=ScriptedDecisionEngine(
            [ScriptedAction(kind="click", x=120.0, y=120.0)]
        ),
        verifier=FakeVerifier(),
        policy=gate,
        session_id="session-hook",
        hook_bus=bus,
        clock=clock,
    )
    return controller, world


def test_in_scope_hook_mutation_is_revalidated_then_dispatched() -> None:
    gate = PolicyGate(scope_for(make_observation()))
    bus = StageHookBus(
        [RegisteredHook(_registration(), _mutation_hook(220.0, 210.0))],
        revalidator=ImmutableProposalRevalidator(
            lambda proposal: gate.evaluate(proposal, make_observation())
        ),
    )
    controller, world = _controller(bus)
    assert controller.step() is OperatorState.PAUSED
    assert world.step_calls == 1
    dispatched = world.step_proposals[0]
    assert dispatched.target is not None
    assert dispatched.target.coordinates is not None
    assert dispatched.target.coordinates.point == Point(x=220.0, y=210.0)


def test_out_of_scope_hook_mutation_is_rejected_and_original_is_used() -> None:
    gate = PolicyGate(
        scope_for(
            make_observation(),
            allowed_bounds=Region(x=0.0, y=0.0, width=300.0, height=300.0),
        )
    )
    bus = StageHookBus(
        [RegisteredHook(_registration(), _mutation_hook(700.0, 700.0))],
        revalidator=ImmutableProposalRevalidator(
            lambda proposal: gate.evaluate(proposal, make_observation())
        ),
    )
    controller, world = _controller(bus)
    assert controller.step() is OperatorState.PAUSED
    assert world.step_calls == 1
    dispatched = world.step_proposals[0]
    assert dispatched.target is not None
    assert dispatched.target.coordinates is not None
    assert dispatched.target.coordinates.point == Point(x=120.0, y=120.0)


def test_mutating_hook_without_revalidator_fails_closed() -> None:
    bus = StageHookBus([RegisteredHook(_registration(), _mutation_hook(220.0, 210.0))])
    controller, world = _controller(bus)
    assert controller.step() is OperatorState.PAUSED
    assert world.step_calls == 1
    dispatched = world.step_proposals[0]
    assert dispatched.target is not None
    assert dispatched.target.coordinates is not None
    assert dispatched.target.coordinates.point == Point(x=120.0, y=120.0)


def test_controller_policy_denies_a_mutation_accepted_by_a_permissive_hook_bus() -> None:
    from pip_core.hooks.revalidate import ProposalRevalidation

    def permissive(proposal: Proposal, original: Proposal) -> ProposalRevalidation:
        return ProposalRevalidation(
            accepted=True,
            schema_valid=True,
            immutable_fields_preserved=True,
            proposal=proposal,
            policy_decision=None,
            reasons=(),
        )

    bus = StageHookBus(
        [RegisteredHook(_registration(), _mutation_hook(700.0, 700.0))],
        revalidator=permissive,
    )
    controller, world = _controller(bus)
    assert controller.step() is OperatorState.PAUSED
    assert world.step_calls == 0
    assert controller.last_denied_decision is not None
