"""Generation-counter races: late decisions/outcomes must never effect anything."""

from __future__ import annotations

import threading
from dataclasses import dataclass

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

from pip_core.operator import OperatorController, OperatorState, RunMode
from pip_core.operator.policy import PolicyGate
from pip_core.operator.protocols import (
    CancellationToken,
    DecisionResult,
)


def _controller(
    *,
    engine: object,
    verifier: object,
    mode: RunMode = RunMode.STEP,
) -> tuple[OperatorController, FakeWorldAdapter]:
    clock = FakeClock()
    world = FakeWorldAdapter()
    controller = OperatorController(
        goal=make_goal(),
        world=world,
        decision_engine=engine,  # type: ignore[arg-type]
        verifier=verifier,  # type: ignore[arg-type]
        policy=PolicyGate(scope_for(make_observation()), clock=clock),
        session_id="session-race",
        clock=clock,
        mode=mode,
    )
    return controller, world


def test_pause_during_inference_drops_the_late_proposal_without_dispatch() -> None:
    holder: dict[str, OperatorController] = {}
    engine = ScriptedDecisionEngine(
        [ScriptedAction(kind="click", x=120.0, y=120.0, pause_controller=True)],
        controller_getter=lambda: holder.get("controller"),
    )
    controller, world = _controller(engine=engine, verifier=FakeVerifier())
    holder["controller"] = controller
    assert controller.step() is OperatorState.PAUSED
    assert controller.generation == 1
    assert world.step_calls == 0
    assert engine.calls == 1
    assert any(drop.kind == "decision" for drop in controller.dropped_results)
    assert controller.actions_used == 0


def test_stop_during_inference_drops_the_late_proposal_without_dispatch() -> None:
    holder: dict[str, OperatorController] = {}
    engine = ScriptedDecisionEngine(
        [ScriptedAction(kind="click", x=120.0, y=120.0, stop_controller=True)],
        controller_getter=lambda: holder.get("controller"),
    )
    controller, world = _controller(engine=engine, verifier=FakeVerifier())
    holder["controller"] = controller
    assert controller.step() is OperatorState.STOPPED
    assert controller.generation == 1
    assert world.step_calls == 0
    assert any(drop.kind == "decision" for drop in controller.dropped_results)


@dataclass
class BlockingEngine:
    """Wait inside inference until another thread pauses the controller."""

    inner: ScriptedDecisionEngine
    started: threading.Event
    release: threading.Event

    def propose(
        self,
        context: object,
        deadline_ms: int,
        generation: int,
        cancel_token: CancellationToken,
    ) -> DecisionResult:
        self.started.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("test engine release was not signalled")
        return self.inner.propose(context, deadline_ms, generation, cancel_token)


def test_cross_thread_pause_wins_a_real_inference_race() -> None:
    clock = FakeClock()
    world = FakeWorldAdapter()
    started = threading.Event()
    release = threading.Event()

    inner = ScriptedDecisionEngine(
        [ScriptedAction(kind="click", x=120.0, y=120.0)],
        controller_getter=None,
    )
    engine = BlockingEngine(inner=inner, started=started, release=release)
    controller = OperatorController(
        goal=make_goal(),
        world=world,
        decision_engine=engine,
        verifier=FakeVerifier(),
        policy=PolicyGate(scope_for(make_observation()), clock=clock),
        session_id="session-race",
        clock=clock,
    )
    result: list[OperatorState] = []

    def run_step() -> None:
        result.append(controller.step())

    thread = threading.Thread(target=run_step)
    thread.start()
    try:
        assert started.wait(timeout=5), "decision engine never started"
        assert controller.pause("thread_pause") is OperatorState.PAUSED
    finally:
        release.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert result == [OperatorState.PAUSED]
    assert controller.generation == 1
    assert world.step_calls == 0
    assert any(drop.kind == "decision" for drop in controller.dropped_results)


def test_stop_during_verification_drops_outcome_and_marks_unresolved() -> None:
    holder: dict[str, OperatorController] = {}
    verifier = FakeVerifier(stop_on_verify=True, controller_getter=lambda: holder.get("controller"))
    engine = ScriptedDecisionEngine(
        [ScriptedAction(kind="click", x=120.0, y=120.0)],
        controller_getter=None,
    )
    controller, world = _controller(engine=engine, verifier=verifier)
    holder["controller"] = controller
    assert controller.step() is OperatorState.STOPPED
    assert world.step_calls == 1
    assert controller.generation == 1
    assert controller.ledger.pending_dispatch_ids, "uncertain effect must be unresolved"
    assert any(drop.kind == "outcome" for drop in controller.dropped_results)


def test_autonomy_stops_at_once_when_take_over_arrives_from_target_input() -> None:
    holder: dict[str, OperatorController] = {}
    world = FakeWorldAdapter()

    class TakeOverEngine(ScriptedDecisionEngine):
        def propose(self, context, deadline_ms, generation, cancel_token):  # type: ignore[no-untyped-def]
            result = super().propose(context, deadline_ms, generation, cancel_token)
            if self.calls == 1:
                from pip_core.operator import InputEvent, InputEventKind, InputSurface

                controller = holder["controller"]
                controller.on_input_event(
                    InputEvent(
                        surface=InputSurface.TARGET,
                        kind=InputEventKind.KEY,
                        at_ms=1_000,
                    )
                )
            return result

    takeover_engine = TakeOverEngine(
        [ScriptedAction(kind="click", x=120.0, y=120.0)],
        controller_getter=lambda: holder.get("controller"),
    )
    takeover_controller = OperatorController(
        goal=make_goal(),
        world=world,
        decision_engine=takeover_engine,
        verifier=FakeVerifier(),
        policy=PolicyGate(scope_for(make_observation()), clock=FakeClock()),
        session_id="session-race",
        clock=FakeClock(),
        mode=RunMode.AUTONOMY,
    )
    holder["controller"] = takeover_controller
    assert takeover_controller.run() is OperatorState.PAUSED
    assert world.step_calls == 0
    assert takeover_engine.calls == 1
    assert any(drop.kind == "decision" for drop in takeover_controller.dropped_results)


def test_physical_target_input_wins_an_in_flight_inference_race() -> None:
    from pip_core.operator import InputEvent, InputEventKind, InputSurface

    clock = FakeClock()
    world = FakeWorldAdapter()
    started = threading.Event()
    release = threading.Event()
    inner = ScriptedDecisionEngine(
        [ScriptedAction(kind="click", x=120.0, y=120.0)],
        controller_getter=None,
    )
    engine = BlockingEngine(inner=inner, started=started, release=release)
    controller = OperatorController(
        goal=make_goal(),
        world=world,
        decision_engine=engine,
        verifier=FakeVerifier(),
        policy=PolicyGate(scope_for(make_observation()), clock=clock),
        session_id="session-race",
        clock=clock,
    )
    result: list[OperatorState] = []

    def run_step() -> None:
        result.append(controller.step())

    thread = threading.Thread(target=run_step)
    thread.start()
    try:
        assert started.wait(timeout=5)
        assert (
            controller.on_input_event(
                InputEvent(
                    surface=InputSurface.TARGET,
                    kind=InputEventKind.KEY,
                    at_ms=1_000,
                )
            )
            is OperatorState.PAUSED
        )
        assert controller.generation == 1
    finally:
        release.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert result == [OperatorState.PAUSED]
    assert world.step_calls == 0
    assert any(drop.kind == "decision" for drop in controller.dropped_results)
