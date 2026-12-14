"""Support helpers for the M4·2 checkpoint and Phase 1 release tests."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

_M2_SUPPORT = Path(__file__).resolve().parents[1] / "m2"
if str(_M2_SUPPORT) not in sys.path:
    sys.path.insert(0, str(_M2_SUPPORT))

from m2_support import (  # noqa: E402
    ReferenceOperatorPolicy,
    SyntheticBenchmarkWorld,
)

from pip_core.operator import (  # noqa: E402
    AdaptiveDecisionEngine,
    MultiSignalVerifier,
    StructuredRecoveryAdvisor,
)
from pip_core.operator.checkpoints import (  # noqa: E402
    CheckpointManager,
    CheckpointRecorder,
    CrashInjector,
    CrashPoint,
    SimulatedEngineCrash,
)
from pip_core.operator.controller import (  # noqa: E402
    OperatorController,
    OperatorState,
    RunBudget,
    RunMode,
)
from pip_core.operator.policy import PolicyGate, PolicyScope  # noqa: E402
from pip_core.operator.routing import (  # noqa: E402
    HistorySignals,
    RouterThresholds,
    Stakes,
)
from pip_core.schemas import Goal  # noqa: E402
from pip_core.store import EvidenceStore  # noqa: E402
from pip_eval.generator.specs import TaskInstance  # noqa: E402
from pip_eval.worlds import SyntheticWorld  # noqa: E402


@dataclass
class OperatorRig:
    """A real M2 operator with checkpoint instrumentation and its live world."""

    task: TaskInstance
    world: SyntheticWorld
    adapter: SyntheticBenchmarkWorld
    controller: OperatorController
    recorder: CheckpointRecorder
    manager: CheckpointManager
    store: EvidenceStore
    db_path: Path
    checkpoint_dir: Path
    injector: CrashInjector
    policy: object
    scope: PolicyScope
    holder: dict[str, OperatorController] = field(default_factory=dict)


def build_rig(
    task: TaskInstance,
    *,
    checkpoint_dir: Path,
    db_path: Path,
    policy: object | None = None,
    crash_point: CrashPoint | None = None,
    mode: RunMode = RunMode.AUTONOMY,
    max_actions: int = 24,
) -> OperatorRig:
    """Build one instrumented controller over a fresh synthetic world."""

    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    adapter = SyntheticBenchmarkWorld(world)
    active_policy = policy or ReferenceOperatorPolicy(
        goal_text=task.ground_truth.goal_text,
        success_description=task.ground_truth.success_description,
    )
    store = EvidenceStore(db_path)
    manager = CheckpointManager(checkpoint_dir, store=store)
    holder: dict[str, OperatorController] = {}
    engine = AdaptiveDecisionEngine(
        source=active_policy,  # type: ignore[arg-type]
        thresholds=RouterThresholds(),
        signals=HistorySignals(lambda: holder["controller"].history),
        stakes=Stakes.NORMAL,
        clock=lambda: world.clock_ms,
    )
    verifier = MultiSignalVerifier(
        semantic=active_policy,  # type: ignore[arg-type]
        completion=active_policy.completion_check(),  # type: ignore[attr-defined]
        config=active_policy.settling,  # type: ignore[attr-defined]
        clock=lambda: world.clock_ms,
        sleeper=lambda seconds: None,
    )
    scope = PolicyScope(
        scope_id=f"scope-{task.task_id[-8:]}",
        allowed_display_ids=("display-0",),
        allowed_window_ids=("window-main",),
    )
    injector = CrashInjector(target=crash_point)
    recorder = CheckpointRecorder(
        manager,
        run_id=world.run_id,
        policy_scope=scope,
        injector=injector,
        clock=lambda: world.clock_ms,
    )
    collaborators = recorder.instrument(
        world=adapter,
        decision_engine=engine,
        verifier=verifier,
        policy=PolicyGate(scope, clock=lambda: world.clock_ms),
    )
    goal = Goal(
        goal_id=f"goal-{task.task_id}"[:64],
        text=task.ground_truth.goal_text,
        success_description=task.ground_truth.success_description,
        mode="autonomy",
        created_at_monotonic_ms=0,
    )
    controller = OperatorController(
        goal=goal,
        world=collaborators.world,
        decision_engine=collaborators.decision_engine,
        verifier=collaborators.verifier,
        policy=collaborators.policy,
        session_id="session-m4-checkpoint",
        recovery_advisor=StructuredRecoveryAdvisor(),
        evidence_store=store,
        mode=mode,
        budget=RunBudget(max_actions=max_actions, max_duration_ms=600_000),
        run_id=world.run_id,
        clock=lambda: world.clock_ms,
        decision_timeout_ms=60_000,
        verification_timeout_ms=60_000,
        max_observation_age_ms=60_000,
    )
    holder["controller"] = controller
    recorder.attach(controller)
    return OperatorRig(
        task=task,
        world=world,
        adapter=adapter,
        controller=controller,
        recorder=recorder,
        manager=manager,
        store=store,
        db_path=db_path,
        checkpoint_dir=checkpoint_dir,
        injector=injector,
        policy=active_policy,
        scope=scope,
        holder=holder,
    )


def run_until_crash(rig: OperatorRig, *, max_cycles: int = 120) -> SimulatedEngineCrash | None:
    """Start and run until completion or the injected simulated engine crash."""

    try:
        rig.controller.start()
        rig.controller.run(max_cycles=max_cycles)
    except SimulatedEngineCrash as crash:
        return crash
    return None


def step_with_sync(rig: OperatorRig) -> OperatorState:
    """Execute one step-mode action+verification and persist its milestone."""

    rig.controller.start() if rig.controller.state is OperatorState.READY else None
    state = rig.controller.step()
    rig.recorder.sync()
    return state
