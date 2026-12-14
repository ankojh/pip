"""Isolated Tier 3 tree/beam lookahead over M0·2 deterministic world snapshots (M6·1).

Tier 3 search only ever constructs its own resettable :class:`SyntheticWorld`
from a :class:`WorldSpec`, snapshots full state (including virtual clock, timers
and RNG through M0·2 ``snapshot``/``restore``) and executes candidate actions
inside that sandbox. It holds no live desktop actuator and never mutates any
external world or evaluator state.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from pydantic import Field, model_validator

from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionPayload,
    ActionType,
    CoordinateSpace,
    Point,
    Proposal,
    ProposalTarget,
    Region,
    Size,
    StrictModel,
    TargetPoint,
)
from pip_eval.worlds.models import (
    ControlAction,
    ControlKind,
    ControlLayer,
    ControlSpec,
    WorldObservation,
    WorldSpec,
)
from pip_eval.worlds.theme import ThemeName
from pip_eval.worlds.world import SyntheticWorld
from pip_workbenches.reasoning.critic import CRITIC_ISOLATION_NOTICE
from pip_workbenches.reasoning.inspector import TraceProvenance
from pip_workbenches.reasoning.search import (
    BudgetTelemetry,
    BudgetTracker,
    SearchBudget,
)

TIER3_BADGE: Final = "Isolated · Zero Live Desktop Input"
TIER3_EXECUTION_MODE: Final = "predict_only_isolated"
TIER3_LIVE_ACTUATOR_AVAILABLE: Final = False
TIER3_ISOLATION_NOTICE: Final = (
    "Tier 3 lookahead runs exclusively on resettable M0.2 synthetic world snapshots "
    "(full state including timers and RNG); zero live actuation and zero external state mutation."
)
_ALLOWED_SANDBOX_ACTIONS: Final = frozenset(
    {
        ActionType.CLICK,
        ActionType.WAIT,
        ActionType.TYPE_TEXT,
        ActionType.KEY_PRESS,
        ActionType.HOTKEY,
        ActionType.FINISH,
        ActionType.ABORT,
    }
)


class Tier3SandboxError(RuntimeError):
    """Invalid snapshot reference or action in the Tier 3 sandbox."""


class SandboxAction(StrictModel):
    """One deterministic action candidate inside the synthetic-world sandbox."""

    action_id: str = Field(min_length=1, max_length=120)
    action_type: ActionType
    x: float | None = None
    y: float | None = None
    text: str = ""
    keys: tuple[str, ...] = ()
    duration_ms: int = Field(default=100, ge=0, le=60_000)
    token_cost: int = Field(default=1, ge=1, le=100_000)

    @model_validator(mode="after")
    def _action_supported(self) -> SandboxAction:
        if self.action_type not in _ALLOWED_SANDBOX_ACTIONS:
            raise ValueError(
                f"action {self.action_type.value!r} is not permitted in the Tier 3 sandbox"
            )
        return self


@dataclass(frozen=True)
class _SnapshotRecord:
    snapshot_id: str
    handle_id: str
    parent_snapshot_id: str | None
    depth: int
    step: int
    clock_ms: int
    observation_id: str
    observation_sha256: str
    action_history: tuple[str, ...]
    cumulative_tokens: int


class Tier3Sandbox:
    """Private synthetic world wrapper with portable snapshot handles."""

    execution_mode: Final = TIER3_EXECUTION_MODE
    live_actuator_available: Final = TIER3_LIVE_ACTUATOR_AVAILABLE
    badge: Final = TIER3_BADGE

    def __init__(self, world_spec: WorldSpec, *, seed: int = 0) -> None:
        self._spec = world_spec
        self._world = SyntheticWorld(world_spec)
        self._world.reset(seed)
        self._seed = seed
        self._records: dict[str, _SnapshotRecord] = {}
        self._handles: dict[str, Any] = {}
        self._counter = 0
        root_handle = self._world.snapshot()
        observation = self._world.observe()
        self._root = self._register(
            handle=root_handle,
            parent_snapshot_id=None,
            depth=0,
            observation=observation,
            action_history=(),
            cumulative_tokens=0,
        )

    @property
    def root_snapshot_id(self) -> str:
        return self._root.snapshot_id

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def clock_ms(self) -> int:
        return self._world.clock_ms

    def isolation_descriptor(self) -> dict[str, object]:
        return {
            "badge": self.badge,
            "execution_mode": self.execution_mode,
            "live_actuator_available": self.live_actuator_available,
            "source": "M0.2 SyntheticWorld snapshot/restore",
            "external_state_mutation": False,
            "notice": TIER3_ISOLATION_NOTICE,
        }

    def _register(
        self,
        *,
        handle: Any,
        parent_snapshot_id: str | None,
        depth: int,
        observation: WorldObservation,
        action_history: tuple[str, ...],
        cumulative_tokens: int,
    ) -> _SnapshotRecord:
        self._counter += 1
        snapshot_id = f"t3snap-{self._counter:06d}"
        self._handles[snapshot_id] = handle
        record = _SnapshotRecord(
            snapshot_id=snapshot_id,
            handle_id=handle.handle_id,
            parent_snapshot_id=parent_snapshot_id,
            depth=depth,
            step=handle.step,
            clock_ms=handle.captured_at_ms,
            observation_id=observation.observation.observation_id,
            observation_sha256=observation.frame.sha256,
            action_history=action_history,
            cumulative_tokens=cumulative_tokens,
        )
        self._records[snapshot_id] = record
        return record

    def record(self, snapshot_id: str) -> _SnapshotRecord:
        record = self._records.get(snapshot_id)
        if record is None:
            raise Tier3SandboxError(f"unknown sandbox snapshot {snapshot_id!r}")
        return record

    def restore(self, snapshot_id: str) -> WorldObservation:
        """Restore full M0.2 snapshot state (timers/RNG included) and observe."""

        record = self.record(snapshot_id)
        handle = self._handles[snapshot_id]
        self._world.restore(handle)
        observation = self._world.observe()
        if observation.frame.sha256 != record.observation_sha256:
            raise Tier3SandboxError(
                f"restored observation digest for {snapshot_id!r} did not match snapshot"
            )
        return observation

    def _build_proposal(
        self,
        action: SandboxAction,
        observation: WorldObservation,
        proposal_index: int,
    ) -> Proposal:
        target: ProposalTarget | None = None
        payload: ActionPayload | None = None
        if action.action_type in {ActionType.CLICK, ActionType.DOUBLE_CLICK}:
            if action.x is None or action.y is None:
                raise Tier3SandboxError("click sandbox action requires x/y coordinates")
            display_id = observation.observation.displays[0].display_id
            target = ProposalTarget(
                coordinates=TargetPoint(
                    display_id=display_id,
                    space=CoordinateSpace.DESKTOP_POINTS,
                    point=Point(x=action.x, y=action.y),
                )
            )
        elif action.action_type is ActionType.WAIT:
            payload = ActionPayload(
                text=_absent_text(),
                keys=None,
                duration_ms=action.duration_ms,
                scroll_dx=_absent_float(),
                scroll_dy=_absent_float(),
            )
        elif action.action_type is ActionType.TYPE_TEXT:
            payload = ActionPayload(
                text=action.text,
                keys=None,
                duration_ms=_absent_int(),
                scroll_dx=_absent_float(),
                scroll_dy=_absent_float(),
            )
        elif action.action_type in {ActionType.KEY_PRESS, ActionType.HOTKEY}:
            payload = ActionPayload(
                text=_absent_text(),
                keys=list(action.keys),
                duration_ms=_absent_int(),
                scroll_dx=_absent_float(),
                scroll_dy=_absent_float(),
            )
        return Proposal(
            proposal_id=f"t3p-{proposal_index:06d}",
            run_id=observation.observation.run_id,
            step_id=observation.observation.step_id,
            observation_id=observation.observation.observation_id,
            observation_hash=observation.frame.sha256,
            generation=0,
            action_type=action.action_type,
            target=target,
            payload=payload,
            expected_visible_change="synthetic sandbox transition",
            rationale=_absent_text(),
        )

    def apply_action(
        self,
        snapshot_id: str,
        action: SandboxAction,
        *,
        proposal_index: int = 1,
    ) -> tuple[str, dict[str, object]]:
        """Execute one action on a restored snapshot branch and snapshot the child."""

        parent = self.record(snapshot_id)
        observation = self.restore(snapshot_id)
        proposal = self._build_proposal(action, observation, proposal_index)
        transition = self._world.step(proposal)
        child_observation = transition.observation
        child_handle = self._world.snapshot()
        child = self._register(
            handle=child_handle,
            parent_snapshot_id=parent.snapshot_id,
            depth=parent.depth + 1,
            observation=child_observation,
            action_history=(*parent.action_history, action.action_id),
            cumulative_tokens=parent.cumulative_tokens + action.token_cost,
        )
        outcome: dict[str, object] = {
            "child_snapshot_id": child.snapshot_id,
            "parent_snapshot_id": parent.snapshot_id,
            "action_id": action.action_id,
            "action_type": action.action_type.value,
            "effect": transition.effect.value,
            "accepted": transition.accepted,
            "elapsed_ms": transition.elapsed_ms,
            "clock_ms": self._world.clock_ms,
            "observation_sha256": child_observation.frame.sha256,
            "depth": child.depth,
            "action_history": list(child.action_history),
            "token_cost": action.token_cost,
        }
        return child.snapshot_id, outcome


def _absent_text() -> AbsentField[str]:
    return AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str")


def _absent_int() -> AbsentField[int]:
    return AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="int")


def _absent_float() -> AbsentField[float]:
    return AbsentField[float](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float")


class Tier3NodeRecord(StrictModel):
    node_id: str
    snapshot_id: str
    parent_node_id: str | None = None
    depth: int = Field(ge=0)
    action_id: str | None = None
    action_type: str | None = None
    score: float
    effect: str = ""
    observation_sha256: str = ""
    action_history: tuple[str, ...] = ()


class Tier3SearchResult(StrictModel):
    strategy: Literal["tier3_tree_beam"] = "tier3_tree_beam"
    root_snapshot_id: str
    best_node_id: str | None = None
    best_snapshot_id: str | None = None
    best_score: float | None = None
    best_depth: int = Field(default=0, ge=0)
    best_action_history: tuple[str, ...] = ()
    nodes: tuple[Tier3NodeRecord, ...] = ()
    beam_width: int = Field(ge=1)
    telemetry: BudgetTelemetry
    provenance: TraceProvenance = TraceProvenance.PROMPTED_RATIONALE
    isolation_notice: str = TIER3_ISOLATION_NOTICE
    critic_isolation_notice: str = CRITIC_ISOLATION_NOTICE
    detail: str = ""


def default_branch_actions(
    observation: WorldObservation, depth: int, *, token_cost: int = 1
) -> tuple[SandboxAction, ...]:
    """Deterministic branch actions derived only from the visible observation."""

    actions: list[SandboxAction] = [
        SandboxAction(
            action_id=f"d{depth}-wait-short",
            action_type=ActionType.WAIT,
            duration_ms=50,
            token_cost=token_cost,
        ),
        SandboxAction(
            action_id=f"d{depth}-wait-long",
            action_type=ActionType.WAIT,
            duration_ms=120,
            token_cost=token_cost,
        ),
    ]
    tree = observation.ax_tree
    if tree is not None and depth == 0:
        for index, node in enumerate(tree.root.children[:2]):
            actions.append(
                SandboxAction(
                    action_id=f"d{depth}-click-{index}",
                    action_type=ActionType.CLICK,
                    x=node.bounds.x + node.bounds.width / 2.0,
                    y=node.bounds.y + node.bounds.height / 2.0,
                    token_cost=token_cost,
                )
            )
    return tuple(actions)


def _default_scorer(
    observation: WorldObservation,
    action_history: Sequence[str],
    goal_text: str,
    visible_evidence: Sequence[str],
) -> float:
    names: list[str] = [action_history[-1]] if action_history else []
    if observation.ax_tree is not None:

        def walk(node: Any) -> None:
            if node.name:
                names.append(str(node.name))
            for child in node.children:
                walk(child)

        walk(observation.ax_tree.root)
    observation_words = set(" ".join(names + list(visible_evidence)).lower().split())
    goal_words = set(goal_text.lower().split())
    if not goal_words:
        return 0.5
    overlap = goal_words & observation_words
    return min(1.0, len(overlap) / max(1, len(goal_words)))


@dataclass(frozen=True)
class _Node:
    node_id: str
    snapshot_id: str
    depth: int
    score: float
    action_history: tuple[str, ...]
    parent_node_id: str | None = None
    action_id: str | None = None
    action_type: str | None = None
    effect: str = ""
    observation_sha256: str = ""


def run_tier3_tree_search(
    sandbox: Tier3Sandbox,
    *,
    budget: SearchBudget,
    beam_width: int | None = None,
    goal_text: str = "",
    visible_evidence: Sequence[str] = (),
    action_provider: Callable[[WorldObservation, int], Sequence[SandboxAction]] | None = None,
    scorer: Callable[[WorldObservation, Sequence[str]], float] | None = None,
    clock: Callable[[], float] | None = None,
    tokens_per_action: int = 1,
) -> Tier3SearchResult:
    """Bounded Tier 3 tree/beam lookahead strictly on sandbox snapshots."""

    width = beam_width if beam_width is not None else max(1, min(2, budget.max_candidates))
    if width < 1:
        raise Tier3SandboxError("beam_width must be at least 1")
    provider = action_provider or (
        lambda observation, depth: default_branch_actions(
            observation, depth, token_cost=tokens_per_action
        )
    )
    score_fn = scorer or (
        lambda observation, history: _default_scorer(
            observation, history, goal_text, visible_evidence
        )
    )
    tracker = (
        BudgetTracker(budget, clock=clock)
        if clock is not None
        else BudgetTracker(budget)
    )
    root_observation = sandbox.restore(sandbox.root_snapshot_id)
    root_score = float(score_fn(root_observation, ()))
    root = _Node(
        node_id="node-000000",
        snapshot_id=sandbox.root_snapshot_id,
        depth=0,
        score=root_score,
        action_history=(),
        observation_sha256=root_observation.frame.sha256,
    )
    nodes: list[_Node] = [root]
    frontier: tuple[_Node, ...] = (root,)
    node_counter = 1
    proposal_counter = 0
    best = root
    stop_reason: str | None = None

    if budget.max_total_tokens < 1:
        raise Tier3SandboxError("max_total_tokens must be >= 1")

    for depth in range(1, budget.max_depth + 1):
        if not frontier:
            break
        next_level: list[_Node] = []
        for parent in frontier:
            if tracker.elapsed_seconds() >= budget.max_wall_seconds:
                stop_reason = "max_wall_seconds"
                tracker.stop(stop_reason)
                break
            remaining_nodes = tracker.check_limits(next_depth=depth)
            if remaining_nodes is not None:
                stop_reason = remaining_nodes
                tracker.stop(stop_reason)
                break
            parent_observation = sandbox.restore(parent.snapshot_id)
            actions = tuple(provider(parent_observation, parent.depth))
            for action in actions:
                if tracker.elapsed_seconds() >= budget.max_wall_seconds:
                    stop_reason = "max_wall_seconds"
                    tracker.stop(stop_reason)
                    break
                token_cost = max(1, action.token_cost)
                reason = tracker.admit(
                    depth=depth,
                    tokens=token_cost,
                    candidate=True,
                    node=True,
                )
                if reason is not None:
                    stop_reason = reason
                    break
                proposal_counter += 1
                child_snapshot_id, outcome = sandbox.apply_action(
                    parent.snapshot_id,
                    action.model_copy(update={"token_cost": token_cost}),
                    proposal_index=proposal_counter,
                )
                child_observation = sandbox.restore(child_snapshot_id)
                history = (*parent.action_history, action.action_id)
                score = float(score_fn(child_observation, history))
                node = _Node(
                    node_id=f"node-{node_counter:06d}",
                    snapshot_id=child_snapshot_id,
                    depth=depth,
                    score=score,
                    action_history=history,
                    parent_node_id=parent.node_id,
                    action_id=action.action_id,
                    action_type=action.action_type.value,
                    effect=str(outcome.get("effect", "")),
                    observation_sha256=child_observation.frame.sha256,
                )
                node_counter += 1
                nodes.append(node)
                next_level.append(node)
            if stop_reason is not None:
                break
        if next_level:
            next_level.sort(
                key=lambda item: (-item.score, item.node_id),
            )
            trimmed = tuple(next_level[:width])
            for candidate in trimmed:
                if candidate.score > best.score:
                    best = candidate
            frontier = trimmed
        else:
            frontier = ()
        if stop_reason is not None:
            break
        if tracker.check_limits(next_depth=depth + 1) is not None:
            stop_reason = tracker.check_limits(next_depth=depth + 1)
            if stop_reason is not None:
                tracker.stop(stop_reason)
            break
    max_observed_depth = max((node.depth for node in nodes), default=0)
    if (
        stop_reason is None
        and max_observed_depth >= budget.max_depth
        and budget.max_depth > 0
    ):
        # Finished the declared depth cap naturally (not a budget truncation).
        stop_reason = None
    telemetry = tracker.telemetry(completed=stop_reason is None)
    records = tuple(
        Tier3NodeRecord(
            node_id=node.node_id,
            snapshot_id=node.snapshot_id,
            parent_node_id=node.parent_node_id,
            depth=node.depth,
            action_id=node.action_id,
            action_type=node.action_type,
            score=node.score,
            effect=node.effect,
            observation_sha256=node.observation_sha256,
            action_history=node.action_history,
        )
        for node in nodes
    )
    detail = (
        f"nodes={telemetry.nodes_used}/{budget.max_nodes}, "
        f"candidates={telemetry.candidates_used}/{budget.max_candidates}, "
        f"depth={telemetry.max_depth_reached}/{budget.max_depth}, "
        f"tokens={telemetry.total_tokens}/{budget.max_total_tokens}, "
        f"stop={telemetry.stop_reason}, best={best.node_id} score={best.score:.4f}"
    )
    return Tier3SearchResult(
        root_snapshot_id=sandbox.root_snapshot_id,
        best_node_id=best.node_id,
        best_snapshot_id=best.snapshot_id,
        best_score=best.score,
        best_depth=best.depth,
        best_action_history=best.action_history,
        nodes=records,
        beam_width=width,
        telemetry=telemetry,
        detail=detail,
    )


def tier3_fixture_world_spec() -> WorldSpec:
    """A small deterministic synthetic world spec for isolated Tier 3 runs."""

    return WorldSpec(
        spec_id="tier3-reasoning-fixture-world",
        window_title="Documents",
        app_label="Files",
        display_size_points=Size(width=320.0, height=240.0),
        window_bounds_points=Region(x=20.0, y=20.0, width=280.0, height=200.0),
        theme=ThemeName.LIGHT,
        typography_scale=1.0,
        backing_scale=1.0,
        distractor_count=0,
        initial_folder="Documents",
        controls=[
            ControlSpec(
                control_id="folder-documents",
                kind=ControlKind.FOLDER_ITEM,
                layer=ControlLayer.WINDOW,
                label="Documents",
                bounds=Region(x=30.0, y=50.0, width=120.0, height=32.0),
                action=ControlAction.NAVIGATE_FOLDER,
                folder="Documents",
            ),
            ControlSpec(
                control_id="file-report",
                kind=ControlKind.FILE_ITEM,
                layer=ControlLayer.WINDOW,
                label="report.txt",
                bounds=Region(x=30.0, y=96.0, width=160.0, height=32.0),
                action=ControlAction.SELECT_FILE,
                folder="Documents",
            ),
            ControlSpec(
                control_id="open-button",
                kind=ControlKind.BUTTON,
                layer=ControlLayer.WINDOW,
                label="Open",
                bounds=Region(x=200.0, y=176.0, width=80.0, height=28.0),
                action=ControlAction.SUBMIT,
            ),
        ],
    )


__all__ = [
    "TIER3_BADGE",
    "TIER3_EXECUTION_MODE",
    "TIER3_ISOLATION_NOTICE",
    "TIER3_LIVE_ACTUATOR_AVAILABLE",
    "SandboxAction",
    "Tier3NodeRecord",
    "Tier3Sandbox",
    "Tier3SandboxError",
    "Tier3SearchResult",
    "default_branch_actions",
    "run_tier3_tree_search",
    "tier3_fixture_world_spec",
]
