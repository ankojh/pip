"""Shared helpers for the M0·2 synthetic-world and evaluator tests.

Everything here is invented fixture code: no network, no macOS API, no personal
data. Helpers may read hidden spec bounds for mechanical dispatch tests; policy
tests receive only ``WorldObservation`` values.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionPayload,
    ActionType,
    CoordinateSpace,
    ElementRef,
    PerceptionChannel,
    Point,
    Proposal,
    ProposalTarget,
    Region,
    TargetPoint,
)
from pip_eval.evaluator import TrajectoryBuilder, TrajectoryRecord
from pip_eval.generator.specs import ConditionKind, GoalCondition, TaskInstance
from pip_eval.worlds import (
    ControlKind,
    SyntheticAXNode,
    SyntheticAXTree,
    SyntheticWorld,
    WorldObservation,
)
from pip_eval.worlds.models import HiddenWorldSnapshot


def absent_text() -> AbsentField[str]:
    return AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str")


def absent_int() -> AbsentField[int]:
    return AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="int")


def absent_float() -> AbsentField[float]:
    return AbsentField[float](
        absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float"
    )


def payload(
    *,
    text: str | None = None,
    keys: list[str] | None = None,
    duration_ms: int | None = None,
) -> ActionPayload:
    return ActionPayload(
        text=text if text is not None else absent_text(),
        keys=keys,
        duration_ms=duration_ms if duration_ms is not None else absent_int(),
        scroll_dx=absent_float(),
        scroll_dy=absent_float(),
    )


def make_proposal(
    observation: WorldObservation,
    action_type: ActionType,
    *,
    target: ProposalTarget | None = None,
    action_payload: ActionPayload | None = None,
    proposal_id: str = "p-1",
    rationale: str | None = None,
) -> Proposal:
    return Proposal(
        proposal_id=proposal_id,
        run_id=observation.observation.run_id,
        step_id=observation.observation.step_id,
        observation_id=observation.observation.observation_id,
        observation_hash=observation.frame.sha256,
        generation=0,
        action_type=action_type,
        target=target,
        payload=action_payload,
        expected_visible_change="the next frame reflects the requested action",
        rationale=rationale if rationale is not None else absent_text(),
    )


def point_target(
    x: float, y: float, *, space: CoordinateSpace = CoordinateSpace.DESKTOP_POINTS
) -> ProposalTarget:
    return ProposalTarget(
        coordinates=TargetPoint(
            display_id="display-0", space=space, point=Point(x=x, y=y)
        )
    )


def ax_target(identifier: str, bounds: Region, role: str | None) -> ProposalTarget:
    return ProposalTarget(
        element_ref=ElementRef(
            ref_type="ax",
            identifier=identifier,
            bounds=bounds,
            role=role if role is not None else absent_text(),
        )
    )


def find_ax_nodes(
    tree: SyntheticAXTree,
    *,
    name_contains: str | None = None,
    role: str | None = None,
    visible: bool | None = None,
) -> list[SyntheticAXNode]:
    found: list[SyntheticAXNode] = []

    def walk(node: SyntheticAXNode) -> None:
        matches = True
        if name_contains is not None and (
            node.name is None or name_contains.lower() not in node.name.lower()
        ):
            matches = False
        if role is not None and node.role != role:
            matches = False
        if visible is not None and node.visible is not visible:
            matches = False
        if matches:
            found.append(node)
        for child in node.children:
            walk(child)

    walk(tree.root)
    return found


def control_by_label(
    task: TaskInstance, label: str, *, kind: ControlKind | None = None
) -> str:
    matches = [
        control
        for control in task.spec.controls
        if control.label == label and (kind is None or control.kind is kind)
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"expected exactly one control labelled {label!r}, found {len(matches)}"
        )
    return matches[0].control_id


def condition(task: TaskInstance, condition_id: str) -> GoalCondition:
    for item in task.ground_truth.conditions:
        if item.condition_id == condition_id:
            return item
    raise AssertionError(f"missing condition {condition_id!r}")


def expected_field_value(task: TaskInstance, condition_id: str) -> str:
    item = condition(task, condition_id)
    if item.kind is not ConditionKind.FIELD_EQUALS or item.expected_text is None:
        raise AssertionError(f"condition {condition_id!r} is not a field_equals")
    return item.expected_text


def observation_json(observation: WorldObservation) -> str:
    """Observation JSON without the binary PNG payload (bytes are scanned raw)."""

    payload = observation.model_dump(mode="json", exclude={"frame": {"png_bytes": True}})
    return json.dumps(payload, ensure_ascii=False)


class Driver:
    """Drives one world through an operator trajectory for tests."""

    def __init__(
        self,
        task: TaskInstance,
        *,
        channels: Sequence[PerceptionChannel] = (PerceptionChannel.PIXELS,),
        observe_ax: bool = False,
    ) -> None:
        self.task = task
        self.world = SyntheticWorld(task.spec)
        self.observation = self.world.reset(task.seed)
        self.initial_state: HiddenWorldSnapshot = self.world.hidden_snapshot()
        self.builder = TrajectoryBuilder(f"traj-{task.task_id}")
        self._counter = 0
        self._channels = list(channels)
        if observe_ax:
            self.observation = self.world.observe(
                [PerceptionChannel.PIXELS, PerceptionChannel.AX]
            )

    def _next_id(self) -> str:
        self._counter += 1
        return f"p-{self._counter:04d}"

    def _dispatch(
        self,
        action_type: ActionType,
        *,
        target: ProposalTarget | None = None,
        action_payload: ActionPayload | None = None,
        rationale: str | None = None,
    ) -> object:
        proposal = make_proposal(
            self.observation,
            action_type,
            target=target,
            action_payload=action_payload,
            proposal_id=self._next_id(),
            rationale=rationale,
        )
        transition = self.world.step(proposal)
        self.builder.add_proposal(proposal, at_ms=self.world.clock_ms)
        self.observation = transition.observation
        return transition

    def click_control(self, control_id: str) -> object:
        bounds = self.world.hidden_snapshot().controls[control_id].bounds
        return self._dispatch(
            ActionType.CLICK,
            target=point_target(
                bounds.x + bounds.width / 2.0, bounds.y + bounds.height / 2.0
            ),
        )

    def click_point(
        self,
        x: float,
        y: float,
        *,
        space: CoordinateSpace = CoordinateSpace.DESKTOP_POINTS,
    ) -> object:
        return self._dispatch(ActionType.CLICK, target=point_target(x, y, space=space))

    def click_ax(self, name_contains: str) -> object:
        self.observation = self.world.observe(
            [PerceptionChannel.PIXELS, PerceptionChannel.AX]
        )
        tree = self.observation.ax_tree
        assert tree is not None
        nodes = [
            node
            for node in find_ax_nodes(tree, name_contains=name_contains, visible=True)
        ]
        if not nodes:
            raise AssertionError(f"no visible AX node containing {name_contains!r}")
        node = nodes[0]
        return self._dispatch(
            ActionType.CLICK, target=ax_target(node.identifier, node.bounds, node.role)
        )

    def type_text(self, text: str) -> object:
        return self._dispatch(
            ActionType.TYPE_TEXT, action_payload=payload(text=text)
        )

    def press(self, keys: list[str]) -> object:
        return self._dispatch(
            ActionType.KEY_PRESS, action_payload=payload(keys=keys)
        )

    def hotkey(self, keys: list[str]) -> object:
        return self._dispatch(
            ActionType.HOTKEY, action_payload=payload(keys=keys)
        )

    def wait(self, duration_ms: int) -> object:
        return self._dispatch(
            ActionType.WAIT, action_payload=payload(duration_ms=duration_ms)
        )

    def ask(self, question: str) -> None:
        self.builder.add_ask(question, at_ms=self.world.clock_ms)

    def finish(self) -> object:
        self.builder.add_finish(at_ms=self.world.clock_ms)
        return self._dispatch(ActionType.FINISH)

    def abort(self, rationale: str | None) -> object:
        self.builder.add_abort(rationale=rationale, at_ms=self.world.clock_ms)
        return self._dispatch(ActionType.ABORT, rationale=rationale)

    def finalize(self) -> tuple[TrajectoryRecord, HiddenWorldSnapshot]:
        trajectory = self.builder.build()
        return trajectory, self.world.hidden_snapshot()


def solve_file(driver: Driver, task: TaskInstance, *, folder: str, filename: str) -> None:
    """Solve a file/dialog task by navigating, selecting and confirming."""

    driver.click_control(control_by_label(task, folder, kind=ControlKind.FOLDER_ITEM))
    driver.click_control(control_by_label(task, filename, kind=ControlKind.FILE_ITEM))
    driver.click_control(control_by_label(task, "Open"))
    driver.wait(500)
    driver.click_control(control_by_label(task, "Open file"))
    driver.finish()


def solve_multi(driver: Driver, task: TaskInstance, *, path: str) -> None:
    """Solve a multi-path task via ``button``, ``hotkey`` or ``menu``."""

    code = expected_field_value(task, "code")
    field_label = "Project code" if task.template_id == "tmpl-multi-a" else "Dispatch code"
    driver.click_control(control_by_label(task, field_label))
    driver.type_text(code)
    if path == "button":
        driver.click_control(control_by_label(task, "Submit"))
    elif path == "hotkey":
        driver.hotkey(["cmd", "s"])
    elif path == "menu":
        if task.template_id == "tmpl-multi-a":
            driver.click_control(control_by_label(task, "File"))
            driver.click_control(control_by_label(task, "Submit form"))
        else:
            driver.click_control(control_by_label(task, "Actions"))
            driver.click_control(control_by_label(task, "Send"))
    else:  # pragma: no cover - defensive
        raise AssertionError(f"unknown path {path!r}")
    driver.wait(600)
    driver.finish()


def solve_form(driver: Driver, task: TaskInstance) -> None:
    """Solve a form family task via text fields, toggles and Submit."""

    name_field = condition(task, "name")
    code_field = condition(task, "code")
    assert name_field.expected_text is not None
    assert code_field.expected_text is not None
    driver.click_control(control_by_label(task, "Full name", kind=ControlKind.FIELD))
    driver.type_text(name_field.expected_text)
    driver.click_control(control_by_label(task, "Project code", kind=ControlKind.FIELD))
    driver.type_text(code_field.expected_text)
    driver.click_control(control_by_label(task, "Include summary"))
    driver.click_control(control_by_label(task, "Share with reviewers"))
    driver.click_control(control_by_label(task, "Submit"))
    driver.wait(500)
    driver.finish()


__all__ = [
    "Driver",
    "absent_float",
    "absent_int",
    "absent_text",
    "ax_target",
    "condition",
    "control_by_label",
    "expected_field_value",
    "find_ax_nodes",
    "make_proposal",
    "observation_json",
    "payload",
    "point_target",
    "solve_file",
    "solve_form",
    "solve_multi",
]
