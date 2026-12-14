"""Operator session surface and deterministic fake experiment adapters (M0·4).

The session is the entire world an adapter may see. It exposes the operator task
input (goal text plus labelled memory fixtures), the public experiment seed, the
current pixels/AX observation, budget counters and action primitives. It holds
no task instance, family/template/cluster id, split label, answer key, evaluator
or hidden-world snapshot. Actions go through callables supplied by the runner, so
the session object itself has no attribute that can return hidden state.

Fake adapters are deterministic test fixtures, not model evidence:

* ``builtin.file-open`` genuinely solves the synthetic file-dialog family from
  the visible goal text and AX tree (independent evaluation verifies it).
* ``builtin.finish-only`` fabricates an early success claim and must fail the
  independent evaluator whenever the task requires a state change.
* ``builtin.noop``, ``builtin.no-change``, ``builtin.timeout``,
  ``builtin.parse-error``, ``builtin.canceled``, ``builtin.inconclusive`` and
  ``builtin.missing-artifact`` exercise each preserved outcome class.
* ``builtin.planned`` selects one of the above per seed from inert, predeclared
  arm parameters, which is how hand-calculated fixtures vary their outcomes.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionPayload,
    ActionType,
    CoordinateSpace,
    ElementRef,
    Point,
    Proposal,
    ProposalTarget,
    TargetPoint,
)
from pip_eval.experiments.models import TrialOutcomeStatus
from pip_eval.experiments.spec import ExperimentArm, ExperimentBudgets
from pip_eval.worlds.models import (
    StepEffect,
    StepTransition,
    SyntheticAXNode,
    SyntheticAXTree,
    WorldObservation,
)

_MUTATING_ACTIONS = frozenset(
    {
        ActionType.CLICK,
        ActionType.DOUBLE_CLICK,
        ActionType.RIGHT_CLICK,
        ActionType.DRAG,
        ActionType.SCROLL,
        ActionType.TYPE_TEXT,
        ActionType.KEY_PRESS,
        ActionType.HOTKEY,
    }
)

_FILE_GOAL = re.compile(
    r"^Open \u201c(?P<file>[^\u201d]+)\u201d from the \u201c(?P<folder>[^\u201d]+)\u201d "
    r"folder\.$"
)


class AdapterError(RuntimeError):
    """Base class for a typed adapter failure the runner preserves as an outcome."""


class AdapterParseError(AdapterError):
    """The adapter produced output that could not be parsed into a proposal."""


class AdapterTimeout(AdapterError):
    """A predeclared step, time or token budget was exhausted."""


class AdapterCanceled(AdapterError):
    """The attempt was canceled by a control signal."""


class AdapterInconclusive(AdapterError):
    """The adapter could not reach a decision and the attempt is inconclusive."""


class AdapterMissingArtifact(AdapterError):
    """The adapter depended on an artifact that was not present."""


def _absent_text() -> AbsentField[str]:
    return AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str")


def _absent_int() -> AbsentField[int]:
    return AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="int")


def _absent_float() -> AbsentField[float]:
    return AbsentField[float](
        absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float"
    )


def _payload(
    *,
    text: str | None = None,
    keys: list[str] | None = None,
    duration_ms: int | None = None,
) -> ActionPayload:
    return ActionPayload(
        text=text if text is not None else _absent_text(),
        keys=keys,
        duration_ms=duration_ms if duration_ms is not None else _absent_int(),
        scroll_dx=_absent_float(),
        scroll_dy=_absent_float(),
    )


ObserveFn = Callable[[], WorldObservation]
StepFn = Callable[[Proposal], StepTransition]
ClockFn = Callable[[], int]


class OperatorSession:
    """The operator-visible surface handed to one arm attempt."""

    def __init__(
        self,
        *,
        task_goal: str,
        memory_labels: Sequence[str],
        run_id: str,
        seed: int,
        arm_id: str,
        budgets: ExperimentBudgets,
        observation: WorldObservation,
        observe_fn: ObserveFn,
        step_fn: StepFn,
        clock_fn: ClockFn,
    ) -> None:
        self._goal_text = task_goal
        self._memory_labels = tuple(memory_labels)
        self._run_id = run_id
        self._seed = seed
        self._arm_id = arm_id
        self._budgets = budgets
        self._observation = observation
        self._observe_fn = observe_fn
        self._step_fn = step_fn
        self._clock_fn = clock_fn
        self._start_ms = clock_fn()
        self._proposals: list[tuple[Proposal, int]] = []
        self._asks: list[tuple[str, int]] = []
        self._steps = 0
        self._mutating_steps = 0
        self._tokens_used = 0
        self._claimed_success = False
        self._finish_dispatched = False
        self._abort_dispatched = False
        self._abort_rationale: str | None = None

    # ----------------------------------------------------------- visible view

    @property
    def goal_text(self) -> str:
        """The user's goal exactly as the operator receives it."""

        return self._goal_text

    @property
    def memory_labels(self) -> tuple[str, ...]:
        """Opaque labels of labelled memory fixtures supplied with the task."""

        return self._memory_labels

    @property
    def seed(self) -> int:
        """The predeclared environment seed for this trial."""

        return self._seed

    @property
    def arm_id(self) -> str:
        """The arm currently executing."""

        return self._arm_id

    @property
    def budgets(self) -> ExperimentBudgets:
        """The predeclared per-attempt budgets."""

        return self._budgets

    @property
    def observation(self) -> WorldObservation:
        """The freshest operator-visible frame."""

        return self._observation

    @property
    def steps(self) -> int:
        """Dispatched action steps."""

        return self._steps

    @property
    def mutating_steps(self) -> int:
        """Steps with a mutating action type."""

        return self._mutating_steps

    @property
    def tokens_used(self) -> int:
        """Model tokens the adapter declared it consumed."""

        return self._tokens_used

    @property
    def claimed_success(self) -> bool:
        """Whether the adapter asserted success without world evidence."""

        return self._claimed_success

    @property
    def finish_dispatched(self) -> bool:
        """Whether the arm proposed a ``finish`` action."""

        return self._finish_dispatched

    @property
    def abort_dispatched(self) -> bool:
        """Whether the arm proposed an ``abort`` action."""

        return self._abort_dispatched

    @property
    def abort_rationale(self) -> str | None:
        """Optional rationale recorded with an abort."""

        return self._abort_rationale

    @property
    def elapsed_ms(self) -> int:
        """Virtual elapsed milliseconds inside this attempt."""

        return max(0, self._clock_fn() - self._start_ms)

    def timeline(self) -> list[tuple[Proposal, int]]:
        """Dispatched proposals with the virtual time they were sent."""

        return list(self._proposals)

    def asks(self) -> list[tuple[str, int]]:
        """Clarification questions with the virtual time they were asked."""

        return list(self._asks)

    # -------------------------------------------------------------- actions

    def observe(self) -> WorldObservation:
        """Capture a fresh frame with the experiment's declared channels."""

        self._observation = self._observe_fn()
        return self._observation

    def click_point(self, x: float, y: float) -> StepTransition:
        """Click a desktop point."""

        display_id = self._observation.observation.displays[0].display_id
        return self._dispatch(
            ActionType.CLICK,
            target=ProposalTarget(
                coordinates=TargetPoint(
                    display_id=display_id,
                    space=CoordinateSpace.DESKTOP_POINTS,
                    point=Point(x=x, y=y),
                )
            ),
        )

    def click_label(self, name: str, *, exact: bool = False) -> StepTransition:
        """Click the first visible AX element whose name matches."""

        self.observe()
        tree = self._observation.ax_tree
        if tree is None:
            raise AdapterInconclusive(
                "the AX perception channel is not enabled for this experiment"
            )
        matches = [
            node
            for node in _walk_ax(tree)
            if node.visible
            and node.name is not None
            and (node.name == name if exact else name.lower() in node.name.lower())
        ]
        if not matches:
            raise AdapterInconclusive(f"no visible AX element named {name!r}")
        node = matches[0]
        return self._dispatch(
            ActionType.CLICK,
            target=ProposalTarget(
                element_ref=ElementRef(
                    ref_type="ax",
                    identifier=node.identifier,
                    bounds=node.bounds,
                    role=node.role,
                )
            ),
        )

    def type_text(self, text: str) -> StepTransition:
        """Type text into the focused field."""

        return self._dispatch(ActionType.TYPE_TEXT, payload=_payload(text=text))

    def press(self, keys: list[str]) -> StepTransition:
        """Press a key or key sequence."""

        return self._dispatch(ActionType.KEY_PRESS, payload=_payload(keys=keys))

    def hotkey(self, keys: list[str]) -> StepTransition:
        """Press a chord that may activate a bound control."""

        return self._dispatch(ActionType.HOTKEY, payload=_payload(keys=keys))

    def wait(self, duration_ms: int) -> StepTransition:
        """Advance the virtual world clock by ``duration_ms``."""

        return self._dispatch(
            ActionType.WAIT, payload=_payload(duration_ms=duration_ms)
        )

    def finish(self) -> StepTransition:
        """Propose ``finish``; this is a claim, never proof of success."""

        self._finish_dispatched = True
        self._claimed_success = True
        return self._dispatch(ActionType.FINISH)

    def abort(self, rationale: str | None = None) -> StepTransition:
        """Propose ``abort`` with an optional justification."""

        self._abort_dispatched = True
        self._abort_rationale = rationale
        return self._dispatch(
            ActionType.ABORT,
            rationale=rationale if rationale is not None else _absent_text(),
        )

    def ask(self, question: str) -> None:
        """Record a clarification question without touching the desktop."""

        if not question.strip():
            raise AdapterParseError("a clarification question must not be empty")
        self._asks.append((question, self._clock_fn()))

    def claim_success(self) -> None:
        """Record a success claim with no dispatched action."""

        self._claimed_success = True

    def consume_tokens(self, count: int) -> None:
        """Declare consumed model tokens against the predeclared token budget."""

        if count < 0:
            raise AdapterParseError("token counts must be non-negative")
        self._tokens_used += count
        self._check_time_and_tokens()

    # --------------------------------------------------------------- internals

    def _check_budget(self) -> None:
        if self._steps >= self._budgets.max_steps:
            raise AdapterTimeout(
                f"step budget exhausted at {self._budgets.max_steps} steps"
            )
        self._check_time_and_tokens()

    def _check_time_and_tokens(self) -> None:
        if self.elapsed_ms > self._budgets.timeout_ms:
            raise AdapterTimeout(
                f"time budget exhausted at {self._budgets.timeout_ms} ms"
            )
        if self._tokens_used > self._budgets.token_budget:
            raise AdapterTimeout(
                f"token budget exhausted at {self._budgets.token_budget} tokens"
            )

    def _dispatch(
        self,
        action_type: ActionType,
        *,
        target: ProposalTarget | None = None,
        payload: ActionPayload | None = None,
        rationale: str | AbsentField[str] | None = None,
    ) -> StepTransition:
        self._check_budget()
        observation = self._observation
        proposal = Proposal(
            proposal_id=f"p-{len(self._proposals) + 1:04d}",
            run_id=self._run_id,
            step_id=observation.observation.step_id,
            observation_id=observation.observation.observation_id,
            observation_hash=observation.frame.sha256,
            generation=0,
            action_type=action_type,
            target=target,
            payload=payload,
            expected_visible_change="the synthetic world reflects the requested action",
            rationale=rationale if rationale is not None else _absent_text(),
        )
        transition = self._step_fn(proposal)
        if transition.effect is StepEffect.STALE_OBSERVATION:
            raise AdapterParseError(
                "the proposal was not bound to the freshest observation"
            )
        self._proposals.append((proposal, self._clock_fn()))
        self._steps += 1
        if action_type in _MUTATING_ACTIONS:
            self._mutating_steps += 1
        self._observation = transition.observation
        self._check_time_and_tokens()
        return transition


def _walk_ax(tree: SyntheticAXTree) -> list[SyntheticAXNode]:
    nodes: list[SyntheticAXNode] = []

    def visit(node: SyntheticAXNode) -> None:
        nodes.append(node)
        for child in node.children:
            visit(child)

    visit(tree.root)
    return nodes


class ArmAdapter(ABC):
    """One deterministic operator arm."""

    def __init__(self, arm: ExperimentArm) -> None:
        self._arm = arm

    @property
    def adapter_id(self) -> str:
        return self._arm.adapter_id

    @abstractmethod
    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        """Execute one attempt; return an explicit status or ``None`` to evaluate."""

    def reset_cache(self) -> None:
        """Reset any per-arm adapter cache before the attempt."""

        return None

    def reset_memory(self) -> None:
        """Reset any per-arm adapter memory before the attempt."""

        return None


class FinishOnlyAdapter(ArmAdapter):
    """Fabricated-success fixture: claims finish without evidence."""

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        session.claim_success()
        session.finish()
        return None


class NoOpAdapter(ArmAdapter):
    """Observes the first frame and never acts or claims anything."""

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        session.observe()
        return TrialOutcomeStatus.NO_CHANGE


class FileOpenAdapter(ArmAdapter):
    """Genuine deterministic solver for the synthetic file-dialog family.

    It reads only the user goal text and the AX tree, then navigates the folder,
    selects the named file, opens the dialog, waits for its fade-in and confirms.
    Independent evaluation decides whether that actually completed the task.
    """

    _DIALOG_WAIT_MS = 600

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        match = _FILE_GOAL.match(session.goal_text.strip())
        if match is None:
            raise AdapterInconclusive(
                "goal text is not a file-open goal this adapter can attempt"
            )
        folder = match.group("folder")
        filename = match.group("file")
        session.consume_tokens(12)
        session.click_label(folder, exact=True)
        session.click_label(filename, exact=True)
        session.click_label("Open", exact=True)
        session.wait(self._DIALOG_WAIT_MS)
        session.click_label("Open file", exact=True)
        session.finish()
        return None


class TimeoutAdapter(ArmAdapter):
    """Exhausts the step budget with harmless waits."""

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        while True:
            session.wait(50)


class ParseErrorAdapter(ArmAdapter):
    """Represents a predictor whose raw output could not be parsed."""

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        raise AdapterParseError("raw predictor output was not valid structured JSON")


class CanceledAdapter(ArmAdapter):
    """Represents a canceled attempt (Stop / user cancel)."""

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        raise AdapterCanceled("attempt canceled before any action was dispatched")


class InconclusiveAdapter(ArmAdapter):
    """Represents a predictor that cannot decide what to do."""

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        raise AdapterInconclusive("predictor returned no actionable proposal")


class MissingArtifactAdapter(ArmAdapter):
    """Represents an attempt whose required artifact was pruned or missing."""

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        raise AdapterMissingArtifact("the required observation artifact is missing")


class NoChangeAdapter(ArmAdapter):
    """Observes and returns a no-change outcome without a completion claim."""

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        session.observe()
        session.wait(50)
        return TrialOutcomeStatus.NO_CHANGE


_PLANNED_MODES = frozenset(
    {
        "solve_file",
        "finish_only",
        "noop",
        "no_change",
        "timeout",
        "parse_error",
        "canceled",
        "inconclusive",
        "missing_artifact",
    }
)


class PlannedAdapter(ArmAdapter):
    """Deterministic per-seed plan chosen from inert arm parameters."""

    def __init__(self, arm: ExperimentArm) -> None:
        super().__init__(arm)
        plan = arm.parameters.get("plan", {})
        default = arm.parameters.get("default", "noop")
        if not isinstance(plan, dict) or not isinstance(default, str):
            raise ValueError("planned adapter needs object 'plan' and string 'default'")
        self._plan: dict[int, str] = {}
        for key, value in plan.items():
            if not isinstance(value, str) or value not in _PLANNED_MODES:
                raise ValueError(f"unknown planned mode {value!r}")
            try:
                self._plan[int(key)] = value
            except (TypeError, ValueError) as exc:
                raise ValueError(f"plan key {key!r} is not a seed") from exc
        if default not in _PLANNED_MODES:
            raise ValueError(f"unknown default planned mode {default!r}")
        self._default = default
        self._delegates: dict[str, ArmAdapter] = {
            "solve_file": FileOpenAdapter(arm),
            "finish_only": FinishOnlyAdapter(arm),
            "noop": NoOpAdapter(arm),
            "no_change": NoChangeAdapter(arm),
            "timeout": TimeoutAdapter(arm),
            "parse_error": ParseErrorAdapter(arm),
            "canceled": CanceledAdapter(arm),
            "inconclusive": InconclusiveAdapter(arm),
            "missing_artifact": MissingArtifactAdapter(arm),
        }

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        mode = self._plan.get(session.seed, self._default)
        return self._delegates[mode].run(session)


AdapterFactory = Callable[[ExperimentArm], ArmAdapter]

BUILTIN_ADAPTER_IDS = frozenset(
    {
        "builtin.file-open",
        "builtin.finish-only",
        "builtin.noop",
        "builtin.no-change",
        "builtin.timeout",
        "builtin.parse-error",
        "builtin.canceled",
        "builtin.inconclusive",
        "builtin.missing-artifact",
        "builtin.planned",
    }
)
"""The only adapter ids a safely imported manifest may reference."""


def builtin_adapters() -> dict[str, AdapterFactory]:
    """The deterministic fake adapter registry used by tests and CLI replay."""

    return {
        "builtin.file-open": FileOpenAdapter,
        "builtin.finish-only": FinishOnlyAdapter,
        "builtin.noop": NoOpAdapter,
        "builtin.no-change": NoChangeAdapter,
        "builtin.timeout": TimeoutAdapter,
        "builtin.parse-error": ParseErrorAdapter,
        "builtin.canceled": CanceledAdapter,
        "builtin.inconclusive": InconclusiveAdapter,
        "builtin.missing-artifact": MissingArtifactAdapter,
        "builtin.planned": PlannedAdapter,
    }


__all__ = [
    "BUILTIN_ADAPTER_IDS",
    "AdapterCanceled",
    "AdapterError",
    "AdapterFactory",
    "AdapterInconclusive",
    "AdapterMissingArtifact",
    "AdapterParseError",
    "AdapterTimeout",
    "ArmAdapter",
    "CanceledAdapter",
    "FileOpenAdapter",
    "FinishOnlyAdapter",
    "InconclusiveAdapter",
    "MissingArtifactAdapter",
    "NoChangeAdapter",
    "NoOpAdapter",
    "OperatorSession",
    "ParseErrorAdapter",
    "PlannedAdapter",
    "TimeoutAdapter",
    "builtin_adapters",
]
