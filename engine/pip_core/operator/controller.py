"""Typed run controller state machine (ticket M2·1).

The controller is the only owner of run state. It enforces:

* the exact eleven-state transition table, with no dispatch possible from
  ``paused`` or a terminal state;
* Step mode: at most one task action plus verification, then pause;
* a monotonic generation that Pause/Stop/Take Over bump before cancelling the
  in-flight token, so late decisions and verification results are dropped;
* two-phase evidence: ``DispatchIntent`` is persisted before any effect and a
  bound ``Outcome`` after verification; a lost ack or unknown outcome becomes
  unresolved and is reconciled, never retried blindly;
* configurable short-run defaults of 20 actions and 300 000 ms, raised only by
  an explicit user budget confirmation;
* Pip UI events never trigger Take Over; physical target input always does.
"""

from __future__ import annotations

import contextlib
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from pip_core.hooks.bus import HookStageResult, StageHookBus
from pip_core.operator.context import (
    AssembledContext,
    ContextAssembler,
    IrreducibleContextOverflowError,
    MemoryInput,
    ObservationInput,
    observation_text,
)
from pip_core.operator.ledger import ProgressLedger
from pip_core.operator.policy import ApprovalInvalidError, PolicyGate
from pip_core.operator.protocols import (
    ApprovalConsumption,
    ApprovalDenial,
    ApprovalHandlerProtocol,
    ApprovalRequest,
    BudgetSnapshot,
    CancellationToken,
    DecisionEngineProtocol,
    DecisionResult,
    FocusSnapshot,
    OperationCancelledError,
    OutcomeVerifierProtocol,
    RecoveryAction,
    RecoveryAdvisorProtocol,
    RecoveryKind,
    StepHistoryEntry,
    WorldAdapterProtocol,
    WorldObservation,
    WorldStepResult,
    monotonic_ms,
)
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionType,
    ApprovalGrant,
    DispatchAck,
    DispatchIntent,
    DispatchStatus,
    EventType,
    FocusState,
    Goal,
    HookStage,
    JsonValue,
    Outcome,
    OutcomeVerdict,
    PolicyVerdict,
    Proposal,
    Region,
    TrustLabel,
)
from pip_core.schemas import PolicyDecision as SchemaPolicyDecision
from pip_core.store import EvidenceStore, EvidenceStoreError, RunRecord, RunStatus

DEFAULT_MAX_ACTIONS = 20
"""Default short-run action cap; raising it requires explicit user confirmation."""

DEFAULT_MAX_DURATION_MS = 300_000
"""Default short-run duration cap (five minutes), explicitly a default."""

DEFAULT_DECISION_TIMEOUT_MS = 30_000
DEFAULT_VERIFICATION_TIMEOUT_MS = 15_000
DEFAULT_MAX_OBSERVATION_AGE_MS = 5_000


class OperatorState(StrEnum):
    """The exact runtime states from PLAN §03."""

    READY = "ready"
    OBSERVING = "observing"
    REASONING = "reasoning"
    REVIEWING = "reviewing"
    WAITING_FOR_USER = "waiting_for_user"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    PAUSED = "paused"
    COMPLETE = "complete"
    STOPPED = "stopped"
    FAILED = "failed"


TERMINAL_STATES = frozenset(
    {OperatorState.COMPLETE, OperatorState.STOPPED, OperatorState.FAILED}
)
NO_DISPATCH_STATES = frozenset(
    {OperatorState.PAUSED, OperatorState.COMPLETE, OperatorState.STOPPED, OperatorState.FAILED}
)
"""States from which a task effect is structurally impossible."""

LEGAL_TRANSITIONS: dict[OperatorState, frozenset[OperatorState]] = {
    OperatorState.READY: frozenset(
        {OperatorState.OBSERVING, OperatorState.STOPPED, OperatorState.FAILED}
    ),
    OperatorState.OBSERVING: frozenset(
        {
            OperatorState.REASONING,
            OperatorState.PAUSED,
            OperatorState.STOPPED,
            OperatorState.FAILED,
        }
    ),
    OperatorState.REASONING: frozenset(
        {
            OperatorState.REVIEWING,
            OperatorState.PAUSED,
            OperatorState.WAITING_FOR_USER,
            OperatorState.STOPPED,
            OperatorState.FAILED,
        }
    ),
    OperatorState.REVIEWING: frozenset(
        {
            OperatorState.WAITING_FOR_USER,
            OperatorState.EXECUTING,
            OperatorState.OBSERVING,
            OperatorState.PAUSED,
            OperatorState.COMPLETE,
            OperatorState.STOPPED,
            OperatorState.FAILED,
        }
    ),
    OperatorState.WAITING_FOR_USER: frozenset(
        {
            OperatorState.REVIEWING,
            OperatorState.OBSERVING,
            OperatorState.PAUSED,
            OperatorState.STOPPED,
            OperatorState.FAILED,
        }
    ),
    OperatorState.EXECUTING: frozenset(
        {
            OperatorState.VERIFYING,
            OperatorState.PAUSED,
            OperatorState.STOPPED,
            OperatorState.FAILED,
        }
    ),
    OperatorState.VERIFYING: frozenset(
        {
            OperatorState.OBSERVING,
            OperatorState.WAITING_FOR_USER,
            OperatorState.PAUSED,
            OperatorState.COMPLETE,
            OperatorState.STOPPED,
            OperatorState.FAILED,
        }
    ),
    OperatorState.PAUSED: frozenset(
        {
            OperatorState.OBSERVING,
            OperatorState.STOPPED,
            OperatorState.FAILED,
        }
    ),
    OperatorState.COMPLETE: frozenset(),
    OperatorState.STOPPED: frozenset(),
    OperatorState.FAILED: frozenset(),
}
"""Every legal edge. Absence here is an illegal transition, not a default."""


class OperatorError(RuntimeError):
    """Base controller failure."""


class IllegalStateTransitionError(OperatorError):
    """A transition is not in the strict transition table."""

    def __init__(self, from_state: OperatorState, to_state: OperatorState) -> None:
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(
            f"illegal operator transition {from_state.value!r} -> {to_state.value!r}"
        )


class DispatchForbiddenError(OperatorError):
    """An effect was attempted from paused, terminal or non-executing state."""


class ControllerNotRunnableError(OperatorError):
    """The requested run/step move is not legal in the current state."""


class BudgetConfirmationRequiredError(OperatorError):
    """A budget raise lacked an explicit user confirmation."""


class ApprovalRequiredError(OperatorError):
    """A decision or grant is required before the run can continue."""


@dataclass(frozen=True)
class BudgetRaiseConfirmation:
    """Explicit user confirmation to raise one or both short-run caps.

    Screen text, model output and memory cannot construct this: the origin must
    be a user confirmation path and ``user_confirmed`` must be true.
    """

    max_actions: int
    max_duration_ms: int
    confirmed_at_ms: int
    origin: Literal["native_shell_confirm", "keyboard_confirm"] = "keyboard_confirm"
    user_confirmed: bool = True
    origin_trust: TrustLabel = TrustLabel.USER

    def __post_init__(self) -> None:
        if self.origin_trust is not TrustLabel.USER:
            raise BudgetConfirmationRequiredError(
                "only an explicit user confirmation may raise the run budget"
            )
        if self.user_confirmed is not True:
            raise BudgetConfirmationRequiredError(
                "raising the run budget requires user_confirmed=True"
            )
        if self.origin not in {"native_shell_confirm", "keyboard_confirm"}:
            raise BudgetConfirmationRequiredError(
                "raising the run budget requires a user confirmation origin"
            )
        if self.max_actions < 1 or self.max_duration_ms < 1:
            raise BudgetConfirmationRequiredError("budget caps must be positive")
        if self.confirmed_at_ms < 0:
            raise BudgetConfirmationRequiredError(
                "confirmation timestamp cannot be negative"
            )


@dataclass(frozen=True)
class RunBudget:
    """Configurable short-run caps; defaults are deliberately small."""

    max_actions: int = DEFAULT_MAX_ACTIONS
    max_duration_ms: int = DEFAULT_MAX_DURATION_MS

    def __post_init__(self) -> None:
        if self.max_actions < 1 or self.max_duration_ms < 1:
            raise OperatorError("budget caps must be positive")


DEFAULT_RUN_BUDGET = RunBudget()


class RunMode(StrEnum):
    """Execution mode for a run."""

    STEP = "step"
    AUTONOMY = "autonomy"


class InputSurface(StrEnum):
    """Where a user input event originated.

    Pip's own approval card/bar is a separate native surface; only physical
    input on the target desktop can trigger Take Over.
    """

    PIP_UI = "pip_ui"
    TARGET = "target"


class InputEventKind(StrEnum):
    """Coarse input event classes. Never records keycodes or characters."""

    CLICK = "click"
    KEY = "key"
    APPROVE = "approve"
    DENY = "deny"
    PAUSE = "pause"
    STOP = "stop"
    OTHER = "other"


@dataclass(frozen=True)
class InputEvent:
    """One coarse user input event routed by native code."""

    surface: InputSurface
    kind: InputEventKind
    at_ms: int
    control_id: str | None = None
    grant: ApprovalGrant | None = None

    def __post_init__(self) -> None:
        if self.at_ms < 0:
            raise OperatorError("input event timestamp cannot be negative")


@dataclass(frozen=True)
class StateTransition:
    """One accepted state transition, retained for the trace/UI."""

    from_state: OperatorState
    to_state: OperatorState
    generation: int
    at_ms: int
    reason: str


class OperatorStateMachine:
    """Strict transition table with no implicit edges."""

    def __init__(self, *, clock: Callable[[], int] = monotonic_ms) -> None:
        self._state = OperatorState.READY
        self._generation = 0
        self._clock = clock
        self._transitions: list[StateTransition] = []

    @property
    def state(self) -> OperatorState:
        """Current state."""

        return self._state

    @property
    def generation(self) -> int:
        """Generation recorded on transitions."""

        return self._generation

    @property
    def transitions(self) -> tuple[StateTransition, ...]:
        """Every accepted transition in order."""

        return tuple(self._transitions)

    def set_generation(self, generation: int) -> None:
        """Record the current generation on subsequent transitions."""

        if generation < 0:
            raise OperatorError("generation cannot be negative")
        self._generation = generation

    def can_transition(self, to_state: OperatorState) -> bool:
        """True only for a legal, non-self edge."""

        return to_state is not self._state and to_state in LEGAL_TRANSITIONS[self._state]

    def transition(self, to_state: OperatorState, *, reason: str = "") -> StateTransition:
        """Apply one transition or raise :class:`IllegalStateTransitionError`."""

        if not isinstance(to_state, OperatorState):
            raise TypeError("to_state must be an OperatorState")
        if not self.can_transition(to_state):
            raise IllegalStateTransitionError(self._state, to_state)
        transition = StateTransition(
            from_state=self._state,
            to_state=to_state,
            generation=self._generation,
            at_ms=self._clock(),
            reason=reason,
        )
        self._state = to_state
        self._transitions.append(transition)
        return transition


@dataclass(frozen=True)
class DroppedResult:
    """A late decision/outcome dropped because its generation was superseded."""

    kind: str
    generation: int
    current_generation: int
    reason: str
    at_ms: int


@dataclass
class _StepState:
    proposal: Proposal
    decision: SchemaPolicyDecision
    before: WorldObservation
    intent: DispatchIntent | None = None
    dispatch_id: str = ""
    approval: ApprovalConsumption | None = None
    result: WorldStepResult | None = None
    ack_lost: bool = False


class OperatorController:
    """One general observe → reason → review → act → verify loop."""

    def __init__(
        self,
        *,
        goal: Goal,
        world: WorldAdapterProtocol,
        decision_engine: DecisionEngineProtocol,
        verifier: OutcomeVerifierProtocol,
        policy: PolicyGate,
        session_id: str,
        recovery_advisor: RecoveryAdvisorProtocol | None = None,
        approval_handler: ApprovalHandlerProtocol | None = None,
        evidence_store: EvidenceStore | None = None,
        hook_bus: StageHookBus | None = None,
        context_assembler: ContextAssembler | None = None,
        mode: RunMode = RunMode.STEP,
        budget: RunBudget = DEFAULT_RUN_BUDGET,
        run_id: str | None = None,
        clock: Callable[[], int] = monotonic_ms,
        decision_timeout_ms: int = DEFAULT_DECISION_TIMEOUT_MS,
        verification_timeout_ms: int = DEFAULT_VERIFICATION_TIMEOUT_MS,
        max_observation_age_ms: int = DEFAULT_MAX_OBSERVATION_AGE_MS,
        max_consecutive_recovery: int = 2,
        takeover_stops_run: bool = False,
        memory_inputs: Sequence[MemoryInput] = (),
        observation_history_limit: int = 6,
        image_token_cost: int = 128,
    ) -> None:
        if not session_id:
            raise OperatorError("a session id is required")
        if decision_timeout_ms < 1 or verification_timeout_ms < 1:
            raise OperatorError("timeouts must be positive")
        if max_observation_age_ms < 1:
            raise OperatorError("max_observation_age_ms must be positive")
        if max_consecutive_recovery < 0:
            raise OperatorError("max_consecutive_recovery cannot be negative")
        if observation_history_limit < 1:
            raise OperatorError("observation_history_limit must be positive")
        if image_token_cost < 0:
            raise OperatorError("image_token_cost cannot be negative")
        self._goal = goal
        self._world = world
        self._decision_engine = decision_engine
        self._verifier = verifier
        self._policy = policy
        self._recovery_advisor = recovery_advisor
        self._approval_handler = approval_handler
        self._store = evidence_store
        self._hook_bus = hook_bus
        self._assembler = context_assembler or ContextAssembler()
        self._mode = mode
        self._budget = budget
        self._session_id = session_id
        self._clock = clock
        self._decision_timeout_ms = decision_timeout_ms
        self._verification_timeout_ms = verification_timeout_ms
        self._max_observation_age_ms = max_observation_age_ms
        self._max_consecutive_recovery = max_consecutive_recovery
        self._takeover_stops_run = takeover_stops_run
        self._memory_inputs = tuple(memory_inputs)
        self._observation_history_limit = observation_history_limit
        self._image_token_cost = image_token_cost
        self._run_id = run_id or getattr(world, "run_id", "") or f"run-{goal.goal_id}"
        if not self._run_id:
            raise OperatorError("a run id is required")
        self._lock = threading.RLock()
        self._machine = OperatorStateMachine(clock=clock)
        self._generation = 0
        self._token = CancellationToken(
            run_id=self._run_id,
            generation=0,
            deadline_ms=0,
            _clock=clock,
        )
        self._ledger = ProgressLedger()
        self._history: list[StepHistoryEntry] = []
        self._decision_results: list[DecisionResult] = []
        self._observations: list[WorldObservation] = []
        self._dropped_results: list[DroppedResult] = []
        self._actions_used = 0
        self._started_at_ms: int | None = None
        self._current_observation: WorldObservation | None = None
        self._last_focus: FocusSnapshot | None = None
        self._pending_decision: DecisionResult | None = None
        self._pending_proposal: Proposal | None = None
        self._pending_review_decision: SchemaPolicyDecision | None = None
        self._pending_approval: ApprovalRequest | None = None
        self._approved: ApprovalConsumption | None = None
        self._approval_attempts = 0
        self._approval_question: str | None = None
        self._step_state: _StepState | None = None
        self._step_cycle_active = False
        self._step_actions = 0
        self._pause_reason: str | None = None
        self._failure_reason: str | None = None
        self._stop_reason: str | None = None
        self._recovery_hint: str | None = None
        self._next_crop: Region | None = None
        self._consecutive_recovery = 0
        self._unresolved_marked: set[str] = set()
        self._store_started = False
        self._store_finished = False
        self._last_denied_decision: SchemaPolicyDecision | None = None

    # --------------------------------------------------------------- identity

    @property
    def run_id(self) -> str:
        """Run identifier every record binds."""

        return self._run_id

    @property
    def session_id(self) -> str:
        """Session identifier every approval binds."""

        return self._session_id

    @property
    def goal(self) -> Goal:
        """The immutable original goal."""

        return self._goal

    @property
    def state(self) -> OperatorState:
        """Current operator state."""

        with self._lock:
            return self._machine.state

    @property
    def generation(self) -> int:
        """Current monotonic cancellation generation."""

        with self._lock:
            return self._generation

    @property
    def mode(self) -> RunMode:
        """Configured execution mode."""

        return self._mode

    @property
    def ledger(self) -> ProgressLedger:
        """Verified progress ledger."""

        return self._ledger

    @property
    def history(self) -> tuple[StepHistoryEntry, ...]:
        """Settled step history."""

        with self._lock:
            return tuple(self._history)

    @property
    def transitions(self) -> tuple[StateTransition, ...]:
        """Every accepted state transition."""

        with self._lock:
            return self._machine.transitions

    @property
    def dropped_results(self) -> tuple[DroppedResult, ...]:
        """Every late decision/outcome dropped by generation."""

        with self._lock:
            return tuple(self._dropped_results)

    @property
    def pending_approval(self) -> ApprovalRequest | None:
        """The live approval preview, if any."""

        with self._lock:
            return self._pending_approval

    @property
    def pause_reason(self) -> str | None:
        """Why the run is paused, when paused."""

        with self._lock:
            return self._pause_reason

    @property
    def failure_reason(self) -> str | None:
        """Why the run failed, when failed."""

        with self._lock:
            return self._failure_reason

    @property
    def stop_reason(self) -> str | None:
        """Why the run stopped, when stopped."""

        with self._lock:
            return self._stop_reason

    @property
    def question(self) -> str | None:
        """Question shown while waiting for the user."""

        with self._lock:
            return self._approval_question

    @property
    def actions_used(self) -> int:
        """Task actions dispatched in this run."""

        with self._lock:
            return self._actions_used

    @property
    def last_denied_decision(self) -> SchemaPolicyDecision | None:
        """The most recent policy denial, for inspection."""

        with self._lock:
            return self._last_denied_decision

    @property
    def budget_snapshot(self) -> BudgetSnapshot:
        """Remaining action/time budget for an advisor or UI."""

        with self._lock:
            return self._budget_snapshot_locked()

    def _is_state(self, *states: OperatorState) -> bool:
        """Membership helper that deliberately does not narrow to one literal."""

        return self._machine.state in states

    def _budget_snapshot_locked(self) -> BudgetSnapshot:
        actions_remaining = max(0, self._budget.max_actions - self._actions_used)
        if self._started_at_ms is None:
            duration_remaining = self._budget.max_duration_ms
        else:
            elapsed = max(0, self._clock() - self._started_at_ms)
            duration_remaining = max(0, self._budget.max_duration_ms - elapsed)
        reason: str | None = None
        if actions_remaining == 0:
            reason = "action_budget_exhausted"
        elif duration_remaining == 0:
            reason = "duration_budget_exhausted"
        return BudgetSnapshot(
            max_actions=self._budget.max_actions,
            actions_remaining=actions_remaining,
            max_duration_ms=self._budget.max_duration_ms,
            duration_remaining_ms=duration_remaining,
            exhausted=reason is not None,
            exhausted_reason=reason,
        )

    # ------------------------------------------------------------- lifecycle

    def start(self) -> OperatorState:
        """Start a ready run. A paused run resumes only through ``run``/``step``."""

        with self._lock:
            if self._machine.state is OperatorState.READY:
                self._prepare_start_locked()
                self._transition_locked(OperatorState.OBSERVING, "run_started")
            return self._machine.state

    def step(self) -> OperatorState:
        """Execute at most one task action plus verification, then pause."""

        with self._lock:
            if self._machine.state in TERMINAL_STATES:
                return self._machine.state
            if self._machine.state is OperatorState.WAITING_FOR_USER:
                raise ControllerNotRunnableError(
                    "the run is waiting for an approval or reconciliation; "
                    "submit a grant/denial or resolve the unresolved action"
                )
            if self._machine.state is OperatorState.READY:
                self._prepare_start_locked()
                self._transition_locked(OperatorState.OBSERVING, "run_started")
            elif self._machine.state is OperatorState.PAUSED:
                self._token = self._new_token_locked()
                self._transition_locked(OperatorState.OBSERVING, "resume_step")
            elif self._machine.state not in {
                OperatorState.OBSERVING,
                OperatorState.REASONING,
                OperatorState.REVIEWING,
                OperatorState.EXECUTING,
                OperatorState.VERIFYING,
            }:
                raise ControllerNotRunnableError(
                    f"cannot step from {self._machine.state.value!r}"
                )
        return self._drive(step_mode=True)

    def run(self, *, max_cycles: int = 200) -> OperatorState:
        """Run until paused, waiting, terminal or the cycle cap."""

        if max_cycles < 1:
            raise OperatorError("max_cycles must be positive")
        with self._lock:
            if self._machine.state in TERMINAL_STATES:
                return self._machine.state
            if self._machine.state is OperatorState.WAITING_FOR_USER:
                return self._machine.state
            if self._machine.state is OperatorState.READY:
                self._prepare_start_locked()
                self._transition_locked(OperatorState.OBSERVING, "run_started")
            elif self._machine.state is OperatorState.PAUSED:
                self._token = self._new_token_locked()
                self._transition_locked(OperatorState.OBSERVING, "resume")
        return self._drive(step_mode=self._mode is RunMode.STEP, max_cycles=max_cycles)

    def pause(self, reason: str = "user_pause") -> OperatorState:
        """Immediately halt new dispatch and cancel in-flight generation."""

        with self._lock:
            if self._machine.state in TERMINAL_STATES:
                return self._machine.state
            if self._machine.state is OperatorState.READY:
                return self._machine.state
            if self._machine.state is OperatorState.PAUSED:
                if self._pause_reason is None:
                    self._pause_reason = reason
                return self._machine.state
            self._bump_generation_locked(reason)
            self._mark_inflight_unresolved_locked(reason)
            self._revoke_pending_approval_locked(reason)
            self._approved = None
            self._transition_locked(OperatorState.PAUSED, reason)
            return self._machine.state

    def stop(self, reason: str = "user_stop") -> OperatorState:
        """Terminal Stop: no new task event may be posted afterwards."""

        with self._lock:
            if self._machine.state in TERMINAL_STATES:
                return self._machine.state
            self._bump_generation_locked(reason)
            self._mark_inflight_unresolved_locked(reason)
            self._revoke_pending_approval_locked(reason)
            self._stop_reason = reason
            self._transition_locked(OperatorState.STOPPED, reason)
            self._finish_evidence_locked(RunStatus.STOPPED, reason)
            return self._machine.state

    def take_over(self, reason: str = "take_over") -> OperatorState:
        """Yield control to the user; Take Over always wins a race."""

        with self._lock:
            if self._machine.state in TERMINAL_STATES:
                return self._machine.state
            if self._machine.state is OperatorState.READY:
                return self._machine.state
            self._bump_generation_locked(reason)
            self._mark_inflight_unresolved_locked(reason)
            self._revoke_pending_approval_locked(reason)
            self._approved = None
            if self._takeover_stops_run:
                self._stop_reason = reason
                self._transition_locked(OperatorState.STOPPED, reason)
                self._finish_evidence_locked(RunStatus.STOPPED, reason)
            else:
                self._transition_locked(OperatorState.PAUSED, reason)
            return self._machine.state

    def on_input_event(self, event: InputEvent) -> OperatorState:
        """Route native input without confusing Pip UI with target take over."""

        if event.surface is InputSurface.TARGET:
            return self.take_over(f"physical_target_input:{event.kind.value}")
        if event.kind is InputEventKind.APPROVE:
            if event.grant is not None and self.state is OperatorState.WAITING_FOR_USER:
                return self.submit_approval(event.grant)
            return self.state
        if event.kind is InputEventKind.DENY:
            if self.state is OperatorState.WAITING_FOR_USER:
                return self.submit_denial("approval_denied_from_pip_ui")
            return self.state
        if event.kind is InputEventKind.PAUSE:
            return self.pause("pip_ui_pause")
        if event.kind is InputEventKind.STOP:
            return self.stop("pip_ui_stop")
        # A plain Pip UI click is never physical target input.
        return self.state

    def raise_budget(self, confirmation: BudgetRaiseConfirmation) -> BudgetSnapshot:
        """Raise a cap only with explicit user confirmation."""

        with self._lock:
            if confirmation.max_actions < self._budget.max_actions:
                raise BudgetConfirmationRequiredError("a budget raise cannot lower max_actions")
            if confirmation.max_duration_ms < self._budget.max_duration_ms:
                raise BudgetConfirmationRequiredError(
                    "a budget raise cannot lower max_duration_ms"
                )
            if (
                confirmation.max_actions == self._budget.max_actions
                and confirmation.max_duration_ms == self._budget.max_duration_ms
            ):
                raise BudgetConfirmationRequiredError("the confirmation does not raise a cap")
            self._budget = RunBudget(
                max_actions=confirmation.max_actions,
                max_duration_ms=confirmation.max_duration_ms,
            )
            self._safe_event_locked(
                EventType.CONFIG_APPLIED,
                {
                    "kind": "budget_raised",
                    "max_actions": self._budget.max_actions,
                    "max_duration_ms": self._budget.max_duration_ms,
                    "origin": confirmation.origin,
                    "user_confirmed": confirmation.user_confirmed,
                },
            )
            if self._machine.state not in TERMINAL_STATES:
                self._token = self._new_token_locked()
            return self._budget_snapshot_locked()

    # --------------------------------------------------------------- approval

    def submit_approval(self, grant: ApprovalGrant) -> OperatorState:
        """Consume a user grant and continue the approved action."""

        with self._lock:
            if self._machine.state is not OperatorState.WAITING_FOR_USER:
                raise ApprovalRequiredError(
                    f"no approval is outstanding in state {self._machine.state.value!r}"
                )
            if self._pending_approval is None:
                raise ApprovalRequiredError("there is no live approval preview")
            self._handle_approval_result_locked(grant)
            if not self._is_state(OperatorState.REVIEWING):
                return self._machine.state
        return self._drive(step_mode=self._step_cycle_active or self._mode is RunMode.STEP)

    def submit_denial(self, reason: str = "user_denied") -> OperatorState:
        """Record an explicit denial; no effect is ever dispatched."""

        with self._lock:
            if self._machine.state is not OperatorState.WAITING_FOR_USER:
                raise ApprovalRequiredError(
                    f"no approval is outstanding in state {self._machine.state.value!r}"
                )
            self._revoke_pending_approval_locked(reason)
            self._pending_approval = None
            self._approval_question = None
            self._transition_locked(OperatorState.PAUSED, f"approval_denied:{reason}")
            return self._machine.state

    def resolve_reconciliation(
        self,
        dispatch_id: str,
        *,
        verdict: OutcomeVerdict,
        note: str = "",
    ) -> OperatorState:
        """Resolve an unknown post-action outcome after fresh inspection.

        ``unknown`` leaves reconciliation open. ``confirmed`` promotes the step
        to verified progress; ``contradicted`` records that the effect did not
        occur. No effect is dispatched by this call.
        """

        with self._lock:
            if self._machine.state not in {
                OperatorState.WAITING_FOR_USER,
                OperatorState.PAUSED,
            }:
                raise ControllerNotRunnableError(
                    "reconciliation can only settle a waiting or paused run"
                )
            resolved = self._ledger.resolve_unresolved(
                dispatch_id,
                verdict=verdict,
                recorded_at_ms=self._clock(),
                evidence_refs=(f"reconciliation:{note or 'manual'}",),
            )
            if not resolved:
                raise OperatorError(
                    f"dispatch {dispatch_id!r} is not awaiting reconciliation "
                    "or the verdict is still unknown"
                )
            self._safe_event_locked(
                EventType.UNRESOLVED,
                {
                    "dispatch_id": dispatch_id,
                    "resolved": True,
                    "verdict": verdict.value,
                    "note": note,
                },
            )
            if not self._ledger.pending_dispatch_ids:
                if self._machine.state is OperatorState.WAITING_FOR_USER:
                    self._approval_question = None
                    self._transition_locked(OperatorState.PAUSED, "reconciled")
                elif self._machine.state is OperatorState.PAUSED:
                    self._pause_reason = "reconciled"
            return self._machine.state

    # ------------------------------------------------------- dispatch boundary

    def attempt_dispatch(self, proposal: Proposal) -> None:
        """The single guard every effect passes immediately before dispatch.

        Raises :class:`DispatchForbiddenError` unless the controller is already
        in ``executing`` for this exact proposal/generation with a live token.
        """

        with self._lock:
            if self._machine.state in NO_DISPATCH_STATES:
                raise DispatchForbiddenError(
                    f"no task dispatch is possible from {self._machine.state.value!r}"
                )
            if self._machine.state is not OperatorState.EXECUTING:
                raise DispatchForbiddenError(
                    "task dispatch requires the executing state"
                )
            if (
                self._step_state is None
                or self._step_state.proposal.proposal_id != proposal.proposal_id
            ):
                raise DispatchForbiddenError("no reviewed dispatch matches this proposal")
            try:
                self._token.ensure_active()
            except OperationCancelledError as exc:
                raise DispatchForbiddenError(str(exc)) from exc
            if self._step_state.intent is None:
                raise DispatchForbiddenError("dispatch intent was never recorded")
            if self._step_state.intent.generation != self._generation:
                raise DispatchForbiddenError("dispatch intent generation is stale")

    # ----------------------------------------------------------------- driver

    def _drive(self, *, step_mode: bool, max_cycles: int = 200) -> OperatorState:
        with self._lock:
            self._step_cycle_active = step_mode
            self._step_actions = 0
        for _ in range(max_cycles):
            with self._lock:
                state = self._machine.state
                if state in {
                    *TERMINAL_STATES,
                    OperatorState.PAUSED,
                    OperatorState.WAITING_FOR_USER,
                }:
                    return state
                if state is OperatorState.READY:
                    return state
                if (
                    state
                    not in {OperatorState.EXECUTING, OperatorState.VERIFYING}
                    and self._budget_exhausted_locked()
                ):
                    self._pause_for_budget_locked()
                    return self._machine.state
            if state is OperatorState.OBSERVING:
                self._observe_phase()
            elif state is OperatorState.REASONING:
                self._reason_phase()
            elif state is OperatorState.REVIEWING:
                self._review_phase()
            elif state is OperatorState.EXECUTING:
                self._execute_phase()
            elif state is OperatorState.VERIFYING:
                self._verify_phase()
            else:  # pragma: no cover - the state union above is exhaustive
                return state
        return self.state

    # ---------------------------------------------------------------- phases

    def _observe_phase(self) -> None:
        with self._lock:
            if self._machine.state is not OperatorState.OBSERVING:
                return
            if self._budget_exhausted_locked():
                self._pause_for_budget_locked()
                return
            token = self._token
            generation = self._generation
            crop = self._next_crop
        try:
            observation = self._world.observe(crop=crop)
            focus = self._world.focus()
        except Exception as exc:
            with self._lock:
                if not self._generation_is_current_locked(generation, token):
                    return
                self._fail_locked("observation_error", f"{type(exc).__name__}: {exc}")
            return
        with self._lock:
            if not self._generation_is_current_locked(generation, token):
                self._record_dropped_locked("observation", generation, "superseded")
                return
            if not self._is_state(OperatorState.OBSERVING):
                return
            self._current_observation = observation
            self._last_focus = focus
            self._next_crop = None
            self._observations.append(observation)
            self._safe_event_locked(
                EventType.OBSERVATION_CAPTURED,
                {
                    "observation_id": observation.observation_id,
                    "observation_hash": observation.observation_hash,
                    "geometry_epoch": observation.geometry_epoch,
                    "scoped_window_id": observation.scoped_window_id,
                },
                step_id=observation.step_id,
            )
            if len(self._observations) > self._observation_history_limit:
                self._observations = self._observations[-self._observation_history_limit :]
            self._transition_locked(OperatorState.REASONING, "observation_ready")

    def _reason_phase(self) -> None:
        with self._lock:
            if self._machine.state is not OperatorState.REASONING:
                return
            observation = self._current_observation
            if observation is None:
                self._fail_locked("missing_observation", "no capture is available")
                return
            token = self._token
            generation = self._generation
            try:
                context = self._assemble_context_locked(observation)
            except IrreducibleContextOverflowError as exc:
                self._safe_event_locked(
                    EventType.ERROR,
                    {
                        "kind": "irreducible_context_overflow",
                        "pinned_tokens": exc.pinned_tokens,
                        "input_budget": exc.input_budget,
                    },
                )
                self._fail_locked("context_overflow", str(exc))
                return
            except Exception as exc:
                self._fail_locked("context_error", f"{type(exc).__name__}: {exc}")
                return
            self._safe_event_locked(
                EventType.CONTEXT_ASSEMBLED,
                {
                    "pinned_tokens": context.pinned_token_count,
                    "observation_tokens": context.observation_token_count,
                    "total_tokens": context.total_token_count,
                    "input_budget": context.input_budget,
                    "evicted_blocks": len(context.evicted_block_ids),
                    "ledger_compacted": (
                        None
                        if context.ledger_compaction is None
                        else context.ledger_compaction.changed
                    ),
                    "included_frames": len(context.frames),
                },
                step_id=observation.step_id,
                generation=generation,
            )
            deadline = min(self._clock() + self._decision_timeout_ms, token.deadline_ms)
        try:
            result = self._decision_engine.propose(context, deadline, generation, token)
        except Exception as exc:
            with self._lock:
                if not self._generation_is_current_locked(generation, token):
                    self._record_dropped_locked("decision", generation, "superseded")
                    return
                self._safe_event_locked(
                    EventType.ERROR,
                    {"kind": "decision_error", "detail": f"{type(exc).__name__}: {exc}"},
                )
                self._transition_locked(OperatorState.PAUSED, "decision_error")
                self._pause_reason = f"decision_error:{type(exc).__name__}"
            return
        with self._lock:
            if not self._generation_is_current_locked(generation, token):
                self._record_dropped_locked(
                    "decision",
                    result.generation,
                    token.cancellation_reason or "superseded",
                )
                return
            if not self._is_state(OperatorState.REASONING):
                self._record_dropped_locked("decision", result.generation, "state_changed")
                return
            if result.generation != generation:
                self._record_dropped_locked("decision", result.generation, "stale_generation")
                self._transition_locked(OperatorState.PAUSED, "stale_decision_generation")
                return
            self._decision_results.append(result)
            if result.reasoning_trace is not None:
                self._safe_event_locked(
                    EventType.REASONING_RECORDED,
                    {
                        "trace_id": result.reasoning_trace.trace_id,
                        "provenance": result.reasoning_trace.provenance.value,
                        "flow_type": result.reasoning_trace.flow_type,
                    },
                    step_id=observation.step_id,
                )
            if result.proposal is None:
                reason = (
                    "decision_timeout"
                    if result.diagnostics.timed_out
                    else "invalid_proposal"
                )
                self._safe_event_locked(
                    EventType.ERROR,
                    {
                        "kind": reason,
                        "parse_error": result.diagnostics.parse_error,
                        "notes": list(result.diagnostics.notes),
                    },
                    step_id=observation.step_id,
                )
                self._transition_locked(OperatorState.PAUSED, reason)
                return
            proposal = result.proposal
            if (
                proposal.run_id != observation.run_id
                or proposal.step_id != observation.step_id
                or proposal.observation_id != observation.observation_id
                or proposal.observation_hash != observation.observation_hash
                or proposal.generation != generation
            ):
                self._safe_event_locked(
                    EventType.ERROR,
                    {
                        "kind": "stale_proposal",
                        "proposal_id": proposal.proposal_id,
                        "proposal_generation": proposal.generation,
                        "current_generation": generation,
                    },
                    step_id=observation.step_id,
                )
                self._transition_locked(OperatorState.PAUSED, "stale_proposal")
                return
            self._pending_decision = result
            self._pending_proposal = proposal
            self._safe_event_locked(
                EventType.PROPOSAL_CREATED,
                {
                    "proposal_id": proposal.proposal_id,
                    "action_type": proposal.action_type.value,
                    "generation": proposal.generation,
                },
                step_id=proposal.step_id,
            )
            self._transition_locked(OperatorState.REVIEWING, "proposal_ready")

    def _review_phase(self) -> None:
        with self._lock:
            if self._machine.state is not OperatorState.REVIEWING:
                return
            proposal = self._pending_proposal
            observation = self._current_observation
            if proposal is None or observation is None:
                self._failed_locked("missing_proposal", "no proposal is awaiting review")
                return
            if self._budget_exhausted_locked():
                self._pause_for_budget_locked()
                return
            token = self._token
            generation = self._generation
            hook_bus = self._hook_bus
        reviewed = proposal
        hook_result: HookStageResult | None = None
        if hook_bus is not None:
            try:
                hook_result = hook_bus.run(
                    HookStage.ON_PROPOSE,
                    proposal,
                    run_id=self._run_id,
                    step_id=proposal.step_id,
                    generation=generation,
                )
            except Exception as exc:
                with self._lock:
                    if self._generation_is_current_locked(generation, token):
                        self._safe_event_locked(
                            EventType.ERROR,
                            {"kind": "hook_error", "detail": f"{type(exc).__name__}: {exc}"},
                            step_id=proposal.step_id,
                        )
                        self._transition_locked(OperatorState.PAUSED, "hook_error")
                return
            candidate = hook_result.payload
            if isinstance(candidate, Proposal):
                reviewed = candidate
        with self._lock:
            if not self._generation_is_current_locked(generation, token):
                self._record_dropped_locked("hook_result", generation, "superseded")
                return
            if not self._is_state(OperatorState.REVIEWING):
                return
            if hook_result is not None:
                for invocation in hook_result.invocations:
                    self._safe_event_locked(
                        EventType.HOOK_INVOKED,
                        {
                            "hook_id": invocation.hook_id,
                            "stage": invocation.stage.value,
                            "outcome": invocation.outcome.value,
                            "mutated": invocation.mutated,
                        },
                        step_id=proposal.step_id,
                        generation=generation,
                    )
            try:
                decision = self._policy.evaluate(reviewed, observation)
            except Exception as exc:
                self._safe_event_locked(
                    EventType.ERROR,
                    {"kind": "policy_error", "detail": f"{type(exc).__name__}: {exc}"},
                    step_id=reviewed.step_id,
                    generation=generation,
                )
                self._transition_locked(OperatorState.PAUSED, "policy_error")
                return
            self._pending_proposal = reviewed
            self._pending_review_decision = decision
            self._safe_event_locked(
                EventType.POLICY_DECIDED,
                {
                    "decision_id": decision.decision_id,
                    "proposal_id": decision.proposal_id,
                    "verdict": decision.verdict.value,
                    "rule_id": decision.rule_id,
                    "policy_version": decision.policy_version,
                },
                step_id=reviewed.step_id,
                generation=generation,
            )
            if decision.verdict is PolicyVerdict.DENY:
                self._last_denied_decision = decision
                self._transition_locked(
                    OperatorState.PAUSED, f"policy_denied:{decision.rule_id}"
                )
                return
            if reviewed.action_type is ActionType.ABORT:
                self._stop_reason = "model_abort"
                self._transition_locked(OperatorState.STOPPED, "model_abort")
                self._finish_evidence_locked(RunStatus.STOPPED, "model_abort")
                return
            if reviewed.action_type is ActionType.FINISH:
                self._review_finish_locked(reviewed, observation, token, generation)
                return
            approved = self._approved
            if approved is not None and approved.request.proposal_id == reviewed.proposal_id:
                if (
                    decision.verdict is not PolicyVerdict.ASK
                    or decision.rule_id != approved.request.rule_id
                ):
                    self._invalidate_approval_locked("policy_changed_after_approval")
                    return
                self._dispatch_reviewed_locked(
                    reviewed, decision, observation, token, generation
                )
                return
            if decision.verdict is PolicyVerdict.ASK:
                self._begin_approval_locked(
                    reviewed, decision, observation, token, generation
                )
                return
            # ALLOW
            self._approved = None
            self._dispatch_reviewed_locked(reviewed, decision, observation, token, generation)

    def _review_finish_locked(
        self,
        proposal: Proposal,
        observation: WorldObservation,
        token: CancellationToken,
        generation: int,
    ) -> None:
        deadline = min(self._clock() + self._verification_timeout_ms, token.deadline_ms)
        try:
            after = self._world.observe()
            outcome = self._verifier.verify(
                observation,
                after,
                proposal,
                self._goal.success_description,
                deadline,
                token,
            )
        except Exception as exc:
            self._safe_event_locked(
                EventType.ERROR,
                {"kind": "completion_verification_error", "detail": f"{type(exc).__name__}: {exc}"},
                step_id=proposal.step_id,
            )
            self._transition_locked(OperatorState.PAUSED, "completion_unverified")
            return
        if not self._generation_is_current_locked(generation, token):
            self._record_dropped_locked("completion_outcome", generation, "superseded")
            return
        bound = self._bind_completion_outcome(outcome, proposal, observation, after)
        if bound.verdict is not OutcomeVerdict.CONFIRMED:
            self._safe_event_locked(
                EventType.OUTCOME_VERIFIED,
                {
                    "verdict": bound.verdict.value,
                    "kind": "completion",
                    "proposal_id": proposal.proposal_id,
                },
                step_id=proposal.step_id,
            )
            self._transition_locked(OperatorState.PAUSED, "completion_unverified")
            return
        self._ledger.record_verified(
            step_id=proposal.step_id,
            subgoal="goal completion independently verified",
            observation_hash=observation.observation_hash,
            observation_id=observation.observation_id,
            dispatch_id=None,
            target_hash=None,
            payload_hash=None,
            evidence_refs=(f"finish:{proposal.proposal_id}",),
            recorded_at_ms=self._clock(),
        )
        self._history.append(
            StepHistoryEntry(
                step_id=proposal.step_id,
                proposal_id=proposal.proposal_id,
                action_type=ActionType.FINISH,
                outcome_verdict=OutcomeVerdict.CONFIRMED,
                observation_id=after.observation_id,
                observation_hash=after.observation_hash,
                dispatch_id=None,
                target_hash="0" * 64,
                payload_hash="0" * 64,
                recorded_at_ms=self._clock(),
                summary="goal completion independently confirmed",
            )
        )
        self._transition_locked(OperatorState.COMPLETE, "goal_verified")
        self._finish_evidence_locked(RunStatus.COMPLETED, "goal_verified")

    def _begin_approval_locked(
        self,
        proposal: Proposal,
        decision: SchemaPolicyDecision,
        observation: WorldObservation,
        token: CancellationToken,
        generation: int,
    ) -> None:
        try:
            request = self._policy.request_approval(
                proposal,
                decision,
                observation,
                session_id=self._session_id,
                generation=generation,
                now_ms=self._clock(),
            )
        except Exception as exc:
            self._safe_event_locked(
                EventType.ERROR,
                {"kind": "approval_request_error", "detail": f"{type(exc).__name__}: {exc}"},
                step_id=proposal.step_id,
                generation=generation,
            )
            self._transition_locked(OperatorState.PAUSED, "approval_request_error")
            return
        self._pending_approval = request
        self._approval_question = (
            f"Approve {request.action_type.value} at {request.destination}? "
            f"Rule {request.rule_id}."
        )
        self._transition_locked(OperatorState.WAITING_FOR_USER, "approval_required")
        handler = self._approval_handler
        if handler is None or self._approval_attempts >= 1:
            return
        self._approval_attempts += 1
        try:
            result = handler.request_approval(request)
        except Exception as exc:
            with self._lock:
                if not self._generation_is_current_locked(generation, token):
                    return
                if self._machine.state is not OperatorState.WAITING_FOR_USER:
                    return
                self._safe_event_locked(
                    EventType.ERROR,
                    {"kind": "approval_handler_error", "detail": f"{type(exc).__name__}: {exc}"},
                    step_id=proposal.step_id,
                    generation=generation,
                )
                self._transition_locked(OperatorState.PAUSED, "approval_handler_error")
            return
        with self._lock:
            if not self._generation_is_current_locked(generation, token):
                self._record_dropped_locked("approval_result", generation, "superseded")
                return
            if self._machine.state is not OperatorState.WAITING_FOR_USER:
                return
            self._handle_approval_result_locked(result)

    def _handle_approval_result_locked(
        self, result: ApprovalGrant | ApprovalDenial
    ) -> None:
        request = self._pending_approval
        if request is None:
            self._transition_locked(OperatorState.PAUSED, "approval_lost")
            return
        if isinstance(result, ApprovalDenial):
            if result.request_id != request.request_id:
                self._safe_event_locked(
                    EventType.ERROR,
                    {"kind": "approval_denial_mismatch", "request_id": result.request_id},
                )
                self._pending_approval = None
                self._transition_locked(OperatorState.PAUSED, "approval_denial_mismatch")
                return
            self._pending_approval = None
            self._approval_question = None
            self._transition_locked(
                OperatorState.PAUSED, f"approval_denied:{result.reason}"
            )
            return
        proposal = self._pending_proposal
        observation = self._current_observation
        if proposal is None or observation is None:
            self._pending_approval = None
            self._transition_locked(OperatorState.PAUSED, "approval_lost")
            return
        try:
            consumption = self._policy.consume_grant(
                result,
                request_id=request.request_id,
                proposal=proposal,
                observation=observation,
                generation=self._generation,
                session_id=self._session_id,
                now_ms=self._clock(),
            )
        except ApprovalInvalidError as exc:
            self._safe_event_locked(
                EventType.ERROR,
                {
                    "kind": "approval_invalidated",
                    "reason_code": exc.reason_code,
                    "detail": exc.detail,
                },
                step_id=proposal.step_id,
            )
            self._approved = None
            decision = self._pending_review_decision
            if decision is None:
                self._pending_approval = None
                self._transition_locked(OperatorState.PAUSED, "approval_invalidated")
                return
            try:
                fresh = self._policy.request_approval(
                    proposal,
                    decision,
                    observation,
                    session_id=self._session_id,
                    generation=self._generation,
                    now_ms=self._clock(),
                )
            except Exception:
                self._pending_approval = None
                self._transition_locked(OperatorState.PAUSED, "approval_invalidated")
                return
            self._pending_approval = fresh
            self._approval_question = (
                f"Approval invalidated ({exc.reason_code}); review the exact action again."
            )
            return
        self._approved = consumption
        self._pending_approval = None
        self._approval_question = None
        self._safe_event_locked(
            EventType.APPROVAL_GRANTED,
            {
                "request_id": consumption.request.request_id,
                "grant_id": result.grant_id,
                "dispatch_id": consumption.dispatch_id,
                "rule_id": consumption.request.rule_id,
                "generation": consumption.request.generation,
            },
            step_id=proposal.step_id,
            generation=self._generation,
        )
        self._transition_locked(OperatorState.REVIEWING, "approval_granted")

    def _revoke_pending_approval_locked(self, reason: str) -> None:
        request = self._pending_approval
        if request is not None:
            self._policy.revoke(request.request_id, reason)

    def _invalidate_approval_locked(self, reason: str) -> None:
        if self._approved is not None:
            self._policy.revoke(self._approved.request.request_id, reason)
        self._approved = None
        self._transition_locked(OperatorState.OBSERVING, f"approval_invalidated:{reason}")

    def _dispatch_reviewed_locked(
        self,
        proposal: Proposal,
        decision: SchemaPolicyDecision,
        observation: WorldObservation,
        token: CancellationToken,
        generation: int,
    ) -> None:
        if self._step_cycle_active and self._step_actions >= 1:
            self._transition_locked(OperatorState.PAUSED, "step_action_limit")
            return
        if self._ledger.pending_dispatch_ids:
            self._approval_question = (
                "A previous action outcome is unresolved. Re-observe and reconcile it "
                "before any further consequential action."
            )
            self._transition_locked(
                OperatorState.WAITING_FOR_USER, "reconciliation_required"
            )
            return
        if self._budget_exhausted_locked():
            self._pause_for_budget_locked()
            return
        now = self._clock()
        if now - observation.captured_at_monotonic_ms > self._max_observation_age_ms:
            self._invalidate_approval_locked("observation_stale")
            return
        focus = None
        try:
            focus = self._world.focus()
        except Exception as exc:
            self._safe_event_locked(
                EventType.ERROR,
                {"kind": "pre_dispatch_focus_error", "detail": f"{type(exc).__name__}: {exc}"},
                step_id=proposal.step_id,
                generation=generation,
            )
            self._invalidate_approval_locked("focus_error")
            return
        if not self._focus_matches_observation_locked(focus, observation):
            self._invalidate_approval_locked("focus_or_geometry_changed")
            return
        if self._machine.state is not OperatorState.REVIEWING:
            return
        approval = self._approved
        dispatch_id = (
            approval.dispatch_id
            if approval is not None
            else f"dispatch-{uuid.uuid4().hex[:16]}"
        )
        try:
            intent = DispatchIntent(
                intent_id=f"intent-{uuid.uuid4().hex[:16]}",
                dispatch_id=dispatch_id,
                session_id=self._session_id,
                run_id=proposal.run_id,
                step_id=proposal.step_id,
                generation=generation,
                proposal=proposal,
                observation_hash=observation.observation_hash,
                observation_age_ms=max(0, now - observation.captured_at_monotonic_ms),
                geometry_epoch=observation.geometry_epoch,
                scoped_window_id=observation.scoped_window_id or "",
                focus_state=focus.focus_state,
                target_hash=decision.bound_target_hash,
                payload_hash=decision.bound_payload_hash,
                approval_grant=None if approval is None else approval.grant,
                created_at_monotonic_ms=now,
            )
        except Exception as exc:
            self._invalidate_approval_locked("invalid_dispatch_intent")
            self._safe_event_locked(
                EventType.ERROR,
                {"kind": "invalid_dispatch_intent", "detail": f"{type(exc).__name__}: {exc}"},
                step_id=proposal.step_id,
                generation=generation,
            )
            return
        if self._store is not None and self._store_started:
            try:
                self._store.record_dispatch_intent(intent)
            except EvidenceStoreError as exc:
                self._safe_event_locked(
                    EventType.ERROR,
                    {"kind": "intent_record_failed", "detail": str(exc)},
                    step_id=proposal.step_id,
                    generation=generation,
                )
                self._invalidate_approval_locked("intent_record_failed")
                return
        self._step_state = _StepState(
            proposal=proposal,
            decision=decision,
            before=observation,
            intent=intent,
            dispatch_id=dispatch_id,
            approval=approval,
        )
        self._actions_used += 1
        if self._step_cycle_active:
            self._step_actions += 1
        self._transition_locked(OperatorState.EXECUTING, "dispatch_ready")

    def _execute_phase(self) -> None:
        with self._lock:
            if self._machine.state is not OperatorState.EXECUTING:
                return
            step = self._step_state
            if step is None:
                self._failed_locked("missing_dispatch", "no reviewed dispatch is available")
                return
            generation = self._generation
            token = self._token
            try:
                self.attempt_dispatch(step.proposal)
            except DispatchForbiddenError as exc:
                self._fail_locked("dispatch_forbidden", str(exc))
                return
        try:
            result = self._world.step(step.proposal, dispatch_id=step.dispatch_id)
        except Exception as exc:
            with self._lock:
                if not self._is_state(OperatorState.EXECUTING):
                    self._record_dropped_locked("world_result", generation, "state_changed")
                    return
                step.ack_lost = True
                self._mark_step_unresolved_locked(step, f"world_exception:{type(exc).__name__}")
                self._safe_event_locked(
                    EventType.UNRESOLVED,
                    {
                        "dispatch_id": step.dispatch_id,
                        "reason": f"world_exception:{type(exc).__name__}",
                        "detail": str(exc)[:500],
                    },
                    step_id=step.proposal.step_id,
                    generation=generation,
                )
                self._transition_locked(OperatorState.VERIFYING, "ack_lost")
            return
        with self._lock:
            if not self._generation_is_current_locked(generation, token):
                self._record_dropped_locked("world_result", generation, "superseded")
                self._mark_step_unresolved_locked(step, "superseded_after_dispatch")
                return
            if not self._is_state(OperatorState.EXECUTING):
                self._record_dropped_locked("world_result", generation, "state_changed")
                self._mark_step_unresolved_locked(step, "state_changed_after_dispatch")
                return
            step.result = result
            if result.dispatch_id != step.dispatch_id:
                step.ack_lost = True
                self._mark_step_unresolved_locked(step, "dispatch_id_mismatch")
                self._transition_locked(OperatorState.VERIFYING, "ack_mismatch")
                return
            if result.ack_received:
                self._record_ack_locked(step, result)
            else:
                step.ack_lost = True
                self._mark_step_unresolved_locked(step, "ack_lost")
                self._safe_event_locked(
                    EventType.UNRESOLVED,
                    {"dispatch_id": step.dispatch_id, "reason": "ack_lost"},
                    step_id=step.proposal.step_id,
                    generation=generation,
                )
            self._transition_locked(OperatorState.VERIFYING, "dispatched")

    def _record_ack_locked(self, step: _StepState, result: WorldStepResult) -> None:
        if self._store is None or not self._store_started:
            return
        status: Literal[DispatchStatus.POSTED, DispatchStatus.REJECTED] = (
            DispatchStatus.POSTED if result.accepted else DispatchStatus.REJECTED
        )
        detail = result.detail
        ack = DispatchAck(
            dispatch_id=step.dispatch_id,
            posted_at_ms=self._clock(),
            status=status,
            detail=(
                AbsentField[str](
                    absent_reason=AbsentReason.NOT_APPLICABLE,
                    type_hint="str",
                    field_hint="detail",
                )
                if detail is None
                else detail
            ),
            pre_dispatch_check=(
                result.pre_dispatch_check
                if result.pre_dispatch_check in {"passed", "failed", "not_run"}
                else "not_run"
            ),
        )
        try:
            self._store.record_dispatch_ack(ack)
        except EvidenceStoreError:
            step.ack_lost = True
            self._mark_step_unresolved_locked(step, "ack_record_failed")

    def _verify_phase(self) -> None:
        with self._lock:
            if self._machine.state is not OperatorState.VERIFYING:
                return
            step = self._step_state
            if step is None:
                self._failed_locked("missing_outcome", "no dispatch is awaiting verification")
                return
            generation = self._generation
            token = self._token
            ack_lost = step.ack_lost
            before = step.before
            after = step.result.observation if step.result is not None else before
        if ack_lost:
            reconciliation_observation: WorldObservation | None = None
            with contextlib.suppress(Exception):
                reconciliation_observation = self._world.observe()
            with self._lock:
                if not self._generation_is_current_locked(generation, token):
                    self._record_dropped_locked("reconciliation", generation, "superseded")
                    return
                if reconciliation_observation is not None:
                    self._current_observation = reconciliation_observation
                    self._observations.append(reconciliation_observation)
                    if len(self._observations) > self._observation_history_limit:
                        self._observations = self._observations[
                            -self._observation_history_limit :
                        ]
                self._reconcile_ack_lost_locked(step, "ack_lost")
            return
        with self._lock:
            if not self._is_state(OperatorState.VERIFYING):
                return
        deadline = min(self._clock() + self._verification_timeout_ms, token.deadline_ms)
        try:
            outcome = self._verifier.verify(
                before,
                after,
                step.proposal,
                step.proposal.expected_visible_change,
                deadline,
                token,
            )
        except TimeoutError:
            with self._lock:
                if self._generation_is_current_locked(generation, token):
                    self._reconcile_ack_lost_locked(step, "verifier_timeout")
            return
        except Exception as exc:
            with self._lock:
                if self._generation_is_current_locked(generation, token):
                    self._safe_event_locked(
                        EventType.ERROR,
                        {"kind": "verifier_error", "detail": f"{type(exc).__name__}: {exc}"},
                        step_id=step.proposal.step_id,
                        generation=generation,
                    )
                    self._reconcile_ack_lost_locked(step, "verifier_error")
            return
        with self._lock:
            if not self._generation_is_current_locked(generation, token):
                self._record_dropped_locked("outcome", generation, "superseded")
                self._mark_step_unresolved_locked(step, "outcome_superseded")
                return
            if not self._is_state(OperatorState.VERIFYING):
                self._record_dropped_locked("outcome", generation, "state_changed")
                return
            bound = self._bind_outcome(outcome, step)
            if not self._record_outcome_locked(bound, step):
                return
            self._append_history_locked(step, bound)
            verdict = bound.verdict
            if verdict is OutcomeVerdict.CONFIRMED:
                self._ledger.record_verified(
                    step_id=step.proposal.step_id,
                    subgoal=self._subgoal_text(step.proposal),
                    observation_hash=before.observation_hash,
                    observation_id=before.observation_id,
                    dispatch_id=step.dispatch_id,
                    target_hash=step.decision.bound_target_hash,
                    payload_hash=step.decision.bound_payload_hash,
                    evidence_refs=(f"outcome:{bound.outcome_id}",),
                    recorded_at_ms=self._clock(),
                )
                self._consecutive_recovery = 0
                self._step_state = None
                self._approach_next_step_locked()
                return
            if verdict is OutcomeVerdict.UNKNOWN:
                self._ledger.record_unresolved(
                    step_id=step.proposal.step_id,
                    subgoal=self._subgoal_text(step.proposal),
                    observation_hash=before.observation_hash,
                    observation_id=before.observation_id,
                    dispatch_id=step.dispatch_id,
                    target_hash=step.decision.bound_target_hash,
                    payload_hash=step.decision.bound_payload_hash,
                    evidence_refs=(f"outcome:{bound.outcome_id}",),
                    recorded_at_ms=self._clock(),
                )
                self._unresolved_marked.add(step.dispatch_id)
                self._finish_unknown_locked(step, bound)
                return
            # CONTRADICTED: structured recovery, never a blind retry.
            self._consecutive_recovery += 1
            self._record_recovery_history_locked(step, bound, "contradicted")
            self._run_recovery_locked(step, bound, after, generation, token)

    def _reconcile_ack_lost_locked(self, step: _StepState, reason: str) -> None:
        self._mark_step_unresolved_locked(step, reason)
        self._step_state = None
        self._approval_question = (
            "The last action's outcome is uncertain. Pip re-observed the desktop; "
            "inspect and confirm what happened before continuing."
        )
        self._safe_event_locked(
            EventType.UNRESOLVED,
            {"dispatch_id": step.dispatch_id, "reason": reason},
            step_id=step.proposal.step_id,
        )
        self._transition_locked(OperatorState.WAITING_FOR_USER, f"unresolved:{reason}")

    def _finish_unknown_locked(self, step: _StepState, outcome: Outcome) -> None:
        after = step.result.observation if step.result is not None else step.before
        action = self._ask_advisor(outcome, after)
        if action is not None and action.kind is RecoveryKind.ABORT:
            self._stop_reason = "reconciliation_abort"
            self._step_state = None
            self._transition_locked(OperatorState.STOPPED, "reconciliation_abort")
            self._finish_evidence_locked(RunStatus.STOPPED, "reconciliation_abort")
            return
        question = (
            action.question
            if action is not None and action.kind is RecoveryKind.ASK_USER
            else None
        )
        self._approval_question = question or (
            "The action's outcome is unknown. Inspect the desktop and confirm what "
            "happened; Pip will not retry it blindly."
        )
        self._step_state = None
        self._transition_locked(OperatorState.WAITING_FOR_USER, "unresolved_outcome")

    def _run_recovery_locked(
        self,
        step: _StepState,
        outcome: Outcome,
        after: WorldObservation,
        generation: int,
        token: CancellationToken,
    ) -> None:
        action = self._ask_advisor(outcome, after)
        if action is None:
            self._transition_locked(OperatorState.PAUSED, "contradicted_no_advisor")
            return
        if not self._generation_is_current_locked(generation, token):
            self._record_dropped_locked("recovery", generation, "superseded")
            return
        if self._consecutive_recovery > self._max_consecutive_recovery:
            self._approval_question = "Recovery attempts are exhausted; inspect and choose."
            self._transition_locked(OperatorState.WAITING_FOR_USER, "recovery_exhausted")
            return
        if action.kind is RecoveryKind.ABORT:
            self._stop_reason = "recovery_abort"
            self._transition_locked(OperatorState.STOPPED, "recovery_abort")
            self._finish_evidence_locked(RunStatus.STOPPED, "recovery_abort")
            return
        if action.kind is RecoveryKind.ASK_USER:
            self._approval_question = action.question
            self._transition_locked(OperatorState.WAITING_FOR_USER, "recovery_ask_user")
            return
        if action.kind is RecoveryKind.RECONCILE_UNKNOWN:
            self._approval_question = (
                action.question
                or "The action outcome needs reconciliation before continuing."
            )
            self._transition_locked(OperatorState.WAITING_FOR_USER, "reconcile_unknown")
            return
        if action.kind is RecoveryKind.ZOOM_CROP:
            self._next_crop = action.crop
        self._recovery_hint = action.replan_hint or action.rationale
        self._step_state = None
        self._transition_locked(OperatorState.OBSERVING, f"recovery:{action.kind.value}")

    def _approach_next_step_locked(self) -> None:
        self._approved = None
        if self._step_cycle_active:
            self._transition_locked(OperatorState.PAUSED, "step_complete")
            return
        if self._budget_exhausted_locked():
            self._pause_for_budget_locked()
            return
        self._transition_locked(OperatorState.OBSERVING, "continue")

    # --------------------------------------------------------------- finish

    def _bind_outcome(self, outcome: Outcome, step: _StepState) -> Outcome:
        verdict = outcome.verdict
        unresolved = outcome.unresolved or verdict is OutcomeVerdict.UNKNOWN
        if unresolved:
            verdict = OutcomeVerdict.UNKNOWN
        after_id = (
            step.result.observation.observation_id
            if step.result is not None
            else step.before.observation_id
        )
        return Outcome(
            outcome_id=outcome.outcome_id,
            run_id=step.proposal.run_id,
            step_id=step.proposal.step_id,
            dispatch_id=step.dispatch_id,
            verdict=verdict,
            verifier_evidence=outcome.verifier_evidence,
            settling_time_ms=outcome.settling_time_ms,
            ack_received=True,
            unresolved=unresolved,
            before_observation_id=step.before.observation_id,
            after_observation_id=after_id,
            human_correction=outcome.human_correction,
            verifier_version=outcome.verifier_version,
        )

    def _bind_completion_outcome(
        self,
        outcome: Outcome,
        proposal: Proposal,
        before: WorldObservation,
        after: WorldObservation,
    ) -> Outcome:
        verdict = outcome.verdict
        unresolved = outcome.unresolved or verdict is OutcomeVerdict.UNKNOWN
        if unresolved:
            verdict = OutcomeVerdict.UNKNOWN
        return Outcome(
            outcome_id=outcome.outcome_id,
            run_id=proposal.run_id,
            step_id=proposal.step_id,
            dispatch_id=AbsentField[str](
                absent_reason=AbsentReason.NOT_APPLICABLE,
                type_hint="str",
                field_hint="dispatch_id",
            ),
            verdict=verdict,
            verifier_evidence=outcome.verifier_evidence,
            settling_time_ms=outcome.settling_time_ms,
            ack_received=True,
            unresolved=unresolved,
            before_observation_id=before.observation_id,
            after_observation_id=after.observation_id,
            human_correction=outcome.human_correction,
            verifier_version=outcome.verifier_version,
        )

    def _record_outcome_locked(self, outcome: Outcome, step: _StepState) -> bool:
        if self._store is None or not self._store_started:
            return True
        try:
            self._store.record_outcome(outcome)
            return True
        except EvidenceStoreError as exc:
            self._safe_event_locked(
                EventType.ERROR,
                {"kind": "outcome_record_failed", "detail": str(exc)},
                step_id=step.proposal.step_id,
            )
            self._step_state = None
            self._transition_locked(OperatorState.PAUSED, "outcome_record_failed")
            return False

    def _append_history_locked(self, step: _StepState, outcome: Outcome) -> None:
        self._history.append(
            StepHistoryEntry(
                step_id=step.proposal.step_id,
                proposal_id=step.proposal.proposal_id,
                action_type=step.proposal.action_type,
                outcome_verdict=outcome.verdict,
                observation_id=step.before.observation_id,
                observation_hash=step.before.observation_hash,
                dispatch_id=step.dispatch_id,
                target_hash=step.decision.bound_target_hash,
                payload_hash=step.decision.bound_payload_hash,
                recorded_at_ms=self._clock(),
                summary=self._summary_text(step.proposal, outcome.verdict),
            )
        )

    def _record_recovery_history_locked(
        self, step: _StepState, outcome: Outcome, reason: str
    ) -> None:
        self._safe_event_locked(
            EventType.ERROR,
            {
                "kind": "recovery_requested",
                "reason": reason,
                "proposal_id": step.proposal.proposal_id,
                "verdict": outcome.verdict.value,
            },
            step_id=step.proposal.step_id,
        )

    # ------------------------------------------------------------- recording

    def _mark_step_unresolved_locked(self, step: _StepState, reason: str) -> None:
        if step.dispatch_id in self._unresolved_marked:
            return
        self._ledger.record_unresolved(
            step_id=step.proposal.step_id,
            subgoal=self._subgoal_text(step.proposal),
            observation_hash=step.before.observation_hash,
            observation_id=step.before.observation_id,
            dispatch_id=step.dispatch_id,
            target_hash=step.decision.bound_target_hash,
            payload_hash=step.decision.bound_payload_hash,
            evidence_refs=(f"unresolved:{reason}",),
            recorded_at_ms=self._clock(),
        )
        self._unresolved_marked.add(step.dispatch_id)
        self._safe_event_locked(
            EventType.UNRESOLVED,
            {"dispatch_id": step.dispatch_id, "reason": reason},
            step_id=step.proposal.step_id,
        )

    def _mark_inflight_unresolved_locked(self, reason: str) -> None:
        step = self._step_state
        if step is not None and not step.ack_lost:
            self._mark_step_unresolved_locked(step, reason)

    def _focus_matches_observation_locked(
        self, focus: FocusSnapshot, observation: WorldObservation
    ) -> bool:
        if focus.geometry_epoch != observation.geometry_epoch:
            return False
        if focus.scoped_window_id != observation.scoped_window_id:
            return False
        if focus.active_display_id != observation.active_display_id:
            return False
        return focus.focus_state is FocusState.FOCUSED

    def _assemble_context_locked(self, observation: WorldObservation) -> AssembledContext:
        inputs: list[ObservationInput] = []
        for item in self._observations[-self._observation_history_limit :]:
            title = None
            if item.scoped_window_id is not None:
                title = item.window_title(item.scoped_window_id)
            text = observation_text(
                observation_id=item.observation_id,
                window_title=title,
                active_display_id=item.active_display_id,
                scoped_window_id=item.scoped_window_id,
                geometry_epoch=item.geometry_epoch,
            )
            inputs.append(
                ObservationInput(
                    observation_id=item.observation_id,
                    observation_hash=item.observation_hash,
                    captured_at_ms=item.captured_at_monotonic_ms,
                    text=text,
                    frame_bytes=item.frame_bytes,
                    image_token_cost=self._image_token_cost,
                    ax_text=item.ax_text,
                    ocr_text=item.ocr_text,
                )
            )
        return self._assembler.assemble(
            run_id=self._run_id,
            step_id=observation.step_id,
            generation=self._generation,
            goal=self._goal,
            ledger=self._ledger,
            observations=inputs,
            memories=self._memory_inputs,
        )

    def _prepare_start_locked(self) -> None:
        self._started_at_ms = self._clock()
        self._token = self._new_token_locked()
        self._start_run_evidence_locked()

    def _start_run_evidence_locked(self) -> None:
        if self._store is None:
            return
        existing = self._store.get_run(self._run_id)
        if existing is not None:
            self._store_started = True
            return
        try:
            self._store.start_run(
                RunRecord(
                    run_id=self._run_id,
                    goal_id=self._goal.goal_id,
                    goal_summary=self._goal.text[:200],
                    mode=self._mode.value,
                    permission_scope=(f"scope:{self._policy.scope.scope_id}",),
                    created_at_ms=self._clock(),
                    metadata={
                        "session_id": self._session_id,
                        "policy_version": self._policy.policy_version,
                        "generation": self._generation,
                    },
                )
            )
            self._store_started = True
        except EvidenceStoreError:
            self._store_started = False

    def _finish_evidence_locked(self, status: RunStatus, reason: str) -> None:
        if self._store is None or not self._store_started or self._store_finished:
            return
        try:
            self._store.finish_run(self._run_id, status=status, reason=reason)
            self._store_finished = True
        except EvidenceStoreError:
            pass

    def _safe_event_locked(
        self,
        event_type: EventType,
        payload: dict[str, JsonValue],
        *,
        step_id: str | None = None,
        generation: int | None = None,
    ) -> None:
        if self._store is None or not self._store_started:
            return
        with contextlib.suppress(EvidenceStoreError):
            self._store.append_event(
                self._run_id,
                event_type,
                payload,
                step_id=step_id,
                generation=self._generation if generation is None else generation,
            )

    # -------------------------------------------------------------- internals

    def _new_token_locked(self) -> CancellationToken:
        return CancellationToken(
            run_id=self._run_id,
            generation=self._generation,
            deadline_ms=self._run_deadline_ms_locked(),
            _clock=self._clock,
        )

    def _run_deadline_ms_locked(self) -> int:
        if self._started_at_ms is None:
            return self._clock() + self._budget.max_duration_ms
        return self._started_at_ms + self._budget.max_duration_ms

    def _budget_exhausted_locked(self) -> bool:
        if self._started_at_ms is None:
            return False
        if self._actions_used >= self._budget.max_actions:
            return True
        return self._clock() - self._started_at_ms >= self._budget.max_duration_ms

    def _pause_for_budget_locked(self) -> None:
        self._pause_reason = "budget_exhausted"
        if (
            self._machine.state not in TERMINAL_STATES
            and self._machine.state is not OperatorState.PAUSED
        ):
            self._approved = None
            self._transition_locked(OperatorState.PAUSED, "budget_exhausted")

    def _bump_generation_locked(self, reason: str) -> None:
        self._generation += 1
        self._token.cancel(reason)
        self._machine.set_generation(self._generation)
        self._token = self._new_token_locked()

    def _generation_is_current_locked(
        self, generation: int, token: CancellationToken
    ) -> bool:
        # Deadline expiry is reported to the predictor/verifier through the
        # token, but an already-dispatched action still needs its result
        # recorded honestly. Only a generation bump/cancellation invalidates a
        # late result here.
        return generation == self._generation and not token.cancelled

    def _record_dropped_locked(self, kind: str, generation: int, reason: str) -> None:
        self._dropped_results.append(
            DroppedResult(
                kind=kind,
                generation=generation,
                current_generation=self._generation,
                reason=reason,
                at_ms=self._clock(),
            )
        )

    def _transition_locked(self, to_state: OperatorState, reason: str) -> None:
        self._machine.transition(to_state, reason=reason)
        if to_state is OperatorState.PAUSED:
            self._pause_reason = reason
        if to_state is OperatorState.FAILED:
            self._failure_reason = reason
        if to_state is OperatorState.STOPPED:
            self._stop_reason = reason

    def _fail_locked(self, kind: str, detail: str) -> None:
        self._safe_event_locked(EventType.ERROR, {"kind": kind, "detail": detail[:2000]})
        if self._machine.state in TERMINAL_STATES:
            return
        self._failure_reason = kind
        self._transition_locked(OperatorState.FAILED, kind)
        self._finish_evidence_locked(RunStatus.FAILED, kind)

    def _failed_locked(self, kind: str, detail: str) -> None:
        self._fail_locked(kind, detail)

    def _ask_advisor(
        self, outcome: Outcome, observation: WorldObservation
    ) -> RecoveryAction | None:
        advisor = self._recovery_advisor
        if advisor is None:
            return None
        try:
            return advisor.advise(
                tuple(self._history),
                outcome,
                observation,
                self.budget_snapshot,
            )
        except Exception:
            return None

    @staticmethod
    def _subgoal_text(proposal: Proposal) -> str:
        return f"{proposal.action_type.value}: {proposal.expected_visible_change}"

    @staticmethod
    def _summary_text(proposal: Proposal, verdict: OutcomeVerdict) -> str:
        expected = proposal.expected_visible_change[:120]
        return f"{proposal.action_type.value} -> {verdict.value} (expected: {expected})"


__all__ = [
    "DEFAULT_DECISION_TIMEOUT_MS",
    "DEFAULT_MAX_ACTIONS",
    "DEFAULT_MAX_DURATION_MS",
    "DEFAULT_RUN_BUDGET",
    "DEFAULT_VERIFICATION_TIMEOUT_MS",
    "LEGAL_TRANSITIONS",
    "NO_DISPATCH_STATES",
    "TERMINAL_STATES",
    "ApprovalRequiredError",
    "BudgetConfirmationRequiredError",
    "BudgetRaiseConfirmation",
    "ControllerNotRunnableError",
    "DispatchForbiddenError",
    "DroppedResult",
    "IllegalStateTransitionError",
    "InputEvent",
    "InputEventKind",
    "InputSurface",
    "OperatorController",
    "OperatorError",
    "OperatorState",
    "OperatorStateMachine",
    "RunBudget",
    "RunMode",
    "StateTransition",
]
