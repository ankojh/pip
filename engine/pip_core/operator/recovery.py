"""Structured stall and failure recovery advisor (ticket M2·2).

The advisor is a *pure reader*: it sees the settled step history, the latest
typed outcome, the latest observation and the remaining budget, and returns one
frozen :class:`~pip_core.operator.protocols.RecoveryAction`. It never mutates
controller state, the ledger or the evidence store, and it never dispatches an
effect.

Rules, in order:

1. An exhausted budget is an explicit deferral, never a silent retry.
2. An ``unknown`` outcome after an effect always asks for reconciliation. Blind
   retry of an uncertain effect is forbidden.
3. Two failures on the same transition (measured by target/payload hash) leave
   "try the same thing again" behind. The deterministic ladder is
   ``reobserve → zoom_crop → alternate_interaction → replan → ask_user → abort``.
4. A repeated identical proposal or an unchanged observation across effects is a
   stall loop even before the second failure lands, so it jumps straight to an
   alternate interaction.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from pip_core.operator.protocols import (
    BudgetSnapshot,
    OperatorProtocolError,
    RecoveryAction,
    RecoveryAdvisorProtocol,
    RecoveryKind,
    StepHistoryEntry,
    WorldObservation,
)
from pip_core.schemas import Outcome, OutcomeVerdict, Region, is_absent

RECOVERY_VERSION = "m2.2.structured-recovery.v1"
"""Version of the escalation ladder; bump when the order changes."""

FAILURES_BEFORE_SWITCH = 2
"""Failures on one transition before the strategy must change (PLAN §03.8)."""


class RecoveryConfigError(ValueError):
    """A recovery configuration is inconsistent."""


@dataclass(frozen=True)
class RecoveryConfig:
    """Deterministic escalation thresholds."""

    failures_before_switch: int = FAILURES_BEFORE_SWITCH
    repeat_window: int = 4
    max_attempt: int = 8
    crop_fraction: float = 0.5

    def __post_init__(self) -> None:
        if self.failures_before_switch < 1:
            raise RecoveryConfigError("failures_before_switch must be positive")
        if self.repeat_window < 1:
            raise RecoveryConfigError("repeat_window must be positive")
        if not 0.0 < self.crop_fraction < 1.0:
            raise RecoveryConfigError("crop_fraction must be within (0, 1)")


DEFAULT_RECOVERY_CONFIG = RecoveryConfig()


@dataclass(frozen=True)
class TransitionRecord:
    """One settled attempt at a transition, as the advisor reads it."""

    entry: StepHistoryEntry
    attempted_effect: bool


def transition_key(entry: StepHistoryEntry) -> tuple[str, str, str]:
    """Identity of one transition: action type plus bound target/payload."""

    return (entry.action_type.value, entry.target_hash, entry.payload_hash)


def failure_streak(
    history: tuple[StepHistoryEntry, ...], *, key: tuple[str, str, str] | None = None
) -> int:
    """Consecutive non-confirmed attempts at the current transition.

    A confirmed step breaks the streak: it is progress, not failure. With no
    ``key`` every consecutive failure counts, so switching strategy (and thus the
    bound target) still advances the same escalation ladder. Passing a ``key``
    narrows the count to one exact target/payload transition.
    """

    streak = 0
    for entry in reversed(history):
        if entry.outcome_verdict is OutcomeVerdict.CONFIRMED:
            break
        if key is not None and transition_key(entry) != key:
            break
        streak += 1
    return streak


def repeated_proposal(
    history: tuple[StepHistoryEntry, ...], *, window: int = 4
) -> bool:
    """True when the same transition was proposed twice without progress."""

    if window < 1:
        raise RecoveryConfigError("window must be positive")
    recent = history[-window:]
    keys = [transition_key(entry) for entry in recent]
    if len(keys) < 2:
        return False
    latest = keys[-1]
    prior = keys[:-1]
    if latest not in prior:
        return False
    return history[-1].outcome_verdict is not OutcomeVerdict.CONFIRMED


def unchanged_observation(
    history: tuple[StepHistoryEntry, ...], *, window: int = 4
) -> bool:
    """True when consecutive effects observed an identical screen."""

    if window < 1:
        raise RecoveryConfigError("window must be positive")
    recent = history[-window:]
    if len(recent) < 2:
        return False
    latest = recent[-1]
    if latest.outcome_verdict is OutcomeVerdict.CONFIRMED:
        return False
    return any(
        entry.observation_hash == latest.observation_hash for entry in recent[:-1]
    )


class StructuredRecoveryAdvisor(RecoveryAdvisorProtocol):
    """Deterministic reader that recommends, never performs, recovery."""

    def __init__(self, *, config: RecoveryConfig = DEFAULT_RECOVERY_CONFIG) -> None:
        self._config = config

    @property
    def config(self) -> RecoveryConfig:
        """Effective escalation configuration."""

        return self._config

    @property
    def version(self) -> str:
        """Advisor version recorded with each action."""

        return RECOVERY_VERSION

    def advise(
        self,
        history: tuple[StepHistoryEntry, ...],
        latest_outcome: Outcome,
        latest_observation: WorldObservation | None,
        budget_remaining: BudgetSnapshot,
    ) -> RecoveryAction:
        """Recommend the next recovery move for the controller to enact."""

        if budget_remaining.exhausted:
            return self._action(
                kind=RecoveryKind.ASK_USER,
                history=history,
                latest_outcome=latest_outcome,
                rationale=(
                    "the run budget is exhausted "
                    f"({budget_remaining.exhausted_reason or 'no reason recorded'}); "
                    "continuing requires an explicit user decision"
                ),
                question=(
                    "The run reached its configured budget before the goal was "
                    "verified. Raise the budget, or stop and review the last steps?"
                ),
                attempt=0,
            )

        dispatch_attempted = not is_absent(latest_outcome.dispatch_id)
        if (
            latest_outcome.verdict is OutcomeVerdict.UNKNOWN
            and dispatch_attempted
        ):
            return self._action(
                kind=RecoveryKind.RECONCILE_UNKNOWN,
                history=history,
                latest_outcome=latest_outcome,
                rationale=(
                    "the last effect could not be classified; reconciliation must "
                    "settle it before any further consequential action"
                ),
                question=(
                    "The last action's outcome is uncertain. Inspect the desktop and "
                    "confirm what actually happened before Pip continues."
                ),
                attempt=0,
            )

        key = transition_key(history[-1]) if history else None
        attempts = failure_streak(history)
        if attempts == 0:
            attempts = 1
        stalled = repeated_proposal(
            history, window=self._config.repeat_window
        ) or unchanged_observation(history, window=self._config.repeat_window)
        if stalled:
            attempts = max(attempts, self._config.failures_before_switch + 1)
        attempts = min(attempts, self._config.max_attempt)

        kind, rationale = self._ladder(
            attempts=attempts,
            stalled=stalled,
            transition=key,
        )
        question = (
            "Pip changed strategy repeatedly without verified progress. Which control "
            "or path should it use for this step?"
            if kind is RecoveryKind.ASK_USER
            else None
        )
        crop = (
            self._crop(latest_observation, kind=RecoveryKind.ZOOM_CROP)
            if kind is RecoveryKind.ZOOM_CROP
            else None
        )
        if kind is RecoveryKind.ZOOM_CROP and crop is None:
            kind = RecoveryKind.REOBSERVE
            rationale = (
                rationale
                + "; no observation is available to derive a crop, so re-observe first"
            )
        replan_hint = (
            "the current plan is not producing verified effects; derive a different "
            "interaction path before trying the same transition again"
            if kind is RecoveryKind.REPLAN
            else None
        )
        return self._action(
            kind=kind,
            history=history,
            latest_outcome=latest_outcome,
            rationale=rationale,
            question=question,
            crop=crop,
            replan_hint=replan_hint,
            attempt=attempts,
        )

    # -- ladder ---------------------------------------------------------

    def _ladder(
        self,
        *,
        attempts: int,
        stalled: bool,
        transition: tuple[str, str, str] | None,
    ) -> tuple[RecoveryKind, str]:
        target = "this transition" if transition is None else (
            f"transition {transition[0]} target {transition[1][:12]}"
        )
        if stalled and attempts <= self._config.failures_before_switch + 1:
            return (
                RecoveryKind.ALTERNATE_INTERACTION,
                f"the same proposal repeated without verified progress on {target}; "
                "a different interaction path is required",
            )
        switch = self._config.failures_before_switch
        if attempts < switch:
            return (
                RecoveryKind.REOBSERVE,
                f"{attempts} failed attempt(s) on {target}; re-observe the live "
                "screen before changing strategy",
            )
        if attempts == switch:
            return (
                RecoveryKind.ZOOM_CROP,
                f"{attempts} failed attempts on {target}; re-ground on a zoomed crop "
                "instead of repeating the same coordinates",
            )
        if attempts == switch + 1:
            return (
                RecoveryKind.ALTERNATE_INTERACTION,
                f"{attempts} failed attempts on {target}; switch to an alternative "
                "interaction path",
            )
        if attempts == switch + 2:
            return (
                RecoveryKind.REPLAN,
                f"{attempts} failed attempts on {target}; the current plan must be "
                "replaced",
            )
        if attempts == switch + 3:
            return (
                RecoveryKind.ASK_USER,
                f"{attempts} failed attempts on {target}; only the user can resolve "
                "the remaining ambiguity",
            )
        return (
            RecoveryKind.ABORT,
            f"{attempts} failed attempts on {target} with no legal path left; stop "
            "with a justified explanation instead of guessing",
        )

    @staticmethod
    def _crop(
        observation: WorldObservation | None, *, kind: RecoveryKind
    ) -> Region | None:
        if kind is not RecoveryKind.ZOOM_CROP:
            return None
        if observation is None:
            return None
        display = observation.display_region()
        width = max(1.0, display.width * 0.5)
        height = max(1.0, display.height * 0.5)
        return Region(
            x=display.x + (display.width - width) / 2.0,
            y=display.y + (display.height - height) / 2.0,
            width=width,
            height=height,
        )

    # -- construction ---------------------------------------------------

    def _action(
        self,
        *,
        kind: RecoveryKind,
        history: tuple[StepHistoryEntry, ...],
        latest_outcome: Outcome,
        rationale: str,
        question: str | None = None,
        crop: Region | None = None,
        replan_hint: str | None = None,
        attempt: int = 0,
    ) -> RecoveryAction:
        if kind is RecoveryKind.ASK_USER and not question:
            raise OperatorProtocolError("ask_user recovery requires a question")
        if kind is RecoveryKind.ZOOM_CROP and crop is None:
            raise OperatorProtocolError("zoom_crop recovery requires a crop")
        refs: list[str] = [f"outcome:{latest_outcome.outcome_id}"]
        dispatch_id = latest_outcome.dispatch_id
        if not is_absent(dispatch_id):
            refs.append(f"dispatch:{dispatch_id}")
        for entry in history[-3:]:
            refs.append(f"history:{entry.step_id}")
        digest = hashlib.sha256(
            (
                f"{kind.value}:{attempt}:{rationale}:"
                + ",".join(entry.proposal_id for entry in history[-3:])
            ).encode()
        ).hexdigest()[:24]
        return RecoveryAction(
            recovery_id=f"recovery-{digest}",
            kind=kind,
            rationale=rationale,
            evidence_refs=tuple(dict.fromkeys(refs)),
            question=question,
            crop=crop,
            replan_hint=replan_hint,
            attempt=attempt,
        )


__all__ = [
    "DEFAULT_RECOVERY_CONFIG",
    "FAILURES_BEFORE_SWITCH",
    "RECOVERY_VERSION",
    "RecoveryConfig",
    "RecoveryConfigError",
    "StructuredRecoveryAdvisor",
    "TransitionRecord",
    "failure_streak",
    "repeated_proposal",
    "transition_key",
    "unchanged_observation",
]
