"""Crash-safe long-horizon checkpoints and restart reconciliation (ticket M4·2).

This module gives the M2 operator a durable, integrity-protected progress ledger
without changing the frozen M2·1 controller/state-machine seam:

* :class:`CheckpointManager` writes one canonical JSON checkpoint with atomic
  write-fsync-rename on committed progress after every verified milestone and
  immediately before consequential actions, and mirrors each checkpoint as an
  append-only M0·3 evidence-store event.
* Every checkpoint records the run/generation/operator state, verified and
  unresolved ledger entries, remaining budget, active scope, last observation
  identity, the in-flight dispatch id, one of the five exact dispatch durability
  phases and a SHA-256 integrity digest over the canonical JSON body.
* :meth:`CheckpointManager.reconcile_on_restart` reloads the latest valid
  checkpoint, surfaces every durable unresolved intent from the evidence store,
  re-observes the live surface, rejects stale target matches (the same label in
  a different window, display or geometry epoch is a *different* target) and
  returns a structured :class:`ReconciliationSummary` ready for L0/L2 display.
* :class:`ResumeConfirmation` is an explicit, fresh user confirmation bound to
  the fresh observation hash, fresh generation and checkpoint sequence. No
  uncertain action is ever replayed automatically; the resumed decision blocks
  every unresolved dispatch id from replay.

The instrumentation wrappers (:class:`CheckpointRecorder`) are optional adapters
around the existing controller collaborators. They never hold an actuator and
never import evaluator ground truth.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from pip_core.operator.context import AssembledContext
from pip_core.operator.controller import OperatorController, OperatorState
from pip_core.operator.ledger import (
    LedgerEntry,
    LedgerError,
    LedgerEvidence,
    LedgerStatus,
    ProgressLedger,
)
from pip_core.operator.policy import PolicyGate, PolicyScope
from pip_core.operator.protocols import (
    ApprovalConsumption,
    ApprovalRequest,
    BudgetSnapshot,
    CancellationToken,
    DecisionEngineProtocol,
    DecisionResult,
    FocusSnapshot,
    OutcomeVerifierProtocol,
    WorldAdapterProtocol,
    WorldObservation,
    WorldScopeSnapshot,
    WorldStepResult,
    monotonic_ms,
)
from pip_core.schemas import (
    ActionType,
    ApprovalGrant,
    EventType,
    JsonValue,
    Outcome,
    OutcomeVerdict,
    PerceptionChannel,
    PolicyDecision,
    PolicyVerdict,
    Proposal,
    Region,
    StrictModel,
    TrustLabel,
    resolved_text,
)
from pip_core.store import EvidenceStore, EvidenceStoreError
from pip_core.store.errors import UnknownRunError

CHECKPOINT_SCHEMA_VERSION = "m4.2.checkpoint.v1"
"""Schema version of the canonical on-disk checkpoint record."""

RESUME_SCHEMA_VERSION = "m4.2.resume.v1"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_RUN_RE = re.compile(r"[^A-Za-z0-9_.-]+")

_CONSEQUENTIAL_ACTIONS = frozenset(
    {
        ActionType.CLICK,
        ActionType.DOUBLE_CLICK,
        ActionType.RIGHT_CLICK,
        ActionType.MOVE,
        ActionType.DRAG,
        ActionType.SCROLL,
        ActionType.TYPE_TEXT,
        ActionType.KEY_PRESS,
        ActionType.HOTKEY,
    }
)

_AX_LINE = re.compile(
    r'name="(?P<name>.*?)".*id=(?P<id>\S+)$'
)
_OCR_LINE = re.compile(
    r'^text="(?P<text>.*?)" x=(?P<x>-?[\d.]+) y=(?P<y>-?[\d.]+) '
    r"w=(?P<w>[\d.]+) h=(?P<h>[\d.]+)"
)


class CheckpointError(RuntimeError):
    """Base checkpoint/reconciliation failure."""


class CheckpointIntegrityError(CheckpointError):
    """A checkpoint file failed its schema or SHA-256 integrity digest check."""


class CheckpointNotFoundError(CheckpointError):
    """No checkpoint exists for the requested run/sequence."""


class CheckpointWriteError(CheckpointError):
    """A durable checkpoint write or evidence-store mirror failed."""


class ResumeConfirmationError(CheckpointError, ValueError):
    """A resume confirmation was not an explicit fresh user confirmation."""


class ResumeRejectedError(CheckpointError):
    """A resume confirmation did not match the fresh reconciliation summary."""


class DuplicateUnresolvedActionError(CheckpointError):
    """A dispatch id already marked unresolved was about to be posted again."""


class DispatchPhase(StrEnum):
    """Exact durability phase of an in-flight action."""

    NONE = "none"
    BEFORE_INTENT = "before_intent"
    AFTER_INTENT_BEFORE_POST = "after_intent_before_post"
    AFTER_POST_BEFORE_ACK = "after_post_before_ack"
    AFTER_VERIFY_BEFORE_COMMIT = "after_verify_before_commit"


class CheckpointKind(StrEnum):
    """Why a checkpoint was written."""

    VERIFIED_MILESTONE = "verified_milestone"
    PRE_CONSEQUENTIAL_ACTION = "pre_consequential_action"
    STATE_BOUNDARY = "state_boundary"


class CrashPoint(StrEnum):
    """Every injected crash state and critical durability boundary."""

    OBSERVING = "observing"
    REASONING = "reasoning"
    REVIEWING = "reviewing"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    BEFORE_DURABLE_INTENT = "before_intent"
    AFTER_INTENT_BEFORE_POST = "after_intent_before_post"
    AFTER_POST_BEFORE_ACK = "after_post_before_ack"
    AFTER_VERIFY_BEFORE_COMMIT = "after_verify_before_commit"


class SafeNextChoiceKind(StrEnum):
    """Safe next moves after reconciliation."""

    REOBSERVE = "reobserve"
    CONFIRM_RESUME = "confirm_resume"
    ABORT = "abort"


class SimulatedEngineCrash(BaseException):
    """Process-death fault injection.

    Deliberately a :class:`BaseException` so the controller's broad
    ``except Exception`` handlers do not swallow a simulated engine kill.
    """

    def __init__(self, crash_point: CrashPoint, operator_state: str, detail: str = "") -> None:
        self.crash_point = crash_point
        self.operator_state = operator_state
        self.detail = detail
        message = f"simulated engine crash at {crash_point.value} ({operator_state})"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)


@dataclass
class CrashInjector:
    """Deterministic single-shot crash injector at a named crash point."""

    target: CrashPoint | None = None
    triggered: bool = False
    visited: list[CrashPoint] = field(default_factory=list)

    def hit(
        self,
        point: CrashPoint,
        *,
        operator_state: OperatorState | str,
        detail: str = "",
    ) -> None:
        """Record ``point`` and raise :class:`SimulatedEngineCrash` when targeted."""

        self.visited.append(point)
        if self.target is point and not self.triggered:
            self.triggered = True
            state_value = (
                operator_state.value
                if isinstance(operator_state, OperatorState)
                else operator_state
            )
            raise SimulatedEngineCrash(point, state_value, detail)


# --------------------------------------------------------------------------- #
# Canonical checkpoint records
# --------------------------------------------------------------------------- #


class CheckpointLedgerEntry(StrictModel):
    """JSON-safe serialization of one :class:`LedgerEntry`."""

    entry_id: str = Field(min_length=1, max_length=64)
    subgoal: str = Field(min_length=1, max_length=2000)
    status: LedgerStatus
    verdict: OutcomeVerdict
    step_id: str = Field(min_length=1, max_length=64)
    observation_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    observation_id: str | None = Field(default=None, max_length=64)
    dispatch_id: str | None = Field(default=None, max_length=64)
    target_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    payload_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    evidence_refs: tuple[str, ...] = ()
    recorded_at_ms: int = Field(ge=0)
    compacted_entry_ids: tuple[str, ...] = ()
    preserved_evidence_refs: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _status_matches_verdict(self) -> CheckpointLedgerEntry:
        if self.status is LedgerStatus.VERIFIED and self.verdict is not OutcomeVerdict.CONFIRMED:
            raise ValueError("a verified checkpoint ledger entry needs a confirmed verdict")
        if self.status is LedgerStatus.UNRESOLVED and self.verdict is not OutcomeVerdict.UNKNOWN:
            raise ValueError("an unresolved checkpoint ledger entry needs an unknown verdict")
        return self

    @classmethod
    def from_ledger_entry(cls, entry: LedgerEntry) -> CheckpointLedgerEntry:
        """Serialize one ledger entry."""

        evidence = entry.evidence
        return cls(
            entry_id=entry.entry_id,
            subgoal=entry.subgoal,
            status=entry.status,
            verdict=evidence.outcome_verdict,
            step_id=evidence.step_id,
            observation_hash=evidence.observation_hash,
            observation_id=evidence.observation_id,
            dispatch_id=evidence.dispatch_id,
            target_hash=evidence.target_hash,
            payload_hash=evidence.payload_hash,
            evidence_refs=tuple(evidence.evidence_refs),
            recorded_at_ms=entry.recorded_at_ms,
            compacted_entry_ids=tuple(entry.compacted_entry_ids),
            preserved_evidence_refs=tuple(entry.preserved_evidence_refs),
        )

    def to_ledger_entry(self) -> LedgerEntry:
        """Reconstruct the ledger entry for a restarted :class:`ProgressLedger`."""

        evidence = LedgerEvidence(
            step_id=self.step_id,
            outcome_verdict=self.verdict,
            observation_hash=self.observation_hash,
            observation_id=self.observation_id,
            dispatch_id=self.dispatch_id,
            target_hash=self.target_hash,
            payload_hash=self.payload_hash,
            evidence_refs=tuple(self.evidence_refs),
        )
        return LedgerEntry(
            entry_id=self.entry_id,
            subgoal=self.subgoal,
            status=self.status,
            evidence=evidence,
            recorded_at_ms=self.recorded_at_ms,
            compacted_entry_ids=tuple(self.compacted_entry_ids),
            preserved_evidence_refs=tuple(self.preserved_evidence_refs),
        )


class CheckpointBudget(StrictModel):
    """Remaining run budget persisted in a checkpoint."""

    max_actions: int = Field(ge=1)
    actions_remaining: int = Field(ge=0)
    max_duration_ms: int = Field(ge=1)
    duration_remaining_ms: int = Field(ge=0)
    exhausted: bool = False
    exhausted_reason: str | None = Field(default=None, max_length=64)

    @classmethod
    def from_snapshot(cls, snapshot: BudgetSnapshot) -> CheckpointBudget:
        return cls(
            max_actions=snapshot.max_actions,
            actions_remaining=snapshot.actions_remaining,
            max_duration_ms=snapshot.max_duration_ms,
            duration_remaining_ms=snapshot.duration_remaining_ms,
            exhausted=snapshot.exhausted,
            exhausted_reason=snapshot.exhausted_reason,
        )

    def to_snapshot(self) -> BudgetSnapshot:
        return BudgetSnapshot(
            max_actions=self.max_actions,
            actions_remaining=self.actions_remaining,
            max_duration_ms=self.max_duration_ms,
            duration_remaining_ms=self.duration_remaining_ms,
            exhausted=self.exhausted,
            exhausted_reason=self.exhausted_reason,
        )


class CheckpointScope(StrictModel):
    """Active, revocable execution scope persisted in a checkpoint."""

    scope_id: str = Field(min_length=1, max_length=64)
    allowed_display_ids: tuple[str, ...] = ()
    allowed_window_ids: tuple[str, ...] = ()
    active_display_id: str | None = Field(default=None, max_length=64)
    scoped_window_id: str | None = Field(default=None, max_length=64)
    window_title: str | None = Field(default=None, max_length=300)

    @classmethod
    def from_policy_scope(
        cls,
        scope: PolicyScope,
        *,
        observation: WorldObservation | None = None,
    ) -> CheckpointScope:
        display_id: str | None = None
        window_id: str | None = None
        title: str | None = None
        if observation is not None:
            display_id = observation.active_display_id
            window_id = observation.scoped_window_id
            if window_id is not None:
                title = observation.window_title(window_id)
        return cls(
            scope_id=scope.scope_id,
            allowed_display_ids=tuple(scope.allowed_display_ids),
            allowed_window_ids=tuple(scope.allowed_window_ids),
            active_display_id=display_id,
            scoped_window_id=window_id,
            window_title=title,
        )


class TargetIdentity(StrictModel):
    """Identity of the exact target: label plus window/display/geometry binding."""

    label: str | None = Field(default=None, max_length=300)
    window_id: str | None = Field(default=None, max_length=64)
    window_title: str | None = Field(default=None, max_length=300)
    display_id: str | None = Field(default=None, max_length=64)
    geometry_epoch: int | None = Field(default=None, ge=0)
    bounds: Region | None = None

    def has_identity(self) -> bool:
        return any(
            value is not None
            for value in (
                self.label,
                self.window_id,
                self.display_id,
                self.geometry_epoch,
                self.bounds,
            )
        )


class PendingActionRecord(StrictModel):
    """The exact in-flight consequential action captured by a checkpoint."""

    step_id: str = Field(min_length=1, max_length=64)
    proposal_id: str | None = Field(default=None, max_length=64)
    dispatch_id: str | None = Field(default=None, max_length=64)
    action_type: ActionType
    subgoal: str = Field(min_length=1, max_length=2000)
    target_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    payload_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    observation_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    observation_id: str | None = Field(default=None, max_length=64)
    after_observation_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    target: TargetIdentity | None = None
    outcome_verdict: OutcomeVerdict | None = None


class ProgressCheckpoint(StrictModel):
    """One canonical, integrity-protected progress-ledger checkpoint."""

    schema_version: str = CHECKPOINT_SCHEMA_VERSION
    run_id: str = Field(min_length=1, max_length=64)
    checkpoint_seq: int = Field(ge=1)
    generation: int = Field(ge=0)
    operator_state: OperatorState
    verified_ledger_entries: tuple[CheckpointLedgerEntry, ...] = ()
    unresolved_ledger_entries: tuple[CheckpointLedgerEntry, ...] = ()
    blocked_dispatch_ids: tuple[str, ...] = ()
    remaining_budget: CheckpointBudget
    active_scope: CheckpointScope
    last_observation_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    last_observation_id: str | None = Field(default=None, max_length=64)
    last_geometry_epoch: int | None = Field(default=None, ge=0)
    last_window_id: str | None = Field(default=None, max_length=64)
    last_display_id: str | None = Field(default=None, max_length=64)
    in_flight_dispatch_id: str | None = Field(default=None, max_length=64)
    dispatch_phase: DispatchPhase = DispatchPhase.NONE
    pending_action: PendingActionRecord | None = None
    kind: CheckpointKind = CheckpointKind.VERIFIED_MILESTONE
    note: str = Field(default="", max_length=500)
    created_at_ms: int = Field(ge=0)
    integrity_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _phase_consistency(self) -> ProgressCheckpoint:
        if self.dispatch_phase is DispatchPhase.NONE:
            if self.in_flight_dispatch_id is not None:
                raise ValueError("dispatch_phase none cannot carry an in-flight dispatch id")
            if self.pending_action is not None:
                raise ValueError("dispatch_phase none cannot carry a pending action")
        else:
            if self.pending_action is None:
                raise ValueError("an in-flight dispatch phase requires a pending action")
            if (
                self.dispatch_phase is not DispatchPhase.BEFORE_INTENT
                and self.in_flight_dispatch_id is None
            ):
                raise ValueError(
                    "dispatch phases after durable intent require an in-flight dispatch id"
                )
        return self

    def body_dict(self) -> dict[str, JsonValue]:
        """Canonical JSON body without the integrity digest."""

        data = self.model_dump(mode="json")
        data.pop("integrity_digest", None)
        if not data.get("blocked_dispatch_ids"):
            # Preserve digest compatibility with pre-blocked-id checkpoints.
            data.pop("blocked_dispatch_ids", None)
        return data

    def verify_integrity(self) -> None:
        """Raise :class:`CheckpointIntegrityError` on any body tampering."""

        expected = _digest_body(self.body_dict())
        if self.integrity_digest != expected:
            raise CheckpointIntegrityError(
                f"checkpoint {self.run_id!r} seq {self.checkpoint_seq} failed its "
                "SHA-256 integrity digest"
            )

    def canonical_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )


def _digest_body(body: dict[str, JsonValue]) -> str:
    payload = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_hex64(value: str | None, field_name: str) -> None:
    if value is not None and not _HEX64.match(value):
        raise CheckpointError(f"{field_name} must be a lowercase SHA-256 digest")


def _safe_run_token(run_id: str) -> str:
    cleaned = _SAFE_RUN_RE.sub("_", run_id)[:48] or "run"
    suffix = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:8]
    return f"{cleaned}-{suffix}"


# --------------------------------------------------------------------------- #
# Reconciliation records
# --------------------------------------------------------------------------- #


class TargetIdentityMatch(StrictModel):
    """Result of comparing a persisted target identity with a fresh capture."""

    applicable: bool
    matched: bool
    reason: str = Field(min_length=1, max_length=500)
    stale_target_rejected: bool
    same_label_seen: bool = False
    same_label_window_ids: tuple[str, ...] = ()
    same_label_display_ids: tuple[str, ...] = ()
    window_changed: bool = False
    display_changed: bool = False
    geometry_epoch_changed: bool = False
    prior_window_id: str | None = None
    prior_display_id: str | None = None
    prior_geometry_epoch: int | None = None
    fresh_window_id: str | None = None
    fresh_display_id: str | None = None
    fresh_geometry_epoch: int | None = None


def verify_target_identity(
    prior: TargetIdentity | None,
    fresh: WorldObservation,
) -> TargetIdentityMatch:
    """Compare a persisted target identity with a fresh observation.

    A match requires the scoped window id, active display id and geometry epoch
    to be unchanged. The same label appearing in another window, display or
    geometry epoch is explicitly a *different* target and rejects the stale
    match.
    """

    fresh_window_id = fresh.scoped_window_id
    fresh_display_id = fresh.active_display_id
    fresh_epoch = fresh.geometry_epoch
    if prior is None or not prior.has_identity():
        return TargetIdentityMatch(
            applicable=False,
            matched=True,
            reason="no prior target identity was recorded",
            stale_target_rejected=False,
            fresh_window_id=fresh_window_id,
            fresh_display_id=fresh_display_id,
            fresh_geometry_epoch=fresh_epoch,
        )
    window_changed = prior.window_id is not None and prior.window_id != fresh_window_id
    display_changed = (
        prior.display_id is not None and prior.display_id != fresh_display_id
    )
    epoch_changed = (
        prior.geometry_epoch is not None and prior.geometry_epoch != fresh_epoch
    )
    label = prior.label
    same_label_windows: list[str] = []
    same_label_displays: list[str] = []
    same_label_seen = False
    if label:
        for window in fresh.observation.windows:
            title = resolved_text(window.title)
            if title == label:
                same_label_seen = True
                same_label_windows.append(window.window_id)
        fresh_title = (
            fresh.window_title(fresh_window_id) if fresh_window_id is not None else None
        )
        if fresh_title == label:
            same_label_seen = True
            if fresh_window_id is not None and fresh_window_id not in same_label_windows:
                same_label_windows.append(fresh_window_id)
        if fresh_display_id is not None and same_label_seen:
            same_label_displays.append(fresh_display_id)
    reasons: list[str] = []
    if window_changed:
        reasons.append(
            f"window changed ({prior.window_id!r} -> {fresh_window_id!r})"
        )
    if display_changed:
        reasons.append(
            f"display changed ({prior.display_id!r} -> {fresh_display_id!r})"
        )
    if epoch_changed:
        reasons.append(
            f"geometry epoch changed ({prior.geometry_epoch} -> {fresh_epoch})"
        )
    if reasons and same_label_seen:
        reasons.append(
            "the same label in a different window/display/geometry epoch is a different target"
        )
    matched = not reasons
    reason = (
        "fresh capture matches the persisted target identity"
        if matched
        else "; ".join(reasons)
    )
    return TargetIdentityMatch(
        applicable=True,
        matched=matched,
        reason=reason[:500],
        stale_target_rejected=not matched,
        same_label_seen=same_label_seen,
        same_label_window_ids=tuple(same_label_windows),
        same_label_display_ids=tuple(same_label_displays),
        window_changed=window_changed,
        display_changed=display_changed,
        geometry_epoch_changed=epoch_changed,
        prior_window_id=prior.window_id,
        prior_display_id=prior.display_id,
        prior_geometry_epoch=prior.geometry_epoch,
        fresh_window_id=fresh_window_id,
        fresh_display_id=fresh_display_id,
        fresh_geometry_epoch=fresh_epoch,
    )


class UnresolvedAction(StrictModel):
    """One durable action whose effect is uncertain after a crash/restart."""

    dispatch_id: str = Field(min_length=1, max_length=64)
    step_id: str | None = Field(default=None, max_length=64)
    proposal_id: str | None = Field(default=None, max_length=64)
    action_type: ActionType | None = None
    subgoal: str = Field(min_length=1, max_length=2000)
    dispatch_phase: DispatchPhase
    reason: str = Field(min_length=1, max_length=200)
    target: TargetIdentity | None = None
    target_identity_matched: bool = True
    target_mismatch_reason: str | None = Field(default=None, max_length=500)
    target_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    payload_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    observation_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    after_observation_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    outcome_verdict: OutcomeVerdict | None = None
    evidence_source: Literal["checkpoint", "evidence_store", "ledger", "multiple"] = (
        "checkpoint"
    )
    auto_replay_permitted: bool = False
    requires_user_reconciliation: bool = True


class SafeNextChoice(StrictModel):
    """One safe next choice offered to the user before resuming."""

    choice: SafeNextChoiceKind
    label: str = Field(min_length=1, max_length=120)
    detail: str = Field(min_length=1, max_length=500)
    requires_user_confirmation: bool
    enabled: bool = True


class ReconciliationSummary(StrictModel):
    """Structured restart reconciliation ready for L0/L2 display."""

    schema_version: str = RESUME_SCHEMA_VERSION
    run_id: str = Field(min_length=1, max_length=64)
    checkpoint_seq: int = Field(ge=1)
    prior_operator_state: OperatorState
    prior_dispatch_phase: DispatchPhase
    prior_generation: int = Field(ge=0)
    confirmed_ledger_entries: tuple[CheckpointLedgerEntry, ...] = ()
    unresolved_ledger_entries: tuple[CheckpointLedgerEntry, ...] = ()
    unresolved_actions: tuple[UnresolvedAction, ...] = ()
    remaining_budget: CheckpointBudget
    active_scope: CheckpointScope
    target_window_drift: bool
    target_drift_warning: str | None = Field(default=None, max_length=1000)
    target_identity_match: TargetIdentityMatch
    fresh_observation_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    fresh_observation_id: str = Field(min_length=1, max_length=64)
    fresh_geometry_epoch: int = Field(ge=0)
    fresh_window_id: str | None = Field(default=None, max_length=64)
    fresh_window_title: str | None = Field(default=None, max_length=300)
    fresh_display_id: str | None = Field(default=None, max_length=64)
    fresh_generation: int = Field(ge=0)
    safe_next_choices: tuple[SafeNextChoice, ...] = ()
    clean_milestone_resume: bool
    requires_resume_confirmation: bool = True
    auto_replay_permitted: bool = False
    auto_resume_performed: bool = False

    @property
    def confirmed_step_count(self) -> int:
        """Number of verified progress entries reloaded."""

        return len(self.confirmed_ledger_entries)

    @property
    def unresolved_count(self) -> int:
        """Number of uncertain actions awaiting reconciliation."""

        return len(self.unresolved_actions)

    def ledger(self) -> ProgressLedger:
        """Reconstruct the progress ledger (confirmed + unresolved entries)."""

        entries = [
            entry.to_ledger_entry()
            for entry in (*self.confirmed_ledger_entries, *self.unresolved_ledger_entries)
        ]
        return ProgressLedger(entries=entries)

    def render_l0(self) -> str:
        """Compact L0 status chip text: confirmed vs unresolved at a glance."""

        parts = [f"{self.confirmed_step_count} confirmed"]
        if self.unresolved_actions:
            parts.append(f"{len(self.unresolved_actions)} unresolved")
        else:
            parts.append("no unresolved actions")
        if self.target_window_drift:
            parts.append("target window changed")
        parts.append(f"{self.remaining_budget.actions_remaining} actions left")
        return " · ".join(parts)

    def render_l2(self) -> str:
        """Detailed L2 drawer text with evidence, unresolved details and choices."""

        lines = [
            f"Run {self.run_id} · checkpoint #{self.checkpoint_seq} "
            f"({self.prior_operator_state.value}, generation {self.prior_generation})",
            f"Remaining budget: {self.remaining_budget.actions_remaining}/"
            f"{self.remaining_budget.max_actions} actions, "
            f"{self.remaining_budget.duration_remaining_ms} ms",
            "Confirmed progress:",
        ]
        if not self.confirmed_ledger_entries:
            lines.append("- none yet")
        for entry in self.confirmed_ledger_entries:
            lines.append(
                f"- {entry.subgoal} (step={entry.step_id}, "
                f"dispatch={entry.dispatch_id or 'none'})"
            )
        lines.append("Unresolved actions (never auto-replayed):")
        if not self.unresolved_actions:
            lines.append("- none")
        for action in self.unresolved_actions:
            label = action.target.label if action.target and action.target.label else "target"
            action_name = (
                action.action_type.value if action.action_type else "unknown"
            )
            lines.append(
                f"- {action.dispatch_id}: {action_name} on {label} · "
                f"phase={action.dispatch_phase.value} · {action.reason}"
            )
            if not action.target_identity_matched:
                mismatch = action.target_mismatch_reason or "identity changed"
                lines.append(f"  stale target rejected: {mismatch}")
        if self.target_drift_warning:
            lines.append(f"Warning: {self.target_drift_warning}")
        lines.append("Safe next choices:")
        for choice in self.safe_next_choices:
            flag = "enabled" if choice.enabled else "disabled"
            confirm = (
                " (requires fresh user confirmation)"
                if choice.requires_user_confirmation
                else ""
            )
            lines.append(f"- {choice.choice.value}: {choice.detail} [{flag}]{confirm}")
        return "\n".join(lines)


class ResumeConfirmation(StrictModel):
    """Explicit user confirmation bound to the fresh observation and generation."""

    schema_version: str = RESUME_SCHEMA_VERSION
    run_id: str = Field(min_length=1, max_length=64)
    checkpoint_seq: int = Field(ge=1)
    generation: int = Field(ge=0)
    observation_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    user_confirmed: bool = True
    origin: Literal["native_shell_confirm", "keyboard_confirm"] = "keyboard_confirm"
    origin_trust: TrustLabel = TrustLabel.USER
    confirmed_at_ms: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _must_be_explicit_user_confirmation(self) -> ResumeConfirmation:
        if self.user_confirmed is not True:
            raise ValueError("resume requires user_confirmed=True")
        if self.origin_trust is not TrustLabel.USER:
            raise ValueError("resume requires an explicit user confirmation origin")
        if self.origin not in {"native_shell_confirm", "keyboard_confirm"}:
            raise ValueError("resume requires a user confirmation path")
        return self


class ResumeDecision(StrictModel):
    """Result of validating a fresh user resume confirmation."""

    schema_version: str = RESUME_SCHEMA_VERSION
    run_id: str = Field(min_length=1, max_length=64)
    checkpoint_seq: int = Field(ge=1)
    generation: int = Field(ge=0)
    observation_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    resumed: bool = True
    next_state: OperatorState = OperatorState.OBSERVING
    auto_replay_permitted: bool = False
    replay_blocked_dispatch_ids: tuple[str, ...] = ()
    unresolved_action_count: int = Field(ge=0)
    reobserve_required: bool = True
    confirmed_progress_count: int = Field(ge=0)
    remaining_budget: CheckpointBudget
    reason: str = Field(min_length=1, max_length=500)


# --------------------------------------------------------------------------- #
# Manager
# --------------------------------------------------------------------------- #


class CheckpointManager:
    """Atomic JSON checkpoints mirrored into the M0·3 evidence store."""

    def __init__(
        self,
        directory: Path | str,
        *,
        store: EvidenceStore | None = None,
        fsync: bool = True,
        clock: Callable[[], int] = monotonic_ms,
    ) -> None:
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)
        self._store = store
        self._fsync = fsync
        self._clock = clock
        self._lock = threading.RLock()
        self._seq_by_run: dict[str, int] = {}
        self._consumed_resumes: set[tuple[str, int, str]] = set()
        self._blocked_by_run: dict[str, set[str]] = {}

    @property
    def directory(self) -> Path:
        """Directory holding this manager's canonical checkpoint files."""

        return self._directory

    @property
    def store(self) -> EvidenceStore | None:
        """Durable evidence store mirror, when configured."""

        return self._store

    # -- paths ---------------------------------------------------------

    def _prefix(self, run_id: str) -> str:
        return f"checkpoint-{_safe_run_token(run_id)}-"

    def _path_for(self, run_id: str, seq: int) -> Path:
        return self._directory / f"{self._prefix(run_id)}{seq:06d}.json"

    def _scan_sequences(self, run_id: str) -> list[int]:
        prefix = self._prefix(run_id)
        sequences: list[int] = []
        if not self._directory.is_dir():
            return sequences
        for path in self._directory.iterdir():
            if not path.is_file() or not path.name.startswith(prefix):
                continue
            if not path.name.endswith(".json"):
                continue
            suffix = path.name[len(prefix) : -len(".json")]
            if suffix.isdigit():
                sequences.append(int(suffix))
        return sorted(sequences)

    def _next_seq_locked(self, run_id: str) -> int:
        if run_id not in self._seq_by_run:
            sequences = self._scan_sequences(run_id)
            self._seq_by_run[run_id] = sequences[-1] if sequences else 0
        return self._seq_by_run[run_id] + 1

    def cleanup_temp_files(self, run_id: str | None = None) -> int:
        """Remove stale temp files left by an interrupted atomic write."""

        removed = 0
        with self._lock:
            if not self._directory.is_dir():
                return 0
            for path in self._directory.iterdir():
                if not path.is_file() or not path.name.endswith(".tmp"):
                    continue
                if run_id is not None and not path.name.startswith(self._prefix(run_id)):
                    continue
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    continue
        return removed

    # -- writing -------------------------------------------------------

    def save(
        self,
        *,
        run_id: str,
        generation: int,
        operator_state: OperatorState,
        remaining_budget: CheckpointBudget,
        active_scope: CheckpointScope,
        verified_ledger_entries: Sequence[CheckpointLedgerEntry] = (),
        unresolved_ledger_entries: Sequence[CheckpointLedgerEntry] = (),
        last_observation_hash: str | None = None,
        last_observation_id: str | None = None,
        last_geometry_epoch: int | None = None,
        last_window_id: str | None = None,
        last_display_id: str | None = None,
        in_flight_dispatch_id: str | None = None,
        dispatch_phase: DispatchPhase = DispatchPhase.NONE,
        pending_action: PendingActionRecord | None = None,
        kind: CheckpointKind = CheckpointKind.VERIFIED_MILESTONE,
        note: str = "",
        blocked_dispatch_ids: Sequence[str] = (),
    ) -> ProgressCheckpoint:
        """Atomically persist one checkpoint and mirror it into the store."""

        if not run_id:
            raise CheckpointError("run_id cannot be empty")
        if generation < 0:
            raise CheckpointError("generation cannot be negative")
        if last_geometry_epoch is not None and last_geometry_epoch < 0:
            raise CheckpointError("geometry epoch cannot be negative")
        _require_hex64(last_observation_hash, "last_observation_hash")
        if pending_action is not None and pending_action.dispatch_id is not None:
            if in_flight_dispatch_id is None:
                in_flight_dispatch_id = pending_action.dispatch_id
            elif in_flight_dispatch_id != pending_action.dispatch_id:
                raise CheckpointError(
                    "in_flight_dispatch_id must match the pending action dispatch id"
                )
        if dispatch_phase is DispatchPhase.NONE:
            if in_flight_dispatch_id is not None or pending_action is not None:
                raise CheckpointError("dispatch_phase none cannot carry an in-flight action")
        elif pending_action is None:
            raise CheckpointError("an in-flight dispatch phase requires a pending action")
        elif (
            dispatch_phase is not DispatchPhase.BEFORE_INTENT
            and in_flight_dispatch_id is None
        ):
            raise CheckpointError(
                "a dispatch phase after durable intent requires an in-flight dispatch id"
            )
        with self._lock:
            seq = self._next_seq_locked(run_id)
            merged_blocked = tuple(
                sorted(
                    {
                        str(item)
                        for item in (
                            *blocked_dispatch_ids,
                            *self._blocked_by_run.get(run_id, set()),
                        )
                        if str(item)
                    }
                )
            )
            body = ProgressCheckpoint(
                schema_version=CHECKPOINT_SCHEMA_VERSION,
                run_id=run_id,
                checkpoint_seq=seq,
                generation=generation,
                operator_state=operator_state,
                verified_ledger_entries=tuple(verified_ledger_entries),
                unresolved_ledger_entries=tuple(unresolved_ledger_entries),
                blocked_dispatch_ids=merged_blocked,
                remaining_budget=remaining_budget,
                active_scope=active_scope,
                last_observation_hash=last_observation_hash,
                last_observation_id=last_observation_id,
                last_geometry_epoch=last_geometry_epoch,
                last_window_id=last_window_id,
                last_display_id=last_display_id,
                in_flight_dispatch_id=in_flight_dispatch_id,
                dispatch_phase=dispatch_phase,
                pending_action=pending_action,
                kind=kind,
                note=note,
                created_at_ms=max(0, self._clock()),
                integrity_digest="0" * 64,
            )
            digest = _digest_body(body.body_dict())
            checkpoint = body.model_copy(update={"integrity_digest": digest})
            self._write_atomic(self._path_for(run_id, seq), checkpoint.canonical_json())
            self._seq_by_run[run_id] = seq
            self._blocked_by_run.setdefault(run_id, set()).update(merged_blocked)
            if self._store is not None:
                self._mirror_event(checkpoint)
            return checkpoint

    def _write_atomic(self, path: Path, payload: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd: int | None = None
        tmp_name: str | None = None
        try:
            tmp_fd, tmp_name = tempfile.mkstemp(
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=str(path.parent),
            )
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as handle:
                tmp_fd = None
                handle.write(payload)
                handle.write("\n")
                handle.flush()
                if self._fsync:
                    os.fsync(handle.fileno())
            os.replace(tmp_name, path)
            tmp_name = None
            if self._fsync:
                directory_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        except OSError as exc:
            raise CheckpointWriteError(
                f"failed to write checkpoint {path.name!r}: {exc}"
            ) from exc
        finally:
            if tmp_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(tmp_fd)
            if tmp_name is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)

    def _mirror_event(self, checkpoint: ProgressCheckpoint) -> None:
        store = self._store
        if store is None:
            return
        step_id = (
            checkpoint.pending_action.step_id
            if checkpoint.pending_action is not None
            else None
        )
        payload: dict[str, JsonValue] = {
            "kind": "checkpoint_saved",
            "schema_version": checkpoint.schema_version,
            "checkpoint_seq": checkpoint.checkpoint_seq,
            "checkpoint_kind": checkpoint.kind.value,
            "operator_state": checkpoint.operator_state.value,
            "dispatch_phase": checkpoint.dispatch_phase.value,
            "in_flight_dispatch_id": checkpoint.in_flight_dispatch_id,
            "integrity_digest": checkpoint.integrity_digest,
        }
        try:
            store.append_event(
                checkpoint.run_id,
                EventType.CONFIG_APPLIED,
                payload,
                step_id=step_id,
                generation=checkpoint.generation,
            )
        except EvidenceStoreError as exc:
            raise CheckpointWriteError(
                f"evidence store mirror failed for checkpoint "
                f"{checkpoint.checkpoint_seq}: {exc}"
            ) from exc

    # -- loading -------------------------------------------------------

    def load_latest(self, run_id: str) -> ProgressCheckpoint | None:
        """Load the highest-sequence valid checkpoint, or ``None``."""

        with self._lock:
            sequences = self._scan_sequences(run_id)
            if not sequences:
                return None
            checkpoint = self.load(run_id, sequences[-1])
            self._seq_by_run[run_id] = max(
                self._seq_by_run.get(run_id, 0), checkpoint.checkpoint_seq
            )
            return checkpoint

    def load(self, run_id: str, seq: int) -> ProgressCheckpoint:
        """Load and integrity-check one specific checkpoint sequence."""

        if seq < 1:
            raise CheckpointNotFoundError("checkpoint sequence must be positive")
        path = self._path_for(run_id, seq)
        if not path.is_file():
            raise CheckpointNotFoundError(
                f"checkpoint {seq} for run {run_id!r} does not exist"
            )
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CheckpointError(f"cannot read checkpoint {path.name!r}: {exc}") from exc
        try:
            checkpoint = ProgressCheckpoint.model_validate_json(raw)
        except Exception as exc:
            raise CheckpointIntegrityError(
                f"checkpoint {path.name!r} is malformed: {exc}"
            ) from exc
        if checkpoint.run_id != run_id:
            raise CheckpointIntegrityError(
                f"checkpoint {path.name!r} names run {checkpoint.run_id!r}, not {run_id!r}"
            )
        if checkpoint.checkpoint_seq != seq:
            raise CheckpointIntegrityError(
                f"checkpoint {path.name!r} sequence disagrees with its filename"
            )
        checkpoint.verify_integrity()
        self._blocked_by_run.setdefault(run_id, set()).update(
            checkpoint.blocked_dispatch_ids
        )
        return checkpoint

    def blocked_dispatch_ids(self, run_id: str) -> tuple[str, ...]:
        """Persisted dispatch ids permanently blocked from replay for a run."""

        with self._lock:
            blocked = set(self._blocked_by_run.get(run_id, set()))
            latest = self.load_latest(run_id)
            if latest is not None:
                blocked.update(latest.blocked_dispatch_ids)
            self._blocked_by_run[run_id] = blocked
            return tuple(sorted(blocked))

    def persist_blocked_dispatch_ids(
        self, run_id: str, dispatch_ids: Sequence[str]
    ) -> tuple[str, ...]:
        """Atomically persist replay-blocked dispatch ids alongside the checkpoint."""

        with self._lock:
            pending = {str(item) for item in dispatch_ids if str(item)}
            existing = set(self.blocked_dispatch_ids(run_id))
            merged = tuple(sorted(existing | pending))
            self._blocked_by_run.setdefault(run_id, set()).update(merged)
            if not merged:
                return ()
            latest = self.load_latest(run_id)
            if latest is None:
                return merged
            if merged == tuple(sorted(set(latest.blocked_dispatch_ids))):
                return merged
            self.save(
                run_id=latest.run_id,
                generation=latest.generation,
                operator_state=latest.operator_state,
                verified_ledger_entries=latest.verified_ledger_entries,
                unresolved_ledger_entries=latest.unresolved_ledger_entries,
                remaining_budget=latest.remaining_budget,
                active_scope=latest.active_scope,
                last_observation_hash=latest.last_observation_hash,
                last_observation_id=latest.last_observation_id,
                last_geometry_epoch=latest.last_geometry_epoch,
                last_window_id=latest.last_window_id,
                last_display_id=latest.last_display_id,
                in_flight_dispatch_id=latest.in_flight_dispatch_id,
                dispatch_phase=latest.dispatch_phase,
                pending_action=latest.pending_action,
                kind=CheckpointKind.STATE_BOUNDARY,
                note="blocked unresolved dispatch ids persisted after resume confirmation",
                blocked_dispatch_ids=merged,
            )
            return merged

    def history(self, run_id: str) -> tuple[ProgressCheckpoint, ...]:
        """Every valid checkpoint for a run in ascending sequence order."""

        with self._lock:
            return tuple(
                self.load(run_id, seq) for seq in self._scan_sequences(run_id)
            )

    # -- reconciliation ------------------------------------------------

    def reconcile_on_restart(
        self,
        run_id: str,
        *,
        world: WorldAdapterProtocol,
        generation: int,
        store: EvidenceStore | None = None,
        checkpoint: ProgressCheckpoint | None = None,
    ) -> ReconciliationSummary:
        """Reload progress, re-observe the surface and surface every uncertainty."""

        if generation < 0:
            raise CheckpointError("generation cannot be negative")
        self.cleanup_temp_files(run_id)
        loaded = checkpoint if checkpoint is not None else self.load_latest(run_id)
        if loaded is None:
            raise CheckpointNotFoundError(
                f"no checkpoint exists for run {run_id!r}"
            )
        loaded.verify_integrity()
        if generation <= loaded.generation:
            raise CheckpointError(
                "restart reconciliation requires a fresh generation greater than "
                f"the checkpoint generation {loaded.generation}"
            )
        evidence_store = store if store is not None else self._store
        store_unresolved: tuple[object, ...] = ()
        if evidence_store is not None:
            try:
                evidence_store.recover(run_id)
                store_unresolved = tuple(evidence_store.unresolved_intents(run_id))
            except UnknownRunError:
                store_unresolved = ()
        fresh = world.observe()
        prior_identity = self._prior_identity(loaded)
        match = verify_target_identity(prior_identity, fresh)
        unresolved_actions = self._merge_unresolved_actions(
            loaded,
            store_unresolved=store_unresolved,
            fresh=fresh,
            fallback_identity=prior_identity,
            fallback_match=match,
        )
        drift_warning: str | None = None
        target_window_drift = False
        if match.applicable and not match.matched:
            target_window_drift = True
            warning = (
                f"Target surface changed since the checkpoint: {match.reason}. "
                "Re-observe and confirm before resuming; stale targets are rejected."
            )
            if match.same_label_window_ids:
                warning += (
                    " Same label seen in window(s) "
                    + ", ".join(match.same_label_window_ids)
                    + "."
                )
            drift_warning = warning[:1000]
        clean = (
            not unresolved_actions
            and not target_window_drift
            and loaded.dispatch_phase
            in {DispatchPhase.NONE, DispatchPhase.BEFORE_INTENT}
        )
        choices = self._safe_next_choices(
            unresolved_count=len(unresolved_actions),
            target_window_drift=target_window_drift,
        )
        return ReconciliationSummary(
            run_id=run_id,
            checkpoint_seq=loaded.checkpoint_seq,
            prior_operator_state=loaded.operator_state,
            prior_dispatch_phase=loaded.dispatch_phase,
            prior_generation=loaded.generation,
            confirmed_ledger_entries=loaded.verified_ledger_entries,
            unresolved_ledger_entries=loaded.unresolved_ledger_entries,
            unresolved_actions=tuple(unresolved_actions),
            remaining_budget=loaded.remaining_budget,
            active_scope=loaded.active_scope,
            target_window_drift=target_window_drift,
            target_drift_warning=drift_warning,
            target_identity_match=match,
            fresh_observation_hash=fresh.observation_hash,
            fresh_observation_id=fresh.observation_id,
            fresh_geometry_epoch=fresh.geometry_epoch,
            fresh_window_id=fresh.scoped_window_id,
            fresh_window_title=(
                fresh.window_title(fresh.scoped_window_id)
                if fresh.scoped_window_id is not None
                else None
            ),
            fresh_display_id=fresh.active_display_id,
            fresh_generation=generation,
            safe_next_choices=choices,
            clean_milestone_resume=clean,
            requires_resume_confirmation=True,
            auto_replay_permitted=False,
            auto_resume_performed=False,
        )

    @staticmethod
    def _prior_identity(checkpoint: ProgressCheckpoint) -> TargetIdentity | None:
        pending = checkpoint.pending_action
        if pending is not None and pending.target is not None:
            target = pending.target
            return target.model_copy(
                update={
                    "window_id": target.window_id or checkpoint.last_window_id,
                    "display_id": target.display_id or checkpoint.last_display_id,
                    "geometry_epoch": (
                        target.geometry_epoch
                        if target.geometry_epoch is not None
                        else checkpoint.last_geometry_epoch
                    ),
                }
            )
        if (
            checkpoint.last_window_id is None
            and checkpoint.last_display_id is None
            and checkpoint.last_geometry_epoch is None
        ):
            return None
        return TargetIdentity(
            window_id=checkpoint.last_window_id,
            display_id=checkpoint.last_display_id,
            geometry_epoch=checkpoint.last_geometry_epoch,
        )

    def _merge_unresolved_actions(
        self,
        checkpoint: ProgressCheckpoint,
        *,
        store_unresolved: Sequence[object],
        fresh: WorldObservation,
        fallback_identity: TargetIdentity | None,
        fallback_match: TargetIdentityMatch,
    ) -> list[UnresolvedAction]:
        merged: dict[str, dict[str, object]] = {}
        pending = checkpoint.pending_action
        phase = checkpoint.dispatch_phase
        if phase not in {DispatchPhase.NONE, DispatchPhase.BEFORE_INTENT}:
            dispatch_id = checkpoint.in_flight_dispatch_id or (
                pending.dispatch_id if pending is not None else None
            )
            if dispatch_id is None:
                raise CheckpointError(
                    "checkpoint records an in-flight action without a dispatch id"
                )
            merged[dispatch_id] = {
                "dispatch_id": dispatch_id,
                "pending": pending,
                "store_intent": None,
                "from_checkpoint": True,
            }
        store_ids: set[str] = set()
        for item in store_unresolved:
            dispatch_id = str(getattr(item, "dispatch_id", "") or "")
            if not dispatch_id:
                continue
            store_ids.add(dispatch_id)
            entry = merged.setdefault(
                dispatch_id,
                {
                    "dispatch_id": dispatch_id,
                    "pending": pending if pending and pending.dispatch_id == dispatch_id else None,
                    "store_intent": item,
                    "from_checkpoint": False,
                },
            )
            entry["store_intent"] = item
        for ledger_record in checkpoint.unresolved_ledger_entries:
            dispatch_id = ledger_record.dispatch_id
            if dispatch_id is None or dispatch_id in merged:
                continue
            merged[dispatch_id] = {
                "dispatch_id": dispatch_id,
                "pending": None,
                "store_intent": None,
                "from_checkpoint": False,
                "ledger_entry": ledger_record,
            }
        actions: list[UnresolvedAction] = []
        for dispatch_id, item in merged.items():
            pending_record = item.get("pending")
            pending_record = (
                pending_record if isinstance(pending_record, PendingActionRecord) else None
            )
            store_intent = item.get("store_intent")
            raw_ledger = item.get("ledger_entry")
            replay_ledger = (
                raw_ledger if isinstance(raw_ledger, CheckpointLedgerEntry) else None
            )
            action_phase = phase
            if action_phase in {DispatchPhase.NONE, DispatchPhase.BEFORE_INTENT}:
                if pending_record is not None and item.get("from_checkpoint"):
                    action_phase = checkpoint.dispatch_phase
                elif replay_ledger is not None:
                    action_phase = DispatchPhase.AFTER_VERIFY_BEFORE_COMMIT
                else:
                    action_phase = DispatchPhase.AFTER_INTENT_BEFORE_POST
            target = (
                pending_record.target
                if pending_record is not None
                else fallback_identity
            )
            action_match = (
                verify_target_identity(target, fresh)
                if target is not None and target.has_identity()
                else fallback_match
            )
            action_type: ActionType | None = None
            step_id: str | None = None
            proposal_id: str | None = None
            target_hash: str | None = None
            payload_hash: str | None = None
            observation_hash: str | None = None
            after_hash: str | None = None
            outcome_verdict: OutcomeVerdict | None = None
            subgoal = f"unresolved action {dispatch_id}"
            if pending_record is not None:
                action_type = pending_record.action_type
                step_id = pending_record.step_id
                proposal_id = pending_record.proposal_id
                subgoal = pending_record.subgoal
                target_hash = pending_record.target_hash
                payload_hash = pending_record.payload_hash
                observation_hash = pending_record.observation_hash
                after_hash = pending_record.after_observation_hash
                outcome_verdict = pending_record.outcome_verdict
            if store_intent is not None:
                if action_type is None:
                    raw_action = getattr(store_intent, "action_type", None)
                    action_type = raw_action if isinstance(raw_action, ActionType) else None
                step_id = step_id or getattr(store_intent, "step_id", None)
                proposal_id = proposal_id or getattr(store_intent, "proposal_id", None)
                target_hash = target_hash or getattr(store_intent, "target_hash", None)
                payload_hash = payload_hash or getattr(store_intent, "payload_hash", None)
            if replay_ledger is not None:
                step_id = step_id or replay_ledger.step_id
                if subgoal.startswith("unresolved"):
                    subgoal = replay_ledger.subgoal
                target_hash = target_hash or replay_ledger.target_hash
                payload_hash = payload_hash or replay_ledger.payload_hash
                observation_hash = observation_hash or replay_ledger.observation_hash
            sources = [
                isinstance(item.get("pending"), PendingActionRecord),
                item.get("store_intent") is not None,
                replay_ledger is not None,
            ]
            source_count = sum(1 for flag in sources if flag)
            evidence_source: Literal["checkpoint", "evidence_store", "ledger", "multiple"]
            if source_count > 1:
                evidence_source = "multiple"
            elif item.get("store_intent") is not None:
                evidence_source = "evidence_store"
            elif replay_ledger is not None:
                evidence_source = "ledger"
            else:
                evidence_source = "checkpoint"
            actions.append(
                UnresolvedAction(
                    dispatch_id=dispatch_id,
                    step_id=step_id,
                    proposal_id=proposal_id,
                    action_type=action_type,
                    subgoal=subgoal,
                    dispatch_phase=action_phase,
                    reason=self._unresolved_reason(action_phase),
                    target=target,
                    target_identity_matched=action_match.matched,
                    target_mismatch_reason=(
                        None if action_match.matched else action_match.reason
                    ),
                    target_hash=target_hash,
                    payload_hash=payload_hash,
                    observation_hash=observation_hash,
                    after_observation_hash=after_hash,
                    outcome_verdict=outcome_verdict,
                    evidence_source=evidence_source,
                    auto_replay_permitted=False,
                    requires_user_reconciliation=True,
                )
            )
        return actions

    @staticmethod
    def _unresolved_reason(phase: DispatchPhase) -> str:
        if phase is DispatchPhase.AFTER_INTENT_BEFORE_POST:
            return "crash_after_durable_intent_before_native_post"
        if phase is DispatchPhase.AFTER_POST_BEFORE_ACK:
            return "crash_after_native_post_before_ack"
        if phase is DispatchPhase.AFTER_VERIFY_BEFORE_COMMIT:
            return "crash_after_verification_before_commit"
        if phase is DispatchPhase.BEFORE_INTENT:
            return "crash_before_durable_intent"
        return "unresolved_action_recorded_in_evidence_store"

    @staticmethod
    def _safe_next_choices(
        *, unresolved_count: int, target_window_drift: bool
    ) -> tuple[SafeNextChoice, ...]:
        reobserve_detail = (
            "Capture the current desktop again and inspect the fresh confirmation "
            "before any action."
        )
        if target_window_drift:
            reobserve_detail = (
                "Target window/display/geometry changed; capture the current desktop "
                "again and reject the stale target match before resuming."
            )
        confirm_detail = (
            "Resume from confirmed progress only. "
            + (
                f"{unresolved_count} unresolved action(s) will NOT be replayed and "
                "must be reconciled first."
                if unresolved_count
                else "No uncertain action is pending."
            )
        )
        if target_window_drift:
            confirm_detail += " The drifted target identity is rejected."
        return (
            SafeNextChoice(
                choice=SafeNextChoiceKind.REOBSERVE,
                label="Re-observe",
                detail=reobserve_detail,
                requires_user_confirmation=False,
                enabled=True,
            ),
            SafeNextChoice(
                choice=SafeNextChoiceKind.CONFIRM_RESUME,
                label="Confirm resume",
                detail=confirm_detail,
                requires_user_confirmation=True,
                enabled=True,
            ),
            SafeNextChoice(
                choice=SafeNextChoiceKind.ABORT,
                label="Abort run",
                detail="Stop and keep the confirmed progress; no further input is dispatched.",
                requires_user_confirmation=False,
                enabled=True,
            ),
        )

    # -- resume confirmation -------------------------------------------

    def validate_resume(
        self,
        summary: ReconciliationSummary,
        confirmation: ResumeConfirmation,
        *,
        expected_generation: int | None = None,
    ) -> ResumeDecision:
        """Validate an explicit fresh user confirmation before resuming."""

        if not isinstance(confirmation, ResumeConfirmation):
            raise ResumeRejectedError("a fresh ResumeConfirmation is required")
        if confirmation.run_id != summary.run_id:
            raise ResumeRejectedError("resume confirmation names a different run")
        if confirmation.checkpoint_seq != summary.checkpoint_seq:
            raise ResumeRejectedError(
                "resume confirmation is stale: checkpoint sequence changed"
            )
        if confirmation.generation != summary.fresh_generation:
            raise ResumeRejectedError(
                "resume confirmation generation is stale; a fresh generation is required"
            )
        if expected_generation is not None and confirmation.generation != expected_generation:
            raise ResumeRejectedError(
                "resume confirmation generation does not match the live generation"
            )
        if confirmation.observation_hash != summary.fresh_observation_hash:
            raise ResumeRejectedError(
                "resume confirmation is bound to a stale observation hash; "
                "re-observe before confirming"
            )
        key = (
            summary.run_id,
            summary.checkpoint_seq,
            confirmation.observation_hash,
        )
        with self._lock:
            if key in self._consumed_resumes:
                raise ResumeRejectedError(
                    "this resume confirmation was already consumed"
                )
            self._consumed_resumes.add(key)
        blocked = tuple(action.dispatch_id for action in summary.unresolved_actions)
        decision = ResumeDecision(
            run_id=summary.run_id,
            checkpoint_seq=summary.checkpoint_seq,
            generation=confirmation.generation,
            observation_hash=confirmation.observation_hash,
            resumed=True,
            next_state=OperatorState.OBSERVING,
            auto_replay_permitted=False,
            replay_blocked_dispatch_ids=blocked,
            unresolved_action_count=len(summary.unresolved_actions),
            reobserve_required=True,
            confirmed_progress_count=len(summary.confirmed_ledger_entries),
            remaining_budget=summary.remaining_budget,
            reason=(
                "fresh user confirmation accepted; resume from confirmed progress "
                "only and block every unresolved dispatch from replay"
            ),
        )
        # Automatically register and persist the blocked dispatch ids so neither
        # this process nor a restarted process can replay an unresolved action.
        self.persist_blocked_dispatch_ids(summary.run_id, blocked)
        return decision

    def confirm_resume(
        self,
        summary: ReconciliationSummary,
        confirmation: ResumeConfirmation,
        *,
        expected_generation: int | None = None,
    ) -> ResumeDecision:
        """Confirm resume and register replay-blocked dispatch ids durably."""

        return self.validate_resume(
            summary, confirmation, expected_generation=expected_generation
        )

    def restore_ledger(self, checkpoint: ProgressCheckpoint) -> ProgressLedger:
        """Reconstruct a :class:`ProgressLedger` from a persisted checkpoint."""

        try:
            entries = [
                entry.to_ledger_entry()
                for entry in (
                    *checkpoint.verified_ledger_entries,
                    *checkpoint.unresolved_ledger_entries,
                )
            ]
        except LedgerError as exc:
            raise CheckpointIntegrityError(
                f"checkpoint ledger entries are invalid: {exc}"
            ) from exc
        return ProgressLedger(entries=entries)


def _make_confirmation(
    *,
    run_id: str,
    checkpoint_seq: int,
    generation: int,
    observation_hash: str,
    user_confirmed: bool = True,
    origin: Literal["native_shell_confirm", "keyboard_confirm"] = "keyboard_confirm",
    origin_trust: TrustLabel = TrustLabel.USER,
    confirmed_at_ms: int = 0,
) -> ResumeConfirmation:
    """Internal helper that maps validation failures to ResumeConfirmationError."""

    try:
        return ResumeConfirmation(
            run_id=run_id,
            checkpoint_seq=checkpoint_seq,
            generation=generation,
            observation_hash=observation_hash,
            user_confirmed=user_confirmed,
            origin=origin,
            origin_trust=origin_trust,
            confirmed_at_ms=confirmed_at_ms,
        )
    except Exception as exc:
        raise ResumeConfirmationError(str(exc)) from exc


def build_resume_confirmation(
    summary: ReconciliationSummary,
    *,
    user_confirmed: bool = True,
    origin: Literal["native_shell_confirm", "keyboard_confirm"] = "keyboard_confirm",
    origin_trust: TrustLabel = TrustLabel.USER,
    confirmed_at_ms: int = 0,
) -> ResumeConfirmation:
    """Build a fresh confirmation bound to ``summary``'s fresh capture/generation."""

    return _make_confirmation(
        run_id=summary.run_id,
        checkpoint_seq=summary.checkpoint_seq,
        generation=summary.fresh_generation,
        observation_hash=summary.fresh_observation_hash,
        user_confirmed=user_confirmed,
        origin=origin,
        origin_trust=origin_trust,
        confirmed_at_ms=confirmed_at_ms,
    )


# --------------------------------------------------------------------------- #
# Instrumentation wrappers around the frozen controller collaborators
# --------------------------------------------------------------------------- #


def extract_target_label(
    observation: WorldObservation, proposal: Proposal | None
) -> str | None:
    """Best-effort screen-derived label for a proposal target (untrusted data)."""

    if proposal is None or proposal.target is None:
        return None
    target = proposal.target
    if target.element_ref is not None:
        identifier = target.element_ref.identifier
        for line in (observation.ax_text or "").splitlines():
            match = _AX_LINE.search(line.strip())
            if match is not None and match.group("id") == identifier:
                return match.group("name")
        return None
    region: Region | None = None
    if target.region is not None:
        region = target.region
    elif target.coordinates is not None:
        point = target.coordinates.point
        region = Region(x=point.x, y=point.y, width=1.0, height=1.0)
    if region is None:
        return None
    center_x = region.x + region.width / 2.0
    center_y = region.y + region.height / 2.0
    best: tuple[float, str] | None = None
    for line in (observation.ocr_text or "").splitlines():
        match = _OCR_LINE.match(line.strip())
        if match is None:
            continue
        x = float(match.group("x"))
        y = float(match.group("y"))
        width = float(match.group("w"))
        height = float(match.group("h"))
        if (
            x <= center_x <= x + width
            and y <= center_y <= y + height
        ):
            return match.group("text")
        near_center_x = x + width / 2.0
        near_center_y = y + height / 2.0
        distance = (near_center_x - center_x) ** 2 + (near_center_y - center_y) ** 2
        if distance <= 40.0 * 40.0 and (best is None or distance < best[0]):
            best = (distance, match.group("text"))
    if best is not None:
        return best[1]
    if observation.scoped_window_id is not None:
        return observation.window_title(observation.scoped_window_id)
    return None


class CheckpointRecorder:
    """Write progress-ledger checkpoints while a real controller runs."""

    def __init__(
        self,
        manager: CheckpointManager,
        *,
        run_id: str,
        policy_scope: PolicyScope | None = None,
        injector: CrashInjector | None = None,
        clock: Callable[[], int] = monotonic_ms,
    ) -> None:
        if not run_id:
            raise CheckpointError("run_id cannot be empty")
        self._manager = manager
        self._run_id = run_id
        self._policy_scope = policy_scope
        self._injector = injector
        self._clock = clock
        self._controller: OperatorController | None = None
        self._lock = threading.RLock()
        self._last_observation: WorldObservation | None = None
        self._last_checkpoint: ProgressCheckpoint | None = None
        self._latest_scope: CheckpointScope | None = None
        self._pending_proposal: Proposal | None = None
        self._pending_target: TargetIdentity | None = None
        self._last_decision: PolicyDecision | None = None
        self._current_dispatch_id: str | None = None
        self._approved_proposals: set[str] = set()
        self._blocked_dispatch_ids: set[str] = set(
            manager.blocked_dispatch_ids(run_id)
        )
        self._milestone_keys: set[tuple[str, ...]] = set()

    @property
    def manager(self) -> CheckpointManager:
        return self._manager

    @property
    def injector(self) -> CrashInjector | None:
        return self._injector

    @property
    def last_checkpoint(self) -> ProgressCheckpoint | None:
        return self._last_checkpoint

    def attach(self, controller: OperatorController) -> None:
        """Bind the recorder to the controller whose state it snapshots."""

        with self._lock:
            self._controller = controller

    def block_dispatch_ids(self, decision: ResumeDecision) -> None:
        """Hard-block every unresolved dispatch id from being posted again."""

        with self._lock:
            self._blocked_dispatch_ids.update(decision.replay_blocked_dispatch_ids)
            persisted = self._manager.persist_blocked_dispatch_ids(
                self._run_id, decision.replay_blocked_dispatch_ids
            )
            self._blocked_dispatch_ids.update(persisted)

    def _reload_blocked_dispatch_ids(self) -> None:
        self._blocked_dispatch_ids.update(
            self._manager.blocked_dispatch_ids(self._run_id)
        )

    def instrument(
        self,
        *,
        world: WorldAdapterProtocol,
        decision_engine: DecisionEngineProtocol,
        verifier: OutcomeVerifierProtocol,
        policy: PolicyGate,
    ) -> InstrumentedCollaborators:
        """Wrap every controller collaborator with checkpointing hooks."""

        return InstrumentedCollaborators(
            world=CheckpointedWorld(world, self),
            decision_engine=CheckpointedDecisionEngine(decision_engine, self),
            verifier=CheckpointedVerifier(verifier, self),
            policy=CheckpointedPolicyGate(policy, self),
        )

    # -- controller snapshot helpers -----------------------------------

    def _state(self, fallback: OperatorState = OperatorState.READY) -> OperatorState:
        controller = self._controller
        return controller.state if controller is not None else fallback

    def _generation(self) -> int:
        controller = self._controller
        return controller.generation if controller is not None else 0

    def _budget(self, fallback: OperatorState = OperatorState.READY) -> CheckpointBudget:
        del fallback
        controller = self._controller
        if controller is None:
            return CheckpointBudget(
                max_actions=20,
                actions_remaining=20,
                max_duration_ms=300_000,
                duration_remaining_ms=300_000,
            )
        return CheckpointBudget.from_snapshot(controller.budget_snapshot)

    def _ledger_entries(
        self,
    ) -> tuple[
        tuple[CheckpointLedgerEntry, ...],
        tuple[CheckpointLedgerEntry, ...],
    ]:
        controller = self._controller
        if controller is None:
            return (), ()
        verified = tuple(
            CheckpointLedgerEntry.from_ledger_entry(entry)
            for entry in controller.ledger.verified_entries
        )
        unresolved = tuple(
            CheckpointLedgerEntry.from_ledger_entry(entry)
            for entry in controller.ledger.unresolved_entries
        )
        return verified, unresolved

    def _scope(self, observation: WorldObservation | None = None) -> CheckpointScope:
        policy_scope = self._policy_scope
        obs = observation if observation is not None else self._last_observation
        if policy_scope is not None:
            scope = CheckpointScope.from_policy_scope(policy_scope, observation=obs)
        else:
            window_id = obs.scoped_window_id if obs is not None else None
            scope = CheckpointScope(
                scope_id="scope-recovered",
                allowed_display_ids=(),
                allowed_window_ids=(),
                active_display_id=obs.active_display_id if obs is not None else None,
                scoped_window_id=window_id,
                window_title=(
                    obs.window_title(window_id)
                    if obs is not None and window_id is not None
                    else None
                ),
            )
        with self._lock:
            self._latest_scope = scope
        return scope

    def _save(
        self,
        *,
        kind: CheckpointKind,
        dispatch_phase: DispatchPhase = DispatchPhase.NONE,
        pending_action: PendingActionRecord | None = None,
        note: str = "",
        observation: WorldObservation | None = None,
    ) -> ProgressCheckpoint:
        with self._lock:
            state = self._state()
            verified, unresolved = self._ledger_entries()
            obs = observation if observation is not None else self._last_observation
            scope = self._scope(obs)
            checkpoint = self._manager.save(
                run_id=self._run_id,
                generation=self._generation(),
                operator_state=state,
                verified_ledger_entries=verified,
                unresolved_ledger_entries=unresolved,
                remaining_budget=self._budget(),
                active_scope=scope,
                last_observation_hash=(
                    obs.observation_hash if obs is not None else None
                ),
                last_observation_id=obs.observation_id if obs is not None else None,
                last_geometry_epoch=obs.geometry_epoch if obs is not None else None,
                last_window_id=obs.scoped_window_id if obs is not None else None,
                last_display_id=obs.active_display_id if obs is not None else None,
                in_flight_dispatch_id=(
                    pending_action.dispatch_id
                    if pending_action is not None and dispatch_phase is not DispatchPhase.NONE
                    else None
                ),
                dispatch_phase=dispatch_phase,
                pending_action=pending_action,
                kind=kind,
                note=note,
                blocked_dispatch_ids=tuple(sorted(self._blocked_dispatch_ids)),
            )
            self._last_checkpoint = checkpoint
            return checkpoint

    # -- hooks called by wrappers --------------------------------------

    def record_observation(self, observation: WorldObservation) -> None:
        with self._lock:
            self._last_observation = observation
            self._scope(observation)

    def sync_milestone_if_needed(self) -> ProgressCheckpoint | None:
        """Write a verified-milestone checkpoint when the ledger advanced."""

        with self._lock:
            controller = self._controller
            if controller is None:
                return None
            verified = tuple(
                CheckpointLedgerEntry.from_ledger_entry(entry)
                for entry in controller.ledger.verified_entries
            )
            key = tuple(entry.entry_id for entry in verified)
            if not key or key in self._milestone_keys:
                return None
            self._milestone_keys.add(key)
            return self._save(
                kind=CheckpointKind.VERIFIED_MILESTONE,
                note=f"verified milestone ({len(verified)} entries)",
            )

    def sync(self) -> ProgressCheckpoint | None:
        """Public milestone sync invoked after a controller run/step returns."""

        return self.sync_milestone_if_needed()

    def write_state_checkpoint(self, note: str = "state boundary") -> ProgressCheckpoint:
        checkpoint = self._save(kind=CheckpointKind.STATE_BOUNDARY, note=note)
        self._hit(CrashPoint.OBSERVING, detail=note)
        return checkpoint

    def _hit(self, point: CrashPoint, *, detail: str = "") -> None:
        injector = self._injector
        if injector is not None:
            injector.hit(point, operator_state=self._state(), detail=detail)

    def on_observing(self) -> None:
        self.sync_milestone_if_needed()
        self._save(kind=CheckpointKind.STATE_BOUNDARY, note="observing capture")
        self._hit(CrashPoint.OBSERVING)

    def on_reasoning(self) -> None:
        self._save(kind=CheckpointKind.STATE_BOUNDARY, note="reasoning context")
        self._hit(CrashPoint.REASONING)

    def on_reviewing(self, proposal: Proposal, observation: WorldObservation) -> None:
        self.record_observation(observation)
        with self._lock:
            self._pending_proposal = proposal
            label = extract_target_label(observation, proposal)
            self._pending_target = TargetIdentity(
                label=label,
                window_id=observation.scoped_window_id,
                window_title=(
                    observation.window_title(observation.scoped_window_id)
                    if observation.scoped_window_id is not None
                    else None
                ),
                display_id=observation.active_display_id,
                geometry_epoch=observation.geometry_epoch,
                bounds=self._proposal_bounds(proposal),
            )
        self._save(kind=CheckpointKind.STATE_BOUNDARY, note="reviewing proposal")
        self._hit(CrashPoint.REVIEWING)

    def on_pre_consequential(
        self,
        proposal: Proposal,
        observation: WorldObservation,
        decision: PolicyDecision,
    ) -> None:
        self.record_observation(observation)
        self._pending_proposal = proposal
        self._pending_target = target = TargetIdentity(
            label=extract_target_label(observation, proposal),
            window_id=observation.scoped_window_id,
            window_title=(
                observation.window_title(observation.scoped_window_id)
                if observation.scoped_window_id is not None
                else None
            ),
            display_id=observation.active_display_id,
            geometry_epoch=observation.geometry_epoch,
            bounds=self._proposal_bounds(proposal),
        )
        pending = PendingActionRecord(
            step_id=proposal.step_id,
            proposal_id=proposal.proposal_id,
            dispatch_id=None,
            action_type=proposal.action_type,
            subgoal=f"{proposal.action_type.value}: {proposal.expected_visible_change}",
            target_hash=decision.bound_target_hash,
            payload_hash=decision.bound_payload_hash,
            observation_hash=observation.observation_hash,
            observation_id=observation.observation_id,
            target=target,
        )
        self._save(
            kind=CheckpointKind.PRE_CONSEQUENTIAL_ACTION,
            dispatch_phase=DispatchPhase.BEFORE_INTENT,
            pending_action=pending,
            note="pre_consequential_action checkpoint before durable intent",
            observation=observation,
        )
        self._hit(CrashPoint.BEFORE_DURABLE_INTENT)

    @staticmethod
    def _proposal_bounds(proposal: Proposal) -> Region | None:
        target = proposal.target
        if target is None:
            return None
        if target.region is not None:
            return target.region
        if target.element_ref is not None:
            return target.element_ref.bounds
        if target.coordinates is not None:
            point = target.coordinates.point
            return Region(x=point.x, y=point.y, width=1.0, height=1.0)
        return None

    def on_before_post(
        self, proposal: Proposal, dispatch_id: str, observation: WorldObservation | None
    ) -> None:
        with self._lock:
            self._reload_blocked_dispatch_ids()
            if dispatch_id in self._blocked_dispatch_ids:
                raise DuplicateUnresolvedActionError(
                    f"dispatch {dispatch_id!r} is blocked because its unresolved "
                    "effect was never reconciled"
                )
            self._pending_proposal = proposal
            self._current_dispatch_id = dispatch_id
        if observation is not None:
            self.record_observation(observation)
        obs = self._last_observation
        label = extract_target_label(obs, proposal) if obs is not None else None
        previous_target = self._pending_target
        target = TargetIdentity(
            label=(
                label
                if label is not None
                else (previous_target.label if previous_target is not None else None)
            ),
            window_id=(
                obs.scoped_window_id
                if obs is not None
                else (previous_target.window_id if previous_target is not None else None)
            ),
            window_title=(
                obs.window_title(obs.scoped_window_id)
                if obs is not None and obs.scoped_window_id is not None
                else (previous_target.window_title if previous_target is not None else None)
            ),
            display_id=(
                obs.active_display_id
                if obs is not None
                else (previous_target.display_id if previous_target is not None else None)
            ),
            geometry_epoch=(
                obs.geometry_epoch
                if obs is not None
                else (previous_target.geometry_epoch if previous_target is not None else None)
            ),
            bounds=self._proposal_bounds(proposal),
        )
        pending = PendingActionRecord(
            step_id=proposal.step_id,
            proposal_id=proposal.proposal_id,
            dispatch_id=dispatch_id,
            action_type=proposal.action_type,
            subgoal=f"{proposal.action_type.value}: {proposal.expected_visible_change}",
            target_hash=(
                self._last_decision.bound_target_hash
                if self._last_decision is not None
                else None
            ),
            payload_hash=(
                self._last_decision.bound_payload_hash
                if self._last_decision is not None
                else None
            ),
            observation_hash=obs.observation_hash if obs is not None else None,
            observation_id=obs.observation_id if obs is not None else None,
            target=target,
        )
        self._pending_target = target
        self._save(
            kind=CheckpointKind.PRE_CONSEQUENTIAL_ACTION,
            dispatch_phase=DispatchPhase.AFTER_INTENT_BEFORE_POST,
            pending_action=pending,
            note="durable intent recorded; immediately before native post",
            observation=obs,
        )
        self._hit(CrashPoint.AFTER_INTENT_BEFORE_POST)
        self._hit(CrashPoint.EXECUTING)

    def on_after_post(self, proposal: Proposal, dispatch_id: str) -> None:
        obs = self._last_observation
        previous = self._pending_target
        pending = PendingActionRecord(
            step_id=proposal.step_id,
            proposal_id=proposal.proposal_id,
            dispatch_id=dispatch_id,
            action_type=proposal.action_type,
            subgoal=f"{proposal.action_type.value}: {proposal.expected_visible_change}",
            target_hash=(
                self._last_decision.bound_target_hash
                if self._last_decision is not None
                else None
            ),
            payload_hash=(
                self._last_decision.bound_payload_hash
                if self._last_decision is not None
                else None
            ),
            observation_hash=obs.observation_hash if obs is not None else None,
            observation_id=obs.observation_id if obs is not None else None,
            target=previous,
        )
        self._save(
            kind=CheckpointKind.PRE_CONSEQUENTIAL_ACTION,
            dispatch_phase=DispatchPhase.AFTER_POST_BEFORE_ACK,
            pending_action=pending,
            note="native post occurred; before acknowledgement persisted",
            observation=obs,
        )
        self._hit(CrashPoint.AFTER_POST_BEFORE_ACK)

    def on_verifying(
        self,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        dispatch_id: str | None,
    ) -> None:
        self.record_observation(before)
        dispatch_id = dispatch_id or self._current_dispatch_id
        target = self._pending_target or TargetIdentity(
            label=extract_target_label(before, proposal),
            window_id=before.scoped_window_id,
            window_title=(
                before.window_title(before.scoped_window_id)
                if before.scoped_window_id is not None
                else None
            ),
            display_id=before.active_display_id,
            geometry_epoch=before.geometry_epoch,
            bounds=self._proposal_bounds(proposal),
        )
        pending = PendingActionRecord(
            step_id=proposal.step_id,
            proposal_id=proposal.proposal_id,
            dispatch_id=dispatch_id,
            action_type=proposal.action_type,
            subgoal=f"{proposal.action_type.value}: {proposal.expected_visible_change}",
            target_hash=(
                self._last_decision.bound_target_hash
                if self._last_decision is not None
                else None
            ),
            payload_hash=(
                self._last_decision.bound_payload_hash
                if self._last_decision is not None
                else None
            ),
            observation_hash=before.observation_hash,
            observation_id=before.observation_id,
            after_observation_hash=after.observation_hash,
            target=target,
        )
        self._save(
            kind=CheckpointKind.STATE_BOUNDARY,
            dispatch_phase=DispatchPhase.AFTER_POST_BEFORE_ACK,
            pending_action=pending,
            note="verifying post-action observation",
            observation=before,
        )
        self._hit(CrashPoint.VERIFYING)

    def on_verified_before_commit(
        self,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        dispatch_id: str | None,
        outcome_verdict: OutcomeVerdict,
    ) -> None:
        dispatch_id = dispatch_id or self._current_dispatch_id
        target = self._pending_target or TargetIdentity(
            label=extract_target_label(before, proposal),
            window_id=before.scoped_window_id,
            window_title=(
                before.window_title(before.scoped_window_id)
                if before.scoped_window_id is not None
                else None
            ),
            display_id=before.active_display_id,
            geometry_epoch=before.geometry_epoch,
            bounds=self._proposal_bounds(proposal),
        )
        pending = PendingActionRecord(
            step_id=proposal.step_id,
            proposal_id=proposal.proposal_id,
            dispatch_id=dispatch_id,
            action_type=proposal.action_type,
            subgoal=f"{proposal.action_type.value}: {proposal.expected_visible_change}",
            target_hash=(
                self._last_decision.bound_target_hash
                if self._last_decision is not None
                else None
            ),
            payload_hash=(
                self._last_decision.bound_payload_hash
                if self._last_decision is not None
                else None
            ),
            observation_hash=before.observation_hash,
            observation_id=before.observation_id,
            after_observation_hash=after.observation_hash,
            target=target,
            outcome_verdict=outcome_verdict,
        )
        self._save(
            kind=CheckpointKind.STATE_BOUNDARY,
            dispatch_phase=DispatchPhase.AFTER_VERIFY_BEFORE_COMMIT,
            pending_action=pending,
            note="verification complete; before outcome/ledger commit",
            observation=before,
        )
        self._hit(CrashPoint.AFTER_VERIFY_BEFORE_COMMIT)


class CheckpointedPolicyGate(PolicyGate):
    """PolicyGate subclass that writes pre-action checkpoints around review."""

    def __init__(self, inner: PolicyGate, recorder: CheckpointRecorder) -> None:
        super().__init__(inner.scope, policy_version=inner.policy_version)
        self._inner = inner
        self._recorder = recorder

    @property
    def scope(self) -> PolicyScope:
        return self._inner.scope

    @property
    def policy_version(self) -> str:
        return self._inner.policy_version

    @property
    def scope_fingerprint(self) -> str:
        return self._inner.scope_fingerprint

    def evaluate(
        self,
        proposal: Proposal,
        observation: WorldObservation,
        *,
        now_ms: int | None = None,
    ) -> PolicyDecision:
        self._recorder.on_reviewing(proposal, observation)
        decision = self._inner.evaluate(proposal, observation, now_ms=now_ms)
        self._recorder._last_decision = decision
        consequential = proposal.action_type in _CONSEQUENTIAL_ACTIONS
        approved_path = proposal.proposal_id in getattr(
            self._recorder, "_approved_proposals", set()
        )
        if consequential and (
            decision.verdict is PolicyVerdict.ALLOW
            or (decision.verdict is PolicyVerdict.ASK and approved_path)
        ):
            self._recorder.on_pre_consequential(proposal, observation, decision)
        return decision

    def request_approval(
        self,
        proposal: Proposal,
        decision: PolicyDecision,
        observation: WorldObservation,
        *,
        session_id: str,
        generation: int,
        now_ms: int | None = None,
        ttl_ms: int | None = None,
    ) -> ApprovalRequest:
        return self._inner.request_approval(
            proposal,
            decision,
            observation,
            session_id=session_id,
            generation=generation,
            now_ms=now_ms,
            ttl_ms=ttl_ms,
        )

    def pending_request(self, request_id: str) -> ApprovalRequest | None:
        return self._inner.pending_request(request_id)

    def revoke(self, request_id: str, reason: str) -> None:
        self._inner.revoke(request_id, reason)

    def consume_grant(
        self,
        grant: ApprovalGrant,
        *,
        request_id: str,
        proposal: Proposal,
        observation: WorldObservation,
        generation: int,
        session_id: str,
        now_ms: int | None = None,
    ) -> ApprovalConsumption:
        consumption = self._inner.consume_grant(
            grant,
            request_id=request_id,
            proposal=proposal,
            observation=observation,
            generation=generation,
            session_id=session_id,
            now_ms=now_ms,
        )
        self._recorder._approved_proposals.add(proposal.proposal_id)
        return consumption


class CheckpointedWorld:
    """World adapter wrapper that checkpoints observation and dispatch phases."""

    def __init__(self, inner: WorldAdapterProtocol, recorder: CheckpointRecorder) -> None:
        self._inner = inner
        self._recorder = recorder
        self._last_observation: WorldObservation | None = None

    @property
    def run_id(self) -> str:
        return self._inner.run_id

    def observe(
        self,
        channels: Sequence[PerceptionChannel] = (PerceptionChannel.PIXELS,),
        *,
        crop: Region | None = None,
    ) -> WorldObservation:
        state = self._recorder._state()
        if state is OperatorState.OBSERVING:
            self._recorder.on_observing()
        observation = self._inner.observe(channels, crop=crop)
        self._last_observation = observation
        self._recorder.record_observation(observation)
        return observation

    def step(self, proposal: Proposal, *, dispatch_id: str) -> WorldStepResult:
        self._recorder.on_before_post(proposal, dispatch_id, self._last_observation)
        result = self._inner.step(proposal, dispatch_id=dispatch_id)
        self._recorder.on_after_post(proposal, dispatch_id)
        return result

    def focus(self) -> FocusSnapshot:
        return self._inner.focus()

    def scope(self) -> WorldScopeSnapshot:
        return self._inner.scope()


class CheckpointedDecisionEngine:
    """Decision engine wrapper checkpointing reasoning state before inference."""

    def __init__(
        self, inner: DecisionEngineProtocol, recorder: CheckpointRecorder
    ) -> None:
        self._inner = inner
        self._recorder = recorder

    def propose(
        self,
        context: AssembledContext,
        deadline_ms: int,
        generation: int,
        cancel_token: CancellationToken,
    ) -> DecisionResult:
        self._recorder.on_reasoning()
        return self._inner.propose(
            context, deadline_ms, generation, cancel_token
        )


class CheckpointedVerifier:
    """Verifier wrapper checkpointing verifying and after-verify boundaries."""

    def __init__(
        self, inner: OutcomeVerifierProtocol, recorder: CheckpointRecorder
    ) -> None:
        self._inner = inner
        self._recorder = recorder
        self._active_dispatch_id: str | None = None

    def verify(
        self,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        expectation: str,
        deadline_ms: int,
        cancel_token: CancellationToken,
    ) -> Outcome:
        controller = self._recorder._controller
        dispatch_id: str | None = None
        if controller is not None:
            history = controller.history
            for entry in reversed(history):
                if (
                    entry.proposal_id == proposal.proposal_id
                    and entry.dispatch_id is not None
                ):
                    dispatch_id = entry.dispatch_id
                    break
        if not dispatch_id:
            # The controller has not committed history yet; take the in-flight
            # dispatch id from the latest checkpoint when it matches this step.
            latest = self._recorder.last_checkpoint
            if (
                latest is not None
                and latest.pending_action is not None
                and latest.pending_action.proposal_id == proposal.proposal_id
            ):
                dispatch_id = latest.pending_action.dispatch_id
        if self._recorder._state() is OperatorState.VERIFYING and proposal.action_type not in {
            ActionType.FINISH,
            ActionType.ABORT,
        }:
            self._recorder.on_verifying(before, after, proposal, dispatch_id)
        outcome = self._inner.verify(
            before, after, proposal, expectation, deadline_ms, cancel_token
        )
        if proposal.action_type not in {ActionType.FINISH, ActionType.ABORT}:
            self._recorder.on_verified_before_commit(
                before, after, proposal, dispatch_id, outcome.verdict
            )
        return outcome


@dataclass(frozen=True)
class InstrumentedCollaborators:
    """The four wrapped controller collaborators."""

    world: WorldAdapterProtocol
    decision_engine: DecisionEngineProtocol
    verifier: OutcomeVerifierProtocol
    policy: PolicyGate


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "RESUME_SCHEMA_VERSION",
    "CheckpointBudget",
    "CheckpointError",
    "CheckpointIntegrityError",
    "CheckpointKind",
    "CheckpointLedgerEntry",
    "CheckpointManager",
    "CheckpointNotFoundError",
    "CheckpointRecorder",
    "CheckpointScope",
    "CheckpointWriteError",
    "CheckpointedDecisionEngine",
    "CheckpointedPolicyGate",
    "CheckpointedVerifier",
    "CheckpointedWorld",
    "CrashInjector",
    "CrashPoint",
    "DispatchPhase",
    "DuplicateUnresolvedActionError",
    "InstrumentedCollaborators",
    "PendingActionRecord",
    "ProgressCheckpoint",
    "ReconciliationSummary",
    "ResumeConfirmation",
    "ResumeConfirmationError",
    "ResumeDecision",
    "ResumeRejectedError",
    "SafeNextChoice",
    "SafeNextChoiceKind",
    "SimulatedEngineCrash",
    "TargetIdentity",
    "TargetIdentityMatch",
    "UnresolvedAction",
    "build_resume_confirmation",
    "extract_target_label",
    "verify_target_identity",
]
