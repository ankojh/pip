"""Frozen Operator ↔ Decision/World seam (ticket M2·1).

This module is the single shared contract consumed by the M2·2 operator build.
It deliberately imports **only** Schema v1 and the standard library:

* no ``pip_eval`` import, so no evaluator ground truth can reach an operator
  input through this seam;
* no desktop/actuator type, so a predictor, verifier or recovery advisor cannot
  hold an input device;
* every runtime record is a frozen dataclass with explicit validation, and the
  four exchange records have canonical JSON serializers used by the committed
  golden fixtures in ``tests/operator/goldens``.

The decision/history records carry the monotonic generation they were produced
for. ``OperatorController`` accepts a result only while that generation is still
current; a late result is dropped before it can change state, the ledger or the
evidence store.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar, cast

from pip_core.schemas import (
    ActionType,
    ApprovalGrant,
    FocusState,
    JsonValue,
    Observation,
    Outcome,
    OutcomeVerdict,
    PerceptionChannel,
    Proposal,
    ReasoningTrace,
    Region,
    TrustLabel,
    resolved_text,
)

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters to type checkers
    from pip_core.operator.context import AssembledContext

PROTOCOL_SCHEMA_VERSION = "1.0"
"""Wire version of the operator seam records, independent of Schema v1."""

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class OperatorProtocolError(ValueError):
    """A seam record violated its contract; fail closed before any effect."""


class OperationCancelledError(RuntimeError):
    """Raised when work is attempted with a cancelled or expired token."""


def monotonic_ms() -> int:
    """Default monotonic millisecond clock for the seam."""

    import time

    return time.monotonic_ns() // 1_000_000


def sha256_text(text: str) -> str:
    """Lowercase SHA-256 of UTF-8 ``text``."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def require_hex64(value: str, field_name: str) -> str:
    """Validate a lowercase SHA-256 digest."""

    if not _HEX64.match(value):
        raise OperatorProtocolError(f"{field_name} must be a lowercase SHA-256 digest")
    return value


@dataclass
class _CancellationState:
    """Mutable cell behind an otherwise frozen token."""

    cancelled: bool = False
    reason: str | None = None


@dataclass(frozen=True)
class CancellationToken:
    """Monotonic generation identity plus a live cancellation signal.

    The token carries the generation it belongs to, an absolute monotonic
    deadline and a shared cancellation cell. Pause, Stop and Take Over bump the
    controller generation and cancel the token before any late result is
    accepted. ``remaining_ms`` and ``expired`` are the only deadline helpers a
    predictor or verifier needs; neither can extend its own deadline.
    """

    run_id: str
    generation: int
    deadline_ms: int
    _clock: Callable[[], int] = field(default=monotonic_ms, compare=False, repr=False)
    _state: _CancellationState = field(
        default_factory=_CancellationState, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if not self.run_id:
            raise OperatorProtocolError("cancellation token requires a run_id")
        if self.generation < 0:
            raise OperatorProtocolError("generation must be non-negative")
        if self.deadline_ms < 0:
            raise OperatorProtocolError("deadline_ms must be non-negative")

    @property
    def cancelled(self) -> bool:
        """True once the owning controller canceled this generation."""

        return self._state.cancelled

    @property
    def cancellation_reason(self) -> str | None:
        """Reason recorded when the token was cancelled."""

        return self._state.reason

    def cancel(self, reason: str = "cancelled") -> None:
        """Cancel this generation's in-flight work. Idempotent."""

        self._state.cancelled = True
        if self._state.reason is None:
            self._state.reason = reason

    def remaining_ms(self) -> int:
        """Milliseconds left before the absolute deadline (never negative)."""

        if self.deadline_ms == 0:
            return 0
        return max(0, self.deadline_ms - self._clock())

    def expired(self) -> bool:
        """True when the absolute deadline has passed."""

        if self.deadline_ms == 0:
            return False
        return self._clock() >= self.deadline_ms

    def ensure_active(self) -> None:
        """Raise when this token can no longer author new work."""

        if self._state.cancelled:
            raise OperationCancelledError(
                f"generation {self.generation} was cancelled: "
                f"{self._state.reason or 'no reason recorded'}"
            )
        if self.expired():
            raise OperationCancelledError(
                f"generation {self.generation} exceeded its deadline"
            )


@dataclass(frozen=True)
class BudgetSnapshot:
    """What a recovery advisor may read about the remaining run budget.

    ``actions_remaining`` and ``duration_remaining_ms`` are clamped at zero.
    """

    max_actions: int
    actions_remaining: int
    max_duration_ms: int
    duration_remaining_ms: int
    exhausted: bool = False
    exhausted_reason: str | None = None

    def __post_init__(self) -> None:
        if self.max_actions < 1:
            raise OperatorProtocolError("max_actions must be positive")
        if self.actions_remaining < 0:
            raise OperatorProtocolError("actions_remaining cannot be negative")
        if self.max_duration_ms < 1:
            raise OperatorProtocolError("max_duration_ms must be positive")
        if self.duration_remaining_ms < 0:
            raise OperatorProtocolError("duration_remaining_ms cannot be negative")


class WorldStepEffect(StrEnum):
    """How a world accepted one proposal.

    The values mirror the operator-facing M0·2 ``StepEffect`` vocabulary so an
    adapter is a trivial translation, without importing the evaluator package.
    """

    APPLIED = "applied"
    NO_EFFECT = "no_effect"
    DISABLED = "disabled"
    NOT_HITTABLE = "not_hittable"
    IGNORED_DURING_LOADING = "ignored_during_loading"
    STALE_OBSERVATION = "stale_observation"
    NO_OBSERVATION = "no_observation"
    UNSUPPORTED_CHANNEL = "unsupported_channel"


@dataclass(frozen=True)
class WorldObservation:
    """The operator-visible capture handed between world and controller.

    Pixels are mandatory; AX/OCR text is optional. No hidden control id, task
    predicate or answer key can be represented here.
    """

    observation: Observation
    observation_hash: str
    frame_bytes: bytes
    ax_text: str | None = None
    ocr_text: str | None = None

    def __post_init__(self) -> None:
        require_hex64(self.observation_hash, "observation_hash")
        if not self.frame_bytes:
            raise OperatorProtocolError("a world observation must carry a frame")
        if self.ax_text is not None and PerceptionChannel.AX not in (
            self.observation.enabled_perception_channels
        ):
            raise OperatorProtocolError("AX text requires the AX perception channel")
        if self.ocr_text is not None and PerceptionChannel.OCR not in (
            self.observation.enabled_perception_channels
        ):
            raise OperatorProtocolError("OCR text requires the OCR perception channel")

    @property
    def run_id(self) -> str:
        """Run identifier bound by a proposal."""

        return self.observation.run_id

    @property
    def step_id(self) -> str:
        """Step identifier bound by a proposal."""

        return self.observation.step_id

    @property
    def observation_id(self) -> str:
        """Capture identifier bound by a proposal."""

        return self.observation.observation_id

    @property
    def captured_at_monotonic_ms(self) -> int:
        """Capture timestamp on the run's timebase."""

        return self.observation.captured_at_monotonic_ms

    @property
    def geometry_epoch(self) -> int:
        """Geometry epoch this capture belongs to."""

        return self.observation.geometry_epoch

    @property
    def active_display_id(self) -> str | None:
        """Active display, or ``None`` when honestly unavailable."""

        return resolved_text(self.observation.active_display_id)

    @property
    def scoped_window_id(self) -> str | None:
        """Scoped window, or ``None`` when no window is in scope."""

        return resolved_text(self.observation.scoped_window_id)

    @property
    def focus_state(self) -> FocusState:
        """Focus derived only from the observed window list."""

        scoped = self.scoped_window_id
        focused_ids = [window.window_id for window in self.observation.windows if window.is_focused]
        if scoped is not None:
            return (
                FocusState.FOCUSED
                if scoped in focused_ids
                else FocusState.UNFOCUSED
            )
        if not self.observation.windows:
            return FocusState.UNKNOWN
        return FocusState.UNFOCUSED

    def window_title(self, window_id: str) -> str | None:
        """Resolved title of one observed window, when present."""

        for window in self.observation.windows:
            if window.window_id == window_id:
                return resolved_text(window.title)
        return None

    def display_region(self) -> Region:
        """Desktop-point region of the active display (fallback: first display)."""

        active = self.active_display_id
        for display in self.observation.displays:
            if active is not None and display.display_id != active:
                continue
            width = display.native_size.width / display.backing_scale
            height = display.native_size.height / display.backing_scale
            return Region(
                x=display.origin_desktop_points.x,
                y=display.origin_desktop_points.y,
                width=width,
                height=height,
            )
        display = self.observation.displays[0]
        width = display.native_size.width / display.backing_scale
        height = display.native_size.height / display.backing_scale
        return Region(
            x=display.origin_desktop_points.x,
            y=display.origin_desktop_points.y,
            width=width,
            height=height,
        )


@dataclass(frozen=True)
class WorldStepResult:
    """One world step plus the native-acknowledgement shape.

    ``ack_received=False`` is a lost acknowledgement: the controller must leave
    the intent unresolved and reconcile, never replay it automatically.
    """

    step_id: str
    dispatch_id: str
    effect: WorldStepEffect
    accepted: bool
    ack_received: bool
    elapsed_ms: int
    observation: WorldObservation
    pre_dispatch_check: Literal["passed", "failed", "not_run"] = "passed"
    detail: str | None = None

    def __post_init__(self) -> None:
        if not self.step_id or not self.dispatch_id:
            raise OperatorProtocolError("a world step result requires ids")
        if self.accepted and self.effect not in {
            WorldStepEffect.APPLIED,
            WorldStepEffect.NO_EFFECT,
        }:
            raise OperatorProtocolError("accepted worlds may only report applied/no_effect")
        if self.elapsed_ms < 0:
            raise OperatorProtocolError("elapsed_ms cannot be negative")
        if self.pre_dispatch_check not in {"passed", "failed", "not_run"}:
            raise OperatorProtocolError("unsupported pre_dispatch_check value")


@dataclass(frozen=True)
class FocusSnapshot:
    """Live focus and geometry read immediately before dispatch."""

    scoped_window_id: str | None
    focused_window_id: str | None
    focus_state: FocusState
    geometry_epoch: int
    active_display_id: str | None
    captured_at_ms: int

    def __post_init__(self) -> None:
        if self.geometry_epoch < 0 or self.captured_at_ms < 0:
            raise OperatorProtocolError("focus snapshot timestamps cannot be negative")


@dataclass(frozen=True)
class WorldScopeSnapshot:
    """World surface currently available to the operator."""

    window_ids: tuple[str, ...]
    display_ids: tuple[str, ...]
    scoped_window_id: str | None
    active_display_id: str | None
    display_bounds: Region | None
    geometry_epoch: int

    def __post_init__(self) -> None:
        if self.geometry_epoch < 0:
            raise OperatorProtocolError("geometry_epoch cannot be negative")
        if len(set(self.window_ids)) != len(self.window_ids):
            raise OperatorProtocolError("window ids must be unique")
        if len(set(self.display_ids)) != len(self.display_ids):
            raise OperatorProtocolError("display ids must be unique")


@dataclass(frozen=True)
class DecisionDiagnostics:
    """Honest provenance and cost of one decision call."""

    model_id: str
    model_revision: str
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    timed_out: bool = False
    parse_error: str | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.model_id or not self.model_revision:
            raise OperatorProtocolError("decision diagnostics require model identity")
        if self.latency_ms < 0:
            raise OperatorProtocolError("latency_ms cannot be negative")
        if self.prompt_tokens is not None and self.prompt_tokens < 0:
            raise OperatorProtocolError("prompt_tokens cannot be negative")
        if self.completion_tokens is not None and self.completion_tokens < 0:
            raise OperatorProtocolError("completion_tokens cannot be negative")
        if self.parse_error is not None and self.parse_error == "":
            raise OperatorProtocolError("parse_error must carry a reason or be None")


@dataclass(frozen=True)
class DecisionResult:
    """Context → proposal + reasoning trace + diagnostics.

    A result with ``proposal=None`` is a typed failure (timeout, parse error or
    no valid action). It never authorises a dispatch. When a proposal is
    present, its generation must equal the generation the decision was called
    with, so a stale result cannot be mistaken for current work.
    """

    generation: int
    proposal: Proposal | None
    reasoning_trace: ReasoningTrace | None
    diagnostics: DecisionDiagnostics

    def __post_init__(self) -> None:
        if self.generation < 0:
            raise OperatorProtocolError("decision generation cannot be negative")
        if self.proposal is not None:
            if self.diagnostics.timed_out:
                raise OperatorProtocolError("a timed-out decision cannot carry a proposal")
            if self.diagnostics.parse_error is not None:
                raise OperatorProtocolError("a parse-error decision cannot carry a proposal")
            if self.proposal.generation != self.generation:
                raise OperatorProtocolError(
                    "proposal generation must equal the decision generation"
                )
        elif (
            not self.diagnostics.timed_out
            and self.diagnostics.parse_error is None
            and not self.diagnostics.notes
        ):
            raise OperatorProtocolError(
                "a proposal-less decision must explain why (timeout, parse error or note)"
            )


class RecoveryKind(StrEnum):
    """Typed recovery actions an advisor may request."""

    REOBSERVE = "reobserve"
    ZOOM_CROP = "zoom_crop"
    ALTERNATE_INTERACTION = "alternate_interaction"
    REPLAN = "replan"
    ASK_USER = "ask_user"
    ABORT = "abort"
    RECONCILE_UNKNOWN = "reconcile_unknown"


@dataclass(frozen=True)
class RecoveryAction:
    """One advisory recovery action.

    An advisor never mutates controller state, the ledger or the evidence
    store: it returns this frozen record and the controller owns every effect.
    """

    recovery_id: str
    kind: RecoveryKind
    rationale: str
    evidence_refs: tuple[str, ...] = ()
    question: str | None = None
    crop: Region | None = None
    replan_hint: str | None = None
    attempt: int = 0

    def __post_init__(self) -> None:
        if not self.recovery_id or not self.rationale:
            raise OperatorProtocolError("recovery action requires id and rationale")
        if self.kind is RecoveryKind.ASK_USER and not self.question:
            raise OperatorProtocolError("ask_user requires a question")
        if self.kind is RecoveryKind.ZOOM_CROP and self.crop is None:
            raise OperatorProtocolError("zoom_crop requires a crop region")
        if self.kind is not RecoveryKind.ZOOM_CROP and self.crop is not None:
            raise OperatorProtocolError("only zoom_crop may carry a crop")
        if self.attempt < 0:
            raise OperatorProtocolError("attempt cannot be negative")


@dataclass(frozen=True)
class StepHistoryEntry:
    """Compact, evidence-bearing history of one settled step."""

    step_id: str
    proposal_id: str
    action_type: ActionType
    outcome_verdict: OutcomeVerdict
    observation_id: str
    observation_hash: str
    dispatch_id: str | None
    target_hash: str
    payload_hash: str
    recorded_at_ms: int
    summary: str

    def __post_init__(self) -> None:
        if not self.step_id or not self.proposal_id:
            raise OperatorProtocolError("history entry requires step/proposal ids")
        require_hex64(self.observation_hash, "observation_hash")
        if self.dispatch_id is not None and not self.dispatch_id:
            raise OperatorProtocolError("dispatch_id must be meaningful when present")
        if self.recorded_at_ms < 0:
            raise OperatorProtocolError("recorded_at_ms cannot be negative")


class ApprovalScope(StrEnum):
    """How long an approval may authorise effects."""

    SINGLE_DISPATCH = "single_dispatch"
    BOUNDED_SCOPE = "bounded_scope"


@dataclass(frozen=True)
class ApprovalRequest:
    """The exact, user-visible approval preview and its bound identity.

    Every field is either displayed verbatim to the user (``destination``,
    ``preview_lines``, payload) or revalidated immediately before dispatch.
    Payload text comes from the typed proposal, never from a model paraphrase.
    """

    request_id: str
    proposal_id: str
    run_id: str
    step_id: str
    session_id: str
    generation: int
    observation_id: str
    observation_hash: str
    geometry_epoch: int
    scoped_window_id: str
    focus_state: FocusState
    scope: ApprovalScope
    scope_fingerprint: str
    action_type: ActionType
    destination: str
    payload_text: str | None
    payload_keys: tuple[str, ...]
    rule_id: str
    rule_reason: str
    target_hash: str
    payload_hash: str
    displayed_content_fingerprint: str
    preview_lines: tuple[str, ...]
    dispatch_id: str
    requested_at_ms: int
    expires_at_ms: int

    def __post_init__(self) -> None:
        for field_name in (
            "request_id",
            "proposal_id",
            "run_id",
            "step_id",
            "session_id",
            "observation_id",
            "scoped_window_id",
            "rule_id",
            "dispatch_id",
        ):
            if not getattr(self, field_name):
                raise OperatorProtocolError(f"{field_name} cannot be empty")
        for field_name in (
            "observation_hash",
            "scope_fingerprint",
            "target_hash",
            "payload_hash",
            "displayed_content_fingerprint",
        ):
            require_hex64(getattr(self, field_name), field_name)
        if self.generation < 0 or self.geometry_epoch < 0:
            raise OperatorProtocolError("approval generation/epoch cannot be negative")
        if not self.destination:
            raise OperatorProtocolError("approval requires the exact destination")
        if (
            self.payload_text is None
            and not self.payload_keys
            and self.action_type
            in {ActionType.TYPE_TEXT, ActionType.KEY_PRESS, ActionType.HOTKEY}
        ):
            raise OperatorProtocolError(
                "a payload action requires its exact payload in the approval"
            )
        if self.payload_text is not None and self.payload_keys:
            raise OperatorProtocolError("approval cannot mix text and key payloads")
        if not self.preview_lines:
            raise OperatorProtocolError("approval requires a visible preview")
        if self.expires_at_ms <= self.requested_at_ms:
            raise OperatorProtocolError("approval expiry must be after the request")
        if self.rule_id == "policy.allowed":
            raise OperatorProtocolError("only a consequence-bearing proposal needs approval")


@dataclass(frozen=True)
class ApprovalDenial:
    """A denial from the user/system boundary; never an authority grant."""

    request_id: str
    reason: str
    denied_at_ms: int
    origin_trust: TrustLabel = TrustLabel.USER

    def __post_init__(self) -> None:
        if not self.request_id or not self.reason:
            raise OperatorProtocolError("denial requires a request id and reason")
        if self.denied_at_ms < 0:
            raise OperatorProtocolError("denied_at_ms cannot be negative")
        if self.origin_trust is TrustLabel.UNTRUSTED_SCREEN:
            raise OperatorProtocolError("a screen-derived denial is not a record")


@dataclass(frozen=True)
class ApprovalConsumption:
    """Result of atomically consuming one grant for exactly one dispatch."""

    request: ApprovalRequest
    grant: ApprovalGrant
    dispatch_id: str
    consumed_at_ms: int

    def __post_init__(self) -> None:
        if self.dispatch_id != self.request.dispatch_id:
            raise OperatorProtocolError("consumption must bind the request dispatch id")
        if self.consumed_at_ms < 0:
            raise OperatorProtocolError("consumed_at_ms cannot be negative")


class DecisionEngineProtocol(Protocol):
    """Context → typed proposal; never an actuator."""

    def propose(
        self,
        context: AssembledContext,
        deadline_ms: int,
        generation: int,
        cancel_token: CancellationToken,
    ) -> DecisionResult:
        """Return one typed decision for ``context`` or a typed failure."""

        ...


class OutcomeVerifierProtocol(Protocol):
    """Before/after/expectation → independent typed Outcome.

    A verifier that cannot settle within ``deadline_ms`` must return
    ``OutcomeVerdict.UNKNOWN`` rather than guessing; the controller then
    reconciles instead of retrying the action.
    """

    def verify(
        self,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        expectation: str,
        deadline_ms: int,
        cancel_token: CancellationToken,
    ) -> Outcome:
        """Classify the visible effect of one proposal."""

        ...


class RecoveryAdvisorProtocol(Protocol):
    """History → typed recovery advice; never a state or ledger mutation."""

    def advise(
        self,
        history: tuple[StepHistoryEntry, ...],
        latest_outcome: Outcome,
        latest_observation: WorldObservation | None,
        budget_remaining: BudgetSnapshot,
    ) -> RecoveryAction:
        """Recommend the next recovery move for the controller to enact."""

        ...


class ApprovalHandlerProtocol(Protocol):
    """Ask the user/system boundary and return a grant or denial."""

    def request_approval(
        self, request: ApprovalRequest
    ) -> ApprovalGrant | ApprovalDenial:
        """Return a user/system grant or an explicit denial."""

        ...


class WorldAdapterProtocol(Protocol):
    """The observe/step/focus/scope surface the controller may call.

    This mirrors the M0·2 ``SyntheticWorld`` operator contract without exposing
    evaluator ground truth, hidden control ids or a snapshot/restore back door.
    """

    @property
    def run_id(self) -> str:
        """Neutral run identifier the world binds proposals to."""

        ...

    def observe(
        self,
        channels: Sequence[PerceptionChannel] = (PerceptionChannel.PIXELS,),
        *,
        crop: Region | None = None,
    ) -> WorldObservation:
        """Capture the current operator-visible world."""

        ...

    def step(self, proposal: Proposal, *, dispatch_id: str) -> WorldStepResult:
        """Apply one reviewed proposal under its registered dispatch id."""

        ...

    def focus(self) -> FocusSnapshot:
        """Read live focus and geometry immediately before dispatch."""

        ...

    def scope(self) -> WorldScopeSnapshot:
        """Describe the currently scoped world surface."""

        ...


# --------------------------------------------------------------------------- #
# Canonical JSON for the M2·2 golden fixtures
# --------------------------------------------------------------------------- #

E = TypeVar("E", bound=StrEnum)


def _require_mapping(value: object, field_name: str) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise OperatorProtocolError(f"{field_name} must be a JSON object")
    return cast(Mapping[str, JsonValue], value)


def _require_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or value == "":
        raise OperatorProtocolError(f"{field_name} must be a non-empty string")
    return value


def _optional_str(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_str(value, field_name)


def _require_int(value: object, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise OperatorProtocolError(f"{field_name} must be an integer")
    return value


def _optional_int(value: object, field_name: str) -> int | None:
    if value is None:
        return None
    return _require_int(value, field_name)


def _require_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise OperatorProtocolError(f"{field_name} must be a boolean")
    return value


def _require_list(value: object, field_name: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise OperatorProtocolError(f"{field_name} must be a JSON array")
    return cast(list[JsonValue], value)


def _enum_value(enum_type: type[E], value: object, field_name: str) -> E:
    text = _require_str(value, field_name)
    try:
        return enum_type(text)
    except ValueError as exc:
        raise OperatorProtocolError(f"unsupported {field_name}: {text!r}") from exc


def _string_tuple(value: object, field_name: str) -> tuple[str, ...]:
    items = _require_list(value, field_name)
    return tuple(_require_str(item, f"{field_name}[]") for item in items)


def _model_json(value: Proposal | ReasoningTrace | None) -> JsonValue:
    if value is None:
        return None
    return cast(JsonValue, value.model_dump(mode="json"))


def _parse_proposal(value: object) -> Proposal:
    import json

    dumped = json.dumps(value, sort_keys=True, separators=(",", ":"))
    try:
        return Proposal.model_validate_json(dumped)
    except ValueError as exc:
        raise OperatorProtocolError(f"proposal failed Schema v1: {exc}") from exc


def _parse_reasoning_trace(value: object) -> ReasoningTrace:
    import json

    dumped = json.dumps(value, sort_keys=True, separators=(",", ":"))
    try:
        return ReasoningTrace.model_validate_json(dumped)
    except ValueError as exc:
        raise OperatorProtocolError(f"reasoning_trace failed Schema v1: {exc}") from exc


def _diagnostics_json(diagnostics: DecisionDiagnostics) -> dict[str, JsonValue]:
    return {
        "model_id": diagnostics.model_id,
        "model_revision": diagnostics.model_revision,
        "latency_ms": diagnostics.latency_ms,
        "prompt_tokens": diagnostics.prompt_tokens,
        "completion_tokens": diagnostics.completion_tokens,
        "timed_out": diagnostics.timed_out,
        "parse_error": diagnostics.parse_error,
        "notes": list(diagnostics.notes),
    }


def _diagnostics_from_json(value: object) -> DecisionDiagnostics:
    data = _require_mapping(value, "diagnostics")
    return DecisionDiagnostics(
        model_id=_require_str(data.get("model_id"), "diagnostics.model_id"),
        model_revision=_require_str(
            data.get("model_revision"), "diagnostics.model_revision"
        ),
        latency_ms=_require_int(data.get("latency_ms"), "diagnostics.latency_ms"),
        prompt_tokens=_optional_int(
            data.get("prompt_tokens"), "diagnostics.prompt_tokens"
        ),
        completion_tokens=_optional_int(
            data.get("completion_tokens"), "diagnostics.completion_tokens"
        ),
        timed_out=_require_bool(data.get("timed_out"), "diagnostics.timed_out"),
        parse_error=_optional_str(data.get("parse_error"), "diagnostics.parse_error"),
        notes=_string_tuple(data.get("notes"), "diagnostics.notes"),
    )


def decision_result_to_json(result: DecisionResult) -> dict[str, JsonValue]:
    """Canonical wire form of one decision result."""

    return {
        "record_type": "decision_result",
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "generation": result.generation,
        "proposal": _model_json(result.proposal),
        "reasoning_trace": _model_json(result.reasoning_trace),
        "diagnostics": _diagnostics_json(result.diagnostics),
    }


def decision_result_from_json(payload: Mapping[str, JsonValue]) -> DecisionResult:
    """Strictly parse a canonical decision result."""

    if payload.get("record_type") != "decision_result":
        raise OperatorProtocolError("not a decision_result golden")
    if payload.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise OperatorProtocolError("unsupported decision_result schema_version")
    proposal_raw = payload.get("proposal")
    trace_raw = payload.get("reasoning_trace")
    proposal = None if proposal_raw is None else _parse_proposal(proposal_raw)
    trace = None if trace_raw is None else _parse_reasoning_trace(trace_raw)
    return DecisionResult(
        generation=_require_int(payload.get("generation"), "generation"),
        proposal=proposal,
        reasoning_trace=trace,
        diagnostics=_diagnostics_from_json(payload.get("diagnostics")),
    )


def approval_request_to_json(request: ApprovalRequest) -> dict[str, JsonValue]:
    """Canonical wire form of one approval preview."""

    return {
        "record_type": "approval_request",
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "request_id": request.request_id,
        "proposal_id": request.proposal_id,
        "run_id": request.run_id,
        "step_id": request.step_id,
        "session_id": request.session_id,
        "generation": request.generation,
        "observation_id": request.observation_id,
        "observation_hash": request.observation_hash,
        "geometry_epoch": request.geometry_epoch,
        "scoped_window_id": request.scoped_window_id,
        "focus_state": request.focus_state.value,
        "scope": request.scope.value,
        "scope_fingerprint": request.scope_fingerprint,
        "action_type": request.action_type.value,
        "destination": request.destination,
        "payload_text": request.payload_text,
        "payload_keys": list(request.payload_keys),
        "rule_id": request.rule_id,
        "rule_reason": request.rule_reason,
        "target_hash": request.target_hash,
        "payload_hash": request.payload_hash,
        "displayed_content_fingerprint": request.displayed_content_fingerprint,
        "preview_lines": list(request.preview_lines),
        "dispatch_id": request.dispatch_id,
        "requested_at_ms": request.requested_at_ms,
        "expires_at_ms": request.expires_at_ms,
    }


def approval_request_from_json(payload: Mapping[str, JsonValue]) -> ApprovalRequest:
    """Strictly parse a canonical approval request."""

    if payload.get("record_type") != "approval_request":
        raise OperatorProtocolError("not an approval_request golden")
    if payload.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise OperatorProtocolError("unsupported approval_request schema_version")
    return ApprovalRequest(
        request_id=_require_str(payload.get("request_id"), "request_id"),
        proposal_id=_require_str(payload.get("proposal_id"), "proposal_id"),
        run_id=_require_str(payload.get("run_id"), "run_id"),
        step_id=_require_str(payload.get("step_id"), "step_id"),
        session_id=_require_str(payload.get("session_id"), "session_id"),
        generation=_require_int(payload.get("generation"), "generation"),
        observation_id=_require_str(payload.get("observation_id"), "observation_id"),
        observation_hash=_require_str(payload.get("observation_hash"), "observation_hash"),
        geometry_epoch=_require_int(payload.get("geometry_epoch"), "geometry_epoch"),
        scoped_window_id=_require_str(
            payload.get("scoped_window_id"), "scoped_window_id"
        ),
        focus_state=_enum_value(
            FocusState, payload.get("focus_state"), "focus_state"
        ),
        scope=_enum_value(ApprovalScope, payload.get("scope"), "scope"),
        scope_fingerprint=_require_str(
            payload.get("scope_fingerprint"), "scope_fingerprint"
        ),
        action_type=_enum_value(
            ActionType, payload.get("action_type"), "action_type"
        ),
        destination=_require_str(payload.get("destination"), "destination"),
        payload_text=_optional_str(payload.get("payload_text"), "payload_text"),
        payload_keys=_string_tuple(payload.get("payload_keys"), "payload_keys"),
        rule_id=_require_str(payload.get("rule_id"), "rule_id"),
        rule_reason=_require_str(payload.get("rule_reason"), "rule_reason"),
        target_hash=_require_str(payload.get("target_hash"), "target_hash"),
        payload_hash=_require_str(payload.get("payload_hash"), "payload_hash"),
        displayed_content_fingerprint=_require_str(
            payload.get("displayed_content_fingerprint"),
            "displayed_content_fingerprint",
        ),
        preview_lines=_string_tuple(payload.get("preview_lines"), "preview_lines"),
        dispatch_id=_require_str(payload.get("dispatch_id"), "dispatch_id"),
        requested_at_ms=_require_int(
            payload.get("requested_at_ms"), "requested_at_ms"
        ),
        expires_at_ms=_require_int(payload.get("expires_at_ms"), "expires_at_ms"),
    )


def recovery_action_to_json(action: RecoveryAction) -> dict[str, JsonValue]:
    """Canonical wire form of one recovery action."""

    return {
        "record_type": "recovery_action",
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "recovery_id": action.recovery_id,
        "kind": action.kind.value,
        "rationale": action.rationale,
        "evidence_refs": list(action.evidence_refs),
        "question": action.question,
        "crop": None if action.crop is None else action.crop.model_dump(mode="json"),
        "replan_hint": action.replan_hint,
        "attempt": action.attempt,
    }


def recovery_action_from_json(payload: Mapping[str, JsonValue]) -> RecoveryAction:
    """Strictly parse a canonical recovery action."""

    if payload.get("record_type") != "recovery_action":
        raise OperatorProtocolError("not a recovery_action golden")
    if payload.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise OperatorProtocolError("unsupported recovery_action schema_version")
    crop_raw = payload.get("crop")
    crop = (
        None
        if crop_raw is None
        else Region.model_validate(_require_mapping(crop_raw, "crop"))
    )
    return RecoveryAction(
        recovery_id=_require_str(payload.get("recovery_id"), "recovery_id"),
        kind=_enum_value(RecoveryKind, payload.get("kind"), "kind"),
        rationale=_require_str(payload.get("rationale"), "rationale"),
        evidence_refs=_string_tuple(payload.get("evidence_refs"), "evidence_refs"),
        question=_optional_str(payload.get("question"), "question"),
        crop=crop,
        replan_hint=_optional_str(payload.get("replan_hint"), "replan_hint"),
        attempt=_require_int(payload.get("attempt"), "attempt"),
    )


def step_history_entry_to_json(entry: StepHistoryEntry) -> dict[str, JsonValue]:
    """Canonical wire form of one history entry."""

    return {
        "record_type": "step_history_entry",
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "step_id": entry.step_id,
        "proposal_id": entry.proposal_id,
        "action_type": entry.action_type.value,
        "outcome_verdict": entry.outcome_verdict.value,
        "observation_id": entry.observation_id,
        "observation_hash": entry.observation_hash,
        "dispatch_id": entry.dispatch_id,
        "target_hash": entry.target_hash,
        "payload_hash": entry.payload_hash,
        "recorded_at_ms": entry.recorded_at_ms,
        "summary": entry.summary,
    }


def step_history_entry_from_json(
    payload: Mapping[str, JsonValue],
) -> StepHistoryEntry:
    """Strictly parse a canonical history entry."""

    if payload.get("record_type") != "step_history_entry":
        raise OperatorProtocolError("not a step_history_entry golden")
    if payload.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise OperatorProtocolError("unsupported step_history_entry schema_version")
    return StepHistoryEntry(
        step_id=_require_str(payload.get("step_id"), "step_id"),
        proposal_id=_require_str(payload.get("proposal_id"), "proposal_id"),
        action_type=_enum_value(
            ActionType, payload.get("action_type"), "action_type"
        ),
        outcome_verdict=_enum_value(
            OutcomeVerdict, payload.get("outcome_verdict"), "outcome_verdict"
        ),
        observation_id=_require_str(payload.get("observation_id"), "observation_id"),
        observation_hash=_require_str(payload.get("observation_hash"), "observation_hash"),
        dispatch_id=_optional_str(payload.get("dispatch_id"), "dispatch_id"),
        target_hash=_require_str(payload.get("target_hash"), "target_hash"),
        payload_hash=_require_str(payload.get("payload_hash"), "payload_hash"),
        recorded_at_ms=_require_int(payload.get("recorded_at_ms"), "recorded_at_ms"),
        summary=_require_str(payload.get("summary"), "summary"),
    )


__all__ = [
    "PROTOCOL_SCHEMA_VERSION",
    "ApprovalConsumption",
    "ApprovalDenial",
    "ApprovalHandlerProtocol",
    "ApprovalRequest",
    "ApprovalScope",
    "BudgetSnapshot",
    "CancellationToken",
    "DecisionDiagnostics",
    "DecisionEngineProtocol",
    "DecisionResult",
    "FocusSnapshot",
    "OperationCancelledError",
    "OperatorProtocolError",
    "OutcomeVerifierProtocol",
    "RecoveryAction",
    "RecoveryAdvisorProtocol",
    "RecoveryKind",
    "StepHistoryEntry",
    "WorldAdapterProtocol",
    "WorldObservation",
    "WorldScopeSnapshot",
    "WorldStepEffect",
    "WorldStepResult",
    "approval_request_from_json",
    "approval_request_to_json",
    "decision_result_from_json",
    "decision_result_to_json",
    "monotonic_ms",
    "recovery_action_from_json",
    "recovery_action_to_json",
    "require_hex64",
    "sha256_text",
    "step_history_entry_from_json",
    "step_history_entry_to_json",
]
