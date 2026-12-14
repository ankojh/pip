"""Shared Schema v1 primitives: enums, the absence marker, and strict base models.

Design rules enforced here (PLAN §04, §05, §10):

* One trust enum (:class:`TrustLabel`) for every record. Screen, AX and DOM data
  are always ``untrusted_screen``; memory conveys no authority.
* Unavailable or redacted data is never ``0`` or ``""``. Scalars that can be
  unavailable use an :class:`AbsentField` carrying an :class:`AbsentReason`.
* Every record is frozen, forbids unknown keys, and validates strictly against
  ``schema_version = "1.0"`` so unknown versions fail closed.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated, Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import TypeAliasType

from pip_core import SCHEMA_VERSION

SCHEMA_VERSION_LITERAL = Literal["1.0"]
"""The only accepted wire schema version. Bumping it requires a new goldens set."""

HEX64_PATTERN = r"^[0-9a-f]{64}$"
"""Lowercase SHA-256 hex digest, the only accepted artifact/fingerprint form."""

_SHA256_RE = re.compile(HEX64_PATTERN)

MAX_COORDINATE = 100_000.0
"""Upper bound for a desktop point in display points or captured image pixels."""

MAX_TEXT_PAYLOAD_CHARS = 10_000
"""Upper bound for a typed text payload, so a proposal cannot be an unbounded blob."""


class StrictModel(BaseModel):
    """Frozen, extra-forbidding, strict-coercion base for every Schema v1 record."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, use_enum_values=False)


class AbsentReason(StrEnum):
    """Why a field carries no value. Never conflate absence with zero/empty."""

    NOT_EXPOSED = "not_exposed"
    REDACTED_BY_PROVIDER = "redacted_by_provider"
    REDACTED_BY_POLICY = "redacted_by_policy"
    PRUNED = "pruned"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    MISSING_ARTIFACT = "missing_artifact"
    EXPIRED = "expired"
    NOT_APPLICABLE = "not_applicable"


class TrustLabel(StrEnum):
    """Single trust enum shared by every record (PLAN §05)."""

    SYSTEM = "system"
    USER = "user"
    UNTRUSTED_SCREEN = "untrusted_screen"
    MEMORY = "memory"


SCREEN_DERIVED_TRUST = frozenset(
    {TrustLabel.UNTRUSTED_SCREEN}
)
"""Every pixel/AX/OCR/DOM-derived record must carry exactly this trust label."""


class ReasoningProvenance(StrEnum):
    """Where a reasoning trace came from; governs which raw fields may be populated."""

    NATIVE_THINKING = "native_thinking"
    PROMPTED_COT = "prompted_cot"
    HUMAN_EDITED = "human_edited"
    PROVIDER_SUMMARIZED = "provider_summarized"
    REDACTED_BY_PROVIDER = "redacted_by_provider"


NO_RAW_REASONING = frozenset(
    {ReasoningProvenance.PROVIDER_SUMMARIZED, ReasoningProvenance.REDACTED_BY_PROVIDER}
)
"""Provenances that must never populate raw thinking text or raw token counts."""


class ActionType(StrEnum):
    """The closed set of desktop actions a proposal may request."""

    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    MOVE = "move"
    DRAG = "drag"
    SCROLL = "scroll"
    TYPE_TEXT = "type_text"
    KEY_PRESS = "key_press"
    HOTKEY = "hotkey"
    WAIT = "wait"
    FINISH = "finish"
    ABORT = "abort"


TARGETED_ACTIONS = frozenset(
    {
        ActionType.CLICK,
        ActionType.DOUBLE_CLICK,
        ActionType.RIGHT_CLICK,
        ActionType.MOVE,
        ActionType.DRAG,
        ActionType.SCROLL,
    }
)
"""Actions that must name a target (point, region or element reference)."""

PAYLOAD_ACTIONS = frozenset({ActionType.TYPE_TEXT, ActionType.KEY_PRESS, ActionType.HOTKEY})
"""Actions that must carry a bound payload (text or key sequence)."""

TARGETLESS_ACTIONS = frozenset({ActionType.WAIT, ActionType.FINISH, ActionType.ABORT})


class PolicyVerdict(StrEnum):
    """Policy outcome for a proposal."""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class DispatchStatus(StrEnum):
    """Lifecycle of a dispatched intent. Registration precedes any posted effect."""

    PREPARED = "prepared"
    POSTED = "posted"
    REJECTED = "rejected"
    CANCELED = "canceled"
    UNRESOLVED = "unresolved"
    VERIFIED = "verified"


class OutcomeVerdict(StrEnum):
    """Independent verification verdict for a step."""

    CONFIRMED = "confirmed"
    CONTRADICTED = "contradicted"
    UNKNOWN = "unknown"


class PerceptionChannel(StrEnum):
    """Perception channels that produced an observation. Pixels are the default."""

    PIXELS = "pixels"
    AX = "ax"
    OCR = "ocr"
    DOM = "dom"


class CoordinateSpace(StrEnum):
    """Coordinate space a proposal point is expressed in."""

    DESKTOP_POINTS = "desktop_points"
    IMAGE_PIXELS = "image_pixels"


class FocusState(StrEnum):
    """Focus state captured at pre-dispatch time."""

    FOCUSED = "focused"
    UNFOCUSED = "unfocused"
    UNKNOWN = "unknown"


class VerifierSignalType(StrEnum):
    """Independent evidence sources a verifier may combine."""

    PIXEL_DIFF = "pixel_diff"
    AX_TREE_DIFF = "ax_tree_diff"
    WINDOW_TITLE = "window_title"
    ELEMENT_STATE = "element_state"
    OCR_TEXT = "ocr_text"
    MODEL_CRITIQUE = "model_critique"
    HUMAN_CORRECTION = "human_correction"


class ConfigStage(StrEnum):
    """Stage/category a catalog control belongs to (PLAN §06)."""

    PERCEPTION = "perception"
    CONTEXT = "context"
    DECODING = "decoding"
    REASONING = "reasoning"
    ACTIONS = "actions"
    MEMORY = "memory"
    EXECUTION = "execution"


class DisclosureLevel(StrEnum):
    """Progressive disclosure level of a catalog control."""

    L1 = "L1"
    L3_COMMON = "L3_common"
    L3_ADVANCED = "L3_advanced"
    L4 = "L4"


class ConfigValueType(StrEnum):
    """Data type of a catalog control's value."""

    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    STRING = "string"
    ENUM = "enum"


class ConfigResetRule(StrEnum):
    """How a control resets; a control without a reset rule is not shippable."""

    RESET_TO_DEFAULT = "reset_to_default"
    RESET_TO_PROFILE = "reset_to_profile"
    NOT_RESETTABLE = "not_resettable"


class EffectScope(StrEnum):
    """When a changed control takes effect."""

    NEXT_PREDICTION = "next_prediction"
    NEXT_STEP = "next_step"
    MODEL_RELOAD = "model_reload"
    NEW_RUN = "new_run"


class EventType(StrEnum):
    """Append-only event catalogue for a run."""

    RUN_STARTED = "run_started"
    RUN_FINISHED = "run_finished"
    OBSERVATION_CAPTURED = "observation_captured"
    CONTEXT_ASSEMBLED = "context_assembled"
    REASONING_RECORDED = "reasoning_recorded"
    PROPOSAL_CREATED = "proposal_created"
    POLICY_DECIDED = "policy_decided"
    APPROVAL_GRANTED = "approval_granted"
    DISPATCH_PREPARED = "dispatch_prepared"
    DISPATCH_POSTED = "dispatch_posted"
    DISPATCH_REJECTED = "dispatch_rejected"
    OUTCOME_VERIFIED = "outcome_verified"
    HOOK_INVOKED = "hook_invoked"
    CONFIG_APPLIED = "config_applied"
    ERROR = "error"
    CANCELLED = "cancelled"
    UNRESOLVED = "unresolved"


class HookStage(StrEnum):
    """Every pipeline boundary that supports taps and mutating middleware."""

    ON_OBSERVE = "on_observe"
    ON_CONTEXT = "on_context"
    ON_PROMPT = "on_prompt"
    ON_REASON = "on_reason"
    ON_PROPOSE = "on_propose"
    ON_REVIEW = "on_review"
    ON_VERIFY = "on_verify"
    ON_MEMORY = "on_memory"


class HookMode(StrEnum):
    """Read-only taps observe; mutating middleware may return a bounded diff."""

    READ_ONLY_TAP = "read_only_tap"
    MUTATING_MIDDLEWARE = "mutating_middleware"


class HookProvenance(StrEnum):
    """Who supplied a hook; recorded so a trace can attribute behaviour."""

    BUILTIN = "builtin"
    USER_CONFIG = "user_config"
    SKILL_PACKAGE = "skill_package"
    WORKBENCH = "workbench"


class HookOutcome(StrEnum):
    """Result of one hook invocation."""

    APPLIED = "applied"
    SKIPPED = "skipped"
    TIMEOUT = "timeout"
    ERROR = "error"
    REJECTED = "rejected"


T = TypeVar("T")


class AbsentField(StrictModel, Generic[T]):
    """Explicit marker for data that is unavailable, redacted, pruned or unsupported.

    The field carries no value member at all, so a consumer cannot accidentally
    read ``0``/``""`` where the runtime has nothing truthful to report. ``type_hint``
    names the logical type of the missing value (``"int"``, ``"str"``, ...) so a UI
    can render an honest placeholder without inventing data.
    """

    absent_reason: AbsentReason
    type_hint: str | None = None
    field_hint: str | None = None

    @model_validator(mode="after")
    def _reason_is_concrete(self) -> AbsentField[T]:
        if self.absent_reason is None:  # pragma: no cover - enum field cannot be null
            raise ValueError("absent_reason is required; absence must be explained")
        return self


AbsentString = Annotated[
    str | AbsentField[str], Field(union_mode="left_to_right")
]
AbsentInt = Annotated[int | AbsentField[int], Field(union_mode="left_to_right")]
AbsentFloat = Annotated[
    float | AbsentField[float], Field(union_mode="left_to_right")
]
AbsentBool = Annotated[bool | AbsentField[bool], Field(union_mode="left_to_right")]


def is_absent(value: object) -> bool:
    """True when ``value`` is an :class:`AbsentField` marker rather than data."""

    return isinstance(value, AbsentField)


def resolved_text(value: str | AbsentField[str]) -> str | None:
    """Return the string value, or ``None`` when the field is explicitly absent."""

    return None if isinstance(value, AbsentField) else value


def resolved_int(value: int | AbsentField[int]) -> int | None:
    """Return the integer value, or ``None`` when the field is explicitly absent."""

    return None if isinstance(value, AbsentField) else value


JsonScalar = bool | int | float | str | None

# PEP 695 / TypeAliasType keeps the recursive JSON value alias resolvable. An
# implicit `list["JsonValue"]` alias makes pydantic recurse while resolving it.
JsonValue = TypeAliasType(  # type: ignore[misc]
    "JsonValue",
    JsonScalar | list["JsonValue"] | dict[str, "JsonValue"],  # type: ignore[misc]
)


class Point(StrictModel):
    """A point in a declared coordinate space, bounded to plausible desktop values."""

    x: float = Field(ge=0.0, le=MAX_COORDINATE)
    y: float = Field(ge=0.0, le=MAX_COORDINATE)


class Size(StrictModel):
    """A non-negative size in pixels or points."""

    width: float = Field(gt=0.0, le=MAX_COORDINATE)
    height: float = Field(gt=0.0, le=MAX_COORDINATE)


class Region(StrictModel):
    """An axis-aligned rectangle in a declared coordinate space."""

    x: float = Field(ge=0.0, le=MAX_COORDINATE)
    y: float = Field(ge=0.0, le=MAX_COORDINATE)
    width: float = Field(gt=0.0, le=MAX_COORDINATE)
    height: float = Field(gt=0.0, le=MAX_COORDINATE)

    def contains(self, point: Point) -> bool:
        """True when ``point`` lies inside this region (inclusive edges)."""

        return (
            self.x <= point.x <= self.x + self.width
            and self.y <= point.y <= self.y + self.height
        )


class SchemaStamp(StrictModel):
    """Common schema version stamp for standalone records."""

    schema_version: SCHEMA_VERSION_LITERAL = "1.0"


def ensure_schema_version(value: Any, expected: str = SCHEMA_VERSION) -> Any:
    """Fail closed on any schema version other than ``expected``."""

    if value != expected:
        raise ValueError(f"unsupported schema_version {value!r}; expected {expected!r}")
    return value


__all__ = [
    "MAX_COORDINATE",
    "MAX_TEXT_PAYLOAD_CHARS",
    "NO_RAW_REASONING",
    "PAYLOAD_ACTIONS",
    "SCHEMA_VERSION",
    "SCHEMA_VERSION_LITERAL",
    "SCREEN_DERIVED_TRUST",
    "TARGETED_ACTIONS",
    "TARGETLESS_ACTIONS",
    "AbsentBool",
    "AbsentField",
    "AbsentFloat",
    "AbsentInt",
    "AbsentReason",
    "AbsentString",
    "ActionType",
    "ConfigResetRule",
    "ConfigStage",
    "ConfigValueType",
    "CoordinateSpace",
    "DisclosureLevel",
    "DispatchStatus",
    "EffectScope",
    "EventType",
    "FocusState",
    "HookMode",
    "HookOutcome",
    "HookProvenance",
    "HookStage",
    "JsonScalar",
    "JsonValue",
    "OutcomeVerdict",
    "PerceptionChannel",
    "Point",
    "PolicyVerdict",
    "ReasoningProvenance",
    "Region",
    "SchemaStamp",
    "Size",
    "StrictModel",
    "TrustLabel",
    "VerifierSignalType",
    "ensure_schema_version",
    "is_absent",
    "resolved_int",
    "resolved_text",
]
