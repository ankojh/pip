"""Typed records for the layered long-term memory store (M5·2).

The store keeps four layers strictly apart:

* :class:`WorkingState` — ephemeral in-run state. It is never a retrieval
  candidate and never becomes a long-term procedure.
* :class:`FactPreference` — user-confirmed or model-inferred facts and
  preferences with explicit scope, freshness and confidence.
* :class:`RedactedEpisode` — an honestly redacted summary of one independently
  verified run. Raw frames and secrets are never retained.
* :class:`ParameterizedProcedure` — typed subgoals, visual/AX preconditions,
  expected transitions and recovery branches. There is no coordinate field, no
  credential field and no approval field anywhere in the model.

Every retrieved record carries ``trust_label = memory`` and frozen
``authority = "none"`` flags. A memory item cannot grant an
:class:`~pip_core.schemas.ApprovalGrant`, widen scope or rewrite an immutable
policy rule; user-confirmed provenance changes trust in the *data*, never
authority over effects.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import (
    OutcomeVerdict,
    StrictModel,
    TrustLabel,
    VerifierSignalType,
)
from pip_core.store.redaction import canonical_json

MEMORY_RECORD_VERSION = "1.0"
"""Version stamp for memory records returned by the store."""

MEMORY_PROFILE_CONFIG_VERSION = "1.0"
"""Version of the profile-level quarantine/retrieval configuration."""

OPAQUE_ID_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,63}$"
"""Opaque memory/run identifier; never a path or free-form sentence."""

_TEMPLATE_PARAMETER = re.compile(r"\{([a-z][a-z0-9_]{0,31})\}")
_PARAMETER_NAME = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_COORDINATE_LIKE = re.compile(
    r"\b\d{1,5}(?:\.\d+)?\s*(?:,|x)\s*\d{1,5}(?:\.\d+)?\b"
)
_PIXEL_LIKE = re.compile(r"(?i)\b\d{1,5}(?:\.\d+)?\s*(?:px|pixels?)\b")


class MemoryLayer(StrEnum):
    """The four memory layers, ordered from shortest to longest lived."""

    WORKING_STATE = "working_state"
    FACT_PREFERENCE = "fact_preference"
    REDACTED_EPISODE = "redacted_episode"
    PARAMETERIZED_PROCEDURE = "parameterized_procedure"


class MemoryProvenance(StrEnum):
    """Where one item came from; facts only permit the first two."""

    USER_CONFIRMED = "user_confirmed"
    MODEL_INFERRED = "model_inferred"
    VERIFIED_RUN = "verified_run"
    USER_DEMONSTRATION = "user_demonstration"


FactProvenance = MemoryProvenance
"""Facts may only use the ``user_confirmed``/``model_inferred`` members.

The alias keeps fact-specific call sites readable while sharing the one enum
type with every other memory layer, so a strict pydantic field can never reject
an equal-valued enum instance from another class.
"""


class MemoryScope(StrEnum):
    """Retrieval scope of one remembered item."""

    GLOBAL = "global"
    PROFILE = "profile"
    RUN = "run"


class MemoryWriteScope(StrEnum):
    """Explicit user opt-in governing what extraction may persist.

    ``DISABLED`` still permits an ephemeral :class:`WorkingState`; it refuses
    every long-term write with a typed error. Demonstrations require the widest
    opt-in and are never inferred from a normal verified run.
    """

    DISABLED = "disabled"
    FACTS_ONLY = "facts_only"
    VERIFIED_RUNS = "verified_runs"
    VERIFIED_RUNS_AND_DEMONSTRATIONS = "verified_runs_and_demonstrations"


class QuarantineState(StrEnum):
    """Reuse state of one parameterized procedure."""

    ACTIVE = "active"
    QUARANTINED = "quarantined"
    NEEDS_REVIEW = "needs_review"


class ValidationStatus(StrEnum):
    """Whether the candidate passed isolated synthetic validation."""

    UNVALIDATED = "unvalidated"
    SANDBOX_VALIDATED = "sandbox_validated"
    SANDBOX_FAILED = "sandbox_failed"


class PreconditionKind(StrEnum):
    """The live signals a procedure precondition may verify."""

    AX_ELEMENT = "ax_element"
    VISUAL_TEXT = "visual_text"
    WINDOW_TITLE = "window_title"


class ProcedureActionKind(StrEnum):
    """Typed, coordinate-free actions a subgoal may request."""

    CLICK_AX = "click_ax"
    WAIT_FOR_AX = "wait_for_ax"


class DeletionTargetKind(StrEnum):
    """What a cascading deletion targets."""

    MEMORY_ITEM = "memory_item"
    SOURCE_RUN = "source_run"


class MemoryProfileConfig(StrictModel):
    """Versioned profile policy for quarantine and retrieval budgets."""

    config_version: Literal["1.0"] = "1.0"
    max_consecutive_mismatches: int = Field(default=2, ge=1, le=50)
    max_retrieval_tokens: int = Field(default=512, ge=1, le=1_000_000)
    episode_ttl_ms: int = Field(default=90 * 24 * 60 * 60 * 1000, ge=1)
    procedure_ttl_ms: int = Field(default=180 * 24 * 60 * 60 * 1000, ge=1)
    require_live_precondition_verification: Literal[True] = True
    working_state_ephemeral: Literal[True] = True

    def config_hash(self) -> str:
        """Stable SHA-256 of the versioned profile configuration."""

        return hashlib.sha256(canonical_json(self.model_dump(mode="json"))).hexdigest()


class ProcedureParameter(StrictModel):
    """One named value a procedure binds from the live goal or context."""

    name: str = Field(min_length=1, max_length=32, pattern=_PARAMETER_NAME.pattern)
    description: str = Field(min_length=1, max_length=300)
    required: bool = True
    default: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _default_is_usable(self) -> Self:
        if self.default is not None and not self.default.strip():
            raise ValueError("a procedure parameter default cannot be blank")
        return self


class ProcedurePrecondition(StrictModel):
    """One visual/AX precondition verified against the live observation."""

    precondition_id: str = Field(min_length=1, max_length=64)
    kind: PreconditionKind
    description: str = Field(min_length=1, max_length=300)
    text_template: str = Field(min_length=1, max_length=300)
    role: str | None = Field(default=None, max_length=64)
    required: bool = True

    @model_validator(mode="after")
    def _precondition_is_live_and_coordinate_free(self) -> Self:
        if self.kind is PreconditionKind.AX_ELEMENT and not self.role:
            raise ValueError("an AX precondition must name the expected AX role")
        if self.kind is not PreconditionKind.AX_ELEMENT and self.role is not None:
            raise ValueError("only AX preconditions may name a role")
        if _COORDINATE_LIKE.search(self.text_template) or _PIXEL_LIKE.search(
            self.text_template
        ):
            raise ValueError(
                "precondition templates must not encode fixed coordinates or pixels"
            )
        _validate_template_braces(self.text_template)
        return self


class ProcedureSubgoalAction(StrictModel):
    """Typed dispatch intent for one subgoal, resolved against live AX nodes."""

    kind: ProcedureActionKind
    role: str | None = Field(default=None, max_length=64)
    name_template: str = Field(min_length=1, max_length=300)
    duration_ms: int | None = Field(default=None, ge=0, le=60_000)

    @model_validator(mode="after")
    def _action_matches_kind(self) -> Self:
        if _COORDINATE_LIKE.search(self.name_template) or _PIXEL_LIKE.search(
            self.name_template
        ):
            raise ValueError(
                "subgoal actions must not encode fixed coordinates or pixels"
            )
        _validate_template_braces(self.name_template)
        if self.kind is ProcedureActionKind.WAIT_FOR_AX:
            if self.duration_ms is None:
                raise ValueError("wait_for_ax requires a duration_ms")
        elif self.duration_ms is not None:
            raise ValueError("click_ax must not carry a duration_ms")
        return self


class ProcedureTransition(StrictModel):
    """The independently checkable change a subgoal expects."""

    transition_id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=300)
    signal: VerifierSignalType
    expects_change: bool = True


class RecoveryBranch(StrictModel):
    """Typed recovery for one expected failure, never a blind replay."""

    branch_id: str = Field(min_length=1, max_length=64)
    trigger: str = Field(min_length=1, max_length=300)
    action_description: str = Field(min_length=1, max_length=300)
    fallback_to_general_planning: bool = True
    max_retries: int = Field(default=1, ge=0, le=3)


class ProcedureSubgoal(StrictModel):
    """One parameterized subgoal with its own live precondition and recovery."""

    subgoal_id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=300)
    action: ProcedureSubgoalAction
    preconditions: list[ProcedurePrecondition] = Field(default_factory=list, max_length=16)
    expected_transition: ProcedureTransition
    recovery: list[RecoveryBranch] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _subgoal_ids_are_unique(self) -> Self:
        precondition_ids = [item.precondition_id for item in self.preconditions]
        if len(precondition_ids) != len(set(precondition_ids)):
            raise ValueError("duplicate precondition_id in subgoal")
        branch_ids = [item.branch_id for item in self.recovery]
        if len(branch_ids) != len(set(branch_ids)):
            raise ValueError("duplicate recovery branch_id in subgoal")
        return self


class MemoryItemCore(StrictModel):
    """Shared provenance/authority envelope for every retrievable memory item.

    The authority fields are literals rather than booleans: a record with any
    other value fails validation, so a caller cannot construct an
    "authoritative" memory item even with ``model_construct`` round-trips.
    """

    schema_version: Literal["1.0"] = "1.0"
    memory_id: str = Field(min_length=1, max_length=64, pattern=OPAQUE_ID_PATTERN)
    layer: MemoryLayer
    provenance: MemoryProvenance
    scope: MemoryScope
    scope_id: str | None = Field(default=None, max_length=64)
    source_run_ids: list[str] = Field(default_factory=list, max_length=32)
    tags: list[str] = Field(default_factory=list, max_length=32)
    manual_edit_protected: bool = False
    redaction_count: int = Field(default=0, ge=0, le=1_000_000)
    created_at_ms: int = Field(ge=0)
    updated_at_ms: int = Field(ge=0)
    expires_at_ms: int | None = Field(default=None, ge=0)
    trust_label: Literal[TrustLabel.MEMORY] = TrustLabel.MEMORY
    authority: Literal["none"] = "none"
    may_grant_approval: Literal[False] = False
    may_widen_scope: Literal[False] = False
    may_rewrite_policy: Literal[False] = False
    can_bypass_confirmation: Literal[False] = False

    @model_validator(mode="after")
    def _scope_and_time_are_coherent(self) -> Self:
        if self.scope is MemoryScope.GLOBAL:
            if self.scope_id is not None:
                raise ValueError("a global memory item cannot carry a scope_id")
        elif not self.scope_id:
            raise ValueError("profile/run scoped memory requires a scope_id")
        if self.updated_at_ms < self.created_at_ms:
            raise ValueError("updated_at_ms cannot precede created_at_ms")
        if self.expires_at_ms is not None and self.expires_at_ms <= self.created_at_ms:
            raise ValueError("expires_at_ms must be later than created_at_ms")
        if len(set(self.source_run_ids)) != len(self.source_run_ids):
            raise ValueError("duplicate source_run_id in memory item")
        for run_id in self.source_run_ids:
            if re.fullmatch(OPAQUE_ID_PATTERN, run_id) is None:
                raise ValueError("source_run_ids must be opaque identifiers")
        if any(not tag.strip() for tag in self.tags):
            raise ValueError("memory tags cannot be blank")
        return self

    def is_expired(self, now_ms: int) -> bool:
        """True when the item's freshness TTL has elapsed at ``now_ms``."""

        return self.expires_at_ms is not None and self.expires_at_ms <= now_ms


class FactPreference(MemoryItemCore):
    """A user-confirmed or model-inferred fact/preference."""

    layer: Literal[MemoryLayer.FACT_PREFERENCE] = MemoryLayer.FACT_PREFERENCE
    provenance: FactProvenance
    text: str = Field(min_length=1, max_length=4000)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _confidence_matches_provenance(self) -> Self:
        if self.provenance not in {
            MemoryProvenance.USER_CONFIRMED,
            MemoryProvenance.MODEL_INFERRED,
        }:
            raise ValueError(
                "a fact/preference provenance must be user_confirmed or model_inferred"
            )
        if (
            self.provenance is MemoryProvenance.USER_CONFIRMED
            and self.confidence < 0.5
        ):
            raise ValueError(
                "a user_confirmed fact cannot carry confidence below 0.5"
            )
        return self


class RedactedEpisode(MemoryItemCore):
    """A redacted summary of one independently verified run.

    Raw frames are structurally absent: ``raw_frames_retained`` is a literal
    zero. The episode is evidence about a past situation, never proof that the
    current desktop matches.
    """

    layer: Literal[MemoryLayer.REDACTED_EPISODE] = MemoryLayer.REDACTED_EPISODE
    summary: str = Field(min_length=1, max_length=4000)
    outcome: OutcomeVerdict = OutcomeVerdict.CONFIRMED
    situation_tags: list[str] = Field(default_factory=list, max_length=32)
    raw_frames_retained: Literal[0] = 0
    redacted: Literal[True] = True

    @model_validator(mode="after")
    def _episode_has_a_verified_source(self) -> Self:
        if not self.source_run_ids:
            raise ValueError("a redacted episode requires a verified source_run_id")
        if self.provenance not in {
            MemoryProvenance.VERIFIED_RUN,
            MemoryProvenance.USER_DEMONSTRATION,
        }:
            raise ValueError(
                "an episode provenance must be verified_run or user_demonstration"
            )
        return self


class ParameterizedProcedure(MemoryItemCore):
    """A validated, parameterized reuse candidate.

    Every template is coordinate-free and refers to live AX names or visual
    text. Top-level and per-subgoal preconditions are verified against the live
    observation before any shortcut is used; the procedure itself confers no
    authority over approvals, scope or policy.
    """

    layer: Literal[MemoryLayer.PARAMETERIZED_PROCEDURE] = (
        MemoryLayer.PARAMETERIZED_PROCEDURE
    )
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=600)
    procedure_version: int = Field(default=1, ge=1, le=1_000_000)
    parameters: list[ProcedureParameter] = Field(min_length=1, max_length=24)
    preconditions: list[ProcedurePrecondition] = Field(min_length=1, max_length=32)
    subgoals: list[ProcedureSubgoal] = Field(min_length=1, max_length=64)
    expected_transitions: list[ProcedureTransition] = Field(
        min_length=1, max_length=64
    )
    recovery_branches: list[RecoveryBranch] = Field(min_length=1, max_length=16)
    quarantine_state: QuarantineState = QuarantineState.NEEDS_REVIEW
    consecutive_mismatches: int = Field(default=0, ge=0, le=1_000_000)
    validation_status: ValidationStatus = ValidationStatus.UNVALIDATED
    validation_sandbox_id: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _procedure_is_parameterized_and_coordinate_free(self) -> Self:
        if self.provenance not in {
            MemoryProvenance.VERIFIED_RUN,
            MemoryProvenance.USER_DEMONSTRATION,
        }:
            raise ValueError(
                "a procedure provenance must be verified_run or user_demonstration"
            )
        if not self.source_run_ids:
            raise ValueError("a parameterized procedure requires a source_run_id")
        if self.quarantine_state is QuarantineState.ACTIVE and (
            self.validation_status is not ValidationStatus.SANDBOX_VALIDATED
        ):
            raise ValueError(
                "an active procedure must have passed isolated sandbox validation"
            )
        if (
            self.validation_status is ValidationStatus.SANDBOX_VALIDATED
            and not self.validation_sandbox_id
        ):
            raise ValueError("sandbox validation requires a sandbox identifier")
        parameter_names = [item.name for item in self.parameters]
        if len(parameter_names) != len(set(parameter_names)):
            raise ValueError("duplicate procedure parameter name")
        _require_unique(
            [item.precondition_id for item in self.preconditions], "precondition_id"
        )
        _require_unique([item.subgoal_id for item in self.subgoals], "subgoal_id")
        _require_unique(
            [item.transition_id for item in self.expected_transitions],
            "transition_id",
        )
        _require_unique(
            [item.branch_id for item in self.recovery_branches], "branch_id"
        )
        templates = [item.text_template for item in self.preconditions]
        for subgoal in self.subgoals:
            templates.append(subgoal.action.name_template)
            templates.extend(item.text_template for item in subgoal.preconditions)
        used: set[str] = set()
        for template in templates:
            _validate_template_braces(template)
            used.update(_TEMPLATE_PARAMETER.findall(template))
        declared = set(parameter_names)
        unknown = sorted(used - declared)
        if unknown:
            raise ValueError(
                f"procedure templates use undeclared parameters: {unknown!r}"
            )
        unused = sorted(declared - used)
        if unused:
            raise ValueError(f"declared procedure parameters are unused: {unused!r}")
        if not used:
            raise ValueError(
                "a parameterized procedure must bind at least one live parameter; "
                "fixed scripts are not reusable procedures"
            )
        return self

    def content_payload(self) -> dict[str, object]:
        """Content that defines procedure identity, excluding mutable metadata."""

        payload = self.model_dump(
            mode="json",
            exclude={
                "memory_id",
                "procedure_version",
                "created_at_ms",
                "updated_at_ms",
                "expires_at_ms",
                "manual_edit_protected",
                "redaction_count",
                "source_run_ids",
                "provenance",
                "quarantine_state",
                "consecutive_mismatches",
                "validation_status",
                "validation_sandbox_id",
            },
        )
        return dict(payload)

    def content_hash(self) -> str:
        """Stable hash of the reusable content, used for re-extraction diffs."""

        return hashlib.sha256(canonical_json(self.content_payload())).hexdigest()


class WorkingState(StrictModel):
    """Ephemeral in-run state; never a long-term retrieval candidate."""

    schema_version: Literal["1.0"] = "1.0"
    memory_id: str = Field(min_length=1, max_length=64, pattern=OPAQUE_ID_PATTERN)
    run_id: str = Field(min_length=1, max_length=64, pattern=OPAQUE_ID_PATTERN)
    goal_summary: str = Field(min_length=1, max_length=2000)
    constraints: list[str] = Field(default_factory=list, max_length=64)
    progress: list[str] = Field(default_factory=list, max_length=256)
    open_questions: list[str] = Field(default_factory=list, max_length=64)
    created_at_ms: int = Field(ge=0)
    updated_at_ms: int = Field(ge=0)
    ephemeral: Literal[True] = True
    trust_label: Literal[TrustLabel.MEMORY] = TrustLabel.MEMORY
    authority: Literal["none"] = "none"
    may_grant_approval: Literal[False] = False

    @model_validator(mode="after")
    def _state_is_coherent(self) -> Self:
        if self.updated_at_ms < self.created_at_ms:
            raise ValueError("updated_at_ms cannot precede created_at_ms")
        return self


class ProcedureValidation(StrictModel):
    """Result of validating a candidate in an isolated synthetic world."""

    validated: bool
    sandbox_id: str = Field(min_length=1, max_length=64)
    detail: str = Field(min_length=1, max_length=400)
    checked_preconditions: int = Field(default=0, ge=0, le=1_000)
    observation_hash: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _validation_is_coherent(self) -> Self:
        if self.validated and self.checked_preconditions == 0:
            raise ValueError(
                "a passing sandbox validation must have checked a precondition"
            )
        return self


class PreconditionCheck(StrictModel):
    """One precondition checked against the live observation."""

    procedure_id: str = Field(min_length=1, max_length=64)
    precondition_id: str = Field(min_length=1, max_length=64)
    kind: PreconditionKind
    satisfied: bool
    expected: str = Field(min_length=1, max_length=300)
    observed: str = Field(default="", max_length=300)


class ProcedureVerification(StrictModel):
    """The full live verification of one procedure's applicable preconditions."""

    procedure_id: str = Field(min_length=1, max_length=64)
    procedure_version: int = Field(ge=1)
    checks: list[PreconditionCheck] = Field(default_factory=list, max_length=64)
    missing_parameters: list[str] = Field(default_factory=list, max_length=24)
    satisfied: bool

    @model_validator(mode="after")
    def _satisfaction_matches_checks(self) -> Self:
        if not self.checks:
            raise ValueError("a procedure verification requires at least one check")
        required_failed = [
            check for check in self.checks if not check.satisfied
        ]
        if self.satisfied and required_failed:
            raise ValueError("satisfied verification cannot contain a failed check")
        if not self.satisfied and not required_failed and not self.missing_parameters:
            raise ValueError("unsatisfied verification needs a failed check")
        return self


class MemoryRetrievalSignature(StrictModel):
    """Exact retrieval-relevant state used to prove deletion restoration."""

    item_ids: list[str] = Field(default_factory=list, max_length=100_000)
    index_terms: list[str] = Field(default_factory=list, max_length=100_000)
    summary_ids: list[str] = Field(default_factory=list, max_length=100_000)
    provenance_edges: list[str] = Field(default_factory=list, max_length=100_000)
    working_state_ids: list[str] = Field(default_factory=list, max_length=100_000)


class DeletionAffectedItem(StrictModel):
    """One item affected by a cascading deletion."""

    memory_id: str = Field(min_length=1, max_length=64)
    layer: MemoryLayer
    provenance: MemoryProvenance
    manual_edit_protected: bool
    source_run_ids: list[str] = Field(default_factory=list, max_length=32)
    quarantine_state: QuarantineState | None = None


class MemoryDeletionImpact(StrictModel):
    """Honest impact preview and result of one cascading memory deletion.

    Deleting a source run never silently preserves a secret-bearing derivative.
    When a derived procedure is manually edited, the deletion still removes it
    but requires explicit confirmation first; the preview names the invalidation
    and the provenance that caused it.
    """

    target_kind: DeletionTargetKind
    target_id: str = Field(min_length=1, max_length=64)
    direct_items: list[DeletionAffectedItem] = Field(default_factory=list, max_length=10_000)
    derived_items: list[DeletionAffectedItem] = Field(default_factory=list, max_length=10_000)
    affected_memory_ids: list[str] = Field(default_factory=list, max_length=10_000)
    manual_edit_protected_items: list[DeletionAffectedItem] = Field(
        default_factory=list, max_length=10_000
    )
    provenance_run_ids: list[str] = Field(default_factory=list, max_length=10_000)
    index_terms_to_remove: int = Field(default=0, ge=0)
    summaries_to_remove: int = Field(default=0, ge=0)
    working_states_to_remove: int = Field(default=0, ge=0)
    requires_confirmation: bool = False
    manual_edits_invalidated: bool = False
    secret_bearing_derivatives_preserved: bool = False
    applied: bool = False
    deleted_memory_ids: list[str] = Field(default_factory=list, max_length=10_000)
    deleted_index_terms: int = Field(default=0, ge=0)
    deleted_summaries: int = Field(default=0, ge=0)
    deleted_working_states: int = Field(default=0, ge=0)
    note: str = Field(default="", max_length=600)

    @model_validator(mode="after")
    def _impact_is_coherent(self) -> Self:
        affected = set(self.affected_memory_ids)
        for item in (
            *self.direct_items,
            *self.derived_items,
            *self.manual_edit_protected_items,
        ):
            if item.memory_id not in affected:
                raise ValueError(
                    f"affected item {item.memory_id!r} is missing from affected_memory_ids"
                )
        if len(set(self.affected_memory_ids)) != len(self.affected_memory_ids):
            raise ValueError("affected_memory_ids must be unique")
        if self.applied:
            if set(self.deleted_memory_ids) != affected:
                raise ValueError(
                    "applied deletion must remove exactly the previewed items"
                )
            if (
                not self.deleted_memory_ids
                and self.target_kind is DeletionTargetKind.MEMORY_ITEM
            ):
                raise ValueError("an applied item deletion must delete that item")
            if self.requires_confirmation and self.manual_edits_invalidated is False:
                raise ValueError(
                    "a confirmed deletion that invalidates edits must say so"
                )
        return self


class MemoryConflictReport(StrictModel):
    """What re-extraction did to an existing procedure, especially manual edits."""

    procedure_id: str = Field(min_length=1, max_length=64)
    resolution: Literal["unchanged", "updated", "preserved_manual_edit"]
    existing_version: int = Field(ge=1)
    candidate_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    existing_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    conflicting_fields: list[str] = Field(default_factory=list, max_length=64)
    preserved_manual_edits: bool = False
    note: str = Field(default="", max_length=400)

    @model_validator(mode="after")
    def _resolution_matches_flags(self) -> Self:
        if self.resolution == "preserved_manual_edit" and not self.preserved_manual_edits:
            raise ValueError("a preserved manual edit must say it was preserved")
        if self.resolution != "preserved_manual_edit" and self.preserved_manual_edits:
            raise ValueError("only a preserved conflict can claim a preserved edit")
        return self


class ProcedureCandidate(StrictModel):
    """A proposed parameterized procedure before validation and persistence."""

    name: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=600)
    parameters: list[ProcedureParameter] = Field(min_length=1, max_length=24)
    preconditions: list[ProcedurePrecondition] = Field(min_length=1, max_length=32)
    subgoals: list[ProcedureSubgoal] = Field(min_length=1, max_length=64)
    expected_transitions: list[ProcedureTransition] = Field(
        min_length=1, max_length=64
    )
    recovery_branches: list[RecoveryBranch] = Field(min_length=1, max_length=16)
    tags: list[str] = Field(default_factory=list, max_length=32)


class VerifiedRunEvidence(StrictModel):
    """The only run evidence extraction may consume.

    ``verified_success`` must be true and ``verification_ref`` must name the
    independent verification. A self-reported success is refused by the
    extractor, not silently treated as a demonstration.
    """

    run_id: str = Field(min_length=1, max_length=64, pattern=OPAQUE_ID_PATTERN)
    goal_summary: str = Field(min_length=1, max_length=2000)
    success_description: str = Field(min_length=1, max_length=2000)
    verified_success: bool
    verification_ref: str = Field(default="", max_length=300)
    completed_at_ms: int = Field(ge=0)
    redacted_summary: str = Field(min_length=1, max_length=4000)
    situation_tags: list[str] = Field(default_factory=list, max_length=32)
    scope: MemoryScope = MemoryScope.PROFILE
    scope_id: str | None = Field(default=None, max_length=64)
    procedure_candidate: ProcedureCandidate | None = None

    @model_validator(mode="after")
    def _evidence_scope_is_coherent(self) -> Self:
        if self.scope is MemoryScope.GLOBAL and self.scope_id is not None:
            raise ValueError("global evidence cannot carry a scope_id")
        if self.scope is not MemoryScope.GLOBAL and not self.scope_id:
            raise ValueError("profile/run evidence requires a scope_id")
        return self


class UserDemonstration(StrictModel):
    """An explicitly opted-in, redacted demonstration.

    ``opt_in`` is a literal true, so an opted-out demonstration cannot even be
    represented as input. The extractor separately requires the widest write
    scope; a demonstration is never inferred from an ordinary run.
    """

    demonstration_id: str = Field(min_length=1, max_length=64, pattern=OPAQUE_ID_PATTERN)
    opt_in: Literal[True] = True
    redacted_steps: list[str] = Field(min_length=1, max_length=256)
    completed_at_ms: int = Field(ge=0)
    redacted_summary: str = Field(min_length=1, max_length=4000)
    situation_tags: list[str] = Field(default_factory=list, max_length=32)
    scope: MemoryScope = MemoryScope.PROFILE
    scope_id: str | None = Field(default=None, max_length=64)
    procedure_candidate: ProcedureCandidate | None = None

    @model_validator(mode="after")
    def _demonstration_scope_is_coherent(self) -> Self:
        if self.scope is MemoryScope.GLOBAL and self.scope_id is not None:
            raise ValueError("global demonstration cannot carry a scope_id")
        if self.scope is not MemoryScope.GLOBAL and not self.scope_id:
            raise ValueError("profile/run demonstration requires a scope_id")
        return self


class ExtractionReport(StrictModel):
    """What one extraction persisted, validated and skipped."""

    source_kind: Literal["verified_run", "user_demonstration"]
    source_id: str = Field(min_length=1, max_length=64)
    episode_id: str | None = Field(default=None, max_length=64)
    procedure_id: str | None = Field(default=None, max_length=64)
    procedure_activated: bool = False
    validation: ProcedureValidation | None = None
    conflict: MemoryConflictReport | None = None
    redaction_total: int = Field(default=0, ge=0)
    redaction_by_kind: dict[str, int] = Field(default_factory=dict)
    note: str = Field(default="", max_length=600)


MemoryItem = FactPreference | RedactedEpisode | ParameterizedProcedure


def normalize_provenance(
    value: MemoryProvenance | FactProvenance,
) -> MemoryProvenance:
    """Normalize fact-only provenance into the shared provenance enum."""

    return MemoryProvenance(value.value)


def _validate_template_braces(template: str) -> None:
    """Accept only ``{lowercase_parameter}`` placeholders, no stray braces."""

    stripped = _TEMPLATE_PARAMETER.sub("", template)
    if "{" in stripped or "}" in stripped:
        raise ValueError(
            "templates may only contain {lowercase_parameter} placeholders"
        )


def _require_unique(values: list[str], label: str) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {label} in procedure")


def new_memory_id(layer: MemoryLayer, *, namespace: str = "mem") -> str:
    """Generate an opaque memory id with a layer-derived prefix."""

    digest = uuid.uuid4().hex[:16]
    return f"{namespace}-{layer.value}-{digest}"


__all__ = [
    "MEMORY_PROFILE_CONFIG_VERSION",
    "MEMORY_RECORD_VERSION",
    "OPAQUE_ID_PATTERN",
    "DeletionAffectedItem",
    "DeletionTargetKind",
    "ExtractionReport",
    "FactPreference",
    "FactProvenance",
    "MemoryConflictReport",
    "MemoryDeletionImpact",
    "MemoryItem",
    "MemoryItemCore",
    "MemoryLayer",
    "MemoryProfileConfig",
    "MemoryProvenance",
    "MemoryRetrievalSignature",
    "MemoryScope",
    "MemoryWriteScope",
    "ParameterizedProcedure",
    "PreconditionCheck",
    "PreconditionKind",
    "ProcedureActionKind",
    "ProcedureCandidate",
    "ProcedureParameter",
    "ProcedurePrecondition",
    "ProcedureSubgoal",
    "ProcedureSubgoalAction",
    "ProcedureTransition",
    "ProcedureValidation",
    "ProcedureVerification",
    "QuarantineState",
    "RecoveryBranch",
    "RedactedEpisode",
    "UserDemonstration",
    "ValidationStatus",
    "VerifiedRunEvidence",
    "WorkingState",
    "new_memory_id",
    "normalize_provenance",
]
