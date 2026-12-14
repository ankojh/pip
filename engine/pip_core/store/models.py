"""Typed records returned by the evidence store.

Schema v1 models (:class:`~pip_core.schemas.DispatchIntent`,
:class:`~pip_core.schemas.Outcome`, ...) travel unchanged. The dataclasses here
add store-only metadata: row identity, ownership, purge state and reconciliation
reports. They never embed blob bytes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from pip_core.schemas import (
    AbsentReason,
    ActionType,
    ArtifactRef,
    DispatchIntent,
    JsonValue,
    Outcome,
)
from pip_core.store.depth import ArtifactSensitivity, RecordingDepth


class RunStatus(StrEnum):
    """Terminal status recorded on a run row."""

    RUNNING = "running"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"
    CANCELLED = "cancelled"
    IMPORTED = "imported"


class StepState(StrEnum):
    """Lifecycle of one step's two-phase action evidence."""

    OPEN = "open"
    INTENT_RECORDED = "intent_recorded"
    UNRESOLVED = "unresolved"
    OUTCOME_RECORDED = "outcome_recorded"


class ArtifactState(StrEnum):
    """Whether an artifact's blob is retained, purged or missing."""

    PRESENT = "present"
    PURGED = "purged"
    MISSING = "missing"


class OwnerRelation(StrEnum):
    """How a row in ``artifact_owners`` relates to an artifact."""

    OWNER = "owner"
    DERIVED_FROM = "derived_from"


@dataclass(frozen=True)
class RunRecord:
    """Index row for one run. ``goal_summary`` is already a redacted summary."""

    run_id: str
    goal_id: str | None = None
    goal_summary: str | None = None
    mode: str = "step"
    profile_snapshot_id: str | None = None
    model_id: str | None = None
    provider: str | None = None
    model_revision: str | None = None
    app_build: str | None = None
    permission_scope: tuple[str, ...] = ()
    recording_depth: RecordingDepth = RecordingDepth.MINIMAL
    parent_run_id: str | None = None
    parent_step_id: str | None = None
    created_at_ms: int = 0
    updated_at_ms: int = 0
    terminal_status: str = RunStatus.RUNNING.value
    terminal_reason: str | None = None
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class StepRecord:
    """Index row for one step, including its intent/outcome availability."""

    run_id: str
    step_id: str
    step_index: int
    generation: int
    state: StepState
    observation_id: str | None = None
    proposal_id: str | None = None
    intent_id: str | None = None
    dispatch_id: str | None = None
    created_at_ms: int = 0
    updated_at_ms: int = 0
    summary: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class StoredArtifact:
    """One artifact row. The bytes live in the content-addressed blob store."""

    artifact_id: str
    sha256: str
    step_id: str | None
    size_bytes: int
    original_bytes: int
    retained_bytes: int
    truncated: bool
    media_type: str
    sensitivity: ArtifactSensitivity
    state: ArtifactState
    has_content: bool
    created_at_ms: int
    owner_run_ids: tuple[str, ...] = ()
    derived_from_artifact_id: str | None = None
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)

    @property
    def missing_reason(self) -> AbsentReason | None:
        """The typed absence reason for a consumer, or ``None`` when present."""

        if self.state is ArtifactState.PURGED:
            return AbsentReason.PRUNED
        if self.state is ArtifactState.MISSING:
            return AbsentReason.MISSING_ARTIFACT
        if not self.has_content:
            return AbsentReason.NOT_EXPOSED
        return None


@dataclass(frozen=True)
class ArtifactOwner:
    """One explicit owner or derivation edge for an artifact."""

    artifact_id: str
    owner_type: str
    owner_id: str
    relation: OwnerRelation
    source_run_id: str | None
    derived_from_artifact_id: str | None
    created_at_ms: int


@dataclass(frozen=True)
class ArtifactResolution:
    """Resolved reference plus the ownership that keeps the blob alive."""

    artifact_id: str
    ref: ArtifactRef | None
    state: ArtifactState | None
    absent_reason: AbsentReason | None
    owner_run_ids: tuple[str, ...]


@dataclass(frozen=True)
class UnresolvedIntent:
    """A dispatch intent without a matching outcome.

    ``intent`` is ``None`` when Minimal recording stripped payload text; the
    summary fields are still enough to surface the action as unresolved.
    """

    run_id: str
    step_id: str
    intent_id: str
    dispatch_id: str
    generation: int
    proposal_id: str
    action_type: ActionType | None
    target_hash: str
    payload_hash: str
    created_at_ms: int
    intent: DispatchIntent | None = None
    redacted: bool = False
    absent_reason: AbsentReason | None = None
    summary: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class StoredOutcome:
    """An outcome row plus the intent it was paired with, when any."""

    outcome: Outcome
    outcome_id: str
    intent_id: str | None
    paired: bool
    created_at_ms: int


@dataclass(frozen=True)
class DeletionReport:
    """What a full ``delete_run`` removed and what it deliberately retained."""

    run_id: str
    deleted_events: int
    deleted_steps: int
    deleted_intents: int
    deleted_outcomes: int
    deleted_config_snapshots: int
    deleted_experiments: int
    deleted_artifact_ids: tuple[str, ...]
    retained_artifact_ids: tuple[str, ...]
    retained_derived_artifact_ids: tuple[str, ...]
    missing_artifact_ids: tuple[str, ...]
    removed_blob_shas: tuple[str, ...]
    retained_blob_shas: tuple[str, ...]
    deleted_acks: int = 0


@dataclass(frozen=True)
class RetainedArtifact:
    """A descendant that still preserves content derived from a purged blob."""

    artifact_id: str
    run_ids: tuple[str, ...]
    media_type: str
    derivation_chain: tuple[str, ...]


@dataclass(frozen=True)
class PurgePreview:
    """Honest impact preview before content is purged across branches."""

    sha256: str
    blob_present: bool
    artifact_ids: tuple[str, ...]
    owner_run_ids: tuple[str, ...]
    retained_descendants: tuple[RetainedArtifact, ...]
    content_erasure_complete_if_executed: bool
    note: str


@dataclass(frozen=True)
class PurgeResult:
    """Outcome of a full-content purge, including what still preserves content."""

    sha256: str
    blob_removed: bool
    purged_artifact_ids: tuple[str, ...]
    affected_run_ids: tuple[str, ...]
    retained_descendants: tuple[RetainedArtifact, ...]
    content_erasure_complete: bool
    note: str


@dataclass(frozen=True)
class RecoveryReport:
    """Result of reopening a store after an interrupted process."""

    unresolved: tuple[UnresolvedIntent, ...]
    newly_marked: tuple[str, ...]
    already_marked: tuple[str, ...]
    transient_frames_discarded: int
    temp_files_removed: int
    orphan_blobs_removed: tuple[str, ...]
    missing_artifact_ids: tuple[str, ...]


@dataclass(frozen=True)
class CleanupReport:
    """Result of a standalone interrupted-commit cleanup."""

    transient_frames_discarded: int
    temp_files_removed: int
    orphan_blobs_removed: tuple[str, ...]
    missing_artifact_ids: tuple[str, ...]


@dataclass(frozen=True)
class ExperimentRecord:
    """Minimal experiment row; M0·4 owns the full manifest/statistics layer."""

    experiment_id: str
    status: str
    manifest: Mapping[str, JsonValue]
    created_at_ms: int = 0
    updated_at_ms: int = 0
    run_id: str | None = None


@dataclass(frozen=True)
class ManifestValidation:
    """Strict, non-executing validation result for a manifest."""

    valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    executable_content_detected: bool


@dataclass(frozen=True)
class ImportReport:
    """What a safe import stored. It never runs hooks, code or permissions."""

    run_id: str
    imported_events: int
    imported_steps: int
    imported_artifact_metadata: int
    skipped_config_snapshots: int
    skipped_unresolved_intents: int
    hooks_executed: int = 0
    code_executed: bool = False
    permissions_granted: int = 0
    validation: ManifestValidation | None = None


__all__ = [
    "ArtifactOwner",
    "ArtifactResolution",
    "ArtifactState",
    "CleanupReport",
    "DeletionReport",
    "ExperimentRecord",
    "ImportReport",
    "ManifestValidation",
    "OwnerRelation",
    "PurgePreview",
    "PurgeResult",
    "RecoveryReport",
    "RetainedArtifact",
    "RunRecord",
    "RunStatus",
    "StepRecord",
    "StepState",
    "StoredArtifact",
    "StoredOutcome",
    "UnresolvedIntent",
]
