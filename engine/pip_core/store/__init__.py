"""Public evidence-store surface (M0·3).

Consumers should import from this package rather than its submodules:

* :class:`EvidenceStore` — SQLite metadata + content-addressed blobs.
* :class:`BlobStore` — private SHA-256 artifact storage.
* :class:`RecordingDepth`/:class:`RecordingPolicy` — retention policy.
* :class:`RunRecord`, :class:`StepRecord`, :class:`StoredArtifact`, ...
* manifest export/import helpers.
"""

from __future__ import annotations

from pip_core.store.blobs import BlobStore, BlobWriteResult
from pip_core.store.db import (
    MIGRATIONS,
    STORE_SCHEMA_VERSION,
    Migration,
    applied_versions,
    current_version,
)
from pip_core.store.depth import (
    DEEP_SENSITIVITIES,
    INSPECT_SENSITIVITIES,
    MINIMAL_SENSITIVITIES,
    ArtifactSensitivity,
    BoundedTransientBuffer,
    RecordingDepth,
    RecordingPolicy,
    TransientFrame,
)
from pip_core.store.errors import (
    BlobNotFoundError,
    DuplicateAckError,
    DuplicateArtifactError,
    DuplicateDispatchError,
    DuplicateEventError,
    DuplicateOutcomeError,
    DuplicateRunError,
    EvidenceStoreError,
    ManifestValidationError,
    RecordingDepthViolation,
    RunTerminalError,
    UnknownDispatchOutcomeError,
    UnknownRunError,
)
from pip_core.store.evidence import MAX_ARTIFACT_BYTES, EvidenceStore, monotonic_ms
from pip_core.store.export import (
    EXECUTABLE_KEYS,
    LOCAL_PATH_KEYS,
    MANIFEST_VERSION,
    SUPPORTED_MANIFEST_VERSIONS,
    TOP_LEVEL_KEYS,
    export_run_manifest,
    validate_manifest,
)
from pip_core.store.models import (
    ArtifactOwner,
    ArtifactResolution,
    ArtifactState,
    CleanupReport,
    DeletionReport,
    ExperimentRecord,
    ImportReport,
    ManifestValidation,
    OwnerRelation,
    PurgePreview,
    PurgeResult,
    RecoveryReport,
    RetainedArtifact,
    RunRecord,
    RunStatus,
    StepRecord,
    StepState,
    StoredArtifact,
    StoredOutcome,
    UnresolvedIntent,
)
from pip_core.store.redaction import (
    SENSITIVE_KEYS,
    absent_marker,
    canonical_json,
    count_sensitive_keys,
    redact_json,
)

__all__ = [
    "DEEP_SENSITIVITIES",
    "EXECUTABLE_KEYS",
    "INSPECT_SENSITIVITIES",
    "LOCAL_PATH_KEYS",
    "MANIFEST_VERSION",
    "MAX_ARTIFACT_BYTES",
    "MIGRATIONS",
    "MINIMAL_SENSITIVITIES",
    "SENSITIVE_KEYS",
    "STORE_SCHEMA_VERSION",
    "SUPPORTED_MANIFEST_VERSIONS",
    "TOP_LEVEL_KEYS",
    "ArtifactOwner",
    "ArtifactResolution",
    "ArtifactSensitivity",
    "ArtifactState",
    "BlobNotFoundError",
    "BlobStore",
    "BlobWriteResult",
    "BoundedTransientBuffer",
    "CleanupReport",
    "DeletionReport",
    "DuplicateAckError",
    "DuplicateArtifactError",
    "DuplicateDispatchError",
    "DuplicateEventError",
    "DuplicateOutcomeError",
    "DuplicateRunError",
    "EvidenceStore",
    "EvidenceStoreError",
    "ExperimentRecord",
    "ImportReport",
    "ManifestValidation",
    "ManifestValidationError",
    "Migration",
    "OwnerRelation",
    "PurgePreview",
    "PurgeResult",
    "RecordingDepth",
    "RecordingDepthViolation",
    "RecordingPolicy",
    "RecoveryReport",
    "RetainedArtifact",
    "RunRecord",
    "RunStatus",
    "RunTerminalError",
    "StepRecord",
    "StepState",
    "StoredArtifact",
    "StoredOutcome",
    "TransientFrame",
    "UnknownDispatchOutcomeError",
    "UnknownRunError",
    "UnresolvedIntent",
    "absent_marker",
    "applied_versions",
    "canonical_json",
    "count_sensitive_keys",
    "current_version",
    "export_run_manifest",
    "monotonic_ms",
    "redact_json",
    "validate_manifest",
]
