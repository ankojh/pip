"""Typed failures raised by the evidence store and blob store.

Every failure is explicit: a duplicate dispatch is never silently retried and a
depth violation is never downgraded into a redacted write.
"""

from __future__ import annotations


class EvidenceStoreError(Exception):
    """Base class for evidence-store failures."""


class BlobNotFoundError(EvidenceStoreError):
    """The requested content address has no blob on disk."""


class DuplicateRunError(EvidenceStoreError):
    """A run id was started twice."""


class UnknownRunError(EvidenceStoreError):
    """A record referenced a run that does not exist."""


class RunTerminalError(EvidenceStoreError):
    """New effects were requested for a run that already finished or cancelled."""


class DuplicateEventError(EvidenceStoreError):
    """An event violated per-run monotonic ordering."""


class DuplicateDispatchError(EvidenceStoreError):
    """An intent would duplicate an existing dispatch id or step generation."""


class DuplicateOutcomeError(EvidenceStoreError):
    """An outcome id was recorded twice."""


class DuplicateAckError(EvidenceStoreError):
    """A dispatch acknowledgement was recorded twice."""


class UnknownDispatchOutcomeError(EvidenceStoreError):
    """An outcome referenced a dispatch id with no recorded intent."""


class RecordingDepthViolation(EvidenceStoreError):
    """A payload was too sensitive for the active recording depth."""


class DuplicateArtifactError(EvidenceStoreError):
    """An artifact id already exists."""


class ManifestValidationError(EvidenceStoreError):
    """A redacted manifest failed strict, non-executing validation."""

    def __init__(self, errors: tuple[str, ...]) -> None:
        self.errors = errors
        joined = "; ".join(errors) if errors else "invalid manifest"
        super().__init__(joined)


__all__ = [
    "BlobNotFoundError",
    "DuplicateAckError",
    "DuplicateArtifactError",
    "DuplicateDispatchError",
    "DuplicateEventError",
    "DuplicateOutcomeError",
    "DuplicateRunError",
    "EvidenceStoreError",
    "ManifestValidationError",
    "RecordingDepthViolation",
    "RunTerminalError",
    "UnknownDispatchOutcomeError",
    "UnknownRunError",
]
