"""Typed error hierarchy for the L4 Training Lab (M8·1)."""

from __future__ import annotations

from typing import Any


class TrainingError(RuntimeError):
    """Base class for honest L4 Training Lab failures."""


class DatasetCurationError(TrainingError):
    """A trace or synthetic record cannot be curated into a dataset."""


class DatasetRedactionError(DatasetCurationError):
    """Dataset content still contains raw secrets/PII or unsafe private paths."""


class UnapprovedTraceError(DatasetCurationError):
    """A trace was not explicitly approved for training curation."""


class HeldOutLeakageError(TrainingError):
    """A dataset item overlaps the M0·2 frozen held-out release split.

    ``match_type`` is one of ``exact_sample``, ``task_id``,
    ``provenance_lineage``, ``template_family`` or ``mixed``. Offending item
    ids and hashes are recorded without echoing raw private payload text.
    """

    code = "held_out_leakage"

    def __init__(
        self,
        message: str,
        *,
        match_type: str,
        offending_ids: tuple[str, ...] = (),
        offending_hashes: tuple[str, ...] = (),
        matched_tokens: tuple[str, ...] = (),
        violations: tuple[dict[str, Any], ...] = (),
    ) -> None:
        super().__init__(message)
        self.match_type = match_type
        self.offending_ids = offending_ids
        self.offending_hashes = offending_hashes
        self.matched_tokens = matched_tokens
        self.violations = violations

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe failure description for traces and L4 UI."""

        return {
            "error_code": self.code,
            "match_type": self.match_type,
            "offending_ids": list(self.offending_ids),
            "offending_hashes": list(self.offending_hashes),
            "matched_tokens": list(self.matched_tokens),
            "violations": list(self.violations),
            "message": str(self),
        }


class TrainingContractError(TrainingError):
    """A shared method plugin or contract declaration is invalid."""


class TrainingMethodNotFoundError(LookupError):
    """No training method plugin is registered under the requested id."""


class TrainingMethodRegistrationError(TrainingContractError):
    """A training method plugin could not be registered."""


class QuantizedBackwardUnsupportedError(TrainingError):
    """QLoRA/quantized backward was requested without a compatible runtime probe."""

    code = "quantized_backward_unsupported"

    def __init__(self, reason: str, *, capability: str = "quantized_backward") -> None:
        super().__init__(
            f"QLoRA/quantized backward is disabled: {reason} "
            "(inference-only quantization is insufficient)."
        )
        self.reason = reason
        self.capability = capability


class TrainingBudgetExceededError(TrainingError):
    """A hard step, wall-clock, memory or disk guardrail was breached."""

    code = "training_budget_exceeded"

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        required_bytes: int | None = None,
        available_bytes: int | None = None,
        limit: float | None = None,
        actual: float | None = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.required_bytes = required_bytes
        self.available_bytes = available_bytes
        self.limit = limit
        self.actual = actual


class TrainingCancelledError(TrainingError):
    """A cooperative stop cancelled the training job."""


class TrainingResumeError(TrainingError):
    """A checkpoint cannot be resumed under the current job configuration."""


class TrainingCheckpointError(TrainingError):
    """A training checkpoint failed integrity verification or atomic write."""


class BaseWeightMutationError(TrainingError):
    """Training touched an immutable base checkpoint."""


class HeldOutValidationRequiredError(TrainingError):
    """Optional promotion was attempted without matching held-out validation."""


class TrainingPromotionError(TrainingError):
    """A training promotion or rollback request is invalid."""


__all__ = [
    "BaseWeightMutationError",
    "DatasetCurationError",
    "DatasetRedactionError",
    "HeldOutLeakageError",
    "HeldOutValidationRequiredError",
    "QuantizedBackwardUnsupportedError",
    "TrainingBudgetExceededError",
    "TrainingCancelledError",
    "TrainingCheckpointError",
    "TrainingContractError",
    "TrainingError",
    "TrainingMethodNotFoundError",
    "TrainingMethodRegistrationError",
    "TrainingPromotionError",
    "TrainingResumeError",
    "UnapprovedTraceError",
]
