"""Typed errors for cloned weight surgery, merging and adapter lifecycles (M7·2).

All errors carry a stable ``code`` and JSON-safe ``to_dict`` payload so L4 views
and evidence records can render typed failures without parsing free text. None
of these errors implies any live desktop effect: weights are manipulated only on
cloned disposable checkpoints.
"""

from __future__ import annotations


class WeightArtifactError(RuntimeError):
    """Base error for weight-manifest, checkpoint and operation contracts."""

    code: str = "weight_artifact_error"

    def __init__(self, message: str, **details: object) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, object] = dict(details)

    def to_dict(self) -> dict[str, object]:
        """JSON-safe error description."""

        return {"error_code": self.code, "message": self.message, **self.details}


class WeightCheckpointIntegrityError(WeightArtifactError):
    """A checkpoint or artifact manifest failed hash/shape/layout verification."""

    code = "weight_checkpoint_integrity_error"


class BaseCheckpointImmutableError(WeightArtifactError):
    """Immutable base checkpoint weights or permissions were tampered with."""

    code = "base_checkpoint_immutable_error"


class TopologyEditForbiddenError(WeightArtifactError):
    """Shape-changing/topology-mutating edit; owned by M7·4 architecture sandbox."""

    code = "topology_edit_forbidden"


class MergeCompatibilityError(WeightArtifactError):
    """Merge inputs are incompatible or merge scaling/precision is invalid."""

    code = "merge_compatibility_error"


class WeightSurgeryError(WeightArtifactError):
    """Invalid surgical edit arguments for a compatible tensor layout."""

    code = "weight_surgery_error"


class WeightOperationCancelledError(WeightArtifactError):
    """Cooperative cancellation/error rolled back all temporary outputs."""

    code = "weight_operation_cancelled"


class MergeCancelledError(WeightOperationCancelledError):
    """A model merge was cooperatively cancelled and staged outputs were removed."""

    code = "merge_cancelled"


class WeightAdapterError(WeightArtifactError):
    """LoRA adapter lifecycle misuse or inconsistent scaling state."""

    code = "weight_adapter_error"


class WeightArtifactNotFoundError(WeightArtifactError):
    """A requested base or clone artifact is not registered on disk."""

    code = "weight_artifact_not_found"


__all__ = [
    "BaseCheckpointImmutableError",
    "MergeCancelledError",
    "MergeCompatibilityError",
    "TopologyEditForbiddenError",
    "WeightAdapterError",
    "WeightArtifactError",
    "WeightArtifactNotFoundError",
    "WeightCheckpointIntegrityError",
    "WeightOperationCancelledError",
    "WeightSurgeryError",
]
