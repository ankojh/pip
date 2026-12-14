"""Typed errors for M7·4 network extension assets, probes, MoE and topology.

Every failure is explicit and carries a stable ``reason_code`` plus a JSON-safe
descriptor so UI panels and evidence can show why an operation is disabled
instead of fabricating a result.
"""

from __future__ import annotations

from collections.abc import Mapping


class NetworkExtensionError(RuntimeError):
    """Base error for specialized network extension operations."""

    code: str = "network_extension_error"

    def __init__(
        self,
        message: str,
        *,
        reason_code: str | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code or self.code
        self.details: dict[str, object] = dict(details or {})

    def to_dict(self) -> dict[str, object]:
        return {
            "error_code": self.code,
            "reason_code": self.reason_code,
            "message": str(self),
            "details": dict(self.details),
        }


class AssetCompatibilityError(NetworkExtensionError):
    """An asset is missing, mismatched or failed SHA-256 content verification."""

    code = "asset_compatibility_error"

    def __init__(
        self,
        message: str,
        *,
        reason_code: str,
        asset_kind: str | None = None,
        expected: Mapping[str, object] | None = None,
        actual: Mapping[str, object] | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        merged = dict(details or {})
        merged.setdefault("asset_kind", asset_kind)
        merged.setdefault("expected", expected or {})
        merged.setdefault("actual", actual or {})
        super().__init__(message, reason_code=reason_code, details=merged)


class UnavailableExtensionError(NetworkExtensionError):
    """An extension operation is disabled for this checkpoint with a reason."""

    code = "extension_unavailable"


class MoEArchitectureError(NetworkExtensionError):
    """MoE operations were attempted on a dense/non-MoE checkpoint."""

    code = "moe_architecture_error"

    def __init__(self, message: str, *, reason_code: str = "architecture_is_dense_not_moe") -> None:
        super().__init__(message, reason_code=reason_code)


class ProbeTrainingError(NetworkExtensionError):
    """A sandbox tuned-lens probe-training job was rejected or failed."""

    code = "probe_training_error"


class ProbeTrainingCancelledError(NetworkExtensionError):
    """A probe-training job observed cooperative cancellation."""

    code = "probe_training_cancelled"

    def __init__(self, message: str = "probe training cancelled cooperatively") -> None:
        super().__init__(message, reason_code="probe_training_cancelled")


class FlowSurgeryError(NetworkExtensionError):
    """Invalid flow-surgery configuration or execution failure."""

    code = "flow_surgery_error"


class FlowSurgeryCancelledError(NetworkExtensionError):
    """Flow surgery observed cooperative cancellation."""

    code = "flow_surgery_cancelled"

    def __init__(self, message: str = "flow surgery cancelled cooperatively") -> None:
        super().__init__(message, reason_code="flow_surgery_cancelled")


class TopologySandboxError(NetworkExtensionError):
    """Invalid scratch topology specification or sandbox state."""

    code = "topology_sandbox_error"


class PretrainedTopologyEditForbiddenError(NetworkExtensionError):
    """Shape-changing topology edits are forbidden on pretrained/base models."""

    code = "pretrained_topology_edit_forbidden"

    def __init__(self, message: str, *, details: Mapping[str, object] | None = None) -> None:
        super().__init__(
            message,
            reason_code="pretrained_topology_edit_forbidden",
            details=details,
        )


class TopologySandboxCancelledError(NetworkExtensionError):
    """Scratch topology allocation observed cooperative cancellation."""

    code = "topology_sandbox_cancelled"

    def __init__(self, message: str = "scratch topology sandbox cancelled cooperatively") -> None:
        super().__init__(message, reason_code="topology_sandbox_cancelled")


__all__ = [
    "AssetCompatibilityError",
    "FlowSurgeryCancelledError",
    "FlowSurgeryError",
    "MoEArchitectureError",
    "NetworkExtensionError",
    "PretrainedTopologyEditForbiddenError",
    "ProbeTrainingCancelledError",
    "ProbeTrainingError",
    "TopologySandboxCancelledError",
    "TopologySandboxError",
    "UnavailableExtensionError",
]
