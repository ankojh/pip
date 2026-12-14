"""Typed failures for the M1·3 customization catalog.

Everything here is *prediction-side*: a bad control value, an unreadable profile
or a blocked replay explains itself in machine-readable form and never posts a
desktop effect. :class:`BlockedReplayError` extends the M1·2
:class:`~pip_core.models.errors.ModelAdapterError` family so a blocked fork is
indistinguishable from any other typed prediction failure at the call site.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from pip_core.models.errors import ModelAdapterError
from pip_core.schemas import AbsentReason

INSPECT_RECORDING_SUGGESTION = (
    "Switch recording depth to Inspect for future steps so their exact model "
    "input is retained; frames discarded by Minimal cannot be reconstructed."
)
"""The exact remedy a blocked replay offers (PLAN §05 recording depth)."""


class CatalogError(ValueError):
    """Base class for catalog/profile failures."""


class ControlValueError(CatalogError):
    """A requested value does not satisfy its declared type or bounds."""

    def __init__(self, *, control_id: str, reason: str) -> None:
        self.control_id = control_id
        self.reason = reason
        super().__init__(f"control {control_id!r} rejected the value: {reason}")


class UnknownControlError(CatalogError):
    """A control id is not part of this catalog build."""

    def __init__(self, *, control_id: str) -> None:
        self.control_id = control_id
        super().__init__(f"control {control_id!r} is not part of this catalog")


class ProfileMigrationError(CatalogError):
    """A profile document is structurally unreadable (not merely old/new)."""

    def __init__(self, *, detail: str) -> None:
        self.detail = detail
        super().__init__(f"profile document cannot be read: {detail}")


class BlockedReplayError(ModelAdapterError):
    """A fork cannot replay because its frozen input is missing or pruned.

    ``absent_reason`` distinguishes ``pruned`` (Minimal recording discarded it)
    from ``missing_artifact`` (the reference survived but the blob did not), and
    ``suggestion`` always names the honest remedy: future steps need Inspect
    recording. Replay never substitutes another frame or a placeholder image.
    """

    code: ClassVar[str] = "blocked_replay"

    def __init__(
        self,
        *,
        bundle_id: str,
        absent_reason: AbsentReason,
        frame_ids: Sequence[str],
        detail: str,
        suggestion: str = INSPECT_RECORDING_SUGGESTION,
    ) -> None:
        self.bundle_id = bundle_id
        self.absent_reason = absent_reason
        self.frame_ids = tuple(frame_ids)
        self.detail = detail
        self.suggestion = suggestion
        super().__init__(
            f"replay of bundle {bundle_id!r} is blocked: {detail} "
            f"({absent_reason.value}); {suggestion}",
            bundle_id=bundle_id,
            absent_reason=absent_reason.value,
            frame_ids=list(self.frame_ids),
            detail=detail,
            suggestion=suggestion,
        )


__all__ = [
    "INSPECT_RECORDING_SUGGESTION",
    "BlockedReplayError",
    "CatalogError",
    "ControlValueError",
    "ProfileMigrationError",
    "UnknownControlError",
]
