"""Frozen multi-frame bundles: the only input a predict-only fork may replay.

A bundle is immutable by construction. Each :class:`FrameCapture` either retains
its exact bytes (with a matching SHA-256) or carries an explicit
:class:`~pip_core.schemas.AbsentField` explaining why it cannot be replayed. A
pruned or missing frame blocks replay with :class:`BlockedReplayError`; it never
falls back to a neighbouring frame, a blank image, or a re-capture.
"""

from __future__ import annotations

import hashlib
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from pip_core.catalog.errors import BlockedReplayError
from pip_core.perception.preprocess import PerceptionSource
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    Observation,
    StrictModel,
)
from pip_core.store.depth import RecordingDepth

MAX_BUNDLE_FRAMES = 8
"""Matches ``AdapterRequest.images`` so a bundle can never exceed one request."""

_ABSENT_FRAME_REASONS = frozenset(
    {
        AbsentReason.PRUNED,
        AbsentReason.MISSING_ARTIFACT,
        AbsentReason.EXPIRED,
        AbsentReason.REDACTED_BY_POLICY,
    }
)
"""Reasons a frozen frame legitimately cannot be replayed."""


class FrameCapture(StrictModel):
    """One frozen capture: metadata always, bytes only when retained."""

    frame_id: str = Field(min_length=1, max_length=64)
    media_type: Literal["image/png", "image/jpeg", "image/webp"]
    width_px: int = Field(ge=1, le=20_000)
    height_px: int = Field(ge=1, le=20_000)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    captured_at_monotonic_ms: int = Field(ge=0)
    retained_bytes: Annotated[
        bytes | AbsentField[bytes], Field(union_mode="left_to_right")
    ] = Field(repr=False)

    @model_validator(mode="after")
    def _retention_is_honest(self) -> Self:
        if isinstance(self.retained_bytes, AbsentField):
            if self.retained_bytes.absent_reason not in _ABSENT_FRAME_REASONS:
                raise ValueError(
                    "an absent frame must explain why it cannot be replayed"
                )
            return self
        if not self.retained_bytes:
            raise ValueError("a retained frame cannot be empty")
        if hashlib.sha256(self.retained_bytes).hexdigest() != self.sha256:
            raise ValueError("retained frame sha256 does not match its bytes")
        return self

    @property
    def is_retained(self) -> bool:
        """True when the exact bytes are available for replay."""

        return not isinstance(self.retained_bytes, AbsentField)

    @property
    def absent_reason(self) -> AbsentReason | None:
        """Why this frame cannot be replayed, or ``None``."""

        if isinstance(self.retained_bytes, AbsentField):
            return self.retained_bytes.absent_reason
        return None

    @property
    def data(self) -> bytes:
        """Exact bytes; callers must check :attr:`is_retained` first."""

        if isinstance(self.retained_bytes, AbsentField):  # pragma: no cover - guard
            raise ValueError(f"frame {self.frame_id!r} has no retained bytes")
        return self.retained_bytes


class FrameBundle(StrictModel):
    """An ordered capture sequence plus the newest frame's observation metadata.

    ``frames`` run oldest to newest. Only the newest frame owns the coordinate
    transform used for proposals; older frames are context images.
    """

    bundle_id: str = Field(min_length=1, max_length=64)
    observation: Observation
    frames: tuple[FrameCapture, ...] = Field(min_length=1, max_length=MAX_BUNDLE_FRAMES)
    recording_depth: RecordingDepth = RecordingDepth.MINIMAL

    @model_validator(mode="after")
    def _frames_are_consistent(self) -> Self:
        ids = [frame.frame_id for frame in self.frames]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate frame_id in a frozen bundle")
        return self

    @property
    def newest(self) -> FrameCapture:
        """The current frame: the one the model's coordinates refer to."""

        return self.frames[-1]

    @property
    def history(self) -> tuple[FrameCapture, ...]:
        """Older frames, most recent first (the order they join a request)."""

        return tuple(reversed(self.frames[:-1]))

    @property
    def observation_hash(self) -> str:
        """Hash of the current frame's exact bytes."""

        return self.newest.sha256

    def require_replayable(self) -> tuple[FrameCapture, ...]:
        """Every frame, or a typed block naming the first absent reason."""

        absent = [frame for frame in self.frames if not frame.is_retained]
        if absent:
            first = absent[0]
            reason = first.absent_reason or AbsentReason.MISSING_ARTIFACT
            raise BlockedReplayError(
                bundle_id=self.bundle_id,
                absent_reason=reason,
                frame_ids=[frame.frame_id for frame in absent],
                detail=(
                    f"frame {first.frame_id!r} was recorded with "
                    f"recording_depth={self.recording_depth.value} and its exact "
                    "bytes are not retained"
                ),
            )
        return self.frames

    def source(self) -> PerceptionSource:
        """The current frame as a perception source for the M1·2 pipeline."""

        self.require_replayable()
        return PerceptionSource(
            observation=self.observation,
            image_bytes=self.newest.data,
            media_type=self.newest.media_type,
        )


__all__ = ["MAX_BUNDLE_FRAMES", "FrameBundle", "FrameCapture"]
