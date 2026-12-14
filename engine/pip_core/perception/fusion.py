"""Optional, pixel-first perception channel fusion (M4·1).

Pixels are the mandatory baseline channel: :class:`PerceptionFuser` works with
zero AX/OCR/window-list/DOM payloads and returns a pure pixel result. Every
optional channel is explicitly labelled, timestamped and geometry-epoch bound;
a fresh, matching channel contributes untrusted screen elements, while a stale,
mismatched, denied, revoked, missing or disabled channel is dropped with an
explicit reason and mapped to an :class:`~pip_core.schemas.AbsentReason`. Dropped
channels never prompt the user again and always fall back to pixels.

Conflict resolution is deterministic and documented:

* only fresh channels with matching ``geometry_epoch`` and timestamps within the
  configured alignment window participate;
* channels are arbitrated by ``FusionConfig.channel_priority`` (default
  ``ax`` → ``dom`` → ``ocr``); the window list supplies context and is never
  spatially suppressed by, or suppressing, control elements;
* a lower-priority element whose bounding box overlaps an accepted element by
  at least ``conflict_overlap_threshold`` (intersection over the smaller box)
  is dropped with a recorded :class:`FusionConflict`; when both labels are
  present and differ, the conflict is additionally labelled a label mismatch;
* every surviving element keeps ``trust_label=untrusted_screen`` and its
  explicit source channel.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import (
    AbsentReason,
    Region,
    StrictModel,
    TrustLabel,
)

FUSION_SCHEMA_VERSION: Literal["m4.1.fusion.v1"] = "m4.1.fusion.v1"
"""Version of the fusion record layout."""

DEFAULT_MAX_CHANNEL_AGE_MS = 250
"""Default freshness bound: a channel older than this is stale."""

DEFAULT_TIMESTAMP_TOLERANCE_MS = 50
"""Allowed future clock skew before a timestamp is unaligned."""

DEFAULT_CONFLICT_OVERLAP_THRESHOLD = 0.75
"""Intersection-over-smaller-box threshold for spatial conflict drop."""


class PerceptionFusionError(ValueError):
    """A structurally invalid fusion input."""


class FusionChannel(StrEnum):
    """A perception channel: pixels plus explicit optional channels."""

    PIXELS = "pixels"
    AX = "ax"
    OCR = "ocr"
    WINDOW_LIST = "window_list"
    DOM = "dom"


OPTIONAL_FUSION_CHANNELS: tuple[FusionChannel, ...] = (
    FusionChannel.AX,
    FusionChannel.OCR,
    FusionChannel.WINDOW_LIST,
    FusionChannel.DOM,
)
"""Optional channels in the deterministic reporting order."""

SPATIAL_ARBITRATION_CHANNELS: tuple[FusionChannel, ...] = (
    FusionChannel.AX,
    FusionChannel.DOM,
    FusionChannel.OCR,
)
"""Channels that participate in spatial element conflict arbitration."""


class ChannelDropReason(StrEnum):
    """Why an optional channel could not contribute to this observation."""

    DISABLED = "disabled"
    DENIED = "denied"
    REVOKED = "revoked"
    MISSING = "missing"
    STALE = "stale"
    GEOMETRY_EPOCH_MISMATCH = "geometry_epoch_mismatch"
    TIMESTAMP_UNALIGNED = "timestamp_unaligned"
    MALFORMED = "malformed"


_DROP_ABSENT_REASON: dict[ChannelDropReason, AbsentReason] = {
    ChannelDropReason.DISABLED: AbsentReason.NOT_APPLICABLE,
    ChannelDropReason.DENIED: AbsentReason.UNSUPPORTED_CAPABILITY,
    ChannelDropReason.REVOKED: AbsentReason.UNSUPPORTED_CAPABILITY,
    ChannelDropReason.MISSING: AbsentReason.MISSING_ARTIFACT,
    ChannelDropReason.STALE: AbsentReason.EXPIRED,
    ChannelDropReason.GEOMETRY_EPOCH_MISMATCH: AbsentReason.EXPIRED,
    ChannelDropReason.TIMESTAMP_UNALIGNED: AbsentReason.EXPIRED,
    ChannelDropReason.MALFORMED: AbsentReason.NOT_EXPOSED,
}


def absent_reason_for_drop(reason: ChannelDropReason) -> AbsentReason:
    """Map a channel drop reason onto the Schema v1 absence vocabulary."""

    return _DROP_ABSENT_REASON[reason]


class ConflictKind(StrEnum):
    """Kind of spatial conflict observed between two fresh channels."""

    SPATIAL_OVERLAP = "spatial_overlap"
    LABEL_MISMATCH = "label_mismatch"


class ChannelElement(StrictModel):
    """One element reported by an optional, untrusted screen channel."""

    element_id: str = Field(min_length=1, max_length=256)
    channel: FusionChannel
    role: str = Field(min_length=1, max_length=128)
    label: str = Field(default="", max_length=2_000)
    bounds_desktop_points: Region
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    secure_redacted: bool = False
    attributes: dict[str, str] = Field(default_factory=dict, max_length=32)
    trust_label: Literal[TrustLabel.UNTRUSTED_SCREEN] = TrustLabel.UNTRUSTED_SCREEN

    @model_validator(mode="after")
    def _element_is_untrusted_and_redacted(self) -> Self:
        if self.channel is FusionChannel.PIXELS:
            raise ValueError("pixels are the baseline channel, not an element channel")
        if self.trust_label is not TrustLabel.UNTRUSTED_SCREEN:
            raise ValueError("AX/OCR/window/DOM elements are always untrusted_screen")
        if self.secure_redacted and self.label not in {"", "[redacted]"}:
            raise ValueError("a securely redacted element must not carry its label")
        return self


class ChannelPayload(StrictModel):
    """One optional channel capture: explicit provenance, freshness and status.

    Unavailable payloads (denied/revoked/missing/disabled) carry an explicit
    ``unavailable_reason`` and no elements. ``user_prompt_issued`` is required
    to be ``False``: a denied or revoked channel is dropped silently and never
    triggers another permission prompt.
    """

    channel: FusionChannel
    captured_at_ms: int = Field(ge=0)
    geometry_epoch: int = Field(ge=0)
    elements: tuple[ChannelElement, ...] = Field(default=(), max_length=4_096)
    available: bool = True
    unavailable_reason: ChannelDropReason | None = None
    user_prompt_issued: Literal[False] = False
    trust_label: Literal[TrustLabel.UNTRUSTED_SCREEN] = TrustLabel.UNTRUSTED_SCREEN

    @model_validator(mode="after")
    def _payload_is_coherent(self) -> Self:
        if self.channel is FusionChannel.PIXELS:
            raise ValueError("pixels are the mandatory baseline, not a channel payload")
        if self.trust_label is not TrustLabel.UNTRUSTED_SCREEN:
            raise ValueError("every perception channel payload is untrusted_screen")
        if self.available and self.unavailable_reason is not None:
            raise ValueError("an available channel cannot carry unavailable_reason")
        if not self.available:
            if self.unavailable_reason is None:
                raise ValueError("an unavailable channel requires unavailable_reason")
            if self.elements:
                raise ValueError("an unavailable channel must not report elements")
        for element in self.elements:
            if element.channel is not self.channel:
                raise ValueError("element channel must match its payload channel")
        return self

    @classmethod
    def fresh(
        cls,
        *,
        channel: FusionChannel,
        captured_at_ms: int,
        geometry_epoch: int,
        elements: Sequence[ChannelElement] = (),
    ) -> ChannelPayload:
        """Build an available payload from explicit untrusted screen elements."""

        return cls(
            channel=channel,
            captured_at_ms=captured_at_ms,
            geometry_epoch=geometry_epoch,
            elements=tuple(elements),
            available=True,
        )

    @classmethod
    def unavailable(
        cls,
        *,
        channel: FusionChannel,
        captured_at_ms: int,
        geometry_epoch: int,
        reason: ChannelDropReason,
    ) -> ChannelPayload:
        """Build an unavailable payload with an explicit drop reason."""

        if reason in {ChannelDropReason.STALE, ChannelDropReason.GEOMETRY_EPOCH_MISMATCH}:
            raise ValueError("stale/epoch drop reasons are computed by the fuser")
        return cls(
            channel=channel,
            captured_at_ms=captured_at_ms,
            geometry_epoch=geometry_epoch,
            elements=(),
            available=False,
            unavailable_reason=reason,
        )


class FusionConfig(StrictModel):
    """Freshness, alignment and conflict-resolution settings (L3 perception)."""

    max_channel_age_ms: int = Field(
        default=DEFAULT_MAX_CHANNEL_AGE_MS,
        ge=1,
        le=60_000,
        description="A channel older than this many milliseconds is stale.",
    )
    timestamp_tolerance_ms: int = Field(
        default=DEFAULT_TIMESTAMP_TOLERANCE_MS,
        ge=0,
        le=5_000,
        description="Allowed clock skew for a channel timestamp ahead of the capture.",
    )
    conflict_overlap_threshold: float = Field(
        default=DEFAULT_CONFLICT_OVERLAP_THRESHOLD,
        gt=0.0,
        le=1.0,
        description="Intersection-over-smaller-box threshold for conflict drops.",
    )
    enabled_channels: tuple[FusionChannel, ...] = Field(
        default=OPTIONAL_FUSION_CHANNELS,
        description="Optional channels enabled for this profile; pixels are always on.",
    )
    channel_priority: tuple[FusionChannel, ...] = Field(
        default=SPATIAL_ARBITRATION_CHANNELS,
        description="Fresh-channel priority for spatial conflict resolution.",
    )

    @model_validator(mode="after")
    def _channels_are_optional_and_unique(self) -> Self:
        if len(set(self.enabled_channels)) != len(self.enabled_channels):
            raise ValueError("enabled_channels must be unique")
        if FusionChannel.PIXELS in self.enabled_channels:
            raise ValueError("pixels are always enabled and are not optional")
        if len(set(self.channel_priority)) != len(self.channel_priority):
            raise ValueError("channel_priority must be unique")
        if FusionChannel.PIXELS in self.channel_priority:
            raise ValueError("pixels are the baseline, not an arbitration channel")
        if FusionChannel.WINDOW_LIST in self.channel_priority:
            raise ValueError("window-list metadata is context and not spatially suppressed")
        return self

    @classmethod
    def pixel_only(
        cls, *, max_channel_age_ms: int = DEFAULT_MAX_CHANNEL_AGE_MS
    ) -> FusionConfig:
        """Config that disables every optional channel."""

        return cls(
            enabled_channels=(),
            max_channel_age_ms=max_channel_age_ms,
        )


class ChannelReport(StrictModel):
    """Outcome for one optional channel in a single fusion pass."""

    channel: FusionChannel
    active: bool
    age_ms: int | None = Field(default=None, ge=0)
    input_elements: int = Field(ge=0)
    accepted_elements: int = Field(ge=0)
    drop_reason: ChannelDropReason | None = None
    absent_reason: AbsentReason | None = None
    fallback_to_pixels_only: bool = False
    user_prompt_issued: Literal[False] = False

    @model_validator(mode="after")
    def _status_matches_drop(self) -> Self:
        if self.channel is FusionChannel.PIXELS:
            raise ValueError("reports describe optional channels, not pixels")
        if self.active:
            if self.drop_reason is not None or self.absent_reason is not None:
                raise ValueError("an active channel cannot carry a drop reason")
            if self.fallback_to_pixels_only and self.accepted_elements > 0:
                raise ValueError("an accepted channel is not a pixel-only fallback")
        else:
            if self.drop_reason is None or self.absent_reason is None:
                raise ValueError("a dropped channel requires drop and absent reasons")
            if self.accepted_elements != 0:
                raise ValueError("a dropped channel cannot contribute elements")
        return self


class FusionConflict(StrictModel):
    """One explicit spatial conflict resolved in favour of a higher-priority channel."""

    conflict_id: str = Field(min_length=1, max_length=128)
    kind: ConflictKind
    kept_element_id: str = Field(min_length=1, max_length=256)
    kept_channel: FusionChannel
    dropped_element_id: str = Field(min_length=1, max_length=256)
    dropped_channel: FusionChannel
    overlap_fraction: float = Field(ge=0.0, le=1.0)
    labels_agree: bool
    resolution: str = Field(min_length=1, max_length=240)

    @model_validator(mode="after")
    def _channels_differ(self) -> Self:
        if self.kept_channel is self.dropped_channel:
            raise ValueError("spatial conflicts are resolved across channels")
        return self


class FusedPerception(StrictModel):
    """The fused result for one observation: pixels always present, optional channels explicit."""

    schema_version: Literal["m4.1.fusion.v1"] = FUSION_SCHEMA_VERSION
    captured_at_ms: int = Field(ge=0)
    geometry_epoch: int = Field(ge=0)
    frame_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    active_channels: tuple[FusionChannel, ...]
    elements: tuple[ChannelElement, ...] = Field(default=(), max_length=8_192)
    channel_reports: tuple[ChannelReport, ...] = Field(default=(), max_length=8)
    conflicts: tuple[FusionConflict, ...] = Field(default=(), max_length=4_096)
    trust_label: Literal[TrustLabel.UNTRUSTED_SCREEN] = TrustLabel.UNTRUSTED_SCREEN

    @model_validator(mode="after")
    def _result_is_coherent(self) -> FusedPerception:
        if not self.active_channels:
            raise ValueError("pixels are always active")
        if self.active_channels[0] is not FusionChannel.PIXELS:
            raise ValueError("pixels must be the first active channel")
        if len(set(self.active_channels)) != len(self.active_channels):
            raise ValueError("active_channels must be unique")
        if self.trust_label is not TrustLabel.UNTRUSTED_SCREEN:
            raise ValueError("fused perception is always untrusted_screen")
        active_optional = set(self.active_channels) - {FusionChannel.PIXELS}
        for element in self.elements:
            if element.channel not in active_optional:
                raise ValueError("element channel is not active in this fusion result")
            if element.trust_label is not TrustLabel.UNTRUSTED_SCREEN:
                raise ValueError("fused elements must keep untrusted_screen provenance")
        if len(self.channel_reports) != len(OPTIONAL_FUSION_CHANNELS):
            raise ValueError("one report is required for every optional channel")
        if tuple(report.channel for report in self.channel_reports) != OPTIONAL_FUSION_CHANNELS:
            raise ValueError("channel reports must be in deterministic channel order")
        reported_active = {
            report.channel
            for report in self.channel_reports
            if report.active
        }
        if reported_active != active_optional:
            raise ValueError("active channels must agree with channel reports")
        return self

    @property
    def pixel_only_fallback(self) -> bool:
        """True when no optional channel contributed and pixels are the sole channel."""

        return self.active_channels == (FusionChannel.PIXELS,)

    def elements_for(self, channel: FusionChannel) -> tuple[ChannelElement, ...]:
        """Surviving elements attributed to one channel."""

        return tuple(element for element in self.elements if element.channel is channel)


def _rect_area(region: Region) -> float:
    return region.width * region.height


def _overlap_fraction(first: Region, second: Region) -> float:
    left = max(first.x, second.x)
    top = max(first.y, second.y)
    right = min(first.x + first.width, second.x + second.width)
    bottom = min(first.y + first.height, second.y + second.height)
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    smaller = min(_rect_area(first), _rect_area(second))
    if smaller <= 0.0:
        return 0.0
    return min(1.0, intersection / smaller)


def _normalized_label(label: str) -> str:
    return " ".join(label.strip().lower().split())


class PerceptionFuser:
    """Pure, composable fusion of pixels with explicit optional channels."""

    def __init__(self, config: FusionConfig | None = None) -> None:
        self._config = config if config is not None else FusionConfig()

    @property
    def config(self) -> FusionConfig:
        """Effective fusion settings."""

        return self._config

    def fuse(
        self,
        *,
        captured_at_ms: int,
        geometry_epoch: int,
        frame_sha256: str | None = None,
        channels: Sequence[ChannelPayload] = (),
        config: FusionConfig | None = None,
    ) -> FusedPerception:
        """Fuse optional channel payloads against one capture timebase.

        The pixel channel is always present. A missing payload for an enabled
        channel is recorded as an explicit ``missing`` drop, never as an error.
        """

        active_config = config if config is not None else self._config
        by_channel: dict[FusionChannel, ChannelPayload] = {}
        for incoming in channels:
            if incoming.channel in by_channel:
                raise PerceptionFusionError(
                    f"duplicate payload for channel {incoming.channel.value!r}"
                )
            by_channel[incoming.channel] = incoming

        reports: dict[FusionChannel, ChannelReport] = {}
        fresh_payloads: dict[FusionChannel, ChannelPayload] = {}

        for channel in OPTIONAL_FUSION_CHANNELS:
            maybe_payload = by_channel.get(channel)
            if channel not in active_config.enabled_channels:
                input_count = 0 if maybe_payload is None else len(maybe_payload.elements)
                reports[channel] = self._dropped_report(
                    channel=channel,
                    reason=ChannelDropReason.DISABLED,
                    input_elements=input_count,
                    age_ms=self._age_ms(maybe_payload, captured_at_ms),
                )
                continue
            if maybe_payload is None:
                reports[channel] = self._dropped_report(
                    channel=channel,
                    reason=ChannelDropReason.MISSING,
                    input_elements=0,
                    age_ms=None,
                )
                continue
            age_ms = self._age_ms(maybe_payload, captured_at_ms)
            if not maybe_payload.available:
                reason = maybe_payload.unavailable_reason or ChannelDropReason.MISSING
                reports[channel] = self._dropped_report(
                    channel=channel,
                    reason=reason,
                    input_elements=0,
                    age_ms=age_ms,
                )
                continue
            if maybe_payload.geometry_epoch != geometry_epoch:
                reports[channel] = self._dropped_report(
                    channel=channel,
                    reason=ChannelDropReason.GEOMETRY_EPOCH_MISMATCH,
                    input_elements=len(maybe_payload.elements),
                    age_ms=age_ms,
                )
                continue
            raw_age = age_ms if age_ms is not None else 0
            if raw_age < -active_config.timestamp_tolerance_ms:
                reports[channel] = self._dropped_report(
                    channel=channel,
                    reason=ChannelDropReason.TIMESTAMP_UNALIGNED,
                    input_elements=len(maybe_payload.elements),
                    age_ms=0,
                )
                continue
            if raw_age > active_config.max_channel_age_ms:
                reports[channel] = self._dropped_report(
                    channel=channel,
                    reason=ChannelDropReason.STALE,
                    input_elements=len(maybe_payload.elements),
                    age_ms=raw_age,
                )
                continue
            fresh_payloads[channel] = maybe_payload

        valid_payloads = fresh_payloads

        accepted_elements: list[ChannelElement] = []
        conflicts: list[FusionConflict] = []
        accepted_count: dict[FusionChannel, int] = {
            channel: 0 for channel in OPTIONAL_FUSION_CHANNELS
        }

        priority_order = list(active_config.channel_priority)
        for channel in SPATIAL_ARBITRATION_CHANNELS:
            if channel not in priority_order:
                priority_order.append(channel)
        priority_rank = {channel: rank for rank, channel in enumerate(priority_order)}

        accepted_controls: list[ChannelElement] = []
        for channel in priority_order:
            valid_payload = valid_payloads.get(channel)
            if valid_payload is None or channel not in SPATIAL_ARBITRATION_CHANNELS:
                continue
            for element in valid_payload.elements:
                conflict = self._conflict_with_accepted(
                    element=element,
                    accepted=accepted_controls,
                    threshold=active_config.conflict_overlap_threshold,
                    rank_of=lambda item: priority_rank.get(item.channel, len(priority_order)),
                )
                if conflict is not None:
                    conflicts.append(
                        FusionConflict(
                            conflict_id=f"cf-{len(conflicts) + 1:04d}",
                            kind=conflict[0],
                            kept_element_id=conflict[1].element_id,
                            kept_channel=conflict[1].channel,
                            dropped_element_id=element.element_id,
                            dropped_channel=element.channel,
                            overlap_fraction=conflict[2],
                            labels_agree=conflict[3],
                            resolution=(
                                f"{conflict[1].channel.value} wins over "
                                f"{element.channel.value} for untrusted element overlap"
                            ),
                        )
                    )
                    continue
                accepted_controls.append(element)
                accepted_elements.append(element)
                accepted_count[channel] += 1

        window_payload = valid_payloads.get(FusionChannel.WINDOW_LIST)
        if window_payload is not None:
            for element in window_payload.elements:
                accepted_elements.append(element)
                accepted_count[FusionChannel.WINDOW_LIST] += 1

        # Keep element ordering deterministic: arbitration priority, window list,
        # then element id within a channel.
        channel_order = {
            channel: rank
            for rank, channel in enumerate(
                (*priority_order, FusionChannel.WINDOW_LIST)
            )
        }
        accepted_elements.sort(
            key=lambda element: (
                channel_order.get(element.channel, 999),
                element.element_id,
            )
        )

        for channel in OPTIONAL_FUSION_CHANNELS:
            if channel in reports:
                continue
            fresh_payload = valid_payloads[channel]
            elements_in = len(fresh_payload.elements)
            accepted = accepted_count[channel]
            reports[channel] = ChannelReport(
                channel=channel,
                active=True,
                age_ms=max(0, self._age_ms(fresh_payload, captured_at_ms) or 0),
                input_elements=elements_in,
                accepted_elements=accepted,
                drop_reason=None,
                absent_reason=None,
                fallback_to_pixels_only=False,
            )

        active_optional = tuple(
            channel
            for channel in OPTIONAL_FUSION_CHANNELS
            if reports[channel].active
        )
        pixel_fallback = not active_optional
        if pixel_fallback:
            reports = {
                channel: report.model_copy(
                    update={
                        "fallback_to_pixels_only": True,
                        "accepted_elements": 0,
                    }
                )
                if report.active
                else report
                for channel, report in reports.items()
            }

        return FusedPerception(
            captured_at_ms=captured_at_ms,
            geometry_epoch=geometry_epoch,
            frame_sha256=frame_sha256,
            active_channels=(FusionChannel.PIXELS, *active_optional),
            elements=tuple(accepted_elements),
            channel_reports=tuple(reports[channel] for channel in OPTIONAL_FUSION_CHANNELS),
            conflicts=tuple(conflicts),
        )

    def fuse_pixel_only(
        self,
        *,
        captured_at_ms: int,
        geometry_epoch: int,
        frame_sha256: str | None = None,
    ) -> FusedPerception:
        """Return pure screen-first pixels with all optional channels disabled."""

        pixel_only = FusionConfig.pixel_only(max_channel_age_ms=self._config.max_channel_age_ms)
        return self.fuse(
            captured_at_ms=captured_at_ms,
            geometry_epoch=geometry_epoch,
            frame_sha256=frame_sha256,
            channels=(),
            config=pixel_only,
        )

    @staticmethod
    def _age_ms(payload: ChannelPayload | None, captured_at_ms: int) -> int | None:
        if payload is None:
            return None
        return captured_at_ms - payload.captured_at_ms

    @staticmethod
    def _dropped_report(
        *,
        channel: FusionChannel,
        reason: ChannelDropReason,
        input_elements: int,
        age_ms: int | None,
    ) -> ChannelReport:
        return ChannelReport(
            channel=channel,
            active=False,
            age_ms=None if age_ms is None else max(0, age_ms),
            input_elements=input_elements,
            accepted_elements=0,
            drop_reason=reason,
            absent_reason=absent_reason_for_drop(reason),
            fallback_to_pixels_only=True,
        )

    @staticmethod
    def _conflict_with_accepted(
        *,
        element: ChannelElement,
        accepted: Sequence[ChannelElement],
        threshold: float,
        rank_of: Callable[[ChannelElement], int],
    ) -> tuple[ConflictKind, ChannelElement, float, bool] | None:
        element_rank = rank_of(element)
        best: tuple[ConflictKind, ChannelElement, float, bool] | None = None
        for other in accepted:
            if other.channel is element.channel:
                continue
            other_rank = rank_of(other)
            if other_rank > element_rank:
                continue
            fraction = _overlap_fraction(other.bounds_desktop_points, element.bounds_desktop_points)
            if fraction < threshold:
                continue
            left_label = _normalized_label(other.label)
            right_label = _normalized_label(element.label)
            labels_agree = not (left_label and right_label and left_label != right_label)
            kind = (
                ConflictKind.SPATIAL_OVERLAP
                if labels_agree
                else ConflictKind.LABEL_MISMATCH
            )
            candidate = (kind, other, fraction, labels_agree)
            if best is None or fraction > best[2]:
                best = candidate
        return best


__all__ = [
    "DEFAULT_CONFLICT_OVERLAP_THRESHOLD",
    "DEFAULT_MAX_CHANNEL_AGE_MS",
    "DEFAULT_TIMESTAMP_TOLERANCE_MS",
    "FUSION_SCHEMA_VERSION",
    "OPTIONAL_FUSION_CHANNELS",
    "SPATIAL_ARBITRATION_CHANNELS",
    "ChannelDropReason",
    "ChannelElement",
    "ChannelPayload",
    "ChannelReport",
    "ConflictKind",
    "FusedPerception",
    "FusionChannel",
    "FusionConfig",
    "FusionConflict",
    "PerceptionFuser",
    "PerceptionFusionError",
    "absent_reason_for_drop",
]
