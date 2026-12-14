"""Unit tests for the pixel-first optional perception channel fuser (M4·1)."""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from pip_core.perception.fusion import (
    OPTIONAL_FUSION_CHANNELS,
    ChannelDropReason,
    ChannelElement,
    ChannelPayload,
    ConflictKind,
    FusionChannel,
    FusionConfig,
    PerceptionFuser,
    PerceptionFusionError,
    absent_reason_for_drop,
)
from pip_core.schemas import AbsentReason, Region, TrustLabel


def _element(
    element_id: str,
    channel: FusionChannel,
    *,
    label: str = "Submit",
    bounds: Region | None = None,
    role: str = "AXButton",
    secure_redacted: bool = False,
) -> ChannelElement:
    return ChannelElement(
        element_id=element_id,
        channel=channel,
        role=role,
        label=label,
        bounds_desktop_points=bounds
        or Region(x=100.0, y=80.0, width=80.0, height=28.0),
        confidence=0.95 if channel is FusionChannel.OCR else None,
        secure_redacted=secure_redacted,
    )


def test_pixel_only_works_with_zero_optional_channel_payloads() -> None:
    fuser = PerceptionFuser()
    result = fuser.fuse_pixel_only(
        captured_at_ms=5_000,
        geometry_epoch=4,
        frame_sha256="a" * 64,
    )
    assert result.active_channels == (FusionChannel.PIXELS,)
    assert result.pixel_only_fallback is True
    assert result.elements == ()
    assert result.conflicts == ()
    assert result.trust_label is TrustLabel.UNTRUSTED_SCREEN
    assert len(result.channel_reports) == len(OPTIONAL_FUSION_CHANNELS)
    for report in result.channel_reports:
        assert report.active is False
        assert report.drop_reason is ChannelDropReason.DISABLED
        assert report.absent_reason is AbsentReason.NOT_APPLICABLE
        assert report.fallback_to_pixels_only is True
        assert report.user_prompt_issued is False
    assert "channels" not in inspect.signature(fuser.fuse_pixel_only).parameters


def test_disabling_all_optional_channels_restores_pure_pixel_operation() -> None:
    ax = ChannelPayload.fresh(
        channel=FusionChannel.AX,
        captured_at_ms=1_000,
        geometry_epoch=2,
        elements=[_element("ax-1", FusionChannel.AX)],
    )
    fuser = PerceptionFuser(FusionConfig.pixel_only(max_channel_age_ms=200))
    result = fuser.fuse(
        captured_at_ms=1_000,
        geometry_epoch=2,
        channels=[ax],
    )
    assert result.active_channels == (FusionChannel.PIXELS,)
    assert result.pixel_only_fallback is True
    assert result.elements == ()
    ax_report = next(r for r in result.channel_reports if r.channel is FusionChannel.AX)
    assert ax_report.active is False
    assert ax_report.drop_reason is ChannelDropReason.DISABLED
    assert ax_report.input_elements == 1
    assert ax_report.accepted_elements == 0
    assert ax_report.fallback_to_pixels_only is True


def test_fresh_channels_preserve_untrusted_provenance_and_attribution() -> None:
    ax = ChannelPayload.fresh(
        channel=FusionChannel.AX,
        captured_at_ms=2_000,
        geometry_epoch=7,
        elements=[
            _element(
                "ax-1",
                FusionChannel.AX,
                bounds=Region(x=10.0, y=10.0, width=100.0, height=30.0),
            )
        ],
    )
    ocr = ChannelPayload.fresh(
        channel=FusionChannel.OCR,
        captured_at_ms=1_990,
        geometry_epoch=7,
        elements=[
            _element(
                "ocr-1",
                FusionChannel.OCR,
                label="Settings",
                role="text",
                bounds=Region(x=200.0, y=40.0, width=70.0, height=20.0),
            )
        ],
    )
    windows = ChannelPayload.fresh(
        channel=FusionChannel.WINDOW_LIST,
        captured_at_ms=1_995,
        geometry_epoch=7,
        elements=[
            _element(
                "window-42",
                FusionChannel.WINDOW_LIST,
                label="Main",
                role="window",
                bounds=Region(x=0.0, y=0.0, width=600.0, height=400.0),
            )
        ],
    )
    dom = ChannelPayload.fresh(
        channel=FusionChannel.DOM,
        captured_at_ms=2_000,
        geometry_epoch=7,
        elements=[
            _element(
                "dom-1",
                FusionChannel.DOM,
                label="Search",
                role="button",
                bounds=Region(x=350.0, y=60.0, width=90.0, height=30.0),
            )
        ],
    )
    result = PerceptionFuser().fuse(
        captured_at_ms=2_000,
        geometry_epoch=7,
        frame_sha256="b" * 64,
        channels=[ax, ocr, windows, dom],
    )
    assert result.active_channels == (
        FusionChannel.PIXELS,
        FusionChannel.AX,
        FusionChannel.OCR,
        FusionChannel.WINDOW_LIST,
        FusionChannel.DOM,
    )
    assert result.pixel_only_fallback is False
    assert result.trust_label is TrustLabel.UNTRUSTED_SCREEN
    for element in result.elements:
        assert element.trust_label is TrustLabel.UNTRUSTED_SCREEN
    assert [e.element_id for e in result.elements_for(FusionChannel.AX)] == ["ax-1"]
    assert [e.element_id for e in result.elements_for(FusionChannel.OCR)] == ["ocr-1"]
    assert [
        e.element_id for e in result.elements_for(FusionChannel.WINDOW_LIST)
    ] == ["window-42"]
    assert [e.element_id for e in result.elements_for(FusionChannel.DOM)] == ["dom-1"]
    # The window frame overlaps every control but window metadata is context only.
    assert result.conflicts == ()
    reports = {report.channel: report for report in result.channel_reports}
    assert reports[FusionChannel.AX].age_ms == 0
    assert reports[FusionChannel.OCR].age_ms == 10
    assert reports[FusionChannel.WINDOW_LIST].accepted_elements == 1
    assert all(report.active for report in reports.values())


@pytest.mark.parametrize(
    ("reason", "absent"),
    [
        (ChannelDropReason.DENIED, AbsentReason.UNSUPPORTED_CAPABILITY),
        (ChannelDropReason.REVOKED, AbsentReason.UNSUPPORTED_CAPABILITY),
        (ChannelDropReason.DISABLED, AbsentReason.NOT_APPLICABLE),
        (ChannelDropReason.MISSING, AbsentReason.MISSING_ARTIFACT),
        (ChannelDropReason.STALE, AbsentReason.EXPIRED),
        (ChannelDropReason.GEOMETRY_EPOCH_MISMATCH, AbsentReason.EXPIRED),
        (ChannelDropReason.TIMESTAMP_UNALIGNED, AbsentReason.EXPIRED),
        (ChannelDropReason.MALFORMED, AbsentReason.NOT_EXPOSED),
    ],
)
def test_every_drop_reason_has_an_explicit_absent_reason(
    reason: ChannelDropReason, absent: AbsentReason
) -> None:
    assert absent_reason_for_drop(reason) is absent


def test_denied_and_revoked_channels_drop_without_prompting() -> None:
    denied = ChannelPayload.unavailable(
        channel=FusionChannel.AX,
        captured_at_ms=1_000,
        geometry_epoch=3,
        reason=ChannelDropReason.DENIED,
    )
    revoked = ChannelPayload.unavailable(
        channel=FusionChannel.DOM,
        captured_at_ms=1_000,
        geometry_epoch=3,
        reason=ChannelDropReason.REVOKED,
    )
    only_denied = PerceptionFuser().fuse(
        captured_at_ms=1_000,
        geometry_epoch=3,
        channels=[denied],
    )
    report = next(r for r in only_denied.channel_reports if r.channel is FusionChannel.AX)
    assert report.active is False
    assert report.drop_reason is ChannelDropReason.DENIED
    assert report.absent_reason is AbsentReason.UNSUPPORTED_CAPABILITY
    assert report.user_prompt_issued is False
    assert only_denied.pixel_only_fallback is True

    result = PerceptionFuser().fuse(
        captured_at_ms=1_000,
        geometry_epoch=3,
        channels=[denied, revoked],
    )
    assert result.active_channels == (FusionChannel.PIXELS,)
    assert result.pixel_only_fallback is True
    reports = {r.channel: r for r in result.channel_reports}
    assert reports[FusionChannel.AX].drop_reason is ChannelDropReason.DENIED
    assert reports[FusionChannel.DOM].drop_reason is ChannelDropReason.REVOKED
    assert reports[FusionChannel.OCR].drop_reason is ChannelDropReason.MISSING
    assert reports[FusionChannel.WINDOW_LIST].drop_reason is ChannelDropReason.MISSING
    assert reports[FusionChannel.OCR].absent_reason is AbsentReason.MISSING_ARTIFACT
    assert all(r.user_prompt_issued is False for r in reports.values())


def test_stale_and_geometry_epoch_mismatched_channels_are_dropped() -> None:
    stale_ax = ChannelPayload.fresh(
        channel=FusionChannel.AX,
        captured_at_ms=899,
        geometry_epoch=5,
        elements=[_element("stale-ax", FusionChannel.AX, label="Stale")],
    )
    mismatched_epoch_ocr = ChannelPayload.fresh(
        channel=FusionChannel.OCR,
        captured_at_ms=1_000,
        geometry_epoch=4,
        elements=[_element("old-ocr", FusionChannel.OCR, label="Old")],
    )
    fresh_dom = ChannelPayload.fresh(
        channel=FusionChannel.DOM,
        captured_at_ms=1_000,
        geometry_epoch=5,
        elements=[_element("fresh-dom", FusionChannel.DOM, label="Fresh", role="button")],
    )
    future_window = ChannelPayload.fresh(
        channel=FusionChannel.WINDOW_LIST,
        captured_at_ms=1_020,
        geometry_epoch=5,
        elements=[_element("future-window", FusionChannel.WINDOW_LIST, role="window")],
    )
    result = PerceptionFuser(
        FusionConfig(max_channel_age_ms=100, timestamp_tolerance_ms=10)
    ).fuse(
        captured_at_ms=1_000,
        geometry_epoch=5,
        channels=[stale_ax, mismatched_epoch_ocr, fresh_dom, future_window],
    )
    reports = {r.channel: r for r in result.channel_reports}
    assert reports[FusionChannel.AX].drop_reason is ChannelDropReason.STALE
    assert reports[FusionChannel.AX].absent_reason is AbsentReason.EXPIRED
    assert reports[FusionChannel.AX].age_ms == 101
    assert reports[FusionChannel.OCR].drop_reason is ChannelDropReason.GEOMETRY_EPOCH_MISMATCH
    assert reports[FusionChannel.WINDOW_LIST].drop_reason is ChannelDropReason.TIMESTAMP_UNALIGNED
    assert reports[FusionChannel.DOM].active is True
    # Fresh channel beats stale/mismatched candidates; stale ones never enter conflicts.
    assert result.active_channels == (FusionChannel.PIXELS, FusionChannel.DOM)
    assert [e.element_id for e in result.elements] == ["fresh-dom"]
    assert result.conflicts == ()


def test_timestamp_within_tolerance_counts_as_fresh() -> None:
    slightly_ahead = ChannelPayload.fresh(
        channel=FusionChannel.AX,
        captured_at_ms=1_005,
        geometry_epoch=1,
        elements=[_element("ax-ahead", FusionChannel.AX)],
    )
    result = PerceptionFuser(
        FusionConfig(max_channel_age_ms=100, timestamp_tolerance_ms=10)
    ).fuse(
        captured_at_ms=1_000,
        geometry_epoch=1,
        channels=[slightly_ahead],
    )
    report = next(r for r in result.channel_reports if r.channel is FusionChannel.AX)
    assert report.active is True
    assert report.age_ms == 0
    assert result.active_channels == (FusionChannel.PIXELS, FusionChannel.AX)


def test_fresh_ax_wins_spatial_conflicts_over_ocr_and_dom() -> None:
    bounds = Region(x=100.0, y=80.0, width=80.0, height=28.0)
    ax = ChannelPayload.fresh(
        channel=FusionChannel.AX,
        captured_at_ms=1_000,
        geometry_epoch=2,
        elements=[_element("ax-1", FusionChannel.AX, label="Submit", bounds=bounds)],
    )
    dom = ChannelPayload.fresh(
        channel=FusionChannel.DOM,
        captured_at_ms=1_000,
        geometry_epoch=2,
        elements=[
            _element("dom-1", FusionChannel.DOM, label="Submit", bounds=bounds, role="button")
        ],
    )
    ocr = ChannelPayload.fresh(
        channel=FusionChannel.OCR,
        captured_at_ms=1_000,
        geometry_epoch=2,
        elements=[
            _element("ocr-1", FusionChannel.OCR, label="Cancel", bounds=bounds, role="text")
        ],
    )
    result = PerceptionFuser().fuse(
        captured_at_ms=1_000,
        geometry_epoch=2,
        channels=[ocr, dom, ax],
    )
    assert [e.element_id for e in result.elements] == ["ax-1"]
    assert result.elements[0].channel is FusionChannel.AX
    conflicts = {conflict.dropped_element_id: conflict for conflict in result.conflicts}
    assert set(conflicts) == {"dom-1", "ocr-1"}
    assert conflicts["dom-1"].kept_element_id == "ax-1"
    assert conflicts["dom-1"].kind is ConflictKind.SPATIAL_OVERLAP
    assert conflicts["dom-1"].labels_agree is True
    assert conflicts["ocr-1"].kind is ConflictKind.LABEL_MISMATCH
    assert conflicts["ocr-1"].labels_agree is False
    assert all(c.overlap_fraction == 1.0 for c in conflicts.values())
    assert all(c.kept_channel is FusionChannel.AX for c in conflicts.values())


def test_conflict_priority_is_configurable() -> None:
    bounds = Region(x=100.0, y=80.0, width=80.0, height=28.0)
    ax = ChannelPayload.fresh(
        channel=FusionChannel.AX,
        captured_at_ms=1_000,
        geometry_epoch=2,
        elements=[_element("ax-1", FusionChannel.AX, label="Submit", bounds=bounds)],
    )
    ocr = ChannelPayload.fresh(
        channel=FusionChannel.OCR,
        captured_at_ms=1_000,
        geometry_epoch=2,
        elements=[
            _element("ocr-1", FusionChannel.OCR, label="Submit", bounds=bounds, role="text")
        ],
    )
    config = FusionConfig(
        channel_priority=(FusionChannel.OCR, FusionChannel.AX, FusionChannel.DOM)
    )
    result = PerceptionFuser(config).fuse(
        captured_at_ms=1_000,
        geometry_epoch=2,
        channels=[ax, ocr],
    )
    assert [e.element_id for e in result.elements] == ["ocr-1"]
    assert result.conflicts[0].kept_channel is FusionChannel.OCR
    assert result.conflicts[0].dropped_channel is FusionChannel.AX


def test_partial_overlap_below_threshold_keeps_both_elements() -> None:
    ax = ChannelPayload.fresh(
        channel=FusionChannel.AX,
        captured_at_ms=1_000,
        geometry_epoch=2,
        elements=[
            _element(
                "ax-1",
                FusionChannel.AX,
                bounds=Region(x=0.0, y=0.0, width=100.0, height=100.0),
            )
        ],
    )
    ocr = ChannelPayload.fresh(
        channel=FusionChannel.OCR,
        captured_at_ms=1_000,
        geometry_epoch=2,
        elements=[
            _element(
                "ocr-1",
                FusionChannel.OCR,
                bounds=Region(x=90.0, y=0.0, width=50.0, height=20.0),
                role="text",
            )
        ],
    )
    result = PerceptionFuser().fuse(
        captured_at_ms=1_000,
        geometry_epoch=2,
        channels=[ax, ocr],
    )
    assert {e.element_id for e in result.elements} == {"ax-1", "ocr-1"}
    assert result.conflicts == ()


def test_secure_redaction_and_structural_validation() -> None:
    redacted = _element(
        "ax-secure",
        FusionChannel.AX,
        label="[redacted]",
        role="AXSecureTextField",
        secure_redacted=True,
    )
    assert redacted.label == "[redacted]"
    with pytest.raises(ValidationError):
        _element(
            "ax-secure",
            FusionChannel.AX,
            label="hunter2",
            role="AXSecureTextField",
            secure_redacted=True,
        )
    with pytest.raises(ValidationError):
        ChannelPayload(
            channel=FusionChannel.AX,
            captured_at_ms=1,
            geometry_epoch=1,
            available=False,
            unavailable_reason=None,
        )
    with pytest.raises(ValidationError):
        ChannelPayload(
            channel=FusionChannel.AX,
            captured_at_ms=1,
            geometry_epoch=1,
            available=True,
            unavailable_reason=ChannelDropReason.DENIED,
        )
    with pytest.raises(ValidationError):
        ChannelPayload(
            channel=FusionChannel.AX,
            captured_at_ms=1,
            geometry_epoch=1,
            available=True,
            user_prompt_issued=True,
        )
    with pytest.raises(ValidationError):
        ChannelElement(
            element_id="ax-bad-trust",
            channel=FusionChannel.AX,
            role="AXButton",
            label="x",
            bounds_desktop_points=Region(x=0.0, y=0.0, width=5.0, height=5.0),
            trust_label=TrustLabel.SYSTEM,
        )
    with pytest.raises(ValidationError):
        FusionConfig(enabled_channels=(FusionChannel.PIXELS,))
    with pytest.raises(ValidationError):
        FusionConfig(channel_priority=(FusionChannel.WINDOW_LIST,))
    with pytest.raises(PerceptionFusionError):
        payload = ChannelPayload.fresh(
            channel=FusionChannel.AX,
            captured_at_ms=1,
            geometry_epoch=1,
            elements=[],
        )
        PerceptionFuser().fuse(
            captured_at_ms=1,
            geometry_epoch=1,
            channels=[payload, payload],
        )
