"""Perception and grounding lab: channel mix, Set-of-Mark, compare, Retina debug."""

from __future__ import annotations

import hashlib

import pytest
from agent_support import make_capture, sha

from pip_core.perception.fusion import (
    ChannelElement,
    ChannelPayload,
    FusionChannel,
    FusionConfig,
)
from pip_core.perception.zoom_refine import (
    CoarseGrounding,
    FunctionCropGrounder,
    ZoomCropRequest,
    ZoomCropResult,
    ZoomTriggerReason,
)
from pip_core.schemas import Point, Region
from pip_workbenches.agent.grounding_lab import (
    FrozenCapture,
    GrounderBackend,
    GroundingLab,
    GroundingLabError,
    LabTarget,
)


def _targets() -> tuple[LabTarget, ...]:
    return (
        LabTarget(
            target_id="target-submit",
            label="Submit button",
            bounds_desktop_points=Region(x=40.0, y=30.0, width=100.0, height=40.0),
            ground_truth_point_desktop=Point(x=90.0, y=50.0),
        ),
        LabTarget(
            target_id="target-row",
            label="Second row",
            bounds_desktop_points=Region(x=140.0, y=100.0, width=60.0, height=30.0),
            ground_truth_point_desktop=Point(x=170.0, y=115.0),
        ),
    )


def test_set_of_mark_annotates_an_isolated_copy_and_maps_centers() -> None:
    capture = make_capture()
    lab = GroundingLab(capture)
    overlay = lab.set_of_mark(_targets())
    assert overlay.source_sha256 == capture.image_sha256
    assert overlay.overlay_sha256 == hashlib.sha256(overlay.png_bytes).hexdigest()
    assert overlay.overlay_sha256 != overlay.source_sha256
    assert capture.image_sha256 == hashlib.sha256(capture.image_bytes).hexdigest()
    assert len(overlay.marks) == 2
    assert overlay.marks[0].label.startswith("1:Submit")
    assert overlay.marks[0].bounds_capture_px == Region(
        x=80.0, y=60.0, width=200.0, height=80.0
    )
    assert overlay.marks[0].center_capture_px == Point(x=180.0, y=100.0)
    assert overlay.marks[0].center_desktop_pt == Point(x=90.0, y=50.0)
    assert overlay.width_px == 640
    assert overlay.height_px == 400
    assert overlay.style_version.startswith("m5.1.set-of-mark")
    # The frozen bytes are untouched: removing the annotation is not needed because
    # the overlay is a new PNG and the source was only ever read.
    assert capture.image_bytes != overlay.png_bytes


def test_set_of_mark_requires_targets_and_stays_inside_the_capture() -> None:
    capture = make_capture()
    lab = GroundingLab(capture)
    with pytest.raises(GroundingLabError):
        lab.set_of_mark(())
    outside = LabTarget(
        target_id="outside",
        label="Outside",
        bounds_desktop_points=Region(x=5_000.0, y=5_000.0, width=10.0, height=10.0),
    )
    with pytest.raises(GroundingLabError):
        lab.set_of_mark((outside,))


def test_channel_mix_fuses_pixels_with_ax_and_reports_missing_channels() -> None:
    capture = make_capture()
    lab = GroundingLab(capture)
    element = ChannelElement(
        element_id="ax-submit",
        channel=FusionChannel.AX,
        role="AXButton",
        label="Submit",
        bounds_desktop_points=Region(x=40.0, y=30.0, width=100.0, height=40.0),
    )
    payload = ChannelPayload.fresh(
        channel=FusionChannel.AX,
        captured_at_ms=capture.captured_at_ms,
        geometry_epoch=capture.geometry_epoch,
        elements=[element],
    )
    fused = lab.channel_mix(
        (payload,), config=FusionConfig(enabled_channels=(FusionChannel.AX,))
    )
    assert fused.active_channels == (FusionChannel.PIXELS, FusionChannel.AX)
    assert fused.frame_sha256 == capture.image_sha256
    assert fused.elements_for(FusionChannel.AX) == (element,)
    assert fused.pixel_only_fallback is False
    reports = {report.channel: report for report in fused.channel_reports}
    assert reports[FusionChannel.OCR].active is False
    assert reports[FusionChannel.OCR].drop_reason is not None

    pixel_only = lab.channel_mix((), config=FusionConfig.pixel_only())
    assert pixel_only.pixel_only_fallback is True
    assert pixel_only.active_channels == (FusionChannel.PIXELS,)


def test_head_to_head_comparison_is_deterministic_and_preserves_failures() -> None:
    capture = make_capture()
    ticks = iter([0.0, 0.01, 0.0, 0.02, 0.0, 0.03])
    lab = GroundingLab(capture, clock=lambda: next(ticks))

    def exact(image_bytes: bytes, transform: object, query: str) -> Point:
        assert image_bytes and query
        return Point(x=90.0, y=50.0)

    def offset(image_bytes: bytes, transform: object, query: str) -> Point:
        return Point(x=100.0, y=50.0)

    def broken(image_bytes: bytes, transform: object, query: str) -> Point:
        raise RuntimeError("invented backend failure")

    backends = (
        GrounderBackend(
            backend_id="grounder.a", label="Pixel baseline", config_hash=sha("a"), ground=exact
        ),
        GrounderBackend(
            backend_id="grounder.b", label="Pixel zoom", config_hash=sha("b"), ground=offset
        ),
        GrounderBackend(
            backend_id="grounder.c", label="Broken backend", config_hash=sha("c"), ground=broken
        ),
    )
    comparison = lab.compare(
        query="invented Submit button",
        backends=backends,
        tolerance_pt=5.0,
        ground_truth_point_desktop=Point(x=90.0, y=50.0),
    )
    assert comparison.capture_sha256 == capture.image_sha256
    assert [trial.backend_id for trial in comparison.trials] == [
        "grounder.a",
        "grounder.b",
        "grounder.c",
    ]
    assert comparison.trials[0].status == "succeeded"
    assert comparison.trials[0].error_pt == pytest.approx(0.0)
    assert comparison.trials[0].within_tolerance is True
    assert comparison.trials[1].error_pt == pytest.approx(10.0)
    assert comparison.trials[1].within_tolerance is False
    assert comparison.trials[2].status == "failed"
    assert comparison.trials[2].point_desktop_pt is None
    assert "invented backend failure" in (comparison.trials[2].failure_detail or "")
    assert comparison.winner_ids == ("grounder.a",)
    assert "same frozen bytes" in comparison.note
    descriptor = comparison.descriptor()
    assert descriptor["winner_ids"] == ["grounder.a"]
    assert descriptor["trials"][2]["status"] == "failed"

    with pytest.raises(GroundingLabError):
        lab.compare(query="", backends=backends)
    with pytest.raises(GroundingLabError):
        lab.compare(
            query="duplicate",
            backends=(backends[0], backends[0]),
        )


def test_retina_transform_debugger_reports_exact_roundtrip_and_bounds() -> None:
    capture = make_capture()
    lab = GroundingLab(capture)
    debug = lab.debug_transform(model_point_px=Point(x=120.0, y=90.0))
    assert [stage.space for stage in debug.stages] == [
        "model_px",
        "capture_px",
        "desktop_pt",
    ]
    model_stage, capture_stage, desktop_stage = debug.stages
    assert model_stage.point == Point(x=120.0, y=90.0)
    # model 480px over a 640px capture: capture = model * 4/3.
    assert capture_stage.point.x == pytest.approx(160.0)
    assert capture_stage.point.y == pytest.approx(120.0)
    # Retina 2x capture: desktop points are half the capture pixels.
    assert desktop_stage.point.x == pytest.approx(80.0)
    assert desktop_stage.point.y == pytest.approx(60.0)
    assert debug.backing_scale == 2.0
    assert debug.capture_scale_x == pytest.approx(0.5)
    assert debug.resize_scale_x == pytest.approx(0.75)
    assert debug.model_roundtrip_error_px <= 1e-6
    assert debug.desktop_roundtrip_error_pt <= 1e-6
    assert debug.exact_roundtrip is True
    assert debug.rounding_bound_pt == pytest.approx(0.5 * 0.5 / 0.75)
    descriptor = debug.descriptor()
    assert descriptor["stages"][0]["space"] == "model_px"
    assert descriptor["exact_roundtrip"] is True

    reverse = lab.debug_transform(desktop_point_pt=Point(x=80.0, y=60.0))
    assert reverse.stages[0].space == "desktop_pt"
    assert reverse.stages[1].point.x == pytest.approx(160.0)
    assert reverse.stages[2].point.x == pytest.approx(120.0)
    assert reverse.exact_roundtrip is True

    with pytest.raises(GroundingLabError):
        lab.debug_transform()
    with pytest.raises(GroundingLabError):
        lab.debug_transform(
            model_point_px=Point(x=120.0, y=90.0),
            desktop_point_pt=Point(x=1.0, y=1.0),
        )
    with pytest.raises(GroundingLabError):
        lab.debug_transform(model_point_px=Point(x=999.0, y=90.0))


def test_frozen_capture_rejects_non_png_and_mismatched_geometry() -> None:
    capture = make_capture()
    with pytest.raises(GroundingLabError):
        FrozenCapture(
            capture_id="bad",
            image_bytes=capture.image_bytes,
            transform=capture.transform,
            media_type="image/jpeg",
        )
    with pytest.raises(GroundingLabError):
        FrozenCapture(capture_id="bad", image_bytes=b"", transform=capture.transform)
    mismatched = make_capture(width=320, height=200)
    wrong = FrozenCapture(
        capture_id="mismatch",
        image_bytes=mismatched.image_bytes,
        transform=capture.transform,
    )
    with pytest.raises(GroundingLabError):
        wrong.image()


def test_zoom_refine_reuses_the_m41_grounder_on_frozen_capture_bytes() -> None:
    capture = make_capture()
    lab = GroundingLab(capture)
    coarse = CoarseGrounding(
        point_desktop=Point(x=90.0, y=50.0),
        bounds_desktop_points=Region(x=80.0, y=40.0, width=20.0, height=20.0),
        target_size_native_px=16.0,
    )
    requests: list[ZoomCropRequest] = []

    def refine(request: ZoomCropRequest) -> ZoomCropResult:
        requests.append(request)
        return ZoomCropResult(
            crop_x_px=request.coarse_point_in_crop_px.x + 3.0,
            crop_y_px=request.coarse_point_in_crop_px.y + 2.0,
            confidence=0.9,
        )

    result = lab.refine_zoom(
        coarse=coarse,
        refiner=FunctionCropGrounder(refine),
        observation_id="obs-l4-zoom",
    )
    assert result.trigger.should_refine is True
    assert result.trigger.reason is ZoomTriggerReason.SMALL_TARGET
    assert result.attempted is True
    assert result.refined is True
    assert result.roi is not None
    assert result.roi.crop_width_px >= 320
    assert result.roi.crop_height_px >= 320
    assert result.final_point_desktop != coarse.point_desktop
    assert len(requests) == 1
    assert requests[0].observation_id == "obs-l4-zoom"
    assert capture.image_sha256 == hashlib.sha256(capture.image_bytes).hexdigest()

    large = CoarseGrounding(
        point_desktop=Point(x=90.0, y=50.0),
        target_size_native_px=200.0,
    )
    skipped = lab.refine_zoom(coarse=large, refiner=FunctionCropGrounder(refine))
    assert skipped.attempted is False
    assert skipped.trigger.reason is ZoomTriggerReason.NOT_NEEDED
    assert skipped.final_point_desktop == large.point_desktop
