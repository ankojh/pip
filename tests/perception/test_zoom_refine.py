"""Unit tests for zoom-and-refine native-Retina ROI grounding (M4·1)."""

from __future__ import annotations

import io
import math

import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from pip_core.perception.transforms import ModelCoordinateTransform
from pip_core.perception.zoom_refine import (
    DEFAULT_SMALL_TARGET_THRESHOLD_NATIVE_PX,
    CoarseGrounding,
    FunctionCropGrounder,
    ZoomCropRequest,
    ZoomCropResult,
    ZoomFallbackReason,
    ZoomRefineConfig,
    ZoomRefineError,
    ZoomRefineGrounder,
    ZoomTriggerReason,
)
from pip_core.schemas import CoordinateTransform, Point, Region

CAPTURE_WIDTH = 1200
CAPTURE_HEIGHT = 800
BACKING_SCALE = 2.0
CAPTURE_TRANSFORM = CoordinateTransform(
    scale_x=0.5,
    scale_y=0.5,
    offset_x=100.0,
    offset_y=50.0,
)


def _coarse_transform(
    *, model_width: int = 300, model_height: int = 200
) -> ModelCoordinateTransform:
    return ModelCoordinateTransform.build(
        model_width_px=model_width,
        model_height_px=model_height,
        crop_region_px=Region(x=0.0, y=0.0, width=CAPTURE_WIDTH, height=CAPTURE_HEIGHT),
        capture_width_px=CAPTURE_WIDTH,
        capture_height_px=CAPTURE_HEIGHT,
        capture_transform=CAPTURE_TRANSFORM,
        backing_scale=BACKING_SCALE,
    )


def _desktop_point_to_capture(point: Point) -> Point:
    return Point(
        x=(point.x - CAPTURE_TRANSFORM.offset_x) / CAPTURE_TRANSFORM.scale_x,
        y=(point.y - CAPTURE_TRANSFORM.offset_y) / CAPTURE_TRANSFORM.scale_y,
    )


def _synthetic_frame(
    *,
    target_bounds_desktop: Region,
    background: tuple[int, int, int] = (230, 226, 214),
    accent: tuple[int, int, int] = (30, 90, 220),
) -> bytes:
    image = Image.new("RGB", (CAPTURE_WIDTH, CAPTURE_HEIGHT), background)
    draw = ImageDraw.Draw(image)
    top_left = _desktop_point_to_capture(
        Point(x=target_bounds_desktop.x, y=target_bounds_desktop.y)
    )
    bottom_right = _desktop_point_to_capture(
        Point(
            x=target_bounds_desktop.x + target_bounds_desktop.width,
            y=target_bounds_desktop.y + target_bounds_desktop.height,
        )
    )
    draw.rectangle(
        (round(top_left.x), round(top_left.y), round(bottom_right.x), round(bottom_right.y)),
        fill=accent,
    )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class AccentCropGrounder:
    """Deterministic full-resolution refiner using only the crop PNG pixels."""

    def __init__(self) -> None:
        self.requests: list[ZoomCropRequest] = []

    def ground_crop(self, request: ZoomCropRequest) -> ZoomCropResult:
        self.requests.append(request)
        with Image.open(io.BytesIO(request.image_bytes)) as decoded:
            rgb = decoded.convert("RGB")
            width, height = rgb.size
            pixels = rgb.load()
            xs: list[int] = []
            ys: list[int] = []
            for y in range(height):
                for x in range(width):
                    red, green, blue = pixels[x, y]
                    if blue >= 110 and blue - red >= 60 and blue - green >= 35:
                        xs.append(x)
                        ys.append(y)
        assert xs and ys, "the synthetic crop must contain the accent target"
        center_x = (min(xs) + max(xs) + 1) / 2.0
        center_y = (min(ys) + max(ys) + 1) / 2.0
        return ZoomCropResult(crop_x_px=center_x, crop_y_px=center_y, confidence=0.99)


class RaisingGrounder:
    def ground_crop(self, request: ZoomCropRequest) -> ZoomCropResult:
        raise RuntimeError("simulated crop grounder failure")


class FixedGrounder:
    def __init__(self, x: float, y: float) -> None:
        self._x = x
        self._y = y

    def ground_crop(self, request: ZoomCropRequest) -> ZoomCropResult:
        return ZoomCropResult(crop_x_px=self._x, crop_y_px=self._y)


def test_default_small_target_threshold_matches_m1_4_small_buckets() -> None:
    # M1·4 SizeBucket: XS < 24 px, SM 24..43 px; 44 px bounds both small buckets.
    assert DEFAULT_SMALL_TARGET_THRESHOLD_NATIVE_PX == 44.0
    config = ZoomRefineConfig()
    assert config.small_target_threshold_native_px == 44.0
    assert config.trigger_on_miss is True


def test_trigger_decision_small_target_miss_disabled_and_large_target() -> None:
    grounder = ZoomRefineGrounder()
    transform = _coarse_transform()
    small = CoarseGrounding(
        point_desktop=Point(x=200.0, y=150.0),
        bounds_desktop_points=Region(x=198.0, y=148.0, width=20.0, height=20.0),
    )
    trigger = grounder.evaluate_trigger(small, transform)
    assert trigger.should_refine is True
    assert trigger.reason is ZoomTriggerReason.SMALL_TARGET
    assert trigger.target_size_native_px == pytest.approx(40.0)

    large = CoarseGrounding(
        point_desktop=Point(x=200.0, y=150.0),
        bounds_desktop_points=Region(x=180.0, y=140.0, width=40.0, height=30.0),
    )
    no_trigger = grounder.evaluate_trigger(large, transform)
    assert no_trigger.should_refine is False
    assert no_trigger.reason is ZoomTriggerReason.NOT_NEEDED
    assert no_trigger.target_size_native_px == pytest.approx(60.0)

    missed = CoarseGrounding(
        point_desktop=Point(x=200.0, y=150.0),
        bounds_desktop_points=Region(x=180.0, y=140.0, width=40.0, height=30.0),
        missed=True,
    )
    miss_trigger = grounder.evaluate_trigger(missed, transform)
    assert miss_trigger.should_refine is True
    assert miss_trigger.reason is ZoomTriggerReason.GROUNDING_MISS

    explicit_size = CoarseGrounding(
        point_desktop=Point(x=200.0, y=150.0),
        target_size_native_px=20.0,
    )
    explicit_trigger = grounder.evaluate_trigger(explicit_size, transform)
    assert explicit_trigger.reason is ZoomTriggerReason.SMALL_TARGET

    disabled = ZoomRefineGrounder(ZoomRefineConfig(enabled=False))
    disabled_trigger = disabled.evaluate_trigger(small, transform)
    assert disabled_trigger.should_refine is False
    assert disabled_trigger.reason is ZoomTriggerReason.DISABLED

    no_miss = ZoomRefineGrounder(ZoomRefineConfig(trigger_on_miss=False))
    assert no_miss.evaluate_trigger(missed, transform).reason is ZoomTriggerReason.NOT_NEEDED


def test_no_refine_for_large_non_missed_target() -> None:
    frame = _synthetic_frame(
        target_bounds_desktop=Region(x=300.0, y=220.0, width=80.0, height=40.0)
    )
    coarse = CoarseGrounding(
        point_desktop=Point(x=340.0, y=240.0),
        bounds_desktop_points=Region(x=300.0, y=220.0, width=80.0, height=40.0),
    )

    def fail_if_called(request: ZoomCropRequest) -> ZoomCropResult:
        raise AssertionError("large non-missed target must not invoke crop refiner")

    result = ZoomRefineGrounder().refine(
        image_bytes=frame,
        transform=_coarse_transform(),
        coarse=coarse,
        refiner=FunctionCropGrounder(fail_if_called),
        observation_id="obs-large",
    )
    assert result.attempted is False
    assert result.refined is False
    assert result.trigger.reason is ZoomTriggerReason.NOT_NEEDED
    assert result.final_point_desktop == coarse.point_desktop
    assert result.coordinate_delta.distance_pt == 0.0
    assert result.roi is None
    assert result.refined_transform is None
    assert result.stage_timings.total_ms == 0.0


def test_small_target_retina_roi_roundtrip_and_precision_lift() -> None:
    target = Region(x=300.0, y=220.0, width=6.0, height=6.0)
    frame = _synthetic_frame(target_bounds_desktop=target)
    coarse_transform = _coarse_transform()
    # Coarse candidate misses the small target (outside x 300..306, y 220..226).
    coarse = CoarseGrounding(
        point_desktop=Point(x=295.0, y=215.0),
        bounds_desktop_points=target,
    )
    assert not target.contains(coarse.point_desktop)
    refiner = AccentCropGrounder()
    clock_values = iter([1.0, 1.012, 1.027, 1.031])
    grounder = ZoomRefineGrounder(clock=lambda: next(clock_values))
    result = grounder.refine(
        image_bytes=frame,
        transform=coarse_transform,
        coarse=coarse,
        refiner=refiner,
        observation_id="obs-small",
    )
    assert result.attempted is True
    assert result.refined is True
    assert result.trigger.reason is ZoomTriggerReason.SMALL_TARGET
    # 6 pt at 2x backing scale = 12 native pixels (XS bucket).
    assert result.trigger.target_size_native_px == pytest.approx(12.0)
    assert result.roi is not None
    assert result.refined_transform is not None
    assert result.refined_point_crop_px is not None
    assert result.refined_point_desktop is not None

    # Native crop is 1:1 with crop pixels, smaller than the full frame, and not
    # downsampled or upscaled.
    roi = result.roi
    assert roi.crop_width_px == round(roi.crop_region_capture_px.width)
    assert roi.crop_height_px == round(roi.crop_region_capture_px.height)
    assert roi.crop_width_px * roi.crop_height_px < CAPTURE_WIDTH * CAPTURE_HEIGHT
    assert result.refined_transform.model_width_px == roi.crop_width_px
    assert result.refined_transform.model_height_px == roi.crop_height_px
    assert result.refined_transform.resize_scale_x == 1.0
    assert result.refined_transform.resize_scale_y == 1.0
    assert result.refined_transform.crop_region_px == roi.crop_region_capture_px
    assert result.refined_transform.capture_transform == CAPTURE_TRANSFORM
    assert result.refined_transform.backing_scale == BACKING_SCALE
    assert len(refiner.requests) == 1
    request = refiner.requests[0]
    with Image.open(io.BytesIO(request.image_bytes)) as crop_image:
        assert crop_image.size == (roi.crop_width_px, roi.crop_height_px)
    # The refiner received the exact native crop pixels from the source frame.
    with Image.open(io.BytesIO(frame)) as full_image:
        full_rgb = full_image.convert("RGB")
        left = round(roi.crop_region_capture_px.x)
        top = round(roi.crop_region_capture_px.y)
        expected_crop = full_rgb.crop(
            (left, top, left + roi.crop_width_px, top + roi.crop_height_px)
        )
    with Image.open(io.BytesIO(request.image_bytes)) as actual_crop:
        assert actual_crop.convert("RGB").tobytes() == expected_crop.tobytes()
    assert request.transform == result.refined_transform
    assert request.capture_transform == CAPTURE_TRANSFORM
    assert request.coarse_point_desktop == coarse.point_desktop

    # Refined point lands on the target centre and fixes the coarse miss.
    assert target.contains(result.final_point_desktop)
    assert result.final_point_desktop.x == pytest.approx(303.0, abs=0.5)
    assert result.final_point_desktop.y == pytest.approx(223.0, abs=0.5)
    expected_dx = result.final_point_desktop.x - coarse.point_desktop.x
    expected_dy = result.final_point_desktop.y - coarse.point_desktop.y
    assert result.coordinate_delta.dx_pt == pytest.approx(expected_dx)
    assert result.coordinate_delta.dy_pt == pytest.approx(expected_dy)
    assert result.coordinate_delta.distance_pt == pytest.approx(
        math.hypot(expected_dx, expected_dy)
    )

    # Exact coordinate round-trip: mapping the refined crop point through the
    # refined transform equals mapping the same capture pixel through the coarse
    # transform with zero extra drift.
    crop_point = result.refined_point_crop_px
    capture_x = roi.crop_region_capture_px.x + crop_point.x
    capture_y = roi.crop_region_capture_px.y + crop_point.y
    expected_desktop = CAPTURE_TRANSFORM.image_to_desktop(
        Point(x=capture_x, y=capture_y)
    )
    refined_desktop = result.refined_transform.model_to_desktop(crop_point)
    assert refined_desktop.x == pytest.approx(expected_desktop.x, abs=1e-9)
    assert refined_desktop.y == pytest.approx(expected_desktop.y, abs=1e-9)
    # Coarse model transform (25% scale) maps the same capture pixel to the same desktop point.
    coarse_model_point = coarse_transform.capture_to_model(
        Point(x=capture_x, y=capture_y)
    )
    coarse_desktop = coarse_transform.model_to_desktop(
        Point(x=coarse_model_point[0], y=coarse_model_point[1])
    )
    assert abs(coarse_desktop.x - refined_desktop.x) < 1e-9
    assert abs(coarse_desktop.y - refined_desktop.y) < 1e-9
    assert result.stage_timings.crop_ms == pytest.approx(12.0)
    assert result.stage_timings.refine_ms == pytest.approx(15.0)
    assert result.stage_timings.map_ms == pytest.approx(4.0)
    assert result.stage_timings.total_ms == pytest.approx(31.0)


def test_refined_transform_has_zero_drift_across_roi_points() -> None:
    target = Region(x=300.0, y=220.0, width=6.0, height=6.0)
    frame = _synthetic_frame(target_bounds_desktop=target)
    result = ZoomRefineGrounder().refine(
        image_bytes=frame,
        transform=_coarse_transform(),
        coarse=CoarseGrounding(
            point_desktop=Point(x=303.0, y=223.0),
            bounds_desktop_points=target,
        ),
        refiner=FixedGrounder(150.25, 175.5),
        observation_id="obs-grid",
    )
    assert result.refined is True
    assert result.refined_transform is not None
    assert result.roi is not None
    roi = result.roi
    for x in (0.0, 1.0, 50.5, float(roi.crop_width_px)):
        for y in (0.0, 2.25, 75.75, float(roi.crop_height_px)):
            model_point = Point(x=x, y=y)
            capture_point = Point(
                x=roi.crop_region_capture_px.x + x,
                y=roi.crop_region_capture_px.y + y,
            )
            expected = CAPTURE_TRANSFORM.image_to_desktop(capture_point)
            actual = result.refined_transform.model_to_desktop(model_point)
            assert abs(actual.x - expected.x) < 1e-9
            assert abs(actual.y - expected.y) < 1e-9


def test_grounding_miss_triggers_refine_even_for_large_target() -> None:
    target = Region(x=300.0, y=200.0, width=80.0, height=100.0)
    frame = _synthetic_frame(target_bounds_desktop=target)
    result = ZoomRefineGrounder().refine(
        image_bytes=frame,
        transform=_coarse_transform(),
        coarse=CoarseGrounding(
            point_desktop=Point(x=250.0, y=250.0),
            bounds_desktop_points=target,
            missed=True,
        ),
        refiner=AccentCropGrounder(),
        observation_id="obs-miss",
    )
    assert result.trigger.reason is ZoomTriggerReason.GROUNDING_MISS
    assert result.refined is True
    assert target.contains(result.final_point_desktop)
    assert result.final_point_desktop.x == pytest.approx(340.0, abs=0.5)
    assert result.final_point_desktop.y == pytest.approx(250.0, abs=0.5)


def test_roi_clamps_to_frame_edges() -> None:
    target = Region(x=100.0, y=50.0, width=4.0, height=4.0)
    frame = _synthetic_frame(target_bounds_desktop=target)
    result = ZoomRefineGrounder().refine(
        image_bytes=frame,
        transform=_coarse_transform(),
        coarse=CoarseGrounding(
            point_desktop=Point(x=101.0, y=51.0),
            bounds_desktop_points=target,
        ),
        refiner=FixedGrounder(10.0, 10.0),
        observation_id="obs-edge",
    )
    assert result.roi is not None
    region = result.roi.crop_region_capture_px
    assert region.x == 0.0
    assert region.y == 0.0
    assert region.x + region.width <= CAPTURE_WIDTH
    assert region.y + region.height <= CAPTURE_HEIGHT


def test_refiner_failure_and_malformed_points_fall_back_to_coarse() -> None:
    target = Region(x=300.0, y=220.0, width=6.0, height=6.0)
    frame = _synthetic_frame(target_bounds_desktop=target)
    coarse = CoarseGrounding(
        point_desktop=Point(x=295.0, y=215.0),
        bounds_desktop_points=target,
    )
    transform = _coarse_transform()

    times = iter([0.0, 0.010, 0.020, 0.025])
    failed = ZoomRefineGrounder(clock=lambda: next(times)).refine(
        image_bytes=frame,
        transform=transform,
        coarse=coarse,
        refiner=RaisingGrounder(),
    )
    assert failed.attempted is True
    assert failed.refined is False
    assert failed.fallback_reason is ZoomFallbackReason.REFINER_ERROR
    assert failed.fallback_detail is not None
    assert "simulated crop grounder failure" in failed.fallback_detail
    assert failed.final_point_desktop == coarse.point_desktop
    assert failed.coordinate_delta.distance_pt == 0.0
    assert failed.roi is not None
    assert failed.refined_transform is not None
    assert failed.stage_timings.total_ms == pytest.approx(25.0)

    outside = ZoomRefineGrounder().refine(
        image_bytes=frame,
        transform=transform,
        coarse=coarse,
        refiner=FixedGrounder(9999.0, 10.0),
    )
    assert outside.refined is False
    assert outside.fallback_reason is ZoomFallbackReason.POINT_OUTSIDE_CROP
    assert outside.final_point_desktop == coarse.point_desktop

    nan_point = ZoomRefineGrounder().refine(
        image_bytes=frame,
        transform=transform,
        coarse=coarse,
        refiner=FixedGrounder(float("nan"), 10.0),
    )
    assert nan_point.refined is False
    assert nan_point.fallback_reason is ZoomFallbackReason.MALFORMED_OUTPUT


def test_invalid_frame_and_config_fail_closed() -> None:
    with pytest.raises(ValidationError):
        ZoomRefineConfig(min_roi_native_px=500, max_roi_native_px=300)
    transform = _coarse_transform()
    coarse = CoarseGrounding(
        point_desktop=Point(x=200.0, y=150.0),
        target_size_native_px=10.0,
    )
    with pytest.raises(ZoomRefineError):
        ZoomRefineGrounder().refine(
            image_bytes=b"not an image",
            transform=transform,
            coarse=coarse,
            refiner=FixedGrounder(10.0, 10.0),
        )
    wrong_size_frame = io.BytesIO()
    Image.new("RGB", (640, 480), (10, 10, 10)).save(wrong_size_frame, format="PNG")
    with pytest.raises(ZoomRefineError, match="dimensions"):
        ZoomRefineGrounder().refine(
            image_bytes=wrong_size_frame.getvalue(),
            transform=transform,
            coarse=coarse,
            refiner=FixedGrounder(10.0, 10.0),
        )
