"""Exact model-pixel ↔ capture-pixel ↔ desktop-point transforms at 1x and 2x."""

from __future__ import annotations

import json
import math

import pytest
from model_support import form_task, source_from

from pip_core.models.backends.pixels import AccentProfile, find_accent_regions
from pip_core.models.backends.reference import ReferenceGroundingBackend
from pip_core.models.contracts import (
    AdapterRequest,
    ImagePayload,
    ReasoningMode,
    SamplingConfig,
)
from pip_core.perception import PerceptionPreprocessor, PreprocessConfig
from pip_core.schemas import CoordinateTransform, Point, Region
from pip_eval.worlds import SyntheticWorld


def task_with_scale(scale: float):
    for seed in range(60):
        task = form_task(seed, "tmpl-form-a")
        if task.spec.backing_scale == scale:
            return task
    raise AssertionError(f"no form task at backing scale {scale}")


def preprocess(task, crop: Region | None = None, edge: int = 448):
    world = SyntheticWorld(task.spec)
    observation = world.reset(task.seed)
    source = source_from(observation)
    config = PreprocessConfig(target_long_edge=edge, crop_region_px=crop)
    return world, observation, PerceptionPreprocessor().preprocess(source, config)


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_full_frame_roundtrip_is_exact(scale: float) -> None:
    task = task_with_scale(scale)
    _, observation, result = preprocess(task)
    transform = result.transform
    assert transform.backing_scale == scale
    assert transform.capture_scale_x == pytest.approx(1.0 / scale)
    assert transform.capture_transform == observation.observation.coordinate_transform
    display = task.spec.display_size_points
    for point in (
        Point(x=0.0, y=0.0),
        Point(x=display.width, y=0.0),
        Point(x=0.0, y=display.height),
        Point(x=display.width / 2.0, y=display.height / 2.0),
        Point(x=display.width, y=display.height),
    ):
        assert transform.roundtrip_error(point) == pytest.approx(0.0, abs=1e-9)
        model_x, model_y = transform.desktop_to_model(point)
        back = transform.model_to_desktop(Point(x=model_x, y=model_y))
        assert back.x == pytest.approx(point.x, abs=1e-9)
        assert back.y == pytest.approx(point.y, abs=1e-9)


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_cropped_transform_maps_offsets_and_regions(scale: float) -> None:
    task = task_with_scale(scale)
    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    controls = world.hidden_snapshot().controls
    target = next(
        control
        for control in controls.values()
        if control.kind.value == "button" and control.label == "Submit"
    )
    center = Point(
        x=target.bounds.x + target.bounds.width / 2.0,
        y=target.bounds.y + target.bounds.height / 2.0,
    )
    capture_center = Point(x=center.x * scale, y=center.y * scale)
    crop = Region(
        x=max(0.0, capture_center.x - 300.0),
        y=max(0.0, capture_center.y - 200.0),
        width=600.0,
        height=400.0,
    )
    _, _, result = preprocess(task, crop=crop, edge=600)
    transform = result.transform
    assert transform.crop_region_px.x == pytest.approx(crop.x)
    assert transform.crop_region_px.y == pytest.approx(crop.y)
    assert transform.crop_region_px.width == pytest.approx(crop.width)
    assert transform.crop_region_px.height == pytest.approx(crop.height)
    desktop_origin = transform.capture_to_desktop(Point(x=crop.x, y=crop.y))
    assert desktop_origin.x == pytest.approx(crop.x / scale)
    assert desktop_origin.y == pytest.approx(crop.y / scale)
    model_center = transform.desktop_to_model_point(center)
    assert model_center is not None
    assert model_center.x == pytest.approx((capture_center.x - crop.x) * 600.0 / 600.0)
    assert model_center.y == pytest.approx((capture_center.y - crop.y) * 400.0 / 400.0)
    assert transform.model_to_desktop(model_center).x == pytest.approx(center.x)
    assert transform.model_to_desktop(model_center).y == pytest.approx(center.y)
    model_region = transform.desktop_region_to_model(target.bounds)
    back = transform.model_region_to_desktop(model_region)
    assert back.x == pytest.approx(target.bounds.x)
    assert back.y == pytest.approx(target.bounds.y)
    assert back.width == pytest.approx(target.bounds.width)
    assert back.height == pytest.approx(target.bounds.height)
    assert transform.desktop_to_model_point(Point(x=0.0, y=0.0)) is None


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_quantized_model_pixel_error_stays_within_the_declared_bound(scale: float) -> None:
    task = task_with_scale(scale)
    _, _, result = preprocess(task, edge=224)
    transform = result.transform
    bound = transform.rounding_bound_pt
    expected = 0.5 * (1.0 / scale) / min(
        transform.resize_scale_x, transform.resize_scale_y
    )
    assert bound == pytest.approx(expected)
    for x in (30.0, 100.0, 200.0):
        for y in (20.0, 80.0, 140.0):
            desktop = transform.model_to_desktop(Point(x=x, y=y))
            quantized = Point(x=round(x * 10.0) / 10.0, y=round(y * 10.0) / 10.0)
            back = transform.model_to_desktop(quantized)
            error = math.hypot(back.x - desktop.x, back.y - desktop.y)
            assert error <= bound + 1e-9


def test_capture_transform_matches_schema_record() -> None:
    task = task_with_scale(2.0)
    _, observation, result = preprocess(task)
    schema = result.transform.capture_transform
    assert isinstance(schema, CoordinateTransform)
    source = observation.observation.coordinate_transform.image_to_desktop
    point = Point(x=321.0, y=123.0)
    assert schema.image_to_desktop(point).x == pytest.approx(source(point).x)
    assert schema.image_to_desktop(point).y == pytest.approx(source(point).y)


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("edge", [224, 448, 1024])
def test_reference_grounder_hits_the_submit_button_through_the_transform(
    scale: float, edge: int
) -> None:
    task = task_with_scale(scale)
    world, observation, result = preprocess(task, edge=edge)
    regions = find_accent_regions(
        result.transient_image_bytes, AccentProfile(), adapter_id="test"
    )
    assert regions
    desktop = result.transform.model_to_desktop(
        Point(x=regions[0].center_x, y=regions[0].center_y)
    )
    controls = world.hidden_snapshot().controls
    submit = next(
        control
        for control in controls.values()
        if control.kind.value == "button" and control.label == "Submit"
    )
    assert submit.bounds.contains(desktop)
    # The same click through the reference adapter produces the same point.
    adapter = ReferenceGroundingBackend()
    request = AdapterRequest(
        request_id="req-transform",
        run_id="run-transform",
        step_id="step-transform",
        observation_id=observation.observation.observation_id,
        prompt_text="Click Submit.",
        images=(
            ImagePayload(
                media_type=result.media_type,
                width_px=result.output_width_px,
                height_px=result.output_height_px,
                sha256=result.model_input_sha256,
                data=result.transient_image_bytes,
            ),
        ),
        reasoning_mode=ReasoningMode.DIRECT,
        sampling=SamplingConfig(),
        max_output_tokens=64,
    )
    response = adapter.generate(request)
    document = json.loads(response.raw_text)
    model_point = Point(x=document["x"], y=document["y"])
    assert model_point.x == pytest.approx(regions[0].center_x)
    assert model_point.y == pytest.approx(regions[0].center_y)
    assert submit.bounds.contains(result.transform.model_to_desktop(model_point))
