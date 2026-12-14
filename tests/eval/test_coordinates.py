"""Coordinate transform round-trips at 1x and 2x, including cropped captures."""

from __future__ import annotations

import pytest
from helpers import Driver, control_by_label, point_target

from pip_core.schemas import CoordinateSpace, Point, ProposalTarget, Region
from pip_eval.generator import TaskGenerator
from pip_eval.generator.specs import FamilyName
from pip_eval.worlds import SyntheticWorld
from pip_eval.worlds.geometry import desktop_to_image, roundtrip_error

GENERATOR = TaskGenerator()


def _task_with_scale(backing_scale: float):
    for seed in range(40):
        task = GENERATOR.build("tmpl-form-a", seed)
        if task.spec.backing_scale == backing_scale:
            return task
    raise AssertionError(f"no task with backing scale {backing_scale}")


@pytest.mark.parametrize("backing_scale", [1.0, 2.0])
def test_capture_transform_roundtrip_is_exact(backing_scale: float) -> None:
    task = _task_with_scale(backing_scale)
    world = SyntheticWorld(task.spec)
    observation = world.reset(task.seed)
    transform = observation.observation.coordinate_transform
    assert transform.scale_x == pytest.approx(1.0 / backing_scale)
    assert transform.scale_y == pytest.approx(1.0 / backing_scale)

    display = task.spec.display_size_points
    corners = [
        Point(x=0.0, y=0.0),
        Point(x=display.width, y=0.0),
        Point(x=0.0, y=display.height),
        Point(x=display.width, y=display.height),
        Point(x=display.width / 2.0, y=display.height / 2.0),
    ]
    for point in corners:
        image_point = desktop_to_image(point, transform)
        back = transform.image_to_desktop(image_point)
        assert back.x == pytest.approx(point.x, abs=1e-12)
        assert back.y == pytest.approx(point.y, abs=1e-12)
        assert roundtrip_error(point, transform) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("family", list(FamilyName))
@pytest.mark.parametrize("backing_scale", [1.0, 2.0])
def test_every_family_renders_scale_correct_frames(
    family: FamilyName, backing_scale: float
) -> None:
    task = None
    for seed in range(80):
        candidate = GENERATOR.build_family(family, seed)
        if candidate.spec.backing_scale == backing_scale:
            task = candidate
            break
    assert task is not None, (family, backing_scale)
    world = SyntheticWorld(task.spec)
    observation = world.reset(task.seed)
    assert observation.frame.width_px == round(
        task.spec.display_size_points.width * backing_scale
    )
    assert observation.frame.height_px == round(
        task.spec.display_size_points.height * backing_scale
    )
    transform = observation.observation.coordinate_transform
    corners = (
        (0.0, 0.0),
        (320.0, 240.0),
        (task.spec.display_size_points.width, task.spec.display_size_points.height),
    )
    for x, y in corners:
        point = Point(x=x, y=y)
        back = transform.image_to_desktop(desktop_to_image(point, transform))
        assert back.x == pytest.approx(point.x, abs=1e-12)
        assert back.y == pytest.approx(point.y, abs=1e-12)


@pytest.mark.parametrize("backing_scale", [1.0, 2.0])
def test_click_using_image_pixels_hits_the_control(backing_scale: float) -> None:
    task = _task_with_scale(backing_scale)
    driver = Driver(task)
    field_id = control_by_label(task, "Full name")
    bounds = driver.world.hidden_snapshot().controls[field_id].bounds
    transform = driver.observation.observation.coordinate_transform
    image_point = desktop_to_image(
        Point(x=bounds.x + bounds.width / 2.0, y=bounds.y + bounds.height / 2.0),
        transform,
    )
    transition = driver.click_point(
        image_point.x, image_point.y, space=CoordinateSpace.IMAGE_PIXELS
    )
    assert transition.effect.value == "applied"  # type: ignore[attr-defined]
    assert driver.world.hidden_snapshot().controls[field_id].focused


@pytest.mark.parametrize("backing_scale", [1.0, 2.0])
def test_cropped_capture_has_offset_transform_and_clicks_correctly(
    backing_scale: float,
) -> None:
    task = _task_with_scale(backing_scale)
    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    field_id = control_by_label(task, "Full name")
    bounds = world.hidden_snapshot().controls[field_id].bounds
    crop = Region(
        x=bounds.x - 20.0,
        y=bounds.y - 20.0,
        width=bounds.width + 40.0,
        height=bounds.height + 40.0,
    )
    observation = world.observe(crop=crop)
    assert observation.crop_ratio < 1.0
    transform = observation.observation.coordinate_transform
    assert transform.offset_x == pytest.approx(crop.x)
    assert transform.offset_y == pytest.approx(crop.y)
    assert observation.frame.width_px == round(crop.width * backing_scale)
    assert observation.frame.height_px == round(crop.height * backing_scale)
    assert observation.observation.crop_region.x == pytest.approx(
        crop.x * backing_scale
    )
    assert observation.observation.crop_region.y == pytest.approx(
        crop.y * backing_scale
    )
    assert observation.observation.crop_region.width == pytest.approx(
        crop.width * backing_scale
    )

    from helpers import make_proposal

    from pip_core.schemas import ActionType

    center = Point(x=bounds.x + bounds.width / 2.0, y=bounds.y + bounds.height / 2.0)
    image_point = desktop_to_image(center, transform)
    proposal = make_proposal(
        observation,
        ActionType.CLICK,
        target=point_target(
            image_point.x, image_point.y, space=CoordinateSpace.IMAGE_PIXELS
        ),
    )
    transition = world.step(proposal)
    assert transition.effect.value == "applied"
    assert world.hidden_snapshot().controls[field_id].focused


def test_region_target_uses_region_center() -> None:
    task = GENERATOR.build("tmpl-form-a", 1)
    driver = Driver(task)
    checkbox_id = control_by_label(task, "Include summary")
    bounds = driver.world.hidden_snapshot().controls[checkbox_id].bounds
    proposal_target = ProposalTarget(region=bounds)
    from helpers import make_proposal

    from pip_core.schemas import ActionType

    proposal = make_proposal(
        driver.observation, ActionType.CLICK, target=proposal_target
    )
    transition = driver.world.step(proposal)
    assert transition.effect.value == "applied"
    assert driver.world.hidden_snapshot().controls[checkbox_id].checked


def test_ax_element_reference_clicks_by_identifier() -> None:
    task = GENERATOR.build("tmpl-form-a", 2)
    driver = Driver(task, observe_ax=True)
    driver.click_ax("Full name")
    field_id = control_by_label(task, "Full name")
    assert driver.world.hidden_snapshot().controls[field_id].focused


def test_typed_text_uses_desktop_points_and_reaches_field() -> None:
    task = GENERATOR.build("tmpl-form-a", 4)
    driver = Driver(task)
    field_id = control_by_label(task, "Full name")
    bounds = driver.world.hidden_snapshot().controls[field_id].bounds
    driver.click_point(bounds.x + 5.0, bounds.y + 5.0)
    driver.type_text("Hello")
    assert driver.world.hidden_snapshot().controls[field_id].value == "Hello"
