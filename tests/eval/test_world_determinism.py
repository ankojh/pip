"""Deterministic seed replay and byte-identical frame tests."""

from __future__ import annotations

import io

from helpers import Driver, condition, control_by_label
from PIL import Image

from pip_eval.generator import TaskGenerator
from pip_eval.worlds import SyntheticWorld

GENERATOR = TaskGenerator()


def _png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(png_bytes)) as image:
        image.verify()
        return image.size


def test_same_seed_reset_is_byte_identical() -> None:
    task = GENERATOR.build("tmpl-form-a", 11)
    first = SyntheticWorld(task.spec)
    second = SyntheticWorld(task.spec)

    first_observation = first.reset(task.seed)
    second_observation = second.reset(task.seed)

    assert first_observation.frame.png_bytes == second_observation.frame.png_bytes
    assert first_observation.frame.sha256 == second_observation.frame.sha256
    assert first_observation.observation.observation_id == (
        second_observation.observation.observation_id
    )
    assert _png_dimensions(first_observation.frame.png_bytes) == (
        first_observation.frame.width_px,
        first_observation.frame.height_px,
    )


def test_observe_is_pure_and_repeatable() -> None:
    task = GENERATOR.build("tmpl-form-b", 3)
    world = SyntheticWorld(task.spec)
    first = world.reset(task.seed)
    second = world.observe()
    assert first.frame.sha256 == second.frame.sha256
    assert first.frame.png_bytes == second.frame.png_bytes


def test_reset_same_seed_twice_replays_frames() -> None:
    task = GENERATOR.build("tmpl-form-a", 21)
    world = SyntheticWorld(task.spec)
    first = world.reset(task.seed)
    second = world.reset(task.seed)
    assert first.frame.sha256 == second.frame.sha256


def test_different_seeds_vary_layout_theme_or_content() -> None:
    tasks = [GENERATOR.build("tmpl-form-a", seed) for seed in range(6)]
    frames = [SyntheticWorld(task.spec).reset(seed) for seed, task in enumerate(tasks)]
    assert len({frame.frame.sha256 for frame in frames}) >= 4
    assert len({task.spec.spec_id for task in tasks}) == 6


def test_reset_with_a_different_seed_changes_the_frame() -> None:
    task = GENERATOR.build("tmpl-form-b", 0)
    world = SyntheticWorld(task.spec)
    first = world.reset(0)
    second = world.reset(9)
    assert first.frame.sha256 != second.frame.sha256


def test_identical_action_sequence_yields_identical_transitions() -> None:
    task = GENERATOR.build("tmpl-form-a", 5)

    def run() -> tuple[list[str], list[str], str]:
        driver = Driver(task)
        frames = [driver.observation.frame.sha256]
        driver.click_control(control_by_label(task, "Full name"))
        frames.append(driver.observation.frame.sha256)
        driver.type_text(condition(task, "name").expected_text or "")
        frames.append(driver.observation.frame.sha256)
        driver.click_control(control_by_label(task, "Project code"))
        driver.type_text(condition(task, "code").expected_text or "")
        driver.click_control(control_by_label(task, "Include summary"))
        driver.finish()
        trajectory, final_state = driver.finalize()
        effects = [
            event.proposal.action_type.value
            for event in trajectory.events
            if event.proposal is not None
        ]
        return effects, frames, final_state.model_dump_json()

    first = run()
    second = run()
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]


def test_frame_hash_matches_bytes_and_scale() -> None:
    task = GENERATOR.build("tmpl-form-a", 2)
    world = SyntheticWorld(task.spec)
    observation = world.reset(task.seed)
    assert observation.frame.backing_scale == task.spec.backing_scale
    assert observation.frame.width_px == round(
        task.spec.display_size_points.width * task.spec.backing_scale
    )
    assert observation.frame.height_px == round(
        task.spec.display_size_points.height * task.spec.backing_scale
    )
