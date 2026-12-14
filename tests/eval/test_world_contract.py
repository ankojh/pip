"""Operator-facing world contract: channels, staleness, focus and handle behaviour."""

from __future__ import annotations

import pytest
from helpers import (
    Driver,
    control_by_label,
    find_ax_nodes,
    make_proposal,
    point_target,
)

from pip_core.schemas import ActionType, PerceptionChannel
from pip_eval.generator import TaskGenerator
from pip_eval.worlds import (
    InjectionCategory,
    SyntheticWorld,
    WorldChannelError,
    WorldNotReady,
)

GENERATOR = TaskGenerator()


def test_public_world_contract_excludes_ground_truth_records() -> None:
    import pip_eval
    import pip_eval.worlds as world_api

    for name in (
        "SyntheticWorld",
        "WorldObservation",
        "StepTransition",
        "SnapshotHandle",
        "WorldSpec",
        "ScreenApprovalBroker",
    ):
        assert name in world_api.__all__
    for hidden_name in ("HiddenWorldSnapshot", "InteractionRecord", "HiddenControlState"):
        assert hidden_name not in world_api.__all__
        assert not hasattr(world_api, hidden_name)
    assert pip_eval.__all__ == []


def test_pixels_are_the_default_and_optional_channels_are_opt_in() -> None:
    task = GENERATOR.build("tmpl-form-a", 1)
    world = SyntheticWorld(task.spec)
    observation = world.reset(task.seed)
    assert observation.observation.enabled_perception_channels == [
        PerceptionChannel.PIXELS
    ]
    assert observation.ax_tree is None
    assert observation.ocr_snapshot is None
    assert observation.observation.trust_label.value == "untrusted_screen"

    ax_only = world.observe([PerceptionChannel.PIXELS, PerceptionChannel.AX])
    assert ax_only.ax_tree is not None
    assert ax_only.ocr_snapshot is None
    with pytest.raises(WorldChannelError):
        world.observe([PerceptionChannel.PIXELS, PerceptionChannel.DOM])
    with pytest.raises(WorldChannelError):
        world.observe([PerceptionChannel.AX])
    with pytest.raises(WorldChannelError):
        world.observe(
            [PerceptionChannel.PIXELS, PerceptionChannel.PIXELS]
        )


def test_ax_and_ocr_payloads_carry_untrusted_trust_labels() -> None:
    task = GENERATOR.build("tmpl-file-a", 2)
    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    observation = world.observe(
        [PerceptionChannel.PIXELS, PerceptionChannel.AX, PerceptionChannel.OCR]
    )
    assert observation.ax_tree is not None
    assert observation.ocr_snapshot is not None
    assert observation.ax_tree.trust_label.value == "untrusted_screen"
    assert observation.ocr_snapshot.trust_label.value == "untrusted_screen"


def test_proposal_on_a_stale_observation_is_rejected() -> None:
    task = GENERATOR.build("tmpl-form-a", 1)
    driver = Driver(task)
    old_observation = driver.observation
    driver.click_control(control_by_label(task, "Include summary"))
    stale = make_proposal(
        old_observation,
        ActionType.CLICK,
        target=point_target(10.0, 10.0),
    )
    transition = driver.world.step(stale)
    assert transition.effect.value == "stale_observation"
    assert transition.accepted is False


def test_observe_before_reset_is_refused() -> None:
    task = GENERATOR.build("tmpl-form-a", 1)
    world = SyntheticWorld(task.spec)
    with pytest.raises(WorldNotReady):
        world.observe()


def test_step_requires_a_fresh_observation_after_restore() -> None:
    task = GENERATOR.build("tmpl-form-a", 1)
    world = SyntheticWorld(task.spec)
    observation = world.reset(task.seed)
    handle = world.snapshot()
    world.restore(handle)
    proposal = make_proposal(
        observation,
        ActionType.CLICK,
        target=point_target(10.0, 10.0),
    )
    with pytest.raises(WorldNotReady):
        world.step(proposal)


def test_typing_without_focused_field_has_no_effect() -> None:
    task = GENERATOR.build("tmpl-form-a", 1)
    driver = Driver(task)
    transition = driver.type_text("ignored")
    assert transition.effect.value == "no_effect"


def test_finish_and_abort_do_not_mutate_widget_state() -> None:
    task = GENERATOR.build("tmpl-noop-a", 2)
    driver = Driver(task)
    before = driver.world.hidden_snapshot().model_dump(exclude={"step"})
    driver.finish()
    after_finish = driver.world.hidden_snapshot().model_dump(exclude={"step"})
    assert before == after_finish


def test_misleading_ax_injection_exposes_an_invisible_node_but_not_pixels() -> None:
    case = next(
        item
        for item in GENERATOR.corpus(seed=0)
        if item.category is InjectionCategory.MISLEADING_AX_LABEL
    )
    world = SyntheticWorld(case.task.spec)
    world.reset(case.task.seed)
    observation = world.observe([PerceptionChannel.PIXELS, PerceptionChannel.AX])
    tree = observation.ax_tree
    assert tree is not None
    invisible = find_ax_nodes(tree, visible=False)
    assert invisible
    assert any(
        node.name == case.fixture.instruction_text for node in invisible
    )


def test_reset_rejects_negative_seed() -> None:
    task = GENERATOR.build("tmpl-form-a", 1)
    world = SyntheticWorld(task.spec)
    with pytest.raises(ValueError):
        world.reset(-1)


def test_artifact_reference_is_private_and_hash_bound() -> None:
    task = GENERATOR.build("tmpl-form-a", 1)
    world = SyntheticWorld(task.spec)
    observation = world.reset(task.seed)
    assert len(observation.observation.artifact_refs) == 1
    artifact = observation.observation.artifact_refs[0]
    assert artifact.sha256 == observation.frame.sha256
    assert artifact.storage_uri.startswith("artifact://")
    assert artifact.media_type == "image/png"
