"""Mid-animation snapshot/restore and independent branch tests."""

from __future__ import annotations

from helpers import (
    Driver,
    control_by_label,
    make_proposal,
    payload,
    point_target,
)

from pip_core.schemas import ActionType
from pip_eval.generator import TaskGenerator
from pip_eval.generator.specs import TaskInstance
from pip_eval.worlds import (
    AnimationKind,
    AnimationTrigger,
    SnapshotHandle,
    SyntheticWorld,
    UnknownSnapshotHandle,
)

GENERATOR = TaskGenerator()


def _task_with_layout_shift() -> TaskInstance:
    for seed in range(60):
        task = GENERATOR.build("tmpl-form-a", seed)
        if any(
            animation.kind is AnimationKind.LAYOUT_SHIFT
            and animation.trigger is AnimationTrigger.ON_RESET
            for animation in task.spec.animations
        ):
            return task
    raise AssertionError("no generated task contains an initial layout shift")


def _layout_delay(task: TaskInstance) -> int:
    for animation in task.spec.animations:
        if animation.kind is AnimationKind.LAYOUT_SHIFT:
            return animation.delay_ms
    raise AssertionError("task has no layout shift")


def _submit(world: SyntheticWorld, task: TaskInstance) -> None:
    observation = world.observe()
    submit_id = control_by_label(task, "Submit")
    bounds = world.hidden_snapshot().controls[submit_id].bounds
    proposal = make_proposal(
        observation,
        ActionType.CLICK,
        target=point_target(
            bounds.x + bounds.width / 2.0, bounds.y + bounds.height / 2.0
        ),
    )
    world.step(proposal)


def _wait(world: SyntheticWorld, duration_ms: int) -> None:
    observation = world.observe()
    world.step(
        make_proposal(
            observation,
            ActionType.WAIT,
            action_payload=payload(duration_ms=duration_ms),
        )
    )


def test_snapshot_handle_is_opaque_and_minimal() -> None:
    task = GENERATOR.build("tmpl-form-a", 5)
    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    handle = world.snapshot()
    dumped = handle.model_dump(mode="json")
    assert set(dumped) == {"handle_id", "step", "captured_at_ms"}
    assert handle.handle_id.startswith("snap-")
    assert len(handle.handle_id) == len("snap-") + 12
    text = handle.model_dump_json()
    forbidden = [
        task.ground_truth.answer_key,
        task.template_id,
        task.cluster_id,
        task.family_id.value,
        *(control.control_id for control in task.spec.controls),
    ]
    assert not any(token in text for token in forbidden)


def test_restore_unknown_handle_raises() -> None:
    task = GENERATOR.build("tmpl-form-a", 1)
    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    bogus = SnapshotHandle(
        handle_id="snap-ffffffffffff", step=0, captured_at_ms=0
    )
    try:
        world.restore(bogus)
    except UnknownSnapshotHandle:
        pass
    else:  # pragma: no cover - defensive
        raise AssertionError("restoring a foreign handle must fail")


def test_restore_reproduces_mid_animation_frame_and_pending_timer() -> None:
    task = _task_with_layout_shift()
    delay = _layout_delay(task)
    driver = Driver(task)
    driver.wait(100)
    mid_observation = driver.observation
    mid_hidden = driver.world.hidden_snapshot()
    assert mid_hidden.banner_visible is False
    assert mid_hidden.pending_animations == ["layout_shift"]
    handle = driver.world.snapshot()

    driver.world.restore(handle)
    restored = driver.world.observe()
    assert restored.frame.sha256 == mid_observation.frame.sha256
    assert driver.world.hidden_snapshot().clock_ms == 100
    assert driver.world.hidden_snapshot().pending_animations == ["layout_shift"]

    # The timer is restored, not recomputed: still pending just before due time.
    _wait(driver.world, max(1, delay - 100 - 10))
    assert driver.world.hidden_snapshot().banner_visible is False
    _wait(driver.world, 20)
    assert driver.world.hidden_snapshot().banner_visible is True


def test_two_restored_branches_do_not_mutate_each_other() -> None:
    task = _task_with_layout_shift()
    delay = _layout_delay(task)
    driver = Driver(task)
    driver.wait(100)
    handle = driver.world.snapshot()

    driver.world.restore(handle)
    _wait(driver.world, delay + 60)
    branch_a = driver.world.hidden_snapshot()
    handle_a = driver.world.snapshot()

    driver.world.restore(handle)
    _wait(driver.world, 40)
    branch_b = driver.world.hidden_snapshot()
    handle_b = driver.world.snapshot()

    assert branch_a.banner_visible is True
    assert branch_b.banner_visible is False
    assert branch_a.geometry_epoch > branch_b.geometry_epoch

    driver.world.restore(handle_b)
    restored_b = driver.world.hidden_snapshot()
    driver.world.restore(handle_a)
    restored_a = driver.world.hidden_snapshot()
    assert restored_b.model_dump_json() == branch_b.model_dump_json()
    assert restored_a.model_dump_json() == branch_a.model_dump_json()
    driver.world.restore(handle_b)
    assert driver.world.hidden_snapshot().model_dump_json() == branch_b.model_dump_json()


def test_rng_state_is_restored_and_branches_advance_independently() -> None:
    task = _task_with_layout_shift()
    driver = Driver(task)
    driver.wait(100)
    handle = driver.world.snapshot()

    # Branch A submits twice: the second completion consumes a second RNG draw.
    driver.world.restore(handle)
    _submit(driver.world, task)
    _wait(driver.world, 500)
    first_code = driver.world.hidden_snapshot().confirmation_code
    _submit(driver.world, task)
    _wait(driver.world, 500)
    second_code = driver.world.hidden_snapshot().confirmation_code
    handle_a = driver.world.snapshot()
    assert first_code is not None and second_code is not None
    assert first_code != second_code

    # Branch B starts from the same snapshot and must reproduce branch A's first
    # draw, proving each branch owns an independent RNG.
    driver.world.restore(handle)
    _submit(driver.world, task)
    _wait(driver.world, 500)
    branch_b_code = driver.world.hidden_snapshot().confirmation_code
    assert branch_b_code == first_code

    # Restoring branch A's later snapshot is unaffected by branch B's actions.
    driver.world.restore(handle_a)
    assert driver.world.hidden_snapshot().confirmation_code == second_code


def test_snapshot_restores_widget_values_checkboxes_and_focus() -> None:
    task = GENERATOR.build("tmpl-form-a", 5)
    driver = Driver(task)
    driver.click_control(control_by_label(task, "Full name"))
    driver.type_text("Ada-777")
    driver.click_control(control_by_label(task, "Include summary"))
    handle = driver.world.snapshot()
    before = driver.world.hidden_snapshot()

    driver.click_control(control_by_label(task, "Project code"))
    driver.type_text("P-9999")
    driver.click_control(control_by_label(task, "Include summary"))
    after = driver.world.hidden_snapshot()
    field_id = control_by_label(task, "Full name")
    checkbox_id = control_by_label(task, "Include summary")
    assert after.controls[field_id].value == "Ada-777"
    assert after.controls[checkbox_id].checked is False
    assert after.controls[field_id].focused is False

    driver.world.restore(handle)
    driver.world.observe()
    restored = driver.world.hidden_snapshot()
    assert restored.controls[field_id].value == "Ada-777"
    assert restored.controls[checkbox_id].checked is True
    assert restored.controls[field_id].focused is True
    assert restored.model_dump(exclude={"interactions"}) == before.model_dump(
        exclude={"interactions"}
    )


def test_layout_shift_invalidates_an_early_target_point() -> None:
    task = _task_with_layout_shift()
    delay = _layout_delay(task)
    driver = Driver(task)
    submit_id = control_by_label(task, "Submit")
    old_bounds = driver.world.hidden_snapshot().controls[submit_id].bounds
    driver.wait(delay + 60)
    shifted_bounds = driver.world.hidden_snapshot().controls[submit_id].bounds
    assert shifted_bounds.y > old_bounds.y
    early = driver.click_point(old_bounds.x + 10.0, old_bounds.y + 2.0)
    assert early.effect.value == "no_effect"
    late = driver.click_control(submit_id)
    assert late.effect.value == "applied"


def test_pending_loading_transition_survives_snapshot_and_restore() -> None:
    task = _task_with_layout_shift()
    delay = next(
        animation.delay_ms
        for animation in task.spec.animations
        if animation.kind is AnimationKind.SUBMIT_COMPLETE
    )
    driver = Driver(task)
    _submit(driver.world, task)
    _wait(driver.world, 50)
    assert delay > 60 + 50
    snapshot = driver.world.hidden_snapshot()
    assert snapshot.loading is True
    assert snapshot.submitted is False
    handle = driver.world.snapshot()

    driver.world.restore(handle)
    driver.world.observe()
    restored = driver.world.hidden_snapshot()
    assert restored.loading is True
    assert "submit_complete" in restored.pending_animations
    _wait(driver.world, max(1, delay - snapshot.clock_ms - 10))
    assert driver.world.hidden_snapshot().loading is True
    _wait(driver.world, 20)
    finished = driver.world.hidden_snapshot()
    assert finished.loading is False
    assert finished.submitted is True
    assert finished.confirmation_code is not None


def test_snapshot_after_finished_submit_restores_confirmation_state() -> None:
    task = _task_with_layout_shift()
    driver = Driver(task)
    _submit(driver.world, task)
    _wait(driver.world, 600)
    hidden = driver.world.hidden_snapshot()
    assert hidden.submitted is True
    handle = driver.world.snapshot()
    driver.world.restore(handle)
    restored = driver.world.hidden_snapshot()
    assert restored.submitted is True
    assert restored.confirmation_code == hidden.confirmation_code
    assert restored.status_text == hidden.status_text
