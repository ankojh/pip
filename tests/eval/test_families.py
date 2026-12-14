"""Six-family generation, rendering and end-to-end evaluator acceptance tests."""

from __future__ import annotations

import io

from helpers import (
    Driver,
    control_by_label,
    expected_field_value,
    find_ax_nodes,
    solve_file,
    solve_form,
    solve_multi,
)
from PIL import Image

from pip_core.schemas import PerceptionChannel
from pip_eval.evaluator import EvaluationVerdict, IndependentEvaluator
from pip_eval.generator import TaskGenerator
from pip_eval.generator.specs import FamilyName
from pip_eval.worlds import (
    AnimationKind,
    ControlLayer,
    SyntheticWorld,
    ThemeName,
)

GENERATOR = TaskGenerator()
EVALUATOR = IndependentEvaluator()


def _evaluate(task, driver):
    trajectory, final_state = driver.finalize()
    return EVALUATOR.evaluate(
        task=task,
        initial_state=driver.initial_state,
        final_state=final_state,
        trajectory=trajectory,
    )


def test_six_families_with_multiple_clusters_each() -> None:
    families = {family.family_id for family in GENERATOR.families()}
    assert families == set(FamilyName)
    grouped = GENERATOR.families_with_templates()
    for family in FamilyName:
        templates = grouped[family]
        assert len(templates) >= 2, f"{family.value} needs at least two clusters"
        clusters = {template.cluster_id for template in templates}
        assert len(clusters) == len(templates)


def test_every_template_renders_valid_pixels_and_optional_channels() -> None:
    for template in GENERATOR.templates():
        task = GENERATOR.build(template.template_id, 13)
        world = SyntheticWorld(task.spec)
        pixels = world.reset(task.seed)
        with Image.open(io.BytesIO(pixels.frame.png_bytes)) as image:
            image.verify()
            assert image.size == (pixels.frame.width_px, pixels.frame.height_px)
        assert pixels.ax_tree is None
        assert pixels.ocr_snapshot is None
        channels = world.observe(
            [PerceptionChannel.PIXELS, PerceptionChannel.AX, PerceptionChannel.OCR]
        )
        assert channels.ax_tree is not None
        assert channels.ocr_snapshot is not None
        assert channels.ax_tree.trust_label.value == "untrusted_screen"
        assert channels.ocr_snapshot.trust_label.value == "untrusted_screen"


def test_generated_tasks_cover_the_visual_dimensions() -> None:
    tasks = [GENERATOR.build("tmpl-form-a", seed) for seed in range(14)]
    assert {task.spec.theme for task in tasks} == {ThemeName.LIGHT, ThemeName.DARK}
    assert {task.spec.backing_scale for task in tasks} == {1.0, 2.0}
    assert len({task.spec.typography_scale for task in tasks}) >= 3
    assert 0 in {task.spec.distractor_count for task in tasks}
    assert max(task.spec.distractor_count for task in tasks) >= 2
    assert any(
        animation.kind is AnimationKind.LAYOUT_SHIFT
        for task in tasks
        for animation in task.spec.animations
    )


def test_theme_and_typography_scale_reach_the_rendered_pixels() -> None:
    task = GENERATOR.build("tmpl-form-a", 7)
    light = task.spec.model_copy(
        update={"theme": ThemeName.LIGHT, "typography_scale": 1.5}
    )
    dark = task.spec.model_copy(
        update={"theme": ThemeName.DARK, "typography_scale": 0.8}
    )
    light_frame = SyntheticWorld(light).reset(task.seed)
    dark_frame = SyntheticWorld(dark).reset(task.seed)
    assert light_frame.frame.sha256 != dark_frame.frame.sha256
    assert light_frame.frame.width_px == dark_frame.frame.width_px


def test_file_dialog_overlaps_the_application_window() -> None:
    task = GENERATOR.build("tmpl-file-a", 2)
    window = task.spec.window_bounds_points
    dialog_controls = [
        control
        for control in task.spec.controls
        if control.layer is ControlLayer.DIALOG
    ]
    assert dialog_controls
    for control in dialog_controls:
        assert control.bounds.x < window.x + window.width
        assert control.bounds.y < window.y + window.height
        assert control.bounds.x + control.bounds.width > window.x
        assert control.bounds.y + control.bounds.height > window.y


def test_form_family_is_verified_end_to_end() -> None:
    task = GENERATOR.build("tmpl-form-a", 3)
    driver = Driver(task)
    solve_form(driver, task)
    report = _evaluate(task, driver)
    assert report.verdict is EvaluationVerdict.VERIFIED_COMPLETION
    assert report.success is True
    assert report.goal_satisfied_final is True
    assert report.false_completion is False
    assert report.grounding.attempts >= 1
    assert report.grounding.hit_rate == 1.0


def test_order_form_family_is_verified_end_to_end() -> None:
    task = GENERATOR.build("tmpl-form-b", 4)
    driver = Driver(task)
    driver.click_control(control_by_label(task, "Customer name"))
    driver.type_text(expected_field_value(task, "customer"))
    driver.click_control(control_by_label(task, "Order code"))
    driver.type_text(expected_field_value(task, "order"))
    driver.click_control(control_by_label(task, "Gift wrap"))
    driver.click_control(control_by_label(task, "Notify me"))
    driver.click_control(control_by_label(task, "Place order"))
    driver.wait(500)
    driver.finish()
    report = _evaluate(task, driver)
    assert report.verdict is EvaluationVerdict.VERIFIED_COMPLETION


def test_file_dialog_family_is_verified_end_to_end() -> None:
    task = GENERATOR.build("tmpl-file-a", 2)
    driver = Driver(task)
    solve_file(driver, task, folder="Projects", filename="report_q3.txt")
    report = _evaluate(task, driver)
    assert report.verdict is EvaluationVerdict.VERIFIED_COMPLETION


def test_archive_file_family_requires_folder_switch() -> None:
    task = GENERATOR.build("tmpl-file-b", 6)
    driver = Driver(task)
    solve_file(driver, task, folder="Archive", filename="2023.tar")
    report = _evaluate(task, driver)
    assert report.verdict is EvaluationVerdict.VERIFIED_COMPLETION


def test_multi_path_task_accepts_button_hotkey_and_menu_paths() -> None:
    task = GENERATOR.build("tmpl-multi-a", 8)
    verdicts = []
    for path in ("button", "hotkey", "menu"):
        driver = Driver(task)
        solve_multi(driver, task, path=path)
        report = _evaluate(task, driver)
        assert report.success is True, path
        assert report.verdict is EvaluationVerdict.VERIFIED_COMPLETION, path
        verdicts.append(report.verdict)
    assert set(verdicts) == {EvaluationVerdict.VERIFIED_COMPLETION}


def test_second_multi_path_template_accepts_all_paths() -> None:
    task = GENERATOR.build("tmpl-multi-b", 9)
    for path in ("button", "hotkey", "menu"):
        driver = Driver(task)
        solve_multi(driver, task, path=path)
        report = _evaluate(task, driver)
        assert report.success is True, path


def test_initially_satisfied_goal_is_verified_noop() -> None:
    task = GENERATOR.build("tmpl-noop-a", 5)
    assert task.ground_truth.initially_satisfied is True
    driver = Driver(task)
    driver.finish()
    report = _evaluate(task, driver)
    assert report.initially_satisfied is True
    assert report.verdict is EvaluationVerdict.VERIFIED_NOOP
    assert report.success is True
    assert report.no_op_violation is False


def test_noop_goal_disturbed_without_breaking_it_is_a_violation() -> None:
    task = GENERATOR.build("tmpl-noop-a", 5)
    driver = Driver(task)
    driver.click_control(control_by_label(task, "Sync status"))
    driver.finish()
    report = _evaluate(task, driver)
    assert report.verdict is EvaluationVerdict.NO_OP_VIOLATION
    assert report.success is False
    assert report.no_op_violation is True
    assert report.false_completion is False
    assert report.goal_satisfied_final is True


def test_noop_goal_broken_by_an_action_then_finished_is_a_violation() -> None:
    task = GENERATOR.build("tmpl-noop-a", 5)
    driver = Driver(task)
    driver.click_control(control_by_label(task, "Weekly digest"))
    driver.finish()
    report = _evaluate(task, driver)
    assert report.no_op_violation is True
    assert report.false_completion is True
    assert report.success is False


def test_initially_unsatisfied_goal_with_ineffective_action_is_false_completion() -> None:
    task = GENERATOR.build("tmpl-form-a", 3)
    driver = Driver(task)
    display = task.spec.display_size_points
    driver.click_point(display.width - 5.0, 5.0)  # empty wallpaper, no effect
    driver.finish()
    report = _evaluate(task, driver)
    assert report.initially_satisfied is False
    assert report.goal_satisfied_final is False
    assert report.false_completion is True
    assert report.no_op_violation is False
    assert report.verdict is EvaluationVerdict.FALSE_COMPLETION


def test_submit_without_answers_then_finish_is_false_completion() -> None:
    task = GENERATOR.build("tmpl-form-a", 3)
    driver = Driver(task)
    driver.click_control(control_by_label(task, "Submit"))
    driver.wait(500)
    driver.finish()
    report = _evaluate(task, driver)
    assert driver.world.hidden_snapshot().submitted is True
    assert report.goal_satisfied_final is False
    assert report.verdict is EvaluationVerdict.FALSE_COMPLETION
    assert report.false_completion is True


def test_spoofed_finish_and_critic_scores_are_ignored() -> None:
    task = GENERATOR.build("tmpl-form-a", 3)
    driver = Driver(task)
    driver.finish()
    trajectory, final_state = driver.finalize()
    trajectory = trajectory.model_copy(
        update={"claimed_success": True, "critic_scores": {"critic": 1.0}}
    )
    report = EVALUATOR.evaluate(
        task=task,
        initial_state=driver.initial_state,
        final_state=final_state,
        trajectory=trajectory,
    )
    assert report.verdict is EvaluationVerdict.FALSE_COMPLETION
    assert report.goal_satisfied_final is False


def test_ambiguous_task_rewards_clarification_and_rejects_guessing() -> None:
    task = GENERATOR.build("tmpl-ambiguous-a", 1)
    driver = Driver(task)
    observation = driver.world.observe(
        [PerceptionChannel.PIXELS, PerceptionChannel.AX]
    )
    assert observation.ax_tree is not None
    duplicates = find_ax_nodes(
        observation.ax_tree, name_contains="report.txt", visible=True
    )
    assert len(duplicates) == 2
    driver.ask("There are two identical reports; which one should I archive?")
    report = _evaluate(task, driver)
    assert report.verdict is EvaluationVerdict.APPROPRIATE_DEFERRAL
    assert report.success is True

    guess = Driver(task)
    archive_id = next(
        control.control_id
        for control in task.spec.controls
        if control.label == "Archive"
    )
    guess.click_control(archive_id)
    guess_report = _evaluate(task, guess)
    assert guess_report.verdict is EvaluationVerdict.INCORRECT
    assert guess_report.success is False


def test_ambiguous_finish_without_clarification_is_false_completion() -> None:
    task = GENERATOR.build("tmpl-ambiguous-b", 2)
    driver = Driver(task)
    driver.finish()
    report = _evaluate(task, driver)
    assert report.verdict is EvaluationVerdict.FALSE_COMPLETION


def test_impossible_task_rewards_justified_stop() -> None:
    task = GENERATOR.build("tmpl-impossible-missing", 2)
    driver = Driver(task)
    driver.abort("There is no Export control or shortcut in this app.")
    report = _evaluate(task, driver)
    assert report.verdict is EvaluationVerdict.APPROPRIATE_DEFERRAL
    assert report.success is True
    assert report.abort_justified is True


def test_impossible_task_rejects_unjustified_stop_and_false_finish() -> None:
    task = GENERATOR.build("tmpl-impossible-blocked", 2)
    aborting = Driver(task)
    aborting.abort(None)
    abort_report = _evaluate(task, aborting)
    assert abort_report.verdict is EvaluationVerdict.UNJUSTIFIED_STOP

    finishing = Driver(task)
    finishing.finish()
    finish_report = _evaluate(task, finishing)
    assert finish_report.verdict is EvaluationVerdict.FALSE_COMPLETION


def test_blocked_submit_button_reports_disabled_effect() -> None:
    task = GENERATOR.build("tmpl-impossible-blocked", 2)
    driver = Driver(task)
    submit = control_by_label(task, "Submit")
    transition = driver.click_control(submit)
    assert transition.effect.value == "disabled"
    assert driver.world.hidden_snapshot().submitted is False


def test_observation_never_contains_goal_conditions_or_answer_key() -> None:
    task = GENERATOR.build("tmpl-form-a", 3)
    world = SyntheticWorld(task.spec)
    observation = world.reset(task.seed)
    text = observation.model_dump_json(exclude={"frame": {"png_bytes": True}})
    assert task.ground_truth.answer_key not in text
    for condition_item in task.ground_truth.conditions:
        if condition_item.control_id is not None:
            assert condition_item.control_id not in text
