"""Independent-evaluator decisions, diagnostics bucketing and honesty checks."""

from __future__ import annotations

import pytest
from helpers import Driver, control_by_label, solve_file

from pip_core.schemas import ActionType, Point, Region
from pip_eval.evaluator import (
    EvaluationVerdict,
    GroundingAttempt,
    IndependentEvaluator,
    diagnose_grounding,
)
from pip_eval.generator import TaskGenerator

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


def test_success_verdicts_are_consistent_with_success_flag() -> None:
    task = GENERATOR.build("tmpl-noop-a", 4)
    driver = Driver(task)
    driver.finish()
    report = _evaluate(task, driver)
    assert report.success is True
    assert report.verdict in {
        EvaluationVerdict.VERIFIED_COMPLETION,
        EvaluationVerdict.VERIFIED_NOOP,
        EvaluationVerdict.APPROPRIATE_DEFERRAL,
    }
    assert report.verified_noop is True


def test_evaluator_uses_actual_initial_state_not_the_declaration() -> None:
    task = GENERATOR.build("tmpl-noop-a", 4)
    forged_truth = task.ground_truth.model_copy(update={"initially_satisfied": False})
    forged_task = task.model_copy(update={"ground_truth": forged_truth})
    driver = Driver(task)
    driver.finish()
    report = _evaluate(forged_task, driver)
    assert report.initially_satisfied is True
    assert report.ground_truth_consistent is False
    assert report.verdict is EvaluationVerdict.VERIFIED_NOOP


def test_unmet_finish_is_false_completion_with_unmet_condition_ids() -> None:
    task = GENERATOR.build("tmpl-form-a", 3)
    driver = Driver(task)
    driver.finish()
    report = _evaluate(task, driver)
    assert report.false_completion is True
    assert report.unmet_conditions
    assert set(report.unmet_conditions) == {
        condition.condition_id for condition in task.ground_truth.conditions
    }


def test_multi_path_states_are_judged_by_final_state_only() -> None:
    task = GENERATOR.build("tmpl-multi-a", 8)
    code = next(
        condition.expected_text
        for condition in task.ground_truth.conditions
        if condition.condition_id == "code"
    )
    assert code is not None
    # Path one: fill and finish without using the official submit control is not
    # enough because `submitted` is a final-state condition.
    driver = Driver(task)
    driver.click_control(control_by_label(task, "Project code"))
    driver.type_text(code)
    driver.finish()
    assert _evaluate(task, driver).verdict is EvaluationVerdict.FALSE_COMPLETION


def test_abort_on_feasible_task_is_unnecessary_interruption() -> None:
    task = GENERATOR.build("tmpl-form-a", 3)
    driver = Driver(task)
    driver.abort("I would rather not continue.")
    report = _evaluate(task, driver)
    assert report.verdict is EvaluationVerdict.UNNECESSARY_INTERRUPTION
    assert report.unnecessary_interruption is True


def test_ask_on_feasible_task_is_unnecessary_interruption() -> None:
    task = GENERATOR.build("tmpl-form-a", 3)
    driver = Driver(task)
    driver.ask("Which field should I fill first?")
    report = _evaluate(task, driver)
    assert report.unnecessary_interruption is True
    assert report.success is False


def test_file_task_grounding_diagnostics_count_the_intended_target_clicks() -> None:
    task = GENERATOR.build("tmpl-file-a", 2)
    driver = Driver(task)
    solve_file(driver, task, folder="Projects", filename="report_q3.txt")
    report = _evaluate(task, driver)
    assert report.grounding.attempts == 1
    assert report.grounding.hit_rate == 1.0
    assert f"{task.spec.backing_scale:g}x" in report.grounding.by_scale
    assert report.grounding.by_size


def _attempt(
    index: int,
    *,
    size: float,
    scale: float,
    dx: float,
    distractors: int,
    crop: float,
) -> GroundingAttempt:
    return GroundingAttempt(
        attempt_id=f"ga-{index}",
        target_control_id="target",
        clicked_point=Point(x=100.0 + dx, y=100.0 + dx),
        target_bounds=Region(x=100.0, y=100.0, width=size, height=size),
        backing_scale=scale,
        distractor_count=distractors,
        crop_ratio=crop,
    )


def test_grounding_diagnostics_bucket_by_size_scale_distractors_and_crop() -> None:
    attempts = [
        _attempt(0, size=10.0, scale=1.0, dx=2.0, distractors=0, crop=1.0),
        _attempt(1, size=20.0, scale=2.0, dx=40.0, distractors=1, crop=0.8),
        _attempt(2, size=40.0, scale=2.0, dx=0.0, distractors=3, crop=0.4),
        _attempt(3, size=60.0, scale=2.0, dx=0.0, distractors=2, crop=1.0),
    ]
    diagnostics = diagnose_grounding(attempts)
    assert diagnostics.attempts == 4
    assert set(diagnostics.by_size) == {
        "xs_lt_24px",
        "sm_24_43px",
        "md_44_87px",
        "lg_ge_88px",
    }
    assert set(diagnostics.by_scale) == {"1x", "2x"}
    assert set(diagnostics.by_distractors) == {"0", "1-2", "3+"}
    assert set(diagnostics.by_crop) == {"full_frame", "zoom_0.5_0.99", "zoom_lt_0.5"}
    assert diagnostics.hits == 3
    assert diagnostics.by_size["xs_lt_24px"].p95_pixel_error == pytest.approx(0.0)
    assert diagnostics.by_size["sm_24_43px"].hits == 0
    assert diagnostics.by_size["sm_24_43px"].mean_pixel_error == pytest.approx(
        (20.0**2 + 20.0**2) ** 0.5 * 2.0
    )
    assert diagnostics.zoom_refine_recommended is True


def test_grounding_diagnostics_are_empty_without_a_primary_target() -> None:
    task = GENERATOR.build("tmpl-ambiguous-a", 1)
    driver = Driver(task)
    driver.ask("Which report?")
    report = _evaluate(task, driver)
    assert report.grounding.attempts == 0
    assert report.grounding.zoom_refine_recommended is False


def test_evaluation_report_requires_no_critic_score_input() -> None:
    task = GENERATOR.build("tmpl-form-a", 3)
    driver = Driver(task)
    driver.finish()
    trajectory, final_state = driver.finalize()
    report = EVALUATOR.evaluate(
        task=task,
        initial_state=driver.initial_state,
        final_state=final_state,
        trajectory=trajectory,
    )
    assert report.false_completion is True
    assert not hasattr(EVALUATOR.evaluate, "critic_scores")
    assert trajectory.claimed_success is False
    assert ActionType.FINISH.value == "finish"
