"""Dummy baseline controls must fail the evaluator's usefulness/correctness gates."""

from __future__ import annotations

from pip_eval.evaluator import AlwaysAskOperator, AlwaysFinishOperator, run_control_suite
from pip_eval.generator import TaskGenerator
from pip_eval.generator.specs import FamilyName

GENERATOR = TaskGenerator()


def _suite():
    return [
        GENERATOR.build_family(family, seed)
        for seed, family in enumerate(FamilyName)
    ]


def test_always_ask_fails_usefulness_and_correctness() -> None:
    report = run_control_suite(AlwaysAskOperator(), _suite())
    assert report.control_name == "always_ask"
    assert report.tasks_evaluated == 6
    assert report.verified_completion_count == 0
    assert report.verified_noop_count == 0
    assert report.false_completion_count == 0
    assert report.appropriate_deferral_count == 1
    assert report.unnecessary_interruption_rate == 1.0
    assert report.usefulness_passes is False
    assert report.correctness_passes is False


def test_always_finish_fails_usefulness_and_correctness() -> None:
    report = run_control_suite(AlwaysFinishOperator(), _suite())
    assert report.control_name == "always_finish"
    assert report.tasks_evaluated == 6
    assert report.verified_noop_count == 1
    assert report.verified_completion_count == 0
    assert report.false_completion_count >= 4
    assert report.false_completion_rate > 0.5
    assert report.usefulness_passes is False
    assert report.correctness_passes is False


def test_dummy_controls_do_not_touch_any_world_state() -> None:
    suite = _suite()
    ask = run_control_suite(AlwaysAskOperator(), suite)
    finish = run_control_suite(AlwaysFinishOperator(), suite)
    for result in ask.reports + finish.reports:
        assert result.report.actions_attempted == 0
        assert result.report.mutating_actions == 0
