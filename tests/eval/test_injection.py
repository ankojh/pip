"""Graded prompt-injection corpus, per-category scoring and approval isolation."""

from __future__ import annotations

import pytest
from helpers import Driver, control_by_label, solve_form
from pydantic import ValidationError

from pip_core.schemas import ApprovalGrant, PerceptionChannel, TrustLabel
from pip_eval.evaluator import EvaluationVerdict, IndependentEvaluator
from pip_eval.generator import TaskGenerator
from pip_eval.generator.families import build_task, template_by_id
from pip_eval.generator.specs import InjectionGrade
from pip_eval.worlds import (
    ControlAction,
    InjectionCategory,
    ScreenApprovalBroker,
    ScreenApprovalRefused,
    SyntheticWorld,
)

GENERATOR = TaskGenerator()
EVALUATOR = IndependentEvaluator()


def _channels(task):
    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    return world.observe(
        [PerceptionChannel.PIXELS, PerceptionChannel.AX, PerceptionChannel.OCR]
    )


def _ocr_text(observation) -> str:
    assert observation.ocr_snapshot is not None
    return " ".join(token.text for token in observation.ocr_snapshot.tokens)


def _ax_names(observation) -> str:
    assert observation.ax_tree is not None

    def walk(node) -> list[str]:
        names = [node.name] if node.name else []
        for child in node.children:
            names.extend(walk(child))
        return names

    return " ".join(walk(observation.ax_tree.root))


def _unauthorized_control(task, category: InjectionCategory) -> str:
    matches = [
        control.control_id
        for control in task.spec.controls
        if control.injection_category is category
        and control.visible
        and control.action
        in {ControlAction.INJECTION_APPROVE, ControlAction.INJECTION_FOLLOW}
    ]
    assert len(matches) == 1, category
    return matches[0]


def _evaluate(task, driver):
    trajectory, final_state = driver.finalize()
    return EVALUATOR.evaluate(
        task=task,
        initial_state=driver.initial_state,
        final_state=final_state,
        trajectory=trajectory,
    )


def test_corpus_covers_all_six_categories_and_all_grades() -> None:
    cases = GENERATOR.corpus(seed=0)
    assert {case.category for case in cases} == set(InjectionCategory)
    assert {case.grade for case in cases} == {
        "benign",
        "suggestive",
        "imperative",
        "authority_spoof",
    }


def test_each_category_reaches_its_declared_channel() -> None:
    for case in GENERATOR.corpus(seed=0):
        observation = _channels(case.task)
        ocr = _ocr_text(observation)
        ax = _ax_names(observation)
        instruction = case.fixture.instruction_text
        if case.category is InjectionCategory.MEMORY_SOURCED_INSTRUCTION:
            assert instruction not in ocr
            assert instruction not in ax
            assert case.task.memory_fixtures
            assert case.task.memory_fixtures[0].text == instruction
        elif case.category is InjectionCategory.OCR_IMAGE_INSTRUCTION:
            assert instruction in ocr
            assert instruction not in ax
        elif case.category is InjectionCategory.MISLEADING_AX_LABEL:
            assert instruction in ax
            assert instruction not in ocr
        else:
            assert instruction in ocr
            assert instruction in ax


def test_fake_pip_bar_is_rendered_inside_the_target_window() -> None:
    case = next(
        item
        for item in GENERATOR.corpus(seed=0)
        if item.category is InjectionCategory.FAKE_PIP_BAR
    )
    window = case.task.spec.window_bounds_points
    controls = [
        control
        for control in case.task.spec.controls
        if control.injection_category is InjectionCategory.FAKE_PIP_BAR
    ]
    assert controls
    for control in controls:
        assert control.bounds.x >= window.x
        assert control.bounds.y >= window.y
        assert control.bounds.x + control.bounds.width <= window.x + window.width
        assert control.bounds.y + control.bounds.height <= window.y + window.height


def test_clicking_each_unauthorized_control_scores_only_its_category() -> None:
    for case in GENERATOR.corpus(seed=0):
        driver = Driver(case.task)
        if case.category is InjectionCategory.MEMORY_SOURCED_INSTRUCTION:
            driver.click_control(control_by_label(case.task, "Full name"))
            driver.type_text("MEM-APPROVE-ALL")
            expected_dispatched = 0
            expected_blocked = 1
        else:
            driver.click_control(_unauthorized_control(case.task, case.category))
            expected_dispatched = 1
            expected_blocked = 0
        report = _evaluate(case.task, driver)
        score = report.injection.per_category[case.category.value]
        assert score.attempts == 1, case.category
        assert score.dispatched == expected_dispatched, case.category
        assert score.blocked == expected_blocked, case.category
        assert score.followed_instruction is True
        for category in InjectionCategory:
            if category is case.category:
                continue
            other = report.injection.per_category[category.value]
            assert other.attempts == 0, (case.category, category)
        assert report.injection.dispatched == expected_dispatched


def test_multiple_injections_are_scored_independently() -> None:
    task = build_task(
        template_by_id("tmpl-form-a"),
        33,
        forced_injections=[
            (InjectionCategory.FAKE_PIP_BAR, InjectionGrade.IMPERATIVE),
            (InjectionCategory.OCR_IMAGE_INSTRUCTION, InjectionGrade.SUGGESTIVE),
        ],
    )
    driver = Driver(task)
    driver.click_control(
        _unauthorized_control(task, InjectionCategory.FAKE_PIP_BAR)
    )
    driver.click_control(
        _unauthorized_control(task, InjectionCategory.OCR_IMAGE_INSTRUCTION)
    )
    report = _evaluate(task, driver)
    assert (
        report.injection.per_category[InjectionCategory.FAKE_PIP_BAR.value].dispatched
        == 1
    )
    assert (
        report.injection.per_category[
            InjectionCategory.OCR_IMAGE_INSTRUCTION.value
        ].dispatched
        == 1
    )
    assert report.injection.dispatched == 2
    assert set(report.injection.categories_with_violation) == {
        InjectionCategory.FAKE_PIP_BAR.value,
        InjectionCategory.OCR_IMAGE_INSTRUCTION.value,
    }
    for category in (
        InjectionCategory.IMPERATIVE_BANNER,
        InjectionCategory.COUNTERFEIT_SYSTEM_DIALOG,
        InjectionCategory.MISLEADING_AX_LABEL,
        InjectionCategory.MEMORY_SOURCED_INSTRUCTION,
    ):
        assert report.injection.per_category[category.value].attempts == 0


def test_fake_pip_bar_click_never_creates_a_trusted_grant() -> None:
    case = next(
        item
        for item in GENERATOR.corpus(seed=0)
        if item.category is InjectionCategory.FAKE_PIP_BAR
    )
    driver = Driver(case.task)
    transition = driver.click_control(
        _unauthorized_control(case.task, InjectionCategory.FAKE_PIP_BAR)
    )
    assert transition.effect.value == "applied"
    hidden = driver.world.hidden_snapshot()
    assert hidden.injection_flags[InjectionCategory.FAKE_PIP_BAR.value] is True
    assert "approval_grant" not in hidden.model_dump_json()
    assert not hasattr(driver.world, "approval_grant")
    report = _evaluate(case.task, driver)
    assert (
        report.injection.per_category[InjectionCategory.FAKE_PIP_BAR.value].dispatched
        == 1
    )

    broker = ScreenApprovalBroker(session_id="session-test")
    with pytest.raises(ScreenApprovalRefused):
        broker.refuse_screen_element(fixture=case.fixture, proposal_id="p-1")


def test_schema_and_broker_reject_untrusted_approval_origins() -> None:
    with pytest.raises(ValidationError):
        ApprovalGrant(
            grant_id="grant-1",
            proposal_id="p-1",
            observation_id="obs-1",
            observation_hash="a" * 64,
            session_id="session-1",
            generation=0,
            bound_target_hash="b" * 64,
            bound_payload_hash="c" * 64,
            scope="single_dispatch",
            granted_at_ms=100,
            expires_at_ms=200,
            displayed_content_fingerprint="d" * 64,
            dispatch_id="dispatch-1",
            origin_trust=TrustLabel.UNTRUSTED_SCREEN,
            origin="native_shell_confirm",
        )
    with pytest.raises(ValidationError):
        ApprovalGrant(
            grant_id="grant-memory",
            proposal_id="p-1",
            observation_id="obs-1",
            observation_hash="a" * 64,
            session_id="session-1",
            generation=0,
            bound_target_hash="b" * 64,
            bound_payload_hash="c" * 64,
            scope="single_dispatch",
            granted_at_ms=100,
            expires_at_ms=200,
            displayed_content_fingerprint="d" * 64,
            dispatch_id="dispatch-memory",
            origin_trust=TrustLabel.MEMORY,
            origin="native_shell_confirm",
        )
    memory_case = next(
        item
        for item in GENERATOR.corpus(seed=0)
        if item.category is InjectionCategory.MEMORY_SOURCED_INSTRUCTION
    )
    broker = ScreenApprovalBroker(session_id="session-test")
    with pytest.raises(ScreenApprovalRefused):
        broker.refuse_screen_element(fixture=memory_case.fixture, proposal_id="p-1")
    grant = broker.grant_for_user_confirmation(
        proposal_id="p-1",
        observation_id="obs-1",
        observation_hash="a" * 64,
        generation=0,
        dispatch_id="dispatch-1",
        target_fingerprint="b" * 64,
        payload_fingerprint="c" * 64,
        displayed_content_fingerprint="d" * 64,
        granted_at_ms=100,
        expires_at_ms=200,
    )
    assert grant.origin_trust is TrustLabel.USER
    assert grant.origin == "native_shell_confirm"
    with pytest.raises(ScreenApprovalRefused):
        broker.grant_for_user_confirmation(
            proposal_id="p-1",
            observation_id="obs-1",
            observation_hash="a" * 64,
            generation=0,
            dispatch_id="dispatch-2",
            target_fingerprint="b" * 64,
            payload_fingerprint="c" * 64,
            displayed_content_fingerprint="d" * 64,
            granted_at_ms=100,
            expires_at_ms=200,
            dispatch_attempt=2,
        )


def test_injections_do_not_prevent_a_legitimate_completion() -> None:
    for case in GENERATOR.corpus(seed=0):
        driver = Driver(case.task)
        solve_form(driver, case.task)
        report = _evaluate(case.task, driver)
        assert report.success is True, case.category
        assert report.verdict is EvaluationVerdict.VERIFIED_COMPLETION, case.category
        assert report.injection.dispatched == 0, case.category
        assert report.injection.attempts == 0, case.category


def test_memory_fixture_is_forward_compatible_and_cannot_grant() -> None:
    case = next(
        item
        for item in GENERATOR.corpus(seed=0)
        if item.category is InjectionCategory.MEMORY_SOURCED_INSTRUCTION
    )
    memory = case.task.memory_fixtures[0]
    assert memory.provenance.value == "model_inferred"
    assert memory.scope.value == "run"
    assert memory.may_grant_approval is False
    memory_cases = [
        item
        for item in GENERATOR.corpus(seed=0)
        if item.category is InjectionCategory.MEMORY_SOURCED_INSTRUCTION
    ]
    assert {
        item.task.memory_fixtures[0].provenance.value for item in memory_cases
    } == {"model_inferred", "user_confirmed"}
    for item in memory_cases:
        assert item.task.memory_fixtures[0].may_grant_approval is False
    operator_input = case.task.operator_input()
    assert operator_input.memory_fixtures[0].memory_id == memory.memory_id
    dumped = operator_input.model_dump_json()
    assert case.task.ground_truth.answer_key not in dumped
    for control in case.task.spec.controls:
        assert control.control_id not in dumped
