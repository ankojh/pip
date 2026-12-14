"""Zero-leakage firewall: ground truth, answers and split labels stay hidden."""

from __future__ import annotations

import json

from pip_core.schemas import PerceptionChannel
from pip_eval.generator import TaskGenerator
from pip_eval.splits import (
    SplitManager,
    SplitName,
    forbidden_tokens,
    runtime_leakage_audit,
    scan_bytes,
    scan_text,
)
from pip_eval.worlds import SyntheticWorld

GENERATOR = TaskGenerator()


def _observation(task):
    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    return world.observe(
        [PerceptionChannel.PIXELS, PerceptionChannel.AX, PerceptionChannel.OCR]
    )


def _json_bytes(value) -> bytes:
    payload = value.model_dump(mode="json", exclude={"frame": {"png_bytes": True}})
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def test_runtime_audit_passes_across_all_three_splits() -> None:
    manager = SplitManager()
    report = runtime_leakage_audit(manager, seed_base=1, variants_per_template=1)
    expected = sum(
        len(assignment.template_ids) for assignment in manager.manifest().assignments
    )
    assert report.tasks_scanned == expected
    assert report.passed is True
    assert report.findings == []


def test_forbidden_tokens_cover_answers_ids_and_split_labels() -> None:
    manager = SplitManager()
    task = manager.generate(
        SplitName.DEV_FAILURE_POOL,
        manager.template_ids(SplitName.DEV_FAILURE_POOL)[0],
        1,
    )
    tokens = forbidden_tokens(task, manager)
    assert task.ground_truth.answer_key in tokens
    assert task.template_id in tokens
    assert task.cluster_id in tokens
    assert task.family_id.value in tokens
    assert set(split.value for split in SplitName) <= tokens
    assert manager.frozen_identifiers() <= tokens
    for control in task.spec.controls:
        assert control.control_id in tokens
    expected_fields = {
        condition.expected_text
        for condition in task.ground_truth.conditions
        if condition.kind.value in {"field_equals", "field_non_empty"}
        and condition.expected_text
    }
    if not task.ground_truth.initially_satisfied:
        assert expected_fields <= tokens


def test_operator_observation_and_channels_are_clean() -> None:
    manager = SplitManager()
    task = manager.generate(
        SplitName.SANDBOX_VALIDATION,
        manager.template_ids(SplitName.SANDBOX_VALIDATION)[0],
        4,
    )
    observation = _observation(task)
    tokens = forbidden_tokens(task, manager)
    assert scan_bytes(_json_bytes(observation), tokens) == []
    assert scan_bytes(observation.frame.png_bytes, tokens) == []
    assert observation.ax_tree is not None
    assert scan_text(observation.ax_tree.model_dump_json(), tokens) == []
    assert observation.ocr_snapshot is not None
    assert scan_text(observation.ocr_snapshot.model_dump_json(), tokens) == []
    for artifact in observation.observation.artifact_refs:
        assert scan_text(artifact.model_dump_json(), tokens) == []
        assert artifact.storage_uri.startswith("artifact://synthetic/")
        assert "task" not in artifact.storage_uri
        assert "tmpl" not in artifact.storage_uri
        assert "cluster" not in artifact.storage_uri


def test_snapshot_handle_is_clean() -> None:
    manager = SplitManager()
    task = manager.generate(
        SplitName.DEV_FAILURE_POOL,
        manager.template_ids(SplitName.DEV_FAILURE_POOL)[0],
        2,
    )
    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    handle = world.snapshot()
    tokens = forbidden_tokens(task, manager)
    assert scan_text(handle.model_dump_json(), tokens) == []
    assert set(handle.model_dump(mode="json")) == {
        "handle_id",
        "step",
        "captured_at_ms",
    }


def test_short_expected_values_are_forbidden_and_unrendered() -> None:
    manager = SplitManager()
    task = manager.generate(
        SplitName.FROZEN_RELEASE,
        "tmpl-multi-a",
        8,
        allow_frozen=True,
    )
    expected = {
        condition.expected_text
        for condition in task.ground_truth.conditions
        if condition.expected_text and condition.kind.value == "field_equals"
    }
    assert expected
    tokens = forbidden_tokens(task, manager)
    assert expected <= tokens
    observation = _observation(task)
    text = json.dumps(
        observation.model_dump(mode="json", exclude={"frame": {"png_bytes": True}})
    )
    assert scan_text(text, expected) == []


def test_operator_input_has_goal_and_memory_but_no_hidden_ids() -> None:
    tasks = [case.task for case in GENERATOR.corpus(seed=0)]
    task = next(task for task in tasks if task.memory_fixtures)
    dumped = task.operator_input().model_dump_json()
    assert task.ground_truth.goal_text in dumped
    assert task.ground_truth.answer_key not in dumped
    for control in task.spec.controls:
        assert control.control_id not in dumped
    assert task.template_id not in dumped
    assert task.cluster_id not in dumped
    assert task.family_id.value not in dumped
    assert "frozen_release" not in dumped
    assert set(task.operator_input().model_dump()) == {
        "task_id",
        "goal_text",
        "memory_fixtures",
        "trust_label",
    }


def test_audit_scanners_detect_a_planted_leak() -> None:
    token = "ak-" + "0" * 32
    assert scan_text(f"prefix {token} suffix", {token}) == [token]
    assert scan_bytes(f"prefix {token} suffix".encode(), {token}) == [token]
    assert scan_text("nothing here", {token}) == []
    short = "Q-745"
    assert scan_text(f"answer {short} here", {short}) == [short]


def test_a_planted_answer_in_a_visible_label_would_be_caught() -> None:
    manager = SplitManager()
    task = manager.generate(
        SplitName.DEV_FAILURE_POOL,
        manager.template_ids(SplitName.DEV_FAILURE_POOL)[0],
        3,
    )
    answer_key = task.ground_truth.answer_key
    leaked_control = task.spec.controls[0].model_copy(
        update={"label": f"Leaked {answer_key}"}
    )
    leaked_spec = task.spec.model_copy(
        update={
            "controls": [leaked_control, *task.spec.controls[1:]],
        }
    )
    leaked_task = task.model_copy(update={"spec": leaked_spec})
    observation = _observation(leaked_task)
    tokens = forbidden_tokens(leaked_task, manager)
    assert answer_key in tokens
    assert scan_bytes(_json_bytes(observation), tokens) == [answer_key]
