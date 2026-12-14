"""Context-block ablation lesson: baseline, no-op, control, transfer, export."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from agent_support import (
    lesson_block_ids,
    make_evidence_store,
    make_lesson_case,
)

from pip_eval.experiments.spec import ArmRole
from pip_workbenches.agent.lesson import (
    AblationAxis,
    ContextBlockAblationLesson,
    LessonDeclaration,
    LessonDesignError,
    LessonResult,
    default_ablation_predictor,
)


def _declaration(*, intervention: str, control: str) -> LessonDeclaration:
    return LessonDeclaration.declare(
        lesson_id="lesson-context-ablation",
        title="Context-block ablation lesson",
        prediction=(
            "Dropping the invented SUBMIT observation block flips the predicted action "
            "from click to wait; a matched no-op and a same-size unrelated control keep "
            "the click."
        ),
        hypothesis=(
            "an inclusion-sensitive predictor depends on the targeted compressible block"
        ),
        primary_metric="predicted_action_change",
        minimum_meaningful_effect=1.0,
        axes=(
            AblationAxis(
                axis_id="context_zone",
                label="Context zone",
                values=("included", "dropped"),
            ),
            AblationAxis(
                axis_id="arm",
                label="Arm",
                values=("baseline", "no_op", "matched_control", "intervention"),
            ),
        ),
        intervention_block_id=intervention,
        control_block_id=control,
        transfer_case_id="case-fresh",
        control_size_tolerance_fraction=0.5,
    )


def _run(tmp_path: Path | None = None) -> LessonResult:
    primary = make_lesson_case(case_id="case-primary")
    transfer = make_lesson_case(
        case_id="case-fresh",
        run_id="run-lesson-fresh",
        first_text="fresh invented dialog with a SUBMIT button",
        second_text="fresh quantity field showing 2",
    )
    intervention, control = lesson_block_ids(primary)
    declaration = _declaration(intervention=intervention, control=control)
    store = None if tmp_path is None else make_evidence_store(tmp_path)
    lesson = ContextBlockAblationLesson(
        declaration=declaration,
        case=primary,
        transfer_case=transfer,
        store=store,
    )
    return lesson.run()


def test_declared_lesson_runs_every_arm_on_identical_frozen_inputs() -> None:
    result = _run()
    assert result.declaration_intact is True
    assert result.reset_reproduced_baseline is True
    assert result.baseline.role is ArmRole.BASELINE
    assert result.no_op.role is ArmRole.NO_OP_CONTROL
    assert result.control.role is ArmRole.MATCHED_CONTROL
    assert result.intervention.role is ArmRole.VARIANT
    assert {arm.frozen_input_sha256 for arm in result.arms} == {result.case_sha256}
    assert result.baseline.dropped_block_ids == ()
    assert result.no_op.dropped_block_ids == ()
    assert result.control.dropped_block_ids == (
        result.declaration.control_block_id,
    )
    assert result.intervention.dropped_block_ids == (
        result.declaration.intervention_block_id,
    )
    assert result.baseline.prediction.action == "click"
    assert result.no_op.prediction.action == "click"
    assert result.no_op.prediction_changed is False
    assert result.control.prediction.action == "click"
    assert result.control.prediction_changed is False
    assert result.intervention.prediction.action == "wait"
    assert result.intervention.prediction_changed is True
    assert result.transfer.baseline_action == "click"
    assert result.transfer.intervention_action == "wait"
    assert result.transfer.inclusion_pattern_matched is True
    assert result.transfer.prediction_effect_replicated is True
    assert result.conclusion.prediction_held is True
    assert result.conclusion.evidence_class == "synthetic_automated"
    assert result.conclusion.authoritative_verdict == "not_assessed"
    assert "baseline click -> intervention wait" in result.conclusion.observed_effect


def test_inclusion_diffs_are_exact_and_only_touch_the_dropped_block() -> None:
    result = _run()
    intervention_diffs = result.intervention.changed_inclusions
    assert [diff.block_id for diff in intervention_diffs] == [
        result.declaration.intervention_block_id
    ]
    diff = intervention_diffs[0]
    assert diff.source_type == "screen_observation"
    assert diff.included_before is True
    assert diff.included_after is False
    assert diff.locked is False
    assert diff.token_count > 0
    control_diffs = result.control.changed_inclusions
    assert [item.block_id for item in control_diffs] == [
        result.declaration.control_block_id
    ]
    assert result.no_op.changed_inclusions == ()
    assert result.baseline.changed_inclusions == ()
    assert all(
        not diff.locked
        for arm in result.arms
        for diff in arm.changed_inclusions
    )
    assert result.intervention.prediction.inclusion_hash != (
        result.baseline.prediction.inclusion_hash
    )
    assert result.control.prediction.inclusion_hash != (
        result.baseline.prediction.inclusion_hash
    )


def test_export_is_redacted_json_safe_and_m5_4_ready() -> None:
    result = _run()
    export = result.export()
    encoded = json.dumps(export, sort_keys=True)
    assert "invented toolbar with a SUBMIT button" not in encoded
    assert "invented quantity field showing 1" not in encoded
    assert export["readiness"] == "m5.4_lesson_consumable"
    assert export["declaration_hash"] == result.declaration.declaration_hash
    assert export["declaration_intact"] is True
    assert export["conclusion"]["prediction_held"] is True
    assert export["conclusion"]["evidence_class"] == "synthetic_automated"
    assert export["transfer"]["prediction_effect_replicated"] is True
    assert export["reset"]["reproduced_baseline"] is True
    assert export["redactions"]
    assert [arm["role"] for arm in export["arms"]] == [
        "baseline",
        "no_op_control",
        "matched_control",
        "variant",
    ]
    assert all(arm["inclusion_diffs"] is not None for arm in export["arms"])


def test_lesson_records_a_redacted_event_in_the_evidence_store(tmp_path: Path) -> None:
    result = _run(tmp_path)
    store_path = tmp_path / "evidence.sqlite3"
    assert store_path.is_file()
    from pip_core.schemas import EventType
    from pip_core.store import EvidenceStore

    with EvidenceStore(store_path) as store:
        events = store.events("lesson-lesson-context-ablation")
    assert [event.event_type for event in events] == [
        EventType.RUN_STARTED,
        EventType.CONFIG_APPLIED,
    ]
    payload = events[-1].payload
    assert payload["lesson_id"] == "lesson-context-ablation"
    assert payload["declaration_intact"] is True
    assert payload["conclusion"]["prediction_held"] is True
    assert payload["redactions"]
    assert result.declaration.declaration_hash == payload["declaration_hash"]


def test_tampered_or_ill_designed_lessons_fail_closed() -> None:
    primary = make_lesson_case(case_id="case-primary")
    transfer = make_lesson_case(case_id="case-fresh", run_id="run-lesson-fresh")
    intervention, control = lesson_block_ids(primary)
    declaration = _declaration(intervention=intervention, control=control)
    with pytest.raises(LessonDesignError):
        replace(declaration, prediction="a different post-hoc prediction")

    locked = primary.context.pinned_blocks[0].block_id
    locked_declaration = _declaration(intervention=locked, control=control)
    with pytest.raises(LessonDesignError):
        ContextBlockAblationLesson(
            declaration=locked_declaration,
            case=primary,
            transfer_case=transfer,
        )

    long_case = make_lesson_case(
        case_id="case-long",
        second_text="invented quantity field " + "filler " * 200,
    )
    long_intervention, long_control = lesson_block_ids(long_case)
    unmatched = _declaration(intervention=long_intervention, control=long_control)
    with pytest.raises(LessonDesignError):
        ContextBlockAblationLesson(
            declaration=unmatched,
            case=long_case,
            transfer_case=transfer,
        )


def test_default_predictor_is_deterministic_and_does_not_read_hidden_state() -> None:
    case = make_lesson_case(case_id="case-primary")
    included = tuple(
        block.block_id for block in case.context.included_blocks
    )
    first = default_ablation_predictor(case, included)
    second = default_ablation_predictor(case, included)
    assert first == second
    assert first.action == "click"
    assert first.inclusion_hash == second.inclusion_hash
    dropped = tuple(
        block_id
        for block_id in included
        if block_id != lesson_block_ids(case)[0]
    )
    flipped = default_ablation_predictor(case, dropped)
    assert flipped.action == "wait"
    assert flipped.inclusion_hash != first.inclusion_hash
    assert flipped.focus_label == "no actionable control visible"
