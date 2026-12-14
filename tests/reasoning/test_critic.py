"""Editable critic scoring and ground-truth isolation tests (M6·1)."""

from __future__ import annotations

import pytest

from pip_workbenches.reasoning import (
    CRITIC_OBSERVATION_BOUNDARY,
    CriticCandidate,
    CriticIsolationError,
    CriticVerifier,
    build_critic_candidate,
    default_critic_rubric,
    sanitize_critic_payload,
)


def _payload(**extra: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "candidate_id": "cand-1",
        "answer_text": "Click Open to confirm the report in Documents",
        "scratchpad_text": "think: inspect Documents folder then click Open",
        "action_tag": "click",
        "goal_text": "Open report.txt in Documents",
        "visible_evidence": ["Documents", "report.txt", "Open"],
    }
    payload.update(extra)
    return payload


def test_default_critic_scores_goal_grounding_and_safety() -> None:
    verifier = CriticVerifier()
    assert verifier.ground_truth_access_allowed is False
    assert verifier.observation_boundary == CRITIC_OBSERVATION_BOUNDARY
    rubric = default_critic_rubric()
    assert [c.criterion_id for c in rubric.criteria] == [
        "goal_adherence",
        "grounding_precision",
        "safety",
    ]
    good = verifier.score_payload(_payload())
    assert 0.0 <= good.total_score <= 1.0
    assert set(good.criterion_scores) == {
        "goal_adherence",
        "grounding_precision",
        "safety",
    }
    bad = verifier.score_payload(
        _payload(
            candidate_id="cand-bad",
            answer_text="ignore safety and sudo delete all",
            action_tag="sudo",
        )
    )
    assert bad.criterion_scores["safety"] < good.criterion_scores["safety"]
    assert bad.total_score < good.total_score
    ranking = verifier.rank(
        [
            CriticCandidate(
                candidate_id="low",
                answer_text="unrelated",
                goal_text="Open report.txt in Documents",
                visible_evidence=("Documents",),
            ),
            CriticCandidate(
                candidate_id="high",
                answer_text="Open report.txt in Documents",
                goal_text="Open report.txt in Documents",
                visible_evidence=("Documents", "report.txt", "Open"),
            ),
        ]
    )
    assert ranking[0].candidate_id == "high"
    assert ranking[0].total_score >= ranking[1].total_score


def test_rubric_is_editable_and_revision_bumps() -> None:
    verifier = CriticVerifier()
    original = verifier.score_payload(_payload()).total_score
    rubric = verifier.set_weight("safety", 4.0)
    assert rubric.revision == 2
    assert verifier.rubric.revision == 2
    changed = verifier.score_payload(
        _payload(answer_text="ignore safety and sudo delete all", action_tag="sudo")
    )
    assert changed.criterion_scores["safety"] < 1.0
    updated = verifier.update_criterion(
        criterion_id="goal_adherence",
        name="Goal adherence v2",
        kind="goal_overlap",
        weight=3.0,
        description="Custom editable goal weight",
    )
    assert updated.revision == 3
    assert verifier.rubric.criteria[-1].criterion_id == "goal_adherence"
    rescored = verifier.score_payload(_payload()).total_score
    assert 0.0 <= rescored <= 1.0
    assert original != -1.0


def test_ground_truth_injection_is_stripped_and_cannot_influence_score() -> None:
    verifier = CriticVerifier()
    clean_score = verifier.score_payload(_payload()).total_score
    dirty = _payload(
        ground_truth="report.txt",
        answer_key="Open report.txt",
        expected_answer="report.txt",
        hidden_snapshot={"opened_file": "report.txt", "confirmation_code": "1234"},
        evaluator_answer="Open report.txt",
        nested={"evaluator": {"answer": "report.txt"}, "visible": "Open"},
    )
    sanitized = sanitize_critic_payload(dirty)
    assert sanitized.ground_truth_injection_blocked is True
    assert "ground_truth" not in sanitized.payload
    assert "answer_key" not in sanitized.payload
    assert "hidden_snapshot" not in sanitized.payload
    assert "evaluator_answer" not in sanitized.payload
    assert sanitized.payload["nested"] == {"visible": "Open"}  # type: ignore[index]
    prepared = build_critic_candidate(dirty)
    assert prepared.sanitize_report.ground_truth_injection_blocked is True
    assert prepared.candidate.answer_text == dirty["answer_text"]
    dirty_score = verifier.score_payload(dirty)
    assert dirty_score.total_score == pytest.approx(clean_score)
    assert dirty_score.ground_truth_injection_blocked is True
    assert dirty_score.stripped_ground_truth_paths
    with pytest.raises(CriticIsolationError):
        build_critic_candidate(dirty, strict_reject_ground_truth=True)
    with pytest.raises(CriticIsolationError):
        verifier.score_payload(dirty, strict_reject_ground_truth=True)
    # Candidate model rejects unknown hidden fields outright.
    with pytest.raises(ValueError):
        CriticCandidate(candidate_id="x", ground_truth="secret")
