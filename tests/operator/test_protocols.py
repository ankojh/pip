"""Shared seam records, cancellation semantics and committed golden fixtures."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from operator_support import (
    FakeClock,
    sample_approval_request,
    sample_history_entry,
    sample_proposal,
    sample_reasoning_trace,
    sample_recovery_action,
)

from pip_core.operator.protocols import (
    ApprovalDenial,
    CancellationToken,
    DecisionDiagnostics,
    DecisionResult,
    OperationCancelledError,
    OperatorProtocolError,
    RecoveryAction,
    RecoveryKind,
    StepHistoryEntry,
    approval_request_from_json,
    approval_request_to_json,
    decision_result_from_json,
    decision_result_to_json,
    recovery_action_from_json,
    recovery_action_to_json,
    step_history_entry_from_json,
    step_history_entry_to_json,
)
from pip_core.schemas import ActionType, OutcomeVerdict, TrustLabel

GOLDENS = Path(__file__).parent / "goldens"


def _load(name: str) -> dict[str, object]:
    return json.loads((GOLDENS / name).read_text())


def _sample_decision() -> DecisionResult:
    return DecisionResult(
        generation=3,
        proposal=sample_proposal(),
        reasoning_trace=sample_reasoning_trace(),
        diagnostics=DecisionDiagnostics(
            model_id="invented-model",
            model_revision="rev-1",
            latency_ms=42,
            prompt_tokens=100,
            completion_tokens=12,
            timed_out=False,
            parse_error=None,
            notes=("golden fixture",),
        ),
    )


def test_decision_result_golden_matches_committed_fixture() -> None:
    payload = decision_result_to_json(_sample_decision())
    assert payload == _load("decision_result.json")
    parsed = decision_result_from_json(payload)
    assert decision_result_to_json(parsed) == payload


def test_approval_request_golden_matches_committed_fixture() -> None:
    payload = approval_request_to_json(sample_approval_request())
    assert payload == _load("approval_request.json")
    parsed = approval_request_from_json(payload)
    assert approval_request_to_json(parsed) == payload


def test_recovery_action_golden_matches_committed_fixture() -> None:
    payload = recovery_action_to_json(sample_recovery_action())
    assert payload == _load("recovery_action.json")
    parsed = recovery_action_from_json(payload)
    assert recovery_action_to_json(parsed) == payload


def test_step_history_entry_golden_matches_committed_fixture() -> None:
    payload = step_history_entry_to_json(sample_history_entry())
    assert payload == _load("step_history_entry.json")
    parsed = step_history_entry_from_json(payload)
    assert step_history_entry_to_json(parsed) == payload


def test_golden_records_declare_seam_version_and_type() -> None:
    for name, record_type in (
        ("decision_result.json", "decision_result"),
        ("approval_request.json", "approval_request"),
        ("recovery_action.json", "recovery_action"),
        ("step_history_entry.json", "step_history_entry"),
    ):
        payload = _load(name)
        assert payload["schema_version"] == "1.0"
        assert payload["record_type"] == record_type


def test_cancel_token_is_generation_bound_and_immediate() -> None:
    clock = FakeClock(now=1_000)
    token = CancellationToken(run_id="run-1", generation=7, deadline_ms=1_200, _clock=clock)
    assert token.generation == 7
    assert token.remaining_ms() == 200
    assert not token.expired()
    token.cancel("user_pause")
    assert token.cancelled
    assert token.cancellation_reason == "user_pause"
    with pytest.raises(OperationCancelledError):
        token.ensure_active()
    clock.advance(300)
    assert token.remaining_ms() == 0
    assert token.expired()


def test_decision_result_rejects_generation_drift_and_timed_out_proposal() -> None:
    diagnostics = DecisionDiagnostics(
        model_id="invented", model_revision="v0", latency_ms=1
    )
    with pytest.raises(OperatorProtocolError):
        DecisionResult(
            generation=4,
            proposal=sample_proposal(),  # proposal generation is 3
            reasoning_trace=None,
            diagnostics=diagnostics,
        )
    with pytest.raises(OperatorProtocolError):
        DecisionResult(
            generation=3,
            proposal=sample_proposal(),
            reasoning_trace=None,
            diagnostics=DecisionDiagnostics(
                model_id="invented", model_revision="v0", latency_ms=1, timed_out=True
            ),
        )
    with pytest.raises(OperatorProtocolError):
        DecisionResult(
            generation=3,
            proposal=None,
            reasoning_trace=None,
            diagnostics=diagnostics,
        )


def test_approval_records_reject_screen_authority_and_missing_payload() -> None:
    request = sample_approval_request()
    with pytest.raises(OperatorProtocolError):
        ApprovalDenial(
            request_id=request.request_id,
            reason="fake",
            denied_at_ms=request.requested_at_ms,
            origin_trust=TrustLabel.UNTRUSTED_SCREEN,
        )
    with pytest.raises(OperatorProtocolError):
        replace(
            request,
            request_id="req-payload",
            action_type=ActionType.TYPE_TEXT,
            payload_text=None,
            payload_keys=(),
        )


def test_recovery_action_requires_typed_questions_and_crops() -> None:
    with pytest.raises(OperatorProtocolError):
        RecoveryAction(
            recovery_id="r-1",
            kind=RecoveryKind.ASK_USER,
            rationale="need a question",
        )
    with pytest.raises(OperatorProtocolError):
        RecoveryAction(
            recovery_id="r-2",
            kind=RecoveryKind.ZOOM_CROP,
            rationale="need a crop",
        )


def test_history_entry_requires_observation_hash() -> None:
    entry = sample_history_entry()
    with pytest.raises(OperatorProtocolError):
        StepHistoryEntry(
            step_id=entry.step_id,
            proposal_id=entry.proposal_id,
            action_type=entry.action_type,
            outcome_verdict=OutcomeVerdict.CONFIRMED,
            observation_id=entry.observation_id,
            observation_hash="not-a-hash",
            dispatch_id=entry.dispatch_id,
            target_hash=entry.target_hash,
            payload_hash=entry.payload_hash,
            recorded_at_ms=entry.recorded_at_ms,
            summary=entry.summary,
        )
