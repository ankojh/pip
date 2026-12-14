"""Deterministic record builders shared by synthetic operator tests.

These are testing utilities, not production contracts: ids and hashes are
invented, timestamps come from :class:`FakeClock`, and every record validates
against the same Schema v1 models the runtime uses.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionType,
    DispatchIntent,
    FocusState,
    Outcome,
    OutcomeVerdict,
    Proposal,
    VerifierSignal,
    VerifierSignalType,
)
from pip_core.testing.mock import (
    MockObservation,
    MockPredictor,
    MockScenario,
    MockScenarioKind,
)


def sha(text: str) -> str:
    """Lowercase SHA-256 of ``text`` for invented fixture ids."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


HASH_A = sha("observation_a")
HASH_B = sha("target_b")
HASH_C = sha("payload_c")
EMPTY_HASH = sha("none")


@dataclass
class FakeClock:
    """A deterministic millisecond clock with explicit control in tests."""

    now: int = 1_000

    def __call__(self) -> int:
        return self.now

    def advance(self, milliseconds: int = 1) -> int:
        self.now += milliseconds
        return self.now

    def set(self, milliseconds: int) -> None:
        self.now = milliseconds


def make_observation(
    *,
    run_id: str = "run_test",
    observation_id: str = "obs_000",
    observation_hash: str = HASH_A,
    generation: int = 0,
) -> MockObservation:
    """Build a frozen synthetic observation."""

    return MockObservation(
        observation_id=observation_id,
        observation_hash=observation_hash,
        run_id=run_id,
        generation=generation,
    )


def make_proposal(
    *,
    run_id: str = "run_test",
    step_id: str = "step_000",
    observation_id: str = "obs_000",
    observation_hash: str = HASH_A,
    generation: int = 0,
) -> Proposal:
    """Build a valid click proposal through the deterministic predictor."""

    predictor = MockPredictor(
        [MockScenario(MockScenarioKind.VALID_ACTION)],
        run_id=run_id,
    )
    prediction = predictor.predict(
        make_observation(
            run_id=run_id,
            observation_id=observation_id,
            observation_hash=observation_hash,
            generation=generation,
        ),
        step_id=step_id,
        generation=generation,
    )
    assert prediction.proposal is not None
    return prediction.proposal


ABSENT_INT = {
    "absent_reason": AbsentReason.NOT_APPLICABLE.value,
    "type_hint": "int",
    "field_hint": None,
}
ABSENT_FLOAT = {
    "absent_reason": AbsentReason.NOT_APPLICABLE.value,
    "type_hint": "float",
    "field_hint": None,
}


def make_type_text_proposal(
    *,
    text: str,
    run_id: str = "run_test",
    step_id: str = "step_text",
    observation_hash: str = HASH_A,
) -> Proposal:
    """Build a valid ``type_text`` proposal, useful for redaction tests."""

    raw = {
        "schema_version": "1.0",
        "proposal_id": "prop_text_001",
        "run_id": run_id,
        "step_id": step_id,
        "observation_id": "obs_000",
        "observation_hash": observation_hash,
        "generation": 0,
        "action_type": ActionType.TYPE_TEXT.value,
        "payload": {
            "text": text,
            "keys": None,
            "duration_ms": ABSENT_INT,
            "scroll_dx": ABSENT_FLOAT,
            "scroll_dy": ABSENT_FLOAT,
        },
        "expected_visible_change": "text appears in the focused field",
        "rationale": {
            "absent_reason": AbsentReason.NOT_EXPOSED.value,
            "type_hint": "str",
            "field_hint": "rationale",
        },
    }
    return Proposal.model_validate_json(json.dumps(raw))


def make_intent(
    proposal: Proposal,
    *,
    intent_id: str = "intent_001",
    dispatch_id: str = "dispatch_001",
    session_id: str = "session_1",
    generation: int | None = None,
    target_hash: str = HASH_B,
    payload_hash: str = HASH_C,
    observation_age_ms: int = 10,
    created_at_ms: int = 1_000,
) -> DispatchIntent:
    """Build a dispatch intent bound to ``proposal``."""

    return DispatchIntent(
        intent_id=intent_id,
        dispatch_id=dispatch_id,
        session_id=session_id,
        run_id=proposal.run_id,
        step_id=proposal.step_id,
        generation=proposal.generation if generation is None else generation,
        proposal=proposal,
        observation_hash=proposal.observation_hash,
        observation_age_ms=observation_age_ms,
        geometry_epoch=0,
        scoped_window_id="window_1",
        focus_state=FocusState.FOCUSED,
        target_hash=target_hash,
        payload_hash=payload_hash,
        created_at_monotonic_ms=created_at_ms,
    )


def make_outcome(
    proposal: Proposal,
    *,
    outcome_id: str = "outcome_001",
    dispatch_id: str | None = "dispatch_001",
    verdict: OutcomeVerdict = OutcomeVerdict.CONFIRMED,
    unresolved: bool = False,
    detail: str | None = None,
    before_observation_id: str = "obs_before",
    after_observation_id: str | None = "obs_after",
) -> Outcome:
    """Build a verification outcome paired to ``proposal``."""

    signal = VerifierSignal(
        signal_id="signal_001",
        signal_type=VerifierSignalType.PIXEL_DIFF,
        verdict=verdict,
        weight=0.8,
        detail=(
            AbsentField[str](
                absent_reason=AbsentReason.NOT_EXPOSED,
                type_hint="str",
                field_hint="detail",
            )
            if detail is None
            else detail
        ),
        verifier_version="test_verifier_v1",
    )
    return Outcome(
        outcome_id=outcome_id,
        run_id=proposal.run_id,
        step_id=proposal.step_id,
        dispatch_id=(
            AbsentField[str](
                absent_reason=AbsentReason.NOT_APPLICABLE,
                type_hint="str",
                field_hint="dispatch_id",
            )
            if dispatch_id is None
            else dispatch_id
        ),
        verdict=verdict,
        verifier_evidence=[signal],
        settling_time_ms=20,
        ack_received=True,
        unresolved=unresolved,
        before_observation_id=before_observation_id,
        after_observation_id=(
            AbsentField[str](
                absent_reason=AbsentReason.NOT_EXPOSED,
                type_hint="str",
                field_hint="after_observation_id",
            )
            if after_observation_id is None
            else after_observation_id
        ),
        human_correction=AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE,
            type_hint="str",
            field_hint="human_correction",
        ),
        verifier_version="test_verifier_v1",
    )


__all__ = [
    "ABSENT_FLOAT",
    "ABSENT_INT",
    "EMPTY_HASH",
    "HASH_A",
    "HASH_B",
    "HASH_C",
    "FakeClock",
    "make_intent",
    "make_observation",
    "make_outcome",
    "make_proposal",
    "make_type_text_proposal",
    "sha",
]
