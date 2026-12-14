"""Deterministic mock predictor for synthetic operator tests.

Scenarios cover the failure modes M0·3 must exercise without a live desktop:
valid actions, out-of-bounds proposals, stale observations, a crash between
``DispatchIntent`` and ``Outcome``, unknown outcomes and delayed responses. The
predictor is a pure function of its scenario list and the supplied observation;
it never holds an output device and never touches the desktop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionType,
    Outcome,
    OutcomeVerdict,
    Proposal,
    Region,
    VerifierSignal,
    VerifierSignalType,
)


class MockScenarioKind(StrEnum):
    """Programmable predictor behaviour for one step."""

    VALID_ACTION = "valid_action"
    OUT_OF_BOUNDS = "out_of_bounds"
    STALE_OBSERVATION = "stale_observation"
    CRASH_MID_STEP = "crash_mid_step"
    UNKNOWN_OUTCOME = "unknown_outcome"
    DELAYED_RESPONSE = "delayed_response"
    FINISH = "finish"
    ABORT = "abort"


@dataclass(frozen=True)
class MockObservation:
    """Frozen synthetic observation handed to the predictor."""

    observation_id: str
    observation_hash: str
    display_id: str = "display_main"
    display_bounds: Region = field(
        default_factory=lambda: Region(x=0.0, y=0.0, width=1920.0, height=1080.0)
    )
    generation: int = 0
    run_id: str = "run_mock"


@dataclass(frozen=True)
class MockScenario:
    """One deterministic predicted behaviour."""

    kind: MockScenarioKind
    x: float = 100.0
    y: float = 100.0
    delay_ms: int = 0
    stale_observation_hash: str | None = None
    generation: int | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind is MockScenarioKind.STALE_OBSERVATION and (
            self.stale_observation_hash is None
        ):
            raise ValueError(
                "a stale_observation scenario needs the stale observation hash"
            )
        if self.delay_ms < 0:
            raise ValueError("delay_ms must be non-negative")


@dataclass(frozen=True)
class MockPrediction:
    """One prediction result, including the raw invalid shape when applicable."""

    scenario_index: int
    kind: MockScenarioKind
    generation: int
    proposal: Proposal | None
    raw_proposal: dict[str, Any] | None
    validation_error: str | None
    stale: bool
    delayed_ms: int
    crash_after_intent: bool
    expected_outcome: OutcomeVerdict | None
    note: str


class MockPredictor:
    """A cursor over a deterministic scenario list."""

    def __init__(
        self,
        scenarios: list[MockScenario] | tuple[MockScenario, ...],
        *,
        run_id: str = "run_mock",
    ) -> None:
        self._scenarios = tuple(scenarios)
        self._run_id = run_id
        self._index = 0

    @property
    def scenarios(self) -> tuple[MockScenario, ...]:
        """Programmed scenarios in order."""

        return self._scenarios

    @property
    def consumed(self) -> int:
        """How many scenarios have been predicted."""

        return self._index

    @property
    def exhausted(self) -> bool:
        """True when every programmed scenario was consumed."""

        return self._index >= len(self._scenarios)

    def reset(self) -> None:
        """Rewind to the first scenario."""

        self._index = 0

    def predict(
        self,
        observation: MockObservation,
        *,
        step_id: str | None = None,
        generation: int | None = None,
    ) -> MockPrediction:
        """Return the next programmed prediction for ``observation``."""

        if self._index >= len(self._scenarios):
            raise IndexError("mock predictor exhausted its scenario list")
        index = self._index
        self._index += 1
        scenario = self._scenarios[index]
        effective_generation = (
            scenario.generation
            if scenario.generation is not None
            else (observation.generation if generation is None else generation)
        )
        step = step_id or f"step_{index:03d}"
        stale = scenario.kind is MockScenarioKind.STALE_OBSERVATION
        observation_hash = (
            scenario.stale_observation_hash
            if stale and scenario.stale_observation_hash is not None
            else observation.observation_hash
        )
        raw = self._raw_proposal(
            scenario=scenario,
            observation=observation,
            step_id=step,
            generation=effective_generation,
            observation_hash=observation_hash,
            index=index,
        )
        proposal: Proposal | None = None
        validation_error: str | None = None
        try:
            proposal = Proposal.model_validate_json(
                json.dumps(raw, sort_keys=True, separators=(",", ":"))
            )
        except ValidationError as exc:
            validation_error = str(exc)
        expected = _expected_outcome(scenario.kind)
        return MockPrediction(
            scenario_index=index,
            kind=scenario.kind,
            generation=effective_generation,
            proposal=proposal,
            raw_proposal=raw,
            validation_error=validation_error,
            stale=stale,
            delayed_ms=scenario.delay_ms,
            crash_after_intent=scenario.kind is MockScenarioKind.CRASH_MID_STEP,
            expected_outcome=expected,
            note=scenario.note,
        )

    def _raw_proposal(
        self,
        *,
        scenario: MockScenario,
        observation: MockObservation,
        step_id: str,
        generation: int,
        observation_hash: str,
        index: int,
    ) -> dict[str, Any]:
        action = _action_for(scenario)
        raw: dict[str, Any] = {
            "schema_version": "1.0",
            "proposal_id": f"prop_mock_{index:03d}",
            "run_id": self._run_id,
            "step_id": step_id,
            "observation_id": observation.observation_id,
            "observation_hash": observation_hash,
            "generation": generation,
            "action_type": action.value,
            "expected_visible_change": "the synthetic world changes visibly",
            "rationale": {
                "absent_reason": AbsentReason.NOT_EXPOSED.value,
                "type_hint": "str",
                "field_hint": "rationale",
            },
        }
        if action not in {ActionType.WAIT, ActionType.FINISH, ActionType.ABORT}:
            x, y = scenario.x, scenario.y
            if scenario.kind is MockScenarioKind.OUT_OF_BOUNDS:
                x = observation.display_bounds.x + observation.display_bounds.width + 500.0
                y = observation.display_bounds.y + observation.display_bounds.height + 500.0
            raw["target"] = {
                "coordinates": {
                    "display_id": observation.display_id,
                    "space": "desktop_points",
                    "point": {"x": x, "y": y},
                    "display_bounds": observation.display_bounds.model_dump(mode="json"),
                }
            }
        if action is ActionType.TYPE_TEXT:
            raw["payload"] = {
                "text": "mock text",
                "keys": None,
                "duration_ms": {
                    "absent_reason": AbsentReason.NOT_APPLICABLE.value,
                    "type_hint": "int",
                    "field_hint": None,
                },
                "scroll_dx": {
                    "absent_reason": AbsentReason.NOT_APPLICABLE.value,
                    "type_hint": "float",
                    "field_hint": None,
                },
                "scroll_dy": {
                    "absent_reason": AbsentReason.NOT_APPLICABLE.value,
                    "type_hint": "float",
                    "field_hint": None,
                },
            }
        return raw


def build_outcome(
    prediction: MockPrediction,
    *,
    before_observation_id: str = "obs_before",
    after_observation_id: str | None = "obs_after",
    verdict: OutcomeVerdict | None = None,
    ack_received: bool = True,
) -> Outcome:
    """Build a deterministic Outcome for a valid prediction."""

    proposal = prediction.proposal
    if proposal is None:
        raise ValueError("cannot build an outcome for an invalid proposal")
    effective = verdict or prediction.expected_outcome or OutcomeVerdict.CONFIRMED
    if not ack_received:
        effective = OutcomeVerdict.UNKNOWN
    unresolved = effective is OutcomeVerdict.UNKNOWN
    signal = VerifierSignal(
        signal_id=f"sig_{prediction.scenario_index:03d}",
        signal_type=VerifierSignalType.PIXEL_DIFF,
        verdict=effective,
        weight=0.75,
        detail=AbsentField[str](
            absent_reason=AbsentReason.NOT_EXPOSED, type_hint="str", field_hint="detail"
        ),
        verifier_version="mock_verifier_v1",
    )
    return Outcome(
        schema_version="1.0",
        outcome_id=f"out_mock_{prediction.scenario_index:03d}",
        run_id=proposal.run_id,
        step_id=proposal.step_id,
        dispatch_id=f"disp_mock_{prediction.scenario_index:03d}",
        verdict=effective,
        verifier_evidence=[signal],
        settling_time_ms=25,
        ack_received=ack_received,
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
        verifier_version="mock_verifier_v1",
    )


def dispatch_id_for(prediction: MockPrediction) -> str:
    """Conventional dispatch id used by the mock runner tests."""

    return f"disp_mock_{prediction.scenario_index:03d}"


def _expected_outcome(kind: MockScenarioKind) -> OutcomeVerdict | None:
    if kind is MockScenarioKind.UNKNOWN_OUTCOME:
        return OutcomeVerdict.UNKNOWN
    if kind is MockScenarioKind.STALE_OBSERVATION:
        return OutcomeVerdict.CONTRADICTED
    if kind in {
        MockScenarioKind.VALID_ACTION,
        MockScenarioKind.DELAYED_RESPONSE,
        MockScenarioKind.CRASH_MID_STEP,
        MockScenarioKind.FINISH,
        MockScenarioKind.ABORT,
    }:
        return OutcomeVerdict.CONFIRMED
    return None


def _action_for(scenario: MockScenario) -> ActionType:
    if scenario.kind is MockScenarioKind.FINISH:
        return ActionType.FINISH
    if scenario.kind is MockScenarioKind.ABORT:
        return ActionType.ABORT
    return ActionType.CLICK


__all__ = [
    "MockObservation",
    "MockPrediction",
    "MockPredictor",
    "MockScenario",
    "MockScenarioKind",
    "build_outcome",
    "dispatch_id_for",
]
