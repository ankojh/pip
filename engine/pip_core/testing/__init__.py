"""Deterministic testing utilities for the Pip operator (M0·3).

Everything here is simulated: no method captures a screen, holds an input device
or calls a network. Scenario/outcome outputs are always labelled by their mock
ids and verifier version.
"""

from __future__ import annotations

from pip_core.testing.builders import (
    ABSENT_FLOAT,
    ABSENT_INT,
    EMPTY_HASH,
    HASH_A,
    HASH_B,
    HASH_C,
    FakeClock,
    make_intent,
    make_observation,
    make_outcome,
    make_proposal,
    make_type_text_proposal,
    sha,
)
from pip_core.testing.mock import (
    MockObservation,
    MockPrediction,
    MockPredictor,
    MockScenario,
    MockScenarioKind,
    build_outcome,
    dispatch_id_for,
)
from pip_core.testing.races import (
    CancellationRaceHarness,
    DeliveryReceipt,
    DeliveryStatus,
    GenerationState,
)

__all__ = [
    "ABSENT_FLOAT",
    "ABSENT_INT",
    "EMPTY_HASH",
    "HASH_A",
    "HASH_B",
    "HASH_C",
    "CancellationRaceHarness",
    "DeliveryReceipt",
    "DeliveryStatus",
    "FakeClock",
    "GenerationState",
    "MockObservation",
    "MockPrediction",
    "MockPredictor",
    "MockScenario",
    "MockScenarioKind",
    "build_outcome",
    "dispatch_id_for",
    "make_intent",
    "make_observation",
    "make_outcome",
    "make_proposal",
    "make_type_text_proposal",
    "sha",
]
