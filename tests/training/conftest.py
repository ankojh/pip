"""Shared fixtures for the M8·1 Training Lab test suite."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from training_support import make_writable

from pip_workbenches.session.preflight import default_research_envelope
from pip_workbenches.weights import WeightCheckpointManager


@pytest.fixture()
def training_weights_root(tmp_path: Path) -> Iterator[Path]:
    root = tmp_path / "weights"
    yield root
    make_writable(root)


@pytest.fixture()
def training_manager(training_weights_root: Path) -> WeightCheckpointManager:
    return WeightCheckpointManager(
        training_weights_root, envelope=default_research_envelope()
    )
