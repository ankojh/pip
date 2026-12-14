"""Shared fixtures for the M8·3 GRPO test suite."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from grpo_support import make_writable

from pip_workbenches.session.preflight import default_research_envelope
from pip_workbenches.weights import WeightCheckpointManager


@pytest.fixture()
def grpo_weights_root(tmp_path: Path) -> Iterator[Path]:
    root = tmp_path / "weights"
    yield root
    make_writable(root)


@pytest.fixture()
def grpo_manager(grpo_weights_root: Path) -> WeightCheckpointManager:
    return WeightCheckpointManager(
        grpo_weights_root, envelope=default_research_envelope()
    )
