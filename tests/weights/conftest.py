"""Shared fixtures for the M7·2 weight surgery/merging/adapter test suite."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from weights_support import make_writable, tiny_config

from pip_workbenches.compare import LessonExecution, LessonRunContext
from pip_workbenches.session.preflight import default_research_envelope
from pip_workbenches.weights import (
    WeightCheckpointManager,
    WeightSurgeon,
    build_weights_lesson,
)


@pytest.fixture()
def weights_root(tmp_path: Path) -> Iterator[Path]:
    root = tmp_path / "weights"
    yield root
    make_writable(root)


@pytest.fixture()
def manager(weights_root: Path) -> WeightCheckpointManager:
    return WeightCheckpointManager(weights_root, envelope=default_research_envelope())


@pytest.fixture()
def tiny_config_fixture():
    return tiny_config()


@pytest.fixture()
def surgeon(manager: WeightCheckpointManager) -> WeightSurgeon:
    return WeightSurgeon(manager)


@pytest.fixture(scope="session")
def weights_lesson_execution() -> LessonExecution:
    lesson = build_weights_lesson()
    return lesson.run(LessonRunContext(seeds=(0, 1), bootstrap_resamples=10))
