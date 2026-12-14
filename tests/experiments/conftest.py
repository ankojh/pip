"""Fixtures for the M0·4 experiments suite."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from pip_core.store import EvidenceStore
from pip_core.testing import FakeClock


@pytest.fixture()
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture()
def store(tmp_path, clock: FakeClock) -> Iterator[EvidenceStore]:
    evidence = EvidenceStore(tmp_path / "experiments.sqlite3", clock=clock)
    try:
        yield evidence
    finally:
        evidence.close()
