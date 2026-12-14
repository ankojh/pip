"""Shared fixtures for the M0·3 evidence/store suite.

Everything is synthetic: a fake monotonic clock, invented ids and payloads, and
no network, desktop or permission access. Record builders live in
:mod:`pip_core.testing.builders` so tests and downstream fixtures share one shape.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from pip_core.store import EvidenceStore, RunRecord
from pip_core.testing import FakeClock


@pytest.fixture()
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture()
def store(tmp_path, clock: FakeClock) -> Iterator[EvidenceStore]:
    evidence = EvidenceStore(tmp_path / "evidence.sqlite3", clock=clock)
    try:
        yield evidence
    finally:
        evidence.close()


@pytest.fixture()
def run(store: EvidenceStore) -> RunRecord:
    return store.start_run(
        RunRecord(
            run_id="run_test",
            goal_id="goal_1",
            goal_summary="open the sample document",
            mode="step",
        )
    )
