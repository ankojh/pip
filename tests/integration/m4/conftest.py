"""Session fixtures for the M4·2 Phase 1 release gate tests."""

from __future__ import annotations

import pytest

from pip_eval.suites.phase1_release import (
    Phase1ReleaseConfig,
    Phase1ReleaseReport,
    Phase1ReleaseSuite,
)


@pytest.fixture(scope="session")
def phase1_report() -> Phase1ReleaseReport:
    """Run the default synthetic Phase 1 release suite once per session."""

    return Phase1ReleaseSuite(Phase1ReleaseConfig()).run()
