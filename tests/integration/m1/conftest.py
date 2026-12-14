"""Fixtures for the M1.4 integrated prediction/grounding acceptance suite."""

from __future__ import annotations

import pytest
from m1_support import form_task, single_frame_bundle

from pip_core.models.capabilities import CapabilityProbeReport, probe_adapter_capabilities
from pip_eval.generator.specs import TaskInstance
from pip_eval.suites.m1_grounding import (
    M1GroundingConfig,
    M1GroundingReport,
    M1GroundingSuite,
)


@pytest.fixture(scope="session")
def reference_probe() -> CapabilityProbeReport:
    """Empirical probe of the deterministic CPU reference backend."""

    from pip_core.models.backends.reference import ReferenceGroundingBackend

    return probe_adapter_capabilities(ReferenceGroundingBackend())


@pytest.fixture(scope="session")
def suite_report() -> M1GroundingReport:
    """The actual synthetic run used by the integration assertions."""

    config = M1GroundingConfig(
        seeds_per_template=1,
        max_fixtures=10,
        paired_max_fixtures=4,
        bootstrap_resamples=200,
    )
    return M1GroundingSuite(config).run()


@pytest.fixture()
def sample_task() -> TaskInstance:
    return form_task(seed=1)


@pytest.fixture()
def sample_bundle(sample_task: TaskInstance):
    return single_frame_bundle(sample_task)
