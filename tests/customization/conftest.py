"""Fixtures for the M1·3 customization catalog suite.

The default reference probe is session-scoped because it is deterministic and
expensive-ish; capability-variant probes are per-test so a downgrade in one test
can never leak into another. Nothing here touches the network or a desktop.
"""

from __future__ import annotations

import pytest
from catalog_support import (
    limited_report,
    make_frame_bundle,
    no_sampling_report,
    no_thinking_report,
    supported_report,
)

from pip_core.catalog import FrameBundle
from pip_core.models.capabilities import CapabilityProbeReport


@pytest.fixture(scope="session")
def supported_probe() -> CapabilityProbeReport:
    """Empirical probe of the default reference CPU backend."""

    return supported_report()


@pytest.fixture()
def limited_probe() -> CapabilityProbeReport:
    """Probe whose vision limit is 1024 px on the long edge."""

    return limited_report(1024)


@pytest.fixture()
def no_thinking_probe() -> CapabilityProbeReport:
    """Probe without an exposed thinking channel."""

    return no_thinking_report()


@pytest.fixture()
def no_sampling_probe() -> CapabilityProbeReport:
    """Probe with neither deterministic repeat nor exposed logprobs."""

    return no_sampling_report()


@pytest.fixture()
def single_frame_bundle() -> FrameBundle:
    """One frozen frame, the everyday M1 capture."""

    return make_frame_bundle(1)


@pytest.fixture()
def three_frame_bundle() -> FrameBundle:
    """A three-frame history bundle with distinct older frames."""

    return make_frame_bundle(3)
