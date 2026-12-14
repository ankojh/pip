"""Tagged real open-weight decoder/KV test (skips when local weights absent).

This test only runs when a real local open-weight checkpoint is present at
``PIP_RESEARCH_MODEL_PATH`` with a compatible runtime. On linux-x64 without
local weights/runtime it skips with an explicit UNVERIFIED reason. The
deterministic reference-transformer suite is separate and never reported as
real open-weight evidence.
"""

from __future__ import annotations

import pytest

from pip_workbenches.session.identity import EvidenceClass
from pip_workbenches.session.probes import (
    CapabilityProbeSuite,
    CapabilityStatus,
    OpenWeightLocalBackend,
    ResearchCapability,
)

pytestmark = pytest.mark.real_model


def test_real_open_weight_decoder_and_kv_capability_probe() -> None:
    backend = OpenWeightLocalBackend()
    preflight = backend.preflight()
    if not preflight.available:
        pytest.skip(
            "UNVERIFIED — skipped on this host; no local open-weight checkpoint and "
            "compatible runtime are present, so real-model grammar/KV and "
            "draft-verify parity/resource trials cannot run. Configure "
            "PIP_RESEARCH_MODEL_PATH with an already-downloaded local checkpoint "
            "(never auto-downloaded) with torch+transformers or Apple-silicon MLX, "
            "then run: `.venv/bin/pytest tests/decoder_lab/ -m real_model -v`. "
            "Details: " + "; ".join(preflight.missing_requirements)
        )
    report = CapabilityProbeSuite().run(backend)
    assert report.identity is not None
    assert report.identity.evidence_class is EvidenceClass.REAL_OPEN_WEIGHT_LOCAL
    assert report.identity.checkpoint_hash
    raw = report.outcome(ResearchCapability.RAW_LOGITS)
    assert raw.status is CapabilityStatus.SUPPORTED, raw.reason
    constrained = report.outcome(ResearchCapability.CONSTRAINED_LOGITS)
    assert constrained.status is CapabilityStatus.SUPPORTED, constrained.reason
    kv = report.outcome(ResearchCapability.KV_FORK_EDIT)
    if kv.status is not CapabilityStatus.SUPPORTED:
        pytest.skip(
            "real open-weight model present but kv_fork_edit probe is not supported "
            f"({kv.status.value}: {kv.reason}); KV editing panel must disable with that reason"
        )
