"""Tagged real open-weight research backend probe (skips without local weights).

This test only runs when a real local open-weight checkpoint is present at
``PIP_RESEARCH_MODEL_PATH`` with a compatible runtime (torch+transformers or
Apple-silicon MLX). On linux-x64 without local weights it skips with an explicit
UNVERIFIED reason; the deterministic reference transformer suite is separate and
is never reported as real open-weight evidence.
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


def test_real_open_weight_token_logit_activation_gradient_kv_probe() -> None:
    backend = OpenWeightLocalBackend()
    preflight = backend.preflight()
    if not preflight.available:
        pytest.skip(
            "UNVERIFIED — skipped on this host; no local open-weight checkpoint and "
            "compatible runtime are present. Set PIP_RESEARCH_MODEL_PATH to an "
            "already-downloaded local checkpoint (never auto-downloaded) with "
            "torch+transformers or Apple-silicon MLX, then run: "
            "`.venv/bin/pytest tests/research_session/ -m real_model -v`. "
            "Details: " + "; ".join(preflight.missing_requirements)
        )
    report = CapabilityProbeSuite().run(backend)
    assert report.identity is not None
    assert report.identity.evidence_class is EvidenceClass.REAL_OPEN_WEIGHT_LOCAL
    assert report.evidence_class is EvidenceClass.REAL_OPEN_WEIGHT_LOCAL
    assert report.identity.checkpoint_hash
    assert report.identity.backend_id == "open_weight_local_torch_transformers"
    for capability in (
        ResearchCapability.EXACT_TOKEN_IDS,
        ResearchCapability.RAW_LOGITS,
        ResearchCapability.CONSTRAINED_LOGITS,
        ResearchCapability.ACTIVATION_TAP,
        ResearchCapability.ACTIVATION_EDIT,
        ResearchCapability.BACKWARD_GRADIENT,
        ResearchCapability.ASSISTANT_PREFIX_CONTINUATION,
        ResearchCapability.KV_FORK_EDIT,
        ResearchCapability.BASELINE_RESET,
        ResearchCapability.CHECKPOINT_SAVE_LOAD,
    ):
        outcome = report.outcome(capability)
        assert outcome.status is CapabilityStatus.SUPPORTED, (
            f"{capability.value}: {outcome.reason}"
        )
    adapter_outcome = report.outcome(ResearchCapability.ADAPTER_LOAD_RESET)
    assert adapter_outcome.status in {
        CapabilityStatus.SUPPORTED,
        CapabilityStatus.UNSUPPORTED,
        CapabilityStatus.FAILED,
    }
    if adapter_outcome.status is not CapabilityStatus.SUPPORTED:
        assert adapter_outcome.reason
        assert not report.is_enabled(ResearchCapability.ADAPTER_LOAD_RESET)
