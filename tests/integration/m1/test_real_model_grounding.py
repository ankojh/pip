"""Tagged real-model M1.4 grounding integration test.

This test only runs on an Apple Silicon macOS host with an already-downloaded
local open-weight VLM and its MLX-VLM or PyTorch-MPS runtime. On linux-x64 it
skips with an explicit UNVERIFIED reason: the synthetic reference CPU suite is
not real-model evidence.
"""

from __future__ import annotations

import pytest

from pip_eval.suites.m1_grounding import (
    M1AcceptanceStatus,
    M1EvidenceClass,
    M1GroundingConfig,
    M1GroundingSuite,
    M1RunMode,
    RealModelGateStatus,
    discover_real_model_adapter,
)

pytestmark = pytest.mark.real_model


def test_real_local_vlm_grounding_suite() -> None:
    adapter, missing = discover_real_model_adapter("auto")
    if adapter is None:
        pytest.skip(
            "UNVERIFIED — skipped on this host; no Apple Silicon MLX-VLM/MPS "
            "runtime or local VLM weights are present. On macOS run: "
            "`.venv/bin/pytest -m real_model -v "
            "tests/integration/m1/test_real_model_grounding.py`. Details: "
            + " | ".join(missing)
        )
    config = M1GroundingConfig(
        mode=M1RunMode.REAL_MODEL,
        seeds_per_template=1,
        max_fixtures=6,
        paired_max_fixtures=4,
        max_parse_retries=1,
        timeout_ms=120_000,
        run_paired_experiment=False,
        bootstrap_resamples=200,
    )
    report = M1GroundingSuite(config).run(adapter=adapter)
    assert report.mode is M1RunMode.REAL_MODEL
    assert report.evidence_class is M1EvidenceClass.REAL_MODEL_APPLE_SILICON
    assert report.identity is not None
    assert report.identity.backend_kind.value in {"mlx_vlm", "pytorch_mps"}
    assert report.gate.real_model_gate_status is RealModelGateStatus.PASSED
    assert report.gate.real_model_missing_requirements == []
    assert report.gate.m1_acceptance_status is not M1AcceptanceStatus.PASSED
    assert report.attempted > 0
    assert report.attempted_hit_rate >= 0.0
    assert report.attempted_hit_rate <= 1.0
    assert report.timing.cold.samples + report.timing.warm_goal_to_first_proposal.samples > 0
    assert report.paired_result is None
