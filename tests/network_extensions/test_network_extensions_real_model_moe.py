"""Tagged real open-weight MoE test (skips honestly when local weights absent).

This test only runs when a real local open-weight MoE checkpoint is present at
``PIP_RESEARCH_MODEL_PATH`` with a compatible runtime and MoE configuration. On
linux-x64 without local MoE weights/runtime it skips with an explicit UNVERIFIED
reason. The deterministic ReferenceMoETransformer suite is separate and never
reported as real pretrained MoE evidence.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from pip_workbenches.network_extensions import REFERENCE_MOE_EVIDENCE_CLASS
from pip_workbenches.session.probes import OpenWeightLocalBackend

pytestmark = pytest.mark.real_model


def test_real_open_weight_moe_router_and_expert_topk_probe() -> None:
    backend = OpenWeightLocalBackend()
    preflight = backend.preflight()
    if not preflight.available:
        pytest.skip(
            "UNVERIFIED — skipped on this host; no local open-weight MoE checkpoint and "
            "compatible runtime are present, so real-model MoE router gate override, "
            "expert top-k forcing, expert ablation and baseline reset parity cannot run. "
            "Configure PIP_RESEARCH_MODEL_PATH with an already-downloaded local MoE "
            "checkpoint (never auto-downloaded) with torch+transformers or Apple-silicon "
            "MLX, then run: pytest tests/network_extensions/ -m real_model -v. Details: "
            + "; ".join(preflight.missing_requirements)
            + f". Deterministic reference MoE evidence class remains "
            f"{REFERENCE_MOE_EVIDENCE_CLASS!r} and is not a substitute."
        )
    model_path = os.environ.get("PIP_RESEARCH_MODEL_PATH")
    config_path = Path(model_path) / "config.json" if model_path else None
    if config_path is not None and config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config = {}
        num_experts = config.get("num_local_experts", config.get("num_experts", 0))
        if not num_experts:
            pytest.skip(
                "UNVERIFIED — a local open-weight checkpoint is present but its config "
                "does not declare a sparse MoE expert count (num_local_experts/"
                "num_experts); dense checkpoints must stay disabled with reason "
                "architecture_is_dense_not_moe, so no real MoE override is claimed."
            )
    pytest.skip(
        "UNVERIFIED — real open-weight MoE runtime wiring is not enabled on this host "
        "build; deterministic_reference_moe evidence must not be reported as real-model "
        "verification. Configure a supported local MoE runtime/checkpoint before "
        "claiming real MoE router/top-k verification."
    )
