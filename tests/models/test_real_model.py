"""Tagged real-model integration smoke tests.

These tests only ever run against an already-downloaded local checkpoint on an
Apple silicon Mac. On linux-x64 (or any host without weights/runtime) they skip
with an explicit reason: they are *unverified on Linux* and must never be reported
as evidence from this host. No test downloads weights, grants permissions, or calls
a remote provider.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from model_support import form_observation, goal_for, source_from

from pip_core.models.backends.mlx_vlm import MLXVLMBackend, MLXVLMConfig
from pip_core.models.backends.torch_mps import PyTorchMPSBackend, PyTorchMPSConfig
from pip_core.models.capabilities import ProbeStatus, probe_adapter_capabilities
from pip_core.models.errors import MissingWeightsError, UnsupportedBackendError
from pip_core.models.prediction import PredictionConfig, PredictionPipeline
from pip_core.models.prompts import DIRECT_TEMPLATE
from pip_core.perception import PreprocessConfig
from pip_core.schemas import CoordinateSpace
from pip_core.store.depth import RecordingDepth

pytestmark = pytest.mark.real_model


def skip_if_unavailable(error: UnsupportedBackendError | MissingWeightsError) -> None:
    pytest.skip(
        "real local VLM unavailable on this host (the Apple-silicon real-model path "
        "remains unverified here): "
        f"{error.code}: {error.message[:300]}"
    )


def run_smoke(adapter, *, label: str) -> None:
    report = probe_adapter_capabilities(adapter, probed_at_ms=0)
    assert report.status is ProbeStatus.PROBED
    assert report.capabilities.supports_vision is True
    if not report.capabilities.exposed_thinking_tokens:
        template = DIRECT_TEMPLATE
    else:
        from pip_core.models.prompts import NATIVE_THINKING_TEMPLATE

        template = NATIVE_THINKING_TEMPLATE
    pipeline = PredictionPipeline(
        adapter,
        template,
        PreprocessConfig(
            target_long_edge=448,
            recording_depth=RecordingDepth.INSPECT,
        ),
        PredictionConfig(
            max_parse_retries=1,
            timeout_ms=120_000,
            max_output_tokens=256,
            require_grammar=report.capabilities.structured_output_grammar,
        ),
        capability_report=report,
    )
    task, _, observation = form_observation(seed=1)
    goal = goal_for("Click the Submit button in the project intake form.")
    result = pipeline.predict(source_from(observation), goal)
    assert result.proposal.action_type.value in {
        "click",
        "double_click",
        "right_click",
        "move",
        "finish",
        "abort",
    }
    if result.proposal.target is not None and result.proposal.target.coordinates:
        coordinates = result.proposal.target.coordinates
        assert coordinates.space is CoordinateSpace.DESKTOP_POINTS
        assert coordinates.point.x >= 0.0
        assert coordinates.point.y >= 0.0
    assert result.timings.attempts >= 1
    assert result.timings.total_ms >= 0.0
    assert result.evidence.replayable is True
    assert result.pipeline_version
    print(
        f"{label}: checkpoint={adapter.identity.checkpoint_id}@"
        f"{adapter.identity.checkpoint_revision} "
        f"cold={result.timings.cold_start} total_ms={result.timings.total_ms:.1f} "
        f"prefill_ms={result.timings.prefill_ttft_ms} "
        f"decode_ms={result.timings.decode_ms} "
        f"peak_memory={result.timings.peak_memory_bytes}"
    )
    assert task.template_id == "tmpl-form-a"


def test_real_mlx_vlm_smoke() -> None:
    weights = os.environ.get("PIP_MLX_WEIGHTS")
    config = MLXVLMConfig(weights_path=weights)
    adapter = MLXVLMBackend(config)
    try:
        adapter.preflight()
    except (UnsupportedBackendError, MissingWeightsError) as error:
        skip_if_unavailable(error)
    assert Path(weights or "").exists()
    run_smoke(adapter, label="mlx-vlm")


def test_real_pytorch_mps_smoke() -> None:
    weights = os.environ.get("PIP_MPS_WEIGHTS")
    config = PyTorchMPSConfig(weights_path=weights)
    adapter = PyTorchMPSBackend(config)
    try:
        adapter.preflight()
    except (UnsupportedBackendError, MissingWeightsError) as error:
        skip_if_unavailable(error)
    assert Path(weights or "").exists()
    run_smoke(adapter, label="pytorch-mps")
