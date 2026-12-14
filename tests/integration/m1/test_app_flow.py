"""Prediction-only M1 flow over the real Python components and private UDS IPC."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import pytest
from m1_support import (
    absent_string,
    multi_frame_bundle,
    pruned_bundle,
    single_frame_bundle,
)

from pip_core.catalog import (
    CatalogDraft,
    CatalogPredictor,
    FrameBundle,
    PredictOnlyForkEngine,
    ProfileStore,
    frame_bytes_digest,
    profile_values,
)
from pip_core.catalog.errors import BlockedReplayError
from pip_core.ipc.client import IpcClient
from pip_core.ipc.control import ControlPlane
from pip_core.ipc.messages import PredictPayload
from pip_core.ipc.prediction import FrozenPredictionService
from pip_core.ipc.server import IpcServer
from pip_core.models.backends.reference import ReferenceGroundingBackend
from pip_core.models.capabilities import CapabilityProbeReport
from pip_core.models.prompts import DIRECT_TEMPLATE
from pip_core.schemas import ConfigStage
from pip_core.schemas.goldens import repo_root
from pip_core.store.depth import RecordingDepth
from pip_eval.generator.specs import TaskInstance


def _payload(bundle: FrameBundle) -> PredictPayload:
    return PredictPayload(
        prediction_id="pred-m1-flow",
        observation_id=bundle.observation.observation_id,
        observation_hash=bundle.observation_hash,
        context_digest=absent_string(),
        config_snapshot_id=absent_string(),
        model_id=absent_string(),
        mode="predict",
    )


def test_full_predict_only_flow_over_private_uds(
    sample_task: TaskInstance,
    reference_probe: CapabilityProbeReport,
) -> None:
    observation, bundle, goal = single_frame_bundle(sample_task)
    service = FrozenPredictionService(
        ReferenceGroundingBackend(),
        DIRECT_TEMPLATE,
        reference_probe,
        {},
        recording_depth=RecordingDepth.INSPECT,
    )
    service.register(bundle, goal)
    with tempfile.TemporaryDirectory(prefix="pip-m1-flow-") as directory:
        socket = Path(directory) / "engine.sock"
        plane = ControlPlane(predictor=service)
        server = IpcServer(socket, plane=plane)
        server.start()
        try:
            with IpcClient(socket) as client:
                capabilities = client.hello()
                predict = next(
                    item for item in capabilities.capabilities if item.name == "predict"
                )
                assert predict.supported is True
                result = client.predict(_payload(bundle))
        finally:
            server.stop()

    prediction = service.last_prediction
    assert prediction is not None
    assert result.prediction_id == "pred-m1-flow"
    assert result.proposal.run_id == goal.goal_id
    assert result.proposal.observation_hash == bundle.observation_hash
    assert result.proposal.target is not None
    assert result.proposal.target.coordinates is not None
    assert result.proposal.target.coordinates.point.x >= 0.0
    assert result.reasoning_trace.run_id == goal.goal_id
    assert result.reasoning_trace.step_id == observation.step_id
    assert result.reasoning_trace.provenance.value == "native_thinking"
    assert result.parse_ok is True
    assert result.timings.total_ms >= 0
    assert prediction.observation_hash == bundle.observation_hash
    assert prediction.result.evidence.model_input_sha256
    assert prediction.result.evidence.output_width_px > 0
    assert prediction.image_sha256s
    assert prediction.input_hash
    assert prediction.config_hash
    assert service.prediction_for("pred-m1-flow") is prediction
    for attribute in ("dispatch", "click", "actuate", "execute_action"):
        assert not hasattr(service, attribute)


def test_predict_service_refuses_step_mode_and_unknown_observations(
    sample_task: TaskInstance,
    reference_probe: CapabilityProbeReport,
) -> None:
    _observation, bundle, goal = single_frame_bundle(sample_task)
    service = FrozenPredictionService(
        ReferenceGroundingBackend(),
        DIRECT_TEMPLATE,
        reference_probe,
        {},
        recording_depth=RecordingDepth.INSPECT,
    )
    service.register(bundle, goal)
    with pytest.raises(Exception) as step_caught:
        service.predict(_payload(bundle).model_copy(update={"mode": "step"}), generation=0)
    assert "predict-only" in str(step_caught.value)
    unknown = _payload(bundle).model_copy(
        update={
            "observation_id": "obs_unknown",
            "observation_hash": "0" * 64,
        }
    )
    with pytest.raises(Exception) as unknown_caught:
        service.predict(unknown, generation=0)
    assert "unknown or stale" in str(unknown_caught.value)


def test_control_changes_fork_compare_and_leave_baseline_untouched(
    sample_task: TaskInstance,
    reference_probe: CapabilityProbeReport,
) -> None:
    bundle, goal = multi_frame_bundle(sample_task)
    digest_before = frame_bytes_digest(bundle.frames)
    engine = PredictOnlyForkEngine(
        ReferenceGroundingBackend(), DIRECT_TEMPLATE, reference_probe
    )
    baseline = engine.run_baseline(
        bundle,
        goal,
        {"perception.input_resolution": 1_024, "perception.frame_history": 4},
    )
    baseline_binding = baseline.binding
    baseline_summary = baseline.summary
    baseline_config = dict(baseline.values)

    resolution = engine.fork(
        baseline,
        bundle,
        goal,
        {"perception.input_resolution": 1_536},
    )
    history = engine.fork(
        baseline,
        bundle,
        goal,
        {"perception.frame_history": 1},
    )
    output = engine.fork(
        baseline,
        bundle,
        goal,
        {"reasoning.max_output_tokens": 256},
    )
    sampling = engine.fork(
        baseline,
        bundle,
        goal,
        {"reasoning.greedy": False, "reasoning.temperature": 0.7},
    )

    assert resolution.changed_controls == ("perception.input_resolution",)
    assert history.changed_controls == ("perception.frame_history",)
    assert output.changed_controls == ("reasoning.max_output_tokens",)
    assert set(sampling.changed_controls) == {
        "reasoning.greedy",
        "reasoning.temperature",
    }
    assert resolution.cache_key_changed is True
    assert history.cache_key_changed is True
    assert output.cache_key_changed is True
    assert sampling.cache_key_changed is True
    assert resolution.baseline_unchanged is True
    assert history.baseline_unchanged is True
    assert output.baseline_unchanged is True
    assert sampling.baseline_unchanged is True
    assert baseline.binding == baseline_binding
    assert baseline.summary == baseline_summary
    assert dict(baseline.values) == baseline_config
    assert frame_bytes_digest(bundle.frames) == digest_before
    assert history.variant.summary.frame_count == 1
    assert resolution.variant.summary.frame_count == 4
    assert baseline.summary.frame_count == 4
    assert (
        resolution.variant.summary.model_input_sha256
        != baseline.summary.model_input_sha256
    )
    assert resolution.variant.binding.input_hash != baseline.binding.input_hash
    assert sampling.variant.binding.config_hash != baseline.binding.config_hash
    assert sampling.variant.binding.input_hash != baseline.binding.input_hash
    assert resolution.variant.binding.cache_key != baseline.binding.cache_key
    assert history.variant.binding.cache_key != baseline.binding.cache_key
    assert output.variant.binding.cache_key != baseline.binding.cache_key
    assert isinstance(resolution.timing_delta_ms, float)
    assert isinstance(history.timing_delta_ms, float)
    assert isinstance(output.timing_delta_ms, float)
    assert isinstance(sampling.timing_delta_ms, float)


def test_frame_history_changes_the_exact_request_images(
    sample_task: TaskInstance,
    reference_probe: CapabilityProbeReport,
) -> None:
    bundle, goal = multi_frame_bundle(sample_task)
    adapter = ReferenceGroundingBackend()
    one = CatalogPredictor(
        adapter,
        DIRECT_TEMPLATE,
        reference_probe,
        {"perception.frame_history": 1},
        recording_depth=RecordingDepth.INSPECT,
    ).predict(bundle, goal)
    four = CatalogPredictor(
        adapter,
        DIRECT_TEMPLATE,
        reference_probe,
        {"perception.frame_history": 4},
        recording_depth=RecordingDepth.INSPECT,
    ).predict(bundle, goal)
    assert one.frame_count == 1
    assert len(one.image_sha256s) == 1
    assert four.frame_count == 4
    assert len(four.image_sha256s) == 4
    assert len(set(four.image_sha256s)) == 4
    assert one.image_sha256s[0] == four.image_sha256s[0]
    assert one.image_sha256s[1:] != four.image_sha256s[1:]


def test_pruned_minimal_evidence_blocks_replay_and_suggests_inspect(
    sample_task: TaskInstance,
    reference_probe: CapabilityProbeReport,
) -> None:
    _observation, retained, goal = single_frame_bundle(sample_task)
    assert retained.require_replayable()
    engine = PredictOnlyForkEngine(
        ReferenceGroundingBackend(), DIRECT_TEMPLATE, reference_probe
    )
    with pytest.raises(BlockedReplayError) as caught:
        engine.run_baseline(pruned_bundle(), goal, {})
    error = caught.value
    assert error.absent_reason.value == "pruned"
    assert "Inspect" in error.suggestion
    assert "cannot be reconstructed" in error.suggestion


def test_profile_save_reload_and_field_stage_reset() -> None:
    values = profile_values("precise")
    store = ProfileStore()
    profile = store.create("M1 integration", dict(values), now_ms=0)
    text = store.save(profile)
    loaded = store.load(text)
    assert loaded.report.is_clean is True
    assert loaded.profile.values == profile.values

    draft = CatalogDraft(profile_values=dict(loaded.profile.values))
    assert draft.is_modified is False
    draft.set_value("perception.input_resolution", 768)
    draft.set_value("reasoning.max_output_tokens", 256)
    assert draft.modified_count == 2
    assert draft.reset_field("perception.input_resolution") == values[
        "perception.input_resolution"
    ]
    assert draft.modified_count == 1
    draft.reset_stage(ConfigStage.REASONING)
    assert draft.is_modified is False


def test_prediction_path_has_no_actuator_or_dispatch_handle(
    sample_task: TaskInstance,
    reference_probe: CapabilityProbeReport,
) -> None:
    _observation, bundle, goal = single_frame_bundle(sample_task)
    predictor = CatalogPredictor(
        ReferenceGroundingBackend(),
        DIRECT_TEMPLATE,
        reference_probe,
        {},
        recording_depth=RecordingDepth.INSPECT,
    )
    engine = PredictOnlyForkEngine(
        ReferenceGroundingBackend(), DIRECT_TEMPLATE, reference_probe
    )
    baseline = engine.run_baseline(bundle, goal, {})
    assert predictor.predict(bundle, goal).proposal.proposal_id
    assert baseline.binding.cache_key
    for item in (predictor, engine):
        for attribute in ("dispatch", "click", "actuate", "execute_action"):
            assert not hasattr(item, attribute)
    source = (
        repo_root() / "engine" / "pip_core" / "ipc" / "prediction.py"
    ).read_text(encoding="utf-8")
    for token in (
        "CGEventPost",
        "pyautogui",
        "pynput",
        "AXUIElementPerformAction",
        "prepare_dispatch",
    ):
        assert token not in source
    digest = hashlib.sha256(source.encode()).hexdigest()
    assert len(digest) == 64
