"""Real runtime wiring: every M1 knob changes the actual model input or request."""

from __future__ import annotations

import hashlib
from collections.abc import Callable

import pytest
from catalog_support import goal_for, make_frame_bundle

from pip_core.catalog import (
    M1_CATALOG,
    CatalogPrediction,
    CatalogPredictor,
    WiredRuntimeConfig,
    compute_diff,
    profile_values,
    wired_config,
)
from pip_core.models.backends.reference import ReferenceGroundingBackend
from pip_core.models.capabilities import CapabilityProbeReport
from pip_core.models.prompts import DIRECT_TEMPLATE
from pip_core.perception.preprocess import PerceptionPreprocessor, PerceptionSource
from pip_core.schemas import JsonScalar


def _predict(
    values: dict[str, JsonScalar],
    report: CapabilityProbeReport,
    *,
    frames: int = 1,
) -> CatalogPrediction:
    predictor = CatalogPredictor(
        ReferenceGroundingBackend(), DIRECT_TEMPLATE, report, values
    )
    return predictor.predict(make_frame_bundle(frames), goal_for())


def test_wired_config_maps_every_control_to_a_real_object() -> None:
    wired = wired_config(
        {
            "perception.input_resolution": 768,
            "perception.frame_history": 4,
            "perception.compression_format": "jpeg",
            "perception.jpeg_quality": 70,
            "reasoning.max_output_tokens": 256,
            "reasoning.greedy": False,
            "reasoning.temperature": 0.7,
            "reasoning.top_p": 0.9,
            "reasoning.effort": "high",
            "runtime.active_profile": "fast",
            "runtime.execution_mode": "observe",
            "runtime.action_budget": 12,
        }
    )
    assert wired.preprocess.target_long_edge == 768
    assert wired.preprocess.compression_format.value == "jpeg"
    assert wired.preprocess.jpeg_quality == 70
    assert wired.prediction.max_output_tokens == 256
    assert wired.prediction.sampling.temperature == 0.7
    assert wired.prediction.sampling.top_p == 0.9
    assert wired.frame_history == 4
    assert wired.reasoning_effort == "high"
    assert wired.template.template_id == "native-thinking-grounding-v1"
    assert wired.active_profile == "fast"
    assert wired.execution_mode == "observe"
    assert wired.action_budget == 12
    assert len(wired.config_hash) == 64


def test_every_m1_control_reaches_the_wired_runtime() -> None:
    """One non-default value per control, each with its real consumer."""

    checks: dict[
        str, tuple[dict[str, JsonScalar], Callable[[WiredRuntimeConfig], bool]]
    ] = {
        "perception.input_resolution": (
            {"perception.input_resolution": 1536},
            lambda wired: wired.preprocess.target_long_edge == 1536,
        ),
        "perception.frame_history": (
            {"perception.frame_history": 4},
            lambda wired: wired.frame_history == 4,
        ),
        "perception.compression_format": (
            {"perception.compression_format": "jpeg"},
            lambda wired: wired.preprocess.compression_format.value == "jpeg",
        ),
        "perception.jpeg_quality": (
            {"perception.jpeg_quality": 70},
            lambda wired: wired.preprocess.jpeg_quality == 70,
        ),
        "reasoning.max_output_tokens": (
            {"reasoning.max_output_tokens": 256},
            lambda wired: wired.prediction.max_output_tokens == 256,
        ),
        "reasoning.temperature": (
            {"reasoning.greedy": False, "reasoning.temperature": 0.6},
            lambda wired: wired.prediction.sampling.temperature == 0.6,
        ),
        "reasoning.greedy": (
            {"reasoning.greedy": False},
            lambda wired: wired.prediction.sampling.temperature == 0.0,
        ),
        "reasoning.effort": (
            {"reasoning.effort": "low"},
            lambda wired: wired.template.template_id == "direct-grounding-v1",
        ),
        "reasoning.top_p": (
            {"reasoning.greedy": False, "reasoning.top_p": 0.8},
            lambda wired: wired.prediction.sampling.top_p == 0.8,
        ),
        "runtime.active_profile": (
            {"runtime.active_profile": "precise"},
            lambda wired: wired.active_profile == "precise",
        ),
        "runtime.execution_mode": (
            {"runtime.execution_mode": "observe"},
            lambda wired: wired.execution_mode == "observe",
        ),
        "runtime.action_budget": (
            {"runtime.action_budget": 40},
            lambda wired: wired.action_budget == 40,
        ),
    }
    for control_id, (values, check) in checks.items():
        assert check(wired_config(values)), control_id


def test_reasoning_effort_selects_the_reasoning_phase(
    supported_probe: CapabilityProbeReport,
) -> None:
    low = _predict({"reasoning.effort": "low"}, supported_probe)
    medium = _predict({"reasoning.effort": "medium"}, supported_probe)
    high = _predict({"reasoning.effort": "high"}, supported_probe)
    assert low.result.template_id == "direct-grounding-v1"
    assert medium.result.template_id == "direct-grounding-v1"
    assert high.result.template_id == "native-thinking-grounding-v1"
    assert high.result.reasoning_mode.value == "native_thinking"
    assert low.input_hash != high.input_hash


def test_greedy_decoding_forces_deterministic_sampling() -> None:
    wired = wired_config(
        {
            "reasoning.greedy": True,
            "reasoning.temperature": 0.9,
            "reasoning.top_p": 0.8,
        }
    )
    assert wired.prediction.sampling.temperature == 0.0
    assert wired.prediction.sampling.top_p == 1.0


def test_input_resolution_changes_the_exact_model_input(
    supported_probe: CapabilityProbeReport,
) -> None:
    small = _predict({"perception.input_resolution": 512}, supported_probe)
    large = _predict({"perception.input_resolution": 1024}, supported_probe)
    assert small.model_input_width_px == 512
    assert large.model_input_width_px == 1024
    assert (
        small.result.evidence.model_input_sha256
        != large.result.evidence.model_input_sha256
    )
    assert small.image_sha256s != large.image_sha256s
    assert small.config_hash != large.config_hash


def test_compression_format_changes_the_encoded_payload(
    supported_probe: CapabilityProbeReport,
) -> None:
    png = _predict({"perception.compression_format": "png"}, supported_probe)
    jpeg = _predict(
        {"perception.compression_format": "jpeg", "perception.jpeg_quality": 60},
        supported_probe,
    )
    assert png.compression_format == "png"
    assert jpeg.compression_format == "jpeg"
    assert png.result.evidence.media_type == "image/png"
    assert jpeg.result.evidence.media_type == "image/jpeg"
    assert (
        png.result.evidence.model_input_sha256
        != jpeg.result.evidence.model_input_sha256
    )


def test_frame_history_changes_the_actual_request_images(
    supported_probe: CapabilityProbeReport,
) -> None:
    single = _predict({"perception.frame_history": 1}, supported_probe, frames=3)
    history = _predict({"perception.frame_history": 3}, supported_probe, frames=3)
    assert single.frame_count == 1
    assert history.frame_count == 3
    assert len(history.image_sha256s) == 3
    assert single.image_sha256s[0] == history.image_sha256s[0]
    assert single.image_sha256s != history.image_sha256s
    assert single.input_hash != history.input_hash
    assert single.config_hash != history.config_hash
    # The extra images are the exact preprocessed older frames, not placeholders.
    bundle = make_frame_bundle(3)
    preprocessor = PerceptionPreprocessor()
    config = wired_config({"perception.input_resolution": 1024}).preprocess
    expected_older = [
        preprocessor.preprocess(
            PerceptionSource(
                observation=bundle.observation,
                image_bytes=frame.data,
                media_type=frame.media_type,
            ),
            config,
        ).model_input_sha256
        for frame in reversed(bundle.frames[:-1])
    ]
    assert list(history.image_sha256s[1:]) == expected_older


def test_frame_history_never_exceeds_the_frozen_bundle(
    supported_probe: CapabilityProbeReport,
) -> None:
    prediction = _predict(
        {"perception.frame_history": 6}, supported_probe, frames=2
    )
    assert prediction.frame_count == 2


def test_output_limit_and_sampling_reach_the_prediction(
    supported_probe: CapabilityProbeReport,
) -> None:
    short = _predict({"reasoning.max_output_tokens": 128}, supported_probe)
    long = _predict({"reasoning.max_output_tokens": 2048}, supported_probe)
    assert short.max_output_tokens == 128
    assert long.max_output_tokens == 2048
    assert short.input_hash != long.input_hash
    greedy = _predict({"reasoning.greedy": True}, supported_probe)
    sampled = _predict(
        {
            "reasoning.greedy": False,
            "reasoning.temperature": 0.8,
            "reasoning.top_p": 0.9,
        },
        supported_probe,
    )
    assert greedy.temperature == 0.0
    assert sampled.temperature == 0.8
    assert sampled.top_p == 0.9


def test_active_profile_changes_the_runtime_baseline(
    supported_probe: CapabilityProbeReport,
) -> None:
    fast = profile_values("fast")
    precise = profile_values("precise")
    fast_predictor = CatalogPredictor(
        ReferenceGroundingBackend(), DIRECT_TEMPLATE, supported_probe, fast
    )
    precise_predictor = CatalogPredictor(
        ReferenceGroundingBackend(), DIRECT_TEMPLATE, supported_probe, precise
    )
    assert fast_predictor.wired.active_profile == "fast"
    assert precise_predictor.wired.active_profile == "precise"
    assert fast_predictor.wired.preprocess.target_long_edge == 768
    assert precise_predictor.wired.preprocess.target_long_edge == 1536
    diff = compute_diff(M1_CATALOG, profile_values("default"), precise)
    assert "perception.input_resolution" in diff.modified_ids
    assert "reasoning.effort" in diff.modified_ids


def test_disabled_sampling_keeps_the_default_in_the_runtime(
    no_sampling_probe: CapabilityProbeReport,
) -> None:
    predictor = CatalogPredictor(
        ReferenceGroundingBackend(),
        DIRECT_TEMPLATE,
        no_sampling_probe,
        {"reasoning.temperature": 1.5, "reasoning.top_p": 0.5},
    )
    prediction = predictor.predict(make_frame_bundle(1), goal_for())
    assert predictor.resolution.runtime_values["reasoning.temperature"] == 0.0
    assert prediction.temperature == 0.0
    assert prediction.top_p == 1.0


def test_disabled_effort_override_does_not_select_native_thinking(
    no_thinking_probe: CapabilityProbeReport,
) -> None:
    predictor = CatalogPredictor(
        ReferenceGroundingBackend(),
        DIRECT_TEMPLATE,
        no_thinking_probe,
        {"reasoning.effort": "high"},
    )
    prediction = predictor.predict(make_frame_bundle(1), goal_for())
    assert predictor.resolution.runtime_values["reasoning.effort"] == "medium"
    assert predictor.wired.template.template_id == "direct-grounding-v1"
    assert prediction.result.reasoning_mode.value == "direct"


def test_prediction_binds_the_observation_hash_to_the_proposal(
    supported_probe: CapabilityProbeReport,
) -> None:
    bundle = make_frame_bundle(1)
    predictor = CatalogPredictor(
        ReferenceGroundingBackend(), DIRECT_TEMPLATE, supported_probe, {}
    )
    prediction = predictor.predict(bundle, goal_for())
    expected = hashlib.sha256(bundle.newest.data).hexdigest()
    assert prediction.observation_hash == expected
    assert prediction.proposal.observation_hash == expected
    assert prediction.observation_hash_matches is True


def test_unknown_values_are_rejected_before_any_inference() -> None:
    with pytest.raises(ValueError):
        wired_config({"perception.not_a_control": 1})
