"""Requested vs. effective resolution against empirical capability reports."""

from __future__ import annotations

import pytest
from catalog_support import goal_for, make_frame_bundle

from pip_core.catalog import (
    BlockedReplayError,
    CatalogPredictor,
    ControlStatus,
    ControlValueError,
    profile_values,
    resolve_controls,
)
from pip_core.models.backends.reference import ReferenceBackendConfig, ReferenceGroundingBackend
from pip_core.models.capabilities import CapabilityProbeReport, probe_adapter_capabilities
from pip_core.models.errors import MissingWeightsError
from pip_core.models.prompts import DIRECT_TEMPLATE


def test_every_control_resolves_to_its_default_without_a_request(
    supported_probe: CapabilityProbeReport,
) -> None:
    report = resolve_controls(supported_probe, {})
    assert report.disabled_ids == ()
    assert report.snapshot.requested_values == {}
    assert len(report.snapshot.effective_values) == len(report.resolutions)
    assert report.runtime_values["perception.input_resolution"] == 1024
    assert report.runtime_values["reasoning.greedy"] is True
    assert report.runtime_values["runtime.execution_mode"] == "observe"
    for resolution in report.resolutions:
        assert resolution.status is ControlStatus.APPLIED
        assert resolution.effective_value is not None


def test_a_supported_request_is_applied_and_recorded(
    supported_probe: CapabilityProbeReport,
) -> None:
    report = resolve_controls(
        supported_probe, {"perception.frame_history": 3, "reasoning.greedy": False}
    )
    history = report.resolution("perception.frame_history")
    assert history is not None
    assert history.status is ControlStatus.APPLIED
    assert history.requested_value == 3
    assert history.effective_value == 3
    assert report.snapshot.requested_values["perception.frame_history"] == 3
    assert report.snapshot.effective_values["perception.frame_history"] == 3


def test_a_request_above_the_probed_limit_is_capped_with_both_values(
    limited_probe: CapabilityProbeReport,
) -> None:
    report = resolve_controls(limited_probe, {"perception.input_resolution": 2048})
    resolution = report.resolution("perception.input_resolution")
    assert resolution is not None
    assert resolution.status is ControlStatus.CAPPED
    assert resolution.requested_value == 2048
    assert resolution.effective_value == 1024
    assert resolution.capability == "vision_max_resolution"
    assert "probed vision limit" in (resolution.reason or "")
    assert report.snapshot.requested_values["perception.input_resolution"] == 2048
    assert report.snapshot.effective_values["perception.input_resolution"] == 1024
    assert report.runtime_values["perception.input_resolution"] == 1024


def test_a_probed_limit_below_the_catalog_minimum_disables_the_control() -> None:
    from catalog_support import limited_report

    tiny = limited_report(256)
    report = resolve_controls(tiny, {"perception.input_resolution": 1024})
    resolution = report.resolution("perception.input_resolution")
    assert resolution is not None
    assert resolution.status is ControlStatus.DISABLED
    assert resolution.effective_value is None
    assert "below this control's minimum" in (resolution.reason or "")
    assert "perception.input_resolution" in report.disabled_ids


def test_a_model_without_exposed_thinking_disables_effort_with_a_reason(
    no_thinking_probe: CapabilityProbeReport,
) -> None:
    report = resolve_controls(no_thinking_probe, {"reasoning.effort": "high"})
    effort = report.resolution("reasoning.effort")
    assert effort is not None
    assert effort.status is ControlStatus.DISABLED
    assert effort.capability == "exposed_thinking_tokens"
    assert effort.absent_reason == "not_exposed"
    assert "exposed_thinking_tokens" in (effort.reason or "")
    disabled = {control.item_id: control.reason for control in report.disabled_controls}
    assert "reasoning.effort" in disabled
    # A disabled override is never applied: the profile/default value wins.
    assert report.runtime_values["reasoning.effort"] == "medium"


def test_sampling_controls_disable_and_fall_back_when_decoding_is_unproven(
    no_sampling_probe: CapabilityProbeReport,
) -> None:
    report = resolve_controls(
        no_sampling_probe,
        {"reasoning.temperature": 1.2, "reasoning.top_p": 0.5},
    )
    for control_id, fallback in (
        ("reasoning.temperature", 0.0),
        ("reasoning.top_p", 1.0),
    ):
        resolution = report.resolution(control_id)
        assert resolution is not None
        assert resolution.status is ControlStatus.DISABLED
        assert resolution.absent_reason == "unsupported_capability"
        assert report.runtime_values[control_id] == fallback
        assert control_id in report.disabled_ids


def test_greedy_decoding_caps_the_sampling_controls(
    supported_probe: CapabilityProbeReport,
) -> None:
    report = resolve_controls(supported_probe, {"reasoning.temperature": 0.8})
    temperature = report.resolution("reasoning.temperature")
    assert temperature is not None
    assert temperature.status is ControlStatus.CAPPED
    assert temperature.requested_value == 0.8
    assert temperature.effective_value == 0.0
    assert "Greedy Decoding is on" in (temperature.reason or "")
    sampling = resolve_controls(
        supported_probe, {"reasoning.temperature": 0.8, "reasoning.greedy": False}
    )
    applied = sampling.resolution("reasoning.temperature")
    assert applied is not None and applied.effective_value == 0.8


def test_unbuilt_execution_modes_fall_back_and_explain_their_milestone(
    supported_probe: CapabilityProbeReport,
) -> None:
    for requested, milestone in (("step", "M2"), ("auto", "M3")):
        report = resolve_controls(
            supported_probe, {"runtime.execution_mode": requested}
        )
        resolution = report.resolution("runtime.execution_mode")
        assert resolution is not None
        assert resolution.status is ControlStatus.UNAVAILABLE_CHOICE
        assert resolution.requested_value == requested
        assert resolution.effective_value == "observe"
        assert milestone in (resolution.reason or "")
        assert report.runtime_values["runtime.execution_mode"] == "observe"


def test_profile_values_seed_the_baseline_and_are_still_capped(
    limited_probe: CapabilityProbeReport,
) -> None:
    precise = profile_values("precise")
    assert precise["perception.input_resolution"] == 1536
    report = resolve_controls(limited_probe, {}, profile_values=precise)
    resolution = report.resolution("perception.input_resolution")
    assert resolution is not None
    assert resolution.status is ControlStatus.CAPPED
    assert resolution.effective_value == 1024
    assert report.runtime_values["perception.input_resolution"] == 1024
    assert report.runtime_values["reasoning.effort"] == "high"


def test_invalid_values_and_unknown_ids_are_rejected(
    supported_probe: CapabilityProbeReport,
) -> None:
    cases = (
        ("perception.input_resolution", True),
        ("perception.input_resolution", 99),
        ("perception.input_resolution", "1024"),
        ("perception.input_resolution", None),
        ("reasoning.temperature", 9.0),
        ("reasoning.effort", "extreme"),
        ("runtime.execution_mode", "teleport"),
        ("perception.compression_format", "gif"),
    )
    for control_id, value in cases:
        with pytest.raises(ControlValueError):
            resolve_controls(supported_probe, {control_id: value})
    with pytest.raises(ValueError):
        resolve_controls(supported_probe, {"perception.not_a_control": 1})


def test_snapshot_never_confuses_disabled_with_effective(
    no_thinking_probe: CapabilityProbeReport,
) -> None:
    report = resolve_controls(
        no_thinking_probe,
        {"reasoning.effort": "high", "perception.frame_history": 2},
    )
    disabled = {control.item_id for control in report.disabled_controls}
    effective = set(report.snapshot.effective_values)
    requested = set(report.snapshot.requested_values)
    assert disabled.isdisjoint(effective)
    assert requested <= effective | disabled
    assert requested == {"reasoning.effort", "perception.frame_history"}


def test_an_unavailable_probe_disables_every_gated_control() -> None:
    class MissingWeightsReference(ReferenceGroundingBackend):
        def preflight(self):
            raise MissingWeightsError(
                checkpoint_id="pip/reference-pixel-baseline",
                searched_paths=["/nonexistent"],
                expected_files=["model.safetensors"],
            )

    probe = probe_adapter_capabilities(MissingWeightsReference())
    report = resolve_controls(probe, {"reasoning.temperature": 1.0})
    resolution = report.resolution("reasoning.temperature")
    assert resolution is not None
    assert resolution.status is ControlStatus.DISABLED
    assert resolution.absent_reason == "missing_artifact"


def test_a_capped_prediction_uses_the_probed_limit_not_the_request(
    limited_probe: CapabilityProbeReport,
) -> None:
    adapter = ReferenceGroundingBackend(
        ReferenceBackendConfig(vision_max_long_edge=1024)
    )
    predictor = CatalogPredictor(
        adapter,
        DIRECT_TEMPLATE,
        limited_probe,
        {"perception.input_resolution": 2048},
    )
    prediction = predictor.predict(make_frame_bundle(1), goal_for())
    assert predictor.resolution.runtime_values["perception.input_resolution"] == 1024
    assert prediction.model_input_width_px == 1024
    assert prediction.values["perception.input_resolution"] == 1024


def test_pruned_frames_block_prediction_before_any_inference(
    supported_probe: CapabilityProbeReport,
) -> None:
    bundle = make_frame_bundle(2, pruned_frame_ids=("frame_00",))
    predictor = CatalogPredictor(
        ReferenceGroundingBackend(),
        DIRECT_TEMPLATE,
        supported_probe,
        {},
    )
    with pytest.raises(BlockedReplayError) as caught:
        predictor.predict(bundle, goal_for())
    assert caught.value.absent_reason.value == "pruned"
    assert "Inspect" in caught.value.suggestion
