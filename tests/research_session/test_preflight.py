"""Research resource preflight arithmetic, rejection and peak-memory measurement."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from pip_core.models.memory_budget import GIB, MIB, STOP_PATH_FLOOR_BYTES
from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.preflight import (
    INFERENCE_ACTIVATION_MULTIPLIER,
    RESEARCH_IMAGE_PREPROCESS_BYTES,
    RESEARCH_TEMPORARY_BASE_BYTES,
    RESEARCH_WEIGHT_OVERHEAD_RATIO,
    PeakMemoryMeasurement,
    ResearchPreflightError,
    ResearchResourceEnvelope,
    ResearchResourcePreflight,
    ResearchResourceRequest,
    TrainingMode,
    assert_measured_peak,
    compare_peak_to_plan,
    measure_peak_memory,
    plan_research_resources,
    preflight_research_resources,
)


def _request(**overrides: object) -> ResearchResourceRequest:
    fields: dict[str, object] = {
        "model_parameters": 1_000_000,
        "layers": 2,
        "kv_heads": 2,
        "head_dim": 16,
        "hidden_size": 64,
        "vocab_size": 512,
        "context_len": 128,
        "num_images": 1,
        "image_tokens_per_image": 32,
        "num_candidates": 2,
        "concurrency": 2,
        "dtype": ResearchDtype.FLOAT32,
        "training_mode": TrainingMode.INFERENCE,
    }
    fields.update(overrides)
    return ResearchResourceRequest(**fields)  # type: ignore[arg-type]


def test_inference_plan_budget_breakdown_matches_declared_formulas() -> None:
    request = _request()
    plan = plan_research_resources(request)
    bytes_per_element = 4
    tokens = 128 + 32
    slots = 2 * 2
    expected_weights = math.ceil(1_000_000 * 4 * (1.0 + RESEARCH_WEIGHT_OVERHEAD_RATIO))
    expected_kv = math.ceil(2 * 2 * 2 * 16 * tokens * slots * bytes_per_element)
    expected_activations = math.ceil(
        tokens
        * 64
        * bytes_per_element
        * INFERENCE_ACTIVATION_MULTIPLIER
        * slots
    )
    expected_temporaries = (
        RESEARCH_TEMPORARY_BASE_BYTES
        + math.ceil(512 * bytes_per_element * 4 * slots)
        + 1 * RESEARCH_IMAGE_PREPROCESS_BYTES * 2
    )
    assert plan.weights_bytes == expected_weights
    assert plan.kv_cache_bytes == expected_kv
    assert plan.activations_bytes == expected_activations
    assert plan.optimizer_states_bytes == 0
    assert plan.temporaries_bytes == expected_temporaries
    assert plan.committed_bytes == (
        expected_weights + expected_kv + expected_activations + expected_temporaries
    )
    assert plan.headroom_bytes == plan.available_bytes - plan.committed_bytes
    assert plan.disk_footprint_bytes == math.ceil(1_000_000 * 4)
    assert plan.fits is True
    assert plan.disk_fits is True
    assert plan.stop_reserve_ok is True
    assert plan.effective_context_tokens == tokens
    assert plan.effective_sequence_slots == slots
    assert plan.training_mode is TrainingMode.INFERENCE
    assert plan.dtype is ResearchDtype.FLOAT32
    assert plan.component_bytes() == dict(
        sorted(
            {
                "weights": plan.weights_bytes,
                "kv_cache": plan.kv_cache_bytes,
                "activations": plan.activations_bytes,
                "optimizer_states": plan.optimizer_states_bytes,
                "temporaries": plan.temporaries_bytes,
            }.items(),
            key=lambda item: (-item[1], item[0]),
        )
    )
    assert plan.largest_consumer in plan.component_bytes()
    assert preflight_research_resources(request).committed_bytes == plan.committed_bytes
    keyword_plan = ResearchResourcePreflight(
        context_len=128,
        num_images=1,
        image_tokens_per_image=32,
        num_candidates=2,
        concurrency=2,
        dtype=ResearchDtype.FLOAT32,
        training_mode=TrainingMode.INFERENCE,
        model_parameters=1_000_000,
        layers=2,
        kv_heads=2,
        head_dim=16,
        hidden_size=64,
        vocab_size=512,
    ).plan()
    assert keyword_plan.committed_bytes == plan.committed_bytes


def test_plan_scales_with_dtype_candidates_context_and_images() -> None:
    float64 = plan_research_resources(_request(dtype=ResearchDtype.FLOAT64))
    float32 = plan_research_resources(_request(dtype=ResearchDtype.FLOAT32))
    float16 = plan_research_resources(_request(dtype=ResearchDtype.FLOAT16))
    assert float64.weights_bytes > float32.weights_bytes > float16.weights_bytes
    assert float64.kv_cache_bytes > float32.kv_cache_bytes > float16.kv_cache_bytes
    more_candidates = plan_research_resources(_request(num_candidates=4))
    base = plan_research_resources(_request())
    assert more_candidates.effective_sequence_slots == 8
    assert more_candidates.kv_cache_bytes == base.kv_cache_bytes * 2
    assert more_candidates.activations_bytes == base.activations_bytes * 2
    more_context = plan_research_resources(_request(context_len=256))
    assert more_context.kv_cache_bytes > base.kv_cache_bytes
    more_images = plan_research_resources(_request(num_images=2))
    assert more_images.effective_context_tokens == 128 + 64
    assert more_images.temporaries_bytes > base.temporaries_bytes
    assert any("candidate fan-out" in warning for warning in base.warnings)


def test_training_modes_budget_optimizer_reference_and_disk() -> None:
    inference = plan_research_resources(_request(training_mode=TrainingMode.INFERENCE))
    lora = plan_research_resources(
        _request(
            training_mode=TrainingMode.LORA_TRAINING,
            lora_rank=4,
            lora_target_projections=4,
        )
    )
    explicit_lora = plan_research_resources(
        _request(
            training_mode=TrainingMode.LORA_TRAINING,
            trainable_parameter_count=50_000,
        )
    )
    full = plan_research_resources(
        _request(training_mode=TrainingMode.FULL_TRAINING)
    )
    dpo = plan_research_resources(
        _request(training_mode=TrainingMode.DPO_TRAINING)
    )
    grpo = plan_research_resources(
        _request(training_mode=TrainingMode.GRPO_TRAINING)
    )
    assert inference.optimizer_states_bytes == 0
    assert lora.optimizer_states_bytes > 0
    assert full.optimizer_states_bytes > lora.optimizer_states_bytes
    assert explicit_lora.optimizer_states_bytes > 0
    assert full.activations_bytes > inference.activations_bytes
    assert dpo.weights_bytes > inference.weights_bytes
    assert grpo.weights_bytes == dpo.weights_bytes
    assert dpo.optimizer_states_bytes == full.optimizer_states_bytes
    assert dpo.disk_footprint_bytes > inference.disk_footprint_bytes
    assert any("reference model copy" in w for w in dpo.warnings)
    assert all(plan.fits for plan in (lora, explicit_lora, full, dpo, grpo))


def test_request_validation_requires_coherent_workload() -> None:
    with pytest.raises(ValidationError):
        _request(training_mode=TrainingMode.LORA_TRAINING)
    with pytest.raises(ValidationError):
        _request(num_images=1, image_tokens_per_image=0)


def test_preflight_rejects_insufficient_headroom_stop_reserve_and_disk() -> None:
    huge = _request(context_len=3_000_000, num_candidates=4, concurrency=4)
    plan = plan_research_resources(huge)
    assert plan.fits is False
    assert plan.overflow_bytes > 0
    with pytest.raises(ResearchPreflightError) as exc_info:
        preflight_research_resources(huge)
    error = exc_info.value
    assert error.stage == "preflight"
    assert error.overflow_bytes == plan.overflow_bytes
    assert error.largest_consumer == plan.largest_consumer
    assert error.stop_path_reserve_bytes == plan.stop_path_reserve_bytes
    assert error.to_dict()["error_code"] == "research_preflight_error"

    low_stop = ResearchResourceEnvelope(
        total_memory_bytes=48 * GIB,
        os_and_ui_headroom_bytes=8 * GIB,
        stop_path_reserve_bytes=STOP_PATH_FLOOR_BYTES // 2,
    )
    stop_request = _request(envelope=low_stop)
    stop_plan = plan_research_resources(stop_request)
    assert stop_plan.stop_reserve_ok is False
    assert stop_plan.fits is False
    assert any("Stop-path reserve" in warning for warning in stop_plan.warnings)
    with pytest.raises(ResearchPreflightError) as exc_info:
        preflight_research_resources(stop_request)
    assert exc_info.value.stage == "envelope"
    assert "Stop" in exc_info.value.guidance

    low_disk = ResearchResourceEnvelope(
        disk_quota_bytes=1 * MIB,
    )
    disk_request = _request(envelope=low_disk)
    disk_plan = plan_research_resources(disk_request)
    assert disk_plan.fits is True
    assert disk_plan.disk_fits is False
    with pytest.raises(ResearchPreflightError) as exc_info:
        preflight_research_resources(disk_request)
    assert exc_info.value.stage == "disk"

    fixed_overflow = ResearchResourceEnvelope(
        total_memory_bytes=16 * MIB,
        os_and_ui_headroom_bytes=8 * MIB,
        stop_path_reserve_bytes=STOP_PATH_FLOOR_BYTES,
        safety_margin_ratio=0.0,
    )
    fixed_plan = plan_research_resources(_request(envelope=fixed_overflow))
    assert fixed_plan.available_bytes == 0
    assert fixed_plan.fits is False
    assert any("consume the total envelope" in warning for warning in fixed_plan.warnings)


@pytest.mark.parametrize("real_runtime_present", [False, True])
def test_measure_peak_memory_records_actual_and_limitations(
    monkeypatch: pytest.MonkeyPatch, real_runtime_present: bool
) -> None:
    monkeypatch.setattr(
        "pip_workbenches.session.preflight._apple_silicon_real_model_runtime_present",
        lambda: real_runtime_present,
    )
    def allocate() -> int:
        buffer = bytearray(4 * 1024 * 1024)
        buffer[0] = 1
        buffer[-1] = 1
        return 4242

    measurement = measure_peak_memory(allocate)
    assert isinstance(measurement, PeakMemoryMeasurement)
    assert measurement.result == 4242
    assert measurement.actual_peak_bytes >= measurement.tracemalloc_peak_delta_bytes
    assert measurement.tracemalloc_peak_delta_bytes >= 4 * 1024 * 1024
    assert measurement.actual_peak_bytes >= 4 * 1024 * 1024
    assert measurement.rss_before_bytes is not None
    assert measurement.rss_after_bytes is not None
    assert measurement.rss_peak_delta_bytes is not None
    assert measurement.planned_peak_bytes is None
    assert measurement.within_plan is None
    assert measurement.within_stop_reserve is None
    assert "linux" in measurement.hardware or "darwin" in measurement.hardware
    assert measurement.limitations
    assert any("tracemalloc" in limitation for limitation in measurement.limitations)
    assert any(
        "unverified" in limitation for limitation in measurement.limitations
    ) is (not real_runtime_present)
    descriptor = measurement.descriptor()
    assert descriptor["actual_peak_bytes"] == measurement.actual_peak_bytes
    assert "result" not in descriptor

    bounded = measure_peak_memory(allocate, planned_bytes=1_024)
    assert bounded.within_plan is False
    plan = plan_research_resources(_request())
    planned = measure_peak_memory(allocate, plan=plan)
    assert planned.planned_peak_bytes == plan.committed_bytes
    assert planned.peak_ceiling_bytes == plan.peak_ceiling_bytes
    assert planned.within_stop_reserve is True
    comparison = compare_peak_to_plan(plan, planned)
    assert comparison.planned_peak_bytes == plan.committed_bytes
    assert comparison.actual_peak_bytes == planned.actual_peak_bytes
    assert comparison.within_stop_reserve is True
    assert "actual_peak" in comparison.detail


def test_measure_and_assert_peak_reject_breaching_os_ui_and_stop_reserve() -> None:
    envelope = ResearchResourceEnvelope(
        total_memory_bytes=140 * MIB,
        os_and_ui_headroom_bytes=4 * MIB,
        stop_path_reserve_bytes=STOP_PATH_FLOOR_BYTES,
        safety_margin_ratio=0.0,
        disk_quota_bytes=2 * GIB,
    )
    request = ResearchResourceRequest(
        envelope=envelope,
        model_parameters=100_000,
        layers=1,
        kv_heads=1,
        head_dim=8,
        hidden_size=16,
        vocab_size=128,
        context_len=32,
        dtype=ResearchDtype.FLOAT32,
    )
    preflight = ResearchResourcePreflight(request)
    plan = preflight.preflight()
    assert plan.fits
    assert plan.peak_ceiling_bytes == 140 * MIB - 4 * MIB - STOP_PATH_FLOOR_BYTES
    assert_measured_peak(plan, plan.peak_ceiling_bytes)
    with pytest.raises(ResearchPreflightError) as exc_info:
        assert_measured_peak(plan, plan.peak_ceiling_bytes + 1)
    assert exc_info.value.stage == "measured_peak"

    def over_ceiling() -> None:
        buffer = bytearray(plan.peak_ceiling_bytes + 8 * MIB)
        buffer[0] = 1
        buffer[-1] = 1

    with pytest.raises(ResearchPreflightError) as exc_info:
        preflight.measure(over_ceiling)
    assert exc_info.value.stage == "measured_peak"

    def small() -> str:
        return "ok"

    measured = preflight.measure(small)
    assert measured.result == "ok"
    assert measured.within_stop_reserve is True
    assert measured.planned_peak_bytes == plan.committed_bytes
