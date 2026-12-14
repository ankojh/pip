"""48 GB unified-memory budget planning and structured preflight rejection."""

from __future__ import annotations

import pytest

from pip_core.models.backends.mlx_vlm import MLXVLMConfig
from pip_core.models.backends.torch_mps import PyTorchMPSConfig
from pip_core.models.contracts import RuntimeDtype
from pip_core.models.errors import MemoryPressureError
from pip_core.models.memory_budget import (
    STOP_PATH_FLOOR_BYTES,
    KVCacheFootprint,
    MemoryBudgetEnvelope,
    MemoryBudgetRequest,
    TemporaryFootprint,
    VisionActivationFootprint,
    WeightFootprint,
    assert_measured_peak,
    budget_stage,
    default_48gb_envelope,
    plan_memory_budget,
    preflight_memory_budget,
)
from pip_core.schemas import AbsentReason


def request_for(
    *,
    parameters: int,
    bits: int | None,
    dtype: RuntimeDtype = RuntimeDtype.BF16,
    layers: int = 36,
    kv_heads: int = 2,
    head_dim: int = 128,
    context_tokens: int = 8_192,
    hidden_size: int = 2_048,
    image_tokens: int = 2_048,
    envelope: MemoryBudgetEnvelope | None = None,
) -> MemoryBudgetRequest:
    return MemoryBudgetRequest(
        envelope=envelope if envelope is not None else default_48gb_envelope(),
        weights=WeightFootprint(
            parameter_count=parameters, dtype=dtype, quantization_bits=bits
        ),
        kv_cache=KVCacheFootprint(
            layers=layers,
            kv_heads=kv_heads,
            head_dim=head_dim,
            context_tokens=context_tokens,
            dtype=dtype,
        ),
        vision=VisionActivationFootprint(
            image_tokens=image_tokens, hidden_size=hidden_size, dtype=dtype
        ),
        temporaries=TemporaryFootprint(),
    )


def test_small_quantized_profile_fits_the_48gb_envelope() -> None:
    plan = preflight_memory_budget(request_for(parameters=3_750_000_000, bits=4))
    assert plan.fits is True
    assert plan.overflow_bytes == 0
    assert plan.headroom_bytes > 0
    assert plan.profile_id == "apple-silicon-48gb"
    assert plan.stop_path_reserve_bytes == 256 * 1024 * 1024
    assert plan.committed_bytes == (
        plan.weights_bytes
        + plan.kv_cache_bytes
        + plan.vision_activation_bytes
        + plan.temporaries_bytes
    )
    components = plan.component_bytes()
    assert next(iter(components)) == plan.largest_consumer == "weights"
    assert components["weights"] > components["kv_cache"]


def test_oversized_unquantized_profile_is_rejected_before_allocation() -> None:
    request = request_for(
        parameters=70_000_000_000,
        bits=None,
        layers=80,
        kv_heads=8,
        hidden_size=8_192,
    )
    with pytest.raises(MemoryPressureError) as captured:
        preflight_memory_budget(request)
    error = captured.value
    assert error.stage == "preflight"
    assert error.largest_consumer == "weights"
    assert error.overflow_bytes > 0
    assert error.available_bytes > 0
    assert error.stop_path_reserve_bytes == 256 * 1024 * 1024
    assert "Reduce checkpoint size" in error.guidance
    assert error.to_dict()["error_code"] == "memory_pressure"


def test_70b_at_4bit_still_exceeds_a_48gb_budget() -> None:
    request = request_for(
        parameters=70_000_000_000,
        bits=4,
        layers=80,
        kv_heads=8,
        hidden_size=8_192,
    )
    plan = plan_memory_budget(request)
    assert plan.fits is False
    with pytest.raises(MemoryPressureError):
        preflight_memory_budget(request)
    assert any("disk swap" in warning for warning in plan.warnings)


def test_32b_at_4bit_fits_with_context_headroom() -> None:
    plan = preflight_memory_budget(
        request_for(
            parameters=32_000_000_000,
            bits=4,
            layers=64,
            kv_heads=8,
            hidden_size=5_120,
        )
    )
    assert plan.fits is True
    assert plan.weights_bytes < 20 * 1024**3


def test_quantization_reduces_the_weight_footprint() -> None:
    bf16 = WeightFootprint(parameter_count=7_000_000_000, dtype=RuntimeDtype.BF16)
    int4 = WeightFootprint(
        parameter_count=7_000_000_000,
        dtype=RuntimeDtype.BF16,
        quantization_bits=4,
    )
    assert int4.bytes_estimate < bf16.bytes_estimate / 3
    with pytest.raises(ValueError):
        WeightFootprint(
            parameter_count=1_000,
            dtype=RuntimeDtype.INT8,
            quantization_bits=16,
        )


def test_kv_cache_scales_with_context_and_concurrency() -> None:
    short = KVCacheFootprint(
        layers=36, kv_heads=2, head_dim=128, context_tokens=4_096
    )
    long = KVCacheFootprint(
        layers=36, kv_heads=2, head_dim=128, context_tokens=16_384
    )
    concurrent = KVCacheFootprint(
        layers=36,
        kv_heads=2,
        head_dim=128,
        context_tokens=4_096,
        concurrency=4,
    )
    assert long.bytes_estimate == pytest.approx(short.bytes_estimate * 4)
    assert concurrent.bytes_estimate == pytest.approx(short.bytes_estimate * 4)


def test_stop_path_reserve_below_floor_is_rejected_cleanly() -> None:
    envelope = MemoryBudgetEnvelope(stop_path_reserve_bytes=16 * 1024 * 1024)
    request = request_for(
        parameters=3_750_000_000, bits=4, envelope=envelope
    )
    with pytest.raises(MemoryPressureError) as captured:
        preflight_memory_budget(request)
    error = captured.value
    assert error.stage == "envelope"
    assert error.largest_consumer == "stop_path_reserve"
    assert error.available_bytes == STOP_PATH_FLOOR_BYTES
    assert "Stop/Take Over" in error.guidance


def test_measured_peak_must_not_consume_the_stop_reserve() -> None:
    plan = preflight_memory_budget(request_for(parameters=3_750_000_000, bits=4))
    with pytest.raises(MemoryPressureError) as captured:
        assert_measured_peak(plan, plan.total_unified_bytes)
    assert captured.value.stage == "measured_peak"
    assert captured.value.stop_path_reserve_bytes == plan.stop_path_reserve_bytes
    safe_peak = plan.total_unified_bytes - plan.stop_path_reserve_bytes
    assert assert_measured_peak(plan, safe_peak) is plan


def test_measured_peak_in_the_request_is_rejected_above_total_memory() -> None:
    envelope = default_48gb_envelope()
    request = request_for(parameters=3_750_000_000, bits=4).model_copy(
        update={"measured_peak_bytes": envelope.total_unified_bytes + 1}
    )
    with pytest.raises(MemoryPressureError) as captured:
        preflight_memory_budget(request)
    assert captured.value.stage == "measured_peak"


def test_request_peak_is_rejected_when_it_would_consume_the_stop_reserve() -> None:
    envelope = default_48gb_envelope()
    peak = envelope.total_unified_bytes - envelope.stop_path_reserve_bytes + 1
    request = request_for(parameters=3_750_000_000, bits=4).model_copy(
        update={"measured_peak_bytes": peak}
    )
    with pytest.raises(MemoryPressureError) as captured:
        preflight_memory_budget(request)
    assert captured.value.stage == "measured_peak"
    assert captured.value.available_bytes == (
        envelope.total_unified_bytes - envelope.stop_path_reserve_bytes
    )


def test_budget_stage_returns_the_error_instead_of_raising() -> None:
    plan, error = budget_stage(request_for(parameters=3_750_000_000, bits=4))
    assert plan is not None and error is None
    bad_plan, bad_error = budget_stage(
        request_for(parameters=70_000_000_000, bits=None, layers=80)
    )
    assert bad_plan is None
    assert isinstance(bad_error, MemoryPressureError)


def test_local_adapter_configs_produce_preflighted_memory_requests() -> None:
    mlx = MLXVLMConfig()
    mlx_plan = preflight_memory_budget(mlx.memory_request())
    assert mlx_plan.fits is True
    mps = PyTorchMPSConfig()
    mps_plan = preflight_memory_budget(mps.memory_request())
    assert mps_plan.fits is True
    assert mlx_plan.weights_bytes > 0
    assert mps_plan.total_unified_bytes == mlx_plan.total_unified_bytes


def test_envelope_reserves_leave_a_positive_model_budget() -> None:
    envelope = default_48gb_envelope()
    assert envelope.available_for_model_bytes > 30 * 1024**3
    assert envelope.safety_margin_bytes == pytest.approx(
        round(envelope.total_unified_bytes * 0.05), abs=1
    )
    assert AbsentReason.NOT_EXPOSED.value == "not_exposed"
