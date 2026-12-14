"""48 GB Apple-silicon unified-memory budget planning and preflight.

PLAN §04 fixes the primary local profile as an Apple silicon Mac with 48 GB of
unified memory, and requires that model size, dtype/quantization, KV cache, vision
activations, temporaries, OS/UI headroom and disk swap are budgeted *before* a
model is loaded. Under memory pressure Pip must shed optional recordings and keep
the UI and the native Stop/Take Over path responsive — it must never die in an
unhandled out-of-memory crash.

The planner is deliberately arithmetic-only and deterministic: it turns a declared
configuration into a byte budget, and rejects it with a structured
:class:`~pip_core.models.errors.MemoryPressureError` before any allocation. The
same math is reused for a measured peak after a warm run.
"""

from __future__ import annotations

import math
from typing import Self

from pydantic import Field, model_validator

from pip_core.models.contracts import RuntimeDtype
from pip_core.models.errors import MemoryPressureError
from pip_core.schemas import StrictModel

GIB = 1024**3
MIB = 1024**2

STOP_PATH_FLOOR_BYTES = 64 * MIB
"""Minimum independent reserve so Stop/Take Over remains responsive under pressure."""

APPLE_SILICON_48GB_BYTES = 48 * GIB


class MemoryBudgetEnvelope(StrictModel):
    """Declared unified-memory envelope for one device profile.

    ``available_for_model_bytes`` is what remains after the OS/UI reserve, the
    Stop-path reserve and a safety margin. Only that remainder may be committed to
    weights, KV cache, activations and temporaries.
    """

    profile_id: str = Field(default="apple-silicon-48gb", min_length=1, max_length=64)
    total_unified_bytes: int = Field(default=APPLE_SILICON_48GB_BYTES, ge=1)
    os_and_ui_reserve_bytes: int = Field(default=8 * GIB, ge=0)
    stop_path_reserve_bytes: int = Field(default=256 * MIB, ge=0)
    disk_swap_budget_bytes: int = Field(default=16 * GIB, ge=0)
    safety_margin_ratio: float = Field(default=0.05, ge=0.0, le=0.5)

    @model_validator(mode="after")
    def _reserves_fit_total(self) -> Self:
        fixed = self.os_and_ui_reserve_bytes + self.stop_path_reserve_bytes
        if fixed >= self.total_unified_bytes:
            raise ValueError("OS/UI plus Stop-path reserves leave no model budget")
        return self

    @property
    def safety_margin_bytes(self) -> int:
        """Rounded-up safety margin in bytes."""

        return math.ceil(self.total_unified_bytes * self.safety_margin_ratio)

    @property
    def available_for_model_bytes(self) -> int:
        """Bytes that may be committed to the model without touching reserves."""

        available = (
            self.total_unified_bytes
            - self.os_and_ui_reserve_bytes
            - self.stop_path_reserve_bytes
            - self.safety_margin_bytes
        )
        return max(0, available)


def default_48gb_envelope() -> MemoryBudgetEnvelope:
    """The M1·2 48 GB profile envelope."""

    return MemoryBudgetEnvelope()


class WeightFootprint(StrictModel):
    """Static checkpoint weight footprint for one dtype/quantization."""

    parameter_count: int = Field(ge=1, le=10**13)
    dtype: RuntimeDtype
    quantization_bits: int | None = Field(default=None, ge=2, le=32)
    overhead_ratio: float = Field(default=0.02, ge=0.0, le=0.5)
    notes: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def _quantization_is_sane(self) -> Self:
        if (
            self.quantization_bits is not None
            and self.quantization_bits > self.dtype.bits_per_element
        ):
            raise ValueError("quantization_bits cannot exceed the declared dtype width")
        return self

    @property
    def effective_bits(self) -> int:
        """Bits per parameter after quantization, when quantized."""

        return (
            self.quantization_bits
            if self.quantization_bits is not None
            else self.dtype.bits_per_element
        )

    @property
    def bytes_estimate(self) -> int:
        """Weight bytes including declared load-time overhead."""

        base = self.parameter_count * self.effective_bits / 8.0
        return math.ceil(base * (1.0 + self.overhead_ratio))


class KVCacheFootprint(StrictModel):
    """KV-cache footprint for a declared context and concurrency."""

    layers: int = Field(ge=1, le=512)
    kv_heads: int = Field(ge=1, le=256)
    head_dim: int = Field(ge=8, le=1_024)
    context_tokens: int = Field(ge=1, le=4_000_000)
    dtype: RuntimeDtype = RuntimeDtype.BF16
    concurrency: int = Field(default=1, ge=1, le=32)
    cache_bits: int | None = Field(default=None, ge=2, le=32)

    @model_validator(mode="after")
    def _cache_width_is_sane(self) -> Self:
        if self.cache_bits is not None and self.cache_bits > self.dtype.bits_per_element:
            raise ValueError("cache_bits cannot exceed the declared cache dtype width")
        return self

    @property
    def bits_per_element(self) -> int:
        """Cache element width after optional KV quantization."""

        return self.cache_bits if self.cache_bits is not None else self.dtype.bits_per_element

    @property
    def bytes_estimate(self) -> int:
        """Key plus value cache bytes for every concurrent sequence."""

        elements = (
            self.layers
            * 2
            * self.kv_heads
            * self.head_dim
            * self.context_tokens
            * self.concurrency
        )
        return math.ceil(elements * self.bits_per_element / 8.0)


class VisionActivationFootprint(StrictModel):
    """Transient vision-tower activations for the largest accepted image."""

    image_tokens: int = Field(ge=1, le=1_000_000)
    hidden_size: int = Field(ge=64, le=65_536)
    dtype: RuntimeDtype = RuntimeDtype.BF16
    temporal_factor: float = Field(default=2.0, ge=1.0, le=16.0)
    candidates: int = Field(default=1, ge=1, le=32)

    @property
    def bytes_estimate(self) -> int:
        """Activation bytes for the declared candidate fan-out."""

        elements = (
            self.image_tokens
            * self.hidden_size
            * self.temporal_factor
            * self.candidates
        )
        return math.ceil(elements * self.dtype.bits_per_element / 8.0)


class TemporaryFootprint(StrictModel):
    """Preprocessing, decode and compile workspaces outside weights/KV."""

    preprocess_bytes: int = Field(default=256 * MIB, ge=0)
    decode_workspace_bytes: int = Field(default=1 * GIB, ge=0)
    runtime_overhead_bytes: int = Field(default=512 * MIB, ge=0)

    @property
    def bytes_estimate(self) -> int:
        """Total temporary workspace bytes."""

        return (
            self.preprocess_bytes
            + self.decode_workspace_bytes
            + self.runtime_overhead_bytes
        )


class MemoryBudgetRequest(StrictModel):
    """Everything needed to budget one model configuration."""

    envelope: MemoryBudgetEnvelope = Field(default_factory=default_48gb_envelope)
    weights: WeightFootprint
    kv_cache: KVCacheFootprint
    vision: VisionActivationFootprint
    temporaries: TemporaryFootprint = Field(default_factory=TemporaryFootprint)
    measured_peak_bytes: int | None = Field(default=None, ge=0)


class MemoryBudgetPlan(StrictModel):
    """Deterministic byte budget for one configuration."""

    profile_id: str = Field(min_length=1, max_length=64)
    total_unified_bytes: int = Field(ge=1)
    available_bytes: int = Field(ge=0)
    weights_bytes: int = Field(ge=0)
    kv_cache_bytes: int = Field(ge=0)
    vision_activation_bytes: int = Field(ge=0)
    temporaries_bytes: int = Field(ge=0)
    committed_bytes: int = Field(ge=0)
    headroom_bytes: int = Field(ge=0)
    os_and_ui_reserve_bytes: int = Field(ge=0)
    stop_path_reserve_bytes: int = Field(ge=0)
    safety_margin_bytes: int = Field(ge=0)
    disk_swap_budget_bytes: int = Field(ge=0)
    largest_consumer: str = Field(min_length=1, max_length=64)
    fits: bool
    warnings: tuple[str, ...] = Field(default_factory=tuple)

    @property
    def overflow_bytes(self) -> int:
        """How many bytes the configuration exceeds its model budget by."""

        return max(0, self.committed_bytes - self.available_bytes)

    def component_bytes(self) -> dict[str, int]:
        """Per-component committed bytes, largest first."""

        components = {
            "weights": self.weights_bytes,
            "kv_cache": self.kv_cache_bytes,
            "vision_activation": self.vision_activation_bytes,
            "temporaries": self.temporaries_bytes,
        }
        return dict(sorted(components.items(), key=lambda item: (-item[1], item[0])))


def plan_memory_budget(request: MemoryBudgetRequest) -> MemoryBudgetPlan:
    """Compute a byte budget without allocating or checking out any weight."""

    envelope = request.envelope
    weights = request.weights.bytes_estimate
    kv_cache = request.kv_cache.bytes_estimate
    vision = request.vision.bytes_estimate
    temporaries = request.temporaries.bytes_estimate
    committed = weights + kv_cache + vision + temporaries
    available = envelope.available_for_model_bytes
    components = {
        "weights": weights,
        "kv_cache": kv_cache,
        "vision_activation": vision,
        "temporaries": temporaries,
    }
    largest = max(components.items(), key=lambda item: (item[1], item[0]))[0]
    warnings: list[str] = []
    if committed > available * 0.9:
        warnings.append(
            "configuration uses more than 90% of the available model budget"
        )
    if weights > envelope.disk_swap_budget_bytes:
        warnings.append(
            "weights exceed the declared disk swap/staging budget; cold load may "
            "thrash instead of staying responsive"
        )
    if request.kv_cache.concurrency > 2:
        warnings.append(
            "multiple concurrent KV sequences raise peak memory under load"
        )
    return MemoryBudgetPlan(
        profile_id=envelope.profile_id,
        total_unified_bytes=envelope.total_unified_bytes,
        available_bytes=available,
        weights_bytes=weights,
        kv_cache_bytes=kv_cache,
        vision_activation_bytes=vision,
        temporaries_bytes=temporaries,
        committed_bytes=committed,
        headroom_bytes=max(0, available - committed),
        os_and_ui_reserve_bytes=envelope.os_and_ui_reserve_bytes,
        stop_path_reserve_bytes=envelope.stop_path_reserve_bytes,
        safety_margin_bytes=envelope.safety_margin_bytes,
        disk_swap_budget_bytes=envelope.disk_swap_budget_bytes,
        largest_consumer=largest,
        fits=committed <= available,
        warnings=tuple(warnings),
    )


def preflight_memory_budget(request: MemoryBudgetRequest) -> MemoryBudgetPlan:
    """Plan and reject a configuration that cannot fit the envelope.

    Raises :class:`MemoryPressureError` with the exact overflow, largest consumer
    and reserved Stop-path bytes. Nothing is allocated; the caller can fall back
    to a smaller checkpoint or quantized profile while keeping the UI responsive.
    """

    envelope = request.envelope
    if envelope.stop_path_reserve_bytes < STOP_PATH_FLOOR_BYTES:
        raise MemoryPressureError(
            stage="envelope",
            required_bytes=envelope.stop_path_reserve_bytes,
            available_bytes=STOP_PATH_FLOOR_BYTES,
            largest_consumer="stop_path_reserve",
            stop_path_reserve_bytes=envelope.stop_path_reserve_bytes,
            guidance=(
                "Reserve at least "
                f"{STOP_PATH_FLOOR_BYTES} bytes for the independent Stop/Take Over "
                "path; memory pressure must never block emergency control."
            ),
        )
    plan = plan_memory_budget(request)
    if not plan.fits:
        raise MemoryPressureError(
            stage="preflight",
            required_bytes=plan.committed_bytes,
            available_bytes=plan.available_bytes,
            largest_consumer=plan.largest_consumer,
            stop_path_reserve_bytes=plan.stop_path_reserve_bytes,
            guidance=(
                "Reduce checkpoint size, quantization width, context tokens, image "
                "tokens or concurrency before loading; never retry a rejected plan "
                "by silently lowering resolution or swapping models mid-run."
            ),
        )
    peak_ceiling = envelope.total_unified_bytes - envelope.stop_path_reserve_bytes
    if request.measured_peak_bytes is not None and request.measured_peak_bytes > peak_ceiling:
        raise MemoryPressureError(
            stage="measured_peak",
            required_bytes=request.measured_peak_bytes,
            available_bytes=peak_ceiling,
            largest_consumer=plan.largest_consumer,
            stop_path_reserve_bytes=plan.stop_path_reserve_bytes,
            guidance=(
                "The measured peak would consume the Stop/Take Over reserve; shed "
                "optional recordings and reduce context/concurrency before the next run."
            ),
        )
    return plan


def assert_measured_peak(
    plan: MemoryBudgetPlan, measured_peak_bytes: int
) -> MemoryBudgetPlan:
    """Reject a warm-run peak that would consume the Stop-path reserve.

    The comparison is against ``total - stop_path_reserve``: the reserve belongs to
    the native Stop/Take Over path and is never available to inference, even if
    the rest of the system has spare memory.
    """

    ceiling = plan.total_unified_bytes - plan.stop_path_reserve_bytes
    if measured_peak_bytes > ceiling:
        raise MemoryPressureError(
            stage="measured_peak",
            required_bytes=measured_peak_bytes,
            available_bytes=ceiling,
            largest_consumer=plan.largest_consumer,
            stop_path_reserve_bytes=plan.stop_path_reserve_bytes,
            guidance=(
                "Measured peak would consume the Stop/Take Over reserve; stop the "
                "run, shed optional recordings and reduce memory before retrying."
            ),
        )
    return plan


def budget_stage(
    request: MemoryBudgetRequest,
) -> tuple[MemoryBudgetPlan | None, MemoryPressureError | None]:
    """Non-raising preflight used by startup UI to render an honest disabled state."""

    try:
        return preflight_memory_budget(request), None
    except MemoryPressureError as error:
        return None, error


__all__ = [
    "APPLE_SILICON_48GB_BYTES",
    "GIB",
    "MIB",
    "STOP_PATH_FLOOR_BYTES",
    "KVCacheFootprint",
    "MemoryBudgetEnvelope",
    "MemoryBudgetPlan",
    "MemoryBudgetRequest",
    "TemporaryFootprint",
    "VisionActivationFootprint",
    "WeightFootprint",
    "assert_measured_peak",
    "budget_stage",
    "default_48gb_envelope",
    "plan_memory_budget",
    "preflight_memory_budget",
]
