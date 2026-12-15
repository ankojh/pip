"""Research resource preflight and peak-memory measurement (M5·3).

Before a research backend/session loads weights or allocates KV/activation
workspaces, :class:`ResearchResourcePreflight` produces a deterministic byte
breakdown for OS/UI headroom, Stop-path reserve, weights, KV cache, activations,
optimizer states, temporaries and disk footprint given a fixed context length,
number of images, candidates, concurrency, dtype and training mode. Plans that
breach available headroom or would starve OS/UI/native Stop are rejected with a
typed :class:`ResearchPreflightError`.

:func:`measure_peak_memory` runs a callable while sampling tracemalloc and RSS
delta, and records planned vs actual peak plus hardware/resource limitations
honestly.
"""

from __future__ import annotations

import functools
import importlib.util
import math
import os
import platform
import resource
import sys
import threading
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Generic, Self, TypeVar

from pydantic import Field, model_validator

from pip_core.models.memory_budget import GIB, MIB, STOP_PATH_FLOOR_BYTES
from pip_core.schemas import StrictModel
from pip_workbenches.session.identity import ResearchDtype

PREFLIGHT_API_VERSION: Final = "m5.3.research-preflight.v1"
RESEARCH_WEIGHT_OVERHEAD_RATIO: Final = 0.02
INFERENCE_ACTIVATION_MULTIPLIER: Final = 12.0
TRAINING_ACTIVATION_MULTIPLIER: Final = 12.0
RESEARCH_TEMPORARY_BASE_BYTES: Final = 64 * MIB
# libproc flavor + struct size for the current-RSS read on macOS.
_PROC_PIDTASKINFO: Final = 4
_PROC_PIDTASKINFO_SIZE: Final = 136
RESEARCH_IMAGE_PREPROCESS_BYTES: Final = 8 * MIB

T = TypeVar("T")


class TrainingMode(StrEnum):
    """Fixed training/evaluation mode included in the resource budget."""

    INFERENCE = "inference"
    LORA_TRAINING = "lora_training"
    FULL_TRAINING = "full_training"
    DPO_TRAINING = "dpo_training"
    GRPO_TRAINING = "grpo_training"

    @property
    def is_training(self) -> bool:
        """True for any mode that allocates optimizer states."""

        return self is not TrainingMode.INFERENCE

    @property
    def uses_reference_model_copy(self) -> bool:
        """True for preference/RL modes that keep a frozen reference model."""

        return self in {TrainingMode.DPO_TRAINING, TrainingMode.GRPO_TRAINING}


class ResearchPreflightError(RuntimeError):
    """A research resource plan breached headroom/Stop reserve or disk quota."""

    code: str = "research_preflight_error"

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        required_bytes: int,
        available_bytes: int,
        largest_consumer: str,
        stop_path_reserve_bytes: int,
        guidance: str,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.stage = stage
        self.required_bytes = required_bytes
        self.available_bytes = available_bytes
        self.overflow_bytes = max(0, required_bytes - available_bytes)
        self.largest_consumer = largest_consumer
        self.stop_path_reserve_bytes = stop_path_reserve_bytes
        self.guidance = guidance

    def to_dict(self) -> dict[str, object]:
        """JSON-safe failure description for trace/UI."""

        return {
            "error_code": self.code,
            "stage": self.stage,
            "required_bytes": self.required_bytes,
            "available_bytes": self.available_bytes,
            "overflow_bytes": self.overflow_bytes,
            "largest_consumer": self.largest_consumer,
            "stop_path_reserve_bytes": self.stop_path_reserve_bytes,
            "guidance": self.guidance,
            "message": self.message,
        }


class ResearchResourceEnvelope(StrictModel):
    """Declared memory/disk envelope including OS/UI and native Stop reserves."""

    profile_id: str = Field(default="research-default", min_length=1, max_length=64)
    device_label: str = Field(
        default="apple-silicon-48gb-like-envelope", min_length=1, max_length=128
    )
    total_memory_bytes: int = Field(default=48 * GIB, ge=1)
    os_and_ui_headroom_bytes: int = Field(default=8 * GIB, ge=0)
    stop_path_reserve_bytes: int = Field(default=256 * MIB, ge=0)
    safety_margin_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    disk_quota_bytes: int = Field(default=16 * GIB, ge=0)

    @property
    def safety_margin_bytes(self) -> int:
        """Rounded-up safety margin reserved outside the research plan."""

        return math.ceil(self.total_memory_bytes * self.safety_margin_ratio)

    @property
    def available_for_research_bytes(self) -> int:
        """Bytes that may be committed without touching reserves."""

        remaining = (
            self.total_memory_bytes
            - self.os_and_ui_headroom_bytes
            - self.stop_path_reserve_bytes
            - self.safety_margin_bytes
        )
        return max(0, remaining)

    @property
    def stop_reserve_meets_floor(self) -> bool:
        """Whether the independent Stop-path reserve meets the minimum floor."""

        return self.stop_path_reserve_bytes >= STOP_PATH_FLOOR_BYTES


def default_research_envelope() -> ResearchResourceEnvelope:
    """Default research envelope with explicit OS/UI and Stop reserves."""

    return ResearchResourceEnvelope()


class ResearchResourceRequest(StrictModel):
    """Fixed workload configuration budgeted before any allocation."""

    envelope: ResearchResourceEnvelope = Field(default_factory=default_research_envelope)
    model_parameters: int = Field(default=40_000, ge=1, le=10**13)
    layers: int = Field(default=2, ge=1, le=512)
    kv_heads: int = Field(default=4, ge=1, le=256)
    head_dim: int = Field(default=8, ge=8, le=1_024)
    hidden_size: int = Field(default=32, ge=8, le=65_536)
    vocab_size: int = Field(default=262, ge=1, le=2_000_000)
    context_len: int = Field(default=128, ge=1, le=4_000_000)
    num_images: int = Field(default=0, ge=0, le=64)
    image_tokens_per_image: int = Field(default=0, ge=0, le=1_000_000)
    num_candidates: int = Field(default=1, ge=1, le=64)
    concurrency: int = Field(default=1, ge=1, le=32)
    dtype: ResearchDtype = ResearchDtype.FLOAT64
    training_mode: TrainingMode = TrainingMode.INFERENCE
    trainable_parameter_count: int | None = Field(default=None, ge=0, le=10**13)
    lora_rank: int = Field(default=0, ge=0, le=512)
    lora_target_projections: int = Field(default=0, ge=0, le=256)
    lora_parameter_count: int | None = Field(default=None, ge=0, le=10**13)

    @model_validator(mode="after")
    def _workload_is_coherent(self) -> Self:
        if self.num_images > 0 and self.image_tokens_per_image <= 0:
            raise ValueError("num_images > 0 requires image_tokens_per_image > 0")
        if self.training_mode is TrainingMode.LORA_TRAINING:
            has_explicit = (
                self.trainable_parameter_count is not None
                and self.trainable_parameter_count > 0
            )
            has_lora_spec = (
                self.lora_parameter_count is not None and self.lora_parameter_count > 0
            ) or (self.lora_rank > 0 and self.lora_target_projections > 0)
            if not (has_explicit or has_lora_spec):
                raise ValueError(
                    "lora_training requires explicit trainable_parameter_count, "
                    "lora_parameter_count, or lora_rank + lora_target_projections"
                )
        return self

    @property
    def effective_context_tokens(self) -> int:
        """Text context tokens plus image tokens per candidate sequence."""

        return self.context_len + self.num_images * self.image_tokens_per_image

    @property
    def effective_sequence_slots(self) -> int:
        """Concurrency multiplied by candidate fan-out."""

        return self.concurrency * max(1, self.num_candidates)


class ResearchResourcePlan(StrictModel):
    """Deterministic byte breakdown and fit decision for one research request."""

    api_version: str = PREFLIGHT_API_VERSION
    profile_id: str
    total_memory_bytes: int = Field(ge=1)
    available_bytes: int = Field(ge=0)
    os_and_ui_headroom_bytes: int = Field(ge=0)
    stop_path_reserve_bytes: int = Field(ge=0)
    safety_margin_bytes: int = Field(ge=0)
    weights_bytes: int = Field(ge=0)
    kv_cache_bytes: int = Field(ge=0)
    activations_bytes: int = Field(ge=0)
    optimizer_states_bytes: int = Field(ge=0)
    temporaries_bytes: int = Field(ge=0)
    committed_bytes: int = Field(ge=0)
    headroom_bytes: int = Field(ge=0)
    disk_footprint_bytes: int = Field(ge=0)
    disk_quota_bytes: int = Field(ge=0)
    largest_consumer: str = Field(min_length=1, max_length=64)
    effective_context_tokens: int = Field(ge=1)
    effective_sequence_slots: int = Field(ge=1)
    training_mode: TrainingMode
    dtype: ResearchDtype
    stop_reserve_ok: bool
    fits: bool
    disk_fits: bool
    warnings: tuple[str, ...] = Field(default_factory=tuple)

    @property
    def overflow_bytes(self) -> int:
        """Bytes by which the plan exceeds the available research budget."""

        return max(0, self.committed_bytes - self.available_bytes)

    @property
    def peak_ceiling_bytes(self) -> int:
        """Absolute measured-peak ceiling preserving OS/UI and Stop reserves."""

        return max(
            0,
            self.total_memory_bytes
            - self.os_and_ui_headroom_bytes
            - self.stop_path_reserve_bytes,
        )

    def component_bytes(self) -> dict[str, int]:
        """Committed memory components, largest first."""

        components = {
            "weights": self.weights_bytes,
            "kv_cache": self.kv_cache_bytes,
            "activations": self.activations_bytes,
            "optimizer_states": self.optimizer_states_bytes,
            "temporaries": self.temporaries_bytes,
        }
        return dict(sorted(components.items(), key=lambda item: (-item[1], item[0])))


def _resolve_trainable_parameters(request: ResearchResourceRequest) -> int:
    mode = request.training_mode
    if not mode.is_training:
        return 0
    if request.trainable_parameter_count is not None:
        return request.trainable_parameter_count
    if mode is TrainingMode.LORA_TRAINING:
        if request.lora_parameter_count is not None:
            return request.lora_parameter_count
        per_projection = 2 * request.hidden_size * request.lora_rank
        return request.layers * request.lora_target_projections * per_projection
    return request.model_parameters


class ResearchResourcePreflight:
    """Arithmetic preflight planner; no allocation occurs during planning."""

    def __init__(
        self,
        request: ResearchResourceRequest | None = None,
        **workload: Any,
    ) -> None:
        if request is None:
            self._request = ResearchResourceRequest(**workload)
        else:
            if workload:
                raise TypeError(
                    "pass either a ResearchResourceRequest or keyword workload fields"
                )
            self._request = request

    @property
    def request(self) -> ResearchResourceRequest:
        """Workload request being planned."""

        return self._request

    def plan(self) -> ResearchResourcePlan:
        """Compute the byte breakdown without raising."""

        request = self._request
        envelope = request.envelope
        dtype = request.dtype
        bytes_per_element = dtype.bytes_per_element
        effective_tokens = request.effective_context_tokens
        effective_slots = request.effective_sequence_slots
        weights_raw = math.ceil(
            request.model_parameters
            * bytes_per_element
            * (1.0 + RESEARCH_WEIGHT_OVERHEAD_RATIO)
        )
        weights_bytes = weights_raw
        if request.training_mode.uses_reference_model_copy:
            weights_bytes += math.ceil(request.model_parameters * bytes_per_element)
        kv_cache_bytes = math.ceil(
            request.layers
            * 2
            * request.kv_heads
            * request.head_dim
            * effective_tokens
            * effective_slots
            * bytes_per_element
        )
        activation_multiplier = (
            INFERENCE_ACTIVATION_MULTIPLIER
            if not request.training_mode.is_training
            else TRAINING_ACTIVATION_MULTIPLIER * request.layers
        )
        activations_bytes = math.ceil(
            effective_tokens
            * request.hidden_size
            * bytes_per_element
            * activation_multiplier
            * effective_slots
        )
        trainable = _resolve_trainable_parameters(request)
        if request.training_mode.is_training and trainable > 0:
            grad_bytes = max(4, bytes_per_element)
            optimizer_states_bytes = math.ceil(
                trainable * (12 + grad_bytes)
            )
        else:
            optimizer_states_bytes = 0
        logits_workspace_bytes = math.ceil(
            request.vocab_size * bytes_per_element * 4 * effective_slots
        )
        image_preprocess_bytes = (
            request.num_images * RESEARCH_IMAGE_PREPROCESS_BYTES * request.concurrency
        )
        temporaries_bytes = (
            RESEARCH_TEMPORARY_BASE_BYTES
            + logits_workspace_bytes
            + image_preprocess_bytes
        )
        committed = (
            weights_bytes
            + kv_cache_bytes
            + activations_bytes
            + optimizer_states_bytes
            + temporaries_bytes
        )
        available = envelope.available_for_research_bytes
        headroom = max(0, available - committed)
        stop_reserve_ok = envelope.stop_reserve_meets_floor
        fixed_fits = (
            envelope.os_and_ui_headroom_bytes + envelope.stop_path_reserve_bytes
            < envelope.total_memory_bytes
        )
        fits = stop_reserve_ok and fixed_fits and committed <= available
        primary_disk = math.ceil(request.model_parameters * bytes_per_element)
        reference_disk = (
            primary_disk if request.training_mode.uses_reference_model_copy else 0
        )
        checkpoint_copy_disk = primary_disk if request.training_mode.is_training else 0
        optimizer_disk = optimizer_states_bytes if request.training_mode.is_training else 0
        disk_footprint_bytes = (
            primary_disk + reference_disk + checkpoint_copy_disk + optimizer_disk
        )
        disk_fits = disk_footprint_bytes <= envelope.disk_quota_bytes
        components = {
            "weights": weights_bytes,
            "kv_cache": kv_cache_bytes,
            "activations": activations_bytes,
            "optimizer_states": optimizer_states_bytes,
            "temporaries": temporaries_bytes,
        }
        largest_consumer = max(components.items(), key=lambda item: (item[1], item[0]))[0]
        warnings: list[str] = []
        if available > 0 and committed > available * 0.9:
            warnings.append(
                "research plan commits more than 90% of available memory headroom"
            )
        if envelope.disk_quota_bytes > 0 and disk_footprint_bytes > envelope.disk_quota_bytes * 0.9:
            warnings.append("research disk footprint uses more than 90% of the disk quota")
        if request.training_mode.uses_reference_model_copy:
            warnings.append(
                "reference model copy for preference/RL training is included in weights"
            )
        if request.num_candidates > 1:
            warnings.append(
                "candidate fan-out multiplies KV/activation/cache pressure; "
                "prefill prefix sharing does not remove per-candidate suffix cost"
            )
        if not stop_reserve_ok:
            warnings.append(
                "Stop-path reserve is below the minimum "
                f"{STOP_PATH_FLOOR_BYTES} byte floor"
            )
        if not fixed_fits:
            warnings.append("OS/UI headroom plus Stop reserve consume the total envelope")
        return ResearchResourcePlan(
            profile_id=envelope.profile_id,
            total_memory_bytes=envelope.total_memory_bytes,
            available_bytes=available,
            os_and_ui_headroom_bytes=envelope.os_and_ui_headroom_bytes,
            stop_path_reserve_bytes=envelope.stop_path_reserve_bytes,
            safety_margin_bytes=envelope.safety_margin_bytes,
            weights_bytes=weights_bytes,
            kv_cache_bytes=kv_cache_bytes,
            activations_bytes=activations_bytes,
            optimizer_states_bytes=optimizer_states_bytes,
            temporaries_bytes=temporaries_bytes,
            committed_bytes=committed,
            headroom_bytes=headroom,
            disk_footprint_bytes=disk_footprint_bytes,
            disk_quota_bytes=envelope.disk_quota_bytes,
            largest_consumer=largest_consumer,
            effective_context_tokens=effective_tokens,
            effective_sequence_slots=effective_slots,
            training_mode=request.training_mode,
            dtype=dtype,
            stop_reserve_ok=stop_reserve_ok,
            fits=fits,
            disk_fits=disk_fits,
            warnings=tuple(warnings),
        )

    def preflight(self) -> ResearchResourcePlan:
        """Plan and reject any plan that breaches headroom, Stop reserve or disk."""

        plan = self.plan()
        envelope = self._request.envelope
        if not plan.stop_reserve_ok:
            raise ResearchPreflightError(
                "Stop-path reserve is below the mandatory floor",
                stage="envelope",
                required_bytes=STOP_PATH_FLOOR_BYTES,
                available_bytes=envelope.stop_path_reserve_bytes,
                largest_consumer="stop_path_reserve",
                stop_path_reserve_bytes=envelope.stop_path_reserve_bytes,
                guidance=(
                    f"Reserve at least {STOP_PATH_FLOOR_BYTES} bytes for the native "
                    "Stop/Take Over path; research work must never starve emergency control."
                ),
            )
        if not plan.fits:
            raise ResearchPreflightError(
                f"research plan requires {plan.committed_bytes} bytes but only "
                f"{plan.available_bytes} are available after OS/UI, Stop and safety reserves",
                stage="preflight",
                required_bytes=plan.committed_bytes,
                available_bytes=plan.available_bytes,
                largest_consumer=plan.largest_consumer,
                stop_path_reserve_bytes=plan.stop_path_reserve_bytes,
                guidance=(
                    "Reduce context length, candidates, concurrency, model size or "
                    "training mode; never starve OS/UI headroom or the native Stop path."
                ),
            )
        if not plan.disk_fits:
            raise ResearchPreflightError(
                f"research disk footprint {plan.disk_footprint_bytes} bytes exceeds "
                f"quota {plan.disk_quota_bytes} bytes",
                stage="disk",
                required_bytes=plan.disk_footprint_bytes,
                available_bytes=plan.disk_quota_bytes,
                largest_consumer="disk_footprint",
                stop_path_reserve_bytes=plan.stop_path_reserve_bytes,
                guidance=(
                    "Use a cloned checkpoint with lower precision, reduce disk copies, "
                    "or raise the explicit research disk quota before starting."
                ),
            )
        return plan

    def measure(
        self,
        fn: Callable[[], T],
        *,
        enforce_stop_reserve: bool = True,
    ) -> PeakMemoryMeasurement[T]:
        """Preflight, measure a callable's peak, and reject Stop-reserve breach."""

        plan = self.preflight()
        measurement = measure_peak_memory(fn, plan=plan)
        if enforce_stop_reserve and measurement.actual_peak_bytes > plan.peak_ceiling_bytes:
            raise ResearchPreflightError(
                "measured peak would consume OS/UI headroom or the native Stop reserve",
                stage="measured_peak",
                required_bytes=measurement.actual_peak_bytes,
                available_bytes=plan.peak_ceiling_bytes,
                largest_consumer=plan.largest_consumer,
                stop_path_reserve_bytes=plan.stop_path_reserve_bytes,
                guidance=(
                    "Shed optional research tensor recordings and reduce workload before "
                    "retrying; the UI and native Stop path must stay responsive."
                ),
            )
        return measurement


def plan_research_resources(
    request: ResearchResourceRequest | None = None,
    **workload: Any,
) -> ResearchResourcePlan:
    """Non-raising preflight plan helper."""

    return ResearchResourcePreflight(request, **workload).plan()


def preflight_research_resources(
    request: ResearchResourceRequest | None = None,
    **workload: Any,
) -> ResearchResourcePlan:
    """Raising preflight helper (see :meth:`ResearchResourcePreflight.preflight`)."""

    return ResearchResourcePreflight(request, **workload).preflight()


@functools.lru_cache(maxsize=1)
def _darwin_proc_pidinfo() -> Any | None:
    """Resolve libproc's ``proc_pidinfo`` once, or None when it is unavailable."""

    try:
        import ctypes
    except ImportError:  # pragma: no cover - ctypes ships with CPython
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        entry = libc.proc_pidinfo
    except (OSError, AttributeError):  # pragma: no cover - non-Darwin libc
        return None
    entry.restype = ctypes.c_int
    entry.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    return entry


def _darwin_resident_bytes() -> int | None:
    """Current RSS on macOS, where ``/proc`` does not exist.

    ``PROC_PIDTASKINFO`` starts with ``pti_virtual_size`` then
    ``pti_resident_size``, both ``uint64``; that prefix is stable ABI, so a short
    write that still covers the first sixteen bytes is usable.
    """

    entry = _darwin_proc_pidinfo()
    if entry is None:
        return None
    import ctypes

    buffer = ctypes.create_string_buffer(_PROC_PIDTASKINFO_SIZE)
    try:
        written = int(
            entry(
                os.getpid(),
                _PROC_PIDTASKINFO,
                0,
                buffer,
                _PROC_PIDTASKINFO_SIZE,
            )
        )
    except OSError:  # pragma: no cover - defensive
        return None
    if written < 16:
        return None
    return int.from_bytes(buffer.raw[8:16], sys.byteorder)


def _read_current_rss_bytes() -> int | None:
    """Current resident set size, or None when no cheap source exists."""

    if platform.system().lower() == "darwin":
        return _darwin_resident_bytes()
    statm = Path("/proc/self/statm")
    try:
        fields = statm.read_text(encoding="ascii").split()
        if len(fields) < 2:
            return None
        pages = int(fields[1])
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size)
    except (OSError, ValueError, AttributeError):
        return None


def _apple_silicon_real_model_runtime_present() -> bool:
    """True only when this host can actually run real MLX/MPS open-weight models.

    Being on Apple Silicon is not evidence on its own: without an importable MLX or
    torch+transformers runtime, real unified-memory behavior stays unmeasured here
    and the limitation must still be reported.
    """

    if platform.system().lower() != "darwin":
        return False
    if platform.machine().lower() not in {"arm64", "aarch64"}:
        return False

    def installed(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):  # pragma: no cover - broken namespace pkg
            return False

    return installed("mlx") or (installed("torch") and installed("transformers"))


def _hardware_label() -> tuple[str, tuple[str, ...]]:
    system = platform.system() or "unknown"
    machine = platform.machine() or "unknown"
    cpu_count = os.cpu_count() or 0
    total_ram_bytes: int | None = None
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        page_count = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and page_count > 0:
            total_ram_bytes = int(page_size * page_count)
    except (ValueError, OSError, AttributeError):
        total_ram_bytes = None
    ram_label = (
        f", total_ram={total_ram_bytes / GIB:.1f}GiB"
        if total_ram_bytes is not None
        else ""
    )
    label = f"{system.lower()}-{machine.lower()}, cpus={cpu_count}{ram_label}"
    limitations: list[str] = [
        "tracemalloc covers Python allocations only; native/torch/MLX/MPS/GPU "
        "allocations are not captured",
        "RSS is sampled at a 2 ms interval plus process-lifetime ru_maxrss; "
        "sub-millisecond spikes and GPU memory are not measured here",
        "never infer Apple-silicon unified memory pressure from a linux-x64 measurement",
    ]
    if not _apple_silicon_real_model_runtime_present():
        limitations.append(
            "real open-weight MLX/MPS memory behavior on Apple Silicon is unverified "
            "on this host"
        )
    return label, tuple(limitations)


@dataclass(frozen=True)
class PeakMemoryMeasurement(Generic[T]):
    """Measured peak memory plus planned/actual comparison and honest limits."""

    result: T
    planned_peak_bytes: int | None
    actual_peak_bytes: int
    tracemalloc_before_bytes: int
    tracemalloc_peak_bytes: int
    tracemalloc_peak_delta_bytes: int
    rss_before_bytes: int | None
    rss_after_bytes: int | None
    rss_peak_bytes: int | None
    rss_peak_delta_bytes: int | None
    rss_lifetime_high_water_bytes: int | None
    method: str
    hardware: str
    limitations: tuple[str, ...]
    within_plan: bool | None
    within_stop_reserve: bool | None
    peak_ceiling_bytes: int | None

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe measurement summary (excludes the arbitrary callable result)."""

        return {
            "planned_peak_bytes": self.planned_peak_bytes,
            "actual_peak_bytes": self.actual_peak_bytes,
            "tracemalloc_before_bytes": self.tracemalloc_before_bytes,
            "tracemalloc_peak_bytes": self.tracemalloc_peak_bytes,
            "tracemalloc_peak_delta_bytes": self.tracemalloc_peak_delta_bytes,
            "rss_before_bytes": self.rss_before_bytes,
            "rss_after_bytes": self.rss_after_bytes,
            "rss_peak_bytes": self.rss_peak_bytes,
            "rss_peak_delta_bytes": self.rss_peak_delta_bytes,
            "rss_lifetime_high_water_bytes": self.rss_lifetime_high_water_bytes,
            "method": self.method,
            "hardware": self.hardware,
            "limitations": list(self.limitations),
            "within_plan": self.within_plan,
            "within_stop_reserve": self.within_stop_reserve,
            "peak_ceiling_bytes": self.peak_ceiling_bytes,
        }


def _rss_high_water_bytes() -> int | None:
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
    except (OSError, ValueError):
        return None
    rss = int(usage.ru_maxrss)
    # macOS reports bytes; Linux reports kilobytes.
    if platform.system().lower() == "darwin":
        return rss
    return rss * 1024


def measure_peak_memory(
    fn: Callable[[], T],
    *,
    planned_bytes: int | None = None,
    plan: ResearchResourcePlan | None = None,
    request: ResearchResourceRequest | None = None,
) -> PeakMemoryMeasurement[T]:
    """Run ``fn`` while sampling tracemalloc and RSS delta peaks."""

    if plan is None and request is not None:
        plan = ResearchResourcePreflight(request).plan()
    if plan is not None:
        if planned_bytes is None:
            planned_bytes = plan.committed_bytes
        ceiling: int | None = plan.peak_ceiling_bytes
    else:
        ceiling = None
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        before_current, _ = tracemalloc.get_traced_memory()
        rss_before = _read_current_rss_bytes()
        rss_peak = rss_before
        stop_event = threading.Event()
        sampler: threading.Thread | None = None

        def sample_rss() -> None:
            nonlocal rss_peak
            while not stop_event.is_set():
                current = _read_current_rss_bytes()
                if current is not None and (rss_peak is None or current > rss_peak):
                    rss_peak = current
                stop_event.wait(0.002)

        if rss_before is not None:
            sampler = threading.Thread(target=sample_rss, name="pip-rss-sampler", daemon=True)
            sampler.start()
        try:
            result = fn()
            rss_after = _read_current_rss_bytes()
            if rss_after is not None and (rss_peak is None or rss_after > rss_peak):
                rss_peak = rss_after
        finally:
            stop_event.set()
            if sampler is not None:
                sampler.join(timeout=0.1)
        _after_current, traced_peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    tracemalloc_peak_delta = max(0, traced_peak - before_current)
    rss_peak_delta = (
        None
        if rss_peak is None or rss_before is None
        else max(0, rss_peak - rss_before)
    )
    actual_peak = max(
        tracemalloc_peak_delta,
        0 if rss_peak_delta is None else rss_peak_delta,
    )
    hardware, limitations = _hardware_label()
    within_plan = None if planned_bytes is None else actual_peak <= planned_bytes
    within_stop = None if ceiling is None else actual_peak <= ceiling
    return PeakMemoryMeasurement(
        result=result,
        planned_peak_bytes=planned_bytes,
        actual_peak_bytes=actual_peak,
        tracemalloc_before_bytes=before_current,
        tracemalloc_peak_bytes=traced_peak,
        tracemalloc_peak_delta_bytes=tracemalloc_peak_delta,
        rss_before_bytes=rss_before,
        rss_after_bytes=rss_after,
        rss_peak_bytes=rss_peak,
        rss_peak_delta_bytes=rss_peak_delta,
        rss_lifetime_high_water_bytes=_rss_high_water_bytes(),
        method="tracemalloc_peak_delta + 2ms_rss_delta_sampler",
        hardware=hardware,
        limitations=limitations,
        within_plan=within_plan,
        within_stop_reserve=within_stop,
        peak_ceiling_bytes=ceiling,
    )


class PeakMemoryComparison(StrictModel):
    """Compact planned-vs-actual peak record for evidence export."""

    planned_peak_bytes: int | None
    actual_peak_bytes: int = Field(ge=0)
    delta_bytes: int | None
    within_plan: bool | None
    peak_ceiling_bytes: int
    within_stop_reserve: bool
    hardware: str
    limitations: tuple[str, ...]
    detail: str = Field(min_length=1, max_length=1_200)


def compare_peak_to_plan(
    plan: ResearchResourcePlan, measurement: PeakMemoryMeasurement[Any]
) -> PeakMemoryComparison:
    """Compare a measured peak against a planned budget envelope."""

    within_stop = measurement.actual_peak_bytes <= plan.peak_ceiling_bytes
    within_plan = measurement.actual_peak_bytes <= plan.committed_bytes
    delta = measurement.actual_peak_bytes - plan.committed_bytes
    detail = (
        f"planned={plan.committed_bytes} bytes actual_peak={measurement.actual_peak_bytes} "
        f"bytes delta={delta} within_plan={within_plan} "
        f"within_stop_reserve={within_stop} hardware=({measurement.hardware})"
    )
    return PeakMemoryComparison(
        planned_peak_bytes=plan.committed_bytes,
        actual_peak_bytes=measurement.actual_peak_bytes,
        delta_bytes=delta,
        within_plan=within_plan,
        peak_ceiling_bytes=plan.peak_ceiling_bytes,
        within_stop_reserve=within_stop,
        hardware=measurement.hardware,
        limitations=measurement.limitations,
        detail=detail,
    )


def assert_measured_peak(
    plan: ResearchResourcePlan, measured_peak_bytes: int
) -> None:
    """Reject a measured peak that consumes OS/UI headroom or Stop reserve."""

    if measured_peak_bytes > plan.peak_ceiling_bytes:
        raise ResearchPreflightError(
            "measured peak exceeds the OS/UI + native Stop reserve ceiling",
            stage="measured_peak",
            required_bytes=measured_peak_bytes,
            available_bytes=plan.peak_ceiling_bytes,
            largest_consumer=plan.largest_consumer,
            stop_path_reserve_bytes=plan.stop_path_reserve_bytes,
            guidance=(
                "Shed optional tensor recordings and reduce context/candidates/concurrency "
                "before the next run; Stop and the UI must remain responsive."
            ),
        )


__all__ = [
    "INFERENCE_ACTIVATION_MULTIPLIER",
    "PREFLIGHT_API_VERSION",
    "RESEARCH_IMAGE_PREPROCESS_BYTES",
    "RESEARCH_TEMPORARY_BASE_BYTES",
    "RESEARCH_WEIGHT_OVERHEAD_RATIO",
    "TRAINING_ACTIVATION_MULTIPLIER",
    "PeakMemoryComparison",
    "PeakMemoryMeasurement",
    "ResearchPreflightError",
    "ResearchResourceEnvelope",
    "ResearchResourcePlan",
    "ResearchResourcePreflight",
    "ResearchResourceRequest",
    "TrainingMode",
    "assert_measured_peak",
    "compare_peak_to_plan",
    "default_research_envelope",
    "measure_peak_memory",
    "plan_research_resources",
    "preflight_research_resources",
]
