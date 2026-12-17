"""48 GB unified-memory lease coordinator for hybrid Ollama + MLX workloads.

Reuses :class:`pip_core.models.memory_budget.MemoryBudgetEnvelope` (48 GiB total,
8 GiB OS/UI reserve, 256 MiB Stop-path reserve, 5% safety margin = ~37.35 GiB
usable model budget) to coordinate concurrent Ollama models and Apple-Silicon
MLX allocations without starving macOS or freezing the chat daemon.

Before granting a heavy MLX lease, the manager queries Ollama's active resident
models (``GET /api/ps``) and the MLX worker's Metal memory counters
(``mx.get_active_memory()`` / ``mx.get_peak_memory()``). If Ollama + MLX would
exceed ``available_for_model_bytes``, it automatically requests Ollama to unload
idle models via ``POST /api/generate`` with ``keep_alive: 0``. If the workload
still cannot fit (or exceeds the usable model budget on its own), it fails closed
with a structured :class:`MemoryPressureError` carrying the full budget breakdown.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import math
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from pip_chat.contracts import is_loopback_host, parse_base_url
from pip_chat.errors import ChatError
from pip_core.models.errors import MemoryPressureError as CoreMemoryPressureError
from pip_core.models.memory_budget import (
    APPLE_SILICON_48GB_BYTES,
    GIB,
    MIB,
    STOP_PATH_FLOOR_BYTES,
    MemoryBudgetEnvelope,
    default_48gb_envelope,
)

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_TIMEOUT_S = 5.0
DEFAULT_MLX_KV_OVERHEAD_BYTES = 512 * MIB
DEFAULT_MLX_OVERHEAD_RATIO = 0.12
DEFAULT_UNKNOWN_MODEL_ESTIMATE_BYTES = 2 * GIB
MAX_OLLAMA_RESPONSE_BYTES = 2 * 1024 * 1024


class MemoryPressureError(CoreMemoryPressureError, ChatError):
    """Structured fail-closed memory-budget rejection for Ollama + MLX leases.

    Inherits from both :class:`pip_core.models.errors.MemoryPressureError` and
    :class:`pip_chat.errors.ChatError` so both ``pip_core`` callers and
    :class:`pip_chat.agent_loop.ChatAgentLoop` handle it as a typed failure.
    """

    def __init__(
        self,
        *,
        stage: Literal["preflight", "measured_peak", "envelope"],
        required_bytes: int,
        available_bytes: int,
        largest_consumer: str,
        stop_path_reserve_bytes: int,
        guidance: str,
        budget_breakdown: dict[str, Any] | None = None,
    ) -> None:
        CoreMemoryPressureError.__init__(
            self,
            stage=stage,
            required_bytes=required_bytes,
            available_bytes=available_bytes,
            largest_consumer=largest_consumer,
            stop_path_reserve_bytes=stop_path_reserve_bytes,
            guidance=guidance,
        )
        self.budget_breakdown: dict[str, Any] = dict(budget_breakdown or {})
        self.details["budget_breakdown"] = self.budget_breakdown

    def to_dict(self) -> dict[str, object]:
        payload = CoreMemoryPressureError.to_dict(self)
        payload["code"] = self.code
        payload["budget_breakdown"] = dict(self.budget_breakdown)
        return payload


# MARK: - Telemetry & lease records


@dataclass(frozen=True)
class OllamaLoadedModel:
    """One model currently reported as resident by Ollama ``GET /api/ps``."""

    name: str
    size_bytes: int = 0
    size_vram_bytes: int = 0
    expires_at: str | None = None

    @property
    def resident_bytes(self) -> int:
        """Conservative unified-memory footprint on Apple Silicon."""

        return max(self.size_bytes, self.size_vram_bytes, 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size_bytes": self.size_bytes,
            "size_vram_bytes": self.size_vram_bytes,
            "resident_bytes": self.resident_bytes,
            "expires_at": self.expires_at,
        }


@dataclass(frozen=True)
class MlxMemorySnapshot:
    """Point-in-time MLX Metal allocation counters."""

    active_bytes: int = 0
    peak_bytes: int = 0
    cache_bytes: int = 0
    loaded_model_id: str | None = None
    available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_bytes": self.active_bytes,
            "peak_bytes": self.peak_bytes,
            "cache_bytes": self.cache_bytes,
            "loaded_model_id": self.loaded_model_id,
            "available": self.available,
        }


@dataclass(frozen=True)
class MemoryLeaseRecord:
    """An active memory lease granted by :class:`MemoryLeaseManager`."""

    lease_id: str
    owner: str
    model_id: str
    estimated_bytes: int
    acquired_at_monotonic: float
    evicted_ollama_models: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "owner": self.owner,
            "model_id": self.model_id,
            "estimated_bytes": self.estimated_bytes,
            "evicted_ollama_models": list(self.evicted_ollama_models),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MemoryBudgetSnapshot:
    """Complete live unified-memory snapshot for telemetry, UI gauges, and errors."""

    profile_id: str
    total_unified_bytes: int
    os_and_ui_reserve_bytes: int
    stop_path_reserve_bytes: int
    safety_margin_bytes: int
    available_for_model_bytes: int
    ollama_loaded_bytes: int
    ollama_models: tuple[OllamaLoadedModel, ...]
    mlx_active_bytes: int
    mlx_peak_bytes: int
    mlx_cache_bytes: int
    mlx_loaded_model_id: str | None
    leased_bytes: int
    committed_bytes: int
    headroom_bytes: int
    active_leases: tuple[MemoryLeaseRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "total_unified_bytes": self.total_unified_bytes,
            "os_and_ui_reserve_bytes": self.os_and_ui_reserve_bytes,
            "stop_path_reserve_bytes": self.stop_path_reserve_bytes,
            "safety_margin_bytes": self.safety_margin_bytes,
            "available_for_model_bytes": self.available_for_model_bytes,
            "ollama_loaded_bytes": self.ollama_loaded_bytes,
            "ollama_models": [model.to_dict() for model in self.ollama_models],
            "mlx_active_bytes": self.mlx_active_bytes,
            "mlx_peak_bytes": self.mlx_peak_bytes,
            "mlx_cache_bytes": self.mlx_cache_bytes,
            "mlx_loaded_model_id": self.mlx_loaded_model_id,
            "leased_bytes": self.leased_bytes,
            "committed_bytes": self.committed_bytes,
            "headroom_bytes": self.headroom_bytes,
            "active_leases": [lease.to_dict() for lease in self.active_leases],
        }


# MARK: - Ollama control seam


class OllamaControl(Protocol):
    """Abstraction over Ollama's local ``/api/ps`` and ``/api/generate`` endpoints."""

    def list_loaded_models(self) -> list[OllamaLoadedModel]: ...

    def unload_model(self, model_name: str) -> bool: ...


def normalize_ollama_root(base_url: str) -> str:
    """Resolve an Ollama root URL (stripping ``/v1``) and enforce loopback only."""

    trimmed = base_url.strip().rstrip("/")
    scheme, host, port, path = parse_base_url(trimmed)
    if not is_loopback_host(host):
        raise ValueError(f"Ollama control endpoint must be loopback, got {host!r}")
    if path.endswith("/v1"):
        path = path[: -len("/v1")]
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    return f"{scheme}://{netloc}{path}"


class HttpOllamaControl:
    """Loopback HTTP client for Ollama ``GET /api/ps`` and ``keep_alive: 0`` eviction."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        *,
        timeout_s: float = DEFAULT_OLLAMA_TIMEOUT_S,
    ) -> None:
        self._root_url = normalize_ollama_root(base_url)
        self._timeout_s = timeout_s

    @property
    def root_url(self) -> str:
        return self._root_url

    def list_loaded_models(self) -> list[OllamaLoadedModel]:
        url = f"{self._root_url}/api/ps"
        request = urllib.request.Request(
            url,
            headers={"Accept": "application/json", "User-Agent": "PipMemoryLease/0.1"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                raw = response.read(MAX_OLLAMA_RESPONSE_BYTES)
        except (urllib.error.URLError, OSError, TimeoutError):
            return []
        try:
            payload = json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            return []
        if not isinstance(payload, dict):
            return []
        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            return []

        models: list[OllamaLoadedModel] = []
        for entry in raw_models:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name") or entry.get("model")
            if not isinstance(name, str) or not name:
                continue
            size = _non_negative_int(entry.get("size"))
            size_vram = _non_negative_int(entry.get("size_vram"))
            expires = entry.get("expires_at")
            models.append(
                OllamaLoadedModel(
                    name=name,
                    size_bytes=size,
                    size_vram_bytes=size_vram,
                    expires_at=expires if isinstance(expires, str) else None,
                )
            )
        return models

    def unload_model(self, model_name: str) -> bool:
        url = f"{self._root_url}/api/generate"
        body = json.dumps(
            {"model": model_name, "keep_alive": 0},
            ensure_ascii=False,
        ).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "PipMemoryLease/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                response.read(MAX_OLLAMA_RESPONSE_BYTES)
                status = getattr(response, "status", 200)
                return 200 <= int(status) < 300
        except (urllib.error.URLError, OSError, TimeoutError):
            return False


# MARK: - MLX memory probe & workload size estimation


def probe_local_mlx_memory() -> MlxMemorySnapshot:
    """Read Metal memory counters directly from ``mlx.core`` when installed."""

    try:
        mx: Any = importlib.import_module("mlx.core")
    except Exception:
        return MlxMemorySnapshot(available=False)

    def _call_int(name: str) -> int:
        fn = getattr(mx, name, None)
        if fn is None:
            return 0
        try:
            return max(0, int(fn()))
        except Exception:
            return 0

    return MlxMemorySnapshot(
        active_bytes=_call_int("get_active_memory"),
        peak_bytes=_call_int("get_peak_memory"),
        cache_bytes=_call_int("get_cache_memory"),
        available=True,
    )


def estimate_mlx_workload_bytes(
    weight_bytes: int,
    *,
    kv_cache_bytes: int = DEFAULT_MLX_KV_OVERHEAD_BYTES,
    overhead_ratio: float = DEFAULT_MLX_OVERHEAD_RATIO,
) -> int:
    """Convert checkpoint weight bytes into a conservative runtime memory estimate."""

    if weight_bytes < 0:
        raise ValueError("weight_bytes must be non-negative")
    if kv_cache_bytes < 0:
        raise ValueError("kv_cache_bytes must be non-negative")
    if overhead_ratio < 0:
        raise ValueError("overhead_ratio must be non-negative")
    return math.ceil(weight_bytes * (1.0 + overhead_ratio)) + kv_cache_bytes


def measure_checkpoint_weight_bytes(checkpoint_dir: Path) -> int:
    """Sum on-disk weight file sizes in a local checkpoint directory (resolving symlinks)."""

    if not checkpoint_dir.exists() or not checkpoint_dir.is_dir():
        return 0
    total = 0
    seen_inodes: set[tuple[int, int]] = set()
    for pattern in ("*.safetensors", "*.npz", "*.bin", "*.gguf"):
        for path in checkpoint_dir.glob(pattern):
            try:
                resolved = path.resolve(strict=True)
                stat = resolved.stat()
            except OSError:
                continue
            key = (stat.st_dev, stat.st_ino)
            if key in seen_inodes:
                continue
            seen_inodes.add(key)
            total += stat.st_size
    return total


def estimate_model_bytes(
    model_id: str,
    *,
    checkpoint_path: Path | None = None,
    kv_cache_bytes: int = DEFAULT_MLX_KV_OVERHEAD_BYTES,
    overhead_ratio: float = DEFAULT_MLX_OVERHEAD_RATIO,
    default_bytes: int = DEFAULT_UNKNOWN_MODEL_ESTIMATE_BYTES,
) -> int:
    """Estimate unified-memory bytes needed to load and run an MLX model."""

    candidate = checkpoint_path
    if candidate is None and model_id:
        direct = Path(model_id).expanduser()
        if direct.is_dir():
            candidate = direct
    if candidate is not None:
        weight_bytes = measure_checkpoint_weight_bytes(candidate)
        if weight_bytes > 0:
            return estimate_mlx_workload_bytes(
                weight_bytes,
                kv_cache_bytes=kv_cache_bytes,
                overhead_ratio=overhead_ratio,
            )
    return default_bytes


# MARK: - Lease manager


class MemoryLeaseManager:
    """Thread-safe 48 GB unified-memory lease coordinator for Ollama and MLX."""

    def __init__(
        self,
        envelope: MemoryBudgetEnvelope | None = None,
        *,
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        ollama_control: OllamaControl | None = None,
        mlx_stats_provider: Callable[[], MlxMemorySnapshot] | None = None,
        on_release_idle_mlx: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._envelope = envelope if envelope is not None else default_48gb_envelope()
        self._ollama: OllamaControl = (
            ollama_control
            if ollama_control is not None
            else HttpOllamaControl(ollama_base_url)
        )
        self._mlx_stats_provider = mlx_stats_provider or probe_local_mlx_memory
        self._on_release_idle_mlx = on_release_idle_mlx
        self._clock = clock
        self._lock = threading.RLock()
        self._leases: dict[str, MemoryLeaseRecord] = {}

    @property
    def envelope(self) -> MemoryBudgetEnvelope:
        return self._envelope

    @property
    def available_for_model_bytes(self) -> int:
        return self._envelope.available_for_model_bytes

    def set_mlx_stats_provider(
        self,
        provider: Callable[[], MlxMemorySnapshot] | None,
        *,
        on_release_idle_mlx: Callable[[], None] | None = None,
    ) -> None:
        """Attach or update the live MLX worker telemetry / unload callbacks."""

        with self._lock:
            self._mlx_stats_provider = provider or probe_local_mlx_memory
            if on_release_idle_mlx is not None:
                self._on_release_idle_mlx = on_release_idle_mlx

    def active_leases(self) -> list[MemoryLeaseRecord]:
        with self._lock:
            return list(self._leases.values())

    def snapshot(self) -> MemoryBudgetSnapshot:
        """Compute the live unified-memory breakdown across reserves, Ollama, and MLX."""

        with self._lock:
            ollama_models = tuple(self._ollama.list_loaded_models())
            mlx_stats = self._safe_mlx_stats()
            leases = tuple(self._leases.values())
            return self._build_snapshot(ollama_models, mlx_stats, leases)

    def acquire(
        self,
        *,
        owner: str,
        model_id: str,
        estimated_bytes: int,
        allow_ollama_eviction: bool = True,
        evict_idle_mlx: bool = True,
        reuse_existing_model: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryLeaseRecord:
        """Reserve memory inside the unified-memory budget or fail closed.

        Automatically evicts resident Ollama models (``keep_alive: 0``) when
        Ollama + MLX together would exceed ``available_for_model_bytes`` and
        eviction can bring the total back inside budget. If the requested
        workload exceeds budget on its own, Ollama is left untouched and
        :class:`MemoryPressureError` is raised immediately.
        """

        if estimated_bytes < 0:
            raise ValueError("estimated_bytes must be non-negative")
        if self._envelope.stop_path_reserve_bytes < STOP_PATH_FLOOR_BYTES:
            raise MemoryPressureError(
                stage="envelope",
                required_bytes=self._envelope.stop_path_reserve_bytes,
                available_bytes=STOP_PATH_FLOOR_BYTES,
                largest_consumer="stop_path_reserve",
                stop_path_reserve_bytes=self._envelope.stop_path_reserve_bytes,
                guidance=(
                    f"Reserve at least {STOP_PATH_FLOOR_BYTES} bytes for the "
                    "independent Stop/Take Over path."
                ),
                budget_breakdown={
                    "profile_id": self._envelope.profile_id,
                    "total_unified_bytes": self._envelope.total_unified_bytes,
                    "stop_path_reserve_bytes": self._envelope.stop_path_reserve_bytes,
                    "stop_path_floor_bytes": STOP_PATH_FLOOR_BYTES,
                },
            )

        with self._lock:
            ollama_models = list(self._ollama.list_loaded_models())
            mlx_stats = self._safe_mlx_stats()
            available = self._envelope.available_for_model_bytes

            # If a different MLX model sits resident in the worker with no active
            # leases holding it, ask the worker to release it before accounting.
            if (
                evict_idle_mlx
                and self._on_release_idle_mlx is not None
                and not self._leases
                and mlx_stats.active_bytes > 0
                and mlx_stats.loaded_model_id
                and mlx_stats.loaded_model_id != model_id
            ):
                self._on_release_idle_mlx()
                mlx_stats = self._safe_mlx_stats()

            current_mlx_bytes, incremental_bytes = self._compute_mlx_requirement(
                model_id=model_id,
                estimated_bytes=estimated_bytes,
                mlx_stats=mlx_stats,
                reuse_existing_model=reuse_existing_model,
            )
            mlx_total_after = current_mlx_bytes + incremental_bytes
            ollama_bytes = sum(model.resident_bytes for model in ollama_models)
            evicted_names: list[str] = []

            # Fail closed immediately without touching Ollama if MLX alone exceeds budget.
            if mlx_total_after > available:
                self._raise_pressure_error(
                    requested_bytes=estimated_bytes,
                    incremental_bytes=incremental_bytes,
                    current_mlx_bytes=current_mlx_bytes,
                    ollama_models=ollama_models,
                    mlx_stats=mlx_stats,
                    evicted_names=evicted_names,
                )

            # Evict resident Ollama models (largest first) if Ollama + MLX overflows.
            if (
                ollama_bytes + mlx_total_after > available
                and allow_ollama_eviction
                and ollama_models
            ):
                needed_to_free = (ollama_bytes + mlx_total_after) - available
                freed_estimate = 0
                ordered = sorted(
                    ollama_models,
                    key=lambda item: (-item.resident_bytes, item.name),
                )
                for candidate in ordered:
                    if freed_estimate >= needed_to_free:
                        break
                    if self._ollama.unload_model(candidate.name):
                        evicted_names.append(candidate.name)
                        freed_estimate += candidate.resident_bytes
                # Re-query Ollama /api/ps to confirm actual remaining resident bytes.
                ollama_models = list(self._ollama.list_loaded_models())
                ollama_bytes = sum(model.resident_bytes for model in ollama_models)

            if ollama_bytes + mlx_total_after > available:
                self._raise_pressure_error(
                    requested_bytes=estimated_bytes,
                    incremental_bytes=incremental_bytes,
                    current_mlx_bytes=current_mlx_bytes,
                    ollama_models=ollama_models,
                    mlx_stats=mlx_stats,
                    evicted_names=evicted_names,
                )

            lease = MemoryLeaseRecord(
                lease_id=uuid.uuid4().hex,
                owner=owner,
                model_id=model_id,
                estimated_bytes=estimated_bytes,
                acquired_at_monotonic=self._clock(),
                evicted_ollama_models=tuple(evicted_names),
                metadata=dict(metadata or {}),
            )
            self._leases[lease.lease_id] = lease
            return lease

    def release(self, lease_id: str) -> bool:
        """Release a previously granted lease."""

        with self._lock:
            return self._leases.pop(lease_id, None) is not None

    @contextlib.contextmanager
    def lease(
        self,
        *,
        owner: str,
        model_id: str,
        estimated_bytes: int,
        allow_ollama_eviction: bool = True,
        evict_idle_mlx: bool = True,
        reuse_existing_model: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[MemoryLeaseRecord]:
        """Context manager that acquires a lease and always releases it on exit."""

        record = self.acquire(
            owner=owner,
            model_id=model_id,
            estimated_bytes=estimated_bytes,
            allow_ollama_eviction=allow_ollama_eviction,
            evict_idle_mlx=evict_idle_mlx,
            reuse_existing_model=reuse_existing_model,
            metadata=metadata,
        )
        try:
            yield record
        finally:
            self.release(record.lease_id)

    def check_measured_peak(self, measured_peak_bytes: int) -> None:
        """Reject a warm-run peak that encroaches on the 256 MiB Stop-path reserve."""

        ceiling = self._envelope.total_unified_bytes - self._envelope.stop_path_reserve_bytes
        if measured_peak_bytes > ceiling:
            snap = self.snapshot()
            breakdown = snap.to_dict()
            breakdown["measured_peak_bytes"] = measured_peak_bytes
            breakdown["peak_ceiling_bytes"] = ceiling
            breakdown["overflow_bytes"] = measured_peak_bytes - ceiling
            raise MemoryPressureError(
                stage="measured_peak",
                required_bytes=measured_peak_bytes,
                available_bytes=ceiling,
                largest_consumer="mlx_peak",
                stop_path_reserve_bytes=self._envelope.stop_path_reserve_bytes,
                guidance=(
                    "Measured Metal peak memory encroached on the 256 MiB Stop/Take Over "
                    "reserve; unload the active model or choose a smaller quantization."
                ),
                budget_breakdown=breakdown,
            )

    # MARK: - Internal accounting

    def _safe_mlx_stats(self) -> MlxMemorySnapshot:
        try:
            return self._mlx_stats_provider()
        except Exception:
            return MlxMemorySnapshot(available=False)

    def _compute_mlx_requirement(
        self,
        *,
        model_id: str,
        estimated_bytes: int,
        mlx_stats: MlxMemorySnapshot,
        reuse_existing_model: bool,
    ) -> tuple[int, int]:
        """Return ``(current_mlx_bytes, incremental_bytes)`` without double-counting."""

        leased_total = sum(lease.estimated_bytes for lease in self._leases.values())
        current_mlx = max(mlx_stats.active_bytes, leased_total)

        if reuse_existing_model and model_id:
            same_model_leased = max(
                (
                    lease.estimated_bytes
                    for lease in self._leases.values()
                    if lease.model_id == model_id
                ),
                default=0,
            )
            resident_same_model = (
                mlx_stats.active_bytes if mlx_stats.loaded_model_id == model_id else 0
            )
            covered = max(same_model_leased, resident_same_model)
            if covered > 0:
                return current_mlx, max(0, estimated_bytes - covered)

        return current_mlx, estimated_bytes

    def _build_snapshot(
        self,
        ollama_models: Sequence[OllamaLoadedModel],
        mlx_stats: MlxMemorySnapshot,
        leases: Sequence[MemoryLeaseRecord],
    ) -> MemoryBudgetSnapshot:
        ollama_bytes = sum(model.resident_bytes for model in ollama_models)
        leased_bytes = sum(lease.estimated_bytes for lease in leases)
        mlx_committed = max(mlx_stats.active_bytes, leased_bytes)
        committed = ollama_bytes + mlx_committed
        available = self._envelope.available_for_model_bytes
        return MemoryBudgetSnapshot(
            profile_id=self._envelope.profile_id,
            total_unified_bytes=self._envelope.total_unified_bytes,
            os_and_ui_reserve_bytes=self._envelope.os_and_ui_reserve_bytes,
            stop_path_reserve_bytes=self._envelope.stop_path_reserve_bytes,
            safety_margin_bytes=self._envelope.safety_margin_bytes,
            available_for_model_bytes=available,
            ollama_loaded_bytes=ollama_bytes,
            ollama_models=tuple(ollama_models),
            mlx_active_bytes=mlx_stats.active_bytes,
            mlx_peak_bytes=mlx_stats.peak_bytes,
            mlx_cache_bytes=mlx_stats.cache_bytes,
            mlx_loaded_model_id=mlx_stats.loaded_model_id,
            leased_bytes=leased_bytes,
            committed_bytes=committed,
            headroom_bytes=max(0, available - committed),
            active_leases=tuple(leases),
        )

    def _raise_pressure_error(
        self,
        *,
        requested_bytes: int,
        incremental_bytes: int,
        current_mlx_bytes: int,
        ollama_models: Sequence[OllamaLoadedModel],
        mlx_stats: MlxMemorySnapshot,
        evicted_names: Sequence[str],
    ) -> None:
        ollama_bytes = sum(model.resident_bytes for model in ollama_models)
        required_bytes = ollama_bytes + current_mlx_bytes + incremental_bytes
        available = self._envelope.available_for_model_bytes
        overflow = max(0, required_bytes - available)

        consumers = {
            "requested_workload": incremental_bytes,
            "ollama_loaded": ollama_bytes,
            "mlx_active": current_mlx_bytes,
        }
        largest_consumer = max(consumers.items(), key=lambda item: (item[1], item[0]))[0]

        snap = self._build_snapshot(ollama_models, mlx_stats, tuple(self._leases.values()))
        breakdown = snap.to_dict()
        breakdown.update(
            {
                "requested_bytes": requested_bytes,
                "incremental_bytes": incremental_bytes,
                "required_bytes": required_bytes,
                "overflow_bytes": overflow,
                "evicted_ollama_models": list(evicted_names),
                "largest_consumer": largest_consumer,
            }
        )
        raise MemoryPressureError(
            stage="preflight",
            required_bytes=required_bytes,
            available_bytes=available,
            largest_consumer=largest_consumer,
            stop_path_reserve_bytes=self._envelope.stop_path_reserve_bytes,
            guidance=(
                f"Requested MLX workload requires {required_bytes / GIB:.2f} GiB against "
                f"{available / GIB:.2f} GiB usable model budget "
                f"(overflow {overflow / GIB:.2f} GiB on {self._envelope.profile_id}); "
                "select a smaller or more quantized checkpoint, or release active models."
            ),
            budget_breakdown=breakdown,
        )


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    return 0


__all__ = [
    "APPLE_SILICON_48GB_BYTES",
    "DEFAULT_MLX_KV_OVERHEAD_BYTES",
    "DEFAULT_MLX_OVERHEAD_RATIO",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_UNKNOWN_MODEL_ESTIMATE_BYTES",
    "GIB",
    "MIB",
    "STOP_PATH_FLOOR_BYTES",
    "HttpOllamaControl",
    "MemoryBudgetEnvelope",
    "MemoryBudgetSnapshot",
    "MemoryLeaseManager",
    "MemoryLeaseRecord",
    "MemoryPressureError",
    "MlxMemorySnapshot",
    "OllamaControl",
    "OllamaLoadedModel",
    "default_48gb_envelope",
    "estimate_mlx_workload_bytes",
    "estimate_model_bytes",
    "measure_checkpoint_weight_bytes",
    "normalize_ollama_root",
    "probe_local_mlx_memory",
]
