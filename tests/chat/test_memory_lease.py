"""Tests for the 48 GB unified-memory lease coordinator (Ollama + MLX)."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from pip_chat.errors import ChatError
from pip_chat.memory_lease import (
    GIB,
    MIB,
    STOP_PATH_FLOOR_BYTES,
    HttpOllamaControl,
    MemoryBudgetEnvelope,
    MemoryLeaseManager,
    MemoryPressureError,
    MlxMemorySnapshot,
    OllamaLoadedModel,
    default_48gb_envelope,
    estimate_mlx_workload_bytes,
    estimate_model_bytes,
    measure_checkpoint_weight_bytes,
    normalize_ollama_root,
)
from pip_core.models.errors import MemoryPressureError as CoreMemoryPressureError


class FakeOllamaControl:
    """In-memory Ollama control double recording /api/ps and keep_alive: 0 calls."""

    def __init__(
        self,
        models: list[OllamaLoadedModel] | None = None,
        *,
        fail_evictions: set[str] | None = None,
    ) -> None:
        self.models: dict[str, OllamaLoadedModel] = {m.name: m for m in (models or [])}
        self.fail_evictions: set[str] = set(fail_evictions or set())
        self.ps_calls: int = 0
        self.unload_calls: list[str] = []

    def list_loaded_models(self) -> list[OllamaLoadedModel]:
        self.ps_calls += 1
        return list(self.models.values())

    def unload_model(self, model_name: str) -> bool:
        self.unload_calls.append(model_name)
        if model_name in self.fail_evictions:
            return False
        return self.models.pop(model_name, None) is not None


class _FakeOllamaHttpServer:
    """Real loopback HTTP server emulating Ollama GET /api/ps and POST /api/generate."""

    def __init__(self, initial_models: list[dict[str, Any]]) -> None:
        self.models: list[dict[str, Any]] = list(initial_models)
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                parent.requests.append(("GET", self.path, None))
                if self.path == "/api/ps":
                    body = json.dumps({"models": parent.models}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                parent.requests.append(("POST", self.path, payload))
                if self.path == "/api/generate" and payload.get("keep_alive") == 0:
                    target = payload.get("model")
                    parent.models = [
                        m
                        for m in parent.models
                        if m.get("name") != target and m.get("model") != target
                    ]
                    body = json.dumps({"done": True, "done_reason": "unload"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(400)
                self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        port = int(self._server.server_address[1])
        return f"http://127.0.0.1:{port}"

    def __enter__(self) -> _FakeOllamaHttpServer:
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


# MARK: - Budget envelope arithmetic


def test_default_48gb_envelope_matches_pip_core_budget_math() -> None:
    envelope = default_48gb_envelope()
    assert envelope.total_unified_bytes == 48 * GIB
    assert envelope.os_and_ui_reserve_bytes == 8 * GIB
    assert envelope.stop_path_reserve_bytes == 256 * MIB
    assert envelope.safety_margin_bytes == math.ceil(48 * GIB * 0.05)
    # 48 - 8 - 0.25 - 2.4 = 37.35 GiB usable model budget
    assert pytest.approx(envelope.available_for_model_bytes / GIB, abs=1e-4) == 37.35


# MARK: - Ollama HTTP control & eviction


def test_http_ollama_control_lists_ps_and_evicts_with_keep_alive_zero() -> None:
    initial = [
        {"name": "gemma4:12b-mlx", "size": 12 * GIB, "size_vram": 12 * GIB},
        {"name": "nomic-embed-text:latest", "size": 300 * MIB, "size_vram": 300 * MIB},
    ]
    with _FakeOllamaHttpServer(initial) as srv:
        control = HttpOllamaControl(f"{srv.base_url}/v1")
        assert control.root_url == srv.base_url

        loaded = control.list_loaded_models()
        assert [m.name for m in loaded] == ["gemma4:12b-mlx", "nomic-embed-text:latest"]
        assert loaded[0].resident_bytes == 12 * GIB

        assert control.unload_model("gemma4:12b-mlx") is True
        remaining = control.list_loaded_models()
        assert [m.name for m in remaining] == ["nomic-embed-text:latest"]

        post_calls = [req for req in srv.requests if req[0] == "POST"]
        assert post_calls == [
            ("POST", "/api/generate", {"model": "gemma4:12b-mlx", "keep_alive": 0})
        ]


def test_http_ollama_control_rejects_non_loopback_and_handles_offline_ollama() -> None:
    with pytest.raises(ValueError, match="loopback"):
        normalize_ollama_root("https://remote-ollama.example.com:11434")

    # Closed port on loopback should degrade to empty list instead of crashing.
    offline = HttpOllamaControl("http://127.0.0.1:1", timeout_s=0.2)
    assert offline.list_loaded_models() == []
    assert offline.unload_model("anything") is False


def test_automatic_ollama_eviction_when_combined_workload_exceeds_37_35_gib() -> None:
    ollama = FakeOllamaControl(
        [
            OllamaLoadedModel(name="gemma4:12b-mlx", size_bytes=22 * GIB, size_vram_bytes=22 * GIB),
            OllamaLoadedModel(name="nomic-embed-text", size_bytes=1 * GIB, size_vram_bytes=1 * GIB),
        ]
    )
    manager = MemoryLeaseManager(
        ollama_control=ollama,
        mlx_stats_provider=lambda: MlxMemorySnapshot(available=True),
    )

    # 22 + 1 + 20 = 43 GiB > 37.35 GiB -> evict largest Ollama model (22 GiB).
    lease = manager.acquire(
        owner="mlx_chat",
        model_id="mlx-community/Qwen2.5-14B-Instruct-4bit",
        estimated_bytes=20 * GIB,
    )

    assert lease.evicted_ollama_models == ("gemma4:12b-mlx",)
    assert ollama.unload_calls == ["gemma4:12b-mlx"]
    assert "nomic-embed-text" in ollama.models

    snap = manager.snapshot()
    assert snap.ollama_loaded_bytes == 1 * GIB
    assert snap.leased_bytes == 20 * GIB
    assert snap.committed_bytes == 21 * GIB
    assert snap.headroom_bytes == manager.available_for_model_bytes - 21 * GIB


def test_evicts_multiple_ollama_models_largest_first_when_needed() -> None:
    ollama = FakeOllamaControl(
        [
            OllamaLoadedModel(name="small", size_bytes=4 * GIB, size_vram_bytes=4 * GIB),
            OllamaLoadedModel(name="large", size_bytes=14 * GIB, size_vram_bytes=14 * GIB),
            OllamaLoadedModel(name="medium", size_bytes=10 * GIB, size_vram_bytes=10 * GIB),
        ]
    )
    manager = MemoryLeaseManager(
        ollama_control=ollama,
        mlx_stats_provider=lambda: MlxMemorySnapshot(available=True),
    )

    # 28 GiB Ollama + 25 GiB MLX > 37.35 GiB -> evict large + medium.
    lease = manager.acquire(owner="mlx_chat", model_id="big-mlx", estimated_bytes=25 * GIB)
    assert lease.evicted_ollama_models == ("large", "medium")
    assert ollama.unload_calls == ["large", "medium"]
    assert list(ollama.models.keys()) == ["small"]


def test_no_ollama_eviction_when_combined_workload_fits_comfortably() -> None:
    ollama = FakeOllamaControl(
        [OllamaLoadedModel(name="gemma4:12b-mlx", size_bytes=10 * GIB, size_vram_bytes=10 * GIB)]
    )
    manager = MemoryLeaseManager(
        ollama_control=ollama,
        mlx_stats_provider=lambda: MlxMemorySnapshot(available=True),
    )

    lease = manager.acquire(owner="mlx_chat", model_id="qwen-4b-4bit", estimated_bytes=4 * GIB)
    assert lease.evicted_ollama_models == ()
    assert ollama.unload_calls == []


# MARK: - Fail-closed MemoryPressureError


def test_request_exceeding_37_35_gib_alone_fails_closed_without_evicting_ollama() -> None:
    ollama = FakeOllamaControl(
        [OllamaLoadedModel(name="gemma4:12b-mlx", size_bytes=10 * GIB, size_vram_bytes=10 * GIB)]
    )
    manager = MemoryLeaseManager(
        ollama_control=ollama,
        mlx_stats_provider=lambda: MlxMemorySnapshot(available=True),
    )

    with pytest.raises(MemoryPressureError) as caught:
        manager.acquire(
            owner="mlx_chat",
            model_id="impossible-70b-fp16",
            estimated_bytes=38 * GIB,
        )

    err = caught.value
    assert isinstance(err, CoreMemoryPressureError)
    assert isinstance(err, ChatError)
    assert err.code == "memory_pressure"
    assert err.stage == "preflight"
    assert err.stop_path_reserve_bytes == 256 * MIB
    assert err.overflow_bytes > 0
    # Must NOT have gratuitously evicted Ollama since 38 GiB exceeds budget alone.
    assert ollama.unload_calls == []

    payload = err.to_dict()
    assert payload["code"] == "memory_pressure"
    breakdown = payload["budget_breakdown"]
    assert isinstance(breakdown, dict)
    assert breakdown["total_unified_bytes"] == 48 * GIB
    assert breakdown["os_and_ui_reserve_bytes"] == 8 * GIB
    assert breakdown["stop_path_reserve_bytes"] == 256 * MIB
    assert breakdown["available_for_model_bytes"] == manager.available_for_model_bytes
    assert breakdown["requested_bytes"] == 38 * GIB
    assert breakdown["ollama_loaded_bytes"] == 10 * GIB
    assert breakdown["overflow_bytes"] > 0


def test_failed_ollama_eviction_still_fails_closed() -> None:
    ollama = FakeOllamaControl(
        [OllamaLoadedModel(name="stuck-model", size_bytes=24 * GIB, size_vram_bytes=24 * GIB)],
        fail_evictions={"stuck-model"},
    )
    manager = MemoryLeaseManager(
        ollama_control=ollama,
        mlx_stats_provider=lambda: MlxMemorySnapshot(available=True),
    )

    with pytest.raises(MemoryPressureError) as caught:
        manager.acquire(owner="mlx_chat", model_id="mlx-20g", estimated_bytes=20 * GIB)

    assert ollama.unload_calls == ["stuck-model"]
    assert caught.value.budget_breakdown["ollama_loaded_bytes"] == 24 * GIB
    assert caught.value.budget_breakdown["evicted_ollama_models"] == []


def test_envelope_stop_path_floor_and_measured_peak_guardrails() -> None:
    weak_envelope = MemoryBudgetEnvelope(stop_path_reserve_bytes=STOP_PATH_FLOOR_BYTES - 1)
    weak_manager = MemoryLeaseManager(
        envelope=weak_envelope,
        ollama_control=FakeOllamaControl(),
        mlx_stats_provider=lambda: MlxMemorySnapshot(available=True),
    )
    with pytest.raises(MemoryPressureError) as caught_env:
        weak_manager.acquire(owner="mlx_chat", model_id="tiny", estimated_bytes=1 * GIB)
    assert caught_env.value.stage == "envelope"

    manager = MemoryLeaseManager(
        ollama_control=FakeOllamaControl(),
        mlx_stats_provider=lambda: MlxMemorySnapshot(available=True),
    )
    ceiling = manager.envelope.total_unified_bytes - manager.envelope.stop_path_reserve_bytes
    manager.check_measured_peak(ceiling)
    with pytest.raises(MemoryPressureError) as caught_peak:
        manager.check_measured_peak(ceiling + 1)
    assert caught_peak.value.stage == "measured_peak"
    assert caught_peak.value.budget_breakdown["overflow_bytes"] == 1


# MARK: - Lease lifecycle, reuse, idle MLX release & size estimation


def test_lease_context_manager_releases_on_error_and_reuses_loaded_model() -> None:
    mlx_state = MlxMemorySnapshot(
        active_bytes=4 * GIB,
        peak_bytes=5 * GIB,
        loaded_model_id="qwen-4b",
        available=True,
    )
    released_idle: list[str] = []

    def _release_idle() -> None:
        nonlocal mlx_state
        released_idle.append(mlx_state.loaded_model_id or "")
        mlx_state = MlxMemorySnapshot(
            active_bytes=0,
            peak_bytes=5 * GIB,
            loaded_model_id=None,
            available=True,
        )

    manager = MemoryLeaseManager(
        ollama_control=FakeOllamaControl(),
        mlx_stats_provider=lambda: mlx_state,
        on_release_idle_mlx=_release_idle,
    )

    # Reusing already-loaded qwen-4b should NOT trigger idle eviction or double-count 4 GiB.
    with (
        pytest.raises(RuntimeError),
        manager.lease(owner="mlx_chat", model_id="qwen-4b", estimated_bytes=4 * GIB) as rec,
    ):
        assert len(manager.active_leases()) == 1
        assert rec.model_id == "qwen-4b"
        raise RuntimeError("boom")
    assert manager.active_leases() == []
    assert released_idle == []

    # Switching to a different model when no lease is active releases the idle MLX model first.
    with manager.lease(owner="mlx_chat", model_id="qwen-14b", estimated_bytes=10 * GIB):
        assert released_idle == ["qwen-4b"]
        assert manager.snapshot().mlx_active_bytes == 0


def test_measure_and_estimate_checkpoint_bytes_follows_symlinks(tmp_path: Path) -> None:
    blobs = tmp_path / "blobs"
    snap = tmp_path / "snap"
    blobs.mkdir()
    snap.mkdir()
    blob = blobs / "weights_blob"
    blob.write_bytes(b"\x00" * 1024)
    (snap / "model.safetensors").symlink_to(blob)
    (snap / "duplicate_link.safetensors").symlink_to(blob)

    # Deduplicates same inode across symlinks.
    assert measure_checkpoint_weight_bytes(snap) == 1024
    est = estimate_model_bytes(
        "my-model",
        checkpoint_path=snap,
        kv_cache_bytes=512,
        overhead_ratio=0.1,
    )
    assert est == estimate_mlx_workload_bytes(1024, kv_cache_bytes=512, overhead_ratio=0.1)
    assert est == math.ceil(1024 * 1.1) + 512
