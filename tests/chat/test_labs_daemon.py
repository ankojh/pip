"""Tests for LabJobRegistry and the /v1/labs/* HTTP + SSE routes on ChatDaemon."""

from __future__ import annotations

import http.client
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from pip_chat.daemon import TOKEN_HEADER, ChatDaemon
from pip_chat.jobs import LabJobContext, LabJobRegistry, LabJobStatus
from pip_chat.memory_lease import (
    APPLE_SILICON_48GB_BYTES,
    GIB,
    MIB,
    MemoryLeaseManager,
    MlxMemorySnapshot,
    OllamaLoadedModel,
)
from pip_chat.mlx_worker import MlxWorkerClient

# MARK: - Helpers


class _StubOllamaControl:
    def __init__(self, models: list[OllamaLoadedModel] | None = None) -> None:
        self.models = list(models or [])
        self.unloaded: list[str] = []

    def list_loaded_models(self) -> list[OllamaLoadedModel]:
        return list(self.models)

    def unload_model(self, model_name: str) -> bool:
        self.unloaded.append(model_name)
        before = len(self.models)
        self.models = [m for m in self.models if m.name != model_name]
        return len(self.models) < before


def _create_fake_mlx_checkpoint(root: Path, model_name: str) -> Path:
    ckpt = root / model_name
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "quantization": {"bits": 4}}),
        encoding="utf-8",
    )
    (ckpt / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
        encoding="utf-8",
    )
    (ckpt / "model.safetensors").write_bytes(b"\x00" * 4096)
    return ckpt


def _http_request(
    port: int,
    method: str,
    path: str,
    body: Any = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    req_headers = dict(headers or {})
    raw_body: bytes | None = None
    if body is not None:
        raw_body = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=raw_body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        parsed: Any
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                parsed = raw.decode("utf-8", errors="replace")
        else:
            parsed = None
        return resp.status, resp_headers, parsed
    finally:
        conn.close()


def _read_sse_frames(
    port: int,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], list[dict[str, Any]]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path, headers=dict(headers or {}))
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        if resp.status != 200:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, resp_headers, [{"raw": raw}]

        frames: list[dict[str, Any]] = []
        event_id: str | None = None
        event_name = "message"
        data_lines: list[str] = []
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                if data_lines:
                    payload = json.loads("\n".join(data_lines))
                    frames.append({"id": event_id, "event": event_name, "data": payload})
                event_id = None
                event_name = "message"
                data_lines = []
            elif line.startswith("id:"):
                event_id = line[3:].strip()
            elif line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        return resp.status, resp_headers, frames
    finally:
        conn.close()


# MARK: - LabJobRegistry unit tests


class TestLabJobRegistry:
    def test_lifecycle_transitions_and_invalid_rejected(self) -> None:
        registry = LabJobRegistry()
        job = registry.create_job("lora_train", title="LoRA Qwen 4-bit", model_id="qwen2-4b")
        assert job.status is LabJobStatus.QUEUED
        assert job.started_at_ms is None
        assert job.finished_at_ms is None

        # Cannot jump straight from queued -> completed.
        with pytest.raises(ValueError, match="invalid job transition"):
            registry.transition(job.id, LabJobStatus.COMPLETED)

        running = registry.transition(job.id, LabJobStatus.RUNNING, progress=0.1)
        assert running.status is LabJobStatus.RUNNING
        assert running.started_at_ms is not None
        assert running.progress == pytest.approx(0.1)

        paused = registry.transition(job.id, LabJobStatus.PAUSED)
        assert paused.status is LabJobStatus.PAUSED

        resumed = registry.transition(job.id, LabJobStatus.RUNNING, progress=0.5)
        assert resumed.status is LabJobStatus.RUNNING

        done = registry.transition(
            job.id,
            LabJobStatus.COMPLETED,
            result={"adapter_path": "/tmp/adapters/run1"},
        )
        assert done.status is LabJobStatus.COMPLETED
        assert done.progress == pytest.approx(1.0)
        assert done.finished_at_ms is not None
        assert done.result == {"adapter_path": "/tmp/adapters/run1"}

        # Terminal states are immutable.
        with pytest.raises(ValueError, match="invalid job transition"):
            registry.transition(job.id, LabJobStatus.RUNNING)

    def test_ring_buffer_is_bounded(self) -> None:
        registry = LabJobRegistry(max_events_per_job=4)
        job = registry.create_job("rag_index")
        registry.transition(job.id, LabJobStatus.RUNNING)
        for step in range(10):
            registry.emit(job.id, "metric", {"step": step}, progress=(step + 1) / 10)
        buffered = registry.buffered_events(job.id)
        assert len(buffered) == 4
        assert [ev.data["step"] for ev in buffered] == [6, 7, 8, 9]
        assert [ev.seq for ev in buffered] == [9, 10, 11, 12]

    def test_subscriber_replays_buffered_and_streams_live_until_complete(self) -> None:
        registry = LabJobRegistry()
        job = registry.create_job("lora_train")
        registry.transition(job.id, LabJobStatus.RUNNING)
        registry.emit(job.id, "metric", {"step": 1, "loss": 2.4}, progress=0.25)

        received: list[tuple[int, str]] = []
        started = threading.Event()

        def consume() -> None:
            started.set()
            for ev in registry.iter_events(job.id):
                received.append((ev.seq, ev.event))

        reader = threading.Thread(target=consume, daemon=True)
        reader.start()
        assert started.wait(timeout=2.0)
        time.sleep(0.05)

        registry.emit(job.id, "metric", {"step": 2, "loss": 1.8}, progress=0.75)
        registry.transition(job.id, LabJobStatus.COMPLETED, result={"final_loss": 1.8})
        reader.join(timeout=3.0)
        assert not reader.is_alive()

        assert [name for _, name in received] == [
            "job_status",
            "job_status",
            "metric",
            "metric",
            "completed",
        ]
        seqs = [seq for seq, _ in received]
        assert seqs == sorted(seqs)
        assert len(set(seqs)) == len(seqs)

    def test_cancel_invokes_callback_and_is_idempotent_after_terminal(self) -> None:
        registry = LabJobRegistry()
        callback_calls: list[str] = []
        job = registry.create_job(
            "dpo_train",
            on_cancel=lambda: callback_calls.append("cancelled"),
        )
        registry.transition(job.id, LabJobStatus.RUNNING)

        cancelled = registry.cancel_job(job.id, reason="operator pressed stop")
        assert cancelled is not None
        assert cancelled.status is LabJobStatus.CANCELLED
        assert callback_calls == ["cancelled"]
        ev = registry.cancel_event(job.id)
        assert ev is not None and ev.is_set()

        # Second cancel does not double-fire callback.
        again = registry.cancel_job(job.id)
        assert again is not None
        assert again.status is LabJobStatus.CANCELLED
        assert callback_calls == ["cancelled"]

    def test_run_in_background_and_shutdown(self) -> None:
        registry = LabJobRegistry()
        entered = threading.Event()
        job = registry.create_job("grpo_train")

        def slow_job(ctx: LabJobContext) -> dict[str, Any]:
            entered.set()
            ctx.set_progress(0.2, message="sampling rollouts")
            ctx.cancel_event.wait(timeout=10.0)
            return {"stopped": True}

        worker = registry.run_in_background(job.id, slow_job)
        assert entered.wait(timeout=2.0)

        registry.shutdown()
        worker.join(timeout=3.0)
        assert not worker.is_alive()

        final = registry.get_job(job.id)
        assert final is not None
        assert final.status is LabJobStatus.CANCELLED


# MARK: - Daemon /v1/labs/* HTTP + SSE tests


class TestLabsDaemonEndpoints:
    def test_every_labs_and_v1_models_endpoint_requires_auth(self, tmp_path: Path) -> None:
        daemon = ChatDaemon(
            db_path=tmp_path / "chat.db",
            token="secret-labs-token",
            discovery=lambda _cfg, api_key=None: [],
            mlx_search_dirs=[tmp_path / "models"],
            mlx_installed_check=lambda: True,
        )
        job = daemon.jobs.create_job("rag_index", title="Index docs")
        daemon.jobs.transition(job.id, LabJobStatus.RUNNING)
        daemon.jobs.transition(job.id, LabJobStatus.COMPLETED)
        daemon.start()
        try:
            endpoints = [
                ("GET", "/v1/models?preset=mlx_local"),
                ("GET", "/v1/labs/capabilities"),
                ("GET", "/v1/labs/memory"),
                ("GET", "/v1/labs/jobs"),
                ("GET", f"/v1/labs/jobs/{job.id}/events"),
                ("POST", f"/v1/labs/jobs/{job.id}/cancel"),
            ]
            # Missing token -> 401
            for method, path in endpoints:
                status, _, payload = _http_request(daemon.port, method, path)
                assert status == 401, (method, path, payload)
                assert payload["error"]["code"] == "unauthorized"

            # Wrong bearer token -> 401
            for method, path in endpoints:
                status, _, payload = _http_request(
                    daemon.port,
                    method,
                    path,
                    headers={"Authorization": "Bearer wrong-token"},
                )
                assert status == 401, (method, path, payload)

            # Valid Authorization: Bearer token -> 200
            for method, path in endpoints:
                if path.endswith("/events"):
                    status, hdrs, frames = _read_sse_frames(
                        daemon.port,
                        path,
                        headers={"Authorization": "Bearer secret-labs-token"},
                    )
                    assert status == 200
                    assert "text/event-stream" in hdrs.get("content-type", "")
                    assert len(frames) >= 2
                else:
                    status, _, _ = _http_request(
                        daemon.port,
                        method,
                        path,
                        body={} if method == "POST" else None,
                        headers={"Authorization": "Bearer secret-labs-token"},
                    )
                    assert status == 200, (method, path)

            # Valid X-Pip-Token header also works
            status, _, payload = _http_request(
                daemon.port,
                "GET",
                "/v1/labs/capabilities",
                headers={TOKEN_HEADER: "secret-labs-token"},
            )
            assert status == 200
            assert "active_provider" in payload
        finally:
            daemon.shutdown()

    def test_capabilities_reflects_blackbox_vs_mlx_local_and_missing_mlx(
        self, tmp_path: Path
    ) -> None:
        models_dir = tmp_path / "pip_models"
        _create_fake_mlx_checkpoint(models_dir, "mlx-community/Qwen2.5-7B-4bit")
        mlx_flag = {"installed": True}

        daemon = ChatDaemon(
            db_path=tmp_path / "chat.db",
            token="tok-cap",
            discovery=lambda _cfg, api_key=None: [],
            mlx_search_dirs=[models_dir],
            mlx_installed_check=lambda: mlx_flag["installed"],
        )
        daemon.start()
        auth = {"Authorization": "Bearer tok-cap"}
        try:
            # Default is local_ollama (black-box)
            status, _, cap = _http_request(
                daemon.port, "GET", "/v1/labs/capabilities", headers=auth
            )
            assert status == 200
            assert cap["active_provider"] == "local_ollama"
            assert cap["provider_kind"] == "ollama"
            assert cap["mlx_installed"] is True
            assert cap["whitebox_supported"] is False
            assert cap["lora_supported"] is False
            assert cap["dpo_supported"] is False
            assert cap["grpo_supported"] is False
            assert cap["provenance"] == "live_ollama"
            assert len(cap["local_mlx_models"]) == 1
            assert cap["local_mlx_models"][0]["model_id"] == "mlx-community/Qwen2.5-7B-4bit"
            for key in ("whitebox", "lora", "dpo", "grpo"):
                assert key in cap["unavailable_reasons"]
                assert "Local MLX" in cap["unavailable_reasons"][key]

            # Switch provider to mlx_local via PUT /config
            status, _, updated = _http_request(
                daemon.port,
                "PUT",
                "/config",
                body={
                    "provider_preset": "mlx_local",
                    "default_model": "mlx-community/Qwen2.5-7B-4bit",
                },
                headers=auth,
            )
            assert status == 200
            assert updated["provider_preset"] == "mlx_local"

            status, _, cap_mlx = _http_request(
                daemon.port, "GET", "/v1/labs/capabilities", headers=auth
            )
            assert status == 200
            assert cap_mlx["active_provider"] == "mlx_local"
            assert cap_mlx["provider_kind"] == "mlx_local"
            assert cap_mlx["active_model"] == "mlx-community/Qwen2.5-7B-4bit"
            assert cap_mlx["whitebox_supported"] is True
            assert cap_mlx["lora_supported"] is True
            assert cap_mlx["dpo_supported"] is True
            assert cap_mlx["grpo_supported"] is True
            assert cap_mlx["provenance"] == "live_mlx"
            assert cap_mlx["unavailable_reasons"] == {}

            # If mlx is not installed, even mlx_local reports unavailable reasons honestly.
            mlx_flag["installed"] = False
            status, _, cap_no_mlx = _http_request(
                daemon.port, "GET", "/v1/labs/capabilities", headers=auth
            )
            assert status == 200
            assert cap_no_mlx["mlx_installed"] is False
            assert cap_no_mlx["whitebox_supported"] is False
            assert cap_no_mlx["lora_supported"] is False
            assert "not installed" in cap_no_mlx["unavailable_reasons"]["whitebox"]
        finally:
            daemon.shutdown()

    def test_memory_endpoint_reports_48gb_envelope_ollama_and_mlx(
        self, tmp_path: Path
    ) -> None:
        ollama_stub = _StubOllamaControl(
            [
                OllamaLoadedModel(
                    name="qwen2.5:14b",
                    size_bytes=9 * GIB,
                    size_vram_bytes=9 * GIB,
                )
            ]
        )
        mlx_snap = MlxMemorySnapshot(
            active_bytes=4 * GIB,
            peak_bytes=5 * GIB,
            cache_bytes=512 * MIB,
            loaded_model_id="mlx-community/Qwen2.5-7B-4bit",
            available=True,
        )
        lease_mgr = MemoryLeaseManager(
            ollama_control=ollama_stub,
            mlx_stats_provider=lambda: mlx_snap,
        )
        daemon = ChatDaemon(
            db_path=tmp_path / "chat.db",
            token="tok-mem",
            discovery=lambda _cfg, api_key=None: [],
            memory_lease=lease_mgr,
            mlx_search_dirs=[tmp_path / "models"],
        )
        daemon.start()
        try:
            status, _, mem = _http_request(
                daemon.port,
                "GET",
                "/v1/labs/memory",
                headers={"Authorization": "Bearer tok-mem"},
            )
            assert status == 200
            assert mem["total_unified_bytes"] == APPLE_SILICON_48GB_BYTES
            assert mem["os_and_ui_reserve_bytes"] == 8 * GIB
            assert mem["stop_path_reserve_bytes"] == 256 * MIB
            assert mem["available_for_model_bytes"] > 37 * GIB
            assert mem["ollama_loaded_bytes"] == 9 * GIB
            assert len(mem["ollama_models"]) == 1
            assert mem["ollama_models"][0]["name"] == "qwen2.5:14b"
            assert mem["mlx_active_bytes"] == 4 * GIB
            assert mem["mlx_peak_bytes"] == 5 * GIB
            assert mem["mlx_loaded_model_id"] == "mlx-community/Qwen2.5-7B-4bit"
            assert mem["committed_bytes"] == 13 * GIB
            assert mem["headroom_bytes"] == mem["available_for_model_bytes"] - 13 * GIB
            expected_frac = round((13 * GIB) / mem["available_for_model_bytes"], 4)
            assert mem["usage_fraction"] == pytest.approx(expected_frac)
        finally:
            daemon.shutdown()

    def test_jobs_list_sse_stream_and_cancel_endpoint(self, tmp_path: Path) -> None:
        daemon = ChatDaemon(
            db_path=tmp_path / "chat.db",
            token="tok-jobs",
            discovery=lambda _cfg, api_key=None: [],
            mlx_search_dirs=[tmp_path / "models"],
        )
        daemon.start()
        auth = {"Authorization": "Bearer tok-jobs"}
        try:
            cancel_hook_fired = threading.Event()
            job_a = daemon.jobs.create_job(
                "lora_train",
                title="LoRA run A",
                on_cancel=cancel_hook_fired.set,
            )
            daemon.jobs.transition(job_a.id, LabJobStatus.RUNNING)
            daemon.jobs.emit(job_a.id, "metric", {"step": 1, "loss": 2.1}, progress=0.2)

            job_b = daemon.jobs.create_job("rag_index", title="RAG index B")
            daemon.jobs.transition(job_b.id, LabJobStatus.RUNNING)
            daemon.jobs.transition(job_b.id, LabJobStatus.COMPLETED, result={"chunks": 42})

            # List all jobs + filtered list
            status, _, listing = _http_request(
                daemon.port, "GET", "/v1/labs/jobs", headers=auth
            )
            assert status == 200
            assert len(listing["jobs"]) == 2

            status, _, filtered = _http_request(
                daemon.port,
                "GET",
                "/v1/labs/jobs?status=completed&kind=rag_index",
                headers=auth,
            )
            assert status == 200
            assert [j["id"] for j in filtered["jobs"]] == [job_b.id]

            # Start SSE stream for live job_a on a background thread
            stream_result: dict[str, Any] = {}

            def _consume_sse() -> None:
                st, hdrs, frames = _read_sse_frames(
                    daemon.port,
                    f"/v1/labs/jobs/{job_a.id}/events",
                    headers=auth,
                )
                stream_result["status"] = st
                stream_result["headers"] = hdrs
                stream_result["frames"] = frames

            t = threading.Thread(target=_consume_sse, daemon=True)
            t.start()
            time.sleep(0.1)

            daemon.jobs.emit(job_a.id, "metric", {"step": 2, "loss": 1.9}, progress=0.4)
            time.sleep(0.05)

            # Cancel via HTTP POST while SSE stream is open
            status, _, cancel_resp = _http_request(
                daemon.port,
                "POST",
                f"/v1/labs/jobs/{job_a.id}/cancel",
                body={"reason": "user cancelled from Labs"},
                headers=auth,
            )
            assert status == 200
            assert cancel_resp["status"] == "cancelled"
            assert cancel_resp["job"]["id"] == job_a.id
            assert cancel_hook_fired.wait(timeout=2.0)

            t.join(timeout=5.0)
            assert not t.is_alive(), "SSE stream should terminate after cancellation"
            assert stream_result["status"] == 200
            assert "text/event-stream" in stream_result["headers"].get("content-type", "")
            events = [f["event"] for f in stream_result["frames"]]
            assert "metric" in events
            assert events[-1] == "cancelled"
            last_data = stream_result["frames"][-1]["data"]["data"]
            assert last_data["reason"] == "user cancelled from Labs"

            # Last-Event-ID / after_seq replay resumption
            status, _, resumed_frames = _read_sse_frames(
                daemon.port,
                f"/v1/labs/jobs/{job_a.id}/events?after_seq=3",
                headers=auth,
            )
            assert status == 200
            assert all(f["data"]["seq"] > 3 for f in resumed_frames)
            assert resumed_frames[-1]["event"] == "cancelled"

            # Unknown job IDs return 404
            status, _, missing_ev = _http_request(
                daemon.port, "GET", "/v1/labs/jobs/job_missing/events", headers=auth
            )
            assert status == 404
            assert missing_ev["error"]["code"] == "job_not_found"

            status, _, missing_cancel = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/jobs/job_missing/cancel",
                body={},
                headers=auth,
            )
            assert status == 404
            assert missing_cancel["error"]["code"] == "job_not_found"
        finally:
            daemon.shutdown()

    def test_mlx_local_discovery_streaming_and_clean_shutdown(
        self, tmp_path: Path
    ) -> None:
        models_dir = tmp_path / "models"
        _create_fake_mlx_checkpoint(models_dir, "local/tiny-mlx-4bit")

        worker = MlxWorkerClient(backend="fake", search_dirs=[models_dir])
        ollama_stub = _StubOllamaControl([])
        def _release_idle() -> None:
            if worker.is_alive:
                worker.unload_model()

        lease_mgr = MemoryLeaseManager(
            ollama_control=ollama_stub,
            mlx_stats_provider=worker.memory_stats,
            on_release_idle_mlx=_release_idle,
        )
        daemon = ChatDaemon(
            db_path=tmp_path / "chat.db",
            token="tok-mlx",
            mlx_worker=worker,
            memory_lease=lease_mgr,
            mlx_search_dirs=[models_dir],
            mlx_installed_check=lambda: True,
        )
        daemon.start()
        auth = {"Authorization": "Bearer tok-mlx"}
        try:
            # 1. Discover local MLX checkpoints via /v1/models?preset=mlx_local
            status, _, models_resp = _http_request(
                daemon.port,
                "GET",
                "/v1/models?preset=mlx_local",
                headers=auth,
            )
            assert status == 200
            assert models_resp["preset"] == "mlx_local"
            assert models_resp["base_url"] == "mlx://local"
            assert models_resp["models"] == ["local/tiny-mlx-4bit"]

            # 2. Switch daemon runtime config to mlx_local (no base_url needed)
            status, _, cfg = _http_request(
                daemon.port,
                "PUT",
                "/config",
                body={
                    "provider_preset": "mlx_local",
                    "default_model": "local/tiny-mlx-4bit",
                },
                headers=auth,
            )
            assert status == 200
            assert cfg["provider_preset"] == "mlx_local"
            assert cfg["default_model"] == "local/tiny-mlx-4bit"

            # 3. Create thread and stream a chat message end-to-end through MlxLocalProvider
            status, _, thread = _http_request(
                daemon.port,
                "POST",
                "/threads",
                body={"title": "MLX chat", "workspace_path": str(tmp_path)},
                headers=auth,
            )
            assert status == 201
            thread_id = thread["id"]

            conn = http.client.HTTPConnection("127.0.0.1", daemon.port, timeout=15.0)
            try:
                body = json.dumps({"content": "hello from mlx"}).encode("utf-8")
                conn.request(
                    "POST",
                    f"/threads/{thread_id}/messages",
                    body=body,
                    headers={**auth, "Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                assert resp.status == 200
                raw_sse = resp.read().decode("utf-8")
            finally:
                conn.close()

            assert "event: content_delta" in raw_sse
            assert "event: turn_completed" in raw_sse
            assert "mlx(local/tiny-mlx-4bit): " in raw_sse
            assert "hello from mlx" in raw_sse
            assert worker.is_alive

            # 4. /v1/labs/memory now reflects the loaded MLX model in the worker
            status, _, mem = _http_request(
                daemon.port, "GET", "/v1/labs/memory", headers=auth
            )
            assert status == 200
            assert mem["mlx_loaded_model_id"] == "local/tiny-mlx-4bit"
            assert mem["mlx_active_bytes"] > 0
            assert mem["mlx_peak_bytes"] >= mem["mlx_active_bytes"]
        finally:
            daemon.shutdown()

        # 5. Daemon shutdown cleanly closed the MLX worker subprocess
        assert not worker.is_alive
