"""Unit and subprocess integration tests for the MLX worker & MlxLocalProvider."""

from __future__ import annotations

import io
import json
import os
import signal
import threading
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from pip_chat.agent_loop import ChatAgentLoop
from pip_chat.contracts import (
    CancelledEvent,
    ChatMessage,
    ChatRole,
    ContentDeltaEvent,
    ErrorEvent,
    MetricsEvent,
    ProviderConfig,
    ProviderPreset,
    ReasoningDeltaEvent,
    ReasoningProvenance,
    RunConfig,
    RuntimeConfig,
    StreamRequest,
    ToolPolicy,
    ToolResultEvent,
    TurnCompletedEvent,
    TurnStatus,
    default_provider_config,
)
from pip_chat.errors import (
    ProviderError,
    ProviderProtocolError,
    ProviderUnavailableError,
    RunCancelled,
)
from pip_chat.memory_lease import (
    GIB,
    MemoryLeaseManager,
    OllamaLoadedModel,
)
from pip_chat.mlx_worker import (
    MlxWorkerClient,
    discover_local_mlx_models,
    read_frame,
    resolve_local_model_path,
    write_frame,
)
from pip_chat.providers import (
    ChunkKind,
    MlxLocalProvider,
    create_chat_provider,
    discover_models,
)
from pip_chat.tools import WorkspaceSandbox, default_registry


class _FakeOllama:
    def __init__(self, models: list[OllamaLoadedModel] | None = None) -> None:
        self.models = {m.name: m for m in (models or [])}
        self.unloaded: list[str] = []

    def list_loaded_models(self) -> list[OllamaLoadedModel]:
        return list(self.models.values())

    def unload_model(self, model_name: str) -> bool:
        self.unloaded.append(model_name)
        return self.models.pop(model_name, None) is not None


def _make_fake_checkpoint(
    directory: Path,
    *,
    model_type: str = "qwen3_5",
    bits: int | None = 4,
    weight_bytes: int = 2048,
    chat_template: bool = True,
    adapter_name: str | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    config: dict[str, object] = {"model_type": model_type}
    if bits is not None:
        config["quantization"] = {"bits": bits, "group_size": 64}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
    if chat_template:
        (directory / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (directory / "model.safetensors").write_bytes(b"\x00" * weight_bytes)
    if adapter_name is not None:
        adapter_dir = directory / "adapters" / adapter_name
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    return directory


# MARK: - Contracts & adapter defaults


def test_mlx_local_preset_and_adapter_fields_are_backward_compatible() -> None:
    cfg = default_provider_config(ProviderPreset.MLX_LOCAL)
    assert cfg.preset is ProviderPreset.MLX_LOCAL
    assert cfg.base_url == "mlx://local"
    assert cfg.is_loopback is True
    assert cfg.adapter_path is None
    assert cfg.adapter_scale == 1.0

    # Omitting base_url fills mlx://local automatically.
    auto = ProviderConfig(preset=ProviderPreset.MLX_LOCAL, model_id="mlx-community/Qwen3.5-4B-4bit")
    assert auto.base_url == "mlx://local"

    # Remote URLs are rejected for mlx_local.
    with pytest.raises(ValidationError):
        ProviderConfig(
            preset=ProviderPreset.MLX_LOCAL,
            base_url="https://api.example.com/v1",
            allow_remote=True,
        )

    # Legacy JSON without adapter_path / adapter_scale still deserializes cleanly.
    legacy_runtime = RuntimeConfig.model_validate_json(
        json.dumps({"provider_preset": "local_ollama", "default_model": "gemma4:12b"})
    )
    assert legacy_runtime.adapter_path is None
    assert legacy_runtime.adapter_scale == 1.0

    mlx_runtime = RuntimeConfig(
        provider_preset=ProviderPreset.MLX_LOCAL,
        default_model="mlx-community/Qwen3.5-4B-4bit",
        adapter_path="/tmp/my-lora",
        adapter_scale=0.75,
    )
    assert mlx_runtime.resolved_base_url == "mlx://local"
    prov_cfg = mlx_runtime.to_provider_config()
    assert prov_cfg.adapter_path == "/tmp/my-lora"
    assert prov_cfg.adapter_scale == 0.75
    run_cfg = mlx_runtime.to_run_config()
    assert run_cfg.adapter_path == "/tmp/my-lora"
    assert run_cfg.adapter_scale == 0.75

    # StreamRequest carries optional adapter overrides with None defaults.
    req = StreamRequest(
        messages=[ChatMessage(role=ChatRole.USER, content="hi")],
        model_id="m",
        adapter_path="/tmp/override-lora",
        adapter_scale=0.5,
    )
    assert req.adapter_path == "/tmp/override-lora"
    assert req.adapter_scale == 0.5
    default_req = StreamRequest(messages=[ChatMessage(role=ChatRole.USER, content="hi")])
    assert default_req.adapter_path is None
    assert default_req.adapter_scale is None


# MARK: - Framing


def test_length_prefixed_json_line_framing_roundtrip_and_errors() -> None:
    buf = io.BytesIO()
    write_frame(buf, {"id": "1", "method": "ping", "params": {"text": "line1\nline2"}})
    write_frame(buf, {"id": "2", "type": "result", "result": {"ok": True}})
    buf.seek(0)

    first = read_frame(buf)
    second = read_frame(buf)
    eof = read_frame(buf)

    assert first == {"id": "1", "method": "ping", "params": {"text": "line1\nline2"}}
    assert second == {"id": "2", "type": "result", "result": {"ok": True}}
    assert eof is None

    with pytest.raises(ProviderProtocolError):
        read_frame(io.BytesIO(b"not-a-number\n{}\n"))
    with pytest.raises(ProviderProtocolError):
        read_frame(io.BytesIO(b"100\n{\"short\":1}\n"))


# MARK: - Local model discovery


def test_discovers_hf_cache_and_pip_models_while_ignoring_non_mlx(tmp_path: Path) -> None:
    hf_hub = tmp_path / "hf_hub"
    pip_models = tmp_path / "pip_models"

    # HF Hub layout with refs/main and symlinked blob
    hf_repo = hf_hub / "models--mlx-community--Qwen2.5-3B-Instruct-8bit"
    blobs = hf_repo / "blobs"
    blobs.mkdir(parents=True)
    blob = blobs / "abc123"
    blob.write_bytes(b"\x01" * 4096)
    snap = hf_repo / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (hf_repo / "refs").mkdir(parents=True)
    (hf_repo / "refs" / "main").write_text("rev1\n", encoding="utf-8")
    (snap / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "quantization": {"bits": 8}}),
        encoding="utf-8",
    )
    (snap / "tokenizer.json").write_text("{}", encoding="utf-8")
    (snap / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (snap / "model.safetensors").symlink_to(blob)

    # Non-MLX audio/ctranslate2 entry in HF cache should be skipped.
    whisper = hf_hub / "models--Systran--faster-whisper-base" / "snapshots" / "rev0"
    whisper.mkdir(parents=True)
    (whisper / "config.json").write_text("{}", encoding="utf-8")
    (whisper / "model.bin").write_bytes(b"\x00" * 100)
    (whisper / "tokenizer.json").write_text("{}", encoding="utf-8")

    # Pip models directory: direct and nested org/model checkpoint with adapter
    _make_fake_checkpoint(
        pip_models / "local-llama-4bit",
        model_type="llama",
        bits=4,
        weight_bytes=8192,
        adapter_name="my-sft",
    )
    _make_fake_checkpoint(
        pip_models / "custom-org" / "tiny-mlx",
        model_type="qwen3_5",
        bits=4,
        weight_bytes=1024,
    )

    discovered = discover_local_mlx_models(search_dirs=[hf_hub, pip_models])
    by_id = {m.model_id: m for m in discovered}
    assert set(by_id.keys()) == {
        "custom-org/tiny-mlx",
        "local-llama-4bit",
        "mlx-community/Qwen2.5-3B-Instruct-8bit",
    }

    hf_model = by_id["mlx-community/Qwen2.5-3B-Instruct-8bit"]
    assert hf_model.source == "huggingface_cache"
    assert hf_model.size_bytes == 4096
    assert hf_model.quantization_bits == 8
    assert hf_model.has_chat_template is True

    pip_model = by_id["local-llama-4bit"]
    assert pip_model.source == "pip_models"
    assert pip_model.size_bytes == 8192
    assert len(pip_model.adapters) == 1

    assert (
        resolve_local_model_path(
            "mlx-community/Qwen2.5-3B-Instruct-8bit",
            search_dirs=[hf_hub, pip_models],
        )
        == snap
    )

    # Provider-level discover_models works for MLX_LOCAL without HTTP.
    ids = discover_models(
        ProviderConfig(preset=ProviderPreset.MLX_LOCAL),
        search_dirs=[hf_hub, pip_models],
    )
    assert ids == [
        "custom-org/tiny-mlx",
        "local-llama-4bit",
        "mlx-community/Qwen2.5-3B-Instruct-8bit",
    ]


# MARK: - Subprocess lifecycle, streaming, cancel, and crash recovery


def test_worker_subprocess_lifecycle_stdout_isolation_and_discovery(tmp_path: Path) -> None:
    _make_fake_checkpoint(tmp_path / "demo-mlx-4bit", weight_bytes=3072)

    with MlxWorkerClient(backend="fake", search_dirs=[tmp_path]) as worker:
        ping = worker.ping()
        assert ping["status"] == "ok"
        assert ping["backend"] == "fake"
        assert isinstance(worker.pid, int)

        models = worker.discover_local_models()
        assert [m.model_id for m in models] == ["demo-mlx-4bit"]

        # Load with stray stdout noise enabled: RPC framing must remain completely intact.
        loaded = worker.load_model(
            "demo-mlx-4bit",
            adapter_path="/tmp/adapter-a",
            adapter_scale=0.6,
            extra_options={"emit_stdout_noise": True, "simulated_bytes": 64 * 1024 * 1024},
        )
        assert loaded["model_id"] == "demo-mlx-4bit"
        assert loaded["adapter_scale"] == 0.6

        stats = worker.memory_stats()
        assert stats.active_bytes == 64 * 1024 * 1024
        assert stats.peak_bytes >= 64 * 1024 * 1024
        assert stats.loaded_model_id == "demo-mlx-4bit"

        unloaded = worker.unload_model()
        assert unloaded["unloaded"] is True
        after = worker.memory_stats()
        assert after.active_bytes == 0
        assert after.loaded_model_id is None


def test_worker_mid_stream_cooperative_cancel_stops_within_500ms() -> None:
    with MlxWorkerClient(backend="fake") as worker:
        initial_pid = worker.pid
        cancel = threading.Event()
        received: list[str] = []

        def _trigger_cancel() -> None:
            time.sleep(0.06)
            cancel.set()

        t = threading.Thread(target=_trigger_cancel, daemon=True)
        t.start()

        t0 = time.perf_counter()
        with pytest.raises(RunCancelled):
            for event in worker.stream_chat(
                model_id="slow-model",
                messages=[{"role": "user", "content": "count"}],
                extra_options={
                    "tokens": [f"tok{i} " for i in range(100)],
                    "token_delay_s": 0.03,
                },
                cancel=cancel,
            ):
                if event.kind == "delta":
                    received.append(event.data["text"])
        elapsed_ms = (time.perf_counter() - t0) * 1000
        t.join(timeout=1.0)
        assert len(received) < 20
        assert elapsed_ms < 500.0
        # Cooperative cancel kept the same worker alive and responsive.
        assert worker.is_alive is True
        assert worker.pid == initial_pid
        assert worker.ping()["status"] == "ok"


def test_worker_hung_stream_escalates_to_hard_kill_and_recovers_cleanly() -> None:
    with MlxWorkerClient(
        backend="fake",
        cancel_grace_s=0.15,
        term_grace_s=0.08,
    ) as worker:
        first_pid = worker.pid
        assert first_pid is not None
        cancel = threading.Event()

        def _trigger_cancel() -> None:
            time.sleep(0.04)
            cancel.set()

        t = threading.Thread(target=_trigger_cancel, daemon=True)
        t.start()

        t0 = time.perf_counter()
        with pytest.raises(RunCancelled):
            list(
                worker.stream_chat(
                    model_id="hung-model",
                    messages=[{"role": "user", "content": "hang"}],
                    extra_options={"simulate_hang": True},
                    cancel=cancel,
                )
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        t.join(timeout=1.0)
        assert elapsed_ms < 500.0

        # Next request automatically spawns a fresh worker process and succeeds!
        events = list(
            worker.stream_chat(
                model_id="healthy-model",
                messages=[{"role": "user", "content": "hello after kill"}],
            )
        )
        new_pid = worker.pid
        assert new_pid is not None and new_pid != first_pid
        text = "".join(e.data["text"] for e in events if e.kind == "delta")
        assert "hello after kill" in text


def test_worker_external_sigkill_recovers_cleanly_on_next_request() -> None:
    with MlxWorkerClient(backend="fake") as worker:
        first_pid = worker.pid
        assert first_pid is not None

        # Simulate sudden OOM / external SIGKILL on the child process.
        os.kill(first_pid, signal.SIGKILL)
        deadline = time.perf_counter() + 2.0
        while worker.is_alive and time.perf_counter() < deadline:
            time.sleep(0.01)

        # Next call transparently respawns a brand-new worker PID.
        events = list(
            worker.stream_chat(
                model_id="recovered-model",
                messages=[{"role": "user", "content": "alive"}],
            )
        )
        assert worker.pid is not None and worker.pid != first_pid
        assert any(e.kind == "done" for e in events)

        # Mid-stream crash raises typed ProviderUnavailableError, then recovers cleanly.
        with pytest.raises(ProviderUnavailableError):
            list(
                worker.stream_chat(
                    model_id="crash-model",
                    messages=[{"role": "user", "content": "boom"}],
                    extra_options={"simulate_crash": True},
                )
            )
        assert worker.ping()["status"] == "ok"


# MARK: - MlxLocalProvider & ChatAgentLoop parity


def test_mlx_local_provider_streams_usage_finish_and_evicts_ollama() -> None:
    ollama = _FakeOllama(
        [OllamaLoadedModel(name="gemma4:12b-mlx", size_bytes=22 * GIB, size_vram_bytes=22 * GIB)]
    )
    with MlxWorkerClient(backend="fake") as worker:
        lease_manager = MemoryLeaseManager(
            ollama_control=ollama,
            mlx_stats_provider=worker.memory_stats,
        )
        config = ProviderConfig(
            preset=ProviderPreset.MLX_LOCAL,
            model_id="mlx-community/Qwen2.5-14B-Instruct-4bit",
            adapter_path="/tmp/lora-1",
            adapter_scale=0.8,
        )
        provider = MlxLocalProvider(
            config,
            worker=worker,
            lease_manager=lease_manager,
            estimated_model_bytes=20 * GIB,
        )

        chunks = list(
            provider.stream(
                StreamRequest(
                    messages=[ChatMessage(role=ChatRole.USER, content="ping")],
                    model_id=config.model_id,
                ),
                threading.Event(),
            )
        )

        # Ollama 22 GiB + MLX 20 GiB > 37.35 GiB -> Ollama evicted automatically.
        assert ollama.unloaded == ["gemma4:12b-mlx"]
        content = "".join(c.text for c in chunks if c.kind is ChunkKind.CONTENT)
        assert "ping" in content
        assert "adapter=/tmp/lora-1" in content
        assert "scale=0.8" in content

        usage_chunks = [c.usage for c in chunks if c.kind is ChunkKind.USAGE]
        assert len(usage_chunks) == 1
        usage = usage_chunks[0]
        assert usage is not None
        assert usage.prompt_tokens is not None and usage.prompt_tokens > 0
        assert usage.completion_tokens is not None and usage.completion_tokens > 0

        finish_chunks = [c for c in chunks if c.kind is ChunkKind.FINISH]
        assert len(finish_chunks) == 1
        assert finish_chunks[0].finish_reason == "stop"

        assert provider.last_ttft_ms is not None
        assert provider.last_total_ms is not None
        assert provider.last_generation_tps is not None
        assert provider.last_peak_memory_bytes is not None
        assert lease_manager.active_leases() == []


def test_mlx_local_provider_requires_model_and_factory_dispatches() -> None:
    with MlxWorkerClient(backend="fake") as worker:
        cfg = ProviderConfig(preset=ProviderPreset.MLX_LOCAL, model_id="")
        provider = create_chat_provider(cfg, worker=worker)
        assert isinstance(provider, MlxLocalProvider)
        with pytest.raises(ProviderError):
            list(
                provider.stream(
                    StreamRequest(messages=[ChatMessage(role=ChatRole.USER, content="hi")]),
                    threading.Event(),
                )
            )


def test_agent_loop_works_unchanged_with_mlx_local_provider(tmp_path: Path) -> None:
    sample_file = tmp_path / "hello.txt"
    sample_file.write_text("secret-value-42\n", encoding="utf-8")

    # 1. Reasoning (<think>) + content streaming through unchanged ChatAgentLoop.
    with MlxWorkerClient(backend="fake") as worker:
        lease_manager = MemoryLeaseManager(
            ollama_control=_FakeOllama(),
            mlx_stats_provider=worker.memory_stats,
        )
        config = ProviderConfig(preset=ProviderPreset.MLX_LOCAL, model_id="qwen-mlx")
        provider = MlxLocalProvider(
            config,
            worker=worker,
            lease_manager=lease_manager,
            estimated_model_bytes=2 * GIB,
            extra_options={
                "tokens": ["<think>", "step 1", "</think>", "Final ", "answer"],
            },
        )
        sandbox = WorkspaceSandbox(tmp_path)
        registry = default_registry(sandbox)
        loop = ChatAgentLoop(
            provider=provider,
            registry=registry,
            sandbox=sandbox,
            run_config=RunConfig(model_id="qwen-mlx", max_steps=4),
        )
        events = list(
            loop.run(
                [ChatMessage(role=ChatRole.USER, content="solve")],
                run_id="run-1",
                turn_id="turn-1",
            )
        )

        reasoning_deltas = [e.text for e in events if isinstance(e, ReasoningDeltaEvent)]
        content_deltas = [e.text for e in events if isinstance(e, ContentDeltaEvent)]
        assert "".join(reasoning_deltas) == "step 1"
        assert "".join(content_deltas) == "Final answer"

        metrics_events = [e for e in events if isinstance(e, MetricsEvent)]
        assert metrics_events[-1].metrics.prompt_tokens is not None
        assert metrics_events[-1].metrics.completion_tokens == 5

        completed = [e for e in events if isinstance(e, TurnCompletedEvent)]
        assert len(completed) == 1
        assert completed[0].status is TurnStatus.COMPLETED
        assert completed[0].content == "Final answer"
        assert completed[0].reasoning.provenance is ReasoningProvenance.TAG_PARSED
        assert completed[0].reasoning.text == "step 1"

    # 2. Fallback tool-call execution through unchanged ChatAgentLoop on MLX.
    with MlxWorkerClient(backend="fake") as worker:
        lease_manager = MemoryLeaseManager(
            ollama_control=_FakeOllama(),
            mlx_stats_provider=worker.memory_stats,
        )
        config = ProviderConfig(preset=ProviderPreset.MLX_LOCAL, model_id="qwen-mlx")
        step_counter = {"n": 0}
        tool_fence = (
            '```tool_call\n{"name": "read_file", "arguments": {"path": "hello.txt"}}\n```'
        )

        class _TwoStepMlxProvider(MlxLocalProvider):
            def stream(self, request: StreamRequest, cancel: threading.Event):  # type: ignore[override]
                step_counter["n"] += 1
                if step_counter["n"] == 1:
                    self._extra_options = {"tokens": [tool_fence]}
                else:
                    self._extra_options = {"tokens": ["Read: secret-value-42"]}
                return super().stream(request, cancel)

        provider2 = _TwoStepMlxProvider(
            config,
            worker=worker,
            lease_manager=lease_manager,
            estimated_model_bytes=2 * GIB,
        )
        sandbox = WorkspaceSandbox(tmp_path)
        registry = default_registry(sandbox)
        registry.set_policy("read_file", ToolPolicy.AUTO)
        loop2 = ChatAgentLoop(
            provider=provider2,
            registry=registry,
            sandbox=sandbox,
            run_config=RunConfig(model_id="qwen-mlx", max_steps=4),
        )
        events2 = list(
            loop2.run(
                [ChatMessage(role=ChatRole.USER, content="read hello.txt")],
                run_id="run-2",
                turn_id="turn-2",
            )
        )
        tool_results = [e for e in events2 if isinstance(e, ToolResultEvent)]
        assert len(tool_results) == 1
        assert "secret-value-42" in tool_results[0].output_text
        done2 = next(e for e in events2 if isinstance(e, TurnCompletedEvent))
        assert done2.status is TurnStatus.COMPLETED
        assert done2.content == "Read: secret-value-42"
        assert done2.steps == 2

    # 3. MemoryPressureError surfaces as ErrorEvent(code="memory_pressure") in ChatAgentLoop.
    with MlxWorkerClient(backend="fake") as worker:
        lease_manager = MemoryLeaseManager(
            ollama_control=_FakeOllama(),
            mlx_stats_provider=worker.memory_stats,
        )
        config = ProviderConfig(preset=ProviderPreset.MLX_LOCAL, model_id="huge-model")
        provider3 = MlxLocalProvider(
            config,
            worker=worker,
            lease_manager=lease_manager,
            estimated_model_bytes=40 * GIB,
        )
        sandbox = WorkspaceSandbox(tmp_path)
        loop3 = ChatAgentLoop(
            provider=provider3,
            registry=default_registry(sandbox),
            sandbox=sandbox,
            run_config=RunConfig(model_id="huge-model"),
        )
        events3 = list(
            loop3.run(
                [ChatMessage(role=ChatRole.USER, content="hi")],
                run_id="run-3",
                turn_id="turn-3",
            )
        )
        errors = [e for e in events3 if isinstance(e, ErrorEvent)]
        assert len(errors) == 1
        assert errors[0].code == "memory_pressure"
        done3 = next(e for e in events3 if isinstance(e, TurnCompletedEvent))
        assert done3.status is TurnStatus.ERROR
        assert done3.stop_reason == "memory_pressure"

    # 4. Mid-stream cancellation surfaces cleanly as CancelledEvent in ChatAgentLoop.
    with MlxWorkerClient(backend="fake") as worker:
        lease_manager = MemoryLeaseManager(
            ollama_control=_FakeOllama(),
            mlx_stats_provider=worker.memory_stats,
        )
        config = ProviderConfig(preset=ProviderPreset.MLX_LOCAL, model_id="slow-mlx")
        provider4 = MlxLocalProvider(
            config,
            worker=worker,
            lease_manager=lease_manager,
            estimated_model_bytes=2 * GIB,
            extra_options={"tokens": [f"w{i} " for i in range(60)], "token_delay_s": 0.03},
        )
        cancel = threading.Event()
        sandbox = WorkspaceSandbox(tmp_path)
        loop4 = ChatAgentLoop(
            provider=provider4,
            registry=default_registry(sandbox),
            sandbox=sandbox,
            run_config=RunConfig(model_id="slow-mlx"),
            cancel=cancel,
        )

        def _stop_soon() -> None:
            time.sleep(0.06)
            cancel.set()

        stopper = threading.Thread(target=_stop_soon, daemon=True)
        stopper.start()
        t0 = time.perf_counter()
        events4 = list(
            loop4.run(
                [ChatMessage(role=ChatRole.USER, content="stream")],
                run_id="run-4",
                turn_id="turn-4",
            )
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        stopper.join(timeout=1.0)
        assert any(isinstance(e, CancelledEvent) for e in events4)
        assert elapsed_ms < 500.0
