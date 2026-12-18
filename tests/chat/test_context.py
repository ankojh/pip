"""Pure tests for the thread context preview and context-window parsing."""

from __future__ import annotations

from pathlib import Path

from pip_chat.context import (
    build_context_preview,
    context_length_from_config,
    history_messages,
    mlx_memory_info,
    parse_lmstudio_model,
    parse_ollama_ps,
    parse_ollama_show,
    probe_context_window,
    probe_model_memory,
    turn_context_text,
)
from pip_chat.contracts import (
    ContextWindowInfo,
    ProviderConfig,
    ProviderPreset,
    ThreadRagConfig,
    ThreadRecord,
    ToolCallRecord,
    ToolDefinition,
    ToolRiskLevel,
    TurnRecord,
    estimate_tokens,
)
from pip_chat.memory_lease import MlxMemorySnapshot


def _thread(**overrides: object) -> ThreadRecord:
    values: dict[str, object] = {
        "id": "t1",
        "title": "Chat",
        "workspace_path": "/tmp/ws",
        "created_at_ms": 1,
        "updated_at_ms": 1,
    }
    values.update(overrides)
    return ThreadRecord.model_validate(values)


def _turn(sequence: int, role: str, content: str, **overrides: object) -> TurnRecord:
    values: dict[str, object] = {
        "id": f"turn{sequence}",
        "thread_id": "t1",
        "sequence": sequence,
        "role": role,
        "content": content,
        "created_at_ms": sequence,
    }
    values.update(overrides)
    return TurnRecord.model_validate(values)


def test_estimate_tokens_rounds_up_and_never_goes_negative() -> None:
    assert estimate_tokens(0) == 0
    assert estimate_tokens(-5) == 0
    assert estimate_tokens(1) == 1
    assert estimate_tokens(8) == 2
    assert estimate_tokens(9) == 3


def test_preview_lists_every_piece_and_what_is_left_out() -> None:
    tool = ToolDefinition(
        name="read_file", description="Read a file", risk_level=ToolRiskLevel.READ
    )
    turns = [
        _turn(0, "user", "Hi there"),
        _turn(
            1,
            "assistant",
            "Hello!",
            reasoning_text="thinking",
            prompt_tokens=40,
            tool_calls=[
                ToolCallRecord.model_validate_json(
                    '{"call_id": "c1", "tool_name": "read_file", "risk_level": "read",'
                    ' "approval_status": "auto"}'
                )
            ],
        ),
        _turn(2, "user", "Again"),
        _turn(3, "assistant", "", status="cancelled"),
        _turn(4, "user", "Still streaming?"),
        _turn(5, "assistant", "partial", status="streaming"),
    ]
    preview = build_context_preview(
        thread=_thread(
            rag_config=ThreadRagConfig(enabled=True, collection_id="docs", max_context_tokens=500)
        ),
        turns=turns,
        model_id="m",
        app_system_prompt="Be kind.",
        tool_definitions=[tool],
        window=ContextWindowInfo(model_max_tokens=4096),
        rag_collection_name="Handbook",
    )
    kinds = [segment.kind.value for segment in preview.segments]
    assert kinds == ["instructions"] + ["message"] * 4 + ["tools", "documents"]
    assert preview.instructions_source == "app_default"
    assert preview.segments[0].label == "Default instructions (all chats)"
    documents = preview.segments[-1]
    assert documents.estimated_tokens == 500 and documents.chars == 0
    assert "Handbook" in documents.label
    assert preview.last_measured_prompt_tokens == 40
    assert preview.last_measured_turn_id == "turn1"
    assert preview.last_measured_multi_step is True
    assert len(preview.not_included) == 3
    assert preview.total_estimated_tokens == sum(s.estimated_tokens for s in preview.segments)


def test_long_previews_are_flattened_and_trimmed() -> None:
    text = "word\n" * 200
    preview = build_context_preview(
        thread=_thread(system_prompt=text),
        turns=[],
        model_id="m",
        app_system_prompt="ignored",
        tool_definitions=[],
        window=ContextWindowInfo(),
    )
    segment = preview.segments[0]
    assert preview.instructions_source == "chat"
    assert segment.chars == len(text)
    assert "\n" not in segment.preview and segment.preview.endswith("…")
    assert len(segment.preview) <= 160


def test_previews_drop_markdown_marks_but_sizes_use_raw_text() -> None:
    raw = "## Plan\nYour hotel is **Rua 12** near `Tram 28`."
    preview = build_context_preview(
        thread=_thread(),
        turns=[_turn(0, "user", raw)],
        model_id="m",
        app_system_prompt="",
        tool_definitions=[],
        window=ContextWindowInfo(),
    )
    segment = preview.segments[0]
    assert segment.preview == "Plan Your hotel is Rua 12 near Tram 28."
    assert segment.chars == len(raw)


def test_parse_ollama_show() -> None:
    assert parse_ollama_show({"model_info": {"qwen3.context_length": 40960}}) == (40960, None)
    assert parse_ollama_show({"parameters": "num_ctx 2048\nstop x"}) == (None, 2048)
    assert parse_ollama_show({"model_info": {"x.context_length": "big"}}) == (None, None)
    assert parse_ollama_show([]) == (None, None)


def test_parse_lmstudio_model() -> None:
    assert parse_lmstudio_model(
        {"max_context_length": 32768, "loaded_context_length": 4096}
    ) == (32768, 4096)
    assert parse_lmstudio_model({"max_context_length": True}) == (None, None)


def test_probe_never_contacts_remote_or_mlx_endpoints() -> None:
    remote = ProviderConfig(
        preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE,
        base_url="https://api.example.com/v1",
        allow_remote=True,
        model_id="m",
    )
    info = probe_context_window(remote)
    assert info.source == "unknown" and "this Mac" in info.note
    missing = ProviderConfig(preset=ProviderPreset.MLX_LOCAL, model_id="no-such-model-here")
    assert probe_context_window(missing).note == "Pip couldn't find this model's files on disk."
    assert probe_context_window(ProviderConfig(model_id="")).note == "No model is selected yet."


def test_parse_ollama_ps_finds_the_loaded_model() -> None:
    payload = {
        "models": [
            {
                "name": "qwen3:8b",
                "model": "qwen3:8b",
                "size": 6_000_000_000,
                "size_vram": 5_500_000_000,
                "context_length": 8192,
                "expires_at": "2026-12-18T01:00:00Z",
            }
        ]
    }
    info = parse_ollama_ps(payload, "qwen3:8b")
    assert info.loaded is True
    assert info.context_tokens == 8192
    assert info.gpu_bytes == 5_500_000_000
    assert parse_ollama_ps({"models": [{"name": "llama3:latest"}]}, "llama3").loaded is True
    gone = parse_ollama_ps({"models": []}, "qwen3:8b")
    assert gone.loaded is False and "Not loaded" in gone.note
    assert parse_ollama_ps("nope", "qwen3:8b").loaded is None


def test_memory_is_never_probed_on_remote_or_mlx_servers() -> None:
    remote = ProviderConfig(
        preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE,
        base_url="https://api.example.com/v1",
        allow_remote=True,
        model_id="m",
    )
    assert probe_model_memory(remote).loaded is None
    mlx = ProviderConfig(preset=ProviderPreset.MLX_LOCAL, model_id="m")
    assert probe_model_memory(mlx).loaded is None



def test_context_length_from_config_handles_text_and_multimodal_configs() -> None:
    assert context_length_from_config({"max_position_embeddings": 32768}) == 32768
    assert context_length_from_config({"n_positions": 1024}) == 1024
    multimodal = {"text_config": {"max_position_embeddings": 262144}}
    assert context_length_from_config(multimodal) == 262144
    assert context_length_from_config({"max_position_embeddings": True}) is None
    assert context_length_from_config({}) is None
    assert context_length_from_config([]) is None


def test_local_mlx_reads_the_window_from_the_models_own_config(tmp_path: Path) -> None:
    model_dir = tmp_path / "tiny-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"max_position_embeddings": 4096}', encoding="utf-8")
    config = ProviderConfig(preset=ProviderPreset.MLX_LOCAL, model_id=str(model_dir))
    info = probe_context_window(config)
    assert info.model_max_tokens == 4096
    assert info.source == "model_config"
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    assert probe_context_window(config).model_max_tokens is None


def test_mlx_memory_info_reports_pips_own_worker() -> None:
    idle = mlx_memory_info("m", None, worker_alive=False)
    assert idle.loaded is False and idle.rereads_whole_chat and idle.source == "mlx_worker"

    def stats() -> MlxMemorySnapshot:
        return MlxMemorySnapshot(
            active_bytes=3_000_000_000,
            cache_bytes=400_000_000,
            loaded_model_id="mlx-community/Qwen3.5-4B-4bit",
            available=True,
        )

    loaded = mlx_memory_info("mlx-community/Qwen3.5-4B-4bit", stats, worker_alive=True)
    assert loaded.loaded is True
    assert loaded.size_bytes == 3_000_000_000
    assert loaded.cache_bytes == 400_000_000
    other = mlx_memory_info("openai-community/gpt2", stats, worker_alive=True)
    assert other.loaded is False and other.size_bytes is None


def test_turn_context_text_is_the_single_source_of_what_is_sent() -> None:
    user = _turn(0, "user", "original")
    assert turn_context_text(user) == "original"
    assert turn_context_text(user.model_copy(update={"context_override": "edited"})) == "edited"
    assert turn_context_text(user.model_copy(update={"context_excluded": True})) is None
    assert turn_context_text(_turn(1, "assistant", "")) is None
    assert turn_context_text(_turn(1, "assistant", "x", status="streaming")) is None
    turns = [user, _turn(1, "assistant", "reply", context_excluded=True), _turn(2, "user", "two")]
    assert [m.content for m in history_messages(turns)] == ["original", "two"]
