"""Pure tests for the thread context preview and context-window parsing."""

from __future__ import annotations

from pip_chat.context import (
    build_context_preview,
    parse_lmstudio_model,
    parse_ollama_show,
    probe_context_window,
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
    mlx = ProviderConfig(preset=ProviderPreset.MLX_LOCAL, model_id="m")
    assert probe_context_window(mlx).source == "unknown"
    assert probe_context_window(ProviderConfig(model_id="")).note == "No model is selected yet."
