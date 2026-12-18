"""Streaming provider, endpoint safety, discovery and cancellation tests."""

from __future__ import annotations

import json
import threading

import pytest
from fake_llm import FakeLLMServer, frame, tool_call_delta
from pydantic import ValidationError

from pip_chat.contracts import (
    ChatMessage,
    ChatRole,
    ProviderConfig,
    ProviderPreset,
    ReasoningEffort,
    StreamRequest,
    ToolDefinition,
    ToolPolicy,
    ToolRiskLevel,
    default_provider_config,
)
from pip_chat.errors import (
    MissingApiKeyError,
    ProviderError,
    ProviderProtocolError,
    ProviderUnavailableError,
    RemoteOptInRequiredError,
    RunCancelled,
)
from pip_chat.providers import (
    ChunkKind,
    OpenAIChatProvider,
    ProviderChunk,
    assert_endpoint_allowed,
    discover_models,
    normalize_base_url,
    provider_presets,
    resolve_api_key,
)


@pytest.fixture()
def server() -> FakeLLMServer:
    with FakeLLMServer() as live:
        yield live


def local_config(server: FakeLLMServer, *, model_id: str = "fake-model") -> ProviderConfig:
    return ProviderConfig(
        preset=ProviderPreset.LOCAL_CUSTOM,
        base_url=server.base_url,
        model_id=model_id,
        timeout_s=5.0,
    )


def stream_request(**overrides: object) -> StreamRequest:
    payload: dict[str, object] = {
        "messages": [ChatMessage(role=ChatRole.USER, content="hello")],
        "model_id": "fake-model",
    }
    payload.update(overrides)
    return StreamRequest(**payload)


def collect(
    provider: OpenAIChatProvider,
    request: StreamRequest,
    cancel: threading.Event | None = None,
) -> list[ProviderChunk]:
    flag = cancel if cancel is not None else threading.Event()
    return list(provider.stream(request, flag))


# MARK: - Streaming decode


def test_streams_content_deltas_and_measures_metrics(server: FakeLLMServer) -> None:
    server.queue_sse([frame(content="Hel"), frame(content="lo", finish_reason="stop")])
    provider = OpenAIChatProvider(local_config(server))

    chunks = collect(provider, stream_request())

    assert [chunk.kind for chunk in chunks if chunk.kind is ChunkKind.CONTENT] == [
        ChunkKind.CONTENT,
        ChunkKind.CONTENT,
    ]
    assert "".join(chunk.text for chunk in chunks if chunk.kind is ChunkKind.CONTENT) == "Hello"
    assert chunks[-1].kind is ChunkKind.FINISH
    assert chunks[-1].finish_reason == "stop"
    assert provider.last_ttft_ms is not None
    assert provider.last_total_ms is not None
    assert provider.last_total_ms >= provider.last_ttft_ms


def test_decodes_native_reasoning_fields(server: FakeLLMServer) -> None:
    server.queue_sse(
        [
            frame(reasoning_content="Thinking about "),
            frame(reasoning="the answer"),
            frame(content="42"),
        ]
    )
    provider = OpenAIChatProvider(local_config(server))

    chunks = collect(provider, stream_request())

    reasoning = [chunk.text for chunk in chunks if chunk.kind is ChunkKind.REASONING]
    assert reasoning == ["Thinking about ", "the answer"]
    content = [chunk.text for chunk in chunks if chunk.kind is ChunkKind.CONTENT]
    assert content == ["42"]


def test_tool_call_deltas_accumulate_fields(server: FakeLLMServer) -> None:
    server.queue_sse(
        [
            frame(
                tool_calls=[
                    tool_call_delta(index=0, call_id="call_1", name="read_fi", arguments='{"pa')
                ]
            ),
            frame(
                tool_calls=[tool_call_delta(index=0, name="le", arguments='th": "a.txt"}')],
                finish_reason="tool_calls",
            ),
        ]
    )
    provider = OpenAIChatProvider(local_config(server))

    chunks = [
        chunk
        for chunk in collect(provider, stream_request())
        if chunk.kind is ChunkKind.TOOL_CALL
    ]

    assert chunks[0].tool_id == "call_1"
    assert "".join(chunk.tool_name or "" for chunk in chunks) == "read_file"
    assert "".join(chunk.arguments_delta for chunk in chunks) == '{"path": "a.txt"}'


def test_usage_reported_only_when_the_server_sends_it(server: FakeLLMServer) -> None:
    server.queue_sse([frame(content="ok", finish_reason="stop")])
    without_usage = collect(OpenAIChatProvider(local_config(server)), stream_request())
    assert all(chunk.kind is not ChunkKind.USAGE for chunk in without_usage)

    server.queue_sse(
        [
            frame(content="ok", finish_reason="stop"),
            {
                "id": "chatcmpl-fake",
                "choices": [],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 7,
                    "completion_tokens_details": {"reasoning_tokens": 4},
                },
            },
        ]
    )
    with_usage = collect(OpenAIChatProvider(local_config(server)), stream_request())
    payloads = [chunk.usage for chunk in with_usage if chunk.kind is ChunkKind.USAGE]
    assert len(payloads) == 1
    assert payloads[0] is not None
    assert payloads[0].prompt_tokens == 11
    assert payloads[0].completion_tokens == 7
    assert payloads[0].thinking_tokens == 4
    assert payloads[0].cached_prompt_tokens is None


def test_cached_prompt_tokens_are_read_only_when_reported(server: FakeLLMServer) -> None:
    server.queue_sse(
        [
            frame(content="ok", finish_reason="stop"),
            {
                "id": "chatcmpl-fake",
                "choices": [],
                "usage": {
                    "prompt_tokens": 900,
                    "completion_tokens": 7,
                    "prompt_tokens_details": {"cached_tokens": 640},
                },
            },
        ]
    )
    chunks = collect(OpenAIChatProvider(local_config(server)), stream_request())
    payloads = [chunk.usage for chunk in chunks if chunk.kind is ChunkKind.USAGE]
    assert payloads[0] is not None
    assert payloads[0].cached_prompt_tokens == 640


def test_usage_object_alone_is_not_a_token_claim(server: FakeLLMServer) -> None:
    server.queue_sse([{"id": "x", "choices": [], "usage": {"prompt_tokens": "many"}}])
    chunks = collect(OpenAIChatProvider(local_config(server)), stream_request())
    usage = next(chunk.usage for chunk in chunks if chunk.kind is ChunkKind.USAGE)
    assert usage is not None
    assert usage.prompt_tokens is None


# MARK: - Request shape


def test_request_sends_stream_flag_tools_and_generation_knobs(server: FakeLLMServer) -> None:
    server.queue_sse([frame(content="ok", finish_reason="stop")])
    provider = OpenAIChatProvider(local_config(server))
    tool = ToolDefinition(
        name="read_file",
        description="read",
        parameters={"type": "object", "properties": {}},
        risk_level=ToolRiskLevel.READ,
        default_policy=ToolPolicy.AUTO,
    )

    collect(
        provider,
        stream_request(
            tools=[tool],
            temperature=0.3,
            top_p=0.9,
            max_tokens=256,
            reasoning_effort=ReasoningEffort.OFF,
        ),
    )

    recorded = server.last_request()
    assert recorded.path == "/v1/chat/completions"
    body = recorded.body
    assert body["stream"] is True
    assert body["model"] == "fake-model"
    assert body["temperature"] == 0.3
    assert body["top_p"] == 0.9
    assert body["max_tokens"] == 256
    assert body["tools"][0]["function"]["name"] == "read_file"
    assert "reasoning_effort" not in body
    assert recorded.headers["accept"] == "text/event-stream"
    assert "authorization" not in recorded.headers


def test_reasoning_effort_is_sent_when_enabled(server: FakeLLMServer) -> None:
    server.queue_sse([frame(content="ok")])
    collect(
        OpenAIChatProvider(local_config(server)),
        stream_request(reasoning_effort=ReasoningEffort.HIGH),
    )
    assert server.last_request().body["reasoning_effort"] == "high"


def test_http_400_on_reasoning_effort_retries_once_without_it(server: FakeLLMServer) -> None:
    server.queue_status(400, json.dumps({"error": "unknown field reasoning_effort"}))
    server.queue_sse([frame(content="recovered", finish_reason="stop")])

    chunks = collect(
        OpenAIChatProvider(local_config(server)),
        stream_request(reasoning_effort=ReasoningEffort.MEDIUM),
    )

    assert "".join(chunk.text for chunk in chunks if chunk.kind is ChunkKind.CONTENT) == "recovered"
    posts = [request for request in server.requests if request.method == "POST"]
    assert len(posts) == 2
    assert posts[0].body["reasoning_effort"] == "medium"
    assert "reasoning_effort" not in posts[1].body


def test_http_error_is_typed_and_mentions_the_preset(server: FakeLLMServer) -> None:
    server.queue_status(503, "overloaded")
    with pytest.raises(ProviderUnavailableError) as caught:
        collect(OpenAIChatProvider(local_config(server)), stream_request())
    assert "local_custom" in str(caught.value)
    assert "HTTP 503" in str(caught.value)


def test_malformed_sse_json_is_a_protocol_error(server: FakeLLMServer) -> None:
    server.queue_sse([b"{not json"])
    with pytest.raises(ProviderProtocolError):
        collect(OpenAIChatProvider(local_config(server)), stream_request())


def test_provider_error_object_is_surfaced(server: FakeLLMServer) -> None:
    server.queue_sse([{"error": {"message": "model not loaded"}}])
    with pytest.raises(ProviderError) as caught:
        collect(OpenAIChatProvider(local_config(server)), stream_request())
    assert "model not loaded" in str(caught.value)


def test_oversized_frame_is_rejected(server: FakeLLMServer) -> None:
    server.queue_sse([frame(content="x" * 500)])
    provider = OpenAIChatProvider(local_config(server), max_line_bytes=64)
    with pytest.raises(ProviderProtocolError):
        collect(provider, stream_request())


def test_missing_model_is_a_typed_error(server: FakeLLMServer) -> None:
    config = ProviderConfig(
        preset=ProviderPreset.LOCAL_CUSTOM,
        base_url=server.base_url,
        model_id="",
        timeout_s=5.0,
    )
    with pytest.raises(ProviderError) as caught:
        collect(OpenAIChatProvider(config), stream_request(model_id=""))
    assert caught.value.code == "provider_error"
    assert server.requests == []


# MARK: - Endpoint safety


def test_non_loopback_endpoint_requires_explicit_opt_in() -> None:
    with pytest.raises(ValidationError) as caught:
        ProviderConfig(preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE)
    assert "allow_remote" in str(caught.value)

    with pytest.raises(ValidationError):
        ProviderConfig(
            preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE,
            base_url="https://api.example.com/v1",
            allow_remote=False,
        )

    allowed = ProviderConfig(
        preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE,
        base_url="https://api.example.com/v1",
        allow_remote=True,
    )
    assert allowed.is_loopback is False


def test_remote_endpoints_must_use_https() -> None:
    with pytest.raises(ValidationError) as caught:
        ProviderConfig(
            preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE,
            base_url="http://api.example.com/v1",
            allow_remote=True,
        )
    assert "https" in str(caught.value)


def test_lan_address_is_not_treated_as_loopback() -> None:
    with pytest.raises(ValidationError):
        ProviderConfig(
            preset=ProviderPreset.LOCAL_CUSTOM,
            base_url="http://192.168.1.20:11434/v1",
        )


def test_remote_stream_fails_closed_without_a_key() -> None:
    config = ProviderConfig(
        preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE,
        base_url="https://api.example.com/v1",
        allow_remote=True,
        model_id="gpt",
    )
    provider = OpenAIChatProvider(config)
    with pytest.raises(MissingApiKeyError) as caught:
        collect(provider, stream_request())
    assert caught.value.code == "missing_api_key"


def test_assert_endpoint_allowed_covers_every_branch() -> None:
    assert_endpoint_allowed(default_provider_config(ProviderPreset.LOCAL_OLLAMA), None)
    # Defense in depth: a config the validator would refuse cannot be reached
    # through the public constructor, so simulate a tampered/deserialized one.
    tampered = ProviderConfig.model_construct(
        preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE,
        base_url="https://api.example.com/v1",
        model_id="gpt",
        allow_remote=False,
        api_key_env=None,
        timeout_s=30.0,
    )
    with pytest.raises(RemoteOptInRequiredError):
        assert_endpoint_allowed(tampered, None)
    with pytest.raises(MissingApiKeyError):
        assert_endpoint_allowed(
            ProviderConfig(
                preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE,
                base_url="https://api.example.com/v1",
                allow_remote=True,
            ),
            None,
        )


def test_api_key_never_appears_in_an_error_message(server: FakeLLMServer) -> None:
    secret = "sk-live-test-secret-value"
    server.queue_status(
        401,
        json.dumps({"error": {"message": f"Incorrect API key provided: {secret}"}}),
    )
    provider = OpenAIChatProvider(local_config(server), api_key=secret)

    with pytest.raises(ProviderUnavailableError) as caught:
        collect(provider, stream_request())

    message = str(caught.value)
    assert secret not in message
    assert "[redacted]" in message
    assert "sk-live" not in message
    assert server.last_request().headers["authorization"] == f"Bearer {secret}"


def test_loopback_key_is_optional_and_never_serialized(server: FakeLLMServer) -> None:
    server.queue_sse([frame(content="ok")])
    config = local_config(server)
    collect(OpenAIChatProvider(config, api_key="sk-secret"), stream_request())
    assert "sk-secret" not in config.model_dump_json()
    assert "sk-secret" not in json.dumps(server.last_request().body)


def test_api_key_env_names_an_environment_variable_only() -> None:
    with pytest.raises(ValidationError):
        ProviderConfig(
            preset=ProviderPreset.LOCAL_CUSTOM,
            base_url="http://127.0.0.1:11434/v1",
            api_key_env="sk-not-a-variable",
        )
    with pytest.raises(ValidationError):
        ProviderConfig(
            preset=ProviderPreset.LOCAL_CUSTOM,
            base_url="http://127.0.0.1:11434/v1",
            api_key_env="BAD-NAME",
        )


def test_resolve_api_key_prefers_the_request_then_the_environment() -> None:
    config = ProviderConfig(
        preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE,
        base_url="https://api.example.com/v1",
        allow_remote=True,
        api_key_env="PIP_TEST_CHAT_KEY",
    )
    environment = {"PIP_TEST_CHAT_KEY": "from-env"}
    assert resolve_api_key(config, "explicit", environment) == "explicit"
    assert resolve_api_key(config, None, environment) == "from-env"
    assert resolve_api_key(config, None, {}) is None
    plain = default_provider_config(ProviderPreset.LOCAL_OLLAMA)
    assert resolve_api_key(plain, None, environment) is None


# MARK: - Cancellation


def test_cancellation_mid_stream_raises_run_cancelled(server: FakeLLMServer) -> None:
    server.queue_sse(
        [frame(content="first"), frame(content="second"), frame(content="third")],
        delay_s=0.05,
    )
    provider = OpenAIChatProvider(local_config(server))
    cancel = threading.Event()
    received: list[str] = []

    with pytest.raises(RunCancelled):
        for chunk in provider.stream(stream_request(), cancel):
            if chunk.kind is ChunkKind.CONTENT:
                received.append(chunk.text)
                cancel.set()

    assert received == ["first"]


def test_cancellation_before_the_first_frame_delivers_no_content(
    server: FakeLLMServer,
) -> None:
    server.queue_sse([frame(content="never delivered")])
    cancel = threading.Event()
    cancel.set()
    provider = OpenAIChatProvider(local_config(server))
    with pytest.raises(RunCancelled):
        collect(provider, stream_request(), cancel)


# MARK: - Discovery


def test_discovers_every_installed_ollama_model_without_filtering(server: FakeLLMServer) -> None:
    server.ollama_tags = {
        "models": [
            {"name": "llama3.2:latest", "details": {"family": "llama"}},
            {"name": "qwen2.5vl:7b"},
            {"name": "deepseek-r1:8b"},
        ]
    }
    config = ProviderConfig(
        preset=ProviderPreset.LOCAL_OLLAMA,
        base_url=f"http://127.0.0.1:{server.port}/v1",
    )
    assert discover_models(config) == [
        "deepseek-r1:8b",
        "llama3.2:latest",
        "qwen2.5vl:7b",
    ]
    assert [request.path for request in server.requests] == ["/api/tags"]


def test_discovers_openai_style_models_for_lmstudio(server: FakeLLMServer) -> None:
    server.openai_models = {"object": "list", "data": [{"id": "local-model-a"}, {"id": "b"}]}
    config = ProviderConfig(
        preset=ProviderPreset.LOCAL_LMSTUDIO,
        base_url=f"http://127.0.0.1:{server.port}/v1",
    )
    assert discover_models(config) == ["b", "local-model-a"]
    assert [request.path for request in server.requests] == ["/v1/models"]


def test_ollama_discovery_falls_back_to_the_openai_list(server: FakeLLMServer) -> None:
    server.openai_models = {"data": [{"id": "fallback-model"}]}
    config = ProviderConfig(
        preset=ProviderPreset.LOCAL_OLLAMA,
        base_url=f"http://127.0.0.1:{server.port}/v1",
    )
    assert discover_models(config) == ["fallback-model"]
    assert [request.path for request in server.requests] == ["/api/tags", "/v1/models"]


def test_discovery_failure_is_a_typed_error(server: FakeLLMServer) -> None:
    config = ProviderConfig(
        preset=ProviderPreset.LOCAL_CUSTOM,
        base_url=f"http://127.0.0.1:{server.port}/v1",
    )
    with pytest.raises(ProviderUnavailableError):
        discover_models(config)


def test_discovery_of_a_remote_endpoint_needs_a_key() -> None:
    config = ProviderConfig(
        preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE,
        base_url="https://api.example.com/v1",
        allow_remote=True,
    )
    with pytest.raises(MissingApiKeyError):
        discover_models(config)


# MARK: - Helpers


def test_provider_presets_lists_every_local_default() -> None:
    presets = {entry["preset"]: entry["base_url"] for entry in provider_presets()}
    assert presets["local_ollama"] == "http://127.0.0.1:11434/v1"
    assert presets["local_lmstudio"] == "http://127.0.0.1:1234/v1"
    assert presets["remote_openai_compatible"] == "https://api.openai.com/v1"
    assert presets["mlx_local"] == "mlx://local"
    assert len(presets) == 5


def test_normalize_base_url_trims_and_validates() -> None:
    assert normalize_base_url(" http://127.0.0.1:11434/v1/ ") == "http://127.0.0.1:11434/v1"
    assert normalize_base_url(" mlx://local/ ") == "mlx://local"
    with pytest.raises(ValueError):
        normalize_base_url("ftp://127.0.0.1/v1")
    with pytest.raises(ValueError):
        normalize_base_url("http://api.example.com/v1")
    assert normalize_base_url("https://api.example.com/v1") == "https://api.example.com/v1"


def test_stream_requests_usage_and_retries_without_stream_options_on_400(
    server: FakeLLMServer,
) -> None:
    server.queue_status(400, json.dumps({"error": "unknown field stream_options"}))
    server.queue_sse([frame(content="ok", finish_reason="stop")])

    chunks = collect(
        OpenAIChatProvider(local_config(server)),
        stream_request(reasoning_effort=ReasoningEffort.MEDIUM),
    )

    assert "".join(c.text for c in chunks if c.kind is ChunkKind.CONTENT) == "ok"
    posts = [req for req in server.requests if req.method == "POST"]
    assert len(posts) == 2
    assert posts[0].body["stream_options"] == {"include_usage": True}
    assert posts[0].body["reasoning_effort"] == "medium"
    assert "stream_options" not in posts[1].body
    assert posts[1].body["reasoning_effort"] == "medium"
