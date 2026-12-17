"""Multi-step agent loop: reasoning, approval gates, tools, cancellation."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from fake_llm import CallbackProvider, FakeLLMServer, ScriptedProvider, frame
from pydantic import ValidationError

from pip_chat.agent_loop import DENIAL_MESSAGE, ChatAgentLoop
from pip_chat.contracts import (
    ApprovalDecision,
    ApprovalStatus,
    ChatMessage,
    ChatRole,
    EventType,
    ProviderConfig,
    ProviderPreset,
    ReasoningProvenance,
    RunConfig,
    StreamRequest,
    ToolCallRecord,
    TurnMetrics,
    TurnStatus,
    event_to_json,
)
from pip_chat.errors import ProviderUnavailableError
from pip_chat.providers import ChunkKind, OpenAIChatProvider, ProviderChunk, UsagePayload
from pip_chat.tools import ToolRegistry, WorkspaceSandbox, default_registry


@pytest.fixture()
def sandbox(tmp_path: Path) -> WorkspaceSandbox:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "notes.txt").write_text("alpha\n", encoding="utf-8")
    return WorkspaceSandbox(root)


def content_chunk(text: str) -> ProviderChunk:
    return ProviderChunk(kind=ChunkKind.CONTENT, text=text)


def reasoning_chunk(text: str) -> ProviderChunk:
    return ProviderChunk(kind=ChunkKind.REASONING, text=text)


def call_chunk(
    *,
    index: int = 0,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str = "",
) -> ProviderChunk:
    return ProviderChunk(
        kind=ChunkKind.TOOL_CALL,
        tool_index=index,
        tool_id=call_id,
        tool_name=name,
        arguments_delta=arguments,
    )


def usage_chunk(
    *, prompt: int | None = None, completion: int | None = None, thinking: int | None = None
) -> ProviderChunk:
    return ProviderChunk(
        kind=ChunkKind.USAGE,
        usage=UsagePayload(
            prompt_tokens=prompt,
            completion_tokens=completion,
            thinking_tokens=thinking,
        ),
    )


def user_message(text: str = "hello") -> list[ChatMessage]:
    return [ChatMessage(role=ChatRole.USER, content=text)]


def provider_config(server: FakeLLMServer) -> ProviderConfig:
    return ProviderConfig(
        preset=ProviderPreset.LOCAL_CUSTOM,
        base_url=server.base_url,
        model_id="fake-model",
        timeout_s=5.0,
    )


def build_loop(
    provider: object,
    sandbox: WorkspaceSandbox,
    *,
    registry: ToolRegistry | None = None,
    config: RunConfig | None = None,
    approvals: list[ApprovalDecision] | None = None,
    cancel: threading.Event | None = None,
    session_approvals: set[str] | None = None,
    approval_calls: list[str] | None = None,
) -> ChatAgentLoop:
    decisions = list(approvals or [])

    def request_approval(call: object, risk: object, metadata: object) -> ApprovalDecision:
        if approval_calls is not None:
            approval_calls.append(str(getattr(call, "tool_name", "")))
        return decisions.pop(0) if decisions else ApprovalDecision.DENY

    return ChatAgentLoop(
        provider=provider,
        registry=registry or default_registry(sandbox),
        sandbox=sandbox,
        run_config=config or RunConfig(model_id="fake-model"),
        request_approval=request_approval,
        cancel=cancel,
        session_approvals=session_approvals,
    )


def of_type(events: list[object], event_type: EventType) -> list[object]:
    return [event for event in events if getattr(event, "type", "") == event_type.value]


def text_of(events: list[object], event_type: EventType) -> str:
    return "".join(str(getattr(event, "text", "")) for event in of_type(events, event_type))


# MARK: - Reasoning


def test_tag_reasoning_split_across_arbitrary_chunk_boundaries(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(
        script=[
            [
                content_chunk("<thi"),
                content_chunk("nk>planning"),
                content_chunk(" the answer"),
                content_chunk("</thi"),
                content_chunk("nk>Final"),
                content_chunk(" answer"),
            ]
        ]
    )
    events = list(build_loop(provider, sandbox).run(user_message()))

    assert text_of(events, EventType.REASONING_DELTA) == "planning the answer"
    assert text_of(events, EventType.CONTENT_DELTA) == "Final answer"
    assert all(
        event.provenance is ReasoningProvenance.TAG_PARSED
        for event in of_type(events, EventType.REASONING_DELTA)
    )
    completed = of_type(events, EventType.TURN_COMPLETED)[0]
    assert completed.reasoning.text == "planning the answer"
    assert completed.reasoning.provenance is ReasoningProvenance.TAG_PARSED
    assert completed.content == "Final answer"
    assert completed.status is TurnStatus.COMPLETED


def test_thinking_tag_variant_is_also_split(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(
        script=[[content_chunk("<thinking>hmm"), content_chunk("</thinking>done")]]
    )
    events = list(build_loop(provider, sandbox).run(user_message()))

    assert text_of(events, EventType.REASONING_DELTA) == "hmm"
    assert text_of(events, EventType.CONTENT_DELTA) == "done"


def test_native_reasoning_is_reported_as_native(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(
        script=[[reasoning_chunk("step one "), reasoning_chunk("step two"), content_chunk("42")]]
    )
    events = list(build_loop(provider, sandbox).run(user_message()))

    assert text_of(events, EventType.REASONING_DELTA) == "step one step two"
    assert all(
        event.provenance is ReasoningProvenance.NATIVE
        for event in of_type(events, EventType.REASONING_DELTA)
    )
    assert (
        of_type(events, EventType.TURN_COMPLETED)[0].reasoning.provenance
        is ReasoningProvenance.NATIVE
    )


def test_no_reasoning_is_reported_as_unavailable(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(script=[[content_chunk("plain answer")]])
    events = list(build_loop(provider, sandbox).run(user_message()))

    assert of_type(events, EventType.REASONING_DELTA) == []
    completed = of_type(events, EventType.TURN_COMPLETED)[0]
    assert completed.reasoning.text == ""
    assert completed.reasoning.provenance is ReasoningProvenance.UNAVAILABLE


def test_real_sse_stream_produces_split_reasoning_and_content(
    sandbox: WorkspaceSandbox,
) -> None:
    with FakeLLMServer() as server:
        server.queue_sse(
            [
                frame(content="<thi"),
                frame(content="nk>because "),
                frame(content="it is true"),
                frame(content="</thi"),
                frame(content="nk>Final answer"),
                frame(finish_reason="stop"),
            ]
        )
        provider = OpenAIChatProvider(provider_config(server))
        events = list(build_loop(provider, sandbox).run(user_message()))

        assert text_of(events, EventType.REASONING_DELTA) == "because it is true"
        assert text_of(events, EventType.CONTENT_DELTA) == "Final answer"
        assert server.last_request().body["stream"] is True


# MARK: - Tool loop


def test_read_only_tool_runs_without_approval_and_feeds_back(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(
        script=[
            [call_chunk(call_id="call_a", name="read_file", arguments='{"path": "notes.txt"}')],
            [content_chunk("The file says alpha.")],
        ]
    )
    events = list(build_loop(provider, sandbox).run(user_message()))

    assert of_type(events, EventType.TOOL_APPROVAL_REQUIRED) == []
    started = of_type(events, EventType.TOOL_CALL_STARTED)[0]
    assert started.tool_name == "read_file"
    assert started.risk_level.value == "read"
    result = of_type(events, EventType.TOOL_RESULT)[0]
    assert result.is_error is False
    assert "alpha" in result.output_text
    assert result.approval_status is ApprovalStatus.AUTO

    completed = of_type(events, EventType.TURN_COMPLETED)[0]
    assert completed.stop_reason == "completed"
    assert completed.steps == 2
    assert len(completed.tool_calls) == 1
    assert completed.content == "The file says alpha."
    assert provider.tool_messages[1] == [result.output_text]


def test_tool_arguments_split_across_deltas_are_assembled(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(
        script=[
            [
                call_chunk(call_id="call_a", name="read_fi"),
                call_chunk(name="le", arguments='{"path": "no'),
                call_chunk(arguments='tes.txt"}'),
            ],
            [content_chunk("done")],
        ]
    )
    events = list(build_loop(provider, sandbox).run(user_message()))

    started = of_type(events, EventType.TOOL_CALL_STARTED)[0]
    assert started.tool_name == "read_file"
    assert started.arguments == {"path": "notes.txt"}
    assert "alpha" in of_type(events, EventType.TOOL_RESULT)[0].output_text


def test_write_file_pauses_for_approval_and_honours_allow_once(
    sandbox: WorkspaceSandbox,
) -> None:
    provider = ScriptedProvider(
        script=[
            [
                call_chunk(
                    call_id="call_w",
                    name="write_file",
                    arguments='{"path": "new.txt", "content": "hi"}',
                )
            ],
            [content_chunk("written")],
        ]
    )
    calls: list[str] = []
    loop = build_loop(
        provider,
        sandbox,
        approvals=[ApprovalDecision.ALLOW_ONCE],
        approval_calls=calls,
    )
    events = list(loop.run(user_message()))

    approval = of_type(events, EventType.TOOL_APPROVAL_REQUIRED)[0]
    assert approval.tool_name == "write_file"
    assert approval.risk_level.value == "write"
    assert approval.approval_metadata["bytes"] == 2
    assert approval.approval_metadata["preview"] == "hi"
    assert calls == ["write_file"]

    result = of_type(events, EventType.TOOL_RESULT)[0]
    assert result.approval_status is ApprovalStatus.ALLOW_ONCE
    assert result.is_error is False
    assert (sandbox.root / "new.txt").read_text(encoding="utf-8") == "hi"


def test_allow_session_remembers_the_tool_for_the_run(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(
        script=[
            [
                call_chunk(
                    call_id="c1",
                    name="write_file",
                    arguments='{"path": "a.txt", "content": "1"}',
                )
            ],
            [
                call_chunk(
                    call_id="c2",
                    name="write_file",
                    arguments='{"path": "b.txt", "content": "2"}',
                )
            ],
            [content_chunk("both written")],
        ]
    )
    calls: list[str] = []
    events = list(
        build_loop(
            provider,
            sandbox,
            approvals=[ApprovalDecision.ALLOW_SESSION],
            approval_calls=calls,
        ).run(user_message())
    )

    assert calls == ["write_file"]
    assert len(of_type(events, EventType.TOOL_APPROVAL_REQUIRED)) == 1
    statuses = [result.approval_status for result in of_type(events, EventType.TOOL_RESULT)]
    assert statuses == [ApprovalStatus.ALLOW_SESSION, ApprovalStatus.ALLOW_SESSION]
    assert (sandbox.root / "a.txt").exists()
    assert (sandbox.root / "b.txt").exists()


def test_deny_returns_a_structured_denial_to_the_model(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(
        script=[
            [
                call_chunk(
                    call_id="c1",
                    name="run_shell",
                    arguments='{"command": "touch denied.txt"}',
                )
            ],
            [content_chunk("Understood, I will not run that.")],
        ]
    )
    events = list(
        build_loop(provider, sandbox, approvals=[ApprovalDecision.DENY]).run(user_message())
    )

    result = of_type(events, EventType.TOOL_RESULT)[0]
    assert result.is_error is True
    assert result.output_text == DENIAL_MESSAGE
    assert result.approval_status is ApprovalStatus.DENIED
    assert not (sandbox.root / "denied.txt").exists()
    assert provider.tool_messages[1] == [DENIAL_MESSAGE]
    completed = of_type(events, EventType.TURN_COMPLETED)[0]
    assert completed.status is TurnStatus.COMPLETED
    assert completed.content == "Understood, I will not run that."


def test_denial_is_the_default_without_any_callback(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(
        script=[
            [call_chunk(call_id="c1", name="run_shell", arguments='{"command": "touch nope.txt"}')],
            [content_chunk("ok")],
        ]
    )
    loop = ChatAgentLoop(
        provider=provider,
        registry=default_registry(sandbox),
        sandbox=sandbox,
        run_config=RunConfig(model_id="fake-model"),
    )
    events = list(loop.run(user_message()))

    assert of_type(events, EventType.TOOL_RESULT)[0].approval_status is ApprovalStatus.DENIED
    assert not (sandbox.root / "nope.txt").exists()


def test_a_disabled_tool_is_never_executed(sandbox: WorkspaceSandbox) -> None:
    registry = default_registry(sandbox, fetcher=lambda url, timeout: (200, "text/plain", "x"))
    provider = ScriptedProvider(
        script=[
            [call_chunk(call_id="c1", name="http_fetch", arguments='{"url": "https://example.com"}')],
            [content_chunk("blocked")],
        ]
    )
    calls: list[str] = []
    events = list(
        build_loop(provider, sandbox, registry=registry, approval_calls=calls).run(user_message())
    )

    assert calls == []
    result = of_type(events, EventType.TOOL_RESULT)[0]
    assert result.is_error is True
    assert "disabled by policy" in result.output_text
    assert result.approval_status is ApprovalStatus.DENIED
    assert "http_fetch" not in [tool.name for tool in provider.requests[0].tools]


def test_unknown_tool_returns_an_error_and_the_loop_continues(
    sandbox: WorkspaceSandbox,
) -> None:
    provider = ScriptedProvider(
        script=[
            [call_chunk(call_id="c1", name="ghost_tool", arguments="{}")],
            [content_chunk("sorry")],
        ]
    )
    events = list(build_loop(provider, sandbox).run(user_message()))

    result = of_type(events, EventType.TOOL_RESULT)[0]
    assert result.is_error is True
    assert "unknown tool: ghost_tool" in result.output_text
    assert of_type(events, EventType.TURN_COMPLETED)[0].stop_reason == "completed"


def test_max_steps_stops_the_loop(sandbox: WorkspaceSandbox) -> None:
    step = [call_chunk(call_id="c", name="read_file", arguments='{"path": "notes.txt"}')]
    provider = ScriptedProvider(script=[list(step), list(step), list(step)])
    events = list(
        build_loop(provider, sandbox, config=RunConfig(model_id="fake-model", max_steps=2)).run(
            user_message()
        )
    )

    completed = of_type(events, EventType.TURN_COMPLETED)[0]
    assert completed.stop_reason == "max_steps"
    assert completed.steps == 2
    assert len(completed.tool_calls) == 2
    assert len(provider.requests) == 2


def test_fallback_tool_call_fence_is_executed(sandbox: WorkspaceSandbox) -> None:
    fence = '```tool_call\n{"name": "read_file", "arguments": {"path": "notes.txt"}}\n```'
    provider = ScriptedProvider(script=[[content_chunk(fence)], [content_chunk("alpha it is")]])
    events = list(build_loop(provider, sandbox).run(user_message()))

    result = of_type(events, EventType.TOOL_RESULT)[0]
    assert "alpha" in result.output_text
    assert of_type(events, EventType.TURN_COMPLETED)[0].content == "alpha it is"


# MARK: - Prompt and metrics


def test_system_prompt_is_inserted_once(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(script=[[content_chunk("ok")]])
    config = RunConfig(model_id="fake-model", system_prompt="Be terse.")
    list(build_loop(provider, sandbox, config=config).run(user_message()))

    first = provider.requests[0].messages
    assert [message.role.value for message in first] == ["system", "user"]
    assert first[0].content == "Be terse."

    with_system = [ChatMessage(role=ChatRole.SYSTEM, content="Custom")]
    with_system.extend(user_message())
    provider2 = ScriptedProvider(script=[[content_chunk("ok")]])
    list(build_loop(provider2, sandbox, config=config).run(with_system))
    assert [message.content for message in provider2.requests[0].messages[:2]] == [
        "Custom",
        "hello",
    ]


def test_metrics_are_measured_and_usage_is_reported_verbatim(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(
        script=[
            [
                content_chunk("ok"),
                usage_chunk(prompt=10, completion=4, thinking=2),
            ]
        ]
    )
    events = list(build_loop(provider, sandbox).run(user_message()))

    metrics_event = of_type(events, EventType.METRICS)[0]
    assert metrics_event.metrics.prompt_tokens == 10
    assert metrics_event.metrics.completion_tokens == 4
    assert metrics_event.metrics.thinking_tokens == 2
    completed = of_type(events, EventType.TURN_COMPLETED)[0]
    assert completed.metrics.prompt_tokens == 10
    assert completed.reasoning.thinking_tokens == 2


def test_metrics_are_unknown_without_usage(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(script=[[content_chunk("ok")]])
    events = list(build_loop(provider, sandbox).run(user_message()))

    metrics = of_type(events, EventType.METRICS)[0].metrics
    assert metrics.prompt_tokens is None
    assert metrics.completion_tokens is None
    assert metrics.thinking_tokens is None


def test_turn_started_is_the_first_event(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(script=[[content_chunk("ok")]])
    events = list(build_loop(provider, sandbox).run(user_message(), run_id="run-9", turn_id="t-9"))

    assert events[0].type == "turn_started"
    assert events[0].run_id == "run-9"
    assert events[0].turn_id == "t-9"
    assert all(event.run_id == "run-9" for event in events)


# MARK: - Errors and cancellation


def test_provider_error_emits_an_error_and_an_error_turn(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(script=[ProviderUnavailableError("local server is down")])
    events = list(build_loop(provider, sandbox).run(user_message()))

    error = of_type(events, EventType.ERROR)[0]
    assert error.code == "provider_unavailable"
    assert "local server is down" in error.message
    completed = of_type(events, EventType.TURN_COMPLETED)[0]
    assert completed.status is TurnStatus.ERROR
    assert completed.stop_reason == "provider_unavailable"


def test_cancellation_mid_stream_emits_cancelled(sandbox: WorkspaceSandbox) -> None:
    def handler(request: StreamRequest, cancel: threading.Event) -> Iterator[ProviderChunk]:
        yield content_chunk("first")
        cancel.set()
        yield content_chunk("second")

    provider = CallbackProvider(handler=handler)
    events = list(build_loop(provider, sandbox).run(user_message()))

    assert events[-1].type == "cancelled"
    assert [event.type for event in events].count("turn_completed") == 0
    assert text_of(events, EventType.CONTENT_DELTA) == "first"


def test_cancellation_before_tool_execution_emits_cancelled(
    sandbox: WorkspaceSandbox,
) -> None:
    cancel = threading.Event()

    def request_approval(call: object, risk: object, metadata: object) -> ApprovalDecision:
        cancel.set()
        return ApprovalDecision.ALLOW_ONCE

    provider = ScriptedProvider(
        script=[
            [
                call_chunk(
                    call_id="c1",
                    name="write_file",
                    arguments='{"path": "x.txt", "content": "1"}',
                )
            ]
        ]
    )
    loop = ChatAgentLoop(
        provider=provider,
        registry=default_registry(sandbox),
        sandbox=sandbox,
        run_config=RunConfig(model_id="fake-model"),
        request_approval=request_approval,
        cancel=cancel,
    )
    events = list(loop.run(user_message()))

    assert events[-1].type == "cancelled"
    assert not (sandbox.root / "x.txt").exists()


def test_api_key_never_appears_in_serialized_events(sandbox: WorkspaceSandbox) -> None:
    secret = "sk-live-do-not-leak-me"
    with FakeLLMServer() as server:
        server.queue_status(401, '{"error": {"message": "bad key sk-live-do-not-leak-me"}}')
        provider = OpenAIChatProvider(provider_config(server), api_key=secret)
        events = list(build_loop(provider, sandbox).run(user_message()))

        blob = "\n".join(event_to_json(event) for event in events)
        assert secret not in blob
        assert "[redacted]" in blob
        assert provider.config.model_id == "fake-model"


def test_tool_records_carry_arguments_and_duration(sandbox: WorkspaceSandbox) -> None:
    provider = ScriptedProvider(
        script=[
            [call_chunk(call_id="c1", name="read_file", arguments='{"path": "notes.txt"}')],
            [content_chunk("done")],
        ]
    )
    events = list(build_loop(provider, sandbox).run(user_message()))
    record = of_type(events, EventType.TURN_COMPLETED)[0].tool_calls[0]

    assert isinstance(record, ToolCallRecord)
    assert record.tool_name == "read_file"
    assert record.arguments == {"path": "notes.txt"}
    assert record.duration_ms is not None and record.duration_ms >= 0
    assert record.output_text


def test_turn_metrics_is_a_strict_model() -> None:
    with pytest.raises(ValidationError):
        TurnMetrics(ttft_ms=-1)
