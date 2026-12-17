"""Fake loopback OpenAI-compatible SSE server and scripted provider.

Everything here lives on ``127.0.0.1`` in a private ephemeral port; no test ever
leaves the machine. The server speaks the exact wire shape a local Ollama,
LM Studio, llama.cpp or vLLM server speaks, so the real
:class:`pip_chat.providers.OpenAIChatProvider` is exercised end to end.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from pip_chat.contracts import StreamRequest
from pip_chat.errors import ProviderUnavailableError
from pip_chat.providers import ProviderChunk


@dataclass(frozen=True)
class RecordedRequest:
    """One HTTP request the fake server received."""

    method: str
    path: str
    headers: dict[str, str]
    body: dict[str, Any]


def frame(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: Sequence[Mapping[str, Any]] | None = None,
    finish_reason: str | None = None,
    usage: Mapping[str, Any] | None = None,
    model: str = "fake-model",
) -> dict[str, Any]:
    """Build one OpenAI ``chat.completion.chunk`` payload."""

    delta: dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning"] = reasoning
    if reasoning_content is not None:
        delta["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        delta["tool_calls"] = list(tool_calls)
    payload: dict[str, Any] = {
        "id": "chatcmpl-fake",
        "object": "chat.completion.chunk",
        "created": 1_700_000_000,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        payload["usage"] = dict(usage)
    return payload


def tool_call_delta(
    *,
    index: int = 0,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> dict[str, Any]:
    """Build one streamed ``tool_calls`` delta entry."""

    entry: dict[str, Any] = {"index": index, "type": "function"}
    if call_id is not None:
        entry["id"] = call_id
    function: dict[str, Any] = {}
    if name is not None:
        function["name"] = name
    if arguments is not None:
        function["arguments"] = arguments
    entry["function"] = function
    return entry


def sse_bytes(raw_frames: Sequence[Mapping[str, Any] | bytes | str]) -> bytes:
    """Encode payloads as an SSE body terminated by ``data: [DONE]``."""

    parts: list[bytes] = []
    for raw in raw_frames:
        if isinstance(raw, bytes):
            data = raw
        elif isinstance(raw, str):
            data = raw.encode("utf-8")
        else:
            data = json.dumps(raw, ensure_ascii=False).encode("utf-8")
        parts.append(b"data: " + data + b"\n\n")
    parts.append(b"data: [DONE]\n\n")
    return b"".join(parts)


@dataclass
class _ScriptedResponse:
    status: int
    content_type: str
    body: bytes
    frame_delay_s: float = 0.0


class FakeLLMServer:
    """A scripted OpenAI-compatible server bound to an ephemeral loopback port."""

    def __init__(self) -> None:
        self.requests: list[RecordedRequest] = []
        self.ollama_tags: Any = None
        self.openai_models: Any = None
        self.raw_get_routes: dict[str, tuple[int, Any]] = {}
        self.raw_post_routes: dict[str, tuple[int, Any]] = {}
        self._sse_queue: list[_ScriptedResponse] = []
        self._json_queue: list[_ScriptedResponse] = []
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self._thread.start()

    # MARK: - Lifecycle

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> FakeLLMServer:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # MARK: - Scripting

    def queue_sse(
        self,
        raw_frames: Sequence[Mapping[str, Any] | bytes | str],
        *,
        delay_s: float = 0.0,
        content_type: str = "text/event-stream",
    ) -> None:
        with self._lock:
            self._sse_queue.append(
                _ScriptedResponse(200, content_type, sse_bytes(raw_frames), delay_s)
            )

    def queue_status(
        self, status: int, body: str, *, content_type: str = "application/json"
    ) -> None:
        with self._lock:
            self._sse_queue.append(
                _ScriptedResponse(status, content_type, body.encode("utf-8"))
            )

    def queue_json(self, payload: Any, *, status: int = 200) -> None:
        with self._lock:
            self._json_queue.append(
                _ScriptedResponse(
                    status,
                    "application/json",
                    json.dumps(payload).encode("utf-8"),
                )
            )

    def last_request(self) -> RecordedRequest:
        return self.requests[-1]

    # MARK: - Handler plumbing

    def _next(self, queue: list[_ScriptedResponse]) -> _ScriptedResponse:
        with self._lock:
            if not queue:
                return _ScriptedResponse(
                    599,
                    "application/json",
                    json.dumps({"error": "no scripted response"}).encode("utf-8"),
                )
            return queue.pop(0)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except json.JSONDecodeError:
                    body = {}
                server.requests.append(
                    RecordedRequest(
                        method="POST",
                        path=self.path,
                        headers={key.lower(): value for key, value in self.headers.items()},
                        body=body if isinstance(body, dict) else {},
                    )
                )
                if self.path in server.raw_post_routes:
                    status, payload = server.raw_post_routes[self.path]
                    self._write_json(status, payload)
                    return
                response = server._next(server._sse_queue)
                self._write(response)

            def do_GET(self) -> None:
                server.requests.append(
                    RecordedRequest(
                        method="GET",
                        path=self.path,
                        headers={key.lower(): value for key, value in self.headers.items()},
                        body={},
                    )
                )
                if self.path in server.raw_get_routes:
                    status, payload = server.raw_get_routes[self.path]
                    self._write_json(status, payload)
                    return
                if self.path == "/api/tags" and server.ollama_tags is not None:
                    self._write_json(200, server.ollama_tags)
                    return
                if self.path == "/v1/models" and server.openai_models is not None:
                    self._write_json(200, server.openai_models)
                    return
                self._write_json(404, {"error": "not found"})

            def _write_json(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                with contextlib.suppress(OSError):
                    self.wfile.write(body)

            def _write(self, response: _ScriptedResponse) -> None:
                self.send_response(response.status)
                self.send_header("Content-Type", response.content_type)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                with contextlib.suppress(OSError):
                    if response.frame_delay_s > 0:
                        for line in response.body.split(b"\n"):
                            self.wfile.write(line + b"\n")
                            self.wfile.flush()
                            time.sleep(response.frame_delay_s)
                    else:
                        self.wfile.write(response.body)
                    self.wfile.flush()

        return _Handler


@dataclass
class CallbackProvider:
    """A provider whose stream body is an arbitrary generator function."""

    handler: Callable[[StreamRequest, threading.Event], Iterator[ProviderChunk]]
    requests: list[StreamRequest] = field(default_factory=list)

    def stream(
        self, request: StreamRequest, cancel: threading.Event
    ) -> Iterator[ProviderChunk]:
        self.requests.append(request)
        return self.handler(request, cancel)


@dataclass
class ScriptedProvider:
    """A :class:`pip_chat.providers.ChatProvider` driven by an explicit script.

    Each entry of ``script`` is one step's chunk list. An entry may also be an
    exception instance, which is raised instead of yielding chunks.
    """

    script: list[list[ProviderChunk] | Exception]
    requests: list[StreamRequest] = field(default_factory=list)
    on_chunk: Callable[[int], None] | None = None
    preview_requests: list[list[str]] = field(default_factory=list)

    def stream(
        self, request: StreamRequest, cancel: threading.Event
    ) -> Iterator[ProviderChunk]:
        self.requests.append(request)
        self.preview_requests.append([message.role.value for message in request.messages])
        if not self.script:
            raise ProviderUnavailableError("the scripted provider ran out of steps")
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        for index, chunk in enumerate(step):
            if self.on_chunk is not None:
                self.on_chunk(index)
            if cancel.is_set():
                return
            yield chunk

    @property
    def tool_messages(self) -> list[list[str]]:
        """Content of every tool message the loop appended, per request."""

        return [
            [message.content for message in request.messages if message.role.value == "tool"]
            for request in self.requests
        ]
