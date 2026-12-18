"""Streaming chat providers (OpenAI-compatible HTTP/SSE + local Apple-Silicon MLX).

Local-first by construction: the default endpoints are loopback Ollama
(``127.0.0.1:11434``), LM Studio (``127.0.0.1:1234``), and the crash-isolated
Apple-Silicon MLX worker (``mlx://local``). A remote endpoint is reached only
when ``ProviderConfig.allow_remote`` is true *and* an API key is supplied for
that request; otherwise the client fails closed before opening a socket. The
key lives only in memory for the duration of the call — it is never logged,
serialized, or placed in an error message.

HTTP transport is ``http.client`` (standard library, zero heavyweight
dependencies) so real SSE frames can be read line-by-line and a
``threading.Event`` can stop the stream promptly. Local MLX inference runs in
:mod:`pip_chat.mlx_worker` guarded by :class:`pip_chat.memory_lease.MemoryLeaseManager`.
Both providers implement :class:`ChatProvider` identically so
:class:`pip_chat.agent_loop.ChatAgentLoop` works unchanged across Ollama and MLX.
"""

from __future__ import annotations

import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from pip_chat.contracts import (
    DEFAULT_BASE_URLS,
    ProviderConfig,
    ProviderPreset,
    ReasoningEffort,
    StreamRequest,
    is_loopback_host,
    parse_base_url,
)
from pip_chat.errors import (
    MissingApiKeyError,
    ProviderError,
    ProviderProtocolError,
    ProviderUnavailableError,
    RemoteOptInRequiredError,
    RunCancelled,
    sanitize_secrets,
)
from pip_chat.memory_lease import (
    MemoryLeaseManager,
    estimate_model_bytes,
)
from pip_chat.mlx_worker import (
    MlxWorkerClient,
    discover_local_mlx_models,
    resolve_local_model_path,
)

MAX_DISCOVERY_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_LINE_BYTES = 1024 * 1024


class ChunkKind(StrEnum):
    REASONING = "reasoning"
    CONTENT = "content"
    TOOL_CALL = "tool_call"
    USAGE = "usage"
    FINISH = "finish"


@dataclass(frozen=True)
class UsagePayload:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    thinking_tokens: int | None = None
    # Input tokens the server reused from its prompt cache instead of re-reading
    # (OpenAI-style ``prompt_tokens_details.cached_tokens``); None when unreported.
    cached_prompt_tokens: int | None = None


@dataclass(frozen=True)
class ProviderChunk:
    """One decoded SSE delta. Only the fields relevant to ``kind`` are set."""

    kind: ChunkKind
    text: str = ""
    tool_index: int = 0
    tool_id: str | None = None
    tool_name: str | None = None
    arguments_delta: str = ""
    usage: UsagePayload | None = None
    finish_reason: str | None = None


class ChatProvider(Protocol):
    """The seam the agent loop talks to (real HTTP client, MLX worker, or test double)."""

    def stream(
        self, request: StreamRequest, cancel: threading.Event
    ) -> Iterator[ProviderChunk]: ...


class _OptionalFieldRejected(ProviderError):
    """The endpoint returned HTTP 400 for an optional streaming/reasoning field."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


_ReasoningEffortRejected = _OptionalFieldRejected


def resolve_api_key(
    config: ProviderConfig,
    explicit: str | None,
    environment: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve a request key: explicit header first, then the named env var."""

    if explicit:
        return explicit
    if config.api_key_env:
        env = os.environ if environment is None else environment
        return env.get(config.api_key_env) or None
    return None


def assert_endpoint_allowed(config: ProviderConfig, api_key: str | None) -> None:
    """Fail closed for a non-loopback endpoint without opt-in and a key."""

    if config.is_loopback:
        return
    if not config.allow_remote:
        raise RemoteOptInRequiredError(
            "Refusing to contact a non-loopback endpoint: allow_remote is disabled"
        )
    if not api_key:
        raise MissingApiKeyError(
            "A remote endpoint requires an API key for this request (Keychain / header / env)"
        )


def _parse_usage(raw: Mapping[str, Any]) -> UsagePayload:
    def _int(value: Any) -> int | None:
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    thinking: int | None = None
    details = raw.get("completion_tokens_details")
    if isinstance(details, dict):
        thinking = _int(details.get("reasoning_tokens"))
    if thinking is None:
        thinking = _int(raw.get("thinking_tokens"))
    cached: int | None = None
    prompt_details = raw.get("prompt_tokens_details")
    if isinstance(prompt_details, dict):
        cached = _int(prompt_details.get("cached_tokens"))
    return UsagePayload(
        prompt_tokens=_int(raw.get("prompt_tokens")),
        completion_tokens=_int(raw.get("completion_tokens")),
        thinking_tokens=thinking,
        cached_prompt_tokens=cached,
    )


class OpenAIChatProvider:
    """Real streaming client for any OpenAI-compatible ``/chat/completions``."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        api_key: str | None = None,
        clock: Callable[[], float] = time.perf_counter,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    ) -> None:
        self._config = config
        self._api_key = api_key
        self._clock = clock
        self._max_line_bytes = max_line_bytes
        self._last_ttft_ms: float | None = None
        self._last_total_ms: float | None = None

    @property
    def config(self) -> ProviderConfig:
        return self._config

    @property
    def last_ttft_ms(self) -> float | None:
        return self._last_ttft_ms

    @property
    def last_total_ms(self) -> float | None:
        return self._last_total_ms

    def stream(
        self, request: StreamRequest, cancel: threading.Event
    ) -> Iterator[ProviderChunk]:
        assert_endpoint_allowed(self._config, self._api_key)
        include_effort = request.reasoning_effort is not ReasoningEffort.OFF
        include_stream_options = True
        started = self._clock()
        first_token_at: float | None = None
        try:
            while True:
                try:
                    for chunk in self._stream_once(
                        request,
                        cancel,
                        include_effort,
                        include_stream_options=include_stream_options,
                    ):
                        if first_token_at is None and chunk.kind in {
                            ChunkKind.CONTENT,
                            ChunkKind.REASONING,
                        }:
                            first_token_at = self._clock()
                        yield chunk
                    break
                except _OptionalFieldRejected as rejected:
                    detail_lower = rejected.detail.lower()
                    if include_stream_options and "stream_options" in detail_lower:
                        include_stream_options = False
                    elif include_effort:
                        include_effort = False
                    elif include_stream_options:
                        include_stream_options = False
                    else:
                        raise ProviderUnavailableError(
                            self._failure("HTTP 400", rejected.detail)
                        ) from None
        finally:
            finished = self._clock()
            self._last_ttft_ms = (
                None if first_token_at is None else round((first_token_at - started) * 1000, 3)
            )
            self._last_total_ms = round((finished - started) * 1000, 3)

    # MARK: - Request construction

    def _payload(
        self,
        request: StreamRequest,
        include_effort: bool,
        *,
        include_stream_options: bool = True,
    ) -> dict[str, Any]:
        model = request.model_id or self._config.model_id
        if not model:
            raise ProviderError("No model selected for this chat request")
        payload: dict[str, Any] = {
            "model": model,
            "messages": [message.to_openai() for message in request.messages],
            "stream": True,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
        }
        if include_stream_options:
            payload["stream_options"] = {"include_usage": True}
        if request.tools:
            payload["tools"] = [tool.to_openai() for tool in request.tools]
        if include_effort and request.reasoning_effort is not ReasoningEffort.OFF:
            payload["reasoning_effort"] = request.reasoning_effort.value
        return payload

    def _connection(self) -> tuple[http.client.HTTPConnection, str]:
        scheme, host, port, path = parse_base_url(self._config.base_url)
        timeout = self._config.timeout_s
        connection: http.client.HTTPConnection
        if scheme == "https":
            connection = http.client.HTTPSConnection(host, port, timeout=timeout)
        else:
            connection = http.client.HTTPConnection(host, port, timeout=timeout)
        return connection, f"{path}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": "PipChat/0.3",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    # MARK: - Streaming

    def _stream_once(
        self,
        request: StreamRequest,
        cancel: threading.Event,
        include_effort: bool,
        *,
        include_stream_options: bool = True,
    ) -> Iterator[ProviderChunk]:
        payload = self._payload(
            request, include_effort, include_stream_options=include_stream_options
        )
        connection, path = self._connection()
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            try:
                connection.request("POST", path, body=body, headers=self._headers())
                response = connection.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                raise ProviderUnavailableError(
                    self._failure("request failed", exc)
                ) from None

            if response.status == 400 and (include_effort or include_stream_options):
                detail = response.read(8_192).decode("utf-8", errors="replace")
                raise _OptionalFieldRejected(detail)
            if response.status != 200:
                detail = response.read(8_192).decode("utf-8", errors="replace")
                raise ProviderUnavailableError(
                    self._failure(f"HTTP {response.status}", detail)
                )

            try:
                yield from self._decode(response, cancel)
            except (OSError, http.client.HTTPException) as exc:
                raise ProviderUnavailableError(self._failure("stream failed", exc)) from None
        finally:
            connection.close()

    def _failure(self, prefix: str, detail: object) -> str:
        text = detail if isinstance(detail, str) else f"{type(detail).__name__}: {detail}"
        return sanitize_secrets(
            f"{self._config.preset.value} {prefix}: {text}", [self._api_key]
        )

    def _decode(
        self, response: http.client.HTTPResponse, cancel: threading.Event
    ) -> Iterator[ProviderChunk]:
        for raw in self._iter_lines(response, cancel):
            line = raw.strip()
            if not line or line.startswith(b":"):
                continue
            if not line.startswith(b"data:"):
                continue
            data = line[len(b"data:") :].strip()
            if data == b"[DONE]":
                return
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                raise ProviderProtocolError("Malformed SSE JSON frame from provider") from None
            if not isinstance(payload, dict):
                raise ProviderProtocolError("SSE frame is not a JSON object")
            yield from self._chunks(payload)

    def _iter_lines(
        self, response: http.client.HTTPResponse, cancel: threading.Event
    ) -> Iterator[bytes]:
        while True:
            if cancel.is_set():
                raise RunCancelled("cancelled while streaming")
            try:
                raw = response.readline()
            except TimeoutError:
                raise ProviderUnavailableError("Provider stream timed out") from None
            if not raw:
                return
            if len(raw) > self._max_line_bytes:
                raise ProviderProtocolError("Provider sent an oversized SSE frame")
            yield raw

    def _chunks(self, payload: dict[str, Any]) -> Iterator[ProviderChunk]:
        error = payload.get("error")
        if error is not None:
            raise ProviderError(self._failure("provider error", json.dumps(error)[:500]))
        usage = payload.get("usage")
        if isinstance(usage, dict):
            yield ProviderChunk(kind=ChunkKind.USAGE, usage=_parse_usage(usage))
        choices = payload.get("choices")
        if not isinstance(choices, list):
            return
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                yield from self._delta_chunks(delta)
            finish_reason = choice.get("finish_reason")
            if isinstance(finish_reason, str) and finish_reason:
                yield ProviderChunk(kind=ChunkKind.FINISH, finish_reason=finish_reason)

    def _delta_chunks(self, delta: dict[str, Any]) -> Iterator[ProviderChunk]:
        reasoning = delta.get("reasoning")
        if not isinstance(reasoning, str):
            reasoning = delta.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            yield ProviderChunk(kind=ChunkKind.REASONING, text=reasoning)
        content = delta.get("content")
        if isinstance(content, str) and content:
            yield ProviderChunk(kind=ChunkKind.CONTENT, text=content)
        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            for entry in tool_calls:
                if not isinstance(entry, dict):
                    continue
                function = entry.get("function")
                function = function if isinstance(function, dict) else {}
                index = entry.get("index")
                name = function.get("name")
                arguments = function.get("arguments")
                yield ProviderChunk(
                    kind=ChunkKind.TOOL_CALL,
                    tool_index=index if isinstance(index, int) else 0,
                    tool_id=entry.get("id") if isinstance(entry.get("id"), str) else None,
                    tool_name=name if isinstance(name, str) else None,
                    arguments_delta=arguments if isinstance(arguments, str) else "",
                )


# MARK: - Local Apple-Silicon MLX provider


class MlxLocalProvider:
    """Streaming local MLX provider backed by :class:`MlxWorkerClient` and a 48 GB memory lease.

    Implements the exact :class:`ChatProvider` streaming seam as
    :class:`OpenAIChatProvider` so :class:`pip_chat.agent_loop.ChatAgentLoop`
    runs unchanged on local MLX checkpoints and attached LoRA adapters.
    """

    def __init__(
        self,
        config: ProviderConfig,
        *,
        worker: MlxWorkerClient | None = None,
        lease_manager: MemoryLeaseManager | None = None,
        clock: Callable[[], float] = time.perf_counter,
        estimated_model_bytes: int | None = None,
        search_dirs: Sequence[Path | str] | None = None,
        extra_options: Mapping[str, Any] | None = None,
    ) -> None:
        self._config = config
        self._owns_worker = worker is None
        self._search_dirs = list(search_dirs) if search_dirs is not None else None
        self._worker = (
            worker
            if worker is not None
            else MlxWorkerClient(search_dirs=self._search_dirs)
        )
        self._lease_manager = (
            lease_manager
            if lease_manager is not None
            else MemoryLeaseManager(
                mlx_stats_provider=self._worker.memory_stats,
                on_release_idle_mlx=self._release_idle_model,
            )
        )
        self._clock = clock
        self._estimated_model_bytes = estimated_model_bytes
        self._extra_options = dict(extra_options or {})
        self._last_ttft_ms: float | None = None
        self._last_total_ms: float | None = None
        self._last_generation_tps: float | None = None
        self._last_peak_memory_bytes: int | None = None
        self._last_active_memory_bytes: int | None = None

    @property
    def config(self) -> ProviderConfig:
        return self._config

    @property
    def worker(self) -> MlxWorkerClient:
        return self._worker

    @property
    def lease_manager(self) -> MemoryLeaseManager:
        return self._lease_manager

    @property
    def last_ttft_ms(self) -> float | None:
        return self._last_ttft_ms

    @property
    def last_total_ms(self) -> float | None:
        return self._last_total_ms

    @property
    def last_generation_tps(self) -> float | None:
        return self._last_generation_tps

    @property
    def last_peak_memory_bytes(self) -> int | None:
        return self._last_peak_memory_bytes

    @property
    def last_active_memory_bytes(self) -> int | None:
        return self._last_active_memory_bytes

    def _release_idle_model(self) -> None:
        if self._worker.is_alive:
            self._worker.unload_model()

    def close(self) -> None:
        """Close the underlying worker if owned by this provider."""

        if self._owns_worker:
            self._worker.close()

    def __enter__(self) -> MlxLocalProvider:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _estimate_bytes(self, model_id: str) -> int:
        if self._estimated_model_bytes is not None:
            return self._estimated_model_bytes
        resolved = resolve_local_model_path(model_id, search_dirs=self._search_dirs)
        return estimate_model_bytes(model_id, checkpoint_path=resolved)

    def stream(
        self, request: StreamRequest, cancel: threading.Event
    ) -> Iterator[ProviderChunk]:
        if cancel.is_set():
            raise RunCancelled("cancelled before streaming")
        model_id = request.model_id or self._config.model_id
        if not model_id:
            raise ProviderError("No model selected for this chat request")

        adapter_path = (
            request.adapter_path
            if request.adapter_path is not None
            else self._config.adapter_path
        )
        adapter_scale = (
            request.adapter_scale
            if request.adapter_scale is not None
            else self._config.adapter_scale
        )
        estimated = self._estimate_bytes(model_id)

        started = self._clock()
        first_token_at: float | None = None
        try:
            with self._lease_manager.lease(
                owner="mlx_chat",
                model_id=model_id,
                estimated_bytes=estimated,
                metadata={
                    "adapter_path": adapter_path,
                    "adapter_scale": adapter_scale,
                },
            ):
                for event in self._worker.stream_chat(
                    model_id=model_id,
                    messages=[message.to_openai() for message in request.messages],
                    tools=[tool.to_openai() for tool in request.tools],
                    temperature=request.temperature,
                    top_p=request.top_p,
                    max_tokens=request.max_tokens,
                    reasoning_effort=request.reasoning_effort.value,
                    adapter_path=adapter_path,
                    adapter_scale=adapter_scale,
                    extra_options=self._extra_options or None,
                    cancel=cancel,
                ):
                    if cancel.is_set():
                        raise RunCancelled("cancelled while streaming")
                    if event.kind == "delta":
                        text = str(event.data.get("text", ""))
                        if text:
                            if first_token_at is None:
                                first_token_at = self._clock()
                            yield ProviderChunk(kind=ChunkKind.CONTENT, text=text)
                    elif event.kind == "reasoning":
                        text = str(event.data.get("text", ""))
                        if text:
                            if first_token_at is None:
                                first_token_at = self._clock()
                            yield ProviderChunk(kind=ChunkKind.REASONING, text=text)
                    elif event.kind == "tool_call":
                        yield ProviderChunk(
                            kind=ChunkKind.TOOL_CALL,
                            tool_index=int(event.data.get("index", 0)),
                            tool_id=(
                                str(event.data["id"])
                                if isinstance(event.data.get("id"), str)
                                else None
                            ),
                            tool_name=(
                                str(event.data["name"])
                                if isinstance(event.data.get("name"), str)
                                else None
                            ),
                            arguments_delta=str(event.data.get("arguments", "")),
                        )
                    elif event.kind == "done":
                        data = event.data
                        prompt_tokens = _optional_non_bool_int(data.get("prompt_tokens"))
                        completion_tokens = _optional_non_bool_int(data.get("completion_tokens"))
                        thinking_tokens = _optional_non_bool_int(data.get("thinking_tokens"))
                        if (
                            prompt_tokens is not None
                            or completion_tokens is not None
                            or thinking_tokens is not None
                        ):
                            yield ProviderChunk(
                                kind=ChunkKind.USAGE,
                                usage=UsagePayload(
                                    prompt_tokens=prompt_tokens,
                                    completion_tokens=completion_tokens,
                                    thinking_tokens=thinking_tokens,
                                ),
                            )
                        tps = data.get("generation_tps")
                        if isinstance(tps, (int, float)) and not isinstance(tps, bool):
                            self._last_generation_tps = float(tps)
                        peak = _optional_non_bool_int(data.get("peak_memory_bytes"))
                        active = _optional_non_bool_int(data.get("active_memory_bytes"))
                        if peak is not None:
                            self._last_peak_memory_bytes = peak
                        if active is not None:
                            self._last_active_memory_bytes = active
                        finish_reason = data.get("finish_reason")
                        if isinstance(finish_reason, str) and finish_reason:
                            yield ProviderChunk(
                                kind=ChunkKind.FINISH,
                                finish_reason=finish_reason,
                            )
        finally:
            finished = self._clock()
            self._last_ttft_ms = (
                None if first_token_at is None else round((first_token_at - started) * 1000, 3)
            )
            self._last_total_ms = round((finished - started) * 1000, 3)


def _optional_non_bool_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def create_chat_provider(
    config: ProviderConfig,
    *,
    api_key: str | None = None,
    worker: MlxWorkerClient | None = None,
    lease_manager: MemoryLeaseManager | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> OpenAIChatProvider | MlxLocalProvider:
    """Instantiate the right streaming provider for ``config.preset``."""

    if config.preset is ProviderPreset.MLX_LOCAL:
        return MlxLocalProvider(
            config,
            worker=worker,
            lease_manager=lease_manager,
            clock=clock,
        )
    return OpenAIChatProvider(config, api_key=api_key, clock=clock)


# MARK: - Model discovery


def _discovery_urls(config: ProviderConfig) -> list[str]:
    base = config.base_url.rstrip("/")
    if config.preset is ProviderPreset.LOCAL_OLLAMA:
        root = base[: -len("/v1")] if base.endswith("/v1") else base
        return [f"{root}/api/tags", f"{base}/models"]
    return [f"{base}/models"]


def _get_json(url: str, api_key: str | None, timeout_s: float) -> Any:
    headers = {"Accept": "application/json", "User-Agent": "PipChat/0.3"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        raw = response.read(MAX_DISCOVERY_BYTES)
    return json.loads(raw.decode("utf-8", errors="replace"))


def _models_from_payload(payload: Any) -> list[str]:
    names: list[str] = []
    if not isinstance(payload, dict):
        return names
    models = payload.get("models")
    if isinstance(models, list):
        for entry in models:
            if isinstance(entry, str):
                names.append(entry)
            elif isinstance(entry, dict):
                for key in ("name", "model", "id"):
                    value = entry.get(key)
                    if isinstance(value, str) and value:
                        names.append(value)
                        break
    data = payload.get("data")
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict):
                value = entry.get("id")
                if isinstance(value, str) and value:
                    names.append(value)
    return names


def discover_models(
    config: ProviderConfig,
    *,
    api_key: str | None = None,
    timeout_s: float = 10.0,
    search_dirs: Sequence[Path | str] | None = None,
) -> list[str]:
    """List every installed model for the active provider.

    No capability filtering happens here: vision-only, text, reasoning and
    tool-capable models are all returned exactly as the server or local MLX
    cache reports them.
    """

    if config.preset is ProviderPreset.MLX_LOCAL:
        models = discover_local_mlx_models(search_dirs=search_dirs)
        return sorted({model.model_id for model in models if model.model_id})

    assert_endpoint_allowed(config, api_key)
    errors: list[str] = []
    for url in _discovery_urls(config):
        try:
            payload = _get_json(url, api_key, timeout_s)
        except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
            errors.append(sanitize_secrets(f"{type(exc).__name__}: {exc}", [api_key]))
            continue
        names = _models_from_payload(payload)
        if names:
            return sorted({name for name in names if name})
    detail = "; ".join(errors[-2:]) if errors else "no models reported"
    raise ProviderUnavailableError(
        sanitize_secrets(f"{config.preset.value} model discovery failed: {detail}", [api_key])
    )


def provider_presets() -> list[dict[str, str]]:
    """The preset list the Swift settings pane renders."""

    return [
        {"preset": preset.value, "base_url": DEFAULT_BASE_URLS[preset]}
        for preset in ProviderPreset
    ]


def normalize_base_url(value: str) -> str:
    """Trim trailing slashes and reject an unusable URL early."""

    trimmed = value.strip().rstrip("/")
    if trimmed == DEFAULT_BASE_URLS[ProviderPreset.MLX_LOCAL]:
        return trimmed
    parts = urllib.parse.urlsplit(trimmed)
    if not parts.hostname or parts.scheme not in {"http", "https"}:
        raise ValueError("base_url must be an http(s) URL with a host")
    if not is_loopback_host(parts.hostname) and parts.scheme != "https":
        raise ValueError("remote endpoints must use https://")
    return trimmed
