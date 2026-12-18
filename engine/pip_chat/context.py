"""What the model sees next: a per-thread context breakdown.

``build_context_preview`` mirrors exactly how :meth:`ChatDaemon.stream_turn`
and :class:`ChatAgentLoop` assemble a request — the system instructions, the
final text of every completed earlier turn, the enabled tool descriptions and
(when a document collection is attached) a capped block of retrieved text — and
reports each piece with a character count and a clearly labeled ≈4-chars-per-
token estimate. It never invents a tokenizer count: the only measured number is
the ``prompt_tokens`` a model server already reported for an earlier reply.

``probe_context_window`` asks a *loopback* Ollama or LM Studio server how large
the model's context window is. Remote endpoints and local MLX are never probed;
their window is reported as unknown with a reason.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .contracts import (
    ChatMessage,
    ChatRole,
    ContextSegment,
    ContextSegmentKind,
    ContextWindowInfo,
    ModelMemoryInfo,
    ProviderConfig,
    ProviderPreset,
    ThreadContextPreview,
    ThreadRecord,
    ToolDefinition,
    TurnRecord,
    TurnStatus,
    estimate_tokens,
)
from .memory_lease import MlxMemorySnapshot
from .mlx_worker import resolve_local_model_path

PREVIEW_CHARS = 160
PROBE_TIMEOUT_S = 2.0
PROBE_CACHE_TTL_S = 60.0
MEMORY_CACHE_TTL_S = 5.0
MAX_PROBE_BYTES = 4 * 1024 * 1024


_MARKDOWN_NOISE = re.compile(r"(\*\*|__|`+|^#{1,6}\s+)", re.MULTILINE)


def _preview(text: str) -> str:
    """One-line display excerpt; drops Markdown emphasis marks (sizes use the raw text)."""

    flattened = " ".join(_MARKDOWN_NOISE.sub("", text).split())
    if len(flattened) <= PREVIEW_CHARS:
        return flattened
    return flattened[: PREVIEW_CHARS - 1].rstrip() + "…"


def turn_context_text(turn: TurnRecord) -> str | None:
    """What the model receives for one stored turn, or None when it isn't sent.

    The single source of truth shared by :meth:`ChatDaemon._history` (the real
    request) and :func:`build_context_preview` (what Details → Context shows):
    streaming turns and turns the user left out are skipped, a user edit
    (``context_override``) replaces the transcript text, and an assistant turn
    with no text (stopped or failed) is skipped.
    """

    if turn.status == TurnStatus.STREAMING.value or turn.context_excluded:
        return None
    text = turn.context_override if turn.context_override is not None else turn.content
    if turn.role == ChatRole.USER.value:
        return text
    if turn.role == ChatRole.ASSISTANT.value:
        return text or None
    return None


def history_messages(turns: Sequence[TurnRecord]) -> list[ChatMessage]:
    messages: list[ChatMessage] = []
    for turn in turns:
        text = turn_context_text(turn)
        if text is None:
            continue
        role = ChatRole.USER if turn.role == ChatRole.USER.value else ChatRole.ASSISTANT
        messages.append(ChatMessage(role=role, content=text))
    return messages


def build_context_preview(
    *,
    thread: ThreadRecord,
    turns: Sequence[TurnRecord],
    model_id: str,
    app_system_prompt: str,
    tool_definitions: Sequence[ToolDefinition],
    window: ContextWindowInfo,
    rag_collection_name: str | None = None,
    memory: ModelMemoryInfo | None = None,
) -> ThreadContextPreview:
    segments: list[ContextSegment] = []

    if thread.system_prompt:
        instructions, source = thread.system_prompt, "chat"
    elif app_system_prompt:
        instructions, source = app_system_prompt, "app_default"
    else:
        instructions, source = "", "none"
    if instructions:
        segments.append(
            ContextSegment(
                kind=ContextSegmentKind.INSTRUCTIONS,
                label=(
                    "Instructions for this chat"
                    if source == "chat"
                    else "Default instructions (all chats)"
                ),
                role=ChatRole.SYSTEM.value,
                chars=len(instructions),
                estimated_tokens=estimate_tokens(len(instructions)),
                preview=_preview(instructions),
                text=instructions,
            )
        )

    saw_reasoning = False
    saw_tool_calls = False
    skipped_empty = 0
    last_measured: TurnRecord | None = None
    for turn in turns:
        if turn.status == TurnStatus.STREAMING.value:
            continue
        if turn.role not in {ChatRole.USER.value, ChatRole.ASSISTANT.value}:
            continue
        is_user = turn.role == ChatRole.USER.value
        if not is_user:
            if turn.reasoning_text:
                saw_reasoning = True
            if turn.tool_calls:
                saw_tool_calls = True
            if turn.prompt_tokens is not None:
                last_measured = turn
        sent = turn_context_text(turn)
        edited = turn.context_override is not None
        shown = turn.context_override if edited else turn.content
        if sent is None and not turn.context_excluded:
            skipped_empty += 1
            continue
        text = shown or ""
        segments.append(
            ContextSegment(
                kind=ContextSegmentKind.MESSAGE,
                label="You" if is_user else "Pip",
                role=turn.role,
                turn_id=turn.id,
                chars=len(text),
                # Left-out messages cost nothing; their size is still shown.
                estimated_tokens=0 if turn.context_excluded else estimate_tokens(len(text)),
                preview=_preview(text),
                text=text,
                excluded=turn.context_excluded,
                edited=edited,
                original_text=turn.content if edited else "",
                detail=(
                    f"Left out · would be ≈{estimate_tokens(len(text))} tokens"
                    if turn.context_excluded
                    else ""
                ),
            )
        )

    tool_payload = [definition.to_openai() for definition in tool_definitions]
    if tool_definitions:
        schema_text = json.dumps(tool_payload, separators=(",", ":"))
        names = ", ".join(definition.name for definition in tool_definitions)
        count = len(tool_definitions)
        segments.append(
            ContextSegment(
                kind=ContextSegmentKind.TOOLS,
                label=f"Descriptions of {count} action{'s' if count != 1 else ''} Pip can take",
                chars=len(schema_text),
                estimated_tokens=estimate_tokens(len(schema_text)),
                detail=names,
                text=json.dumps(tool_payload, indent=2, ensure_ascii=False),
            )
        )

    rag = thread.rag_config
    if rag.is_active:
        name = rag_collection_name or rag.collection_id or "documents"
        segments.append(
            ContextSegment(
                kind=ContextSegmentKind.DOCUMENTS,
                label=f"Up to {rag.max_context_tokens} from “{name}”",
                chars=0,
                estimated_tokens=rag.max_context_tokens,
                detail=(
                    f"Before each message Pip searches “{name}” and adds at most "
                    f"{rag.top_k} matching passages, capped at {rag.max_context_tokens} tokens."
                ),
            )
        )

    not_included: list[str] = []
    excluded_count = sum(1 for segment in segments if segment.excluded)
    if excluded_count:
        not_included.append(
            f"You left out {excluded_count} message{'s' if excluded_count != 1 else ''}."
        )
    if saw_reasoning:
        not_included.append("Earlier thinking is not sent back to the model.")
    if saw_tool_calls:
        not_included.append(
            "Results of earlier actions are not resent; only Pip's final replies are."
        )
    if skipped_empty:
        not_included.append(
            f"{skipped_empty} earlier repl{'ies' if skipped_empty != 1 else 'y'} "
            "with no text (stopped or failed) are left out."
        )

    request_messages: list[dict[str, str]] = []
    if instructions:
        request_messages.append({"role": ChatRole.SYSTEM.value, "content": instructions})
    request_messages += [
        {"role": message.role.value, "content": message.content}
        for message in history_messages(turns)
    ]
    raw_request = json.dumps(
        {"model": model_id, "messages": request_messages, "tools": tool_payload},
        indent=2,
        ensure_ascii=False,
    )

    return ThreadContextPreview(
        thread_id=thread.id,
        model_id=model_id,
        instructions_source=source,  # type: ignore[arg-type]
        segments=segments,
        total_estimated_tokens=sum(segment.estimated_tokens for segment in segments),
        last_measured_prompt_tokens=(
            last_measured.prompt_tokens if last_measured is not None else None
        ),
        last_measured_turn_id=last_measured.id if last_measured is not None else None,
        last_measured_multi_step=bool(last_measured is not None and last_measured.tool_calls),
        last_cached_prompt_tokens=(
            last_measured.cached_prompt_tokens if last_measured is not None else None
        ),
        window=window,
        memory=memory or ModelMemoryInfo(),
        not_included=not_included,
        raw_request=raw_request,
    )


# MARK: - Context window probing (loopback servers only)


def _server_root(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base[: -len("/v1")] if base.endswith("/v1") else base


def _request_json(url: str, *, body: dict[str, Any] | None, timeout_s: float) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        raw = response.read(MAX_PROBE_BYTES)
    return json.loads(raw.decode("utf-8", errors="replace"))


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, float) and value > 0 and value.is_integer():
        return int(value)
    return None


def parse_ollama_show(payload: Any) -> tuple[int | None, int | None]:
    """``(model_max, num_ctx)`` from an Ollama ``/api/show`` payload."""

    if not isinstance(payload, dict):
        return None, None
    model_max: int | None = None
    info = payload.get("model_info")
    if isinstance(info, dict):
        for key, value in info.items():
            if isinstance(key, str) and key.endswith(".context_length"):
                model_max = _positive_int(value)
                if model_max is not None:
                    break
    runtime: int | None = None
    parameters = payload.get("parameters")
    if isinstance(parameters, str):
        for line in parameters.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "num_ctx":
                try:
                    runtime = _positive_int(int(parts[1]))
                except ValueError:
                    runtime = None
    return model_max, runtime


def parse_lmstudio_model(payload: Any) -> tuple[int | None, int | None]:
    """``(max_context_length, loaded_context_length)`` from LM Studio's REST API."""

    if not isinstance(payload, dict):
        return None, None
    return (
        _positive_int(payload.get("max_context_length")),
        _positive_int(payload.get("loaded_context_length")),
    )


# Keys model configs use for the longest input the model was built for, in the
# order they are trusted. Multimodal configs nest the language model's settings.
_CONTEXT_CONFIG_KEYS = (
    "max_position_embeddings",
    "max_sequence_length",
    "n_positions",
    "seq_length",
    "n_ctx",
)


def context_length_from_config(config: Any) -> int | None:
    """The model's maximum context from its ``config.json`` contents."""

    if not isinstance(config, dict):
        return None
    for scope in (config, config.get("text_config"), config.get("language_config")):
        if not isinstance(scope, dict):
            continue
        for key in _CONTEXT_CONFIG_KEYS:
            value = _positive_int(scope.get(key))
            if value is not None:
                return value
    return None


def read_model_config_context(directory: Path) -> int | None:
    try:
        raw = (directory / "config.json").read_text(encoding="utf-8")
        return context_length_from_config(json.loads(raw))
    except (OSError, ValueError):
        return None


def probe_context_window(
    config: ProviderConfig, *, timeout_s: float = PROBE_TIMEOUT_S
) -> ContextWindowInfo:
    if not config.model_id:
        return ContextWindowInfo(note="No model is selected yet.")
    if config.preset is ProviderPreset.MLX_LOCAL:
        directory = resolve_local_model_path(config.model_id)
        if directory is None:
            return ContextWindowInfo(note="Pip couldn't find this model's files on disk.")
        model_max = read_model_config_context(directory)
        if model_max is None:
            return ContextWindowInfo(
                note="This model's config.json doesn't state a maximum context length."
            )
        return ContextWindowInfo(
            model_max_tokens=model_max,
            source="model_config",
            note="From the model's own config.json. Pip's MLX runner doesn't cut chats "
            "shorter, so this is the real limit.",
        )
    if not config.is_loopback:
        return ContextWindowInfo(
            note="Pip only asks servers on this Mac about their context window."
        )
    root = _server_root(config.base_url)
    quoted = urllib.parse.quote(config.model_id, safe="")
    attempts: list[str] = []
    if config.preset in {ProviderPreset.LOCAL_OLLAMA, ProviderPreset.LOCAL_CUSTOM}:
        attempts.append("ollama")
    if config.preset in {ProviderPreset.LOCAL_LMSTUDIO, ProviderPreset.LOCAL_CUSTOM}:
        attempts.append("lmstudio")
    for kind in attempts:
        try:
            if kind == "ollama":
                payload = _request_json(
                    f"{root}/api/show", body={"model": config.model_id}, timeout_s=timeout_s
                )
                model_max, runtime = parse_ollama_show(payload)
                if model_max is None and runtime is None:
                    continue
                note = (
                    ""
                    if runtime is not None
                    else "Ollama may use a smaller window than the model supports "
                    "unless num_ctx is set for this model."
                )
                return ContextWindowInfo(
                    model_max_tokens=model_max,
                    runtime_tokens=runtime,
                    source="ollama_show",
                    note=note,
                )
            payload = _request_json(
                f"{root}/api/v0/models/{quoted}", body=None, timeout_s=timeout_s
            )
            model_max, runtime = parse_lmstudio_model(payload)
            if model_max is None and runtime is None:
                continue
            return ContextWindowInfo(
                model_max_tokens=model_max,
                runtime_tokens=runtime,
                source="lmstudio_models",
                note="" if runtime is not None else "The model is not loaded yet.",
            )
        except (urllib.error.URLError, OSError, TimeoutError, ValueError):
            continue
    return ContextWindowInfo(note="The model server did not report a context window.")


def parse_ollama_ps(payload: Any, model_id: str) -> ModelMemoryInfo:
    """Find ``model_id`` among Ollama's loaded models (``/api/ps``)."""

    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        return ModelMemoryInfo(note="The model server didn't say which models are loaded.")
    wanted = {model_id, f"{model_id}:latest"} if ":" not in model_id else {model_id}
    for entry in payload["models"]:
        if not isinstance(entry, dict):
            continue
        names = {entry.get("name"), entry.get("model")}
        if names & wanted:
            expires = entry.get("expires_at")
            return ModelMemoryInfo(
                loaded=True,
                size_bytes=_positive_int(entry.get("size")),
                gpu_bytes=_positive_int(entry.get("size_vram")),
                context_tokens=_positive_int(entry.get("context_length")),
                expires_at=expires if isinstance(expires, str) and len(expires) <= 64 else None,
                source="ollama_ps",
            )
    return ModelMemoryInfo(
        loaded=False,
        source="ollama_ps",
        note="Not loaded right now — the next message will take longer while it loads.",
    )


def probe_model_memory(
    config: ProviderConfig, *, timeout_s: float = PROBE_TIMEOUT_S
) -> ModelMemoryInfo:
    if not config.model_id:
        return ModelMemoryInfo(note="No model is selected yet.")
    if config.preset not in {ProviderPreset.LOCAL_OLLAMA, ProviderPreset.LOCAL_CUSTOM}:
        return ModelMemoryInfo(note="This model server doesn't report what it has loaded.")
    if not config.is_loopback:
        return ModelMemoryInfo(note="Pip only asks servers on this Mac about memory.")
    try:
        payload = _request_json(
            f"{_server_root(config.base_url)}/api/ps", body=None, timeout_s=timeout_s
        )
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return ModelMemoryInfo(note="The model server didn't say which models are loaded.")
    return parse_ollama_ps(payload, config.model_id)


def mlx_memory_info(
    model_id: str, stats: Callable[[], MlxMemorySnapshot] | None, worker_alive: bool
) -> ModelMemoryInfo:
    """Loaded state of Pip's own MLX worker (no model server involved)."""

    if not worker_alive or stats is None:
        return ModelMemoryInfo(
            loaded=False,
            rereads_whole_chat=True,
            source="mlx_worker",
            note="Not loaded yet — Pip loads it on your next message, which takes a moment.",
        )
    try:
        snapshot = stats()
    except Exception:
        return ModelMemoryInfo(
            rereads_whole_chat=True,
            source="mlx_worker",
            note="Pip's MLX worker didn't answer just now.",
        )
    if not snapshot.available:
        return ModelMemoryInfo(
            loaded=False,
            rereads_whole_chat=True,
            source="mlx_worker",
            note="Not loaded yet — Pip loads it on your next message, which takes a moment.",
        )
    loaded = snapshot.loaded_model_id is not None and (
        snapshot.loaded_model_id == model_id
        or Path(snapshot.loaded_model_id).name == Path(model_id).name
    )
    return ModelMemoryInfo(
        loaded=loaded,
        size_bytes=snapshot.active_bytes if loaded else None,
        cache_bytes=snapshot.cache_bytes,
        rereads_whole_chat=True,
        source="mlx_worker",
        note="" if loaded else "Another model is loaded; this one loads on your next message.",
    )


class ContextWindowCache:
    """Caches probe results per (preset, base URL, model) for a short time."""

    def __init__(self, ttl_s: float = PROBE_CACHE_TTL_S) -> None:
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str, str], tuple[float, ContextWindowInfo]] = {}
        self._memory: dict[tuple[str, str, str], tuple[float, ModelMemoryInfo]] = {}

    def get(self, config: ProviderConfig) -> ContextWindowInfo:
        key = (config.preset.value, config.base_url, config.model_id)
        now = time.monotonic()
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None and now - cached[0] < self._ttl_s:
                return cached[1]
        info = probe_context_window(config)
        with self._lock:
            self._entries[key] = (time.monotonic(), info)
        return info

    def memory(self, config: ProviderConfig) -> ModelMemoryInfo:
        """Loaded-state changes quickly, so it is cached for a few seconds only."""

        key = ("memory", config.base_url, config.model_id)
        now = time.monotonic()
        with self._lock:
            cached = self._memory.get(key)
            if cached is not None and now - cached[0] < MEMORY_CACHE_TTL_S:
                return cached[1]
        info = probe_model_memory(config)
        with self._lock:
            self._memory[key] = (time.monotonic(), info)
        return info
