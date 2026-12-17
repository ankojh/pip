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
from collections.abc import Sequence
from typing import Any

from .contracts import (
    ChatRole,
    ContextSegment,
    ContextSegmentKind,
    ContextWindowInfo,
    ProviderConfig,
    ProviderPreset,
    ThreadContextPreview,
    ThreadRecord,
    ToolDefinition,
    TurnRecord,
    TurnStatus,
    estimate_tokens,
)

PREVIEW_CHARS = 160
PROBE_TIMEOUT_S = 2.0
PROBE_CACHE_TTL_S = 60.0
MAX_PROBE_BYTES = 4 * 1024 * 1024


_MARKDOWN_NOISE = re.compile(r"(\*\*|__|`+|^#{1,6}\s+)", re.MULTILINE)


def _preview(text: str) -> str:
    """One-line display excerpt; drops Markdown emphasis marks (sizes use the raw text)."""

    flattened = " ".join(_MARKDOWN_NOISE.sub("", text).split())
    if len(flattened) <= PREVIEW_CHARS:
        return flattened
    return flattened[: PREVIEW_CHARS - 1].rstrip() + "…"


def build_context_preview(
    *,
    thread: ThreadRecord,
    turns: Sequence[TurnRecord],
    model_id: str,
    app_system_prompt: str,
    tool_definitions: Sequence[ToolDefinition],
    window: ContextWindowInfo,
    rag_collection_name: str | None = None,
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
            )
        )

    saw_reasoning = False
    saw_tool_calls = False
    skipped_empty = 0
    last_measured: TurnRecord | None = None
    for turn in turns:
        if turn.status == TurnStatus.STREAMING.value:
            continue
        if turn.role == ChatRole.ASSISTANT.value:
            if turn.reasoning_text:
                saw_reasoning = True
            if turn.tool_calls:
                saw_tool_calls = True
            if turn.prompt_tokens is not None:
                last_measured = turn
            if not turn.content:
                skipped_empty += 1
                continue
        elif turn.role != ChatRole.USER.value:
            continue
        is_user = turn.role == ChatRole.USER.value
        segments.append(
            ContextSegment(
                kind=ContextSegmentKind.MESSAGE,
                label="You" if is_user else "Pip",
                role=turn.role,
                turn_id=turn.id,
                chars=len(turn.content),
                estimated_tokens=estimate_tokens(len(turn.content)),
                preview=_preview(turn.content),
            )
        )

    if tool_definitions:
        schema_text = json.dumps(
            [definition.to_openai() for definition in tool_definitions],
            separators=(",", ":"),
        )
        names = ", ".join(definition.name for definition in tool_definitions)
        count = len(tool_definitions)
        segments.append(
            ContextSegment(
                kind=ContextSegmentKind.TOOLS,
                label=f"Descriptions of {count} action{'s' if count != 1 else ''} Pip can take",
                chars=len(schema_text),
                estimated_tokens=estimate_tokens(len(schema_text)),
                detail=names,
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
        window=window,
        not_included=not_included,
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


def probe_context_window(
    config: ProviderConfig, *, timeout_s: float = PROBE_TIMEOUT_S
) -> ContextWindowInfo:
    if not config.model_id:
        return ContextWindowInfo(note="No model is selected yet.")
    if config.preset is ProviderPreset.MLX_LOCAL:
        return ContextWindowInfo(
            note="Local MLX does not report its context window to the chat engine."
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


class ContextWindowCache:
    """Caches probe results per (preset, base URL, model) for a short time."""

    def __init__(self, ttl_s: float = PROBE_CACHE_TTL_S) -> None:
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str, str], tuple[float, ContextWindowInfo]] = {}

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
