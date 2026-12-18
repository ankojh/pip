"""Typed wire contracts for the Pip agentic chat runtime (Pip v2 · Chat·1).

These models are the single source of truth for three surfaces:

* the streaming agent loop (:mod:`pip_chat.agent_loop`),
* the local SQLite store and HTTP/SSE daemon (:mod:`pip_chat.store`,
  :mod:`pip_chat.daemon`),
* the macOS SwiftUI client, which mirrors every field name in
  ``app/PipApp/Chat/Models/ChatModels.swift``.

Everything is a strict pydantic v2 model: unknown fields are rejected, values are
not silently coerced, and no model ever carries an API key. A remote API key is
supplied per request (header / environment) and never serialized.
"""

from __future__ import annotations

import ipaddress
import json
import urllib.parse
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ENGINE_VERSION = "0.3.0"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_TOOL_OUTPUT_CHARS = 20_000


class ChatModel(BaseModel):
    """Strict base model: no extra keys, no implicit coercion, immutable values."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


# MARK: - Enumerations


class ProviderPreset(StrEnum):
    LOCAL_OLLAMA = "local_ollama"
    LOCAL_LMSTUDIO = "local_lmstudio"
    LOCAL_CUSTOM = "local_custom"
    REMOTE_OPENAI_COMPATIBLE = "remote_openai_compatible"
    MLX_LOCAL = "mlx_local"


DEFAULT_BASE_URLS: dict[ProviderPreset, str] = {
    ProviderPreset.LOCAL_OLLAMA: "http://127.0.0.1:11434/v1",
    ProviderPreset.LOCAL_LMSTUDIO: "http://127.0.0.1:1234/v1",
    ProviderPreset.LOCAL_CUSTOM: "http://127.0.0.1:11434/v1",
    ProviderPreset.REMOTE_OPENAI_COMPATIBLE: "https://api.openai.com/v1",
    ProviderPreset.MLX_LOCAL: "mlx://local",
}


class ReasoningEffort(StrEnum):
    OFF = "off"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ReasoningProvenance(StrEnum):
    NATIVE = "native"
    TAG_PARSED = "tag_parsed"
    UNAVAILABLE = "unavailable"


class ChatRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ToolRiskLevel(StrEnum):
    READ = "read"
    WRITE = "write"
    SHELL = "shell"
    NETWORK = "network"


class ToolPolicy(StrEnum):
    AUTO = "auto"
    ASK = "ask"
    DISABLED = "disabled"


class ApprovalDecision(StrEnum):
    ALLOW_ONCE = "allow_once"
    ALLOW_SESSION = "allow_session"
    DENY = "deny"


class ApprovalStatus(StrEnum):
    AUTO = "auto"
    ALLOW_ONCE = "allow_once"
    ALLOW_SESSION = "allow_session"
    DENIED = "denied"
    PENDING = "pending"


class TurnStatus(StrEnum):
    STREAMING = "streaming"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    ERROR = "error"


class EventType(StrEnum):
    RUN_STARTED = "run_started"
    TURN_STARTED = "turn_started"
    RAG_RETRIEVED = "rag_retrieved"
    REASONING_DELTA = "reasoning_delta"
    CONTENT_DELTA = "content_delta"
    TOOL_CALL_STARTED = "tool_call_started"
    TOOL_APPROVAL_REQUIRED = "tool_approval_required"
    TOOL_RESULT = "tool_result"
    METRICS = "metrics"
    TURN_COMPLETED = "turn_completed"
    ERROR = "error"
    CANCELLED = "cancelled"


# MARK: - Endpoint safety


def is_loopback_host(host: str) -> bool:
    """True when ``host`` names this machine's loopback interface."""

    if host in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def parse_base_url(base_url: str) -> tuple[str, str, int | None, str]:
    """Split a chat base URL into ``(scheme, host, port, path)`` fail-closed."""

    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme not in {"http", "https"}:
        raise ValueError("base_url must use http:// or https://")
    if not parts.hostname:
        raise ValueError("base_url must include a host")
    return parts.scheme, parts.hostname, parts.port, parts.path.rstrip("/")


class ProviderConfig(ChatModel):
    """One OpenAI-compatible or local MLX chat provider. Never holds a secret."""

    preset: ProviderPreset = ProviderPreset.LOCAL_OLLAMA
    base_url: str = DEFAULT_BASE_URLS[ProviderPreset.LOCAL_OLLAMA]
    model_id: str = Field(default="", max_length=200)
    allow_remote: bool = False
    api_key_env: str | None = Field(default=None, max_length=128)
    timeout_s: float = Field(default=120.0, gt=0, le=900)
    adapter_path: str | None = Field(default=None, max_length=1_024)
    adapter_scale: float = Field(default=1.0, ge=0.0, le=4.0)

    @model_validator(mode="before")
    @classmethod
    def _preset_defaults_base_url(cls, data: Any) -> Any:
        """Fill an omitted ``base_url`` from the selected preset, never Ollama's."""

        if not isinstance(data, dict):
            return data
        if data.get("base_url"):
            return data
        preset = data.get("preset", ProviderPreset.LOCAL_OLLAMA)
        if isinstance(preset, ProviderPreset):
            return {**data, "base_url": DEFAULT_BASE_URLS[preset]}
        try:
            resolved = ProviderPreset(preset)
        except ValueError:
            return data
        return {**data, "base_url": DEFAULT_BASE_URLS[resolved]}

    @model_validator(mode="after")
    def _endpoint_is_safe(self) -> ProviderConfig:
        if self.preset is ProviderPreset.MLX_LOCAL:
            if self.base_url not in {"", DEFAULT_BASE_URLS[ProviderPreset.MLX_LOCAL]}:
                if self.base_url.startswith("mlx://"):
                    parts = urllib.parse.urlsplit(self.base_url)
                    if parts.hostname not in {"local", "localhost", "127.0.0.1"}:
                        raise ValueError("mlx_local base_url must use mlx://local")
                else:
                    _scheme, host, _port, _path = parse_base_url(self.base_url)
                    if not is_loopback_host(host):
                        raise ValueError("mlx_local endpoints must stay local")
        else:
            scheme, host, _port, _path = parse_base_url(self.base_url)
            loopback = is_loopback_host(host)
            if not loopback:
                if not self.allow_remote:
                    raise ValueError(
                        "non-loopback endpoints require allow_remote=True (explicit opt-in)"
                    )
                if scheme != "https":
                    raise ValueError("remote endpoints must use https://")
        if self.api_key_env is not None:
            if not self.api_key_env.replace("_", "").isalnum():
                raise ValueError("api_key_env must be a plain environment variable name")
            if self.api_key_env.startswith("sk-"):
                raise ValueError("api_key_env names an environment variable, never a key")
        return self

    @property
    def is_loopback(self) -> bool:
        if self.preset is ProviderPreset.MLX_LOCAL:
            return True
        return is_loopback_host(parse_base_url(self.base_url)[1])


def default_provider_config(preset: ProviderPreset) -> ProviderConfig:
    return ProviderConfig(preset=preset, base_url=DEFAULT_BASE_URLS[preset])


# MARK: - RAG wire contracts


class ThreadRagConfig(ChatModel):
    """Per-thread RAG retrieval configuration persisted in SQLite."""

    enabled: bool = False
    collection_id: str | None = Field(default=None, max_length=128)
    top_k: int = Field(default=5, ge=1, le=50)
    rrf_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    min_score: float = Field(default=0.0, ge=0.0)
    max_context_tokens: int = Field(default=2_000, ge=1, le=128_000)

    @property
    def is_active(self) -> bool:
        return self.enabled and bool(self.collection_id and self.collection_id.strip())


class RagCitation(ChatModel):
    """One retrieved chunk persisted on an assistant turn and streamed via SSE."""

    chunk_id: str = Field(min_length=1, max_length=128)
    source_path: str = Field(min_length=1, max_length=4_096)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    heading_path: str = ""
    text: str = ""
    token_estimate: int = Field(default=0, ge=0)
    bm25_rank: int | None = Field(default=None, ge=1)
    bm25_score: float | None = None
    vector_rank: int | None = Field(default=None, ge=1)
    vector_score: float | None = None
    fused_score: float = 0.0
    included_in_budget: bool = True
    excluded_reason: str | None = None


class RagTurnMeta(ChatModel):
    """Retrieval accounting and latency metadata persisted alongside citations."""

    collection_id: str = ""
    query: str = ""
    used_tokens: int = Field(default=0, ge=0)
    max_context_tokens: int | None = Field(default=None, ge=1)
    timing_ms: dict[str, float] = Field(default_factory=dict)
    lexical_only: bool = False


# MARK: - Messages and tools


class ToolCall(ChatModel):
    """One model-requested tool invocation."""

    call_id: str = Field(min_length=1, max_length=128)
    tool_name: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)

    def arguments_json(self) -> str:
        return json.dumps(self.arguments, ensure_ascii=False, sort_keys=True)


class ChatMessage(ChatModel):
    role: ChatRole
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    rag_citations: list[RagCitation] = Field(default_factory=list)

    def to_openai(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role.value, "content": self.content}
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {
                        "name": call.tool_name,
                        "arguments": call.arguments_json(),
                    },
                }
                for call in self.tool_calls
            ]
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            payload["name"] = self.name
        return payload


class ToolDefinition(ChatModel):
    """A registered tool's OpenAI function schema plus Pip's risk tier."""

    name: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1, max_length=2_000)
    parameters: dict[str, Any] = Field(default_factory=dict)
    risk_level: ToolRiskLevel = ToolRiskLevel.READ
    default_policy: ToolPolicy = ToolPolicy.ASK

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ReasoningBlock(ChatModel):
    """A turn's reasoning trace with honest provenance."""

    text: str = ""
    provenance: ReasoningProvenance = ReasoningProvenance.UNAVAILABLE
    thinking_tokens: int | None = Field(default=None, ge=0)


class ToolCallRecord(ChatModel):
    """A persisted tool invocation and its outcome."""

    call_id: str = Field(min_length=1, max_length=128)
    tool_name: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    risk_level: ToolRiskLevel = ToolRiskLevel.READ
    approval_status: ApprovalStatus = ApprovalStatus.AUTO
    output_text: str = ""
    is_error: bool = False
    duration_ms: int | None = Field(default=None, ge=0)


class ToolResultRecord(ChatModel):
    call_id: str
    tool_name: str
    output_text: str = ""
    is_error: bool = False
    duration_ms: int | None = Field(default=None, ge=0)
    approval_status: ApprovalStatus = ApprovalStatus.AUTO


class TurnMetrics(ChatModel):
    """Measured timings and provider-reported token counts (never fabricated)."""

    ttft_ms: float | None = Field(default=None, ge=0)
    total_ms: float | None = Field(default=None, ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    thinking_tokens: int | None = Field(default=None, ge=0)
    # Input tokens served from the model server's prompt cache, when it says so.
    cached_prompt_tokens: int | None = Field(default=None, ge=0)


class RunConfig(ChatModel):
    """Per-run generation and agent-loop knobs."""

    model_id: str = Field(default="", max_length=200)
    reasoning_effort: ReasoningEffort = ReasoningEffort.OFF
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.1, le=1.0)
    max_tokens: int = Field(default=1_024, ge=1, le=131_072)
    max_steps: int = Field(default=8, ge=1, le=30)
    system_prompt: str = Field(default="", max_length=32_000)
    adapter_path: str | None = Field(default=None, max_length=1_024)
    adapter_scale: float = Field(default=1.0, ge=0.0, le=4.0)


class StreamRequest(ChatModel):
    """One chat-completions request body (minus the secret)."""

    messages: list[ChatMessage] = Field(default_factory=list)
    tools: list[ToolDefinition] = Field(default_factory=list)
    model_id: str = ""
    reasoning_effort: ReasoningEffort = ReasoningEffort.OFF
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.1, le=1.0)
    max_tokens: int = Field(default=1_024, ge=1, le=131_072)
    adapter_path: str | None = Field(default=None, max_length=1_024)
    adapter_scale: float | None = Field(default=None, ge=0.0, le=4.0)


# MARK: - Store records


class ThreadRecord(ChatModel):
    id: str
    title: str
    workspace_path: str
    model_id: str = ""
    provider_preset: str = ProviderPreset.LOCAL_OLLAMA.value
    system_prompt: str = ""
    reasoning_effort: str = ReasoningEffort.OFF.value
    created_at_ms: int = Field(ge=0)
    updated_at_ms: int = Field(ge=0)
    turn_count: int = Field(default=0, ge=0)
    tool_call_count: int = Field(default=0, ge=0)
    rag_collection_id: str | None = None
    rag_config: ThreadRagConfig = Field(default_factory=ThreadRagConfig)


class TurnRecord(ChatModel):
    id: str
    thread_id: str
    sequence: int = Field(ge=0)
    role: str
    content: str = ""
    reasoning_text: str = ""
    reasoning_provenance: str = ReasoningProvenance.UNAVAILABLE.value
    thinking_tokens: int | None = Field(default=None, ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    cached_prompt_tokens: int | None = Field(default=None, ge=0)
    ttft_ms: float | None = Field(default=None, ge=0)
    total_ms: float | None = Field(default=None, ge=0)
    model_id: str = ""
    status: str = TurnStatus.COMPLETED.value
    # Context editing (Details → Context): the transcript keeps ``content``; the
    # model receives ``context_override`` instead when set, or nothing when
    # ``context_excluded`` is true.
    context_excluded: bool = False
    context_override: str | None = None
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    created_at_ms: int = Field(ge=0)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    rag_citations: list[RagCitation] = Field(default_factory=list)
    rag_meta: RagTurnMeta | None = None


class ThreadDetail(ChatModel):
    thread: ThreadRecord
    turns: list[TurnRecord] = Field(default_factory=list)


# MARK: - Runtime settings (non-secret)


class RuntimeConfig(ChatModel):
    """Non-secret runtime settings persisted in SQLite and shown in Settings."""

    provider_preset: ProviderPreset = ProviderPreset.LOCAL_OLLAMA
    base_url: str = ""
    allow_remote: bool = False
    default_model: str = ""
    reasoning_effort: ReasoningEffort = ReasoningEffort.OFF
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.1, le=1.0)
    max_tokens: int = Field(default=1_024, ge=1, le=131_072)
    max_steps: int = Field(default=8, ge=1, le=30)
    system_prompt: str = Field(default="", max_length=32_000)
    tool_policies: dict[str, ToolPolicy] = Field(default_factory=dict)
    adapter_path: str | None = Field(default=None, max_length=1_024)
    adapter_scale: float = Field(default=1.0, ge=0.0, le=4.0)

    @model_validator(mode="after")
    def _endpoint_is_safe(self) -> RuntimeConfig:
        ProviderConfig(
            preset=self.provider_preset,
            base_url=self.resolved_base_url,
            allow_remote=self.allow_remote,
            adapter_path=self.adapter_path,
            adapter_scale=self.adapter_scale,
        )
        return self

    @property
    def resolved_base_url(self) -> str:
        """The explicit URL, or the selected preset's local default."""

        return self.base_url or DEFAULT_BASE_URLS[self.provider_preset]

    def to_provider_config(self, model_id: str | None = None) -> ProviderConfig:
        return ProviderConfig(
            preset=self.provider_preset,
            base_url=self.resolved_base_url,
            model_id=model_id if model_id is not None else self.default_model,
            allow_remote=self.allow_remote,
            adapter_path=self.adapter_path,
            adapter_scale=self.adapter_scale,
        )

    def to_run_config(
        self, *, model_id: str | None = None, system_prompt: str | None = None
    ) -> RunConfig:
        return RunConfig(
            model_id=model_id if model_id is not None else self.default_model,
            reasoning_effort=self.reasoning_effort,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            max_steps=self.max_steps,
            system_prompt=self.system_prompt if system_prompt is None else system_prompt,
            adapter_path=self.adapter_path,
            adapter_scale=self.adapter_scale,
        )


# MARK: - Agent events


class AgentEventBase(ChatModel):
    """Common envelope: every event names its type and run."""

    type: str = ""
    run_id: str = ""


class RunStartedEvent(AgentEventBase):
    type: Literal["run_started"] = "run_started"
    thread_id: str
    turn_id: str
    model_id: str = ""


class TurnStartedEvent(AgentEventBase):
    type: Literal["turn_started"] = "turn_started"
    turn_id: str
    model_id: str = ""
    step: int = Field(default=1, ge=1)


class RagRetrievedEvent(AgentEventBase):
    """Emitted before assistant tokens stream whenever a RAG collection is queried."""

    type: Literal["rag_retrieved"] = "rag_retrieved"
    collection_id: str
    query: str = ""
    citations: list[RagCitation] = Field(default_factory=list)
    used_tokens: int = Field(default=0, ge=0)
    max_context_tokens: int | None = Field(default=None, ge=1)
    timing_ms: dict[str, float] = Field(default_factory=dict)
    lexical_only: bool = False


class ReasoningDeltaEvent(AgentEventBase):
    type: Literal["reasoning_delta"] = "reasoning_delta"
    text: str
    provenance: ReasoningProvenance = ReasoningProvenance.NATIVE
    step: int = Field(default=1, ge=1)


class ContentDeltaEvent(AgentEventBase):
    type: Literal["content_delta"] = "content_delta"
    text: str
    step: int = Field(default=1, ge=1)


class ToolCallStartedEvent(AgentEventBase):
    type: Literal["tool_call_started"] = "tool_call_started"
    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    risk_level: ToolRiskLevel = ToolRiskLevel.READ
    step: int = Field(default=1, ge=1)


class ToolApprovalRequiredEvent(AgentEventBase):
    type: Literal["tool_approval_required"] = "tool_approval_required"
    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    risk_level: ToolRiskLevel = ToolRiskLevel.READ
    approval_metadata: dict[str, Any] = Field(default_factory=dict)
    step: int = Field(default=1, ge=1)


class ToolResultEvent(AgentEventBase):
    type: Literal["tool_result"] = "tool_result"
    call_id: str
    tool_name: str
    output_text: str = ""
    is_error: bool = False
    duration_ms: int | None = Field(default=None, ge=0)
    approval_status: ApprovalStatus = ApprovalStatus.AUTO
    step: int = Field(default=1, ge=1)


class MetricsEvent(AgentEventBase):
    type: Literal["metrics"] = "metrics"
    metrics: TurnMetrics = Field(default_factory=TurnMetrics)
    step: int = Field(default=1, ge=1)


class TurnCompletedEvent(AgentEventBase):
    type: Literal["turn_completed"] = "turn_completed"
    turn_id: str
    content: str = ""
    reasoning: ReasoningBlock = Field(default_factory=ReasoningBlock)
    status: TurnStatus = TurnStatus.COMPLETED
    stop_reason: str = "completed"
    steps: int = Field(default=1, ge=0)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    metrics: TurnMetrics = Field(default_factory=TurnMetrics)
    rag_citations: list[RagCitation] = Field(default_factory=list)
    rag_meta: RagTurnMeta | None = None


class ErrorEvent(AgentEventBase):
    type: Literal["error"] = "error"
    code: str = "chat_error"
    message: str = ""
    step: int = Field(default=1, ge=1)


class CancelledEvent(AgentEventBase):
    type: Literal["cancelled"] = "cancelled"
    reason: str = "user"


AgentEvent = Annotated[
    (
        RunStartedEvent
        | TurnStartedEvent
        | RagRetrievedEvent
        | ReasoningDeltaEvent
        | ContentDeltaEvent
        | ToolCallStartedEvent
        | ToolApprovalRequiredEvent
        | ToolResultEvent
        | MetricsEvent
        | TurnCompletedEvent
        | ErrorEvent
        | CancelledEvent
    ),
    Field(discriminator="type"),
]


def event_to_json(event: AgentEvent) -> str:
    """Serialize one event for an SSE ``data:`` frame."""

    return event.model_dump_json()


# MARK: - Daemon request bodies


class ThreadCreateRequest(ChatModel):
    title: str = Field(default="New chat", max_length=200)
    workspace_path: str | None = None
    model_id: str | None = None
    reasoning_effort: ReasoningEffort | None = None
    system_prompt: str | None = None
    rag_config: ThreadRagConfig | None = None


class ThreadPatchRequest(ChatModel):
    title: str | None = Field(default=None, max_length=200)
    workspace_path: str | None = None
    model_id: str | None = None
    reasoning_effort: ReasoningEffort | None = None
    system_prompt: str | None = None
    rag_config: ThreadRagConfig | None = None


class TurnContextPatchRequest(ChatModel):
    """Change what the model receives for one earlier turn (never its transcript text)."""

    excluded: bool | None = None
    override_text: str | None = Field(default=None, max_length=200_000)
    clear_override: bool = False
    reset: bool = False

    @model_validator(mode="after")
    def _one_change(self) -> TurnContextPatchRequest:
        if self.override_text is not None and (self.clear_override or self.reset):
            raise ValueError("send override_text, clear_override or reset — not several")
        if self.excluded is None and self.override_text is None and not (
            self.clear_override or self.reset
        ):
            raise ValueError("nothing to change")
        return self


class ForkRequest(ChatModel):
    from_turn_id: str = Field(min_length=1, max_length=128)
    # False copies only the turns *before* ``from_turn_id`` (possibly none), so
    # that message can be re-sent with a changed setting (Learn → Try it).
    include_target: bool = True
    title: str | None = Field(default=None, max_length=200)


class SendMessageRequest(ChatModel):
    content: str = Field(min_length=1, max_length=200_000)
    model_id: str | None = None
    reasoning_effort: ReasoningEffort | None = None
    workspace_path: str | None = None
    # One-message override (an experiment); recorded in the turn's config snapshot
    # and never written to the app-wide runtime config.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class ApprovalRequest(ChatModel):
    tool_call_id: str = Field(min_length=1, max_length=128)
    decision: ApprovalDecision


class ToolPolicyUpdateRequest(ChatModel):
    tool_name: str | None = None
    policy: ToolPolicy | None = None
    policies: dict[str, ToolPolicy] | None = None

    @model_validator(mode="after")
    def _one_shape(self) -> ToolPolicyUpdateRequest:
        single = self.tool_name is not None and self.policy is not None
        bulk = self.policies is not None
        if single == bulk:
            raise ValueError("send either {tool_name, policy} or {policies}")
        return self


# MARK: - Thread context preview ("what the model sees next")


CONTEXT_ESTIMATE_METHOD = "chars_div_4"


def estimate_tokens(chars: int) -> int:
    """Rough token estimate (≈4 characters per token), always labeled as such."""

    if chars <= 0:
        return 0
    return (chars + 3) // 4


class ContextSegmentKind(StrEnum):
    INSTRUCTIONS = "instructions"
    MESSAGE = "message"
    TOOLS = "tools"
    DOCUMENTS = "documents"


class ContextSegment(ChatModel):
    """One piece of the request the next message would send to the model.

    ``estimated_tokens`` is a character-count estimate, never a tokenizer count;
    for ``documents`` it is the configured per-message cap (an upper bound).
    """

    kind: ContextSegmentKind
    label: str = Field(max_length=200)
    role: str = ""
    turn_id: str | None = None
    chars: int = Field(ge=0)
    estimated_tokens: int = Field(ge=0)
    preview: str = Field(default="", max_length=400)
    detail: str = Field(default="", max_length=2_000)
    # The full text the model receives for this piece (tool schemas as JSON).
    text: str = ""
    # Left out of the next request by the user (not counted in the total).
    excluded: bool = False
    # The model gets edited text; ``original_text`` is the transcript's version.
    edited: bool = False
    original_text: str = ""


class ContextWindowInfo(ChatModel):
    """The model's context window as reported by the local server, or unknown.

    ``model_max_tokens`` is what the model supports; ``runtime_tokens`` is what
    the server is actually configured to use (Ollama ``num_ctx`` / LM Studio
    ``loaded_context_length``). Either may be ``None`` — never guessed.
    """

    model_max_tokens: int | None = Field(default=None, ge=0)
    runtime_tokens: int | None = Field(default=None, ge=0)
    source: Literal["ollama_show", "lmstudio_models", "model_config", "unknown"] = "unknown"
    note: str = Field(default="", max_length=400)

    @property
    def effective_tokens(self) -> int | None:
        return self.runtime_tokens or self.model_max_tokens


class ModelMemoryInfo(ChatModel):
    """Whether the model is loaded in the local server's memory right now.

    Reported only by a loopback Ollama (``/api/ps``); ``loaded`` is ``None``
    when the server can't say. ``context_tokens`` is the window the loaded
    model is actually running with.
    """

    loaded: bool | None = None
    size_bytes: int | None = Field(default=None, ge=0)
    gpu_bytes: int | None = Field(default=None, ge=0)
    # Apple Metal's reusable buffer cache in Pip's MLX worker (local MLX only).
    cache_bytes: int | None = Field(default=None, ge=0)
    context_tokens: int | None = Field(default=None, ge=0)
    expires_at: str | None = Field(default=None, max_length=64)
    # True when Pip's runner re-reads the whole chat every message (no prompt cache).
    rereads_whole_chat: bool = False
    source: Literal["ollama_ps", "mlx_worker", "unknown"] = "unknown"
    note: str = Field(default="", max_length=400)


class ThreadContextPreview(ChatModel):
    """Everything the next message in a thread would send, broken down by piece."""

    thread_id: str
    model_id: str = ""
    instructions_source: Literal["chat", "app_default", "none"] = "none"
    estimate_method: Literal["chars_div_4"] = "chars_div_4"
    segments: list[ContextSegment] = Field(default_factory=list)
    total_estimated_tokens: int = Field(ge=0)
    last_measured_prompt_tokens: int | None = Field(default=None, ge=0)
    last_measured_turn_id: str | None = None
    last_measured_multi_step: bool = False
    last_cached_prompt_tokens: int | None = Field(default=None, ge=0)
    window: ContextWindowInfo = Field(default_factory=ContextWindowInfo)
    memory: ModelMemoryInfo = Field(default_factory=ModelMemoryInfo)
    not_included: list[str] = Field(default_factory=list)
    # The exact messages + tool definitions the next request starts from, as
    # pretty JSON (before your new message and any document look-up are added).
    raw_request: str = ""
