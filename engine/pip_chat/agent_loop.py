"""Multi-step agentic loop: stream → tools → approval → execute → repeat.

The loop owns the *policy* decisions and nothing else. It never touches a
desktop, never posts input, and never executes a tool the registry does not know.
Every real side effect is a registered tool call, and every mutating/shell call
passes through the approval callback first, which may allow once, allow for the
session, or deny. A denial is returned to the model as a structured tool message
so it can adapt instead of crashing.

Cancellation is cooperative: the caller's ``threading.Event`` is checked between
stream chunks, before each tool call, and inside long-running tools.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from pip_chat.contracts import (
    AgentEvent,
    ApprovalDecision,
    ApprovalStatus,
    CancelledEvent,
    ChatMessage,
    ChatRole,
    ContentDeltaEvent,
    ErrorEvent,
    MetricsEvent,
    RagCitation,
    RagRetrievedEvent,
    RagTurnMeta,
    ReasoningBlock,
    ReasoningDeltaEvent,
    ReasoningEffort,
    ReasoningProvenance,
    RunConfig,
    StreamRequest,
    ThreadRagConfig,
    ToolApprovalRequiredEvent,
    ToolCall,
    ToolCallRecord,
    ToolCallStartedEvent,
    ToolPolicy,
    ToolResultEvent,
    ToolRiskLevel,
    TurnCompletedEvent,
    TurnMetrics,
    TurnStartedEvent,
    TurnStatus,
)
from pip_chat.errors import ChatError, RunCancelled
from pip_chat.providers import ChatProvider, ChunkKind, UsagePayload
from pip_chat.rag import (
    Embedder,
    EmbedderError,
    HybridRetriever,
    RagError,
    RagNotFoundError,
    format_retrieved_context,
)
from pip_chat.reasoning import ThinkTagSplitter
from pip_chat.tools import (
    ToolContext,
    ToolExecutionResult,
    ToolRegistry,
    WorkspaceSandbox,
    parse_fallback_tool_calls,
)

ApprovalCallback = Callable[[ToolCall, ToolRiskLevel, dict[str, Any]], ApprovalDecision]

DENIAL_MESSAGE = (
    "The user denied this tool call. Do not retry the same action. "
    "Explain what you were trying to do and ask the user how to proceed."
)


@dataclass
class _StepOutcome:
    content: str
    reasoning_text: str
    reasoning_provenance: ReasoningProvenance
    tool_calls: list[ToolCall]
    metrics: TurnMetrics
    error: ChatError | None = None


def _merge_metrics(total: TurnMetrics, step: TurnMetrics) -> TurnMetrics:
    def _sum(left: float | int | None, right: float | int | None) -> Any:
        if left is None:
            return right
        if right is None:
            return left
        return left + right

    ttft = total.ttft_ms if total.ttft_ms is not None else step.ttft_ms
    return TurnMetrics(
        ttft_ms=ttft,
        total_ms=_sum(total.total_ms, step.total_ms),
        prompt_tokens=_sum(total.prompt_tokens, step.prompt_tokens),
        completion_tokens=_sum(total.completion_tokens, step.completion_tokens),
        thinking_tokens=_sum(total.thinking_tokens, step.thinking_tokens),
        cached_prompt_tokens=_sum(total.cached_prompt_tokens, step.cached_prompt_tokens),
    )


class ChatAgentLoop:
    """Runs one chat turn, streaming typed events and persisting nothing itself."""

    def __init__(
        self,
        *,
        provider: ChatProvider,
        registry: ToolRegistry,
        sandbox: WorkspaceSandbox,
        run_config: RunConfig,
        request_approval: ApprovalCallback | None = None,
        cancel: threading.Event | None = None,
        session_approvals: set[str] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        rag_retriever: HybridRetriever | None = None,
        rag_config: ThreadRagConfig | None = None,
        rag_embedder_factory: Callable[[str], Embedder] | None = None,
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._sandbox = sandbox
        self._run_config = run_config
        self._request_approval = request_approval
        self._cancel = cancel if cancel is not None else threading.Event()
        self._session_approvals = session_approvals if session_approvals is not None else set()
        self._clock = clock
        self._rag_retriever = rag_retriever
        self._rag_config = rag_config
        self._rag_embedder_factory = rag_embedder_factory

    # MARK: - Public entry point

    def run(
        self,
        messages: Sequence[ChatMessage],
        *,
        run_id: str = "",
        turn_id: str = "",
    ) -> Iterator[AgentEvent]:
        history = list(messages)
        if self._run_config.system_prompt and not (
            history and history[0].role is ChatRole.SYSTEM
        ):
            history.insert(
                0, ChatMessage(role=ChatRole.SYSTEM, content=self._run_config.system_prompt)
            )
        yield TurnStartedEvent(
            run_id=run_id,
            turn_id=turn_id,
            model_id=self._run_config.model_id,
            step=1,
        )

        rag_citations, rag_meta, rag_event = self._maybe_retrieve_rag(
            history, run_id=run_id
        )
        if rag_event is not None:
            yield rag_event

        records: list[ToolCallRecord] = []
        reasoning_parts: list[str] = []
        saw_native = False
        saw_tag = False
        metrics = TurnMetrics()
        content = ""

        try:
            for step in range(1, self._run_config.max_steps + 1):
                if self._cancel.is_set():
                    yield CancelledEvent(run_id=run_id, reason="cancelled before step")
                    return
                outcome = yield from self._stream_step(history, step, run_id)
                metrics = _merge_metrics(metrics, outcome.metrics)
                if outcome.reasoning_text:
                    reasoning_parts.append(outcome.reasoning_text)
                    if outcome.reasoning_provenance is ReasoningProvenance.NATIVE:
                        saw_native = True
                    elif outcome.reasoning_provenance is ReasoningProvenance.TAG_PARSED:
                        saw_tag = True
                content = outcome.content

                if outcome.error is not None:
                    yield ErrorEvent(
                        run_id=run_id,
                        code=outcome.error.code,
                        message=outcome.error.message,
                        step=step,
                    )
                    yield self._completed(
                        run_id=run_id,
                        turn_id=turn_id,
                        content=content,
                        reasoning_parts=reasoning_parts,
                        saw_native=saw_native,
                        saw_tag=saw_tag,
                        status=TurnStatus.ERROR,
                        stop_reason=outcome.error.code,
                        step=step,
                        records=records,
                        metrics=metrics,
                        rag_citations=rag_citations,
                        rag_meta=rag_meta,
                    )
                    return

                if not outcome.tool_calls:
                    yield self._completed(
                        run_id=run_id,
                        turn_id=turn_id,
                        content=content,
                        reasoning_parts=reasoning_parts,
                        saw_native=saw_native,
                        saw_tag=saw_tag,
                        status=TurnStatus.COMPLETED,
                        stop_reason="completed",
                        step=step,
                        records=records,
                        metrics=metrics,
                        rag_citations=rag_citations,
                        rag_meta=rag_meta,
                    )
                    return

                history.append(
                    ChatMessage(
                        role=ChatRole.ASSISTANT,
                        content=outcome.content,
                        tool_calls=outcome.tool_calls,
                    )
                )
                for call in outcome.tool_calls:
                    if self._cancel.is_set():
                        yield CancelledEvent(run_id=run_id, reason="cancelled before tool call")
                        return
                    risk = self._risk_for(call)
                    yield ToolCallStartedEvent(
                        run_id=run_id,
                        call_id=call.call_id,
                        tool_name=call.tool_name,
                        arguments=call.arguments,
                        risk_level=risk,
                        step=step,
                    )
                    record = yield from self._execute_call(call, step, run_id)
                    records.append(record)
                    history.append(
                        ChatMessage(
                            role=ChatRole.TOOL,
                            content=record.output_text,
                            tool_call_id=call.call_id,
                            name=call.tool_name,
                        )
                    )

            yield self._completed(
                run_id=run_id,
                turn_id=turn_id,
                content=content,
                reasoning_parts=reasoning_parts,
                saw_native=saw_native,
                saw_tag=saw_tag,
                status=TurnStatus.COMPLETED,
                stop_reason="max_steps",
                step=self._run_config.max_steps,
                records=records,
                metrics=metrics,
                rag_citations=rag_citations,
                rag_meta=rag_meta,
            )
        except RunCancelled as exc:
            yield CancelledEvent(run_id=run_id, reason=str(exc) or "cancelled")
        except ChatError as exc:
            yield ErrorEvent(run_id=run_id, code=exc.code, message=exc.message, step=1)
            yield self._completed(
                run_id=run_id,
                turn_id=turn_id,
                content=content,
                reasoning_parts=reasoning_parts,
                saw_native=saw_native,
                saw_tag=saw_tag,
                status=TurnStatus.ERROR,
                stop_reason=exc.code,
                step=1,
                records=records,
                metrics=metrics,
                rag_citations=rag_citations,
                rag_meta=rag_meta,
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            yield ErrorEvent(run_id=run_id, code="internal_error", message=message, step=1)
            yield self._completed(
                run_id=run_id,
                turn_id=turn_id,
                content=content,
                reasoning_parts=reasoning_parts,
                saw_native=saw_native,
                saw_tag=saw_tag,
                status=TurnStatus.ERROR,
                stop_reason="internal_error",
                step=1,
                records=records,
                metrics=metrics,
                rag_citations=rag_citations,
                rag_meta=rag_meta,
            )

    # MARK: - RAG retrieval & zero-authority context injection

    def _maybe_retrieve_rag(
        self,
        history: list[ChatMessage],
        *,
        run_id: str,
    ) -> tuple[list[RagCitation], RagTurnMeta | None, RagRetrievedEvent | None]:
        """Query the attached RAG collection and fence chunks as zero-authority data."""

        cfg = self._rag_config
        retriever = self._rag_retriever
        if retriever is None or cfg is None or not cfg.is_active:
            return [], None, None

        collection_id = (cfg.collection_id or "").strip()
        if not collection_id:
            return [], None, None

        last_user_index: int | None = None
        for index in range(len(history) - 1, -1, -1):
            if history[index].role is ChatRole.USER and history[index].content.strip():
                last_user_index = index
                break
        if last_user_index is None:
            return [], None, None

        query_text = history[last_user_index].content
        try:
            collection = retriever.store.get_collection(collection_id)
        except (RagNotFoundError, RagError):
            return [], None, None

        embedder = (
            self._rag_embedder_factory(collection.embed_model)
            if self._rag_embedder_factory is not None
            else None
        )
        try:
            result = retriever.query(
                query_text,
                collection_id=collection_id,
                embedder=embedder,
                top_k=cfg.top_k,
                rrf_alpha=cfg.rrf_alpha,
                min_score=cfg.min_score,
                max_context_tokens=cfg.max_context_tokens,
                allow_lexical_only=True,
            )
        except (RagError, EmbedderError):
            return [], None, None

        citations = [
            RagCitation(
                chunk_id=hit.chunk_id,
                source_path=hit.source_path,
                line_start=hit.line_start,
                line_end=hit.line_end,
                heading_path=hit.heading_path,
                text=hit.text,
                token_estimate=hit.token_estimate,
                bm25_rank=hit.bm25_rank,
                bm25_score=(
                    round(hit.bm25_score, 6) if hit.bm25_score is not None else None
                ),
                vector_rank=hit.vector_rank,
                vector_score=(
                    round(hit.vector_score, 6) if hit.vector_score is not None else None
                ),
                fused_score=round(hit.fused_score, 8),
                included_in_budget=hit.included_in_budget,
                excluded_reason=hit.excluded_reason,
            )
            for hit in result.hits
        ]
        timing_ms = {key: round(value, 3) for key, value in result.timing_ms.items()}
        meta = RagTurnMeta(
            collection_id=collection_id,
            query=query_text,
            used_tokens=result.used_tokens,
            max_context_tokens=result.max_context_tokens,
            timing_ms=timing_ms,
            lexical_only=result.lexical_only,
        )
        event = RagRetrievedEvent(
            run_id=run_id,
            collection_id=collection_id,
            query=query_text,
            citations=citations,
            used_tokens=result.used_tokens,
            max_context_tokens=result.max_context_tokens,
            timing_ms=timing_ms,
            lexical_only=result.lexical_only,
        )

        # Inject zero-authority reference data into the in-memory copy of the latest
        # user message only (never into the system prompt, never mutating stored text).
        context_block = format_retrieved_context(result.hits)
        if context_block:
            original = history[last_user_index]
            history[last_user_index] = original.model_copy(
                update={"content": f"{context_block}\n\n{original.content}"}
            )

        return citations, meta, event

    # MARK: - One LLM step

    def _stream_step(
        self, history: list[ChatMessage], step: int, run_id: str
    ) -> Generator[AgentEvent, None, _StepOutcome]:
        request = StreamRequest(
            messages=history,
            tools=self._tool_definitions(),
            model_id=self._run_config.model_id,
            reasoning_effort=self._run_config.reasoning_effort,
            temperature=self._run_config.temperature,
            top_p=self._run_config.top_p,
            max_tokens=self._run_config.max_tokens,
        )
        splitter = ThinkTagSplitter()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        saw_native = False
        saw_tag = False
        tool_accumulator: dict[int, dict[str, str]] = {}
        usage = UsagePayload()
        started = self._clock()
        first_token_at: float | None = None
        error: ChatError | None = None

        def note_token() -> None:
            nonlocal first_token_at
            if first_token_at is None:
                first_token_at = self._clock()

        def emit_splits(text: str) -> Iterator[AgentEvent]:
            nonlocal saw_native, saw_tag
            for split in splitter.feed(text):
                if split.kind == "content":
                    content_parts.append(split.text)
                    yield ContentDeltaEvent(run_id=run_id, text=split.text, step=step)
                else:
                    saw_tag = True
                    reasoning_parts.append(split.text)
                    yield ReasoningDeltaEvent(
                        run_id=run_id,
                        text=split.text,
                        provenance=ReasoningProvenance.TAG_PARSED,
                        step=step,
                    )

        try:
            for chunk in self._provider.stream(request, self._cancel):
                if self._cancel.is_set():
                    raise RunCancelled("cancelled while streaming")
                if chunk.kind is ChunkKind.REASONING:
                    saw_native = True
                    note_token()
                    reasoning_parts.append(chunk.text)
                    yield ReasoningDeltaEvent(
                        run_id=run_id,
                        text=chunk.text,
                        provenance=ReasoningProvenance.NATIVE,
                        step=step,
                    )
                elif chunk.kind is ChunkKind.CONTENT:
                    note_token()
                    yield from emit_splits(chunk.text)
                elif chunk.kind is ChunkKind.TOOL_CALL:
                    entry = tool_accumulator.setdefault(
                        chunk.tool_index, {"id": "", "name": "", "arguments": ""}
                    )
                    if chunk.tool_id:
                        entry["id"] = chunk.tool_id
                    if chunk.tool_name:
                        entry["name"] += chunk.tool_name
                    entry["arguments"] += chunk.arguments_delta
                elif chunk.kind is ChunkKind.USAGE and chunk.usage is not None:
                    usage = chunk.usage
        except RunCancelled:
            raise
        except ChatError as exc:
            error = exc

        for split in splitter.finish():
            if split.kind == "content":
                content_parts.append(split.text)
                yield ContentDeltaEvent(run_id=run_id, text=split.text, step=step)
            else:
                saw_tag = True
                reasoning_parts.append(split.text)
                yield ReasoningDeltaEvent(
                    run_id=run_id,
                    text=split.text,
                    provenance=ReasoningProvenance.TAG_PARSED,
                    step=step,
                )

        content = "".join(content_parts)
        calls = self._assemble_calls(tool_accumulator, step)
        if not calls:
            fallback_calls, cleaned = parse_fallback_tool_calls(content)
            if fallback_calls:
                calls = fallback_calls
                content = cleaned

        total_ms = round((self._clock() - started) * 1000, 3)
        ttft_ms = (
            None
            if first_token_at is None
            else round((first_token_at - started) * 1000, 3)
        )
        metrics = TurnMetrics(
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            thinking_tokens=usage.thinking_tokens,
            cached_prompt_tokens=usage.cached_prompt_tokens,
        )
        yield MetricsEvent(run_id=run_id, metrics=metrics, step=step)

        if saw_native:
            provenance = ReasoningProvenance.NATIVE
        elif saw_tag:
            provenance = ReasoningProvenance.TAG_PARSED
        else:
            provenance = ReasoningProvenance.UNAVAILABLE
        return _StepOutcome(
            content=content,
            reasoning_text="".join(reasoning_parts),
            reasoning_provenance=provenance,
            tool_calls=calls,
            metrics=metrics,
            error=error,
        )

    def _tool_definitions(self) -> list[Any]:
        return [
            self._registry.get(name).definition
            for name in self._registry.names()
            if self._registry.policy(name) is not ToolPolicy.DISABLED
        ]

    def _assemble_calls(
        self, accumulator: dict[int, dict[str, str]], step: int
    ) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for index in sorted(accumulator):
            entry = accumulator[index]
            name = entry["name"].strip()
            if not name:
                continue
            arguments: dict[str, Any] = {}
            raw = entry["arguments"].strip()
            if raw:
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    parsed = {}
                if isinstance(parsed, dict):
                    arguments = parsed
            calls.append(
                ToolCall(
                    call_id=entry["id"] or f"call_{step}_{index}",
                    tool_name=name,
                    arguments=arguments,
                )
            )
        return calls

    # MARK: - Tool execution and approval

    def _risk_for(self, call: ToolCall) -> ToolRiskLevel:
        try:
            return self._registry.get(call.tool_name).definition.risk_level
        except ChatError:
            return ToolRiskLevel.READ

    def _execute_call(
        self, call: ToolCall, step: int, run_id: str
    ) -> Generator[AgentEvent, None, ToolCallRecord]:
        try:
            tool = self._registry.get(call.tool_name)
        except ChatError as exc:
            return (yield from self._finish(
                call,
                step,
                run_id,
                ToolExecutionResult(exc.message, is_error=True),
                ApprovalStatus.AUTO,
            ))

        risk = tool.definition.risk_level
        try:
            policy = self._registry.policy(call.tool_name)
        except ChatError as exc:
            return (yield from self._finish(
                call,
                step,
                run_id,
                ToolExecutionResult(exc.message, is_error=True),
                ApprovalStatus.AUTO,
            ))

        if policy is ToolPolicy.DISABLED:
            return (yield from self._finish(
                call,
                step,
                run_id,
                ToolExecutionResult(
                    f"Tool '{call.tool_name}' is disabled by policy; it was not executed.",
                    is_error=True,
                ),
                ApprovalStatus.DENIED,
            ))

        approval_status = ApprovalStatus.AUTO
        if policy is ToolPolicy.ASK:
            if call.tool_name in self._session_approvals:
                approval_status = ApprovalStatus.ALLOW_SESSION
            else:
                metadata = self._registry.preview(call.tool_name, call.arguments)
                yield ToolApprovalRequiredEvent(
                    run_id=run_id,
                    call_id=call.call_id,
                    tool_name=call.tool_name,
                    arguments=call.arguments,
                    risk_level=risk,
                    approval_metadata=metadata,
                    step=step,
                )
                decision = (
                    self._request_approval(call, risk, metadata)
                    if self._request_approval is not None
                    else ApprovalDecision.DENY
                )
                if decision is ApprovalDecision.DENY:
                    return (yield from self._finish(
                        call,
                        step,
                        run_id,
                        ToolExecutionResult(DENIAL_MESSAGE, is_error=True),
                        ApprovalStatus.DENIED,
                    ))
                if decision is ApprovalDecision.ALLOW_SESSION:
                    self._session_approvals.add(call.tool_name)
                    approval_status = ApprovalStatus.ALLOW_SESSION
                else:
                    approval_status = ApprovalStatus.ALLOW_ONCE

        if self._cancel.is_set():
            raise RunCancelled("cancelled before tool execution")

        context = ToolContext(sandbox=self._sandbox, cancel=self._cancel, clock=self._clock)
        started = self._clock()
        try:
            result = self._registry.execute(call.tool_name, call.arguments, context)
        except RunCancelled:
            raise
        except ChatError as exc:
            result = ToolExecutionResult(exc.message, is_error=True)
        duration_ms = int((self._clock() - started) * 1000)
        record = ToolCallRecord(
            call_id=call.call_id,
            tool_name=call.tool_name,
            arguments=call.arguments,
            risk_level=risk,
            approval_status=approval_status,
            output_text=result.output_text,
            is_error=result.is_error,
            duration_ms=duration_ms,
        )
        yield ToolResultEvent(
            run_id=run_id,
            call_id=call.call_id,
            tool_name=call.tool_name,
            output_text=result.output_text,
            is_error=result.is_error,
            duration_ms=duration_ms,
            approval_status=approval_status,
            step=step,
        )
        return record

    def _finish(
        self,
        call: ToolCall,
        step: int,
        run_id: str,
        result: ToolExecutionResult,
        approval_status: ApprovalStatus,
    ) -> Generator[AgentEvent, None, ToolCallRecord]:
        record = ToolCallRecord(
            call_id=call.call_id,
            tool_name=call.tool_name,
            arguments=call.arguments,
            risk_level=self._risk_for(call),
            approval_status=approval_status,
            output_text=result.output_text,
            is_error=result.is_error,
            duration_ms=0,
        )
        yield ToolResultEvent(
            run_id=run_id,
            call_id=call.call_id,
            tool_name=call.tool_name,
            output_text=result.output_text,
            is_error=result.is_error,
            duration_ms=0,
            approval_status=approval_status,
            step=step,
        )
        return record

    # MARK: - Completion

    def _completed(
        self,
        *,
        run_id: str,
        turn_id: str,
        content: str,
        reasoning_parts: list[str],
        saw_native: bool,
        saw_tag: bool,
        status: TurnStatus,
        stop_reason: str,
        step: int,
        records: list[ToolCallRecord],
        metrics: TurnMetrics,
        rag_citations: Sequence[RagCitation] = (),
        rag_meta: RagTurnMeta | None = None,
    ) -> TurnCompletedEvent:
        if saw_native:
            provenance = ReasoningProvenance.NATIVE
        elif saw_tag:
            provenance = ReasoningProvenance.TAG_PARSED
        else:
            provenance = ReasoningProvenance.UNAVAILABLE
        return TurnCompletedEvent(
            run_id=run_id,
            turn_id=turn_id,
            content=content,
            reasoning=ReasoningBlock(
                text="".join(reasoning_parts),
                provenance=provenance,
                thinking_tokens=metrics.thinking_tokens,
            ),
            status=status,
            stop_reason=stop_reason,
            steps=step,
            tool_calls=records,
            metrics=metrics,
            rag_citations=list(rag_citations),
            rag_meta=rag_meta,
        )


def default_run_config(
    model_id: str = "", effort: ReasoningEffort = ReasoningEffort.OFF
) -> RunConfig:
    """Convenience constructor used by the daemon and tests."""

    return RunConfig(model_id=model_id, reasoning_effort=effort)
