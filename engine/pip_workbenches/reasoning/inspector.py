"""Exposed-text CoT inspector, trace provenance and capability gates (M6·1).

This module never claims access to hidden model reasoning. It separates
provenance categories strictly, keeps provider-summarized traces labeled as
such with raw tokens marked unavailable, and disables force-prefill / logit
inspection with a concrete reason unless the M5·3 capability probes pass.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Sequence
from enum import StrEnum
from typing import Final

from pip_core.schemas import JsonValue, StrictModel
from pip_core.store import canonical_json
from pip_workbenches.session.probes import (
    CapabilityProbeReport,
    CapabilityStatus,
    ResearchCapability,
    UnsupportedOperationError,
)
from pip_workbenches.session.reference_backend import BYTE_TOKENIZER, ByteTokenizer

CAUSAL_CLAIM_SCOPE: Final = "measured_intervention_on_this_model_input_run_only"
CAUSAL_CLAIM_NOTICE: Final = (
    "Causal claims are limited to the measured intervention on this model, input, and run; "
    "editing exposed text neither reveals nor proves hidden model reasoning."
)
RAW_TOKENS_UNAVAILABLE_REASON: Final = (
    "Underlying raw tokens are unavailable for provider-summarized traces and are never "
    "fabricated."
)


class TraceProvenance(StrEnum):
    """Strictly separated provenance categories for exposed reasoning text."""

    MODEL_NATIVE_THINKING = "model_native_thinking"
    PROMPTED_RATIONALE = "prompted_rationale"
    HUMAN_EDIT = "human_edit"
    SUMMARY = "summary"
    PROVIDER_SUMMARIZED = "provider_summarized"


PROVENANCE_LABELS: Final[dict[TraceProvenance, str]] = {
    TraceProvenance.MODEL_NATIVE_THINKING: "Model-native thinking (exposed)",
    TraceProvenance.PROMPTED_RATIONALE: "Prompted rationale",
    TraceProvenance.HUMAN_EDIT: "Human edit",
    TraceProvenance.SUMMARY: "Summary",
    TraceProvenance.PROVIDER_SUMMARIZED: (
        "Provider summarized · provider_summarized (raw tokens unavailable)"
    ),
}


class ReasoningTraceError(ValueError):
    """Invalid trace construction, edit or tokenization request."""


class RawTokensUnavailableError(ReasoningTraceError):
    """Raw tokens were requested for a provider-summarized trace."""


class OperationGate(StrictModel):
    """Availability of one capability-gated reasoning operation."""

    operation: str
    capability: str
    supported: bool
    status: CapabilityStatus | str
    reason: str
    backend_id: str = "unknown"
    report_id: str = "unprobed"

    def require(self) -> None:
        """Raise a typed, reason-carrying error when the operation is disabled."""

        if not self.supported:
            raise UnsupportedOperationError(
                capability=self.capability,
                reason=self.reason,
                operation=self.operation,
                backend_id=self.backend_id,
                report_id=self.report_id,
                status=self.status,
            )


def _gate_for(
    report: CapabilityProbeReport | None,
    capability: ResearchCapability,
    *,
    operation: str,
) -> OperationGate:
    if report is None:
        return OperationGate(
            operation=operation,
            capability=capability.value,
            supported=False,
            status=CapabilityStatus.FAILED,
            reason=(
                f"disabled: no capability probe report supplied; {capability.value} has not "
                "been proven on this backend/checkpoint"
            ),
        )
    outcome = report.outcome(capability)
    if report.is_enabled(capability):
        return OperationGate(
            operation=operation,
            capability=capability.value,
            supported=True,
            status=outcome.status,
            reason=(
                f"{capability.value} probe passed on backend {report.backend_id} "
                f"(report {report.report_id})"
            ),
            backend_id=report.backend_id,
            report_id=report.report_id,
        )
    detail = outcome.reason.strip() or f"{capability.value} probe status={outcome.status.value}"
    return OperationGate(
        operation=operation,
        capability=capability.value,
        supported=False,
        status=outcome.status,
        reason=f"disabled: {capability.value} probe status={outcome.status.value}: {detail}",
        backend_id=report.backend_id,
        report_id=report.report_id,
    )


def force_prefill_gate(
    report: CapabilityProbeReport | None,
    *,
    operation: str = "force_prefill",
) -> OperationGate:
    """Force-prefill availability gated on assistant_prefix_continuation."""

    return _gate_for(
        report, ResearchCapability.ASSISTANT_PREFIX_CONTINUATION, operation=operation
    )


def logit_inspection_gate(
    report: CapabilityProbeReport | None,
    *,
    operation: str = "logit_inspection",
) -> OperationGate:
    """Logit-inspection availability gated on raw_logits."""

    return _gate_for(report, ResearchCapability.RAW_LOGITS, operation=operation)


def constrained_logits_gate(
    report: CapabilityProbeReport | None,
    *,
    operation: str = "cfg_grammar_lock",
) -> OperationGate:
    """CFG grammar/logit-mask availability gated on constrained_logits."""

    return _gate_for(report, ResearchCapability.CONSTRAINED_LOGITS, operation=operation)


class ReasoningTrace(StrictModel):
    """One exposed reasoning trace with strict provenance and token availability."""

    trace_id: str
    step_id: str = ""
    provenance: TraceProvenance
    text: str = ""
    token_ids: tuple[int, ...] | None = None
    raw_tokens_available: bool = False
    tokenizer_id: str | None = None
    provider: str | None = None
    parent_trace_id: str | None = None
    summary_of_trace_id: str | None = None
    derived_from_provenance: TraceProvenance | None = None
    redacted: bool = False

    def model_post_init(self, __context: object) -> None:
        if self.provenance is TraceProvenance.PROVIDER_SUMMARIZED:
            if self.token_ids is not None:
                raise ValueError(
                    "provider_summarized traces must not carry raw token ids; never fabricate "
                    "unavailable tokens"
                )
            if self.raw_tokens_available:
                raise ValueError(
                    "provider_summarized traces must mark raw tokens unavailable"
                )
        elif self.token_ids is not None and not self.raw_tokens_available:
            raise ValueError("token_ids supplied but raw_tokens_available is false")
        elif self.token_ids is None and self.raw_tokens_available:
            raise ValueError("raw_tokens_available is true but no token_ids are present")
        if self.provenance is TraceProvenance.SUMMARY and self.summary_of_trace_id is None:
            raise ValueError("summary traces must reference their source trace")

    @property
    def provenance_label(self) -> str:
        return PROVENANCE_LABELS[self.provenance]

    @property
    def raw_tokens_status(self) -> str:
        return "available" if self.raw_tokens_available else "unavailable"

    @classmethod
    def record(
        cls,
        *,
        trace_id: str,
        provenance: TraceProvenance,
        text: str,
        token_ids: Sequence[int] | None = None,
        tokenizer: ByteTokenizer = BYTE_TOKENIZER,
        step_id: str = "",
        provider: str | None = None,
        parent_trace_id: str | None = None,
        summary_of_trace_id: str | None = None,
        derived_from_provenance: TraceProvenance | None = None,
        redacted: bool = False,
        retokenize: bool = True,
    ) -> ReasoningTrace:
        if provenance is TraceProvenance.PROVIDER_SUMMARIZED:
            if token_ids is not None:
                raise RawTokensUnavailableError(
                    "provider_summarized traces never accept or fabricate raw tokens"
                )
            return cls(
                trace_id=trace_id,
                step_id=step_id,
                provenance=provenance,
                text=text,
                token_ids=None,
                raw_tokens_available=False,
                tokenizer_id=None,
                provider=provider,
                parent_trace_id=parent_trace_id,
                summary_of_trace_id=summary_of_trace_id,
                derived_from_provenance=derived_from_provenance,
                redacted=True,
            )
        resolved_ids: tuple[int, ...] | None
        if token_ids is not None:
            resolved_ids = tuple(int(token) for token in token_ids)
        elif retokenize:
            resolved_ids = tokenizer.encode(text)
        else:
            resolved_ids = None
        return cls(
            trace_id=trace_id,
            step_id=step_id,
            provenance=provenance,
            text=text,
            token_ids=resolved_ids,
            raw_tokens_available=resolved_ids is not None,
            tokenizer_id=tokenizer.tokenizer_id if resolved_ids is not None else None,
            provider=provider,
            parent_trace_id=parent_trace_id,
            summary_of_trace_id=summary_of_trace_id,
            derived_from_provenance=derived_from_provenance,
            redacted=redacted,
        )


def retokenize_trace(
    trace: ReasoningTrace, *, tokenizer: ByteTokenizer = BYTE_TOKENIZER
) -> tuple[int, ...]:
    """Retokenize an exposed trace; provider-summarized raw tokens stay unavailable."""

    if trace.provenance is TraceProvenance.PROVIDER_SUMMARIZED:
        raise RawTokensUnavailableError(
            f"trace {trace.trace_id!r} is provider_summarized: {RAW_TOKENS_UNAVAILABLE_REASON}"
        )
    return tuple(int(token) for token in tokenizer.encode(trace.text))


class TraceInspectionView(StrictModel):
    """Read-only inspector projection of one trace with gates and disclaimers."""

    trace_id: str
    step_id: str
    provenance: TraceProvenance
    provenance_label: str
    text: str
    raw_tokens_available: bool
    raw_tokens_status: str
    raw_tokens: tuple[int, ...] | str
    token_count: int
    redacted: bool
    parent_trace_id: str | None = None
    summary_of_trace_id: str | None = None
    derived_from_provenance: TraceProvenance | None = None
    force_prefill: OperationGate
    logit_inspection: OperationGate
    constrained_logits: OperationGate
    warnings: tuple[str, ...] = ()
    causal_claim_scope: str = CAUSAL_CLAIM_SCOPE
    causal_claim_notice: str = CAUSAL_CLAIM_NOTICE


class TraceInspector:
    """In-memory exposed-text trace inspector with strict provenance separation."""

    def __init__(self, *, capability_report: CapabilityProbeReport | None = None) -> None:
        self._traces: OrderedDict[str, ReasoningTrace] = OrderedDict()
        self._capability_report = capability_report
        self._counter = 0

    def set_capability_report(self, report: CapabilityProbeReport | None) -> None:
        self._capability_report = report

    @property
    def capability_report(self) -> CapabilityProbeReport | None:
        return self._capability_report

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}-{self._counter:04d}"

    def add(self, trace: ReasoningTrace) -> ReasoningTrace:
        if trace.trace_id in self._traces:
            raise ReasoningTraceError(f"trace {trace.trace_id!r} already exists")
        self._traces[trace.trace_id] = trace
        return trace

    def record(
        self,
        *,
        provenance: TraceProvenance,
        text: str,
        trace_id: str | None = None,
        step_id: str = "",
        provider: str | None = None,
        tokenizer: ByteTokenizer = BYTE_TOKENIZER,
    ) -> ReasoningTrace:
        prefix = provenance.value[:12]
        tid = trace_id or self._next_id(prefix)
        trace = ReasoningTrace.record(
            trace_id=tid,
            provenance=provenance,
            text=text,
            step_id=step_id,
            provider=provider,
            tokenizer=tokenizer,
        )
        return self.add(trace)

    def record_provider_summarized(
        self,
        *,
        text: str,
        trace_id: str | None = None,
        step_id: str = "",
        provider: str | None = None,
    ) -> ReasoningTrace:
        tid = trace_id or self._next_id("providersum")
        trace = ReasoningTrace.record(
            trace_id=tid,
            provenance=TraceProvenance.PROVIDER_SUMMARIZED,
            text=text,
            step_id=step_id,
            provider=provider,
        )
        return self.add(trace)

    def get(self, trace_id: str) -> ReasoningTrace:
        trace = self._traces.get(trace_id)
        if trace is None:
            raise ReasoningTraceError(f"unknown trace {trace_id!r}")
        return trace

    def list_traces(self) -> tuple[ReasoningTrace, ...]:
        return tuple(self._traces.values())

    def inspect(self, trace_id: str) -> TraceInspectionView:
        trace = self.get(trace_id)
        warnings: list[str] = []
        if trace.provenance is TraceProvenance.PROVIDER_SUMMARIZED:
            warnings.append(RAW_TOKENS_UNAVAILABLE_REASON)
            raw_tokens: tuple[int, ...] | str = "unavailable"
            token_count = 0
        else:
            raw_tokens = trace.token_ids if trace.token_ids is not None else "unavailable"
            token_count = len(trace.token_ids) if trace.token_ids is not None else 0
            if trace.token_ids is None:
                warnings.append("raw tokens have not been populated for this trace")
        if (
            trace.derived_from_provenance is TraceProvenance.PROVIDER_SUMMARIZED
            and trace.provenance is TraceProvenance.HUMAN_EDIT
        ):
            warnings.append(
                "human edit derived from a provider_summarized trace; the source trace's raw "
                "tokens remain unavailable"
            )
        return TraceInspectionView(
            trace_id=trace.trace_id,
            step_id=trace.step_id,
            provenance=trace.provenance,
            provenance_label=trace.provenance_label,
            text=trace.text,
            raw_tokens_available=trace.raw_tokens_available,
            raw_tokens_status=trace.raw_tokens_status,
            raw_tokens=raw_tokens,
            token_count=token_count,
            redacted=trace.redacted,
            parent_trace_id=trace.parent_trace_id,
            summary_of_trace_id=trace.summary_of_trace_id,
            derived_from_provenance=trace.derived_from_provenance,
            force_prefill=force_prefill_gate(self._capability_report),
            logit_inspection=logit_inspection_gate(self._capability_report),
            constrained_logits=constrained_logits_gate(self._capability_report),
            warnings=tuple(warnings),
        )

    def edit(
        self,
        trace_id: str,
        edited_text: str,
        *,
        new_trace_id: str | None = None,
        step_id: str | None = None,
        tokenizer: ByteTokenizer = BYTE_TOKENIZER,
    ) -> ReasoningTrace:
        source = self.get(trace_id)
        tid = new_trace_id or self._next_id("humanedit")
        if source.provenance is TraceProvenance.PROVIDER_SUMMARIZED:
            trace = ReasoningTrace.record(
                trace_id=tid,
                provenance=TraceProvenance.HUMAN_EDIT,
                text=edited_text,
                token_ids=None,
                tokenizer=tokenizer,
                step_id=step_id if step_id is not None else source.step_id,
                parent_trace_id=source.trace_id,
                derived_from_provenance=TraceProvenance.PROVIDER_SUMMARIZED,
                redacted=True,
                retokenize=False,
            )
            return self.add(trace)
        trace = ReasoningTrace.record(
            trace_id=tid,
            provenance=TraceProvenance.HUMAN_EDIT,
            text=edited_text,
            tokenizer=tokenizer,
            step_id=step_id if step_id is not None else source.step_id,
            parent_trace_id=source.trace_id,
            derived_from_provenance=source.provenance,
        )
        return self.add(trace)

    def truncate(
        self,
        trace_id: str,
        new_length: int,
        *,
        new_trace_id: str | None = None,
        tokenizer: ByteTokenizer = BYTE_TOKENIZER,
    ) -> ReasoningTrace:
        source = self.get(trace_id)
        if new_length < 0:
            raise ReasoningTraceError("truncate length must be non-negative")
        if source.provenance is TraceProvenance.PROVIDER_SUMMARIZED:
            return self.edit(
                trace_id, source.text[:new_length], new_trace_id=new_trace_id
            )
        return self.edit(
            trace_id, source.text[:new_length], new_trace_id=new_trace_id, tokenizer=tokenizer
        )

    replace = edit

    def summarize(
        self,
        trace_id: str,
        summary_text: str,
        *,
        new_trace_id: str | None = None,
        tokenizer: ByteTokenizer = BYTE_TOKENIZER,
    ) -> ReasoningTrace:
        source = self.get(trace_id)
        tid = new_trace_id or self._next_id("summary")
        trace = ReasoningTrace.record(
            trace_id=tid,
            provenance=TraceProvenance.SUMMARY,
            text=summary_text,
            tokenizer=tokenizer,
            step_id=source.step_id,
            parent_trace_id=source.trace_id,
            summary_of_trace_id=source.trace_id,
            derived_from_provenance=source.provenance,
        )
        return self.add(trace)

    def export(self, *, trace_ids: Sequence[str] | None = None) -> dict[str, JsonValue]:
        selected = (
            [self.get(tid) for tid in trace_ids]
            if trace_ids is not None
            else list(self._traces.values())
        )
        entries: list[JsonValue] = []
        for trace in selected:
            if trace.provenance is TraceProvenance.PROVIDER_SUMMARIZED:
                raw_tokens: JsonValue = "unavailable"
            elif trace.token_ids is not None:
                raw_tokens = [int(token) for token in trace.token_ids]
            else:
                raw_tokens = "unavailable"
            entries.append(
                {
                    "trace_id": trace.trace_id,
                    "step_id": trace.step_id,
                    "provenance": trace.provenance.value,
                    "provenance_label": trace.provenance_label,
                    "text": trace.text,
                    "raw_tokens_status": trace.raw_tokens_status,
                    "raw_tokens_available": trace.raw_tokens_available,
                    "raw_tokens": raw_tokens,
                    "redacted": trace.redacted,
                    "parent_trace_id": trace.parent_trace_id,
                    "summary_of_trace_id": trace.summary_of_trace_id,
                    "derived_from_provenance": (
                        trace.derived_from_provenance.value
                        if trace.derived_from_provenance is not None
                        else None
                    ),
                }
            )
        payload: dict[str, JsonValue] = {
            "schema_version": "m6.1.trace-export.v1",
            "provenance_categories": [item.value for item in TraceProvenance],
            "traces": entries,
            "causal_claim_scope": CAUSAL_CLAIM_SCOPE,
            "causal_claim_notice": CAUSAL_CLAIM_NOTICE,
            "provider_summarized_raw_tokens_available": False,
        }
        payload["export_sha256"] = hashlib.sha256(
            canonical_json(payload)
        ).hexdigest()
        return payload


__all__ = [
    "CAUSAL_CLAIM_NOTICE",
    "CAUSAL_CLAIM_SCOPE",
    "PROVENANCE_LABELS",
    "RAW_TOKENS_UNAVAILABLE_REASON",
    "OperationGate",
    "RawTokensUnavailableError",
    "ReasoningTrace",
    "ReasoningTraceError",
    "TraceInspectionView",
    "TraceInspector",
    "TraceProvenance",
    "constrained_logits_gate",
    "force_prefill_gate",
    "logit_inspection_gate",
    "retokenize_trace",
]
