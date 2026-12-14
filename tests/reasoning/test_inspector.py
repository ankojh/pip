"""Exposed-text CoT inspector provenance and capability-gate tests (M6·1)."""

from __future__ import annotations

import pytest

from pip_workbenches.reasoning import (
    CAUSAL_CLAIM_NOTICE,
    CAUSAL_CLAIM_SCOPE,
    PROVENANCE_LABELS,
    RawTokensUnavailableError,
    ReasoningTrace,
    TraceInspector,
    TraceProvenance,
    force_prefill_gate,
    logit_inspection_gate,
    retokenize_trace,
)
from pip_workbenches.session.probes import (
    CapabilityProbeSuite,
    UnsupportedOperationError,
)
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)


def test_provenance_categories_are_strict_and_labelled() -> None:
    assert [item.value for item in TraceProvenance] == [
        "model_native_thinking",
        "prompted_rationale",
        "human_edit",
        "summary",
        "provider_summarized",
    ]
    assert set(PROVENANCE_LABELS) == set(TraceProvenance)
    inspector = TraceInspector()
    native = inspector.record(
        provenance=TraceProvenance.MODEL_NATIVE_THINKING,
        text="native exposed scratchpad",
        trace_id="native-1",
    )
    prompted = inspector.record(
        provenance=TraceProvenance.PROMPTED_RATIONALE,
        text="prompted rationale",
        trace_id="prompted-1",
    )
    edit = inspector.edit("prompted-1", "human changed rationale")
    summary = inspector.summarize("native-1", "short summary")
    assert native.provenance is TraceProvenance.MODEL_NATIVE_THINKING
    assert prompted.provenance is TraceProvenance.PROMPTED_RATIONALE
    assert edit.provenance is TraceProvenance.HUMAN_EDIT
    assert edit.parent_trace_id == "prompted-1"
    assert summary.provenance is TraceProvenance.SUMMARY
    assert summary.summary_of_trace_id == "native-1"
    for trace in inspector.list_traces():
        view = inspector.inspect(trace.trace_id)
        assert view.provenance is trace.provenance
        assert view.provenance_label == PROVENANCE_LABELS[trace.provenance]
        assert view.causal_claim_scope == CAUSAL_CLAIM_SCOPE
        assert view.causal_claim_notice == CAUSAL_CLAIM_NOTICE
        assert "neither reveals nor proves hidden model reasoning" in (
            view.causal_claim_notice
        )


def test_provider_summarized_trace_stays_labelled_and_never_fabricates_tokens() -> None:
    inspector = TraceInspector()
    trace = inspector.record_provider_summarized(
        text="provider says it thought about the file",
        trace_id="prov-1",
        provider="remote_api",
    )
    assert trace.provenance is TraceProvenance.PROVIDER_SUMMARIZED
    assert trace.token_ids is None
    assert trace.raw_tokens_available is False
    view = inspector.inspect("prov-1")
    assert view.provenance is TraceProvenance.PROVIDER_SUMMARIZED
    assert "provider_summarized" in view.provenance_label
    assert view.raw_tokens_available is False
    assert view.raw_tokens_status == "unavailable"
    assert view.raw_tokens == "unavailable"
    assert any("unavailable" in warning.lower() for warning in view.warnings)
    with pytest.raises(RawTokensUnavailableError):
        retokenize_trace(trace)
    with pytest.raises(ValueError):
        ReasoningTrace(
            trace_id="bad",
            provenance=TraceProvenance.PROVIDER_SUMMARIZED,
            text="summary",
            token_ids=(1, 2, 3),
            raw_tokens_available=True,
        )
    edit = inspector.edit("prov-1", "human rewrite of the exposed summary")
    assert edit.provenance is TraceProvenance.HUMAN_EDIT
    assert edit.derived_from_provenance is TraceProvenance.PROVIDER_SUMMARIZED
    assert edit.raw_tokens_available is False
    exported = inspector.export()
    entries = {entry["trace_id"]: entry for entry in exported["traces"]}  # type: ignore[index]
    assert entries["prov-1"]["provenance"] == "provider_summarized"
    assert entries["prov-1"]["raw_tokens"] == "unavailable"
    assert entries["prov-1"]["raw_tokens_available"] is False
    exported_edit = entries[edit.trace_id]
    assert exported_edit["provenance"] == "human_edit"
    assert exported_edit["derived_from_provenance"] == "provider_summarized"
    assert exported_edit["raw_tokens"] == "unavailable"
    assert exported["provider_summarized_raw_tokens_available"] is False
    assert exported["export_sha256"]


def test_force_prefill_and_logit_inspection_disabled_with_concrete_reason() -> None:
    backend = ReferenceTransformer(
        ReferenceTransformerConfig(disabled_capabilities=("assistant_prefix_continuation",))
    )
    report = CapabilityProbeSuite().run(backend)
    gate = force_prefill_gate(report)
    assert gate.supported is False
    assert "assistant_prefix_continuation" in gate.reason
    assert "disabled" in gate.reason
    with pytest.raises(UnsupportedOperationError):
        gate.require()
    logit_gate = logit_inspection_gate(report)
    assert logit_gate.supported is True
    inspector = TraceInspector(capability_report=report)
    trace = inspector.record(provenance=TraceProvenance.PROMPTED_RATIONALE, text="x")
    view = inspector.inspect(trace.trace_id)
    assert view.force_prefill.supported is False
    assert "assistant_prefix_continuation" in view.force_prefill.reason
    assert view.logit_inspection.supported is True

    no_report_gate = force_prefill_gate(None)
    assert no_report_gate.supported is False
    assert "no capability probe report" in no_report_gate.reason

    raw_disabled = ReferenceTransformer(
        ReferenceTransformerConfig(disabled_capabilities=("raw_logits",))
    )
    raw_report = CapabilityProbeSuite().run(raw_disabled)
    assert logit_inspection_gate(raw_report).supported is False
    assert "raw_logits" in logit_inspection_gate(raw_report).reason
