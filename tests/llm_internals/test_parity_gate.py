"""Reference parity and no-op gate tests (M7·1)."""

from __future__ import annotations

import json

import pytest

from pip_workbenches.llm_internals import (
    PANEL_ORDER,
    REQUIRED_GATE_CAPABILITIES,
    InternalsPanel,
    ParityGateError,
    ReferenceParityGate,
    build_isolated_local_comparison,
    parity_tolerances,
)
from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.probes import (
    CapabilityProbeSuite,
    OpenWeightLocalBackend,
    ResearchCapability,
)
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)


def test_reference_parity_gate_passes_every_required_check_and_panel() -> None:
    backend = ReferenceTransformer()
    report = ReferenceParityGate.evaluate(backend)
    assert report.enabled is True
    assert report.disabled_reason is None
    assert report.identity is not None
    assert report.identity.checkpoint_hash == backend.base_weights_sha256
    assert report.evidence_class.value == "deterministic_reference_transformer"
    assert report.required_capabilities == REQUIRED_GATE_CAPABILITIES
    assert [panel.panel for panel in report.panels] == list(PANEL_ORDER)
    assert all(panel.available for panel in report.panels)
    assert all("passed" in panel.reason for panel in report.panels)

    assert report.cached_vs_uncached_parity is not None
    assert report.cached_vs_uncached_parity.passed is True
    assert report.cached_vs_uncached_parity.logits_max_abs_error <= (
        report.cached_vs_uncached_parity.tolerance.max_abs_error
    )
    assert report.greedy_prediction_match is not None
    assert report.greedy_prediction_match.passed is True
    assert (
        report.greedy_prediction_match.cached_generated
        == report.greedy_prediction_match.uncached_generated
    )
    assert report.noop_hook_identity is not None
    assert report.noop_hook_identity.passed is True
    tolerance = report.noop_hook_identity.tolerance
    assert report.noop_hook_identity.max_abs_delta <= tolerance.max_abs_error
    assert all(site.passed for site in report.noop_hook_identity.sites)
    assert report.noop_hook_identity.sites
    assert report.noop_intervention_parity is not None
    assert report.noop_intervention_parity.passed is True

    for capability in REQUIRED_GATE_CAPABILITIES:
        outcome = report.probe_report.outcome(capability) if report.probe_report else None
        assert outcome is not None
        assert outcome.status.value == "supported"

    for panel in InternalsPanel:
        report.require_panel(panel)
        assert report.is_available(panel) is True
    report.require_enabled()

    descriptor = report.descriptor()
    encoded = json.dumps(descriptor, sort_keys=True)
    assert "ndarray" not in encoded
    assert descriptor["enabled"] is True
    assert len(descriptor["panels"]) == len(PANEL_ORDER)

    tolerances = parity_tolerances()
    assert set(tolerances) == set(ResearchDtype)
    assert tolerances[ResearchDtype.FLOAT64].max_abs_error <= tolerances[
        ResearchDtype.FLOAT32
    ].max_abs_error


def test_disabled_capability_checkpoint_cleanly_disables_every_panel() -> None:
    backend = ReferenceTransformer(
        ReferenceTransformerConfig(disabled_capabilities=("backward_gradient",))
    )
    report = ReferenceParityGate.evaluate(backend)
    assert report.enabled is False
    assert report.disabled_reason is not None
    assert "backward_gradient" in report.disabled_reason
    assert all(not panel.available for panel in report.panels)
    gradients_panel = report.panel(InternalsPanel.GRADIENTS)
    assert not gradients_panel.available
    assert "backward_gradient" in gradients_panel.reason
    assert gradients_panel.missing_capabilities == (ResearchCapability.BACKWARD_GRADIENT,)
    assert report.cached_vs_uncached_parity is not None
    assert report.cached_vs_uncached_parity.passed is False
    assert report.greedy_prediction_match is not None
    assert report.greedy_prediction_match.passed is False
    assert report.noop_hook_identity is not None
    assert report.noop_hook_identity.passed is False
    with pytest.raises(ParityGateError) as exc_info:
        report.require_panel(InternalsPanel.GRADIENTS)
    assert exc_info.value.panel is InternalsPanel.GRADIENTS
    with pytest.raises(ParityGateError):
        report.require_enabled()

    # Fresh session capability report through M5·3 also yields a disabled gate.
    report2 = ReferenceParityGate.evaluate_probe_report(report.probe_report)
    assert report2.enabled is False
    assert all(not panel.available for panel in report2.panels)


def test_remote_closed_api_disables_local_panels_and_optional_local_comparison() -> None:
    closed = ReferenceParityGate.evaluate_closed_or_remote(
        "vendor/closed-vlm", reason="API exposes only text completions"
    )
    assert closed.enabled is False
    assert closed.identity is None
    assert closed.evidence_class.value == "unsupported"
    assert all(not panel.available for panel in closed.panels)
    assert all("remote/closed API" in panel.reason for panel in closed.panels)
    assert "vendor/closed-vlm" in (closed.disabled_reason or "")
    assert "text completions" in (closed.disabled_reason or "")
    assert closed.cached_vs_uncached_parity is None
    with pytest.raises(ParityGateError):
        closed.require_enabled()
    with pytest.raises(ParityGateError) as exc_info:
        closed.require_panel(InternalsPanel.TOKENIZER_EMBEDDING)
    assert "remote/closed API" in exc_info.value.reason

    comparison = build_isolated_local_comparison("vendor/closed-vlm")
    assert comparison.closed_model_label == "vendor/closed-vlm"
    assert comparison.local_reference_report.enabled is True
    assert all(not p.available for p in comparison.closed_model_report.panels)
    assert comparison.reveals_closed_model_internals is False
    assert comparison.misleading_cross_model_claims_allowed is False
    disclosure = comparison.cross_model_disclosure
    assert disclosure.reveals_hidden_internals is False
    assert disclosure.cross_model_claim_allowed is False
    assert "does not reveal" in disclosure.statement
    assert "vendor/closed-vlm" in disclosure.statement
    assert comparison.cross_model_disclosure.research_model in disclosure.statement
    assert comparison.cross_model_disclosure.everyday_model in disclosure.statement
    assert comparison.statement == disclosure.statement
    assert comparison.local_reference_report.cross_model_disclosure is not None
    assert comparison.descriptor()["statement"] == disclosure.statement


def test_unavailable_open_weight_probe_report_disables_all_panels() -> None:
    report = CapabilityProbeSuite().run(OpenWeightLocalBackend())
    gate = ReferenceParityGate.evaluate_probe_report(report)
    assert gate.enabled is False
    assert gate.identity is None
    assert all(not panel.available for panel in gate.panels)
    assert gate.disabled_reason
    assert any(
        "unavailable" in panel.reason.lower() or "PIP_RESEARCH_MODEL_PATH" in panel.reason
        for panel in gate.panels
    )
    outcome = gate.capability_outcomes
    assert all(outcome_item.status.value == "unsupported" for outcome_item in outcome)
    assert json.dumps(gate.descriptor(), sort_keys=True)
