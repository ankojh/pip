"""Identity, cross-model disclosure, capability probes and honest open-weight status."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from pip_core.models.contracts import BackendKind, ModelIdentity, RuntimeDtype
from pip_core.schemas import AbsentField, AbsentReason
from pip_workbenches.session.identity import (
    CrossModelDisclosure,
    EvidenceClass,
)
from pip_workbenches.session.probes import (
    CORE_RESEARCH_CAPABILITIES,
    BlockedOperationReport,
    CapabilityProbeOutcome,
    CapabilityProbeReport,
    CapabilityProbeSuite,
    CapabilityStatus,
    OpenWeightLocalBackend,
    ResearchCapability,
    UnsupportedOperationError,
)
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)


def _everyday_identity() -> ModelIdentity:
    return ModelIdentity(
        adapter_id="everyday:vlm",
        backend_id="mlx_vlm_local",
        backend_kind=BackendKind.MLX_VLM,
        backend_revision="m1.2-mlx-v1",
        checkpoint_id="invented/local-vlm",
        checkpoint_revision="rev-1",
        tokenizer_revision="tok-1",
        processor_revision="proc-1",
        chat_template_revision="tpl-1",
        dtype=RuntimeDtype.BF16,
        quantization=AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
        ),
    )


def test_research_model_identity_pins_backend_and_evidence_class() -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig())
    identity = backend.identity
    assert identity.evidence_class is EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER
    assert identity.is_reference_transformer
    assert not identity.is_real_open_weight
    assert identity.backend_id == "reference_transformer_numpy"
    assert identity.checkpoint_hash == backend.base_weights_sha256
    assert identity.tokenizer_id == "pip-byte-tokenizer-v1"
    assert len(identity.chat_template_hash) == 64
    assert identity.dtype.value == "float64"
    assert identity.quantization is None
    assert identity.registry_key in identity.registry_key
    assert backend.clone().identity.matches_checkpoint(identity)


def test_cross_model_disclosure_names_both_models_and_denies_reveal() -> None:
    research = ReferenceTransformer(ReferenceTransformerConfig()).identity
    everyday = _everyday_identity()
    disclosure = CrossModelDisclosure.between(research, everyday)
    assert research.label in disclosure.statement
    assert "everyday:vlm" in disclosure.statement
    assert "invented/local-vlm" in disclosure.statement
    assert "does not reveal" in disclosure.statement
    assert disclosure.research_model in disclosure.statement
    assert disclosure.everyday_model in disclosure.statement
    assert disclosure.reveals_hidden_internals is False
    assert disclosure.cross_model_claim_allowed is False
    descriptor = disclosure.descriptor()
    assert descriptor["reveals_hidden_internals"] is False
    assert descriptor["everyday_model"] == disclosure.everyday_model

    no_everyday = CrossModelDisclosure.between(research, None)
    assert research.label in no_everyday.statement
    assert "everyday VLM" in no_everyday.statement
    assert "does not reveal" in no_everyday.statement

    with pytest.raises(ValidationError):
        CrossModelDisclosure(
            research_model="research A",
            everyday_model="everyday B",
            statement="research A is neat and everyday B is neat",
            research_identity=research,
        )


def test_reference_probe_suite_empirically_enables_all_core_capabilities() -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig())
    report = CapabilityProbeSuite().run(backend)
    assert report.identity == backend.identity
    assert report.evidence_class is EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER
    assert len(report.outcomes) == len(CORE_RESEARCH_CAPABILITIES)
    assert set(report.enabled_operations) == set(CORE_RESEARCH_CAPABILITIES)
    for capability in CORE_RESEARCH_CAPABILITIES:
        outcome = report.outcome(capability)
        assert outcome.status is CapabilityStatus.SUPPORTED
        assert outcome.reason
        assert report.is_enabled(capability)
        assert report.blocked_report(capability) is None
    assert report.require(ResearchCapability.BACKWARD_GRADIENT) is None
    assert report.outcome(ResearchCapability.RAW_LOGITS).metrics["finite"] is True
    gradient_metrics = report.outcome(ResearchCapability.BACKWARD_GRADIENT).metrics
    assert gradient_metrics["abs_error"] < 1e-4
    assert report.outcome(ResearchCapability.KV_FORK_EDIT).metrics[
        "baseline_digest_preserved"
    ] is True


def test_disabled_core_probe_blocks_dependent_operation_with_exact_reason() -> None:
    config = ReferenceTransformerConfig(disabled_capabilities=("activation_edit",))
    backend = ReferenceTransformer(config)
    report = CapabilityProbeSuite().run(backend)
    outcome = report.outcome(ResearchCapability.ACTIVATION_EDIT)
    assert outcome.status is CapabilityStatus.UNSUPPORTED
    assert "disabled_capabilities" in outcome.reason
    assert ResearchCapability.ACTIVATION_EDIT not in report.enabled_operations
    assert ResearchCapability.RAW_LOGITS in report.enabled_operations
    blocked = report.blocked_report(
        ResearchCapability.ACTIVATION_EDIT, operation="steer_activation"
    )
    assert isinstance(blocked, BlockedOperationReport)
    assert blocked.blocked is True
    assert blocked.operation == "steer_activation"
    assert "disabled_capabilities" in blocked.reason
    with pytest.raises(UnsupportedOperationError) as exc_info:
        report.require(
            ResearchCapability.ACTIVATION_EDIT, operation="steer_activation"
        )
    error = exc_info.value
    assert error.capability == "activation_edit"
    assert error.status == "unsupported"
    assert "disabled_capabilities" in error.reason
    assert error.to_dict()["error_code"] == "unsupported_research_operation"


def test_probe_report_validation_rejects_missing_or_inconsistent_capabilities() -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig())
    report = CapabilityProbeSuite().run(backend)
    outcomes = list(report.outcomes)
    missing_one = tuple(outcomes[:-1])
    with pytest.raises(ValidationError):
        CapabilityProbeReport(
            report_id=report.report_id,
            backend_id=report.backend_id,
            identity=report.identity,
            evidence_class=report.evidence_class,
            probed_at_ms=report.probed_at_ms,
            outcomes=missing_one,
            enabled_operations=report.enabled_operations,
        )
    failed_outcomes = list(outcomes)
    index = failed_outcomes.index(
        report.outcome(ResearchCapability.BACKWARD_GRADIENT)
    )
    failed_outcomes[index] = CapabilityProbeOutcome(
        capability=ResearchCapability.BACKWARD_GRADIENT,
        status=CapabilityStatus.FAILED,
        reason="synthetic probe failure for validation test",
    )
    enabled = tuple(
        outcome.capability
        for outcome in failed_outcomes
        if outcome.status is CapabilityStatus.SUPPORTED
    )
    failed_report = CapabilityProbeReport(
        report_id="probe-failed-test",
        backend_id=report.backend_id,
        identity=report.identity,
        evidence_class=report.evidence_class,
        probed_at_ms=report.probed_at_ms,
        outcomes=tuple(failed_outcomes),
        enabled_operations=enabled,
    )
    assert not failed_report.is_enabled(ResearchCapability.BACKWARD_GRADIENT)
    with pytest.raises(UnsupportedOperationError) as exc_info:
        failed_report.require(ResearchCapability.BACKWARD_GRADIENT)
    assert exc_info.value.status == "failed"
    assert "synthetic probe failure" in exc_info.value.reason
    with pytest.raises(ValidationError):
        CapabilityProbeReport(
            report_id="probe-wrong-enabled",
            backend_id=report.backend_id,
            identity=report.identity,
            evidence_class=report.evidence_class,
            probed_at_ms=report.probed_at_ms,
            outcomes=report.outcomes,
            enabled_operations=(ResearchCapability.RAW_LOGITS,),
        )


def test_open_weight_backend_is_honestly_unavailable_without_local_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PIP_RESEARCH_MODEL_PATH", raising=False)
    backend = OpenWeightLocalBackend()
    preflight = backend.preflight()
    assert preflight.available is False
    assert preflight.evidence_class is EvidenceClass.UNSUPPORTED
    assert preflight.weights_present is False
    assert preflight.device is None
    assert any("PIP_RESEARCH_MODEL_PATH" in item for item in preflight.missing_requirements)
    assert "PIP_RESEARCH_MODEL_PATH" in preflight.guidance
    assert "never downloads weights" in preflight.guidance
    assert backend.identity is None
    with pytest.raises(UnsupportedOperationError) as exc_info:
        backend.load_identity()
    assert exc_info.value.capability == "exact_token_ids"
    assert "PIP_RESEARCH_MODEL_PATH" in exc_info.value.reason

    report = CapabilityProbeSuite().run(backend)
    assert report.identity is None
    assert report.evidence_class is EvidenceClass.UNSUPPORTED
    assert report.unavailable_reason
    assert report.enabled_operations == ()
    for outcome in report.outcomes:
        assert outcome.status is CapabilityStatus.UNSUPPORTED
        assert "PIP_RESEARCH_MODEL_PATH" in outcome.reason


def test_open_weight_backend_reports_incomplete_configured_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("PIP_RESEARCH_MODEL_PATH", str(tmp_path / "missing-model"))
    backend = OpenWeightLocalBackend()
    preflight = backend.preflight()
    assert preflight.available is False
    assert preflight.model_path is not None
    assert preflight.weights_present is False
    assert any("incomplete" in item for item in preflight.missing_requirements)
    outcome = backend.probe_capability(ResearchCapability.RAW_LOGITS)
    assert outcome.status is CapabilityStatus.UNSUPPORTED
    assert "unavailable" in outcome.reason
