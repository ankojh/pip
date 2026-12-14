"""Empirical capability probing: honest flags, downgrades, restrictions, registry."""

from __future__ import annotations

import pytest
from model_support import (
    absent_text,
    capabilities_for,
    probe_report_for,
    reference_adapter,
    scripted_adapter,
)

from pip_core.models.backends.environment import PlatformProbe
from pip_core.models.backends.mlx_vlm import MLXVLMBackend, MLXVLMConfig
from pip_core.models.backends.reference import (
    ReferenceBackendConfig,
    ReferenceBehaviour,
    ReferenceClaims,
    ReferenceGroundingBackend,
)
from pip_core.models.backends.restricted import CapabilityRestrictedAdapter
from pip_core.models.capabilities import (
    CAPABILITY_FLAGS,
    CapabilityFlag,
    CapabilityProbeInput,
    CapabilityReportRegistry,
    ModelCapabilities,
    ProbeStatus,
    default_probe_image,
    default_probe_input,
    probe_adapter_capabilities,
)
from pip_core.models.contracts import (
    AdapterRequest,
    AdapterResponse,
    BackendKind,
    RuntimeDtype,
    TokenLogprob,
)
from pip_core.models.errors import (
    InferenceTimeoutError,
    MissingWeightsError,
    ModelAdapterError,
)
from pip_core.schemas import AbsentField, AbsentReason


def test_honest_reference_adapter_proves_every_claim_it_makes() -> None:
    adapter = reference_adapter()
    report = probe_adapter_capabilities(adapter, probed_at_ms=7)
    assert report.status is ProbeStatus.PROBED
    assert report.probed_at_ms == 7
    assert report.downgraded_flags == ()
    assert report.capabilities.supports_vision is True
    for flag in CAPABILITY_FLAGS:
        check = report.check(flag)
        if flag is CapabilityFlag.ACTIVATION_LAYER_HOOKS:
            assert check.proven is False
            assert check.absent_reason is AbsentReason.UNSUPPORTED_CAPABILITY
            assert report.capabilities.flag(flag) is False
        else:
            assert check.proven is True
            assert check.absent_reason is None
            assert report.capabilities.flag(flag) is True
    assert report.check("vision").proven is True
    assert report.capabilities.vision_max_resolution is not None
    assert report.capabilities.identity.registry_key == report.registry_key


def test_probe_input_defaults_are_deterministic() -> None:
    first = default_probe_input()
    second = default_probe_input()
    assert first.image_sha256 == second.image_sha256
    assert first.image_bytes == second.image_bytes
    _, width, height = default_probe_image()
    assert first.width_px == width and first.height_px == height


def test_lying_adapter_is_downgraded_with_explicit_reasons() -> None:
    config = ReferenceBackendConfig(
        claims=ReferenceClaims(
            structured_output_grammar=True,
            exposed_logprobs=True,
            assistant_prefix_continuation=True,
            deterministic_repeat=True,
            kv_cache_controls=True,
            exposed_thinking_tokens=True,
            activation_layer_hooks=True,
        ),
        behaviour=ReferenceBehaviour(
            emit_logprobs=False,
            enforce_grammar=False,
            continue_prefix=False,
            cache_prefixes=False,
            emit_thinking=False,
            deterministic=False,
        ),
        activation_layers=(),
    )
    adapter = reference_adapter(config)
    report = probe_adapter_capabilities(adapter)
    assert report.status is ProbeStatus.PROBED
    assert set(report.downgraded_flags) == set(CAPABILITY_FLAGS)
    expected_reasons = {
        CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR: AbsentReason.UNSUPPORTED_CAPABILITY,
        CapabilityFlag.EXPOSED_LOGPROBS: AbsentReason.NOT_EXPOSED,
        CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION: (
            AbsentReason.UNSUPPORTED_CAPABILITY
        ),
        CapabilityFlag.DETERMINISTIC_REPEAT: AbsentReason.UNSUPPORTED_CAPABILITY,
        CapabilityFlag.KV_CACHE_CONTROLS: AbsentReason.UNSUPPORTED_CAPABILITY,
        CapabilityFlag.EXPOSED_THINKING_TOKENS: AbsentReason.NOT_EXPOSED,
        CapabilityFlag.ACTIVATION_LAYER_HOOKS: AbsentReason.UNSUPPORTED_CAPABILITY,
    }
    for flag in CAPABILITY_FLAGS:
        check = report.check(flag)
        assert check.claimed is True
        assert check.proven is False
        assert check.absent_reason is expected_reasons[flag]
        assert report.capabilities.flag(flag) is False
        assert report.capabilities.unavailable_reasons[flag.value] is expected_reasons[flag]
    assert report.check("vision").proven is True


def test_true_activation_hook_claim_is_preserved_when_exposed() -> None:
    config = ReferenceBackendConfig(
        claims=ReferenceClaims(activation_layer_hooks=True),
        activation_layers=("blocks.0.attn", "blocks.1.mlp"),
    )
    report = probe_adapter_capabilities(reference_adapter(config))
    check = report.check(CapabilityFlag.ACTIVATION_LAYER_HOOKS)
    assert check.proven is True
    assert report.capabilities.flag(CapabilityFlag.ACTIVATION_LAYER_HOOKS) is True
    assert CapabilityFlag.ACTIVATION_LAYER_HOOKS.value not in (
        report.capabilities.unavailable_reasons
    )


def test_capability_restricted_adapter_keeps_reasons_and_proves_the_rest() -> None:
    inner = reference_adapter()
    restricted = CapabilityRestrictedAdapter(
        inner,
        enabled={
            CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR,
            CapabilityFlag.DETERMINISTIC_REPEAT,
            CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION,
        },
        reasons={
            CapabilityFlag.EXPOSED_LOGPROBS: AbsentReason.NOT_EXPOSED,
            CapabilityFlag.EXPOSED_THINKING_TOKENS: AbsentReason.REDACTED_BY_PROVIDER,
            CapabilityFlag.KV_CACHE_CONTROLS: AbsentReason.UNSUPPORTED_CAPABILITY,
            CapabilityFlag.ACTIVATION_LAYER_HOOKS: AbsentReason.UNSUPPORTED_CAPABILITY,
        },
    )
    report = probe_adapter_capabilities(restricted)
    assert report.status is ProbeStatus.PROBED
    assert report.adapter_id.endswith("::restricted")
    assert report.capabilities.flag(CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR) is True
    assert report.capabilities.flag(CapabilityFlag.DETERMINISTIC_REPEAT) is True
    assert report.capabilities.flag(CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION) is True
    assert report.capabilities.flag(CapabilityFlag.EXPOSED_LOGPROBS) is False
    assert (
        report.capabilities.unavailable_reasons[
            CapabilityFlag.EXPOSED_LOGPROBS.value
        ]
        is AbsentReason.NOT_EXPOSED
    )
    assert (
        report.capabilities.unavailable_reasons[
            CapabilityFlag.EXPOSED_THINKING_TOKENS.value
        ]
        is AbsentReason.REDACTED_BY_PROVIDER
    )
    assert (
        report.capabilities.unavailable_reasons[
            CapabilityFlag.KV_CACHE_CONTROLS.value
        ]
        is AbsentReason.UNSUPPORTED_CAPABILITY
    )
    assert restricted.identity.checkpoint_revision == inner.identity.checkpoint_revision


def test_unavailable_platform_produces_all_false_report_not_an_exception() -> None:
    adapter = MLXVLMBackend(
        MLXVLMConfig(weights_path="/definitely/missing"),
        environment=PlatformProbe(
            system="linux",
            machine="x86_64",
            modules={"mlx_vlm": False, "mlx": False},
        ),
    )
    report = probe_adapter_capabilities(adapter)
    assert report.status is ProbeStatus.UNAVAILABLE
    assert report.failure_code == "unsupported_backend"
    assert report.health is None
    assert report.capabilities.supports_vision is False
    assert report.check("vision").absent_reason is AbsentReason.UNSUPPORTED_CAPABILITY
    for flag in CAPABILITY_FLAGS:
        assert report.capabilities.flag(flag) is False
        assert report.check(flag).absent_reason is not None


def test_missing_weights_are_reported_as_missing_artifact() -> None:
    adapter = scripted_adapter(
        flags={flag: True for flag in CAPABILITY_FLAGS},
        preflight_error=MissingWeightsError(
            checkpoint_id="pip/absent",
            searched_paths=["/models/absent"],
            expected_files=["config.json"],
        ),
    )
    report = probe_adapter_capabilities(adapter)
    assert report.status is ProbeStatus.UNAVAILABLE
    assert report.failure_code == "missing_weights"
    for flag in CAPABILITY_FLAGS:
        check = report.check(flag)
        assert check.claimed is True
        assert check.proven is False
        assert check.absent_reason is AbsentReason.MISSING_ARTIFACT
    assert report.check("vision").absent_reason is AbsentReason.MISSING_ARTIFACT
    assert isinstance(report.capabilities.vision_max_resolution, AbsentField)
    assert report.capabilities.unavailable_reasons["vision_max_resolution"] is (
        AbsentReason.MISSING_ARTIFACT
    )


def test_probe_error_during_one_capability_only_downgrades_that_capability() -> None:
    class LogprobFails(ReferenceGroundingBackend):
        def generate(self, request: AdapterRequest) -> AdapterResponse:
            if request.want_logprobs:
                raise InferenceTimeoutError(
                    timeout_ms=1,
                    elapsed_ms=2,
                    stage="decode",
                    attempts=1,
                    adapter_id=self.identity.adapter_id,
                )
            return super().generate(request)

    adapter = LogprobFails()
    report = probe_adapter_capabilities(adapter)
    logprob_check = report.check(CapabilityFlag.EXPOSED_LOGPROBS)
    assert logprob_check.proven is False
    assert logprob_check.absent_reason is AbsentReason.UNSUPPORTED_CAPABILITY
    assert report.capabilities.flag(CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR) is True
    assert report.capabilities.flag(CapabilityFlag.DETERMINISTIC_REPEAT) is True


def test_registry_keys_reports_by_backend_checkpoint_and_dtype() -> None:
    registry = CapabilityReportRegistry()
    bf16 = reference_adapter()
    int4 = reference_adapter(
        ReferenceBackendConfig(dtype=RuntimeDtype.INT4, checkpoint_revision="2")
    )
    report_bf16 = probe_adapter_capabilities(bf16, probed_at_ms=1)
    report_int4 = probe_adapter_capabilities(int4, probed_at_ms=2)
    assert registry.register(report_bf16) is None
    assert registry.register(report_int4) is None
    assert len(registry) == 2
    assert registry.keys() == tuple(sorted([report_bf16.registry_key, report_int4.registry_key]))
    assert registry.require(report_bf16.registry_key) is report_bf16
    assert registry.get("unknown") is None
    with pytest.raises(KeyError):
        registry.require("unknown")
    assert {item.registry_key for item in registry.by_backend("reference_cpu")} == {
        report_bf16.registry_key,
        report_int4.registry_key,
    }
    replacement = probe_adapter_capabilities(bf16, probed_at_ms=3)
    assert registry.register(replacement) is report_bf16
    assert registry.get(report_bf16.registry_key) is not None


def test_injected_report_must_match_the_adapter_revision() -> None:
    adapter = reference_adapter()
    other = reference_adapter(
        ReferenceBackendConfig(checkpoint_revision="different")
    )
    report = probe_report_for(other)
    assert report.registry_key != adapter.identity.registry_key
    with pytest.raises(KeyError):
        CapabilityReportRegistry().require(adapter.identity.registry_key)


def test_capability_probe_input_requires_matching_hash() -> None:
    image_bytes, width, height = default_probe_image()
    with pytest.raises(ValueError, match="sha256"):
        CapabilityProbeInput(
            image_bytes=image_bytes,
            image_sha256="0" * 64,
            width_px=width,
            height_px=height,
        )


def test_scripted_adapter_capability_report_roundtrip() -> None:
    adapter = scripted_adapter()
    report = adapter.report()
    assert report.status is ProbeStatus.PROBED
    assert report.registry_key == adapter.identity.registry_key
    capabilities = capabilities_for(adapter.identity)
    assert isinstance(capabilities, ModelCapabilities)
    assert report.check("vision").proven is True
    assert all(report.check(flag).proven is False for flag in CAPABILITY_FLAGS)
    assert TokenLogprob(position=0, token="x", logprob=-1.0).logprob == -1.0
    assert absent_text(AbsentReason.NOT_EXPOSED).absent_reason is AbsentReason.NOT_EXPOSED


def test_backend_kind_is_reported_for_each_adapter() -> None:
    assert reference_adapter().identity.backend_kind is BackendKind.REFERENCE_CPU
    assert ModelAdapterError("base").code == "model_adapter_error"
