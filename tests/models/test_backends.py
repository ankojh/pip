"""Local backend refusals and the strictly opt-in remote adapter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from model_support import absent_text
from pydantic import ValidationError

from pip_core.models.backends.environment import PlatformProbe, detect_platform, probe_weights
from pip_core.models.backends.mlx_vlm import MLXVLMBackend, MLXVLMConfig
from pip_core.models.backends.openai_compatible import (
    OpenAICompatibleRemoteAdapter,
    RemoteProviderConfig,
)
from pip_core.models.backends.torch_mps import PyTorchMPSBackend, PyTorchMPSConfig
from pip_core.models.capabilities import CapabilityFlag, ProbeStatus, probe_adapter_capabilities
from pip_core.models.contracts import (
    AdapterRequest,
    BackendKind,
    GrammarConstraint,
    ImagePayload,
    ReasoningMode,
    SamplingConfig,
)
from pip_core.models.errors import (
    CapabilityUnavailableError,
    MissingWeightsError,
    RemoteOptInRequiredError,
    UnsupportedBackendError,
)
from pip_core.schemas import AbsentField, AbsentReason

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
PNG_SHA = hashlib.sha256(PNG_BYTES).hexdigest()


def apple_environment(
    *,
    modules: dict[str, bool],
    mps_available: bool = False,
) -> PlatformProbe:
    return PlatformProbe(
        system="darwin",
        machine="arm64",
        modules=modules,
        mps_available=mps_available,
        python_version="3.12.0",
    )


def valid_checkpoint(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"not-a-real-weight")
    return path


def adapter_request() -> AdapterRequest:
    return AdapterRequest(
        request_id="req-remote",
        run_id="run-remote",
        step_id="step-remote",
        observation_id="obs-remote",
        prompt_text="Click the button labelled Submit.",
        images=(
            ImagePayload(
                media_type="image/png",
                width_px=64,
                height_px=48,
                sha256=PNG_SHA,
                data=PNG_BYTES,
            ),
        ),
        reasoning_mode=ReasoningMode.DIRECT,
        sampling=SamplingConfig(),
        max_output_tokens=64,
    )


def test_mlx_refuses_on_linux_without_importing_the_runtime() -> None:
    adapter = MLXVLMBackend(MLXVLMConfig(weights_path=None))
    assert detect_platform(("mlx_vlm",)).machine in {"x86_64", "amd64", "arm64"}
    if adapter.environment.is_apple_silicon:
        pytest.skip("this host is Apple silicon; the linux refusal path does not apply")
    with pytest.raises(UnsupportedBackendError) as captured:
        adapter.preflight()
    error = captured.value
    assert error.backend_kind == BackendKind.MLX_VLM.value
    assert error.details["platform"] == adapter.environment.platform_label
    assert "never silently falls back" in error.guidance
    assert adapter._model is None  # type: ignore[attr-defined]


def test_mlx_config_refuses_remote_or_downloading_modes() -> None:
    with pytest.raises(ValidationError):
        MLXVLMConfig(local_files_only=False)


def test_mlx_missing_weights_is_typed_and_never_downloads(
    tmp_path: Path, no_network: None
) -> None:
    missing = tmp_path / "models" / "qwen"
    adapter = MLXVLMBackend(
        MLXVLMConfig(weights_path=str(missing)),
        environment=apple_environment(modules={"mlx_vlm": True, "mlx": True}),
    )
    with pytest.raises(MissingWeightsError) as captured:
        adapter.preflight()
    error = captured.value
    assert error.checkpoint_id == adapter.identity.checkpoint_id
    assert error.details["download_attempted"] is False
    assert str(missing) in error.searched_paths
    assert not missing.exists(), "preflight must not create the weights directory"


def test_mlx_valid_local_checkpoint_is_reported_without_loading(tmp_path: Path) -> None:
    checkpoint = valid_checkpoint(tmp_path / "checkpoint")
    adapter = MLXVLMBackend(
        MLXVLMConfig(weights_path=str(checkpoint)),
        environment=apple_environment(modules={"mlx_vlm": True, "mlx": True}),
    )
    health = adapter.preflight()
    assert health.weights_present is True
    assert health.loaded is False
    assert adapter.identity.backend_kind is BackendKind.MLX_VLM
    assert adapter.identity.chat_template_revision
    assert "model.safetensors" in probe_weights("x", checkpoint).weight_files


def test_checkpoint_with_tokenizer_json_is_accepted(tmp_path: Path) -> None:
    checkpoint = tmp_path / "tokenizer-json"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "tokenizer.json").write_text("{}", encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    assert probe_weights("pip/example", checkpoint).present is True


def test_mps_refuses_without_mps_device_or_weights(tmp_path: Path) -> None:
    no_device = PyTorchMPSBackend(
        PyTorchMPSConfig(weights_path=str(tmp_path / "missing")),
        environment=apple_environment(
            modules={"torch": True, "transformers": True}, mps_available=False
        ),
    )
    with pytest.raises(UnsupportedBackendError) as captured:
        no_device.preflight()
    assert "MPS device" in captured.value.guidance
    mps_ready = PyTorchMPSBackend(
        PyTorchMPSConfig(weights_path=str(tmp_path / "missing")),
        environment=apple_environment(
            modules={"torch": True, "transformers": True}, mps_available=True
        ),
    )
    with pytest.raises(MissingWeightsError):
        mps_ready.preflight()


def test_remote_adapter_is_disabled_by_default(no_network: None) -> None:
    adapter = OpenAICompatibleRemoteAdapter(RemoteProviderConfig())
    assert adapter.config.allow_remote is False
    with pytest.raises(RemoteOptInRequiredError) as captured:
        adapter.preflight()
    assert captured.value.details["allow_remote"] is False
    assert captured.value.details["provider_label"] == "custom-openai-compatible"
    with pytest.raises(RemoteOptInRequiredError):
        adapter.generate(adapter_request())


def test_remote_capabilities_mark_unexposed_internals() -> None:
    adapter = OpenAICompatibleRemoteAdapter(RemoteProviderConfig())
    claim = adapter.capabilities_claim()
    for flag in CapabilityFlag:
        assert claim.flag(flag) is False
        assert claim.unavailable_reasons[flag.value] in {
            AbsentReason.NOT_EXPOSED,
            AbsentReason.UNSUPPORTED_CAPABILITY,
        }
    assert isinstance(claim.vision_max_resolution, AbsentField)
    assert claim.unavailable_reasons["vision_max_resolution"] is AbsentReason.NOT_EXPOSED
    assert isinstance(claim.image_token_estimate, AbsentField)
    assert claim.unavailable_reasons["image_token_estimate"] is AbsentReason.NOT_EXPOSED


def test_remote_probe_returns_unavailable_report_without_network(no_network: None) -> None:
    adapter = OpenAICompatibleRemoteAdapter(RemoteProviderConfig())
    report = probe_adapter_capabilities(adapter)
    assert report.status is ProbeStatus.UNAVAILABLE
    assert report.failure_code == "remote_opt_in_required"
    assert report.check("vision").proven is False
    assert report.capabilities.supports_vision is False


def test_remote_config_refuses_stored_keys_and_plain_http() -> None:
    with pytest.raises(ValidationError, match="environment variable"):
        RemoteProviderConfig(api_key_env="sk-secret-value")
    with pytest.raises(ValidationError, match="loopback"):
        RemoteProviderConfig(base_url="http://example.com/v1")
    local = RemoteProviderConfig(base_url="http://localhost:8080/v1")
    assert local.base_url.startswith("http://localhost")


def test_remote_payload_is_the_exact_disclosed_body() -> None:
    adapter = OpenAICompatibleRemoteAdapter(
        RemoteProviderConfig(
            provider_label="local-dev",
            base_url="https://provider.example/v1",
            model_id="example-vlm",
            allow_remote=True,
            declared_vision_long_edge=1024,
        )
    )
    request = adapter_request()
    payload = adapter.build_request_payload(request)
    assert payload["model"] == "example-vlm"
    assert payload["max_tokens"] == 64
    messages = payload["messages"]
    assert isinstance(messages, list)
    content = messages[0]["content"]  # type: ignore[index]
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[-1] == {"type": "text", "text": request.prompt_text}
    assert "Authorization" not in json.dumps(payload)


def test_remote_opt_in_preflight_checks_the_environment_key() -> None:
    config = RemoteProviderConfig(allow_remote=True, api_key_env="PIP_TEST_REMOTE_KEY")
    without_key = OpenAICompatibleRemoteAdapter(config, environment={})
    with pytest.raises(UnsupportedBackendError) as missing_key:
        without_key.preflight()
    assert "PIP_TEST_REMOTE_KEY" in missing_key.value.guidance
    with_key = OpenAICompatibleRemoteAdapter(
        config, environment={"PIP_TEST_REMOTE_KEY": "token"}
    )
    health = with_key.preflight()
    assert health.backend_kind is BackendKind.OPENAI_COMPATIBLE_REMOTE
    assert health.weights_present is False
    assert health.detail is not None


def test_remote_generate_refuses_unsupported_operations_before_the_network(
    no_network: None,
) -> None:
    adapter = OpenAICompatibleRemoteAdapter(
        RemoteProviderConfig(allow_remote=True),
        environment={"PIP_REMOTE_API_KEY": "token"},
    )
    request = adapter_request()
    grammar_request = request.model_copy(
        update={
            "grammar": GrammarConstraint(
                name="probe",
                schema_text=(
                    '{"type":"object","required":["action"],'
                    '"properties":{"action":{"type":"string"}}}'
                ),
            )
        }
    )
    with pytest.raises(CapabilityUnavailableError) as captured:
        adapter.generate(grammar_request)
    assert captured.value.capability == "structured_output_grammar"
    assert captured.value.absent_reason is AbsentReason.NOT_EXPOSED


def test_probe_weights_reports_missing_configuration() -> None:
    probe = probe_weights("pip/example", None)
    assert probe.present is False
    assert probe.download_attempted is False
    assert probe.missing_detail == "no weights_path configured"
    assert absent_text().absent_reason is AbsentReason.NOT_APPLICABLE
