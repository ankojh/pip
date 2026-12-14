"""Opt-in OpenAI-compatible remote adapter (disabled by default).

PLAN §01/§10 allow remote/custom endpoints only as an explicit, disclosed opt-in.
This adapter is therefore inert until ``allow_remote=True``: preflight raises
:class:`~pip_core.models.errors.RemoteOptInRequiredError`, no network client is
constructed, and no API key is read. When enabled it sends exactly the disclosed
payload (prompt text plus, if configured, the encoded images) and reports only the
internals the provider actually returns.

Everything the provider does not expose — logits/logprobs, grammar application,
assistant-prefix continuation, KV cache, thinking tokens, activation hooks and
vision/token limits — is reported as ``False`` with ``not_exposed`` (or
``unsupported_capability``), never as zero or as a local substitute.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import Field, model_validator

from pip_core.models.capabilities import CapabilityFlag, ModelCapabilities
from pip_core.models.contracts import (
    AdapterHealth,
    AdapterRequest,
    AdapterResponse,
    BackendKind,
    FinishReason,
    ImageTokenEstimate,
    ModelAdapter,
    ModelIdentity,
    Resolution,
    RuntimeDtype,
    TimingSource,
    TokenLogprob,
)
from pip_core.models.errors import (
    BackendInferenceError,
    CapabilityUnavailableError,
    InferenceTimeoutError,
    RemoteOptInRequiredError,
    UnsupportedBackendError,
)
from pip_core.schemas import AbsentField, AbsentReason, StrictModel

REMOTE_BACKEND_ID = "openai_compatible_remote"
REMOTE_BACKEND_REVISION = "m1.2-remote-adapter-r1"
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_KEY_ENV_PATTERN = "PIP_REMOTE_API_KEY"


class RemoteProviderConfig(StrictModel):
    """Opt-in remote provider configuration. Secrets are referenced, never stored."""

    provider_label: str = Field(default="custom-openai-compatible", min_length=1, max_length=64)
    base_url: str = Field(default="https://example.invalid/v1", min_length=8, max_length=2_048)
    model_id: str = Field(default="remote-vlm", min_length=1, max_length=200)
    model_revision: str = Field(default="not_exposed", min_length=1, max_length=128)
    api_key_env: str = Field(default=_KEY_ENV_PATTERN, min_length=1, max_length=128)
    allow_remote: bool = False
    send_images: bool = True
    timeout_ms: int = Field(default=60_000, ge=1, le=600_000)
    declared_vision_long_edge: int | None = Field(default=None, ge=64, le=20_000)
    declared_max_output_tokens: int = Field(default=1_024, ge=1, le=16_384)

    @model_validator(mode="after")
    def _endpoint_and_secret_are_safe(self) -> RemoteProviderConfig:
        if not (self.base_url.startswith("https://") or self.base_url.startswith("http://")):
            raise ValueError("base_url must use https:// (or http:// only for localhost)")
        if self.base_url.startswith("http://"):
            host = urllib.parse.urlsplit(self.base_url).hostname or ""
            if host not in _LOCAL_HOSTS:
                raise ValueError(
                    "plain http is only allowed for a loopback development endpoint"
                )
        if self.api_key_env.startswith("sk-"):
            raise ValueError(
                "api_key_env must name an environment variable; never store a key"
            )
        if not self.api_key_env.replace("_", "").isalnum():
            raise ValueError("api_key_env must be a plain environment variable name")
        return self


class OpenAICompatibleRemoteAdapter(ModelAdapter):
    """Strictly opt-in remote adapter with honest capability reporting."""

    def __init__(
        self,
        config: RemoteProviderConfig | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        self._config = config if config is not None else RemoteProviderConfig()
        self._clock = clock
        self._environment = dict(os.environ if environment is None else environment)
        self._identity = ModelIdentity(
            adapter_id=f"remote:{self._config.provider_label}",
            backend_id=REMOTE_BACKEND_ID,
            backend_kind=BackendKind.OPENAI_COMPATIBLE_REMOTE,
            backend_revision=REMOTE_BACKEND_REVISION,
            checkpoint_id=self._config.model_id,
            checkpoint_revision=self._config.model_revision,
            tokenizer_revision="not_exposed",
            processor_revision="not_exposed",
            chat_template_revision="not_exposed",
            dtype=RuntimeDtype.FP16,
            quantization=AbsentField[str](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="str"
            ),
        )

    @property
    def identity(self) -> ModelIdentity:
        """Remote model identity; provider internals are explicitly not exposed."""

        return self._identity

    @property
    def config(self) -> RemoteProviderConfig:
        """Effective provider configuration."""

        return self._config

    def capabilities_claim(self) -> ModelCapabilities:
        """Conservative claim: only vision is used; every internal is not exposed."""

        reasons: dict[str, AbsentReason] = {
            CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR.value: AbsentReason.NOT_EXPOSED,
            CapabilityFlag.EXPOSED_LOGPROBS.value: AbsentReason.NOT_EXPOSED,
            CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION.value: (
                AbsentReason.UNSUPPORTED_CAPABILITY
            ),
            CapabilityFlag.DETERMINISTIC_REPEAT.value: AbsentReason.NOT_EXPOSED,
            CapabilityFlag.KV_CACHE_CONTROLS.value: AbsentReason.NOT_EXPOSED,
            CapabilityFlag.EXPOSED_THINKING_TOKENS.value: AbsentReason.NOT_EXPOSED,
            CapabilityFlag.ACTIVATION_LAYER_HOOKS.value: (
                AbsentReason.UNSUPPORTED_CAPABILITY
            ),
        }
        declared = self._config.declared_vision_long_edge
        vision: Resolution | AbsentField[Resolution]
        if declared is None:
            vision = AbsentField[Resolution](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="Resolution"
            )
            reasons["vision_max_resolution"] = AbsentReason.NOT_EXPOSED
        else:
            vision = Resolution(width_px=declared, height_px=declared)
        estimate: ImageTokenEstimate | AbsentField[ImageTokenEstimate] = AbsentField[
            ImageTokenEstimate
        ](absent_reason=AbsentReason.NOT_EXPOSED, type_hint="ImageTokenEstimate")
        reasons["image_token_estimate"] = AbsentReason.NOT_EXPOSED
        return ModelCapabilities(
            identity=self._identity,
            supports_vision=self._config.send_images,
            vision_max_resolution=vision,
            image_token_estimate=estimate,
            structured_output_grammar=False,
            exposed_logprobs=False,
            assistant_prefix_continuation=False,
            deterministic_repeat=False,
            kv_cache_controls=False,
            exposed_thinking_tokens=False,
            activation_layer_hooks=False,
            unavailable_reasons=reasons,
        )

    def preflight(self) -> AdapterHealth:
        """Refuse unless the user explicitly opted in; never touch the network here."""

        if not self._config.allow_remote:
            raise RemoteOptInRequiredError(
                provider_label=self._config.provider_label,
                guidance=(
                    "Remote inference is off by default. Review the exact payload "
                    "disclosure, then set allow_remote=True for this provider."
                ),
            )
        if self._config.api_key_env not in self._environment:
            raise UnsupportedBackendError(
                backend_id=REMOTE_BACKEND_ID,
                backend_kind=BackendKind.OPENAI_COMPATIBLE_REMOTE.value,
                platform="remote",
                missing_modules=(),
                guidance=(
                    f"Set the {self._config.api_key_env} environment variable (or "
                    "the OS Keychain entry) before enabling the remote provider."
                ),
            )
        return AdapterHealth(
            adapter_id=self._identity.adapter_id,
            backend_kind=BackendKind.OPENAI_COMPATIBLE_REMOTE,
            platform="remote",
            device=AbsentField[str](
                absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
            ),
            weights_present=False,
            modules_available={},
            loaded=True,
            detail=f"remote provider {self._config.provider_label}; no local weights",
        )

    def build_request_payload(self, request: AdapterRequest) -> dict[str, object]:
        """The exact JSON body sent to the provider (also used for disclosure)."""

        content: list[dict[str, object]] = []
        if self._config.send_images:
            for image in request.images:
                encoded = base64.b64encode(image.data).decode("ascii")
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{image.media_type};base64,{encoded}"
                        },
                    }
                )
        content.append({"type": "text", "text": request.prompt_text})
        payload: dict[str, object] = {
            "model": self._config.model_id,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": request.max_output_tokens,
            "temperature": request.sampling.temperature,
            "top_p": request.sampling.top_p,
            "stream": False,
        }
        if request.sampling.seed is not None:
            payload["seed"] = request.sampling.seed
        return payload

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        """POST the opt-in payload and parse only provider-exposed fields."""

        self.preflight()
        claim = self.capabilities_claim()
        requested: tuple[tuple[bool, CapabilityFlag], ...] = (
            (request.grammar is not None, CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR),
            (request.want_logprobs, CapabilityFlag.EXPOSED_LOGPROBS),
            (
                request.assistant_prefix is not None,
                CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION,
            ),
            (request.want_thinking, CapabilityFlag.EXPOSED_THINKING_TOKENS),
        )
        for wanted, flag in requested:
            if wanted:
                raise CapabilityUnavailableError(
                    adapter_id=self._identity.adapter_id,
                    capability=flag.value,
                    absent_reason=claim.reason_for(flag)
                    or AbsentReason.NOT_EXPOSED,
                    detail="the provider does not expose this operation to Pip",
                )
        payload = self.build_request_payload(request)
        body = json.dumps(payload, separators=(",", ":")).encode()
        api_key = self._environment[self._config.api_key_env]
        http_request = urllib.request.Request(
            self._config.base_url.rstrip("/") + "/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        started = self._clock()
        try:
            with urllib.request.urlopen(
                http_request, timeout=request.timeout_ms / 1_000.0
            ) as response:
                raw = response.read()
        except TimeoutError as exc:
            raise InferenceTimeoutError(
                timeout_ms=request.timeout_ms,
                elapsed_ms=(self._clock() - started) * 1_000.0,
                stage="remote_request",
                attempts=1,
                adapter_id=self._identity.adapter_id,
            ) from exc
        except urllib.error.URLError as exc:
            raise BackendInferenceError(
                adapter_id=self._identity.adapter_id,
                stage="remote_request",
                detail=str(exc.reason),
            ) from exc
        elapsed_ms = max(0.0, (self._clock() - started) * 1_000.0)
        try:
            document: Any = json.loads(raw)
            choice = document["choices"][0]
            text = choice["message"]["content"] or ""
            finish_value = str(choice.get("finish_reason", "stop"))
            usage = document.get("usage", {})
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise BackendInferenceError(
                adapter_id=self._identity.adapter_id,
                stage="remote_response",
                detail=f"malformed provider response: {exc}",
            ) from exc
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        completion_tokens = (
            usage.get("completion_tokens") if isinstance(usage, dict) else None
        )
        finish = {
            "stop": FinishReason.STOP,
            "length": FinishReason.LENGTH,
        }.get(finish_value, FinishReason.STOP if text else FinishReason.ERROR)
        return AdapterResponse(
            request_id=request.request_id,
            raw_text=text,
            finish_reason=finish,
            prompt_token_count=prompt_tokens
            if isinstance(prompt_tokens, int)
            else AbsentField[int](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int"
            ),
            output_token_count=completion_tokens
            if isinstance(completion_tokens, int)
            else AbsentField[int](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int"
            ),
            image_token_count=AbsentField[int](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int"
            ),
            thinking_text=AbsentField[str](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="str"
            ),
            thinking_token_count=AbsentField[int](
                absent_reason=AbsentReason.REDACTED_BY_PROVIDER, type_hint="int"
            ),
            logprobs=AbsentField[tuple[TokenLogprob, ...]](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="logprobs"
            ),
            grammar_applied=False,
            prefix_continuation_applied=False,
            cache_hit=AbsentField[bool](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="bool"
            ),
            adapter_ms=elapsed_ms,
            prefill_ttft_ms=AbsentField[float](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
            ),
            decode_ms=AbsentField[float](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
            ),
            peak_memory_bytes=AbsentField[int](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int"
            ),
            timing_source=TimingSource.MEASURED_WALL_CLOCK,
        )


__all__ = [
    "REMOTE_BACKEND_ID",
    "REMOTE_BACKEND_REVISION",
    "OpenAICompatibleRemoteAdapter",
    "RemoteProviderConfig",
]
