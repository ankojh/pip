"""Local loopback OpenAI-compatible VLM adapter (Ollama, LM Studio, local mlx_vlm server).

Unlike :mod:`pip_core.models.backends.openai_compatible`, which is strictly opt-in
for remote hosts and requires an explicit ``allow_remote=True`` + API key env var,
this adapter targets a *local loopback* inference server on the same Mac
(``127.0.0.1``, ``localhost``, or ``::1``). Desktop pixels never leave the machine.

Honest capability reporting still applies:
* ``preflight()`` checks that the local server is reachable and serves the configured
  model; missing servers or models raise a typed error instead of faking output.
* Capabilities not exposed by the local server (logprobs, grammar masks, KV stats,
  activation hooks) remain explicitly ``False`` with ``not_exposed``.
* Native reasoning text returned by Ollama thinking models (e.g. Gemma 4 ``reasoning``)
  is recorded verbatim when present and never fabricated when absent.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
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
    UnsupportedBackendError,
)
from pip_core.schemas import AbsentField, AbsentReason, StrictModel

LOCAL_VLM_BACKEND_ID = "local_openai_vlm"
LOCAL_VLM_BACKEND_REVISION = "live-local-vlm-r1"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

# Preferred local vision models in priority order when auto-detecting from Ollama.
_PREFERRED_VISION_PREFIXES = (
    "gemma4:12b",
    "gemma4:26b",
    "gemma4",
    "qwen2.5vl",
    "qwen2.5-vl",
    "qwen3-vl",
    "qwen3.5",
    "llava",
    "llama3.2-vision",
    "minicpm-v",
    "moondream",
    "pixtral",
    "internvl",
)


def _is_loopback_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    return parsed.scheme in {"http", "https"} and (parsed.hostname or "") in _LOOPBACK_HOSTS


def discover_local_ollama_models(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    *,
    timeout_s: float = 2.0,
) -> list[str]:
    """Query a local loopback server (Ollama / OpenAI-compatible) for installed models."""

    if not _is_loopback_url(base_url):
        return []
    parsed = urllib.parse.urlsplit(base_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    models: list[str] = []
    for url, kind in (
        (f"{origin}/api/tags", "ollama"),
        (f"{base_url.rstrip('/')}/models", "openai"),
    ):
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                doc: Any = json.loads(resp.read())
        except Exception:
            continue
        if kind == "ollama" and isinstance(doc, dict) and isinstance(doc.get("models"), list):
            for entry in doc["models"]:
                if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                    models.append(entry["name"])
            if models:
                return models
        if kind == "openai" and isinstance(doc, dict) and isinstance(doc.get("data"), list):
            for entry in doc["data"]:
                if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                    models.append(entry["id"])
            if models:
                return models
    return models


def select_preferred_vision_model(models: list[str]) -> str | None:
    """Pick the best locally installed vision-capable model from ``models``."""

    if not models:
        return None
    lowered = [(m, m.lower()) for m in models]
    for prefix in _PREFERRED_VISION_PREFIXES:
        for original, low in lowered:
            if low.startswith(prefix) or prefix in low:
                return original
    return models[0]


class LocalVLMEndpointConfig(StrictModel):
    """Configuration for a loopback-only local OpenAI-compatible VLM server."""

    provider_label: str = Field(default="ollama-local", min_length=1, max_length=64)
    base_url: str = Field(default=DEFAULT_OLLAMA_BASE_URL, min_length=8, max_length=2_048)
    model_id: str = Field(default="gemma4:12b-mlx", min_length=1, max_length=200)
    timeout_ms: int = Field(default=120_000, ge=1_000, le=600_000)
    declared_vision_long_edge: int = Field(default=1_280, ge=64, le=8_192)
    declared_max_output_tokens: int = Field(default=2_048, ge=1, le=16_384)
    send_images: bool = True

    @model_validator(mode="after")
    def _loopback_only(self) -> LocalVLMEndpointConfig:
        if not _is_loopback_url(self.base_url):
            raise ValueError(
                "LocalVLMEndpointConfig only permits loopback URLs "
                "(127.0.0.1, localhost, ::1); use OpenAICompatibleRemoteAdapter "
                "with allow_remote=True for non-local hosts"
            )
        return self


def _split_system_user_prompt(prompt_text: str) -> tuple[str | None, str]:
    """Split Pip's rendered ``### system / ### user / ### assistant`` prompt."""

    sys_marker = "### system\n"
    user_marker = "\n\n### user\n"
    asst_marker = "\n\n### assistant"
    if prompt_text.startswith(sys_marker) and user_marker in prompt_text:
        after_sys = prompt_text[len(sys_marker) :]
        sys_part, rest = after_sys.split(user_marker, 1)
        user_part = rest.split(asst_marker, 1)[0] if asst_marker in rest else rest
        return sys_part.strip(), user_part.strip()
    return None, prompt_text


class LocalOpenAIVLMAdapter(ModelAdapter):
    """Local loopback OpenAI-compatible VLM adapter (Ollama / LM Studio / local server)."""

    def __init__(
        self,
        config: LocalVLMEndpointConfig | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
        check_server_on_preflight: bool = True,
    ) -> None:
        self._config = config if config is not None else LocalVLMEndpointConfig()
        self._clock = clock
        self._check_server_on_preflight = check_server_on_preflight
        self._identity = ModelIdentity(
            adapter_id=f"local:{self._config.provider_label}:{self._config.model_id}",
            backend_id=LOCAL_VLM_BACKEND_ID,
            backend_kind=BackendKind.MLX_VLM
            if "mlx" in self._config.model_id.lower()
            else BackendKind.OPENAI_COMPATIBLE_REMOTE,
            backend_revision=LOCAL_VLM_BACKEND_REVISION,
            checkpoint_id=self._config.model_id,
            checkpoint_revision="local",
            tokenizer_revision="local",
            processor_revision="local",
            chat_template_revision="local",
            dtype=RuntimeDtype.BF16,
            quantization="4bit" if "4" in self._config.model_id else "local",
        )

    @property
    def config(self) -> LocalVLMEndpointConfig:
        return self._config

    @property
    def identity(self) -> ModelIdentity:
        return self._identity

    def capabilities_claim(self) -> ModelCapabilities:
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
            "image_token_estimate": AbsentReason.NOT_EXPOSED,
        }
        vision = Resolution(
            width_px=self._config.declared_vision_long_edge,
            height_px=self._config.declared_vision_long_edge,
        )
        estimate: ImageTokenEstimate | AbsentField[ImageTokenEstimate] = AbsentField[
            ImageTokenEstimate
        ](absent_reason=AbsentReason.NOT_EXPOSED, type_hint="ImageTokenEstimate")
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
        """Verify the local loopback inference server is running and serves the model."""

        if self._check_server_on_preflight:
            available = discover_local_ollama_models(self._config.base_url, timeout_s=3.0)
            if not available:
                raise UnsupportedBackendError(
                    backend_id=LOCAL_VLM_BACKEND_ID,
                    backend_kind=self._identity.backend_kind.value,
                    platform="darwin-local-vlm",
                    missing_modules=(),
                    guidance=(
                        f"Local VLM server at {self._config.base_url} is not reachable "
                        "or has no models installed. Start Ollama (`ollama serve`) and "
                        f"ensure `{self._config.model_id}` is available."
                    ),
                )
            if self._config.model_id not in available:
                raise UnsupportedBackendError(
                    backend_id=LOCAL_VLM_BACKEND_ID,
                    backend_kind=self._identity.backend_kind.value,
                    platform="darwin-local-vlm",
                    missing_modules=(),
                    guidance=(
                        f"Model `{self._config.model_id}` was not found on "
                        f"{self._config.base_url}. Available models: {', '.join(available)}."
                    ),
                )
        return AdapterHealth(
            adapter_id=self._identity.adapter_id,
            backend_kind=self._identity.backend_kind,
            platform="darwin-local-vlm",
            device="apple-silicon-local",
            weights_present=True,
            modules_available={"local_openai_vlm": True},
            loaded=True,
            detail=f"local loopback VLM {self._config.model_id} at {self._config.base_url}",
        )

    def build_request_payload(self, request: AdapterRequest) -> dict[str, object]:
        """Build the OpenAI-compatible chat completions request body."""

        system_text, user_text = _split_system_user_prompt(request.prompt_text)
        messages: list[dict[str, object]] = []
        if system_text:
            messages.append({"role": "system", "content": system_text})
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
        if self._config.send_images and request.images:
            img0 = request.images[0]
            user_text = (
                f"{user_text}\n\n"
                f"Coordinate note: the screenshot image is {img0.width_px}x{img0.height_px} "
                f"pixels. Output x in [0, {img0.width_px}] and y in [0, {img0.height_px}] in exact "
                'pixel coordinates (not normalized 0-1000), with "space": "model_px".'
            )
        content.append({"type": "text", "text": user_text})
        messages.append({"role": "user", "content": content})
        # Thinking-capable local VLMs (e.g. Gemma 4) consume completion tokens during
        # internal reasoning before emitting JSON; keep enough headroom so the JSON
        # action is not truncated mid-response.
        effective_max_tokens = max(request.max_output_tokens, 2_048)
        payload: dict[str, object] = {
            "model": self._config.model_id,
            "messages": messages,
            "max_tokens": effective_max_tokens,
            "temperature": request.sampling.temperature,
            "top_p": request.sampling.top_p,
            "stream": False,
        }
        if request.sampling.seed is not None:
            payload["seed"] = request.sampling.seed
        return payload

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        """POST to the local loopback VLM server and return measured timings + text."""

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
                    absent_reason=claim.reason_for(flag) or AbsentReason.NOT_EXPOSED,
                    detail="the local OpenAI endpoint does not expose this operation",
                )

        payload = self.build_request_payload(request)
        body = json.dumps(payload, separators=(",", ":")).encode()
        http_request = urllib.request.Request(
            self._config.base_url.rstrip("/") + "/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer local",
            },
            method="POST",
        )
        timeout_s = max(request.timeout_ms, self._config.timeout_ms) / 1_000.0
        started = self._clock()
        try:
            with urllib.request.urlopen(http_request, timeout=timeout_s) as response:
                raw = response.read()
        except TimeoutError as exc:
            raise InferenceTimeoutError(
                timeout_ms=int(timeout_s * 1_000),
                elapsed_ms=(self._clock() - started) * 1_000.0,
                stage="local_vlm_request",
                attempts=1,
                adapter_id=self._identity.adapter_id,
            ) from exc
        except urllib.error.URLError as exc:
            raise BackendInferenceError(
                adapter_id=self._identity.adapter_id,
                stage="local_vlm_request",
                detail=str(exc.reason),
            ) from exc
        elapsed_ms = max(0.0, (self._clock() - started) * 1_000.0)
        try:
            document: Any = json.loads(raw)
            choice = document["choices"][0]
            message = choice["message"]
            text = (message.get("content") or "").strip()
            reasoning_raw = message.get("reasoning") or message.get("reasoning_content")
            reasoning_text = (
                reasoning_raw.strip()
                if isinstance(reasoning_raw, str) and reasoning_raw.strip()
                else None
            )
            finish_value = str(choice.get("finish_reason", "stop"))
            usage = document.get("usage", {})
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise BackendInferenceError(
                adapter_id=self._identity.adapter_id,
                stage="local_vlm_response",
                detail=f"malformed local server response: {exc}",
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
            thinking_text=reasoning_text
            if reasoning_text is not None
            else AbsentField[str](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="str"
            ),
            thinking_token_count=AbsentField[int](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int"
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


def resolve_local_vlm_config(
    *,
    model_id: str | None = None,
    base_url: str | None = None,
) -> tuple[LocalVLMEndpointConfig, list[str]]:
    """Resolve the local loopback VLM config and list of available models."""

    resolved_url = base_url or os.environ.get("PIP_VLM_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
    available = discover_local_ollama_models(resolved_url)
    requested = model_id or os.environ.get("PIP_VLM_MODEL")
    chosen = requested or select_preferred_vision_model(available) or "gemma4:12b-mlx"
    return (
        LocalVLMEndpointConfig(base_url=resolved_url, model_id=chosen),
        available,
    )


__all__ = [
    "DEFAULT_OLLAMA_BASE_URL",
    "LOCAL_VLM_BACKEND_ID",
    "LOCAL_VLM_BACKEND_REVISION",
    "LocalOpenAIVLMAdapter",
    "LocalVLMEndpointConfig",
    "discover_local_ollama_models",
    "resolve_local_vlm_config",
    "select_preferred_vision_model",
]
