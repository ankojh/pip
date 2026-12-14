"""Apple-silicon MLX-VLM adapter (real implementation, lazily imported).

This adapter targets a local open-weight vision-language checkpoint served by
``mlx_vlm`` on an Apple silicon Mac. It is written to run on that host and is
**unverified on linux-x64**, where the runtime and weights are absent; on such a
host :meth:`MLXVLMBackend.preflight` raises a typed
:class:`~pip_core.models.errors.UnsupportedBackendError` (wrong platform/runtime)
or :class:`~pip_core.models.errors.MissingWeightsError` (weights absent).

Hard rules encoded here:

* the runtime is imported lazily, only after a successful preflight;
* ``local_files_only`` is mandatory, so no tokenizer/model file is ever fetched;
* a missing checkpoint is a structured error, never a download or a remote fallback;
* capability claims stay conservative: M1 exposes vision + direct typed output,
  and does not claim logprobs, grammar, prefix continuation, KV controls,
  native thinking or activation hooks.
"""

from __future__ import annotations

import importlib
import io
import math
import time
from collections.abc import Callable
from typing import Any, Literal

from PIL import Image
from pydantic import Field

from pip_core.models.backends.environment import (
    PlatformProbe,
    detect_platform,
    probe_weights,
)
from pip_core.models.capabilities import CapabilityFlag, ModelCapabilities
from pip_core.models.contracts import (
    AdapterHealth,
    AdapterRequest,
    AdapterResponse,
    BackendKind,
    FinishReason,
    ImagePayload,
    ImageTokenEstimate,
    ModelAdapter,
    ModelIdentity,
    ReasoningMode,
    Resolution,
    RuntimeDtype,
    TimingSource,
    TokenLogprob,
)
from pip_core.models.errors import (
    AdapterRequestError,
    BackendInferenceError,
    CapabilityUnavailableError,
    MissingWeightsError,
    UnsupportedBackendError,
)
from pip_core.models.memory_budget import (
    KVCacheFootprint,
    MemoryBudgetEnvelope,
    MemoryBudgetRequest,
    TemporaryFootprint,
    VisionActivationFootprint,
    WeightFootprint,
    default_48gb_envelope,
)
from pip_core.schemas import AbsentField, AbsentReason, StrictModel

MLX_BACKEND_ID = "mlx_vlm"
MLX_BACKEND_REVISION = "m1.2-mlx-adapter-r1"

_DEFAULT_CHECKPOINT = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"


class MLXVLMConfig(StrictModel):
    """Configuration for one local MLX-VLM checkpoint."""

    adapter_id: str = Field(default="mlx-vlm:qwen2.5-vl-3b", min_length=1, max_length=128)
    checkpoint_id: str = Field(default=_DEFAULT_CHECKPOINT, min_length=1, max_length=200)
    checkpoint_revision: str = Field(default="main", min_length=1, max_length=128)
    tokenizer_revision: str = Field(default="main", min_length=1, max_length=128)
    processor_revision: str = Field(default="main", min_length=1, max_length=128)
    chat_template_revision: str = Field(default="qwen2.5-vl", min_length=1, max_length=128)
    weights_path: str | None = Field(default=None, max_length=4_096)
    dtype: RuntimeDtype = RuntimeDtype.BF16
    quantization_bits: int | None = Field(default=4, ge=2, le=32)
    vision_max_long_edge: int = Field(default=1_568, ge=64, le=8_192)
    context_tokens: int = Field(default=8_192, ge=512, le=262_144)
    parameter_count: int = Field(default=3_750_000_000, ge=1, le=10**13)
    layers: int = Field(default=36, ge=1, le=512)
    kv_heads: int = Field(default=2, ge=1, le=256)
    head_dim: int = Field(default=128, ge=8, le=1_024)
    hidden_size: int = Field(default=2_048, ge=64, le=65_536)
    concurrency: int = Field(default=1, ge=1, le=8)
    local_files_only: Literal[True] = True
    max_output_tokens: int = Field(default=512, ge=1, le=4_096)

    def memory_request(
        self, envelope: MemoryBudgetEnvelope | None = None
    ) -> MemoryBudgetRequest:
        """48 GB profile budget for this exact configuration."""

        patch = 14
        patches = math.ceil(self.vision_max_long_edge / patch)
        image_tokens = math.ceil(patches / 2) ** 2
        return MemoryBudgetRequest(
            envelope=envelope if envelope is not None else default_48gb_envelope(),
            weights=WeightFootprint(
                parameter_count=self.parameter_count,
                dtype=self.dtype,
                quantization_bits=self.quantization_bits,
            ),
            kv_cache=KVCacheFootprint(
                layers=self.layers,
                kv_heads=self.kv_heads,
                head_dim=self.head_dim,
                context_tokens=self.context_tokens,
                dtype=self.dtype,
                concurrency=self.concurrency,
            ),
            vision=VisionActivationFootprint(
                image_tokens=image_tokens,
                hidden_size=self.hidden_size,
                dtype=self.dtype,
            ),
            temporaries=TemporaryFootprint(),
        )


class MLXVLMBackend(ModelAdapter):
    """Local MLX-VLM adapter with lazy loading and typed refusals."""

    def __init__(
        self,
        config: MLXVLMConfig | None = None,
        *,
        environment: PlatformProbe | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._config = config if config is not None else MLXVLMConfig()
        self._environment = (
            environment
            if environment is not None
            else detect_platform(("mlx_vlm", "mlx"))
        )
        self._clock = clock
        self._module: Any | None = None
        self._model: Any | None = None
        self._processor: Any | None = None
        self._identity = ModelIdentity(
            adapter_id=self._config.adapter_id,
            backend_id=MLX_BACKEND_ID,
            backend_kind=BackendKind.MLX_VLM,
            backend_revision=MLX_BACKEND_REVISION,
            checkpoint_id=self._config.checkpoint_id,
            checkpoint_revision=self._config.checkpoint_revision,
            tokenizer_revision=self._config.tokenizer_revision,
            processor_revision=self._config.processor_revision,
            chat_template_revision=self._config.chat_template_revision,
            dtype=self._config.dtype,
            quantization=AbsentField[str](
                absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
            ),
        )

    @property
    def identity(self) -> ModelIdentity:
        """Exact MLX-VLM checkpoint identity."""

        return self._identity

    @property
    def config(self) -> MLXVLMConfig:
        """Effective configuration."""

        return self._config

    @property
    def environment(self) -> PlatformProbe:
        """Observed (or injected) platform facts."""

        return self._environment

    def capabilities_claim(self) -> ModelCapabilities:
        """Conservative M1 claims; every false flag carries a reason."""

        long_edge = self._config.vision_max_long_edge
        patch = 14
        patches = math.ceil(long_edge / patch)
        tokens = math.ceil(patches / 2) ** 2
        reasons = {
            CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR.value: (
                AbsentReason.UNSUPPORTED_CAPABILITY
            ),
            CapabilityFlag.EXPOSED_LOGPROBS.value: AbsentReason.NOT_EXPOSED,
            CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION.value: (
                AbsentReason.UNSUPPORTED_CAPABILITY
            ),
            CapabilityFlag.DETERMINISTIC_REPEAT.value: (
                AbsentReason.UNSUPPORTED_CAPABILITY
            ),
            CapabilityFlag.KV_CACHE_CONTROLS.value: (
                AbsentReason.UNSUPPORTED_CAPABILITY
            ),
            CapabilityFlag.EXPOSED_THINKING_TOKENS.value: AbsentReason.NOT_EXPOSED,
            CapabilityFlag.ACTIVATION_LAYER_HOOKS.value: (
                AbsentReason.UNSUPPORTED_CAPABILITY
            ),
        }
        return ModelCapabilities(
            identity=self._identity,
            supports_vision=True,
            vision_max_resolution=Resolution(width_px=long_edge, height_px=long_edge),
            image_token_estimate=ImageTokenEstimate(
                tokens=tokens,
                method="processor_formula",
                resolution=Resolution(width_px=long_edge, height_px=long_edge),
                notes=AbsentField[str](
                    absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
                ),
            ),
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
        """Verify Apple silicon, the runtime and local weights; never fetch anything."""

        environment = self._environment
        missing_modules = [
            name
            for name in ("mlx_vlm", "mlx")
            if not environment.module_available(name)
        ]
        if not environment.is_apple_silicon:
            raise UnsupportedBackendError(
                backend_id=MLX_BACKEND_ID,
                backend_kind=BackendKind.MLX_VLM.value,
                platform=environment.platform_label,
                missing_modules=missing_modules,
                guidance=(
                    "The MLX-VLM backend requires macOS 14+ on Apple silicon. On "
                    "other hosts use the reference CPU adapter for synthetic tests; "
                    "Pip never silently falls back to a cloud provider."
                ),
            )
        if missing_modules:
            raise UnsupportedBackendError(
                backend_id=MLX_BACKEND_ID,
                backend_kind=BackendKind.MLX_VLM.value,
                platform=environment.platform_label,
                missing_modules=missing_modules,
                guidance="Install the MLX-VLM runtime in the local environment.",
            )
        weights = probe_weights(self._config.checkpoint_id, self._config.weights_path)
        if not weights.present:
            raise MissingWeightsError(
                checkpoint_id=self._config.checkpoint_id,
                searched_paths=weights.searched_paths,
                expected_files=weights.missing_files,
            )
        return AdapterHealth(
            adapter_id=self._identity.adapter_id,
            backend_kind=BackendKind.MLX_VLM,
            platform=environment.platform_label,
            device="mlx",
            weights_present=True,
            modules_available=dict(environment.modules),
            loaded=self._model is not None,
            detail=weights.weights_path or "",
        )

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        """Generate one reply with MLX-VLM; unsupported operations are refused."""

        self.preflight()
        self._enforce_capabilities(request)
        module = self._ensure_loaded()
        for payload in request.images:
            if max(payload.width_px, payload.height_px) > self._config.vision_max_long_edge:
                raise AdapterRequestError(
                    adapter_id=self._identity.adapter_id,
                    detail=(
                        f"image {payload.width_px}x{payload.height_px} exceeds the "
                        f"declared vision limit {self._config.vision_max_long_edge}"
                    ),
                    field_name="images",
                )
        images = [self._decode(image_payload, request) for image_payload in request.images]
        started = self._clock()
        try:
            output = module.generate(
                self._model,
                self._processor,
                request.prompt_text,
                image=images[0] if len(images) == 1 else images,
                max_tokens=request.max_output_tokens,
                temperature=request.sampling.temperature,
                verbose=False,
            )
        except Exception as exc:
            raise BackendInferenceError(
                adapter_id=self._identity.adapter_id,
                stage="generate",
                detail=f"{type(exc).__name__}: {exc}",
            ) from exc
        elapsed_ms = max(0.0, (self._clock() - started) * 1_000.0)
        text = output if isinstance(output, str) else str(getattr(output, "text", output))
        return AdapterResponse(
            request_id=request.request_id,
            raw_text=text,
            finish_reason=FinishReason.STOP if text else FinishReason.ERROR,
            prompt_token_count=AbsentField[int](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int"
            ),
            output_token_count=AbsentField[int](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int"
            ),
            image_token_count=AbsentField[int](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int"
            ),
            thinking_text=AbsentField[str](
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

    def close(self) -> None:
        """Drop references so the runtime can release unified memory."""

        self._model = None
        self._processor = None

    def _enforce_capabilities(self, request: AdapterRequest) -> None:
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
                    or AbsentReason.UNSUPPORTED_CAPABILITY,
                    detail="the M1 MLX-VLM adapter does not expose this operation",
                )
        if request.reasoning_mode is ReasoningMode.NATIVE_THINKING:
            raise CapabilityUnavailableError(
                adapter_id=self._identity.adapter_id,
                capability=CapabilityFlag.EXPOSED_THINKING_TOKENS.value,
                absent_reason=AbsentReason.NOT_EXPOSED,
                detail="the M1 MLX-VLM adapter requests direct typed output only",
            )

    def _ensure_loaded(self) -> Any:
        if self._model is not None and self._processor is not None:
            return self._module
        weights_path = self._config.weights_path
        if weights_path is None:  # pragma: no cover - preflight already refused
            raise MissingWeightsError(
                checkpoint_id=self._config.checkpoint_id,
                searched_paths=(),
                expected_files=("config.json",),
            )
        try:
            module = importlib.import_module("mlx_vlm")
            model, processor = module.load(weights_path)
        except Exception as exc:
            raise BackendInferenceError(
                adapter_id=self._identity.adapter_id,
                stage="load",
                detail=f"{type(exc).__name__}: {exc}",
            ) from exc
        self._module = module
        self._model = model
        self._processor = processor
        return module

    def _decode(self, payload: ImagePayload, request: AdapterRequest) -> Image.Image:
        try:
            with Image.open(io.BytesIO(payload.data)) as decoded:
                decoded.load()
                return decoded.convert("RGB")
        except OSError as exc:
            raise AdapterRequestError(
                adapter_id=self._identity.adapter_id,
                detail=f"image bytes are not decodable: {exc}",
                field_name="images",
            ) from exc


__all__ = [
    "MLX_BACKEND_ID",
    "MLX_BACKEND_REVISION",
    "MLXVLMBackend",
    "MLXVLMConfig",
]
