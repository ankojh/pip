"""Apple-silicon PyTorch MPS adapter (real skeleton, lazily imported).

The MPS path exists so a user can run a local open-weight VLM through PyTorch
instead of MLX when that stack suits their hardware. Like the MLX adapter it:

* probes macOS/arm64, ``torch`` with an available MPS backend, and local weights
  before importing anything heavy;
* requires ``local_files_only`` and never downloads;
* refuses unsupported operations with typed errors instead of degrading quietly;
* reports only what it can actually expose (M1 returns text, not logits).

It is **unverified on linux-x64**, where neither torch-MPS nor weights exist.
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

MPS_BACKEND_ID = "pytorch_mps"
MPS_BACKEND_REVISION = "m1.2-mps-adapter-r1"


class PyTorchMPSConfig(StrictModel):
    """Configuration for one local PyTorch-MPS checkpoint."""

    adapter_id: str = Field(default="mps:qwen2.5-vl-3b", min_length=1, max_length=128)
    checkpoint_id: str = Field(
        default="Qwen/Qwen2.5-VL-3B-Instruct", min_length=1, max_length=200
    )
    checkpoint_revision: str = Field(default="main", min_length=1, max_length=128)
    tokenizer_revision: str = Field(default="main", min_length=1, max_length=128)
    processor_revision: str = Field(default="main", min_length=1, max_length=128)
    chat_template_revision: str = Field(default="qwen2.5-vl", min_length=1, max_length=128)
    weights_path: str | None = Field(default=None, max_length=4_096)
    dtype: RuntimeDtype = RuntimeDtype.FP16
    quantization_bits: int | None = Field(default=None, ge=2, le=32)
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
        """48 GB profile budget for this MPS configuration."""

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


class PyTorchMPSBackend(ModelAdapter):
    """Local PyTorch-MPS adapter with lazy loading and typed refusals."""

    def __init__(
        self,
        config: PyTorchMPSConfig | None = None,
        *,
        environment: PlatformProbe | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._config = config if config is not None else PyTorchMPSConfig()
        self._environment = (
            environment
            if environment is not None
            else detect_platform(("torch", "transformers"))
        )
        self._clock = clock
        self._model: Any | None = None
        self._processor: Any | None = None
        self._identity = ModelIdentity(
            adapter_id=self._config.adapter_id,
            backend_id=MPS_BACKEND_ID,
            backend_kind=BackendKind.PYTORCH_MPS,
            backend_revision=MPS_BACKEND_REVISION,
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
        """Exact PyTorch-MPS checkpoint identity."""

        return self._identity

    @property
    def config(self) -> PyTorchMPSConfig:
        """Effective configuration."""

        return self._config

    def capabilities_claim(self) -> ModelCapabilities:
        """Conservative M1 claims; text-only output with explicit gaps."""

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
        """Verify Apple silicon, torch-MPS, transformers and local weights."""

        environment = self._environment
        missing_modules = [
            name
            for name in ("torch", "transformers")
            if not environment.module_available(name)
        ]
        if not environment.is_apple_silicon:
            raise UnsupportedBackendError(
                backend_id=MPS_BACKEND_ID,
                backend_kind=BackendKind.PYTORCH_MPS.value,
                platform=environment.platform_label,
                missing_modules=missing_modules,
                guidance=(
                    "The PyTorch-MPS backend requires macOS 14+ on Apple silicon. "
                    "Pip never silently substitutes a remote provider."
                ),
            )
        if missing_modules:
            raise UnsupportedBackendError(
                backend_id=MPS_BACKEND_ID,
                backend_kind=BackendKind.PYTORCH_MPS.value,
                platform=environment.platform_label,
                missing_modules=missing_modules,
                guidance="Install torch with MPS and transformers locally.",
            )
        if not environment.mps_available:
            raise UnsupportedBackendError(
                backend_id=MPS_BACKEND_ID,
                backend_kind=BackendKind.PYTORCH_MPS.value,
                platform=environment.platform_label,
                missing_modules=(),
                guidance="torch reports no available MPS device on this host.",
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
            backend_kind=BackendKind.PYTORCH_MPS,
            platform=environment.platform_label,
            device="mps",
            weights_present=True,
            modules_available=dict(environment.modules),
            loaded=self._model is not None,
            detail=weights.weights_path or "",
        )

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        """Generate one reply with transformers on MPS."""

        self.preflight()
        self._enforce_capabilities(request)
        model, processor = self._ensure_loaded()
        images = [self._decode(payload, request) for payload in request.images]
        started = self._clock()
        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": request.prompt_text},
                    ],
                }
            ]
            prompt = processor.apply_chat_template(
                messages, add_generation_prompt=True
            )
            inputs = processor(
                text=[prompt], images=images, return_tensors="pt", padding=True
            )
            inputs = {name: value.to("mps") for name, value in inputs.items()}
            generated = model.generate(
                **inputs,
                max_new_tokens=request.max_output_tokens,
                do_sample=request.sampling.temperature > 0.0,
                temperature=max(request.sampling.temperature, 1e-5),
            )
            decoded = processor.batch_decode(
                generated[:, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
            text = decoded[0] if decoded else ""
        except Exception as exc:
            raise BackendInferenceError(
                adapter_id=self._identity.adapter_id,
                stage="generate",
                detail=f"{type(exc).__name__}: {exc}",
            ) from exc
        elapsed_ms = max(0.0, (self._clock() - started) * 1_000.0)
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
        """Drop references so MPS can release memory."""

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
                    detail="the M1 PyTorch-MPS adapter does not expose this operation",
                )
        if request.reasoning_mode is ReasoningMode.NATIVE_THINKING:
            raise CapabilityUnavailableError(
                adapter_id=self._identity.adapter_id,
                capability=CapabilityFlag.EXPOSED_THINKING_TOKENS.value,
                absent_reason=AbsentReason.NOT_EXPOSED,
                detail="the M1 PyTorch-MPS adapter requests direct typed output only",
            )

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor
        weights_path = self._config.weights_path
        if weights_path is None:  # pragma: no cover - preflight already refused
            raise MissingWeightsError(
                checkpoint_id=self._config.checkpoint_id,
                searched_paths=(),
                expected_files=("config.json",),
            )
        try:
            transformers = importlib.import_module("transformers")
            processor = transformers.AutoProcessor.from_pretrained(
                weights_path, local_files_only=True
            )
            model = transformers.AutoModelForVision2Seq.from_pretrained(
                weights_path,
                local_files_only=True,
                torch_dtype="auto",
                device_map="mps",
            )
        except Exception as exc:
            raise BackendInferenceError(
                adapter_id=self._identity.adapter_id,
                stage="load",
                detail=f"{type(exc).__name__}: {exc}",
            ) from exc
        self._model = model
        self._processor = processor
        return model, processor

    def _decode(self, payload: ImagePayload, request: AdapterRequest) -> Image.Image:
        if max(payload.width_px, payload.height_px) > self._config.vision_max_long_edge:
            raise AdapterRequestError(
                adapter_id=self._identity.adapter_id,
                detail=(
                    f"image {payload.width_px}x{payload.height_px} exceeds the "
                    f"declared vision limit {self._config.vision_max_long_edge}"
                ),
                field_name="images",
            )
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
    "MPS_BACKEND_ID",
    "MPS_BACKEND_REVISION",
    "PyTorchMPSBackend",
    "PyTorchMPSConfig",
]
