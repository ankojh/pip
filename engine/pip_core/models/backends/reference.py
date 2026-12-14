"""A deterministic local CPU vision-grounding reference backend.

This adapter is a *real, documented pixel baseline* used to run every M1·2
contract, probe, preprocessing/retina path, error path and grounding benchmark on
a Linux host with no Apple Silicon MLX/MPS runtime and no downloaded VLM weights.
It decodes the exact image handed to it, finds the dominant accent-coloured
control and emits a typed action document with its centre in image pixels.

It is **not** a language model: it has no transformer, no chat template and no
pretrained weights. Capability claims reflect that honestly — logprobs are its own
candidate-region distribution, token counts use its documented whitespace
tokenizer, and peak memory is ``not_exposed`` rather than invented. Evidence from
this adapter must be labelled ``reference_cpu``, never as real-VLM accuracy.

Behaviour is configurable so tests can exercise dishonest claims: a claim may be
enabled while the corresponding behaviour is off, and the empirical prober must
then downgrade it to ``False`` with an explicit reason.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Callable

from pydantic import Field

from pip_core.models.backends.pixels import (
    AccentProfile,
    PixelRegion,
    accent_mask,
    connected_regions,
    decode_rgb,
)
from pip_core.models.capabilities import CAPABILITY_FLAGS, CapabilityFlag, ModelCapabilities
from pip_core.models.contracts import (
    AdapterHealth,
    AdapterRequest,
    AdapterResponse,
    BackendKind,
    FinishReason,
    ImageTokenEstimate,
    KVCacheStats,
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
)
from pip_core.models.grammar import ACTION_SCHEMA, validate_json_instance
from pip_core.schemas import AbsentField, AbsentReason, AbsentString, StrictModel

REFERENCE_BACKEND_ID = "reference_cpu"
REFERENCE_BACKEND_REVISION = "m1.2-reference-r1"


class ReferenceClaims(StrictModel):
    """What the reference backend advertises (proven or disproven by probing)."""

    structured_output_grammar: bool = True
    exposed_logprobs: bool = True
    assistant_prefix_continuation: bool = True
    deterministic_repeat: bool = True
    kv_cache_controls: bool = True
    exposed_thinking_tokens: bool = True
    activation_layer_hooks: bool = False


class ReferenceBehaviour(StrictModel):
    """What the reference implementation actually does for each claimed operation.

    Separating behaviour from claims lets tests describe an adapter that
    *advertises* more than it delivers; the empirical probe must downgrade the
    claim instead of trusting it. In production both default to the honest value.
    """

    emit_logprobs: bool = True
    enforce_grammar: bool = True
    continue_prefix: bool = True
    cache_prefixes: bool = True
    emit_thinking: bool = True
    deterministic: bool = True


class ReferenceBackendConfig(StrictModel):
    """Configuration for the deterministic CPU baseline."""

    adapter_id: str = Field(default="reference:pixel-baseline", min_length=1, max_length=128)
    checkpoint_id: str = Field(
        default="pip/reference-pixel-baseline", min_length=1, max_length=200
    )
    checkpoint_revision: str = Field(default="1", min_length=1, max_length=128)
    tokenizer_revision: str = Field(default="whitespace-1", min_length=1, max_length=128)
    processor_revision: str = Field(default="pillow-rgb-1", min_length=1, max_length=128)
    chat_template_revision: str = Field(default="direct-v1", min_length=1, max_length=128)
    dtype: RuntimeDtype = RuntimeDtype.FP32
    claims: ReferenceClaims = Field(default_factory=ReferenceClaims)
    behaviour: ReferenceBehaviour = Field(default_factory=ReferenceBehaviour)
    accent_profile: AccentProfile = Field(default_factory=AccentProfile)
    activation_layers: tuple[str, ...] = Field(default=(), max_length=256)
    vision_max_long_edge: int = Field(default=1_568, ge=64, le=8_192)
    max_cached_prefixes: int = Field(default=64, ge=1, le=4_096)


class ReferenceGroundingBackend(ModelAdapter):
    """Deterministic pixel-grounding adapter (reference_cpu)."""

    def __init__(
        self,
        config: ReferenceBackendConfig | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._config = config if config is not None else ReferenceBackendConfig()
        self._clock = clock
        self._call_count = 0
        self._cache: dict[str, int] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._identity = ModelIdentity(
            adapter_id=self._config.adapter_id,
            backend_id=REFERENCE_BACKEND_ID,
            backend_kind=BackendKind.REFERENCE_CPU,
            backend_revision=REFERENCE_BACKEND_REVISION,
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
        """Exact reference-backend identity."""

        return self._identity

    @property
    def config(self) -> ReferenceBackendConfig:
        """Effective configuration."""

        return self._config

    def capabilities_claim(self) -> ModelCapabilities:
        """Honest claim for the pixel baseline, including its non-neural limits."""

        reasons: dict[str, AbsentReason] = {}
        values: dict[str, bool] = {}
        for flag in CAPABILITY_FLAGS:
            claimed = bool(getattr(self._config.claims, flag.value))
            values[flag.value] = claimed
            if not claimed:
                reasons[flag.value] = (
                    AbsentReason.NOT_EXPOSED
                    if flag is CapabilityFlag.EXPOSED_THINKING_TOKENS
                    else AbsentReason.UNSUPPORTED_CAPABILITY
                )
        long_edge = self._config.vision_max_long_edge
        patch = 14
        patches = math.ceil(long_edge / patch)
        declared_tokens = math.ceil(patches / 2) ** 2
        return ModelCapabilities(
            identity=self._identity,
            supports_vision=True,
            vision_max_resolution=Resolution(width_px=long_edge, height_px=long_edge),
            image_token_estimate=ImageTokenEstimate(
                tokens=declared_tokens,
                method="declared",
                resolution=Resolution(width_px=long_edge, height_px=long_edge),
                notes=AbsentField[str](
                    absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
                ),
            ),
            **values,
            unavailable_reasons=reasons,
        )

    def preflight(self) -> AdapterHealth:
        """Always ready: the reference backend needs no weights and no device."""

        return AdapterHealth(
            adapter_id=self._identity.adapter_id,
            backend_kind=BackendKind.REFERENCE_CPU,
            platform=sys.platform,
            device="cpu",
            weights_present=True,
            modules_available={},
            loaded=True,
            detail=(
                "deterministic CPU pixel baseline; no external weights, no network, "
                "not a neural VLM"
            ),
        )

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        """Ground the dominant accent control in the first image."""

        self.preflight()
        if not request.images:
            raise AdapterRequestError(
                adapter_id=self._identity.adapter_id,
                detail="the reference backend requires one image",
                field_name="images",
            )
        payload = request.images[0]
        if max(payload.width_px, payload.height_px) > self._config.vision_max_long_edge:
            raise AdapterRequestError(
                adapter_id=self._identity.adapter_id,
                detail=(
                    f"image {payload.width_px}x{payload.height_px} exceeds the "
                    f"declared vision limit {self._config.vision_max_long_edge}"
                ),
                field_name="images",
            )
        self._enforce_capabilities(request)
        started = self._clock()
        cache_hit: bool | AbsentField[bool]
        cache_key = request.cache_key
        use_cache = (
            cache_key is not None
            and self._config.claims.kv_cache_controls
            and self._config.behaviour.cache_prefixes
        )
        if use_cache:
            assert cache_key is not None
            cache_hit = cache_key in self._cache
            if cache_hit:
                self._cache_hits += 1
            else:
                if len(self._cache) >= self._config.max_cached_prefixes:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[cache_key] = len(request.prompt_text)
                self._cache_misses += 1
        else:
            cache_hit = AbsentField[bool](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="bool"
            )
        pixels = decode_rgb(payload.data, adapter_id=self._identity.adapter_id)
        if pixels.shape[:2] != (payload.height_px, payload.width_px):
            raise AdapterRequestError(
                adapter_id=self._identity.adapter_id,
                detail=(
                    f"decoded image is {pixels.shape[1]}x{pixels.shape[0]} but the "
                    f"payload declares {payload.width_px}x{payload.height_px}"
                ),
                field_name="images",
            )
        analyzed = self._clock()
        regions = tuple(
            region
            for region in connected_regions(accent_mask(pixels, self._config.accent_profile))
            if region.area >= self._config.accent_profile.min_area_px
        )[: self._config.accent_profile.max_regions]
        document, chosen_probability = self._ground(
            regions, width_px=payload.width_px, height_px=payload.height_px
        )
        document_text = json.dumps(document, sort_keys=True, separators=(",", ":"))
        grammar_applied = (
            request.grammar is not None and self._config.behaviour.enforce_grammar
        )
        if grammar_applied:
            assert request.grammar is not None
            schema = json.loads(request.grammar.schema_text)
            problems = validate_json_instance(document, schema)
            if problems:
                raise BackendInferenceError(
                    adapter_id=self._identity.adapter_id,
                    stage="grammar",
                    detail="; ".join(problems),
                )
        output_schema_problems = validate_json_instance(document, ACTION_SCHEMA)
        if output_schema_problems:  # pragma: no cover - internal invariant
            raise BackendInferenceError(
                adapter_id=self._identity.adapter_id,
                stage="output",
                detail="; ".join(output_schema_problems),
            )
        reasoning_text = (
            (
                f"dominant accent region area={regions[0].area}"
                if regions
                else "no accent region detected"
            )
            if self._config.behaviour.emit_thinking
            else None
        )
        action_text = document_text
        prefix_applied = (
            request.assistant_prefix is not None
            and self._config.behaviour.continue_prefix
        )
        if prefix_applied:
            assert request.assistant_prefix is not None
            action_text = (
                document_text
                if document_text.startswith(request.assistant_prefix)
                else request.assistant_prefix + document_text
            )
        thinking_text: AbsentString
        thinking_tokens: int | AbsentField[int]
        if (
            request.want_thinking
            and request.reasoning_mode is ReasoningMode.NATIVE_THINKING
            and reasoning_text is not None
        ):
            thinking_text = reasoning_text
            thinking_tokens = self._whitespace_tokens(reasoning_text)
        else:
            thinking_text = AbsentField[str](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="str"
            )
            thinking_tokens = AbsentField[int](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int"
            )
        if request.reasoning_mode is ReasoningMode.NATIVE_THINKING:
            thinking_phase = (
                f"<thinking>{reasoning_text}</thinking>"
                if reasoning_text is not None
                else ""
            )
            raw_text = f"{thinking_phase}<action>{action_text}</action>"
        elif request.reasoning_mode is ReasoningMode.PROMPTED_COT:
            reasoning_phase = (
                f"<reasoning>{reasoning_text}</reasoning>"
                if reasoning_text is not None
                else ""
            )
            raw_text = f"{reasoning_phase}<action>{action_text}</action>"
        else:
            raw_text = action_text
        finished = self._clock()
        logprobs: tuple[TokenLogprob, ...] | AbsentField[tuple[TokenLogprob, ...]]
        if (
            request.want_logprobs
            and self._config.claims.exposed_logprobs
            and self._config.behaviour.emit_logprobs
        ):
            logprobs = self._token_logprobs(raw_text, chosen_probability)
        else:
            logprobs = AbsentField[tuple[TokenLogprob, ...]](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="logprobs"
            )
        self._call_count += 1
        prefill_ms = max(0.0, (analyzed - started) * 1_000.0)
        decode_ms = max(0.0, (finished - analyzed) * 1_000.0)
        return AdapterResponse(
            request_id=request.request_id,
            raw_text=raw_text,
            finish_reason=FinishReason.STOP,
            prompt_token_count=AbsentField[int](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int"
            ),
            output_token_count=self._whitespace_tokens(raw_text),
            image_token_count=AbsentField[int](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int"
            ),
            thinking_text=thinking_text,
            thinking_token_count=thinking_tokens,
            logprobs=logprobs,
            grammar_applied=grammar_applied,
            prefix_continuation_applied=prefix_applied,
            cache_hit=cache_hit,
            adapter_ms=max(0.0, (finished - started) * 1_000.0),
            prefill_ttft_ms=prefill_ms,
            decode_ms=decode_ms,
            peak_memory_bytes=AbsentField[int](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int"
            ),
            timing_source=TimingSource.MEASURED_WALL_CLOCK,
        )

    def kv_cache_stats(self) -> KVCacheStats:
        """Measured prefix-cache counters for the reference backend."""

        if not self._config.claims.kv_cache_controls:
            raise CapabilityUnavailableError(
                adapter_id=self._identity.adapter_id,
                capability=CapabilityFlag.KV_CACHE_CONTROLS.value,
                absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY,
                detail="reference config disables KV cache controls",
            )
        if not self._config.behaviour.cache_prefixes:
            return KVCacheStats(
                enabled=False, entries=0, bytes_used=0, hits=0, misses=0
            )
        return KVCacheStats(
            enabled=True,
            entries=len(self._cache),
            bytes_used=sum(tokens * 64 for tokens in self._cache.values()),
            hits=self._cache_hits,
            misses=self._cache_misses,
        )

    def list_activation_layers(self) -> tuple[str, ...]:
        """Configured activation layer names; empty means hooks are unavailable."""

        if not self._config.activation_layers:
            raise CapabilityUnavailableError(
                adapter_id=self._identity.adapter_id,
                capability=CapabilityFlag.ACTIVATION_LAYER_HOOKS.value,
                absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY,
                detail="reference backend exposes no activation layers",
            )
        return self._config.activation_layers

    def close(self) -> None:
        """Release the in-memory prefix cache."""

        self._cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

    def _enforce_capabilities(self, request: AdapterRequest) -> None:
        claim = self.capabilities_claim()
        checks: tuple[tuple[bool, CapabilityFlag], ...] = (
            (request.grammar is not None, CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR),
            (request.want_logprobs, CapabilityFlag.EXPOSED_LOGPROBS),
            (
                request.assistant_prefix is not None,
                CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION,
            ),
            (
                request.want_thinking,
                CapabilityFlag.EXPOSED_THINKING_TOKENS,
            ),
        )
        for requested, flag in checks:
            if requested and not claim.flag(flag):
                raise CapabilityUnavailableError(
                    adapter_id=self._identity.adapter_id,
                    capability=flag.value,
                    absent_reason=claim.reason_for(flag)
                    or AbsentReason.UNSUPPORTED_CAPABILITY,
                    detail="reference backend was configured without this operation",
                )

    def _ground(
        self, regions: tuple[PixelRegion, ...], *, width_px: int, height_px: int
    ) -> tuple[dict[str, object], float]:
        if not regions:
            return (
                {
                    "action": "abort",
                    "expected_visible_change": (
                        "no salient accent control was found, so no effect is proposed"
                    ),
                },
                1.0,
            )
        chosen = regions[0]
        largest_area = float(max(region.area for region in regions))
        weights = [math.exp(region.area / largest_area) for region in regions]
        total_weight = sum(weights)
        probability = min(1.0, max(1e-9, weights[0] / total_weight))
        confidence = min(
            1.0,
            max(0.0, chosen.area / float(max(1, width_px * height_px))),
        )
        if not self._config.behaviour.deterministic:
            confidence = min(1.0, confidence + 0.001 * (self._call_count % 2))
        return (
            {
                "action": "click",
                "expected_visible_change": (
                    "the pointer would rest at the centre of the dominant accent control"
                ),
                "x": round(chosen.center_x, 3),
                "y": round(chosen.center_y, 3),
                "space": "model_px",
                "confidence": round(confidence, 6),
            },
            probability,
        )

    @staticmethod
    def _whitespace_tokens(text: str) -> int:
        return len(text.split())

    @staticmethod
    def _token_logprobs(
        raw_text: str, chosen_probability: float
    ) -> tuple[TokenLogprob, ...]:
        """Candidate-region log-probs for this baseline (not transformer logits).

        The probability comes from a softmax over candidate region areas; the
        value is assigned to the tokens that carry the chosen coordinates, and
        fixed syntax tokens receive log-probability 0. The docstring is part of the
        evidence contract: these are never presented as a VLM's internal logits.
        """

        probability = min(1.0, max(1e-9, chosen_probability))
        chosen_logprob = math.log(probability)
        tokens = raw_text.split(",")[:4096]
        entries: list[TokenLogprob] = []
        for index, token in enumerate(tokens):
            coordinate_token = '"x":' in token or '"y":' in token
            entries.append(
                TokenLogprob(
                    position=index,
                    token=token[:256],
                    logprob=chosen_logprob if coordinate_token else 0.0,
                )
            )
        if not entries:
            entries.append(TokenLogprob(position=0, token="", logprob=0.0))
        return tuple(entries)


__all__ = [
    "REFERENCE_BACKEND_ID",
    "REFERENCE_BACKEND_REVISION",
    "ReferenceBackendConfig",
    "ReferenceBehaviour",
    "ReferenceClaims",
    "ReferenceGroundingBackend",
]
