"""Wire catalog values into the M1·2 perception and prediction pipeline.

This is the "real runtime" half of the customization contract: every M1 knob
reaches the actual objects that build the model input and the generation request.

* ``perception.input_resolution`` -> ``PreprocessConfig.target_long_edge``
* ``perception.compression_format`` / ``jpeg_quality`` -> the encoder
* ``perception.frame_history`` -> extra ``ImagePayload`` entries on the exact
  ``AdapterRequest`` the backend receives (the newest frame still owns the
  coordinate transform)
* ``reasoning.max_output_tokens`` / ``temperature`` / ``greedy`` / ``top_p`` ->
  ``PredictionConfig`` and ``SamplingConfig``
* ``reasoning.effort`` -> the reasoning phase template (direct, caller base or
  checkpoint-native thinking)
* ``runtime.*`` -> the shell-facing profile, mode and action budget

Frame history is carried as additional image payloads rather than a tiled image:
the newest frame keeps its exact geometry, and the reference CPU backend grounds
the first image while a multi-image VLM would consume the rest. The trace records
every image hash, so "history changed the input" is measured, not asserted.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, cast

from pydantic import Field

from pip_core.catalog.controls import M1_CATALOG
from pip_core.catalog.frames import FrameBundle, FrameCapture
from pip_core.catalog.hashing import canonical_hash, prediction_cache_key
from pip_core.catalog.resolution import ResolutionReport, resolve_controls
from pip_core.catalog.values import baseline_values, values_hash
from pip_core.models.capabilities import (
    CapabilityProbeReport,
    ModelCapabilities,
    ProbeStatus,
)
from pip_core.models.contracts import (
    AdapterHealth,
    AdapterRequest,
    AdapterResponse,
    ImagePayload,
    KVCacheStats,
    ModelAdapter,
    ModelIdentity,
    SamplingConfig,
)
from pip_core.models.errors import CapabilityUnavailableError
from pip_core.models.prediction import PredictionConfig, PredictionPipeline, PredictionResult
from pip_core.models.prompts import (
    DIRECT_TEMPLATE,
    NATIVE_THINKING_TEMPLATE,
    PromptTemplate,
)
from pip_core.perception.preprocess import (
    ImageFormat,
    PerceptionPreprocessor,
    PerceptionSource,
    PreprocessConfig,
)
from pip_core.schemas import (
    AbsentReason,
    ConfigCatalog,
    Goal,
    JsonScalar,
    Proposal,
    StrictModel,
)
from pip_core.store.depth import RecordingDepth

_MAX_REQUEST_IMAGES = 8
"""``AdapterRequest.images`` upper bound; a bundle can never exceed it."""

MediaType = Literal["image/png", "image/jpeg", "image/webp"]


@dataclass(frozen=True, slots=True)
class WiredRuntimeConfig:
    """The exact M1·2 objects one catalog value set produces."""

    values: dict[str, JsonScalar]
    preprocess: PreprocessConfig
    prediction: PredictionConfig
    template: PromptTemplate
    frame_history: int
    reasoning_effort: str
    active_profile: str
    execution_mode: str
    action_budget: int

    @property
    def config_hash(self) -> str:
        """Stable hash of every effective value."""

        return values_hash(self.values)


def _require_int(values: Mapping[str, JsonScalar], key: str) -> int:
    value = values[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
    return value


def _require_float(values: Mapping[str, JsonScalar], key: str) -> float:
    value = values[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    return float(value)


def _require_bool(values: Mapping[str, JsonScalar], key: str) -> bool:
    value = values[key]
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true or false")
    return value


def _require_str(values: Mapping[str, JsonScalar], key: str) -> str:
    value = values[key]
    if not isinstance(value, str):
        raise ValueError(f"{key} must be text")
    return value


def template_for_effort(effort: str, base: PromptTemplate) -> PromptTemplate:
    """Reasoning effort selects how much reasoning phase the prompt asks for.

    ``low`` forces the direct typed-action template, ``medium`` keeps the caller's
    template, and ``high`` asks for the checkpoint-native thinking phase (the
    capability gate keeps ``high`` disabled when thinking is not exposed, and the
    M1·2 prompt builder still degrades honestly if it is selected anyway).
    """

    if effort == "low":
        return DIRECT_TEMPLATE
    if effort == "high":
        return NATIVE_THINKING_TEMPLATE
    return base


def wired_config(
    values: Mapping[str, JsonScalar],
    *,
    recording_depth: RecordingDepth = RecordingDepth.MINIMAL,
    base_template: PromptTemplate = DIRECT_TEMPLATE,
    catalog: ConfigCatalog = M1_CATALOG,
) -> WiredRuntimeConfig:
    """Build the real preprocess/prediction config from catalog values.

    Missing controls keep their catalog default and unknown controls are rejected,
    so a caller cannot smuggle an unvalidated knob into the pipeline.
    """

    complete = baseline_values(catalog, dict(values))
    greedy = _require_bool(complete, "reasoning.greedy")
    temperature = 0.0 if greedy else _require_float(complete, "reasoning.temperature")
    top_p = 1.0 if greedy else _require_float(complete, "reasoning.top_p")
    preprocess = PreprocessConfig(
        target_long_edge=_require_int(complete, "perception.input_resolution"),
        compression_format=ImageFormat(
            _require_str(complete, "perception.compression_format")
        ),
        jpeg_quality=_require_int(complete, "perception.jpeg_quality"),
        recording_depth=recording_depth,
    )
    prediction = PredictionConfig(
        max_output_tokens=_require_int(complete, "reasoning.max_output_tokens"),
        sampling=SamplingConfig(temperature=temperature, top_p=top_p, seed=0),
    )
    effort = _require_str(complete, "reasoning.effort")
    return WiredRuntimeConfig(
        values=complete,
        preprocess=preprocess,
        prediction=prediction,
        template=template_for_effort(effort, base_template),
        frame_history=_require_int(complete, "perception.frame_history"),
        reasoning_effort=effort,
        active_profile=_require_str(complete, "runtime.active_profile"),
        execution_mode=_require_str(complete, "runtime.execution_mode"),
        action_budget=_require_int(complete, "runtime.action_budget"),
    )


class HistoryAugmentingAdapter(ModelAdapter):
    """Append frozen history images to the exact request the pipeline builds.

    The wrapper is pure: it delegates identity, capabilities, preflight and every
    optional operation to the wrapped adapter, and only widens ``request.images``.
    It records the last request so the trace can prove which image hashes reached
    the backend.
    """

    def __init__(
        self,
        inner: ModelAdapter,
        extra_images: tuple[ImagePayload, ...] = (),
    ) -> None:
        if len(extra_images) >= _MAX_REQUEST_IMAGES:
            raise ValueError("history images would exceed the request image limit")
        self._inner = inner
        self._extra_images = extra_images
        self.last_request: AdapterRequest | None = None

    @property
    def identity(self) -> ModelIdentity:
        """Identity of the wrapped adapter."""

        return self._inner.identity

    def capabilities_claim(self) -> ModelCapabilities:
        """Advertised capabilities of the wrapped adapter."""

        return self._inner.capabilities_claim()

    def preflight(self) -> AdapterHealth:
        """Availability of the wrapped adapter."""

        return self._inner.preflight()

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        """Widen the request with history images, then delegate."""

        room = max(0, _MAX_REQUEST_IMAGES - len(request.images))
        images = tuple(request.images) + self._extra_images[:room]
        widened = request.model_copy(update={"images": images})
        self.last_request = widened
        return self._inner.generate(widened)

    def kv_cache_stats(self) -> KVCacheStats:
        """Delegated KV-cache counters."""

        return self._inner.kv_cache_stats()

    def list_activation_layers(self) -> tuple[str, ...]:
        """Delegated activation layer names."""

        return self._inner.list_activation_layers()

    def close(self) -> None:
        """Delegated resource release."""

        self._inner.close()


def request_digest(request: AdapterRequest) -> str:
    """Hash every input component that can change the generation."""

    return canonical_hash(
        {
            "prompt_text": request.prompt_text,
            "images": [image.sha256 for image in request.images],
            "reasoning_mode": request.reasoning_mode.value,
            "sampling": request.sampling.model_dump(mode="json"),
            "max_output_tokens": request.max_output_tokens,
            "grammar": None if request.grammar is None else request.grammar.schema_text,
            "want_logprobs": request.want_logprobs,
            "want_thinking": request.want_thinking,
        }
    )


class CatalogPrediction(StrictModel):
    """One prediction plus the catalog values and hashes that produced it."""

    result: PredictionResult
    values: dict[str, JsonScalar] = Field(default_factory=dict)
    frame_history: int = Field(ge=1, le=_MAX_REQUEST_IMAGES)
    frame_count: int = Field(ge=1, le=_MAX_REQUEST_IMAGES)
    image_sha256s: tuple[str, ...] = Field(min_length=1, max_length=_MAX_REQUEST_IMAGES)
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    observation_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    cache_key: str = Field(pattern=r"^[0-9a-f]{64}$")
    max_output_tokens: int = Field(ge=1, le=4_096)
    temperature: float = Field(ge=0.0, le=4.0)
    top_p: float = Field(gt=0.0, le=1.0)
    compression_format: str = Field(min_length=1, max_length=16)
    model_input_width_px: int = Field(ge=1, le=20_000)
    model_input_height_px: int = Field(ge=1, le=20_000)

    @property
    def proposal(self) -> Proposal:
        """The typed proposal this prediction produced."""

        return self.result.proposal

    @property
    def observation_hash_matches(self) -> bool:
        """True when the bound observation hash equals the proposal's echo."""

        return self.observation_hash == self.result.proposal.observation_hash


class CatalogPredictor:
    """Run the M1·2 pipeline from a catalog value set and a frozen frame bundle."""

    def __init__(
        self,
        adapter: ModelAdapter,
        template: PromptTemplate,
        report: CapabilityProbeReport,
        values: Mapping[str, JsonScalar],
        *,
        profile_values: Mapping[str, JsonScalar] | None = None,
        profile_id: str | None = None,
        recording_depth: RecordingDepth = RecordingDepth.MINIMAL,
        clock: Callable[[], float] = time.perf_counter,
        preprocessor: PerceptionPreprocessor | None = None,
    ) -> None:
        if report.status is not ProbeStatus.PROBED:
            raise CapabilityUnavailableError(
                adapter_id=report.adapter_id,
                capability="vision",
                absent_reason=AbsentReason.MISSING_ARTIFACT
                if report.failure_code == "missing_weights"
                else AbsentReason.UNSUPPORTED_CAPABILITY,
                detail=report.failure_detail or "the capability probe did not complete",
            )
        if report.registry_key != adapter.identity.registry_key:
            raise ValueError(
                "the capability report was probed for a different backend/checkpoint"
            )
        self._adapter = adapter
        self._template = template
        self._report = report
        self._clock = clock
        self._recording_depth = recording_depth
        self._resolution = resolve_controls(
            report,
            dict(values),
            profile_values=dict(profile_values) if profile_values is not None else None,
            profile_id=profile_id,
        )
        self._wired = wired_config(
            self._resolution.runtime_values,
            recording_depth=recording_depth,
            base_template=template,
        )
        self._preprocessor = (
            preprocessor
            if preprocessor is not None
            else PerceptionPreprocessor(clock)
        )

    @property
    def resolution(self) -> ResolutionReport:
        """Requested vs. effective resolution for this prediction."""

        return self._resolution

    @property
    def wired(self) -> WiredRuntimeConfig:
        """The exact M1·2 config objects this predictor uses."""

        return self._wired

    @property
    def base_template(self) -> PromptTemplate:
        """The caller's template before ``reasoning.effort`` adjusts the phase."""

        return self._template

    @property
    def capabilities(self) -> CapabilityProbeReport:
        """The probed report every control was resolved against."""

        return self._report

    def _history_payloads(
        self, bundle: FrameBundle, wired: WiredRuntimeConfig
    ) -> tuple[ImagePayload, ...]:
        payloads: list[ImagePayload] = []
        for frame in bundle.history[: max(0, wired.frame_history - 1)]:
            preprocessed = self._preprocessor.preprocess(
                PerceptionSource(
                    observation=bundle.observation,
                    image_bytes=frame.data,
                    media_type=frame.media_type,
                ),
                wired.preprocess,
            )
            payloads.append(
                ImagePayload(
                    media_type=cast(MediaType, preprocessed.media_type),
                    width_px=preprocessed.output_width_px,
                    height_px=preprocessed.output_height_px,
                    sha256=preprocessed.model_input_sha256,
                    data=preprocessed.transient_image_bytes,
                )
            )
        return tuple(payloads)

    def predict(
        self,
        bundle: FrameBundle,
        goal: Goal,
        *,
        generation: int | None = None,
    ) -> CatalogPrediction:
        """Run one predict-only step on frozen frames. No desktop effect exists."""

        bundle.require_replayable()
        wired = self._wired
        adapter = HistoryAugmentingAdapter(
            self._adapter, self._history_payloads(bundle, wired)
        )
        pipeline = PredictionPipeline(
            adapter,
            wired.template,
            wired.preprocess,
            wired.prediction,
            preprocessor=self._preprocessor,
            clock=self._clock,
            capability_report=self._report,
        )
        result = pipeline.predict(bundle.source(), goal, generation=generation)
        request = adapter.last_request
        if request is None:  # pragma: no cover - generate always ran
            raise RuntimeError("the adapter did not receive a request")
        image_sha256s = tuple(image.sha256 for image in request.images)
        input_hash = request_digest(request)
        config_hash = wired.config_hash
        identity = self._adapter.identity
        cache_key = prediction_cache_key(
            {
                "observation_hash": bundle.observation_hash,
                "input_hash": input_hash,
                "model_rev": identity.checkpoint_revision,
                "backend_rev": identity.backend_revision,
                "tokenizer_rev": identity.tokenizer_revision,
                "chat_template_rev": identity.chat_template_revision,
                "processor_rev": identity.processor_revision,
                "config_hash": config_hash,
                "intervention_hash": canonical_hash({"kind": "baseline"}),
            }
        )
        prediction = CatalogPrediction(
            result=result,
            values=wired.values,
            frame_history=wired.frame_history,
            frame_count=len(request.images),
            image_sha256s=image_sha256s,
            config_hash=config_hash,
            input_hash=input_hash,
            observation_hash=bundle.observation_hash,
            cache_key=cache_key,
            max_output_tokens=wired.prediction.max_output_tokens,
            temperature=wired.prediction.sampling.temperature,
            top_p=wired.prediction.sampling.top_p,
            compression_format=wired.preprocess.compression_format.value,
            model_input_width_px=result.evidence.output_width_px,
            model_input_height_px=result.evidence.output_height_px,
        )
        if not prediction.observation_hash_matches:  # pragma: no cover - invariant
            raise RuntimeError(
                "the pipeline proposal does not echo the frozen observation hash"
            )
        return prediction


def frame_bytes_digest(frames: tuple[FrameCapture, ...]) -> str:
    """Hash a sequence of retained frame payloads (used to prove immutability)."""

    digest = hashlib.sha256()
    for frame in frames:
        digest.update(hashlib.sha256(frame.data).digest())
    return digest.hexdigest()


__all__ = [
    "CatalogPrediction",
    "CatalogPredictor",
    "HistoryAugmentingAdapter",
    "WiredRuntimeConfig",
    "frame_bytes_digest",
    "request_digest",
    "wired_config",
]
