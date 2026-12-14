"""The pure model-adapter contract: request, response, identity and timings.

This module is the M1·2 prediction boundary. It deliberately imports nothing that
can touch the desktop: no IPC dispatch, no actuator, no native input handle. A
:class:`ModelAdapter` receives frozen inputs and returns a typed
:class:`AdapterResponse`; converting that response into a
:class:`~pip_core.schemas.Proposal` happens in :mod:`pip_core.models.parser` and
never grants permission or performs an effect.

Wire-facing records are frozen and strict, like every Schema v1 record. Fields
that are genuinely unavailable carry an :class:`~pip_core.schemas.AbsentField`
with an explicit :class:`~pip_core.schemas.AbsentReason`; they are never ``0``.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, NoReturn, Self

from pydantic import Field, model_validator

from pip_core.models.errors import CapabilityUnavailableError
from pip_core.perception.tokens import ImageTokenEstimate, Resolution
from pip_core.schemas import (
    AbsentBool,
    AbsentField,
    AbsentFloat,
    AbsentInt,
    AbsentReason,
    AbsentString,
    StrictModel,
    is_absent,
)

if TYPE_CHECKING:
    from pip_core.models.capabilities import ModelCapabilities

MAX_PROMPT_CHARS = 60_000
"""Upper bound for a rendered prompt, so a request cannot be an unbounded blob."""

MAX_IMAGE_BYTES = 32 * 1024 * 1024
"""Upper bound for one encoded image payload."""

MAX_OUTPUT_TOKENS = 4_096
"""Upper bound for a single generation."""

MAX_LOGPROB_ENTRIES = 4_096
"""Upper bound for a returned logprob vector."""


class BackendKind(StrEnum):
    """Which runtime family implements an adapter."""

    MLX_VLM = "mlx_vlm"
    PYTORCH_MPS = "pytorch_mps"
    REFERENCE_CPU = "reference_cpu"
    OPENAI_COMPATIBLE_REMOTE = "openai_compatible_remote"


class RuntimeDtype(StrEnum):
    """Declared compute/storage dtype of a checkpoint."""

    BF16 = "bf16"
    FP16 = "fp16"
    FP32 = "fp32"
    INT8 = "int8"
    INT4 = "int4"

    @property
    def bits_per_element(self) -> int:
        """Nominal bits per stored element for this dtype."""

        return {
            RuntimeDtype.BF16: 16,
            RuntimeDtype.FP16: 16,
            RuntimeDtype.FP32: 32,
            RuntimeDtype.INT8: 8,
            RuntimeDtype.INT4: 4,
        }[self]


class ReasoningMode(StrEnum):
    """How a checkpoint separates (or omits) reasoning from the typed action."""

    NATIVE_THINKING = "native_thinking"
    PROMPTED_COT = "prompted_cot"
    DIRECT = "direct"


class FinishReason(StrEnum):
    """Why a generation stopped. Truncation is a failure, not a proposal."""

    STOP = "stop"
    LENGTH = "length"
    ERROR = "error"


class TimingSource(StrEnum):
    """Provenance of a timing value."""

    MEASURED_WALL_CLOCK = "measured_wall_clock"
    SIMULATED = "simulated"
    NOT_EXPOSED = "not_exposed"


class ModelIdentity(StrictModel):
    """Exact identity of one configured adapter instance.

    Revisions are explicit because a capability report is only meaningful for the
    exact checkpoint/tokenizer/processor/template it was probed against. A changed
    revision invalidates cached reports and KV caches.
    """

    adapter_id: str = Field(min_length=1, max_length=128)
    backend_id: str = Field(min_length=1, max_length=64)
    backend_kind: BackendKind
    backend_revision: str = Field(min_length=1, max_length=128)
    checkpoint_id: str = Field(min_length=1, max_length=200)
    checkpoint_revision: str = Field(min_length=1, max_length=128)
    tokenizer_revision: str = Field(min_length=1, max_length=128)
    processor_revision: str = Field(min_length=1, max_length=128)
    chat_template_revision: str = Field(min_length=1, max_length=128)
    dtype: RuntimeDtype
    quantization: AbsentString

    @property
    def registry_key(self) -> str:
        """Key that scopes a capability report to backend/checkpoint/dtype."""

        return (
            f"{self.backend_id}:{self.checkpoint_id}@{self.checkpoint_revision}"
            f"::{self.dtype.value}"
        )



class SamplingConfig(StrictModel):
    """Decoding settings. A seed is a request, never a determinism guarantee."""

    temperature: float = Field(default=0.0, ge=0.0, le=4.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=1_000)
    seed: int | None = Field(default=0, ge=0, le=2**31 - 1)
    stop_sequences: tuple[str, ...] = Field(default=(), max_length=16)

    @model_validator(mode="after")
    def _stops_are_bounded(self) -> Self:
        for stop in self.stop_sequences:
            if not stop or len(stop) > 64:
                raise ValueError("each stop sequence must be 1..64 characters")
        return self


class GrammarConstraint(StrictModel):
    """A context-free JSON-schema grammar request (documented subset only)."""

    kind: Literal["json_schema"] = "json_schema"
    name: str = Field(min_length=1, max_length=64)
    schema_text: str = Field(min_length=2, max_length=16_000)

    @model_validator(mode="after")
    def _schema_parses(self) -> Self:
        try:
            parsed = json.loads(self.schema_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"grammar schema_text is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("grammar schema_text must encode a JSON object")
        return self


class ImagePayload(StrictModel):
    """One encoded image handed to a backend, with its hash bound in place."""

    media_type: Literal["image/png", "image/jpeg", "image/webp"]
    width_px: int = Field(ge=1, le=20_000)
    height_px: int = Field(ge=1, le=20_000)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    data: bytes = Field(min_length=8, max_length=MAX_IMAGE_BYTES, repr=False)

    @model_validator(mode="after")
    def _hash_matches_bytes(self) -> Self:
        if hashlib.sha256(self.data).hexdigest() != self.sha256:
            raise ValueError("image payload sha256 does not match its bytes")
        return self


class TokenLogprob(StrictModel):
    """One token's logprob. Values are real backend output or explicitly absent."""

    position: int = Field(ge=0, le=MAX_LOGPROB_ENTRIES * 4)
    token: str = Field(min_length=0, max_length=256)
    logprob: float = Field(le=0.0)


class AdapterRequest(StrictModel):
    """One frozen inference request. No field can request a desktop effect."""

    request_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    step_id: str = Field(min_length=1, max_length=64)
    observation_id: str = Field(min_length=1, max_length=64)
    prompt_text: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    images: tuple[ImagePayload, ...] = Field(min_length=1, max_length=8)
    reasoning_mode: ReasoningMode
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    max_output_tokens: int = Field(default=512, ge=1, le=MAX_OUTPUT_TOKENS)
    grammar: GrammarConstraint | None = None
    assistant_prefix: str | None = Field(default=None, max_length=256)
    want_logprobs: bool = False
    want_thinking: bool = False
    cache_key: str | None = Field(default=None, min_length=1, max_length=128)
    timeout_ms: int = Field(default=30_000, ge=1, le=600_000)

    @model_validator(mode="after")
    def _options_are_coherent(self) -> Self:
        if self.assistant_prefix is not None:
            if self.assistant_prefix == "":
                raise ValueError("assistant_prefix must be non-empty when set")
            if self.grammar is not None:
                raise ValueError(
                    "assistant-prefix continuation and a grammar mask are "
                    "separate mechanisms; request one at a time"
                )
        if self.want_thinking and self.reasoning_mode is not ReasoningMode.NATIVE_THINKING:
            raise ValueError(
                "want_thinking requires reasoning_mode=native_thinking; a prompted "
                "rationale is not a native thinking channel"
            )
        return self


class AdapterResponse(StrictModel):
    """Raw model output plus honest timing and provenance metadata."""

    request_id: str = Field(min_length=1, max_length=64)
    raw_text: str = Field(min_length=0, max_length=MAX_PROMPT_CHARS)
    finish_reason: FinishReason
    prompt_token_count: AbsentInt
    output_token_count: AbsentInt
    image_token_count: AbsentInt
    thinking_text: AbsentString
    thinking_token_count: AbsentInt
    logprobs: tuple[TokenLogprob, ...] | AbsentField[tuple[TokenLogprob, ...]]
    grammar_applied: bool
    prefix_continuation_applied: bool
    cache_hit: AbsentBool = False
    adapter_ms: float = Field(ge=0.0)
    prefill_ttft_ms: AbsentFloat
    decode_ms: AbsentFloat
    peak_memory_bytes: AbsentInt
    timing_source: TimingSource = TimingSource.MEASURED_WALL_CLOCK

    @model_validator(mode="after")
    def _timings_and_flags_are_coherent(self) -> Self:
        if self.finish_reason is FinishReason.STOP and not self.raw_text:
            raise ValueError("a stopped generation must return text")
        if self.prefix_continuation_applied and not self.raw_text:
            raise ValueError("prefix continuation cannot produce empty text")
        prefill = 0.0
        if not isinstance(self.prefill_ttft_ms, AbsentField):
            if self.prefill_ttft_ms < 0.0:
                raise ValueError("prefill_ttft_ms must be non-negative when reported")
            prefill = self.prefill_ttft_ms
        decode = 0.0
        if not isinstance(self.decode_ms, AbsentField):
            if self.decode_ms < 0.0:
                raise ValueError("decode_ms must be non-negative when reported")
            decode = self.decode_ms
        if prefill + decode > self.adapter_ms + 1e-6:
            raise ValueError(
                "reported prefill/decode timings exceed total adapter_ms; "
                "stage timings must not be invented"
            )
        return self

    @property
    def has_logprobs(self) -> bool:
        """True when the response carries a non-empty logprob vector."""

        return not is_absent(self.logprobs) and bool(self.logprobs)


class StageTimings(StrictModel):
    """Cold/warm stage breakdown for one prediction (PLAN §04).

    ``total_ms`` covers the whole prediction (including every bounded retry), so
    it is always at least the sum of the reported sequential stages. A stage the
    backend cannot report carries an :class:`AbsentField` instead of a zero.
    """

    cold_start: bool
    preprocess_ms: AbsentFloat
    prompt_build_ms: AbsentFloat
    prefill_ttft_ms: AbsentFloat
    decode_ms: AbsentFloat
    parse_ms: AbsentFloat
    total_ms: float = Field(ge=0.0)
    peak_memory_bytes: AbsentInt
    attempts: int = Field(ge=1, le=64)
    timing_source: TimingSource = TimingSource.MEASURED_WALL_CLOCK

    @model_validator(mode="after")
    def _total_covers_sequential_stages(self) -> Self:
        sequential = 0.0
        for name in (
            "preprocess_ms",
            "prompt_build_ms",
            "prefill_ttft_ms",
            "decode_ms",
            "parse_ms",
        ):
            value: AbsentFloat = getattr(self, name)
            if isinstance(value, AbsentField):
                continue
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative when reported")
            sequential += value
        if sequential > self.total_ms + 1e-6:
            raise ValueError(
                "total_ms is smaller than the sum of sequential stage timings"
            )
        return self


class KVCacheStats(StrictModel):
    """Measured KV-cache state for one adapter instance."""

    enabled: bool
    entries: int = Field(ge=0)
    bytes_used: int = Field(ge=0)
    hits: int = Field(ge=0)
    misses: int = Field(ge=0)


class AdapterHealth(StrictModel):
    """Result of a successful preflight. Absence fields explain honest gaps."""

    adapter_id: str = Field(min_length=1, max_length=128)
    backend_kind: BackendKind
    platform: str = Field(min_length=1, max_length=64)
    device: AbsentString
    weights_present: bool
    modules_available: dict[str, bool] = Field(default_factory=dict)
    loaded: bool
    detail: AbsentString


class ModelAdapter(ABC):
    """Pure inference adapter. It never holds a desktop input handle.

    Implementations must:

    * report exact identity and *advertised* capabilities before use;
    * implement :meth:`preflight` as a side-effect-free availability check that
      never downloads weights and never falls back to a cloud provider;
    * return measured or explicitly absent timings; and
    * raise a typed :class:`~pip_core.models.errors.ModelAdapterError` subclass on
      every failure instead of a bare exception.
    """

    @property
    @abstractmethod
    def identity(self) -> ModelIdentity:
        """Exact backend/checkpoint/revision identity of this adapter."""

    @abstractmethod
    def capabilities_claim(self) -> ModelCapabilities:
        """Advertised capabilities. Verified by the empirical prober before use."""

    @abstractmethod
    def preflight(self) -> AdapterHealth:
        """Check availability without side effects, or raise a typed error."""

    @abstractmethod
    def generate(self, request: AdapterRequest) -> AdapterResponse:
        """Run one generation and return raw output with honest metadata."""

    def kv_cache_stats(self) -> KVCacheStats:
        """Measured KV-cache counters, or a typed capability error."""

        self._raise_capability_error("kv_cache_controls")

    def list_activation_layers(self) -> tuple[str, ...]:
        """Activation-hook layer names, or a typed capability error."""

        self._raise_capability_error("activation_layer_hooks")

    def close(self) -> None:
        """Release backend resources. An adapter is not usable again until re-loaded."""

        return None

    def _raise_capability_error(self, capability: str) -> NoReturn:
        raise CapabilityUnavailableError(
            adapter_id=self.identity.adapter_id,
            capability=capability,
            absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY,
            detail="adapter does not implement this operation",
        )


__all__ = [
    "MAX_IMAGE_BYTES",
    "MAX_LOGPROB_ENTRIES",
    "MAX_OUTPUT_TOKENS",
    "MAX_PROMPT_CHARS",
    "AdapterHealth",
    "AdapterRequest",
    "AdapterResponse",
    "BackendKind",
    "FinishReason",
    "GrammarConstraint",
    "ImagePayload",
    "ImageTokenEstimate",
    "KVCacheStats",
    "ModelAdapter",
    "ModelIdentity",
    "ReasoningMode",
    "Resolution",
    "RuntimeDtype",
    "SamplingConfig",
    "StageTimings",
    "TimingSource",
    "TokenLogprob",
]
