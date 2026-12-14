"""End-to-end prediction pipeline: preprocess → prompt → adapter → parse.

This is the M1·2 glue that turns one captured observation into a typed
:class:`~pip_core.schemas.Proposal` with a complete timing breakdown, the exact
model-input evidence, and honest capability/reasoning provenance. It performs no
desktop effect: the result still needs policy review, approval where required and
a native pre-dispatch stability check.

Failure discipline:

* adapter unavailability (missing weights, unsupported platform, memory pressure)
  fails before any inference with a typed error;
* malformed output is retried at most ``max_parse_retries`` times and then raises
  :class:`~pip_core.models.errors.MalformedModelOutputError` carrying every attempt;
* a timeout raises :class:`~pip_core.models.errors.InferenceTimeoutError`;
* no error path ever substitutes a default action or a fabricated proposal.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from typing import Literal, cast

from pydantic import Field, model_validator

from pip_core.models.capabilities import (
    CapabilityProbeInput,
    CapabilityProbeReport,
    ModelCapabilities,
    ProbeStatus,
    probe_adapter_capabilities,
)
from pip_core.models.contracts import (
    AdapterRequest,
    FinishReason,
    GrammarConstraint,
    ImagePayload,
    ModelAdapter,
    ReasoningMode,
    SamplingConfig,
    StageTimings,
    TimingSource,
    TokenLogprob,
)
from pip_core.models.errors import (
    CapabilityUnavailableError,
    InferenceTimeoutError,
    MalformedModelOutputError,
    ModelOutputFailure,
)
from pip_core.models.memory_budget import (
    MemoryBudgetPlan,
    MemoryBudgetRequest,
    assert_measured_peak,
    preflight_memory_budget,
)
from pip_core.models.parser import (
    ModelOutputParser,
    ParsedAction,
    ParsedPrediction,
    ProposalContext,
)
from pip_core.models.prompts import (
    PromptBuild,
    PromptRequest,
    PromptTemplate,
    build_prompt,
)
from pip_core.perception.preprocess import (
    PerceptionPreprocessor,
    PerceptionSource,
    PreprocessConfig,
    PreprocessEvidence,
    PreprocessResult,
)
from pip_core.schemas import (
    AbsentField,
    AbsentFloat,
    AbsentInt,
    AbsentReason,
    AbsentString,
    Goal,
    Proposal,
    ReasoningTrace,
    StrictModel,
)

PREDICTION_PIPELINE_VERSION = "m1.2.predictor.v1"


def _absent_int() -> AbsentInt:
    return AbsentField[int](absent_reason=AbsentReason.NOT_EXPOSED, type_hint="int")


def _absent_float() -> AbsentFloat:
    return AbsentField[float](
        absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
    )


def _absent_text(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentString:
    return AbsentField[str](absent_reason=reason, type_hint="str")


class PredictionConfig(StrictModel):
    """Bounded prediction budget and optional 48 GB memory preflight."""

    max_parse_retries: int = Field(default=2, ge=0, le=4)
    timeout_ms: int = Field(default=30_000, ge=1, le=600_000)
    max_output_tokens: int = Field(default=512, ge=1, le=4_096)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    require_grammar: bool = Field(
        default=False,
        description=(
            "Request a grammar mask whenever the probed backend provides one; when "
            "true, fail closed if no grammar is available. Never silently less strict."
        ),
    )
    memory: MemoryBudgetRequest | None = None


class PredictionResult(StrictModel):
    """A typed proposal plus every measured input, timing and provenance record."""

    proposal: Proposal
    parsed_action: ParsedAction
    reasoning: ReasoningTrace
    timings: StageTimings
    prompt: PromptBuild
    evidence: PreprocessEvidence
    capabilities: ModelCapabilities
    raw_texts: tuple[str, ...] = Field(min_length=1, max_length=5)
    parse_failures: tuple[ModelOutputFailure, ...] = Field(default=(), max_length=5)
    logprobs: tuple[TokenLogprob, ...] | AbsentField[tuple[TokenLogprob, ...]]
    retries_used: int = Field(ge=0, le=4)
    template_id: str = Field(min_length=1, max_length=64)
    reasoning_mode: ReasoningMode
    reasoning_absent_reason: AbsentReason | None = None
    pipeline_version: str = PREDICTION_PIPELINE_VERSION

    @model_validator(mode="after")
    def _result_is_self_consistent(self) -> PredictionResult:
        if self.proposal.observation_hash != self.evidence.source_sha256:
            raise ValueError(
                "proposal observation_hash must equal the capture bytes hash"
            )
        if self.timings.attempts != len(self.raw_texts):
            raise ValueError("timing attempts must equal the recorded model replies")
        if self.retries_used != len(self.raw_texts) - 1:
            raise ValueError("retries_used must equal attempts minus one")
        if self.reasoning_mode is ReasoningMode.DIRECT:
            if self.reasoning_absent_reason is None:
                raise ValueError("a direct prediction must explain absent reasoning")
        elif self.reasoning_absent_reason is not None:
            raise ValueError("a separated reasoning mode cannot be marked absent")
        return self


class PredictionPipeline:
    """Compose perception, capabilities, prompts, inference and parsing for one step."""

    def __init__(
        self,
        adapter: ModelAdapter,
        template: PromptTemplate,
        preprocess_config: PreprocessConfig,
        config: PredictionConfig | None = None,
        *,
        preprocessor: PerceptionPreprocessor | None = None,
        parser: ModelOutputParser | None = None,
        clock: Callable[[], float] = time.perf_counter,
        probe_input: CapabilityProbeInput | None = None,
        capability_report: CapabilityProbeReport | None = None,
    ) -> None:
        self._adapter = adapter
        self._template = template
        self._preprocess_config = preprocess_config
        self._config = config if config is not None else PredictionConfig()
        self._clock = clock
        self._preprocessor = (
            preprocessor if preprocessor is not None else PerceptionPreprocessor(clock)
        )
        self._parser = parser if parser is not None else ModelOutputParser(clock)
        self._probe_input = probe_input
        if capability_report is not None:
            if capability_report.registry_key != adapter.identity.registry_key:
                raise ValueError(
                    "injected capability report was probed for a different "
                    "backend/checkpoint revision"
                )
            if capability_report.status is not ProbeStatus.PROBED:
                raise ValueError("injected capability report is not a probed report")
        self._report: CapabilityProbeReport | None = capability_report
        self._memory_plan: MemoryBudgetPlan | None = None
        self._calls = 0

    @property
    def adapter(self) -> ModelAdapter:
        """The pure adapter under test/operation."""

        return self._adapter

    @property
    def capabilities(self) -> ModelCapabilities:
        """Probed capabilities (prepares on first access)."""

        self._ensure_prepared()
        assert self._report is not None
        return self._report.capabilities

    @property
    def capability_report(self) -> CapabilityProbeReport:
        """Full capability probe report."""

        self._ensure_prepared()
        assert self._report is not None
        return self._report

    @property
    def memory_plan(self) -> MemoryBudgetPlan | None:
        """Preflighted memory plan, when a memory budget was configured."""

        self._ensure_prepared()
        return self._memory_plan

    @property
    def is_warm(self) -> bool:
        """False until the first successful or failed prediction starts."""

        return self._calls > 0

    def _ensure_prepared(self) -> None:
        if self._memory_plan is None and self._config.memory is not None:
            self._adapter.preflight()
            self._memory_plan = preflight_memory_budget(self._config.memory)
        if self._report is not None:
            self._validate_input_resolution(self._report)
            return
        # Preflight first so a missing/unsupported backend keeps its precise error.
        self._adapter.preflight()
        report = probe_adapter_capabilities(
            self._adapter, probe_input=self._probe_input, clock=self._clock
        )
        if not report.capabilities.supports_vision:
            check = report.check("vision")
            raise CapabilityUnavailableError(
                adapter_id=report.adapter_id,
                capability="vision",
                absent_reason=check.absent_reason
                or AbsentReason.UNSUPPORTED_CAPABILITY,
                detail=check.detail,
            )
        self._validate_input_resolution(report)
        self._report = report

    def _validate_input_resolution(self, report: CapabilityProbeReport) -> None:
        limit = report.capabilities.vision_max_resolution
        if (
            isinstance(limit, AbsentField)
            or self._preprocess_config.target_long_edge <= limit.long_edge_px
        ):
            return
        raise CapabilityUnavailableError(
            adapter_id=report.adapter_id,
            capability="vision_max_resolution",
            absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY,
            detail=(
                f"requested input long edge {self._preprocess_config.target_long_edge} "
                f"exceeds the probed limit {limit.long_edge_px}; never silently lower "
                "the resolution"
            ),
        )

    def predict(
        self,
        source: PerceptionSource,
        goal: Goal,
        *,
        generation: int | None = None,
        observation_summary: str = "",
    ) -> PredictionResult:
        """Produce one typed proposal for this capture and goal."""

        self._ensure_prepared()
        assert self._report is not None
        capabilities = self._report.capabilities
        cold = self._calls == 0
        started = self._clock()
        preprocess = self._preprocessor.preprocess(source, self._preprocess_config)
        evidence = preprocess.to_evidence()
        context = ProposalContext(
            run_id=goal.goal_id,
            step_id=source.observation.step_id,
            observation_id=source.observation.observation_id,
            observation_hash=hashlib.sha256(source.image_bytes).hexdigest(),
            display_id=source.display_id,
            generation=0 if generation is None else generation,
        )
        prompt_build_ms = 0.0
        parse_ms = 0.0
        raw_texts: list[str] = []
        failures: list[ModelOutputFailure] = []
        parsed: ParsedPrediction | None = None
        prompt: PromptBuild | None = None
        prefill_timing: AbsentFloat = _absent_float()
        decode_timing: AbsentFloat = _absent_float()
        peak_memory: int | AbsentField[int] = _absent_int()
        timing_source = TimingSource.MEASURED_WALL_CLOCK
        attempts_allowed = min(self._config.max_parse_retries, self._template.max_parse_retries)
        repair_detail: AbsentString = _absent_text()
        request_id_base = hashlib.sha256(
            f"{context.run_id}:{context.step_id}:{context.observation_hash}".encode()
        ).hexdigest()[:20]
        try:
            for attempt in range(attempts_allowed + 1):
                prompt_started = self._clock()
                prompt = build_prompt(
                    self._template,
                    PromptRequest(
                        run_id=context.run_id,
                        step_id=context.step_id,
                        observation_id=context.observation_id,
                        goal_text=goal.text,
                        success_description=goal.success_description,
                        constraints=tuple(
                            constraint.text for constraint in goal.constraints
                        ),
                        observation_summary=observation_summary,
                        image_token_estimate=preprocess.image_token_estimate.tokens,
                        attempt=attempt,
                        parse_failure_detail=repair_detail,
                    ),
                    capabilities,
                    require_grammar=self._config.require_grammar,
                )
                prompt_build_ms += max(0.0, (self._clock() - prompt_started) * 1_000.0)
                request = self._adapter_request(
                    prompt=prompt,
                    evidence=evidence,
                    preprocess=preprocess,
                    context=context,
                    request_id=f"req-{request_id_base}-{attempt + 1}",
                )
                try:
                    invoke_started = self._clock()
                    response = self._adapter.generate(request)
                    elapsed_ms = max(
                        0.0, (self._clock() - invoke_started) * 1_000.0
                    )
                    if elapsed_ms > self._config.timeout_ms:
                        raise InferenceTimeoutError(
                            timeout_ms=self._config.timeout_ms,
                            elapsed_ms=elapsed_ms,
                            stage="generate",
                            attempts=attempt + 1,
                            adapter_id=self._adapter.identity.adapter_id,
                        )
                except InferenceTimeoutError:
                    raise
                raw_texts.append(response.raw_text)
                prefill_timing = response.prefill_ttft_ms
                decode_timing = response.decode_ms
                peak_memory = response.peak_memory_bytes
                timing_source = response.timing_source
                if response.finish_reason is FinishReason.LENGTH:
                    failures.append(
                        ModelOutputFailure(
                            attempt=attempt + 1,
                            stage="action_validation",
                            detail="generation was truncated before a complete action",
                            raw_text_sha256=hashlib.sha256(
                                response.raw_text.encode()
                            ).hexdigest(),
                            raw_text_excerpt=response.raw_text[:500],
                        )
                    )
                    repair_detail = failures[-1].detail
                    continue
                parse_started = self._clock()
                try:
                    parsed = self._parser.parse(
                        response,
                        prompt=prompt,
                        context=context,
                        transform=preprocess.transform,
                        attempt=attempt + 1,
                    )
                except MalformedModelOutputError as error:
                    parse_ms += max(0.0, (self._clock() - parse_started) * 1_000.0)
                    failure = error.failures[0]
                    failures.append(failure)
                    repair_detail = failure.detail
                    continue
                parse_ms += max(0.0, (self._clock() - parse_started) * 1_000.0)
                break
        finally:
            self._calls += 1
        if parsed is None:
            last_detail = failures[-1].detail if failures else "no model reply"
            raise MalformedModelOutputError(
                adapter_id=self._adapter.identity.adapter_id,
                attempts=len(raw_texts),
                max_retries=attempts_allowed,
                failures=tuple(failures),
                last_detail=last_detail,
            )
        assert prompt is not None
        total_ms = max(0.0, (self._clock() - started) * 1_000.0)
        if self._memory_plan is not None and not isinstance(peak_memory, AbsentField):
            assert_measured_peak(self._memory_plan, peak_memory)
        timings = StageTimings(
            cold_start=cold,
            preprocess_ms=preprocess.preprocess_ms,
            prompt_build_ms=prompt_build_ms,
            prefill_ttft_ms=prefill_timing,
            decode_ms=decode_timing,
            parse_ms=parse_ms,
            total_ms=total_ms,
            peak_memory_bytes=peak_memory,
            attempts=len(raw_texts),
            timing_source=timing_source,
        )
        return PredictionResult(
            proposal=parsed.proposal,
            parsed_action=parsed.action,
            reasoning=parsed.reasoning,
            timings=timings,
            prompt=prompt,
            evidence=evidence,
            capabilities=capabilities,
            raw_texts=tuple(raw_texts),
            parse_failures=tuple(failures),
            logprobs=parsed.logprobs,
            retries_used=len(raw_texts) - 1,
            template_id=self._template.template_id,
            reasoning_mode=prompt.reasoning_mode_effective,
            reasoning_absent_reason=prompt.reasoning_absent_reason,
        )

    def _adapter_request(
        self,
        *,
        prompt: PromptBuild,
        evidence: PreprocessEvidence,
        preprocess: PreprocessResult,
        context: ProposalContext,
        request_id: str,
    ) -> AdapterRequest:
        capabilities = self.capabilities
        grammar = (
            GrammarConstraint(
                name=f"{self._template.template_id}-{self._template.revision}"[:64],
                schema_text=self._template.action_schema_json,
            )
            if prompt.grammar_requested
            else None
        )
        want_thinking = (
            prompt.reasoning_mode_effective is ReasoningMode.NATIVE_THINKING
            and capabilities.exposed_thinking_tokens
        )
        cache_key = hashlib.sha256(
            f"{prompt.prompt_text}:{evidence.model_input_sha256}".encode()
        ).hexdigest()[:64]
        return AdapterRequest(
            request_id=request_id,
            run_id=context.run_id,
            step_id=context.step_id,
            observation_id=context.observation_id,
            prompt_text=prompt.prompt_text,
            images=(
                ImagePayload(
                    media_type=cast(
                        Literal["image/png", "image/jpeg", "image/webp"],
                        preprocess.media_type,
                    ),
                    width_px=preprocess.output_width_px,
                    height_px=preprocess.output_height_px,
                    sha256=preprocess.model_input_sha256,
                    data=preprocess.transient_image_bytes,
                ),
            ),
            reasoning_mode=prompt.reasoning_mode_effective,
            sampling=self._config.sampling,
            max_output_tokens=min(
                self._config.max_output_tokens, prompt.max_output_tokens
            ),
            grammar=grammar,
            assistant_prefix=prompt.assistant_prefix,
            want_logprobs=capabilities.exposed_logprobs,
            want_thinking=want_thinking,
            cache_key=cache_key,
            timeout_ms=self._config.timeout_ms,
        )


__all__ = [
    "PREDICTION_PIPELINE_VERSION",
    "PredictionConfig",
    "PredictionPipeline",
    "PredictionResult",
]
