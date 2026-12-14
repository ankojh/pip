"""Shared deterministic helpers for the M1·2 model/perception tests.

Everything here is invented fixture data: no network, no real weights, no macOS
API. The reference CPU backend is the only "model" used by deterministic tests;
scripted adapters exist only to drive pipeline error paths.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from pip_core.models.backends.reference import (
    ReferenceBackendConfig,
    ReferenceGroundingBackend,
)
from pip_core.models.capabilities import (
    CAPABILITY_FLAGS,
    CapabilityCheck,
    CapabilityFlag,
    CapabilityProbeReport,
    ModelCapabilities,
    ProbeStatus,
    default_probe_image,
)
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
from pip_core.models.errors import InferenceTimeoutError, ModelAdapterError
from pip_core.perception import PerceptionSource
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    Constraint,
    Goal,
    TrustLabel,
)
from pip_eval.generator import TaskGenerator
from pip_eval.generator.specs import TaskInstance
from pip_eval.worlds import SyntheticWorld, WorldObservation


class ManualClock:
    """Deterministic monotonic clock in milliseconds."""

    def __init__(self) -> None:
        self._ms = 0.0

    def __call__(self) -> float:
        return self._ms / 1_000.0

    def advance_ms(self, milliseconds: float) -> None:
        self._ms += milliseconds


def absent_text(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentField[str]:
    return AbsentField[str](absent_reason=reason, type_hint="str")


def absent_int(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentField[int]:
    return AbsentField[int](absent_reason=reason, type_hint="int")


def absent_float(
    reason: AbsentReason = AbsentReason.NOT_APPLICABLE,
) -> AbsentField[float]:
    return AbsentField[float](absent_reason=reason, type_hint="float")


def absent_list() -> AbsentField[tuple[TokenLogprob, ...]]:
    return AbsentField[tuple[TokenLogprob, ...]](
        absent_reason=AbsentReason.NOT_EXPOSED, type_hint="logprobs"
    )


def form_task(seed: int = 1, template: str = "tmpl-form-a") -> TaskInstance:
    """A synthetic form world (light/dark and 1x/2x vary with seed)."""

    return TaskGenerator().build(template, seed)


def form_observation(
    seed: int = 1, template: str = "tmpl-form-a"
) -> tuple[TaskInstance, SyntheticWorld, WorldObservation]:
    task = form_task(seed, template)
    world = SyntheticWorld(task.spec)
    observation = world.reset(task.seed)
    return task, world, observation


def source_from(observation: WorldObservation) -> PerceptionSource:
    return PerceptionSource.from_observation_like(observation)


def goal_for(
    text: str = "Click the Submit button.",
    *,
    goal_id: str = "goal-test-1",
    success: str = "the form reports success",
    constraints: Sequence[str] = (),
) -> Goal:
    return Goal(
        goal_id=goal_id,
        text=text,
        success_description=success,
        mode="predict",
        created_at_monotonic_ms=0,
        constraints=[
            Constraint(
                constraint_id=f"c-{index}",
                text=constraint,
                hard=True,
                source=TrustLabel.USER,
            )
            for index, constraint in enumerate(constraints)
        ],
    )


def valid_action_json(
    *,
    x: float = 10.0,
    y: float = 10.0,
    action: str = "click",
    expected: str = "a control responds",
    confidence: float | None = 0.75,
) -> str:
    document: dict[str, object] = {
        "action": action,
        "expected_visible_change": expected,
        "x": x,
        "y": y,
        "space": "model_px",
    }
    if confidence is not None:
        document["confidence"] = confidence
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


def capabilities_for(
    identity: ModelIdentity,
    *,
    flags: Mapping[CapabilityFlag, bool] | None = None,
    reasons: Mapping[CapabilityFlag, AbsentReason] | None = None,
) -> ModelCapabilities:
    """Build a valid capability claim without running a probe."""

    values = {flag: False for flag in CAPABILITY_FLAGS}
    values.update(flags or {})
    reason_map: dict[str, AbsentReason] = {}
    for flag in CAPABILITY_FLAGS:
        if values[flag]:
            continue
        reason_map[flag.value] = (reasons or {}).get(
            flag,
            AbsentReason.NOT_EXPOSED
            if flag
            in {
                CapabilityFlag.EXPOSED_LOGPROBS,
                CapabilityFlag.EXPOSED_THINKING_TOKENS,
            }
            else AbsentReason.UNSUPPORTED_CAPABILITY,
        )
    return ModelCapabilities(
        identity=identity,
        supports_vision=True,
        vision_max_resolution=Resolution(width_px=4096, height_px=4096),
        image_token_estimate=ImageTokenEstimate(
            tokens=256,
            method="declared",
            resolution=Resolution(width_px=4096, height_px=4096),
            notes=absent_text(),
        ),
        **{flag.value: values[flag] for flag in CAPABILITY_FLAGS},
        unavailable_reasons=reason_map,
    )


def probe_report_for(
    adapter: ModelAdapter,
    *,
    flags: Mapping[CapabilityFlag, bool] | None = None,
    reasons: Mapping[CapabilityFlag, AbsentReason] | None = None,
) -> CapabilityProbeReport:
    """A structurally valid probe report for scripted adapters (test seam)."""

    capabilities = capabilities_for(adapter.identity, flags=flags, reasons=reasons)
    checks: list[CapabilityCheck] = [
        CapabilityCheck(
            capability="vision",
            claimed=True,
            proven=True,
            detail="scripted vision probe",
            attempts=1,
            latency_ms=1.0,
        )
    ]
    for flag in CAPABILITY_FLAGS:
        proven = capabilities.flag(flag)
        checks.append(
            CapabilityCheck(
                capability=flag.value,
                claimed=proven,
                proven=proven,
                absent_reason=None
                if proven
                else capabilities.unavailable_reasons[flag.value],
                detail="scripted capability report",
                attempts=1,
                latency_ms=absent_float(AbsentReason.NOT_EXPOSED),
            )
        )
    image_bytes, _, _ = default_probe_image()
    health = AdapterHealth(
        adapter_id=adapter.identity.adapter_id,
        backend_kind=adapter.identity.backend_kind,
        platform="test",
        device="cpu",
        weights_present=True,
        modules_available={},
        loaded=True,
        detail="scripted test adapter",
    )
    digest = hashlib.sha256(
        f"{capabilities.registry_key}:scripted".encode()
    ).hexdigest()[:24]
    return CapabilityProbeReport(
        report_id=f"probe-{digest}",
        status=ProbeStatus.PROBED,
        adapter_id=adapter.identity.adapter_id,
        registry_key=capabilities.registry_key,
        probed_at_ms=0,
        probe_image_sha256=hashlib.sha256(image_bytes).hexdigest(),
        capabilities=capabilities,
        checks=tuple(checks),
        health=health,
    )


class ScriptedAdapter(ModelAdapter):
    """A minimal adapter that returns scripted text and simulated timings.

    Used only for pipeline retry/timeout/truncation tests; its capability report
    is injected so no empirical probe is implied.
    """

    def __init__(
        self,
        outputs: Sequence[str],
        *,
        clock: ManualClock | None = None,
        advance_ms: float = 12.0,
        finish_reason: FinishReason = FinishReason.STOP,
        timeout_on_call: int | None = None,
        preflight_error: ModelAdapterError | None = None,
        flags: Mapping[CapabilityFlag, bool] | None = None,
        adapter_id: str = "scripted:test",
    ) -> None:
        self._outputs = list(outputs)
        self._clock = clock
        self._advance_ms = advance_ms
        self._finish_reason = finish_reason
        self._timeout_on_call = timeout_on_call
        self._preflight_error = preflight_error
        self._calls = 0
        self._flags = dict(flags or {})
        self.requests: list[AdapterRequest] = []
        self._identity = ModelIdentity(
            adapter_id=adapter_id,
            backend_id="scripted",
            backend_kind=BackendKind.REFERENCE_CPU,
            backend_revision="test-r1",
            checkpoint_id="pip/scripted-test",
            checkpoint_revision="1",
            tokenizer_revision="1",
            processor_revision="1",
            chat_template_revision="1",
            dtype=RuntimeDtype.FP32,
            quantization=absent_text(),
        )
        self._capabilities = capabilities_for(self._identity, flags=flags)

    @property
    def identity(self) -> ModelIdentity:
        return self._identity

    @property
    def calls(self) -> int:
        return self._calls

    def capabilities_claim(self) -> ModelCapabilities:
        return self._capabilities

    def report(self) -> CapabilityProbeReport:
        return probe_report_for(self, flags=self._flags)

    def preflight(self) -> AdapterHealth:
        if self._preflight_error is not None:
            raise self._preflight_error
        return AdapterHealth(
            adapter_id=self._identity.adapter_id,
            backend_kind=self._identity.backend_kind,
            platform="test",
            device="cpu",
            weights_present=True,
            modules_available={},
            loaded=True,
            detail="scripted test adapter",
        )

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        self._calls += 1
        self.requests.append(request)
        if self._timeout_on_call == self._calls:
            if self._clock is not None:
                self._clock.advance_ms(1_000)
            raise InferenceTimeoutError(
                timeout_ms=request.timeout_ms,
                elapsed_ms=float(request.timeout_ms + 1),
                stage="generate",
                attempts=self._calls,
                adapter_id=self._identity.adapter_id,
            )
        if self._clock is not None:
            self._clock.advance_ms(self._advance_ms)
        text = self._outputs[min(self._calls - 1, len(self._outputs) - 1)]
        return AdapterResponse(
            request_id=request.request_id,
            raw_text=text,
            finish_reason=self._finish_reason,
            prompt_token_count=absent_int(),
            output_token_count=absent_int(),
            image_token_count=absent_int(),
            thinking_text=absent_text(AbsentReason.NOT_EXPOSED),
            thinking_token_count=absent_int(AbsentReason.NOT_EXPOSED),
            logprobs=absent_list(),
            grammar_applied=request.grammar is not None,
            prefix_continuation_applied=request.assistant_prefix is not None,
            adapter_ms=self._advance_ms,
            prefill_ttft_ms=self._advance_ms * 0.6,
            decode_ms=self._advance_ms * 0.4,
            peak_memory_bytes=absent_int(AbsentReason.NOT_EXPOSED),
            timing_source=TimingSource.SIMULATED,
        )


def scripted_adapter(
    outputs: Sequence[str] | None = None,
    **kwargs: Any,
) -> ScriptedAdapter:
    return ScriptedAdapter(outputs or [valid_action_json()], **kwargs)


def reference_adapter(
    config: ReferenceBackendConfig | None = None,
    clock: ManualClock | None = None,
) -> ReferenceGroundingBackend:
    if clock is None:
        return ReferenceGroundingBackend(config)
    return ReferenceGroundingBackend(config, clock=clock)


__all__ = [
    "ManualClock",
    "ScriptedAdapter",
    "absent_float",
    "absent_int",
    "absent_list",
    "absent_text",
    "capabilities_for",
    "form_observation",
    "form_task",
    "goal_for",
    "probe_report_for",
    "reference_adapter",
    "scripted_adapter",
    "source_from",
    "valid_action_json",
]
