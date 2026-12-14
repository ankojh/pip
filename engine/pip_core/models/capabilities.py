"""Startup capability negotiation and *empirical* capability probing.

A backend's advertised capability set is a claim, not evidence. PLAN §04 requires
exact capabilities at startup, and the M1·2 review requirement demands that every
advertised operation is exercised against the real adapter before M2 consumes it.
:func:`probe_adapter_capabilities` therefore runs active probe calls:

* vision (a real image through ``generate``),
* grammar-constrained output,
* assistant-prefix continuation,
* logprob exposure,
* deterministic repeat,
* KV-cache control (measured hit counters),
* exposed thinking tokens, and
* activation/layer hooks.

Any claim the probe cannot prove is forced to ``False`` with an explicit
:class:`~pip_core.schemas.AbsentReason`; the resulting
:class:`CapabilityProbeReport` is stored per backend/checkpoint/dtype revision so a
changed revision cannot reuse a stale report.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from collections.abc import Callable
from enum import StrEnum
from typing import Self

from PIL import Image, ImageDraw
from pydantic import Field, model_validator

from pip_core.models.contracts import (
    AdapterHealth,
    AdapterRequest,
    AdapterResponse,
    GrammarConstraint,
    ImagePayload,
    ImageTokenEstimate,
    ModelAdapter,
    ModelIdentity,
    ReasoningMode,
    Resolution,
    SamplingConfig,
)
from pip_core.models.errors import (
    CapabilityUnavailableError,
    MissingWeightsError,
    ModelAdapterError,
)
from pip_core.models.grammar import PROBE_SCHEMA_JSON, validate_json_instance
from pip_core.schemas import (
    AbsentField,
    AbsentFloat,
    AbsentReason,
    StrictModel,
    is_absent,
)

PROBE_VERSION = "m1.2.capability-probe.v1"
"""Version of the probe procedure. Bump when a probe changes meaning."""

PROBE_TIMEOUT_MS = 30_000


class CapabilityFlag(StrEnum):
    """Boolean operations a checkpoint/backend/dtype may or may not provide."""

    STRUCTURED_OUTPUT_GRAMMAR = "structured_output_grammar"
    EXPOSED_LOGPROBS = "exposed_logprobs"
    ASSISTANT_PREFIX_CONTINUATION = "assistant_prefix_continuation"
    DETERMINISTIC_REPEAT = "deterministic_repeat"
    KV_CACHE_CONTROLS = "kv_cache_controls"
    EXPOSED_THINKING_TOKENS = "exposed_thinking_tokens"
    ACTIVATION_LAYER_HOOKS = "activation_layer_hooks"


CAPABILITY_FLAGS: tuple[CapabilityFlag, ...] = tuple(CapabilityFlag)

_EXTRA_REASON_KEYS: tuple[str, ...] = ("vision_max_resolution", "image_token_estimate")


class ProbeStatus(StrEnum):
    """Whether the probe could run at all."""

    PROBED = "probed"
    UNAVAILABLE = "unavailable"


class CapabilityCheck(StrictModel):
    """One measured probe result. ``proven`` and ``absent_reason`` always agree."""

    capability: str = Field(min_length=1, max_length=64)
    claimed: bool
    proven: bool
    absent_reason: AbsentReason | None = None
    detail: str = Field(min_length=1, max_length=500)
    attempts: int = Field(ge=0, le=8)
    latency_ms: AbsentFloat

    @model_validator(mode="after")
    def _result_is_explained(self) -> Self:
        if self.proven and self.absent_reason is not None:
            raise ValueError("a proven capability cannot carry an absent_reason")
        if self.proven and not self.claimed:
            raise ValueError("a capability that was never claimed cannot be proven")
        if not self.proven and self.absent_reason is None:
            raise ValueError(
                "an unproven/absent capability must carry an explicit absent_reason"
            )
        if self.attempts == 0 and not self.proven:
            raise ValueError("an unproven capability must record at least one attempt")
        return self


class ModelCapabilities(StrictModel):
    """Capabilities of one exact checkpoint/backend/dtype.

    Every ``False`` flag (and every absent resolution/estimate) carries an entry in
    ``unavailable_reasons``, so "unsupported" is never confused with "not checked".
    """

    identity: ModelIdentity
    supports_vision: bool = True
    vision_max_resolution: Resolution | AbsentField[Resolution]
    image_token_estimate: ImageTokenEstimate | AbsentField[ImageTokenEstimate]
    structured_output_grammar: bool
    exposed_logprobs: bool
    assistant_prefix_continuation: bool
    deterministic_repeat: bool
    kv_cache_controls: bool
    exposed_thinking_tokens: bool
    activation_layer_hooks: bool
    unavailable_reasons: dict[str, AbsentReason] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _every_gap_is_explained(self) -> Self:
        known = {flag.value for flag in CAPABILITY_FLAGS} | set(_EXTRA_REASON_KEYS)
        unknown = set(self.unavailable_reasons) - known
        if unknown:
            raise ValueError(f"unavailable_reasons names unknown capabilities: {unknown}")
        for flag in CAPABILITY_FLAGS:
            value = self.flag(flag)
            reason = self.unavailable_reasons.get(flag.value)
            if value and reason is not None:
                raise ValueError(
                    f"capability {flag.value!r} is true but also marked unavailable"
                )
            if not value and reason is None:
                raise ValueError(
                    f"capability {flag.value!r} is false; add an explicit "
                    "unavailable_reasons entry"
                )
        if isinstance(self.vision_max_resolution, AbsentField):
            if "vision_max_resolution" not in self.unavailable_reasons:
                raise ValueError(
                    "an absent vision_max_resolution requires an explicit reason"
                )
        elif "vision_max_resolution" in self.unavailable_reasons:
            raise ValueError(
                "a present vision_max_resolution cannot also be marked unavailable"
            )
        if isinstance(self.image_token_estimate, AbsentField):
            if "image_token_estimate" not in self.unavailable_reasons:
                raise ValueError(
                    "an absent image_token_estimate requires an explicit reason"
                )
        elif "image_token_estimate" in self.unavailable_reasons:
            raise ValueError(
                "a present image_token_estimate cannot also be marked unavailable"
            )
        return self

    @property
    def registry_key(self) -> str:
        """Backend/checkpoint-revision/dtype key for the probe report cache."""

        return self.identity.registry_key

    def flag(self, capability: CapabilityFlag) -> bool:
        """Value of one boolean capability flag."""

        return bool(getattr(self, capability.value))

    def reason_for(self, capability: CapabilityFlag | str) -> AbsentReason | None:
        """Explicit reason a capability is unavailable, or ``None`` when proven."""

        key = capability.value if isinstance(capability, CapabilityFlag) else capability
        return self.unavailable_reasons.get(key)


class CapabilityProbeInput(StrictModel):
    """The exact image/prompt used for probing, retained for reproducibility."""

    image_bytes: bytes = Field(min_length=8, max_length=8 * 1024 * 1024, repr=False)
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width_px: int = Field(ge=1, le=4_096)
    height_px: int = Field(ge=1, le=4_096)
    prompt_text: str = Field(
        default="Name the dominant accent-coloured control and click its centre.",
        min_length=1,
        max_length=2_000,
    )
    max_output_tokens: int = Field(default=128, ge=1, le=1_024)
    timeout_ms: int = Field(default=PROBE_TIMEOUT_MS, ge=1, le=600_000)

    @model_validator(mode="after")
    def _hash_matches(self) -> Self:
        if hashlib.sha256(self.image_bytes).hexdigest() != self.image_sha256:
            raise ValueError("probe image sha256 does not match its bytes")
        return self


class CapabilityProbeReport(StrictModel):
    """Stored evidence that each advertised operation was actually exercised."""

    report_id: str = Field(min_length=1, max_length=64)
    probe_version: str = PROBE_VERSION
    status: ProbeStatus
    adapter_id: str = Field(min_length=1, max_length=128)
    registry_key: str = Field(min_length=1, max_length=512)
    probed_at_ms: int = Field(ge=0)
    probe_image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    capabilities: ModelCapabilities
    checks: tuple[CapabilityCheck, ...] = Field(min_length=1, max_length=32)
    health: AdapterHealth | None = None
    failure_code: str | None = Field(default=None, max_length=64)
    failure_detail: str | None = Field(default=None, max_length=1_000)

    @model_validator(mode="after")
    def _report_matches_its_checks(self) -> Self:
        if self.capabilities.registry_key != self.registry_key:
            raise ValueError("registry_key must match capabilities.identity")
        if self.capabilities.identity.adapter_id != self.adapter_id:
            raise ValueError("adapter_id must match capabilities.identity")
        by_name = {check.capability: check for check in self.checks}
        if len(by_name) != len(self.checks):
            raise ValueError("duplicate capability in probe checks")
        if "vision" not in by_name:
            raise ValueError("a probe report must include the vision check")
        for flag in CAPABILITY_FLAGS:
            check = by_name.get(flag.value)
            if check is None:
                raise ValueError(f"probe report is missing the {flag.value!r} check")
            if self.capabilities.flag(flag) is not check.proven:
                raise ValueError(
                    f"capabilities[{flag.value!r}] disagrees with its probe check"
                )
            if not check.proven and (
                self.capabilities.unavailable_reasons.get(flag.value)
                is not check.absent_reason
            ):
                raise ValueError(
                    f"unavailable reason for {flag.value!r} must match the probe check"
                )
        if self.status is ProbeStatus.PROBED:
            if self.health is None:
                raise ValueError("a probed report must carry adapter health")
            if self.failure_code is not None or self.failure_detail is not None:
                raise ValueError("a probed report cannot carry a failure")
        else:
            if self.health is not None:
                raise ValueError("an unavailable report cannot claim healthy adapter state")
            if not self.failure_detail or not self.failure_code:
                raise ValueError("an unavailable report must explain the failure")
        return self

    @property
    def downgraded_flags(self) -> tuple[CapabilityFlag, ...]:
        """Flags the backend claimed but the probe could not prove."""

        return tuple(
            flag
            for flag in CAPABILITY_FLAGS
            if flag.value in {check.capability for check in self.checks}
            and self.capabilities.flag(flag) is False
            and next(
                check for check in self.checks if check.capability == flag.value
            ).claimed
        )

    def check(self, capability: CapabilityFlag | str) -> CapabilityCheck:
        """One check by name; raises ``KeyError`` when absent."""

        key = capability.value if isinstance(capability, CapabilityFlag) else capability
        for item in self.checks:
            if item.capability == key:
                return item
        raise KeyError(f"no probe check for {key!r}")


class CapabilityReportRegistry:
    """Thread-safe store of probe reports keyed by backend/checkpoint/dtype."""

    def __init__(self) -> None:
        self._reports: dict[str, CapabilityProbeReport] = {}
        self._lock = threading.Lock()

    def register(self, report: CapabilityProbeReport) -> CapabilityProbeReport | None:
        """Store ``report``; returns the previous report for the same key, if any."""

        with self._lock:
            previous = self._reports.get(report.registry_key)
            self._reports[report.registry_key] = report
            return previous

    def get(self, registry_key: str) -> CapabilityProbeReport | None:
        """Report for one key, or ``None``."""

        with self._lock:
            return self._reports.get(registry_key)

    def require(self, registry_key: str) -> CapabilityProbeReport:
        """Report for one key, raising ``KeyError`` when unprobed."""

        report = self.get(registry_key)
        if report is None:
            raise KeyError(f"no capability report for {registry_key!r}")
        return report

    def keys(self) -> tuple[str, ...]:
        """All stored keys, sorted for deterministic iteration."""

        with self._lock:
            return tuple(sorted(self._reports))

    def by_backend(self, backend_id: str) -> tuple[CapabilityProbeReport, ...]:
        """Every stored report for one backend id."""

        with self._lock:
            return tuple(
                report
                for _, report in sorted(self._reports.items())
                if report.capabilities.identity.backend_id == backend_id
            )

    def __len__(self) -> int:
        with self._lock:
            return len(self._reports)


def default_probe_image() -> tuple[bytes, int, int]:
    """A tiny deterministic image with one dominant accent rectangle."""

    width, height = 96, 64
    image = Image.new("RGB", (width, height), (248, 248, 246))
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, 27, 21), fill=(120, 120, 128))
    draw.rectangle((18, 24, 80, 52), fill=(37, 99, 235))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue(), width, height


def default_probe_input() -> CapabilityProbeInput:
    """Fresh default probe input (image bytes are regenerated deterministically)."""

    image_bytes, width, height = default_probe_image()
    return CapabilityProbeInput(
        image_bytes=image_bytes,
        image_sha256=hashlib.sha256(image_bytes).hexdigest(),
        width_px=width,
        height_px=height,
    )


def _absent_reason_for_error(error: ModelAdapterError) -> AbsentReason:
    if isinstance(error, MissingWeightsError):
        return AbsentReason.MISSING_ARTIFACT
    if isinstance(error, CapabilityUnavailableError):
        return error.absent_reason
    return AbsentReason.UNSUPPORTED_CAPABILITY


def _claim_reason(capabilities: ModelCapabilities, capability: CapabilityFlag) -> AbsentReason:
    return capabilities.unavailable_reasons.get(
        capability.value, AbsentReason.UNSUPPORTED_CAPABILITY
    )


def _probe_request(
    adapter: ModelAdapter,
    probe: CapabilityProbeInput,
    *,
    request_id: str,
    reasoning_mode: ReasoningMode = ReasoningMode.DIRECT,
    grammar: GrammarConstraint | None = None,
    assistant_prefix: str | None = None,
    want_logprobs: bool = False,
    want_thinking: bool = False,
    cache_key: str | None = None,
) -> AdapterRequest:
    return AdapterRequest(
        request_id=request_id,
        run_id="probe-run",
        step_id="probe-step",
        observation_id="probe-observation",
        prompt_text=probe.prompt_text,
        images=(
            ImagePayload(
                media_type="image/png",
                width_px=probe.width_px,
                height_px=probe.height_px,
                sha256=probe.image_sha256,
                data=probe.image_bytes,
            ),
        ),
        reasoning_mode=reasoning_mode,
        sampling=SamplingConfig(temperature=0.0, seed=0),
        max_output_tokens=probe.max_output_tokens,
        grammar=grammar,
        assistant_prefix=assistant_prefix,
        want_logprobs=want_logprobs,
        want_thinking=want_thinking,
        cache_key=cache_key,
        timeout_ms=probe.timeout_ms,
    )


def _unavailable_report(
    adapter: ModelAdapter,
    claim: ModelCapabilities,
    error: ModelAdapterError,
    probe: CapabilityProbeInput,
    *,
    probed_at_ms: int,
) -> CapabilityProbeReport:
    derived = _absent_reason_for_error(error)
    checks: list[CapabilityCheck] = [
        CapabilityCheck(
            capability="vision",
            claimed=claim.supports_vision,
            proven=False,
            absent_reason=derived,
            detail=f"preflight failed: {error.code}",
            attempts=1,
            latency_ms=AbsentField[float](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
            ),
        )
    ]
    reasons: dict[str, AbsentReason] = {}
    for flag in CAPABILITY_FLAGS:
        claimed = claim.flag(flag)
        reason = derived if claimed else _claim_reason(claim, flag)
        reasons[flag.value] = reason
        checks.append(
            CapabilityCheck(
                capability=flag.value,
                claimed=claimed,
                proven=False,
                absent_reason=reason,
                detail=f"adapter unavailable: {error.code}",
                attempts=1,
                latency_ms=AbsentField[float](
                    absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
                ),
            )
        )
    vision = claim.vision_max_resolution
    if not isinstance(vision, AbsentField):
        vision = AbsentField[Resolution](
            absent_reason=derived, type_hint="Resolution"
        )
    if isinstance(claim.image_token_estimate, AbsentField):
        image_estimate: ImageTokenEstimate | AbsentField[ImageTokenEstimate] = (
            claim.image_token_estimate
        )
        reasons["image_token_estimate"] = claim.unavailable_reasons.get(
            "image_token_estimate", derived
        )
    else:
        image_estimate = claim.image_token_estimate
    reasons["vision_max_resolution"] = derived
    capabilities = ModelCapabilities(
        identity=claim.identity,
        supports_vision=False,
        vision_max_resolution=vision,
        image_token_estimate=image_estimate,
        **{flag.value: False for flag in CAPABILITY_FLAGS},
        unavailable_reasons=reasons,
    )
    report_id = hashlib.sha256(
        f"{PROBE_VERSION}:{claim.registry_key}:{probe.image_sha256}:unavailable:{error.code}".encode()
    ).hexdigest()[:24]
    return CapabilityProbeReport(
        report_id=f"probe-{report_id}",
        status=ProbeStatus.UNAVAILABLE,
        adapter_id=claim.identity.adapter_id,
        registry_key=claim.registry_key,
        probed_at_ms=probed_at_ms,
        probe_image_sha256=probe.image_sha256,
        capabilities=capabilities,
        checks=tuple(checks),
        health=None,
        failure_code=error.code,
        failure_detail=str(error)[:1_000],
    )


def _probability_probe(
    adapter: ModelAdapter,
    probe: CapabilityProbeInput,
    *,
    clock: Callable[[], float],
) -> CapabilityCheck:
    started = clock()
    request = _probe_request(
        adapter, probe, request_id="probe-logprobs", want_logprobs=True
    )
    try:
        response = adapter.generate(request)
    except ModelAdapterError as error:
        return CapabilityCheck(
            capability=CapabilityFlag.EXPOSED_LOGPROBS.value,
            claimed=True,
            proven=False,
            absent_reason=_absent_reason_for_error(error),
            detail=f"logprob probe failed: {error.code}",
            attempts=1,
            latency_ms=max(0.0, (clock() - started) * 1_000.0),
        )
    latency = max(0.0, (clock() - started) * 1_000.0)
    logprobs = response.logprobs
    if isinstance(logprobs, AbsentField) or not logprobs:
        return CapabilityCheck(
            capability=CapabilityFlag.EXPOSED_LOGPROBS.value,
            claimed=True,
            proven=False,
            absent_reason=AbsentReason.NOT_EXPOSED,
            detail="response carried no logprob vector",
            attempts=1,
            latency_ms=latency,
        )
    if any(entry.logprob > 0.0 for entry in logprobs):
        return CapabilityCheck(
            capability=CapabilityFlag.EXPOSED_LOGPROBS.value,
            claimed=True,
            proven=False,
            absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY,
            detail="logprobs contained a positive value, which is not a probability",
            attempts=1,
            latency_ms=latency,
        )
    return CapabilityCheck(
        capability=CapabilityFlag.EXPOSED_LOGPROBS.value,
        claimed=True,
        proven=True,
        detail=f"received {len(logprobs)} logprob entries",
        attempts=1,
        latency_ms=latency,
    )


def _grammar_probe(
    adapter: ModelAdapter,
    probe: CapabilityProbeInput,
    *,
    clock: Callable[[], float],
) -> CapabilityCheck:
    started = clock()
    grammar = GrammarConstraint(name="capability_probe", schema_text=PROBE_SCHEMA_JSON)
    request = _probe_request(
        adapter, probe, request_id="probe-grammar", grammar=grammar
    )
    try:
        response = adapter.generate(request)
    except ModelAdapterError as error:
        return CapabilityCheck(
            capability=CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR.value,
            claimed=True,
            proven=False,
            absent_reason=_absent_reason_for_error(error),
            detail=f"grammar probe failed: {error.code}",
            attempts=1,
            latency_ms=max(0.0, (clock() - started) * 1_000.0),
        )
    latency = max(0.0, (clock() - started) * 1_000.0)
    problems: list[str] = []
    if not response.grammar_applied:
        problems.append("backend did not report grammar_applied")
    try:
        document = json.loads(response.raw_text)
    except json.JSONDecodeError:
        document = None
        problems.append("output was not JSON")
    if document is not None:
        problems.extend(validate_json_instance(document, json.loads(PROBE_SCHEMA_JSON)))
    if problems:
        return CapabilityCheck(
            capability=CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR.value,
            claimed=True,
            proven=False,
            absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY,
            detail="; ".join(problems)[:500],
            attempts=1,
            latency_ms=latency,
        )
    return CapabilityCheck(
        capability=CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR.value,
        claimed=True,
        proven=True,
        detail="grammar-constrained probe output validated",
        attempts=1,
        latency_ms=latency,
    )


def _prefix_probe(
    adapter: ModelAdapter,
    probe: CapabilityProbeInput,
    *,
    clock: Callable[[], float],
) -> CapabilityCheck:
    started = clock()
    request = _probe_request(
        adapter, probe, request_id="probe-prefix", assistant_prefix="{"
    )
    try:
        response = adapter.generate(request)
    except ModelAdapterError as error:
        return CapabilityCheck(
            capability=CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION.value,
            claimed=True,
            proven=False,
            absent_reason=_absent_reason_for_error(error),
            detail=f"prefix probe failed: {error.code}",
            attempts=1,
            latency_ms=max(0.0, (clock() - started) * 1_000.0),
        )
    latency = max(0.0, (clock() - started) * 1_000.0)
    problems: list[str] = []
    if not response.prefix_continuation_applied:
        problems.append("backend did not report prefix_continuation_applied")
    if not response.raw_text.startswith("{"):
        problems.append("continuation did not retain the assistant prefix")
    if problems:
        return CapabilityCheck(
            capability=CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION.value,
            claimed=True,
            proven=False,
            absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY,
            detail="; ".join(problems)[:500],
            attempts=1,
            latency_ms=latency,
        )
    return CapabilityCheck(
        capability=CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION.value,
        claimed=True,
        proven=True,
        detail="assistant prefix was retained by the continuation",
        attempts=1,
        latency_ms=latency,
    )


def _determinism_probe(
    adapter: ModelAdapter,
    probe: CapabilityProbeInput,
    *,
    clock: Callable[[], float],
) -> CapabilityCheck:
    started = clock()
    outputs: list[AdapterResponse] = []
    try:
        for attempt in (1, 2):
            outputs.append(
                adapter.generate(
                    _probe_request(
                        adapter,
                        probe,
                        request_id=f"probe-determinism-{attempt}",
                    )
                )
            )
    except ModelAdapterError as error:
        return CapabilityCheck(
            capability=CapabilityFlag.DETERMINISTIC_REPEAT.value,
            claimed=True,
            proven=False,
            absent_reason=_absent_reason_for_error(error),
            detail=f"determinism probe failed: {error.code}",
            attempts=len(outputs) + 1,
            latency_ms=max(0.0, (clock() - started) * 1_000.0),
        )
    latency = max(0.0, (clock() - started) * 1_000.0)
    first, second = outputs
    same_text = first.raw_text == second.raw_text
    same_thinking = (
        isinstance(first.thinking_text, AbsentField)
        and isinstance(second.thinking_text, AbsentField)
    ) or (
        not isinstance(first.thinking_text, AbsentField)
        and not isinstance(second.thinking_text, AbsentField)
        and first.thinking_text == second.thinking_text
    )
    if same_text and same_thinking:
        return CapabilityCheck(
            capability=CapabilityFlag.DETERMINISTIC_REPEAT.value,
            claimed=True,
            proven=True,
            detail="two identical greedy requests produced identical output",
            attempts=2,
            latency_ms=latency,
        )
    return CapabilityCheck(
        capability=CapabilityFlag.DETERMINISTIC_REPEAT.value,
        claimed=True,
        proven=False,
        absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY,
        detail="repeated greedy requests produced different output",
        attempts=2,
        latency_ms=latency,
    )


def _kv_cache_probe(
    adapter: ModelAdapter,
    probe: CapabilityProbeInput,
    *,
    clock: Callable[[], float],
) -> CapabilityCheck:
    started = clock()
    try:
        before = adapter.kv_cache_stats()
        adapter.generate(
            _probe_request(
                adapter, probe, request_id="probe-cache-1", cache_key="probe-cache-prefix"
            )
        )
        middle = adapter.kv_cache_stats()
        second = adapter.generate(
            _probe_request(
                adapter, probe, request_id="probe-cache-2", cache_key="probe-cache-prefix"
            )
        )
        after = adapter.kv_cache_stats()
    except ModelAdapterError as error:
        return CapabilityCheck(
            capability=CapabilityFlag.KV_CACHE_CONTROLS.value,
            claimed=True,
            proven=False,
            absent_reason=_absent_reason_for_error(error),
            detail=f"KV cache probe failed: {error.code}",
            attempts=1,
            latency_ms=max(0.0, (clock() - started) * 1_000.0),
        )
    latency = max(0.0, (clock() - started) * 1_000.0)
    cache_hit = second.cache_hit is True
    counters_advanced = after.hits >= middle.hits + 1 and middle.hits >= before.hits
    if cache_hit or counters_advanced:
        return CapabilityCheck(
            capability=CapabilityFlag.KV_CACHE_CONTROLS.value,
            claimed=True,
            proven=True,
            detail=(
                f"cache hit counters {before.hits}->{middle.hits}->{after.hits}; "
                f"second cache_hit={cache_hit}"
            ),
            attempts=2,
            latency_ms=latency,
        )
    return CapabilityCheck(
        capability=CapabilityFlag.KV_CACHE_CONTROLS.value,
        claimed=True,
        proven=False,
        absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY,
        detail="repeated prefix did not register a cache hit",
        attempts=2,
        latency_ms=latency,
    )


def _thinking_probe(
    adapter: ModelAdapter,
    probe: CapabilityProbeInput,
    *,
    clock: Callable[[], float],
) -> CapabilityCheck:
    started = clock()
    request = _probe_request(
        adapter,
        probe,
        request_id="probe-thinking",
        reasoning_mode=ReasoningMode.NATIVE_THINKING,
        want_thinking=True,
    )
    try:
        response = adapter.generate(request)
    except ModelAdapterError as error:
        return CapabilityCheck(
            capability=CapabilityFlag.EXPOSED_THINKING_TOKENS.value,
            claimed=True,
            proven=False,
            absent_reason=_absent_reason_for_error(error),
            detail=f"thinking probe failed: {error.code}",
            attempts=1,
            latency_ms=max(0.0, (clock() - started) * 1_000.0),
        )
    latency = max(0.0, (clock() - started) * 1_000.0)
    if is_absent(response.thinking_text) or not response.thinking_text:
        return CapabilityCheck(
            capability=CapabilityFlag.EXPOSED_THINKING_TOKENS.value,
            claimed=True,
            proven=False,
            absent_reason=AbsentReason.NOT_EXPOSED,
            detail="backend returned no thinking text",
            attempts=1,
            latency_ms=latency,
        )
    if is_absent(response.thinking_token_count):
        return CapabilityCheck(
            capability=CapabilityFlag.EXPOSED_THINKING_TOKENS.value,
            claimed=True,
            proven=False,
            absent_reason=AbsentReason.NOT_EXPOSED,
            detail="backend returned thinking text but no token count",
            attempts=1,
            latency_ms=latency,
        )
    return CapabilityCheck(
        capability=CapabilityFlag.EXPOSED_THINKING_TOKENS.value,
        claimed=True,
        proven=True,
        detail=(
            f"thinking text with an exposed token count "
            f"({response.thinking_token_count})"
        ),
        attempts=1,
        latency_ms=latency,
    )


def _hooks_probe(adapter: ModelAdapter) -> CapabilityCheck:
    try:
        layers = adapter.list_activation_layers()
    except ModelAdapterError as error:
        return CapabilityCheck(
            capability=CapabilityFlag.ACTIVATION_LAYER_HOOKS.value,
            claimed=True,
            proven=False,
            absent_reason=_absent_reason_for_error(error),
            detail=f"activation hook probe failed: {error.code}",
            attempts=1,
            latency_ms=AbsentField[float](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
            ),
        )
    if not layers:
        return CapabilityCheck(
            capability=CapabilityFlag.ACTIVATION_LAYER_HOOKS.value,
            claimed=True,
            proven=False,
            absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY,
            detail="backend exposed no activation layer names",
            attempts=1,
            latency_ms=AbsentField[float](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
            ),
        )
    return CapabilityCheck(
        capability=CapabilityFlag.ACTIVATION_LAYER_HOOKS.value,
        claimed=True,
        proven=True,
        detail=f"{len(layers)} activation layers exposed",
        attempts=1,
        latency_ms=AbsentField[float](
            absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
        ),
    )


def _vision_probe(
    adapter: ModelAdapter,
    probe: CapabilityProbeInput,
    *,
    clock: Callable[[], float],
) -> tuple[CapabilityCheck, AdapterResponse | None]:
    started = clock()
    try:
        response = adapter.generate(
            _probe_request(adapter, probe, request_id="probe-vision")
        )
    except ModelAdapterError as error:
        return (
            CapabilityCheck(
                capability="vision",
                claimed=True,
                proven=False,
                absent_reason=_absent_reason_for_error(error),
                detail=f"vision probe failed: {error.code}",
                attempts=1,
                latency_ms=max(0.0, (clock() - started) * 1_000.0),
            ),
            None,
        )
    latency = max(0.0, (clock() - started) * 1_000.0)
    if not response.raw_text:
        return (
            CapabilityCheck(
                capability="vision",
                claimed=True,
                proven=False,
                absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY,
                detail="vision probe produced no output text",
                attempts=1,
                latency_ms=latency,
            ),
            response,
        )
    return (
        CapabilityCheck(
            capability="vision",
            claimed=True,
            proven=True,
            detail=(
                f"image {probe.width_px}x{probe.height_px} produced "
                f"{len(response.raw_text)} chars"
            ),
            attempts=1,
            latency_ms=latency,
        ),
        response,
    )


def probe_adapter_capabilities(
    adapter: ModelAdapter,
    *,
    probe_input: CapabilityProbeInput | None = None,
    clock: Callable[[], float] = time.perf_counter,
    probed_at_ms: int = 0,
) -> CapabilityProbeReport:
    """Empirically probe every advertised capability of ``adapter``.

    A failed/unavailable preflight yields an all-false report with explicit
    reasons instead of an exception, so startup can render an honest disabled
    state. A failure during an individual probe downgrades that capability only.
    """

    claim = adapter.capabilities_claim()
    if claim.identity != adapter.identity:
        raise ValueError(
            "adapter capabilities identity does not match adapter identity; "
            "a report is only valid for the exact checkpoint/backend revision"
        )
    probe = probe_input if probe_input is not None else default_probe_input()

    try:
        health = adapter.preflight()
    except ModelAdapterError as error:
        return _unavailable_report(
            adapter, claim, error, probe, probed_at_ms=probed_at_ms
        )

    vision_check, base_response = _vision_probe(adapter, probe, clock=clock)
    checks: list[CapabilityCheck] = [vision_check]
    vision_proven = vision_check.proven

    probes: dict[CapabilityFlag, Callable[[], CapabilityCheck]] = {
        CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR: lambda: _grammar_probe(
            adapter, probe, clock=clock
        ),
        CapabilityFlag.EXPOSED_LOGPROBS: lambda: _probability_probe(
            adapter, probe, clock=clock
        ),
        CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION: lambda: _prefix_probe(
            adapter, probe, clock=clock
        ),
        CapabilityFlag.DETERMINISTIC_REPEAT: lambda: _determinism_probe(
            adapter, probe, clock=clock
        ),
        CapabilityFlag.KV_CACHE_CONTROLS: lambda: _kv_cache_probe(
            adapter, probe, clock=clock
        ),
        CapabilityFlag.EXPOSED_THINKING_TOKENS: lambda: _thinking_probe(
            adapter, probe, clock=clock
        ),
        CapabilityFlag.ACTIVATION_LAYER_HOOKS: lambda: _hooks_probe(adapter),
    }

    for flag in CAPABILITY_FLAGS:
        if not claim.flag(flag):
            checks.append(
                CapabilityCheck(
                    capability=flag.value,
                    claimed=False,
                    proven=False,
                    absent_reason=_claim_reason(claim, flag),
                    detail="backend does not advertise this capability",
                    attempts=1,
                    latency_ms=AbsentField[float](
                        absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
                    ),
                )
            )
            continue
        if not vision_proven and flag is not CapabilityFlag.ACTIVATION_LAYER_HOOKS:
            checks.append(
                CapabilityCheck(
                    capability=flag.value,
                    claimed=True,
                    proven=False,
                    absent_reason=vision_check.absent_reason
                    or AbsentReason.UNSUPPORTED_CAPABILITY,
                    detail="vision probe failed, so dependent probes were not run",
                    attempts=1,
                    latency_ms=AbsentField[float](
                        absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
                    ),
                )
            )
            continue
        checks.append(probes[flag]())

    reasons: dict[str, AbsentReason] = {}
    proven: dict[str, bool] = {"vision": vision_proven}
    for check in checks:
        if check.capability == "vision":
            continue
        proven[check.capability] = check.proven
        if not check.proven:
            assert check.absent_reason is not None
            reasons[check.capability] = check.absent_reason

    vision_resolution: Resolution | AbsentField[Resolution]
    if vision_proven and not isinstance(claim.vision_max_resolution, AbsentField):
        vision_resolution = claim.vision_max_resolution
    else:
        vision_resolution = AbsentField[Resolution](
            absent_reason=vision_check.absent_reason
            or claim.unavailable_reasons.get(
                "vision_max_resolution", AbsentReason.UNSUPPORTED_CAPABILITY
            ),
            type_hint="Resolution",
        )
        reasons["vision_max_resolution"] = vision_resolution.absent_reason

    image_estimate: ImageTokenEstimate | AbsentField[ImageTokenEstimate]
    if isinstance(claim.image_token_estimate, AbsentField):
        image_estimate = claim.image_token_estimate
        reasons["image_token_estimate"] = claim.unavailable_reasons.get(
            "image_token_estimate", AbsentReason.NOT_EXPOSED
        )
    else:
        estimate = claim.image_token_estimate
        measured_tokens = (
            None if base_response is None else base_response.image_token_count
        )
        if measured_tokens is not None and not isinstance(measured_tokens, AbsentField):
            estimate = ImageTokenEstimate(
                tokens=measured_tokens,
                method="measured",
                resolution=Resolution(
                    width_px=probe.width_px, height_px=probe.height_px
                ),
                notes=AbsentField[str](
                    absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
                ),
            )
        image_estimate = estimate

    capabilities = ModelCapabilities(
        identity=claim.identity,
        supports_vision=vision_proven,
        vision_max_resolution=vision_resolution,
        image_token_estimate=image_estimate,
        **{
            flag.value: proven.get(flag.value, False)
            for flag in CAPABILITY_FLAGS
        },
        unavailable_reasons=reasons,
    )

    report_digest = hashlib.sha256(
        f"{PROBE_VERSION}:{claim.registry_key}:{probe.image_sha256}:{probed_at_ms}".encode()
    ).hexdigest()[:24]
    return CapabilityProbeReport(
        report_id=f"probe-{report_digest}",
        status=ProbeStatus.PROBED,
        adapter_id=claim.identity.adapter_id,
        registry_key=claim.registry_key,
        probed_at_ms=probed_at_ms,
        probe_image_sha256=probe.image_sha256,
        capabilities=capabilities,
        checks=tuple(checks),
        health=health,
    )


__all__ = [
    "CAPABILITY_FLAGS",
    "PROBE_TIMEOUT_MS",
    "PROBE_VERSION",
    "CapabilityCheck",
    "CapabilityFlag",
    "CapabilityProbeInput",
    "CapabilityProbeReport",
    "CapabilityReportRegistry",
    "ModelCapabilities",
    "ProbeStatus",
    "default_probe_image",
    "default_probe_input",
    "probe_adapter_capabilities",
]
