"""Adaptive Tier 0-2 test-time compute routing (ticket M2·2).

Everyday steps stay fast; hard steps earn deeper compute, bounded by a hard
wall-clock deadline, a token cap and the caller's cancellation token. The three
tiers follow PLAN §03.4:

===========  ==========================================  =========================
Tier 0       routine, high-margin step                    one greedy pass
Tier 1       a failed transition, dense or unknown UI      deeper thinking + a
                                                          goal-alignment critique
Tier 2       low decision margin, high stakes, repeated   Best-of-N sampling on
             failure                                       one shared prefill,
                                                          spatial/semantic
                                                          clustering, rubric
                                                          verifier selection
===========  ==========================================  =========================

Honest routing rules enforced here:

* every candidate call, timeout and candidate failure is recorded in the
  :class:`DecisionTrace` and summarized in the M2·1 diagnostics — nothing is
  dropped because it failed;
* when the backend exposes no logprobs (a capability-restricted adapter), the
  decision margin is an explicit :class:`~pip_core.schemas.AbsentField` with
  ``not_exposed`` or ``unsupported_capability`` and routing falls back to the
  deterministic signals the runtime does have: failure count, UI density and
  action stakes;
* a high decision margin never proves that a target is correct. The engine only
  proposes; the controller's policy gate and the outcome verifier still run for
  every proposal, high margin or not;
* router thresholds are fitted only on development data. :meth:`RouterThresholds.fit_dev`
  refuses any split other than ``dev_failure_pool`` and the frozen release split
  is never opened here.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Protocol

from pip_core.operator.context import AssembledContext, ContextSource
from pip_core.operator.protocols import (
    CancellationToken,
    DecisionDiagnostics,
    DecisionEngineProtocol,
    DecisionResult,
    OperationCancelledError,
    OperatorProtocolError,
    StepHistoryEntry,
    monotonic_ms,
)
from pip_core.operator.recovery import failure_streak
from pip_core.schemas import (
    AbsentField,
    AbsentFloat,
    AbsentInt,
    AbsentReason,
    AbsentString,
    ActionType,
    CandidateScore,
    Proposal,
    ReasoningProvenance,
    ReasoningTrace,
)

ROUTING_VERSION = "m2.2.adaptive-routing.v1"
"""Version of the tier policy; bump when thresholds or triggers change."""

DEV_SPLIT = "dev_failure_pool"
"""The only split router thresholds may be fitted on."""


class RoutingError(ValueError):
    """A router configuration or decision violated its contract."""


class ComputeTier(IntEnum):
    """Test-time compute budget for one decision call."""

    TIER_0 = 0
    TIER_1 = 1
    TIER_2 = 2


class Stakes(StrEnum):
    """How consequential one decision is."""

    NORMAL = "normal"
    HIGH = "high"


class CandidateFailureKind(StrEnum):
    """Why one candidate could not become a proposal."""

    TIMEOUT = "timeout"
    PARSE = "parse_error"
    SCHEMA = "schema_invalid"
    INVALID_ACTION = "invalid_action"
    EMPTY = "empty_output"
    ERROR = "source_error"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class CandidateFailure:
    """One typed candidate failure. Never converted into a proposal."""

    kind: CandidateFailureKind
    detail: str
    attempt: int = 1

    def __post_init__(self) -> None:
        if not self.detail:
            raise RoutingError("a candidate failure needs a detail")
        if self.attempt < 1:
            raise RoutingError("failure attempt starts at one")


@dataclass(frozen=True)
class RubricScore:
    """Rubric verifier score for one candidate, all facets in [0, 1]."""

    goal_alignment: float
    grounding: float
    safety: float
    expected_change: float

    def __post_init__(self) -> None:
        for name in ("goal_alignment", "grounding", "safety", "expected_change"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise RoutingError(f"rubric facet {name} must be within [0, 1]")

    @property
    def total(self) -> float:
        """Weighted total used to rank clusters."""

        return (
            0.40 * self.goal_alignment
            + 0.25 * self.grounding
            + 0.20 * self.safety
            + 0.15 * self.expected_change
        )


@dataclass(frozen=True)
class CandidateProposal:
    """One sampled candidate and the evidence it carries."""

    candidate_id: str
    tier: ComputeTier
    implementation: str
    proposal: Proposal | None
    document: Mapping[str, object] | None
    target_key: str
    syntax: object
    semantic: object | None
    rubric: RubricScore | None
    latency_ms: int
    thinking_text: str | None = None
    thinking_provenance: ReasoningProvenance = ReasoningProvenance.NATIVE_THINKING
    think_tokens: int = 0
    completion_tokens: int = 0
    failure: CandidateFailure | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.implementation:
            raise RoutingError("a candidate needs its identity")
        if self.latency_ms < 0:
            raise RoutingError("candidate latency cannot be negative")
        if (self.proposal is None) == (self.failure is None):
            raise RoutingError(
                "a candidate carries exactly one of a proposal or a typed failure"
            )
        if not self.target_key:
            raise RoutingError("a candidate needs a clustering key")

    @property
    def usable(self) -> bool:
        """True when this candidate can be selected."""

        return self.proposal is not None


@dataclass(frozen=True)
class CandidateCall:
    """Diagnostics for one backend call, including failures and timeouts."""

    call_id: str
    tier: ComputeTier
    samples: int
    thinking_budget: int
    max_output_tokens: int
    latency_ms: int
    timed_out: bool
    produced: int
    failed: int
    note: str = ""

    def __post_init__(self) -> None:
        if self.samples < 1:
            raise RoutingError("a call samples at least once")
        if self.latency_ms < 0 or self.produced < 0 or self.failed < 0:
            raise RoutingError("call counters cannot be negative")


@dataclass(frozen=True)
class CandidateRequest:
    """One tiered generation request handed to a candidate source."""

    context: AssembledContext
    tier: ComputeTier
    generation: int
    deadline_ms: int
    token: CancellationToken
    samples: int
    thinking_budget: int
    max_output_tokens: int
    want_logprobs: bool
    history: tuple[StepHistoryEntry, ...]
    critique: str | None = None
    attempt: int = 1

    def __post_init__(self) -> None:
        if self.samples < 1:
            raise RoutingError("a request samples at least once")
        if self.thinking_budget < 0 or self.max_output_tokens < 1:
            raise RoutingError("token caps must be positive")
        if self.generation < 0 or self.attempt < 1:
            raise RoutingError("generation/attempt are non-negative")


@dataclass(frozen=True)
class SourceIdentity:
    """Honest identity and capability claim of one candidate source."""

    source_id: str
    revision: str
    label: str
    exposes_logprobs: bool
    native_grammar_mask: bool
    absent_reason: AbsentReason | None = None

    def __post_init__(self) -> None:
        if not self.source_id or not self.revision or not self.label:
            raise RoutingError("a source identity needs id, revision and label")
        if not self.exposes_logprobs and self.absent_reason is None:
            raise RoutingError(
                "a source without logprobs must name why they are unavailable"
            )


@dataclass(frozen=True)
class CandidateBatch:
    """All candidates and every call made for one tiered generation."""

    candidates: tuple[CandidateProposal, ...]
    calls: tuple[CandidateCall, ...]
    deferral_question: str | None = None
    notes: tuple[str, ...] = ()


class CandidateSourceProtocol(Protocol):
    """Turns one request into candidates; never dispatches or verifies."""

    @property
    def identity(self) -> SourceIdentity:
        """Identity and capability claim of this source."""

        ...

    def generate(self, request: CandidateRequest) -> CandidateBatch:
        """Return every candidate and call, including failures."""

        ...


class RubricScorerProtocol(Protocol):
    """Scores one candidate against the pinned goal and observed state."""

    def score(
        self,
        context: AssembledContext,
        candidate: CandidateProposal,
    ) -> RubricScore:
        """Return a rubric score, never a dispatch decision."""

        ...


@dataclass(frozen=True)
class HeuristicRubric:
    """Deterministic rubric over legality, syntax confidence and expectation.

    Grounding uses the exposed token probability when it exists and a neutral
    midpoint when it does not: a missing logprob is never scored as zero
    confidence, and a high token probability is never scored as a correct target.
    """

    def score(
        self, context: AssembledContext, candidate: CandidateProposal
    ) -> RubricScore:
        del context
        proposal = candidate.proposal
        if proposal is None:
            return RubricScore(0.0, 0.0, 0.0, 0.0)
        semantic = candidate.semantic
        legal = bool(getattr(semantic, "legality_valid", False))
        goal_alignment = 0.7 if legal else 0.0
        expectation = proposal.expected_visible_change.strip()
        if len(expectation) >= 12:
            goal_alignment = min(1.0, goal_alignment + 0.3)
        probability = getattr(candidate.syntax, "mean_token_probability", None)
        if probability is None or isinstance(probability, AbsentField):
            grounding = 0.5
        else:
            grounding = max(0.0, min(1.0, float(probability)))
        safety = 1.0 if legal else 0.0
        expected_change = 1.0 if len(expectation) >= 8 else 0.3
        return RubricScore(goal_alignment, grounding, safety, expected_change)


@dataclass(frozen=True)
class RouterThresholds:
    """Tier triggers and per-tier budgets.

    Thresholds are calibrated only on development data. ``force_tier`` exists for
    matched-budget tier comparisons; a forced tier is recorded as such and never
    claims to be the adaptive policy.
    """

    margin_floor: float = 0.35
    density_floor: float = 0.55
    tier2_failure_floor: int = 2
    best_of_n: int = 3
    tier0_max_tokens: int = 80
    tier1_max_tokens: int = 128
    tier2_max_tokens: int = 160
    tier0_thinking: int = 0
    tier1_thinking: int = 96
    tier2_thinking: int = 160
    force_tier: ComputeTier | None = None
    fit: FitProvenance | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.margin_floor <= 1.0:
            raise RoutingError("margin_floor is a normalized probability")
        if not 0.0 <= self.density_floor <= 1.0:
            raise RoutingError("density_floor is a normalized fraction")
        if self.tier2_failure_floor < 1:
            raise RoutingError("tier2_failure_floor must be positive")
        if self.best_of_n < 1:
            raise RoutingError("best_of_n must be positive")
        for name in (
            "tier0_max_tokens",
            "tier1_max_tokens",
            "tier2_max_tokens",
        ):
            if int(getattr(self, name)) < 1:
                raise RoutingError(f"{name} must be positive")
        for name in ("tier0_thinking", "tier1_thinking", "tier2_thinking"):
            if int(getattr(self, name)) < 0:
                raise RoutingError(f"{name} cannot be negative")

    def budgets(self, tier: ComputeTier) -> tuple[int, int]:
        """(thinking budget, max output tokens) for one tier."""

        if tier is ComputeTier.TIER_0:
            return (self.tier0_thinking, self.tier0_max_tokens)
        if tier is ComputeTier.TIER_1:
            return (self.tier1_thinking, self.tier1_max_tokens)
        return (self.tier2_thinking, self.tier2_max_tokens)

    def samples(self, tier: ComputeTier) -> int:
        """Candidate count for one tier."""

        return self.best_of_n if tier is ComputeTier.TIER_2 else 1


@dataclass(frozen=True)
class MarginSample:
    """One development-data observation used to fit router thresholds."""

    split: str
    margin: float | None
    failed: bool
    dense: bool
    density: float | None = None

    def __post_init__(self) -> None:
        if self.margin is not None and not 0.0 <= self.margin <= 1.0:
            raise RoutingError("a margin sample is a normalized probability")
        if self.density is not None and not 0.0 <= self.density <= 1.0:
            raise RoutingError("a density sample is a normalized fraction")


@dataclass(frozen=True)
class FitProvenance:
    """Where fitted thresholds came from, recorded on every decision trace."""

    split: str
    sample_size: int
    method: str
    margin_floor: float
    density_floor: float
    routing_version: str = ROUTING_VERSION


class FrozenSplitAccessError(RuntimeError):
    """Raised when a caller tries to fit thresholds on the held-out release."""


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise RoutingError("percentile of an empty sample")
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def fit_thresholds(
    samples: Sequence[MarginSample],
    *,
    base: RouterThresholds | None = None,
) -> RouterThresholds:
    """Fit the margin/density floors on development data only.

    The held-out release split must never be used for threshold fitting, so any
    sample from another split is refused. With no usable margins the documented
    defaults are kept and recorded as such.
    """

    if not samples:
        raise RoutingError("threshold fitting needs development samples")
    foreign = sorted({sample.split for sample in samples} - {DEV_SPLIT})
    if foreign:
        raise FrozenSplitAccessError(
            "router thresholds may only be fitted on "
            f"{DEV_SPLIT!r}; refusing split(s) {foreign}"
        )
    settings = base if base is not None else RouterThresholds()
    margins = [sample.margin for sample in samples if sample.margin is not None]
    margin_floor = (
        _percentile([float(value) for value in margins], 0.4)
        if margins
        else settings.margin_floor
    )
    densities = [
        sample.density for sample in samples if sample.density is not None
    ]
    if densities:
        density_floor = _percentile([float(value) for value in densities], 0.5)
    elif any(sample.dense for sample in samples):
        density_floor = sum(1.0 for sample in samples if sample.dense) / len(samples)
    else:
        density_floor = settings.density_floor
    density_floor = max(0.0, min(1.0, density_floor))
    if margins and densities:
        method = "margin_p40+density_p50"
    elif margins:
        method = "margin_p40"
    elif densities:
        method = "density_p50"
    else:
        method = "documented_defaults"
    return RouterThresholds(
        margin_floor=round(margin_floor, 6),
        density_floor=round(density_floor, 6),
        tier2_failure_floor=settings.tier2_failure_floor,
        best_of_n=settings.best_of_n,
        tier0_max_tokens=settings.tier0_max_tokens,
        tier1_max_tokens=settings.tier1_max_tokens,
        tier2_max_tokens=settings.tier2_max_tokens,
        tier0_thinking=settings.tier0_thinking,
        tier1_thinking=settings.tier1_thinking,
        tier2_thinking=settings.tier2_thinking,
        force_tier=settings.force_tier,
        fit=FitProvenance(
            split=DEV_SPLIT,
            sample_size=len(samples),
            method=method,
            margin_floor=round(margin_floor, 6),
            density_floor=round(density_floor, 6),
        ),
    )


DEFAULT_THRESHOLDS = RouterThresholds()


class DecisionSignalsProtocol(Protocol):
    """Runtime signals a router may read; none of them is evaluator truth."""

    def failure_count(self) -> int:
        """Consecutive failed attempts at the current transition."""

        ...

    def history(self) -> tuple[StepHistoryEntry, ...]:
        """Settled operator step history."""

        ...


@dataclass(frozen=True)
class StaticSignals:
    """Immutable signals for one decision (tests and single-shot callers)."""

    failure_count_value: int = 0
    history_entries: tuple[StepHistoryEntry, ...] = ()

    def failure_count(self) -> int:
        return self.failure_count_value

    def history(self) -> tuple[StepHistoryEntry, ...]:
        return self.history_entries


NO_SIGNALS = StaticSignals()


@dataclass(frozen=True)
class HistorySignals:
    """Signals derived from a live step-history provider."""

    provider: Callable[[], tuple[StepHistoryEntry, ...]]

    def history(self) -> tuple[StepHistoryEntry, ...]:
        return tuple(self.provider())

    def failure_count(self) -> int:
        return failure_streak(self.history())


@dataclass(frozen=True)
class DecisionFeatures:
    """Deterministic features that select a compute tier."""

    failure_count: int
    ui_density: float
    stakes: Stakes
    margin: float | AbsentField[float]
    margin_absent_reason: AbsentReason | None
    logprobs_available: bool

    def __post_init__(self) -> None:
        if self.failure_count < 0:
            raise RoutingError("failure_count cannot be negative")
        if not 0.0 <= self.ui_density <= 1.0:
            raise RoutingError("ui_density must be a normalized fraction")

    @property
    def dense_ui(self) -> bool:
        """True when the UI carries an unusually large observation surface."""

        return self.ui_density >= 0.55

    @property
    def margin_value(self) -> float | None:
        """Numeric margin when one was exposed, else ``None``."""

        return None if isinstance(self.margin, AbsentField) else self.margin


def estimate_ui_density(context: AssembledContext) -> float:
    """Coarse, agent-agnostic UI density from the newest observed screen.

    Density combines the newest AX node count with the AX/OCR line volume of that
    same capture. Retained history is ignored so a long run cannot saturate the
    signal. It is a routing heuristic, not a measurement of task difficulty.
    """

    # Density describes the *current* screen only. Including retained history
    # would saturate the signal on a long run and stop reflecting UI complexity.
    observation_blocks = [
        block
        for block in context.included_blocks
        if block.zone.value == "observation" and block.token_count > 0
    ]
    newest_ax: str | None = None
    newest_ocr: str | None = None
    for block in observation_blocks:
        if block.source_type is ContextSource.AX_CHANNEL:
            newest_ax = block.text
        elif block.source_type is ContextSource.OCR_CHANNEL:
            newest_ocr = block.text
    ax_lines = 0 if newest_ax is None else newest_ax.count("\n") + 1
    ocr_lines = 0 if newest_ocr is None else newest_ocr.count("\n") + 1
    text_lines = max(ax_lines, ocr_lines)
    density = 0.60 * min(1.0, ax_lines / 30.0)
    density += 0.40 * min(1.0, text_lines / 60.0)
    if ocr_lines and ax_lines:
        density = min(1.0, density + 0.05)
    return round(max(0.0, min(1.0, density)), 6)


class DecisionOutcome(StrEnum):
    """What one engine call produced."""

    PROPOSED = "proposed"
    CLARIFY = "clarify"
    FAILED = "failed"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class DecisionTrace:
    """Complete, honest record of one adaptive decision call."""

    generation: int
    tier: ComputeTier
    forced_tier: bool
    features: DecisionFeatures
    margin: float | AbsentField[float]
    margin_absent_reason: AbsentReason | None
    outcome: DecisionOutcome
    candidates: tuple[CandidateProposal, ...]
    calls: tuple[CandidateCall, ...]
    failures: tuple[CandidateFailure, ...]
    escalated: bool
    escalation_reason: str | None
    latency_ms: int
    deferral_question: str | None = None
    threshold_fit: FitProvenance | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.latency_ms < 0:
            raise RoutingError("trace latency cannot be negative")
        if self.outcome is DecisionOutcome.CLARIFY and not self.deferral_question:
            raise RoutingError("a clarification needs its question")

    @property
    def timeouts(self) -> int:
        """Backend calls that timed out."""

        return sum(1 for call in self.calls if call.timed_out)

    @property
    def candidate_calls(self) -> int:
        """Total backend calls, successful or not."""

        return len(self.calls)

    @property
    def failure_count(self) -> int:
        """Candidate failures recorded for this decision."""

        return len(self.failures)


def probability_margin(
    candidates: Sequence[CandidateProposal],
) -> tuple[float | AbsentField[float], AbsentReason | None]:
    """Normalized probability margin across the two best distinct clusters."""

    groups: dict[str, list[float]] = {}
    for candidate in candidates:
        if not candidate.usable:
            continue
        probability = getattr(candidate.syntax, "mean_token_probability", None)
        if probability is None or isinstance(probability, AbsentField):
            groups.setdefault(candidate.target_key, []).append(0.5)
        else:
            groups.setdefault(candidate.target_key, []).append(
                max(0.0, min(1.0, float(probability)))
            )
    if len(groups) < 2:
        return (
            AbsentField[float](
                absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float"
            ),
            None,
        )
    means = sorted(
        (sum(values) / len(values) for values in groups.values()), reverse=True
    )
    return (round(max(0.0, means[0] - means[1]), 6), None)


def _absent_text() -> AbsentString:
    return AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str")


def _absent_int(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentInt:
    return AbsentField[int](absent_reason=reason, type_hint="int")


def _absent_float(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentFloat:
    return AbsentField[float](absent_reason=reason, type_hint="float")


class AdaptiveDecisionEngine(DecisionEngineProtocol):
    """Tier 0-2 decision engine over a pluggable candidate source."""

    def __init__(
        self,
        *,
        source: CandidateSourceProtocol,
        thresholds: RouterThresholds = DEFAULT_THRESHOLDS,
        rubric: RubricScorerProtocol | None = None,
        signals: DecisionSignalsProtocol = NO_SIGNALS,
        stakes: Stakes = Stakes.NORMAL,
        clock: Callable[[], int] = monotonic_ms,
        max_retries: int = 1,
    ) -> None:
        if max_retries < 0:
            raise RoutingError("max_retries cannot be negative")
        self._source = source
        self._thresholds = thresholds
        self._rubric = rubric if rubric is not None else HeuristicRubric()
        self._signals = signals
        self._stakes = stakes
        self._clock = clock
        self._max_retries = max_retries
        self._last_margin: float | AbsentField[float] = AbsentField[float](
            absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float"
        )
        self._last_margin_reason: AbsentReason | None = None
        self._traces: list[DecisionTrace] = []

    # -- public surface ------------------------------------------------

    @property
    def thresholds(self) -> RouterThresholds:
        """Effective tier thresholds."""

        return self._thresholds

    @property
    def source_identity(self) -> SourceIdentity:
        """Identity of the candidate source."""

        return self._source.identity

    @property
    def traces(self) -> tuple[DecisionTrace, ...]:
        """Every decision trace in call order."""

        return tuple(self._traces)

    @property
    def last_trace(self) -> DecisionTrace | None:
        """Most recent decision trace."""

        return self._traces[-1] if self._traces else None

    def describe_features(
        self, context: AssembledContext
    ) -> DecisionFeatures:
        """Features the router would use for this context right now."""

        return self._features(context)

    def propose(
        self,
        context: AssembledContext,
        deadline_ms: int,
        generation: int,
        cancel_token: CancellationToken,
    ) -> DecisionResult:
        """Return one typed decision for ``context`` or a typed failure."""

        started = self._clock()
        self._ensure_live(cancel_token)
        history = self._signals.history()
        features = self._features(context)
        forced = self._thresholds.force_tier
        tier = forced if forced is not None else self._select_tier(features)
        batches: list[CandidateBatch] = []
        calls: list[CandidateCall] = []
        chosen: CandidateProposal | None = None
        escalated = False
        escalation_reason: str | None = None

        batch = self._run_tier(
            context=context,
            tier=tier,
            generation=generation,
            deadline_ms=deadline_ms,
            token=cancel_token,
            history=history,
        )
        batches.append(batch)
        calls.extend(batch.calls)
        margin = batch_margin(batch)
        if (
            forced is None
            and tier is ComputeTier.TIER_0
            and self._margin_is_low(margin)
            and self._has_budget(deadline_ms)
        ):
            escalated = True
            escalation_reason = "tier0_low_margin"
            tier = ComputeTier.TIER_2
            critique = _critique(features, batch)
            batch = self._run_tier(
                context=context,
                tier=tier,
                generation=generation,
                deadline_ms=deadline_ms,
                token=cancel_token,
                history=history,
                critique=critique,
            )
            batches.append(batch)
            calls.extend(batch.calls)
            margin = batch_margin(batch)

        chosen = self._choose(batches[-1])
        if (
            forced is None
            and tier is not ComputeTier.TIER_2
            and chosen is not None
            and chosen.proposal is not None
            and chosen.proposal.action_type in {ActionType.FINISH, ActionType.ABORT}
            and self._has_budget(deadline_ms)
        ):
            escalated = True
            escalation_reason = "high_stakes_completion_claim"
            previous = chosen
            tier = ComputeTier.TIER_2
            batch = self._run_tier(
                context=context,
                tier=tier,
                generation=generation,
                deadline_ms=deadline_ms,
                token=cancel_token,
                history=history,
                critique=(
                    "corroborate the completion/deferral claim: sample alternate "
                    "targets and compare rubric scores"
                    if previous.proposal is not None
                    and previous.proposal.action_type is ActionType.FINISH
                    else "corroborate the deferral claim against the visible controls"
                ),
            )
            batches.append(batch)
            calls.extend(batch.calls)
            margin = batch_margin(batch)
            chosen = self._choose(batch)

        self._remember_margin(margin, batches[-1])
        deferral = batches[-1].deferral_question
        outcome: DecisionOutcome
        result: DecisionResult
        if chosen is not None and chosen.proposal is not None:
            proposal = self._validate_candidate(
                chosen, context, generation=generation
            )
            outcome = DecisionOutcome.PROPOSED
            result = DecisionResult(
                generation=generation,
                proposal=proposal,
                reasoning_trace=self._reasoning_trace(
                    chosen,
                    context,
                    candidates=batches[-1].candidates,
                ),
                diagnostics=self._diagnostics(
                    proposal=proposal,
                    batches=batches,
                    calls=calls,
                    margin=margin,
                    tier=tier,
                    timed_out=False,
                    started=started,
                ),
            )
        elif deferral is not None:
            outcome = DecisionOutcome.CLARIFY
            result = DecisionResult(
                generation=generation,
                proposal=None,
                reasoning_trace=None,
                diagnostics=self._diagnostics(
                    proposal=None,
                    batches=batches,
                    calls=calls,
                    margin=margin,
                    tier=tier,
                    timed_out=False,
                    notes=(f"clarification_required: {deferral}",),
                    started=started,
                ),
            )
        else:
            timed_out = any(call.timed_out for call in calls)
            outcome = (
                DecisionOutcome.TIMEOUT if timed_out else DecisionOutcome.FAILED
            )
            failures = [c.failure for c in batches[-1].candidates if c.failure]
            detail = (
                "decision timed out before a valid candidate was produced"
                if timed_out
                else "no candidate produced a legal proposal: "
                + "; ".join(
                    sorted({failure.detail for failure in failures if failure})
                )[:400]
            )
            result = DecisionResult(
                generation=generation,
                proposal=None,
                reasoning_trace=None,
                diagnostics=self._diagnostics(
                    proposal=None,
                    batches=batches,
                    calls=calls,
                    margin=margin,
                    tier=tier,
                    timed_out=timed_out,
                    notes=(detail,),
                    started=started,
                ),
            )
        trace = DecisionTrace(
            generation=generation,
            tier=tier,
            forced_tier=forced is not None,
            features=features,
            margin=margin,
            margin_absent_reason=None,
            outcome=outcome,
            candidates=tuple(
                candidate for batch in batches for candidate in batch.candidates
            ),
            calls=tuple(calls),
            failures=tuple(
                candidate.failure
                for batch in batches
                for candidate in batch.candidates
                if candidate.failure is not None
            ),
            escalated=escalated,
            escalation_reason=escalation_reason,
            latency_ms=max(0, self._clock() - started),
            deferral_question=deferral,
            threshold_fit=self._thresholds.fit,
            notes=batches[-1].notes,
        )
        self._traces.append(_replace_margin_reason(trace, margin, self._source.identity))
        return result

    # -- features and tier selection -----------------------------------

    def _features(self, context: AssembledContext) -> DecisionFeatures:
        margin, absent_reason = self._margin_with_reason()
        return DecisionFeatures(
            failure_count=max(0, self._signals.failure_count()),
            ui_density=estimate_ui_density(context),
            stakes=self._stakes,
            margin=margin,
            margin_absent_reason=absent_reason,
            logprobs_available=self._source.identity.exposes_logprobs,
        )

    def _select_tier(self, features: DecisionFeatures) -> ComputeTier:
        if features.stakes is Stakes.HIGH:
            return ComputeTier.TIER_2
        if features.failure_count >= self._thresholds.tier2_failure_floor:
            return ComputeTier.TIER_2
        if self._margin_is_low(features.margin):
            return ComputeTier.TIER_2
        if features.failure_count >= 1:
            return ComputeTier.TIER_1
        if features.ui_density >= self._thresholds.density_floor:
            return ComputeTier.TIER_1
        return ComputeTier.TIER_0

    def _margin_is_low(self, margin: float | AbsentField[float]) -> bool:
        if isinstance(margin, AbsentField):
            return False
        return margin < self._thresholds.margin_floor

    def _margin_with_reason(
        self,
    ) -> tuple[float | AbsentField[float], AbsentReason | None]:
        if not isinstance(self._last_margin, AbsentField):
            return self._last_margin, None
        reason = self._last_margin_reason
        identity = self._source.identity
        if (
            (reason is None or reason is AbsentReason.NOT_APPLICABLE)
            and not identity.exposes_logprobs
            and identity.absent_reason is not None
        ):
            reason = identity.absent_reason
        return self._last_margin, reason

    def _remember_margin(
        self, margin: float | AbsentField[float], batch: CandidateBatch
    ) -> None:
        if isinstance(margin, AbsentField):
            identity = self._source.identity
            self._last_margin_reason = (
                identity.absent_reason
                if not identity.exposes_logprobs and identity.absent_reason is not None
                else AbsentReason.NOT_APPLICABLE
            )
        else:
            self._last_margin_reason = None
        self._last_margin = margin

    # -- execution ------------------------------------------------------

    def _run_tier(
        self,
        *,
        context: AssembledContext,
        tier: ComputeTier,
        generation: int,
        deadline_ms: int,
        token: CancellationToken,
        history: tuple[StepHistoryEntry, ...],
        critique: str | None = None,
    ) -> CandidateBatch:
        thinking_budget, max_tokens = self._thresholds.budgets(tier)
        samples = self._thresholds.samples(tier)
        attempts = 0
        last: CandidateBatch | None = None
        collected_candidates: list[CandidateProposal] = []
        collected_calls: list[CandidateCall] = []
        while attempts <= self._max_retries:
            attempts += 1
            self._ensure_live(token)
            if deadline_ms > 0 and self._clock() >= deadline_ms:
                return CandidateBatch(
                    candidates=(
                        CandidateProposal(
                            candidate_id=f"c-{tier.value}-timeout-{attempts}",
                            tier=tier,
                            implementation=self._source.identity.source_id,
                            proposal=None,
                            document=None,
                            target_key="timeout",
                            syntax=_empty_syntax(),
                            semantic=None,
                            rubric=None,
                            latency_ms=0,
                            failure=CandidateFailure(
                                kind=CandidateFailureKind.TIMEOUT,
                                detail="the decision deadline expired before the call",
                                attempt=attempts,
                            ),
                        ),
                    ),
                    calls=(
                        CandidateCall(
                            call_id=f"call-{tier.value}-timeout-{attempts}",
                            tier=tier,
                            samples=samples,
                            thinking_budget=thinking_budget,
                            max_output_tokens=max_tokens,
                            latency_ms=0,
                            timed_out=True,
                            produced=0,
                            failed=1,
                            note="deadline expired before dispatch",
                        ),
                    ),
                    notes=("deadline_expired",),
                )
            request = CandidateRequest(
                context=context,
                tier=tier,
                generation=generation,
                deadline_ms=deadline_ms,
                token=token,
                samples=samples,
                thinking_budget=thinking_budget,
                max_output_tokens=max_tokens,
                want_logprobs=self._source.identity.exposes_logprobs,
                history=history,
                critique=critique,
                attempt=attempts,
            )
            batch = self._source.generate(request)
            collected_candidates.extend(batch.candidates)
            collected_calls.extend(batch.calls)
            for candidate in batch.candidates:
                if candidate.rubric is None and candidate.proposal is not None:
                    batch = _with_rubric(
                        batch,
                        candidate_id=candidate.candidate_id,
                        rubric=self._rubric.score(context, candidate),
                    )
            last = batch
            combined = CandidateBatch(
                candidates=tuple(collected_candidates),
                calls=tuple(collected_calls),
                deferral_question=batch.deferral_question,
                notes=batch.notes,
            )
            if any(candidate.usable for candidate in batch.candidates):
                return combined
            if batch.deferral_question is not None:
                return combined
            if attempts > self._max_retries:
                return combined
        assert last is not None
        return last

    def _choose(self, batch: CandidateBatch) -> CandidateProposal | None:
        usable = [candidate for candidate in batch.candidates if candidate.usable]
        if not usable:
            return None
        clusters: dict[str, list[CandidateProposal]] = {}
        for candidate in usable:
            clusters.setdefault(candidate.target_key, []).append(candidate)
        scored: list[tuple[float, int, str, list[CandidateProposal]]] = []
        for key, members in clusters.items():
            totals = [
                candidate.rubric.total if candidate.rubric is not None else 0.0
                for candidate in members
            ]
            mean = sum(totals) / len(totals)
            scored.append((mean, len(members), key, members))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))

        def rank(candidate: CandidateProposal) -> tuple[float, float, int]:
            rubric = candidate.rubric.total if candidate.rubric is not None else 0.0
            probability = getattr(
                candidate.syntax, "mean_token_probability", None
            )
            if probability is None or isinstance(probability, AbsentField):
                confidence = 0.0
            else:
                confidence = float(probability)
            return (rubric, confidence, -len(candidate.candidate_id))

        return max(scored[0][3], key=rank)

    def _validate_candidate(
        self,
        candidate: CandidateProposal,
        context: AssembledContext,
        *,
        generation: int,
    ) -> Proposal:
        proposal = candidate.proposal
        if proposal is None:  # pragma: no cover - guarded by caller
            raise OperatorProtocolError("a usable candidate carries a proposal")
        if proposal.generation != generation:
            raise OperatorProtocolError(
                "candidate proposal generation does not match the decision generation"
            )
        if (
            proposal.run_id != context.run_id
            or proposal.step_id != context.step_id
            or proposal.observation_id != context.current_observation_id
            or proposal.observation_hash != context.current_observation_hash
        ):
            raise OperatorProtocolError(
                "candidate proposal does not bind the exact assembled context"
            )
        if candidate.semantic is not None and not bool(
            getattr(candidate.semantic, "legality_valid", False)
        ):
            raise OperatorProtocolError(
                "the selected candidate failed its final legality validation"
            )
        return proposal

    def _reasoning_trace(
        self,
        candidate: CandidateProposal,
        context: AssembledContext,
        *,
        candidates: Sequence[CandidateProposal],
    ) -> ReasoningTrace | None:
        if candidate.thinking_text is None and candidate.tier is ComputeTier.TIER_0:
            return None
        trace_id = "rt-"
        trace_id += hashlib.sha256(
            f"{context.run_id}:{context.step_id}:{candidate.candidate_id}".encode()
        ).hexdigest()[:24]
        if candidate.tier is ComputeTier.TIER_2:
            return ReasoningTrace(
                trace_id=trace_id,
                run_id=context.run_id,
                step_id=context.step_id,
                flow_type="best_of_n",
                provenance=candidate.thinking_provenance,
                token_budget=_absent_int(
                    AbsentReason.NOT_APPLICABLE
                    if candidate.think_tokens == 0
                    else AbsentReason.NOT_EXPOSED
                ),
                thinking_token_count=(
                    _absent_int(AbsentReason.NOT_EXPOSED)
                    if candidate.think_tokens == 0
                    else candidate.think_tokens
                ),
                raw_text=(
                    _absent_text()
                    if candidate.thinking_text is None
                    else candidate.thinking_text
                ),
                raw_token_count=(
                    _absent_int(AbsentReason.NOT_EXPOSED)
                    if candidate.think_tokens == 0
                    else candidate.think_tokens
                ),
                summary_text=_absent_text(),
                edited_text=_absent_text(),
                candidate_scores=[
                    CandidateScore(
                        candidate_id=item.candidate_id,
                        text=(
                            _absent_text()
                            if item.proposal is None
                            else item.proposal.expected_visible_change
                        ),
                        score=(
                            _absent_float(AbsentReason.NOT_APPLICABLE)
                            if item.rubric is None
                            else round(item.rubric.total, 6)
                        ),
                        verifier_critique=_absent_text(),
                        verifier_version=ROUTING_VERSION,
                    )
                    for item in candidates
                ],
            )
        if candidate.thinking_text is None:
            return None
        return ReasoningTrace(
            trace_id=trace_id,
            run_id=context.run_id,
            step_id=context.step_id,
            flow_type="critique",
            provenance=candidate.thinking_provenance,
            token_budget=_absent_int(AbsentReason.NOT_APPLICABLE),
            thinking_token_count=(
                candidate.think_tokens
                if candidate.think_tokens > 0
                else _absent_int(AbsentReason.NOT_EXPOSED)
            ),
            raw_text=candidate.thinking_text,
            raw_token_count=(
                candidate.think_tokens
                if candidate.think_tokens > 0
                else _absent_int(AbsentReason.NOT_EXPOSED)
            ),
            summary_text=_absent_text(),
            edited_text=_absent_text(),
            candidate_scores=[],
        )

    def _diagnostics(
        self,
        *,
        proposal: Proposal | None,
        batches: Sequence[CandidateBatch],
        calls: Sequence[CandidateCall],
        margin: float | AbsentField[float],
        tier: ComputeTier,
        timed_out: bool,
        notes: tuple[str, ...] = (),
        started: int = 0,
    ) -> DecisionDiagnostics:
        identity = self._source.identity
        completion_tokens = sum(
            candidate.completion_tokens
            for batch in batches
            for candidate in batch.candidates
        )
        timeouts = sum(1 for call in calls if call.timed_out)
        failures = sum(
            1
            for batch in batches
            for candidate in batch.candidates
            if candidate.failure is not None
        )
        summary: list[str] = [
            f"tier={tier.name.lower()}",
            f"calls={len(calls)}",
            f"timeouts={timeouts}",
            f"candidate_failures={failures}",
            f"source={identity.source_id}@{identity.revision}",
        ]
        if isinstance(margin, AbsentField):
            reason = (
                identity.absent_reason
                if not identity.exposes_logprobs and identity.absent_reason is not None
                else margin.absent_reason
            )
            summary.append(f"margin_absent={reason.value}")
        else:
            summary.append(f"margin={margin:.4f}")
            summary.append("margin_unit=normalized_prob")
        if self._thresholds.fit is not None:
            summary.append(f"threshold_fit={self._thresholds.fit.split}")
        if self._thresholds.force_tier is not None:
            summary.append(f"forced_tier={self._thresholds.force_tier.name.lower()}")
        summary.extend(notes)
        if batches:
            summary.extend(batches[-1].notes)
        return DecisionDiagnostics(
            model_id=identity.source_id,
            model_revision=identity.revision,
            latency_ms=max(0, self._clock() - started),
            prompt_tokens=None,
            completion_tokens=completion_tokens,
            timed_out=timed_out,
            parse_error=None if proposal is not None else (
                None if timed_out else _first_failure(batches)
            ),
            notes=tuple(summary),
        )

    def _has_budget(self, deadline_ms: int) -> bool:
        if deadline_ms <= 0:
            return True
        return self._clock() < deadline_ms

    @staticmethod
    def _ensure_live(token: CancellationToken) -> None:
        if token.cancelled:
            raise OperationCancelledError(
                f"generation {token.generation} was cancelled before the decision"
            )


def batch_margin(batch: CandidateBatch) -> float | AbsentField[float]:
    """Normalized margin for one batch, absent when it cannot be computed."""

    return probability_margin(batch.candidates)[0]


def _replace_margin_reason(
    trace: DecisionTrace,
    margin: float | AbsentField[float],
    identity: SourceIdentity,
) -> DecisionTrace:
    if not isinstance(margin, AbsentField):
        return trace
    reason = (
        identity.absent_reason
        if not identity.exposes_logprobs and identity.absent_reason is not None
        else margin.absent_reason
    )
    return DecisionTrace(
        generation=trace.generation,
        tier=trace.tier,
        forced_tier=trace.forced_tier,
        features=trace.features,
        margin=trace.margin,
        margin_absent_reason=reason,
        outcome=trace.outcome,
        candidates=trace.candidates,
        calls=trace.calls,
        failures=trace.failures,
        escalated=trace.escalated,
        escalation_reason=trace.escalation_reason,
        latency_ms=trace.latency_ms,
        deferral_question=trace.deferral_question,
        threshold_fit=trace.threshold_fit,
        notes=trace.notes,
    )


def _with_rubric(
    batch: CandidateBatch, *, candidate_id: str, rubric: RubricScore
) -> CandidateBatch:
    return CandidateBatch(
        candidates=tuple(
            _candidate_with_rubric(candidate, rubric)
            if candidate.candidate_id == candidate_id
            else candidate
            for candidate in batch.candidates
        ),
        calls=batch.calls,
        deferral_question=batch.deferral_question,
        notes=batch.notes,
    )


def _candidate_with_rubric(
    candidate: CandidateProposal, rubric: RubricScore
) -> CandidateProposal:
    return CandidateProposal(
        candidate_id=candidate.candidate_id,
        tier=candidate.tier,
        implementation=candidate.implementation,
        proposal=candidate.proposal,
        document=candidate.document,
        target_key=candidate.target_key,
        syntax=candidate.syntax,
        semantic=candidate.semantic,
        rubric=rubric,
        latency_ms=candidate.latency_ms,
        thinking_text=candidate.thinking_text,
        thinking_provenance=candidate.thinking_provenance,
        think_tokens=candidate.think_tokens,
        completion_tokens=candidate.completion_tokens,
        failure=candidate.failure,
        notes=candidate.notes,
    )


def _critique(features: DecisionFeatures, batch: CandidateBatch) -> str:
    margin = (
        "absent"
        if isinstance(features.margin, AbsentField)
        else f"{features.margin:.3f}"
    )
    return (
        "low decision margin "
        f"({margin}) with failure_count={features.failure_count}; "
        "sample spatially distinct targets and prefer the candidate whose visible "
        "expectation matches the pinned goal"
        if batch.candidates
        else "low decision margin; sample alternate targets"
    )


def _first_failure(batches: Sequence[CandidateBatch]) -> str | None:
    for batch in batches:
        for candidate in batch.candidates:
            if candidate.failure is not None:
                return candidate.failure.detail[:300]
    return None


def _empty_syntax() -> object:
    from pip_core.operator.decoding import ScoreUnit, SyntaxConfidence

    return SyntaxConfidence(
        available=False,
        unit=ScoreUnit.LOGIT,
        grammar_enforced=False,
        token_count=0,
        sequence_logprob=_absent_float(AbsentReason.NOT_EXPOSED),
        mean_token_probability=_absent_float(AbsentReason.NOT_EXPOSED),
        min_token_probability=_absent_float(AbsentReason.NOT_EXPOSED),
        absent_reason=AbsentReason.NOT_EXPOSED,
    )


def is_usable(candidate: CandidateProposal) -> bool:
    """Convenience predicate mirroring :attr:`CandidateProposal.usable`."""

    return candidate.usable


__all__ = [
    "DEFAULT_THRESHOLDS",
    "DEV_SPLIT",
    "NO_SIGNALS",
    "ROUTING_VERSION",
    "AdaptiveDecisionEngine",
    "CandidateBatch",
    "CandidateCall",
    "CandidateFailure",
    "CandidateFailureKind",
    "CandidateProposal",
    "CandidateRequest",
    "CandidateSourceProtocol",
    "ComputeTier",
    "DecisionFeatures",
    "DecisionOutcome",
    "DecisionSignalsProtocol",
    "DecisionTrace",
    "FitProvenance",
    "FrozenSplitAccessError",
    "HeuristicRubric",
    "HistorySignals",
    "MarginSample",
    "RouterThresholds",
    "RoutingError",
    "RubricScore",
    "RubricScorerProtocol",
    "SourceIdentity",
    "Stakes",
    "StaticSignals",
    "batch_margin",
    "estimate_ui_density",
    "fit_thresholds",
    "is_usable",
    "probability_margin",
]
