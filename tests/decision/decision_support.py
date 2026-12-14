"""Shared deterministic fixtures for the M2·2 decision-stack unit tests.

Everything here is invented: no desktop, no real model, no evaluator ground
truth. Frames are generated locally with Pillow so pixel tests are reproducible.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

from pip_core.models.grammar import ACTION_SCHEMA, validate_action_document
from pip_core.operator.context import ContextAssembler, ObservationInput
from pip_core.operator.decoding import (
    DecodingCapabilities,
    ScoreUnit,
    SyntaxConfidence,
    ThinkPhase,
    TokenAlternative,
)
from pip_core.operator.ledger import ProgressLedger
from pip_core.operator.protocols import (
    StepHistoryEntry,
    WorldObservation,
    sha256_text,
)
from pip_core.operator.routing import (
    CandidateBatch,
    CandidateCall,
    CandidateProposal,
    CandidateRequest,
    ComputeTier,
    RubricScore,
    SourceIdentity,
)
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionPayload,
    ActionType,
    CoordinateSpace,
    CoordinateTransform,
    DisplayInfo,
    Goal,
    Observation,
    Outcome,
    OutcomeVerdict,
    PerceptionChannel,
    Point,
    Proposal,
    ProposalTarget,
    Region,
    Size,
    TargetPoint,
    TrustLabel,
    WindowInfo,
)


@dataclass
class FakeClock:
    """Deterministic monotonic millisecond clock."""

    now: int = 1_000

    def __call__(self) -> int:
        return self.now

    def advance(self, milliseconds: int = 1) -> int:
        self.now += milliseconds
        return self.now


def absent_text() -> AbsentField[str]:
    return AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str")


def absent_int() -> AbsentField[int]:
    return AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="int")


def absent_float() -> AbsentField[float]:
    return AbsentField[float](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float")


# --------------------------------------------------------------------------- #
# Context
# --------------------------------------------------------------------------- #


def make_context(
    *,
    goal_text: str = "Click the invented Continue control",
    success: str = "The invented form advances",
    run_id: str = "run-decision",
    step_id: str = "step-0001",
    observation_id: str = "obs-0001",
    observation_hash: str | None = None,
    generation: int = 0,
    ax_text: str | None = None,
    ocr_text: str | None = None,
    with_frame: bool = False,
    history_limit: int = 6,
):
    """Assemble a real M2·1 context for decision-stack tests."""

    goal = Goal(
        goal_id="goal-decision",
        text=goal_text,
        success_description=success,
        mode="step",
        created_at_monotonic_ms=0,
    )
    observation_hash = observation_hash or sha256_text(observation_id)
    inputs = [
        ObservationInput(
            observation_id=f"{observation_id}-{index}",
            observation_hash=observation_hash,
            captured_at_ms=index,
            text=f"window=window-1 title='Invented Window' display=display-0 epoch={index}",
            frame_bytes=b"\x89PNG\r\n\x1a\ninvented" if with_frame else None,
            image_token_cost=0,
            ax_text=ax_text,
            ocr_text=ocr_text,
        )
        for index in range(history_limit)
    ]
    return ContextAssembler().assemble(
        run_id=run_id,
        step_id=step_id,
        generation=generation,
        goal=goal,
        ledger=ProgressLedger(),
        observations=inputs,
    )


# --------------------------------------------------------------------------- #
# Frames and world observations
# --------------------------------------------------------------------------- #


def png_frame(
    *,
    width: int = 200,
    height: int = 160,
    background: tuple[int, int, int] = (245, 243, 236),
    rect: tuple[float, float, float, float] | None = None,
    rect_color: tuple[int, int, int] = (165, 60, 18),
) -> bytes:
    """Render one deterministic PNG frame."""

    image = Image.new("RGB", (width, height), background)
    if rect is not None:
        draw = ImageDraw.Draw(image)
        draw.rectangle(rect, fill=rect_color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def make_world_observation(
    *,
    frame_bytes: bytes,
    run_id: str = "run-decision",
    step_id: str = "step-0001",
    observation_id: str = "obs-0001",
    geometry_epoch: int = 0,
    channels: Sequence[PerceptionChannel] = (PerceptionChannel.PIXELS,),
    ax_text: str | None = None,
    ocr_text: str | None = None,
    focused: bool = True,
) -> WorldObservation:
    """Wrap a frame in a valid operator-visible observation."""

    display = DisplayInfo(
        display_id="display-0",
        native_size=Size(width=400.0, height=320.0),
        backing_scale=1.0,
        origin_desktop_points=Point(x=0.0, y=0.0),
        is_primary=True,
    )
    window = WindowInfo(
        window_id="window-1",
        app_bundle_id="com.invented.orbit",
        title="Invented Window",
        bounds_desktop_points=Region(x=0.0, y=0.0, width=200.0, height=160.0),
        is_focused=focused,
        layer=0,
    )
    observation = Observation(
        observation_id=observation_id,
        run_id=run_id,
        step_id=step_id,
        captured_at_monotonic_ms=0,
        geometry_epoch=geometry_epoch,
        displays=[display],
        windows=[window],
        active_display_id="display-0",
        scoped_window_id="window-1",
        crop_region=Region(x=0.0, y=0.0, width=200.0, height=160.0),
        coordinate_transform=CoordinateTransform(
            scale_x=0.5, scale_y=0.5, offset_x=0.0, offset_y=0.0
        ),
        mask_version=absent_text(),
        enabled_perception_channels=list(channels),
        artifact_refs=[],
        trust_label=TrustLabel.UNTRUSTED_SCREEN,
    )
    return WorldObservation(
        observation=observation,
        observation_hash=hashlib.sha256(frame_bytes).hexdigest(),
        frame_bytes=frame_bytes,
        ax_text=ax_text,
        ocr_text=ocr_text,
    )


# --------------------------------------------------------------------------- #
# Proposals, outcomes and history
# --------------------------------------------------------------------------- #


def make_proposal(
    *,
    action_type: ActionType = ActionType.CLICK,
    x: float = 60.0,
    y: float = 40.0,
    generation: int = 0,
    proposal_id: str = "prop-0001",
    run_id: str = "run-decision",
    step_id: str = "step-0001",
    observation_id: str = "obs-0001",
    observation_hash: str | None = None,
    expected: str = "the invented target shows its pressed state",
    text: str = "invented text",
) -> Proposal:
    """Typed proposal for one invented click, type or control action."""

    target = None
    payload = None
    if action_type in {
        ActionType.CLICK,
        ActionType.DOUBLE_CLICK,
        ActionType.RIGHT_CLICK,
        ActionType.MOVE,
        ActionType.SCROLL,
    }:
        target = ProposalTarget(
            coordinates=TargetPoint(
                display_id="display-0",
                space=CoordinateSpace.DESKTOP_POINTS,
                point=Point(x=x, y=y),
            )
        )
    if action_type is ActionType.TYPE_TEXT:
        payload = ActionPayload(
            text=text,
            keys=None,
            duration_ms=absent_int(),
            scroll_dx=absent_float(),
            scroll_dy=absent_float(),
        )
    if action_type is ActionType.WAIT:
        payload = ActionPayload(
            text=absent_text(),
            keys=None,
            duration_ms=200,
            scroll_dx=absent_float(),
            scroll_dy=absent_float(),
        )
    return Proposal(
        proposal_id=proposal_id,
        run_id=run_id,
        step_id=step_id,
        observation_id=observation_id,
        observation_hash=observation_hash or sha256_text(observation_id),
        generation=generation,
        action_type=action_type,
        target=target,
        payload=payload,
        expected_visible_change=expected,
        rationale=absent_text(),
    )


def proposal_for_context(
    context,
    *,
    action_type: ActionType = ActionType.CLICK,
    x: float = 60.0,
    y: float = 40.0,
    generation: int = 0,
    proposal_id: str = "prop-0001",
    expected: str = "the invented target shows its pressed state",
):
    """Proposal that binds exactly the assembled context identity."""

    assert context.current_observation_id is not None
    assert context.current_observation_hash is not None
    return make_proposal(
        action_type=action_type,
        x=x,
        y=y,
        generation=generation,
        proposal_id=proposal_id,
        run_id=context.run_id,
        step_id=context.step_id,
        observation_id=context.current_observation_id,
        observation_hash=context.current_observation_hash,
        expected=expected,
    )


def make_outcome(
    *,
    verdict: OutcomeVerdict = OutcomeVerdict.CONTRADICTED,
    dispatch_id: str | None = "dispatch-0001",
    proposal: Proposal | None = None,
    unresolved: bool | None = None,
    verifier_version: str = "invented-verifier-v1",
) -> Outcome:
    """Outcome with one supporting signal for the requested verdict."""

    proposal = proposal or make_proposal()
    from pip_core.schemas import VerifierSignal, VerifierSignalType

    return Outcome(
        outcome_id="outcome-0001",
        run_id=proposal.run_id,
        step_id=proposal.step_id,
        dispatch_id=(
            AbsentField[str](
                absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
            )
            if dispatch_id is None
            else dispatch_id
        ),
        verdict=verdict,
        verifier_evidence=[
            VerifierSignal(
                signal_id="sig-0001",
                signal_type=VerifierSignalType.PIXEL_DIFF,
                verdict=verdict,
                weight=0.5,
                detail="invented evidence",
                verifier_version=verifier_version,
            )
        ],
        settling_time_ms=4,
        ack_received=True,
        unresolved=(
            verdict is OutcomeVerdict.UNKNOWN if unresolved is None else unresolved
        ),
        before_observation_id=proposal.observation_id,
        after_observation_id=proposal.observation_id,
        human_correction=absent_text(),
        verifier_version=verifier_version,
    )


def make_history_entry(
    *,
    index: int = 1,
    verdict: OutcomeVerdict = OutcomeVerdict.CONTRADICTED,
    action_type: ActionType = ActionType.CLICK,
    target_hash: str | None = None,
    payload_hash: str = "0" * 64,
    observation_hash: str | None = None,
    dispatch_id: str | None = "dispatch-0001",
) -> StepHistoryEntry:
    """One settled step history entry with a stable identity."""

    return StepHistoryEntry(
        step_id=f"step-{index:04d}",
        proposal_id=f"prop-{index:04d}",
        action_type=action_type,
        outcome_verdict=verdict,
        observation_id=f"obs-{index:04d}",
        observation_hash=observation_hash or sha256_text(f"obs-{index:04d}"),
        dispatch_id=dispatch_id,
        target_hash=target_hash or sha256_text(f"target-{index}"),
        payload_hash=payload_hash,
        recorded_at_ms=1_000 + index,
        summary=f"{action_type.value} -> {verdict.value}",
    )


# --------------------------------------------------------------------------- #
# Scripted decoding backend
# --------------------------------------------------------------------------- #


@dataclass
class ScriptedLatticeBackend:
    """Deterministic token lattice over one target action document.

    Each step offers the next chunk of the target and, optionally, a decoy with a
    higher raw score. With the grammar mask active the decoy is filtered; without
    it the greedy pick diverges and the decode fails honestly.
    """

    target: str
    chunk: int = 4
    score: float = 0.9
    decoys: Mapping[int, TokenAlternative] = field(default_factory=dict)
    native_mask: bool = True
    exposed_logprobs: bool = True
    unit: ScoreUnit = ScoreUnit.LOG_PROB
    think_phase: ThinkPhase = field(default_factory=ThinkPhase)
    advance_clock: Callable[[], None] | None = None
    calls: list[int] = field(default_factory=list)

    def capabilities(self) -> DecodingCapabilities:
        return DecodingCapabilities(
            native_grammar_mask=self.native_mask,
            exposed_logprobs=self.exposed_logprobs,
            score_unit=self.unit,
            label="scripted-lattice",
        )

    def think(self, request):  # type: ignore[no-untyped-def]
        del request
        return self.think_phase

    def score_action(
        self, prefix: str, position: int, *, deadline_ms: int
    ) -> Sequence[TokenAlternative]:
        del deadline_ms
        self.calls.append(position)
        if self.advance_clock is not None:
            self.advance_clock()
        if not self.target.startswith(prefix):
            return ()
        if prefix == self.target:
            return (TokenAlternative(token="", score=0.0),)
        end = min(len(self.target), len(prefix) + self.chunk)
        nxt = self.target[len(prefix) : end]
        alternatives = [TokenAlternative(token=nxt, score=self.score)]
        decoy = self.decoys.get(position)
        if decoy is not None:
            alternatives.insert(0, decoy)
        return tuple(alternatives)


# --------------------------------------------------------------------------- #
# Scripted candidate source for routing
# --------------------------------------------------------------------------- #


def make_syntax(
    *,
    probability: float = 0.9,
    available: bool = True,
    masked: bool = True,
    token_count: int = 6,
) -> SyntaxConfidence:
    if not available:
        absent = AbsentField[float](
            absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
        )
        return SyntaxConfidence(
            available=False,
            unit=ScoreUnit.LOGIT,
            grammar_enforced=False,
            token_count=0,
            sequence_logprob=absent,
            mean_token_probability=absent,
            min_token_probability=absent,
            absent_reason=AbsentReason.NOT_EXPOSED,
        )
    import math

    return SyntaxConfidence(
        available=True,
        unit=ScoreUnit.LOG_PROB,
        grammar_enforced=masked,
        token_count=token_count,
        sequence_logprob=math.log(max(probability, 1e-9)) * token_count,
        mean_token_probability=probability,
        min_token_probability=probability,
    )


def make_semantic(*, legal: bool = True, problems: tuple[str, ...] = ()):
    from pip_core.operator.decoding import SemanticAssessment

    return SemanticAssessment(
        schema_valid=True,
        legality_valid=legal,
        problems=problems,
        action_type="click",
    )


def make_candidate(
    *,
    candidate_id: str = "cand-0001",
    target_key: str = "target-a",
    proposal: Proposal | None = None,
    tier: int = 0,
    probability: float = 0.9,
    logprobs: bool = True,
    rubric: RubricScore | None = None,
    failure: object | None = None,
    think_tokens: int = 0,
    thinking_text: str | None = None,
) -> CandidateProposal:
    return CandidateProposal(
        candidate_id=candidate_id,
        tier=ComputeTier(tier),
        implementation="scripted-source",
        proposal=proposal,
        document={"action": "click"} if proposal is not None else None,
        target_key=target_key,
        syntax=make_syntax(probability=probability, available=logprobs),
        semantic=make_semantic() if proposal is not None else None,
        rubric=rubric,
        latency_ms=3,
        thinking_text=thinking_text,
        think_tokens=think_tokens,
        completion_tokens=8,
        failure=failure,  # type: ignore[arg-type]
    )


def make_batch(
    *candidates: CandidateProposal,
    timed_out: bool = False,
    deferral: str | None = None,
    note: str = "",
) -> CandidateBatch:
    return CandidateBatch(
        candidates=tuple(candidates),
        calls=(
            CandidateCall(
                call_id="call-0001",
                tier=candidates[0].tier if candidates else ComputeTier.TIER_0,
                samples=len(candidates) or 1,
                thinking_budget=0,
                max_output_tokens=64,
                latency_ms=3,
                timed_out=timed_out,
                produced=sum(1 for candidate in candidates if candidate.usable),
                failed=sum(1 for candidate in candidates if not candidate.usable),
                note=note,
            ),
        ),
        deferral_question=deferral,
        notes=(note,) if note else (),
    )


DEFAULT_SOURCE_IDENTITY = SourceIdentity(
    source_id="scripted-source",
    revision="v1",
    label="deterministic scripted candidate source",
    exposes_logprobs=True,
    native_grammar_mask=True,
)


@dataclass
class ScriptedCandidateSource:
    """Returns scripted batches in order and records every request."""

    batches: list[CandidateBatch]
    identity: SourceIdentity = DEFAULT_SOURCE_IDENTITY
    requests: list[CandidateRequest] = field(default_factory=list)

    def generate(self, request: CandidateRequest) -> CandidateBatch:
        self.requests.append(request)
        index = min(len(self.requests) - 1, len(self.batches) - 1)
        return self.batches[index]


def no_logprob_identity() -> SourceIdentity:
    return SourceIdentity(
        source_id="restricted-source",
        revision="v1",
        label="capability-restricted source without logprobs",
        exposes_logprobs=False,
        native_grammar_mask=False,
        absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY,
    )


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #


def validate_action_document_ok(document: Mapping[str, object]) -> tuple[str, ...]:
    """Final type/bounds/legality validator used by decoding tests."""

    problems = list(validate_action_document(document))
    action = document.get("action")
    if action not in {item.value for item in ActionType}:
        problems.append(f"unsupported action {action!r}")
    return tuple(problems)


def reject_large_x(limit: float = 50.0):
    """A validator that rejects a numeric bound the grammar cannot prove."""

    def validate(document: Mapping[str, object]) -> tuple[str, ...]:
        problems = list(validate_action_document_ok(document))
        x = document.get("x")
        if isinstance(x, (int, float)) and x > limit:
            problems.append(f"x={x} exceeds the legal bound {limit}")
        return tuple(problems)

    return validate


def action_schema() -> Mapping[str, object]:
    return ACTION_SCHEMA

