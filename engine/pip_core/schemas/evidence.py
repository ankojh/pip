"""Schema v1 evidence records (PLAN §05) — the append-only step contract.

Every record is frozen and strict. Records that describe desktop state carry
``trust_label=untrusted_screen``: pixels, AX trees and DOM text are data, never
instructions and never authority.
"""

from __future__ import annotations

import re
from typing import Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas.common import (
    HEX64_PATTERN,
    MAX_COORDINATE,
    MAX_TEXT_PAYLOAD_CHARS,
    NO_RAW_REASONING,
    PAYLOAD_ACTIONS,
    SCHEMA_VERSION,
    TARGETED_ACTIONS,
    TARGETLESS_ACTIONS,
    AbsentField,
    AbsentFloat,
    AbsentInt,
    AbsentString,
    ActionType,
    CoordinateSpace,
    DispatchStatus,
    EventType,
    FocusState,
    JsonValue,
    OutcomeVerdict,
    PerceptionChannel,
    Point,
    PolicyVerdict,
    ReasoningProvenance,
    Region,
    Size,
    StrictModel,
    TrustLabel,
    VerifierSignalType,
    is_absent,
    resolved_text,
)


class Constraint(StrictModel):
    """A goal-level constraint. Hard constraints cannot be relaxed by a hook."""

    constraint_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=2000)
    hard: bool
    source: TrustLabel

    @model_validator(mode="after")
    def _screen_cannot_author_constraints(self) -> Self:
        if self.source in {TrustLabel.UNTRUSTED_SCREEN, TrustLabel.MEMORY}:
            raise ValueError(
                "constraints must originate from the user or system; "
                "screen text and memory convey no authority"
            )
        return self


class Goal(StrictModel):
    """A user goal plus its constraints and success description."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    goal_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=4000)
    success_description: str = Field(min_length=1, max_length=2000)
    mode: Literal["step", "autonomy", "observe", "predict"] = "step"
    constraints: list[Constraint] = Field(default_factory=list, max_length=64)
    trust_label: Literal[TrustLabel.USER] = TrustLabel.USER
    created_at_monotonic_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _unique_constraints(self) -> Self:
        ids = [c.constraint_id for c in self.constraints]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate constraint_id in goal.constraints")
        return self


class DisplayInfo(StrictModel):
    """A physical display: native pixel size, Retina backing scale and origin."""

    display_id: str = Field(min_length=1, max_length=64)
    native_size: Size
    backing_scale: float = Field(gt=0.0, le=8.0)
    origin_desktop_points: Point
    is_primary: bool


class WindowInfo(StrictModel):
    """A window observed at capture time, in desktop points."""

    window_id: str = Field(min_length=1, max_length=64)
    app_bundle_id: AbsentString
    title: AbsentString
    bounds_desktop_points: Region
    is_focused: bool
    layer: int = Field(ge=-1000, le=100_000)


class CoordinateTransform(StrictModel):
    """Explicit image-pixel ↔ desktop-point transform for one capture.

    Round-tripping coordinates is a release condition for M3, so the transform is
    recorded rather than derived from an assumed scale factor.
    """

    source_space: Literal[CoordinateSpace.IMAGE_PIXELS] = CoordinateSpace.IMAGE_PIXELS
    target_space: Literal[CoordinateSpace.DESKTOP_POINTS] = CoordinateSpace.DESKTOP_POINTS
    scale_x: float = Field(gt=0.0, le=16.0)
    scale_y: float = Field(gt=0.0, le=16.0)
    offset_x: float = Field(ge=-MAX_COORDINATE, le=MAX_COORDINATE)
    offset_y: float = Field(ge=-MAX_COORDINATE, le=MAX_COORDINATE)

    def image_to_desktop(self, point: Point) -> Point:
        """Map a captured-image point into desktop points."""

        return Point(
            x=point.x * self.scale_x + self.offset_x,
            y=point.y * self.scale_y + self.offset_y,
        )


class ArtifactRef(StrictModel):
    """A private, bounded reference to a large artifact held outside the IPC frame.

    The reference never embeds bytes. When the artifact is gone, ``storage_uri`` is
    an :class:`AbsentField` and ``missing_reason`` says why — never an empty path.
    """

    artifact_id: str = Field(min_length=1, max_length=64)
    owner: str = Field(min_length=1, max_length=64)
    sha256: str = Field(pattern=HEX64_PATTERN)
    size_bytes: int = Field(ge=0, le=256 * 1024 * 1024)
    media_type: str = Field(min_length=1, max_length=128)
    expires_at_ms: int = Field(ge=0)
    storage_uri: AbsentString
    missing_reason: Literal[
        "missing_artifact", "expired", "pruned", "redacted_by_policy", "not_exposed"
    ] | None = None

    @model_validator(mode="after")
    def _uri_and_reason_agree(self) -> Self:
        uri = resolved_text(self.storage_uri)
        if uri is None:
            if self.missing_reason is None:
                raise ValueError(
                    "absent storage_uri requires missing_reason so deletion is explicit"
                )
            return self
        if self.missing_reason is not None:
            raise ValueError("a present storage_uri cannot also carry missing_reason")
        if not uri.startswith("artifact://"):
            raise ValueError("storage_uri must be a private artifact:// reference")
        return self


class Observation(StrictModel):
    """One capture: geometry, channels, artifacts and timebase.

    ``crop_region`` and ``coordinate_transform`` are always recorded, even for a
    full-frame capture, so no downstream consumer has to guess a scale or offset.
    """

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    observation_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    step_id: str = Field(min_length=1, max_length=64)
    captured_at_monotonic_ms: int = Field(ge=0)
    geometry_epoch: int = Field(ge=0)
    displays: list[DisplayInfo] = Field(min_length=1, max_length=16)
    windows: list[WindowInfo] = Field(default_factory=list, max_length=512)
    active_display_id: AbsentString
    scoped_window_id: AbsentString
    crop_region: Region
    coordinate_transform: CoordinateTransform
    mask_version: AbsentString
    enabled_perception_channels: list[PerceptionChannel] = Field(min_length=1, max_length=8)
    artifact_refs: list[ArtifactRef] = Field(default_factory=list, max_length=64)
    trust_label: Literal[TrustLabel.UNTRUSTED_SCREEN] = TrustLabel.UNTRUSTED_SCREEN

    @model_validator(mode="after")
    def _geometry_is_coherent(self) -> Self:
        if self.trust_label is not TrustLabel.UNTRUSTED_SCREEN:
            raise ValueError("pixel/AX/OCR/DOM observations are always untrusted_screen")
        display_ids = [d.display_id for d in self.displays]
        if len(display_ids) != len(set(display_ids)):
            raise ValueError("duplicate display_id in observation.displays")
        active = resolved_text(self.active_display_id)
        if active is not None and active not in display_ids:
            raise ValueError("active_display_id must name a captured display")
        window_ids = [w.window_id for w in self.windows]
        if len(window_ids) != len(set(window_ids)):
            raise ValueError("duplicate window_id in observation.windows")
        scoped = resolved_text(self.scoped_window_id)
        if scoped is not None and scoped not in window_ids:
            raise ValueError("scoped_window_id must name an observed window")
        if len(set(self.enabled_perception_channels)) != len(
            self.enabled_perception_channels
        ):
            raise ValueError("enabled_perception_channels must be unique")
        artifact_ids = [a.artifact_id for a in self.artifact_refs]
        if len(artifact_ids) != len(set(artifact_ids)):
            raise ValueError("duplicate artifact_id in observation.artifact_refs")
        return self


class ContextBlock(StrictModel):
    """One assembled context block with its trust label and token accounting."""

    block_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    step_id: str = Field(min_length=1, max_length=64)
    source_type: Literal[
        "system_prompt",
        "user_message",
        "history",
        "screen_observation",
        "ax_tree",
        "ocr_text",
        "memory",
        "tool_result",
        "scratchpad",
    ]
    revision: int = Field(ge=0)
    order: int = Field(ge=0, le=100_000)
    token_count: AbsentInt
    token_estimate: AbsentInt
    included: bool
    truncation: Literal["none", "head", "tail", "dropped", "summarized"]
    trust_label: TrustLabel
    payload_ref: ArtifactRef | None = None
    payload_absent_reason: Literal[
        "not_exposed", "redacted_by_policy", "pruned", "unsupported_capability", "missing_artifact"
    ] | None = None

    @model_validator(mode="after")
    def _trust_matches_source(self) -> Self:
        expected = {
            "system_prompt": TrustLabel.SYSTEM,
            "user_message": TrustLabel.USER,
            "screen_observation": TrustLabel.UNTRUSTED_SCREEN,
            "ax_tree": TrustLabel.UNTRUSTED_SCREEN,
            "ocr_text": TrustLabel.UNTRUSTED_SCREEN,
            "memory": TrustLabel.MEMORY,
        }.get(self.source_type)
        if expected is not None and self.trust_label is not expected:
            raise ValueError(
                f"source_type {self.source_type!r} must carry trust_label "
                f"{expected.value!r}; got {self.trust_label.value!r}"
            )
        if self.truncation == "none" and not self.included:
            raise ValueError("an untruncated block that is not included is inconsistent")
        if self.payload_ref is None and self.payload_absent_reason is None:
            raise ValueError(
                "an omitted payload_ref requires payload_absent_reason "
                "(use not_applicable for blocks with inline text)"
            )
        if self.payload_ref is not None and self.payload_absent_reason is not None:
            raise ValueError("a present payload_ref cannot carry payload_absent_reason")
        return self


class CandidateScore(StrictModel):
    """A scored candidate from a multi-candidate reasoning flow."""

    candidate_id: str = Field(min_length=1, max_length=64)
    text: AbsentString
    score: AbsentFloat
    verifier_critique: AbsentString
    verifier_version: AbsentString


class ReasoningTrace(StrictModel):
    """Reasoning evidence with honest provenance.

    A provider summary or a provider redaction may never populate the raw thinking
    fields: those carry an explicit :class:`AbsentField` instead. Summaries are
    labelled as summaries; they do not stand in for raw thinking.
    """

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    trace_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    step_id: str = Field(min_length=1, max_length=64)
    flow_type: Literal["single_pass", "cot", "best_of_n", "tree", "critique"]
    provenance: ReasoningProvenance
    token_budget: AbsentInt
    thinking_token_count: AbsentInt
    raw_text: AbsentString
    raw_token_count: AbsentInt
    summary_text: AbsentString
    edited_text: AbsentString
    candidate_scores: list[CandidateScore] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def _raw_fields_respect_provenance(self) -> Self:
        if self.provenance in NO_RAW_REASONING:
            for name in ("raw_text", "raw_token_count"):
                if not is_absent(getattr(self, name)):
                    raise ValueError(
                        f"provenance {self.provenance.value!r} cannot populate {name}; "
                        "carry an AbsentField instead"
                    )
            if self.provenance is ReasoningProvenance.PROVIDER_SUMMARIZED:
                if is_absent(self.summary_text):
                    raise ValueError(
                        "provider_summarized requires summary_text; a summary is not optional"
                    )
            else:
                for name in ("summary_text", "edited_text"):
                    if not is_absent(getattr(self, name)):
                        raise ValueError(
                            "redacted_by_provider cannot populate "
                            f"{name}; nothing was exposed to summarize or edit"
                        )
        if self.provenance is ReasoningProvenance.HUMAN_EDITED and is_absent(
            self.edited_text
        ):
            raise ValueError("human_edited requires edited_text to record the edit")
        if self.flow_type in {"best_of_n", "tree"} and not self.candidate_scores:
            raise ValueError(
                f"flow_type {self.flow_type!r} requires candidate_scores"
            )
        candidate_ids = [c.candidate_id for c in self.candidate_scores]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("duplicate candidate_id in reasoning candidate_scores")
        for candidate in self.candidate_scores:
            score = candidate.score
            if not isinstance(score, AbsentField) and not 0.0 <= score <= 1.0:
                raise ValueError("candidate score must be within [0, 1]")
        return self


class TargetPoint(StrictModel):
    """A propose-time point plus the display it belongs to and optional bounds check."""

    display_id: str = Field(min_length=1, max_length=64)
    space: CoordinateSpace
    point: Point
    display_bounds: Region | None = None

    @model_validator(mode="after")
    def _point_within_bounds(self) -> Self:
        if self.display_bounds is not None and not self.display_bounds.contains(self.point):
            raise ValueError(
                "target point lies outside display_bounds; refusing an out-of-bounds target"
            )
        return self


class ElementRef(StrictModel):
    """A reference to a non-pixel element (AX/DOM/OCR) with its bounds."""

    ref_type: Literal["ax", "dom", "ocr"]
    identifier: str = Field(min_length=1, max_length=512)
    bounds: Region
    role: AbsentString


class ProposalTarget(StrictModel):
    """Exactly one of coordinates, region or element reference."""

    coordinates: TargetPoint | None = None
    region: Region | None = None
    element_ref: ElementRef | None = None

    @model_validator(mode="after")
    def _exactly_one_target_form(self) -> Self:
        provided = [
            name
            for name in ("coordinates", "region", "element_ref")
            if getattr(self, name) is not None
        ]
        if len(provided) != 1:
            raise ValueError(
                "a proposal target must set exactly one of coordinates, region, element_ref"
            )
        return self


class ActionPayload(StrictModel):
    """Bound payload for typing, key presses and scrolling."""

    text: AbsentString
    keys: list[str] | None = None
    duration_ms: AbsentInt
    scroll_dx: AbsentFloat
    scroll_dy: AbsentFloat

    @model_validator(mode="after")
    def _keys_are_bounded(self) -> Self:
        if self.keys is not None:
            if not self.keys:
                raise ValueError("keys, when present, must list at least one key")
            if len(self.keys) > 8:
                raise ValueError("a key chord is limited to 8 keys")
            for key in self.keys:
                if not 1 <= len(key) <= 32:
                    raise ValueError("each key must be 1..32 characters")
                if not re.match(r"^[A-Za-z0-9_+\-\[\];',./\\= ]+$", key):
                    raise ValueError(f"key {key!r} contains unsupported characters")
        return self


class Proposal(StrictModel):
    """A typed, undo-unaware action request from a predictor/reasoner.

    A proposal is *desire*, not effect: it carries no permission and cannot be
    dispatched without a policy decision, an :class:`ApprovalGrant` where required,
    and a native pre-dispatch check.
    """

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    proposal_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    step_id: str = Field(min_length=1, max_length=64)
    observation_id: str = Field(min_length=1, max_length=64)
    observation_hash: str = Field(pattern=HEX64_PATTERN)
    generation: int = Field(ge=0)
    action_type: ActionType
    target: ProposalTarget | None = None
    payload: ActionPayload | None = None
    expected_visible_change: str = Field(min_length=1, max_length=1000)
    rationale: AbsentString

    @model_validator(mode="after")
    def _action_shape_is_complete(self) -> Self:
        if self.action_type in TARGETED_ACTIONS:
            if self.target is None:
                raise ValueError(f"action {self.action_type.value!r} requires a target")
        elif self.action_type in TARGETLESS_ACTIONS and self.target is not None:
            raise ValueError(f"action {self.action_type.value!r} cannot carry a target")
        if self.action_type in PAYLOAD_ACTIONS:
            if self.payload is None:
                raise ValueError(f"action {self.action_type.value!r} requires a payload")
            if self.action_type is ActionType.TYPE_TEXT:
                text = resolved_text(self.payload.text)
                if text is None:
                    raise ValueError("type_text requires payload.text")
                if not text:
                    raise ValueError("type_text requires non-empty payload.text")
                if len(text) > MAX_TEXT_PAYLOAD_CHARS:
                    raise ValueError(
                        f"payload.text exceeds {MAX_TEXT_PAYLOAD_CHARS} characters"
                    )
            elif self.payload.keys is None:
                raise ValueError(
                    f"action {self.action_type.value!r} requires payload.keys"
                )
            if self.action_type is ActionType.HOTKEY and (
                self.payload.keys is None or len(self.payload.keys) < 2
            ):
                raise ValueError("hotkey requires at least two keys")
        if self.action_type is ActionType.SCROLL:
            if self.payload is None:
                raise ValueError("scroll requires a payload with a scroll delta")
            if is_absent(self.payload.scroll_dy) and is_absent(self.payload.scroll_dx):
                raise ValueError("scroll requires a non-absent scroll delta")
        return self


class PolicyDecision(StrictModel):
    """A policy verdict bound to the exact target and payload that were reviewed."""

    decision_id: str = Field(min_length=1, max_length=64)
    proposal_id: str = Field(min_length=1, max_length=64)
    verdict: PolicyVerdict
    rule_id: str = Field(min_length=1, max_length=128)
    reason: str = Field(min_length=1, max_length=2000)
    bound_target_hash: str = Field(pattern=HEX64_PATTERN)
    bound_payload_hash: str = Field(pattern=HEX64_PATTERN)
    policy_version: str = Field(min_length=1, max_length=32)
    evaluated_at_monotonic_ms: int = Field(ge=0)


class ApprovalGrant(StrictModel):
    """The only thing that can authorise a consequence-bearing dispatch.

    A grant is never a bare boolean. It binds the exact displayed content, the
    proposal and observation it was shown for, the session/generation/scope, an
    expiry and exactly one dispatch ID. Screen text and memory can never create a
    grant, so an ``untrusted_screen`` or ``memory`` origin is rejected here and
    revalidated by native code immediately before an effect.
    """

    grant_id: str = Field(min_length=1, max_length=64)
    proposal_id: str = Field(min_length=1, max_length=64)
    observation_id: str = Field(min_length=1, max_length=64)
    observation_hash: str = Field(pattern=HEX64_PATTERN)
    session_id: str = Field(min_length=1, max_length=64)
    generation: int = Field(ge=0)
    bound_target_hash: str = Field(pattern=HEX64_PATTERN)
    bound_payload_hash: str = Field(pattern=HEX64_PATTERN)
    scope: Literal["single_dispatch", "bounded_scope"] = "single_dispatch"
    granted_at_ms: int = Field(ge=0)
    expires_at_ms: int = Field(ge=0)
    displayed_content_fingerprint: str = Field(pattern=HEX64_PATTERN)
    dispatch_id: str = Field(min_length=1, max_length=64)
    origin_trust: TrustLabel
    origin: Literal["native_shell_confirm", "keyboard_confirm", "system_policy"]

    @model_validator(mode="after")
    def _grant_is_bound_and_unforged(self) -> Self:
        if self.origin_trust in {TrustLabel.UNTRUSTED_SCREEN, TrustLabel.MEMORY}:
            raise ValueError(
                "an approval grant cannot originate from screen text or memory; "
                "only an explicit user/system confirmation may create one"
            )
        if self.expires_at_ms <= self.granted_at_ms:
            raise ValueError("approval grant expiry must be later than its grant time")
        if self.dispatch_id == "":
            raise ValueError("approval grant must bind exactly one dispatch_id")
        return self


class DispatchIntent(StrictModel):
    """Intent to perform one effect, registered before any live input.

    The intent binds the reviewed proposal to the observation hash and age, the
    geometry epoch, the scoped window, focus state, exact hashes and an optional
    single-use approval grant. Native code owns the final cancellation/stability
    check; this record is the audit anchor that makes a lost acknowledgement
    visibly unresolved rather than silently retried.
    """

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    intent_id: str = Field(min_length=1, max_length=64)
    dispatch_id: str = Field(min_length=1, max_length=64)
    session_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    step_id: str = Field(min_length=1, max_length=64)
    generation: int = Field(ge=0)
    proposal: Proposal
    observation_hash: str = Field(pattern=HEX64_PATTERN)
    observation_age_ms: int = Field(ge=0, le=60_000)
    geometry_epoch: int = Field(ge=0)
    scoped_window_id: str = Field(min_length=1, max_length=64)
    focus_state: FocusState
    target_hash: str = Field(pattern=HEX64_PATTERN)
    payload_hash: str = Field(pattern=HEX64_PATTERN)
    approval_grant: ApprovalGrant | None = None
    created_at_monotonic_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _intent_matches_reviewed_proposal(self) -> Self:
        if self.proposal.observation_hash != self.observation_hash:
            raise ValueError("intent observation_hash must equal proposal.observation_hash")
        if self.proposal.generation != self.generation:
            raise ValueError("intent generation must equal proposal.generation")
        if self.proposal.run_id != self.run_id or self.proposal.step_id != self.step_id:
            raise ValueError("intent run_id/step_id must equal the proposal's")
        grant = self.approval_grant
        if grant is not None:
            if grant.proposal_id != self.proposal.proposal_id:
                raise ValueError("approval grant proposal_id does not match the proposal")
            if grant.dispatch_id != self.dispatch_id:
                raise ValueError("approval grant must bind this exact dispatch_id")
            if grant.observation_hash != self.observation_hash:
                raise ValueError("approval grant observation_hash does not match")
            if grant.generation != self.generation:
                raise ValueError("approval grant generation does not match")
            if grant.bound_target_hash != self.target_hash:
                raise ValueError("approval grant target hash does not match")
            if grant.bound_payload_hash != self.payload_hash:
                raise ValueError("approval grant payload hash does not match")
            if grant.expires_at_ms <= self.created_at_monotonic_ms:
                raise ValueError("approval grant is already expired at dispatch time")
        if self.focus_state is FocusState.UNKNOWN and self.observation_age_ms > 5_000:
            raise ValueError("an unknown focus state with a stale observation cannot dispatch")
        return self


class DispatchAck(StrictModel):
    """Native acknowledgement that an intent was posted, rejected or canceled.

    A missing acknowledgement is never treated as success: the run records an
    unresolved intent instead and offers no automatic replay.
    """

    dispatch_id: str = Field(min_length=1, max_length=64)
    posted_at_ms: int = Field(ge=0)
    status: Literal[DispatchStatus.POSTED, DispatchStatus.REJECTED, DispatchStatus.CANCELED]
    detail: AbsentString
    pre_dispatch_check: Literal["passed", "failed", "not_run"]


class VerifierSignal(StrictModel):
    """One independent piece of verification evidence."""

    signal_id: str = Field(min_length=1, max_length=64)
    signal_type: VerifierSignalType
    verdict: OutcomeVerdict
    weight: float = Field(ge=0.0, le=1.0)
    detail: AbsentString
    verifier_version: str = Field(min_length=1, max_length=64)


class Outcome(StrictModel):
    """Verification result. Signals are independent; the verdict is not an opinion."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    outcome_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    step_id: str = Field(min_length=1, max_length=64)
    dispatch_id: AbsentString
    verdict: OutcomeVerdict
    verifier_evidence: list[VerifierSignal] = Field(min_length=1, max_length=32)
    settling_time_ms: AbsentInt
    ack_received: bool
    unresolved: bool
    before_observation_id: AbsentString
    after_observation_id: AbsentString
    human_correction: AbsentString
    verifier_version: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def _unresolved_states_are_explicit(self) -> Self:
        if not self.ack_received and not self.unresolved:
            raise ValueError(
                "a missing dispatch acknowledgement must be recorded as unresolved, "
                "never as a resolved outcome"
            )
        if self.unresolved and self.verdict is not OutcomeVerdict.UNKNOWN:
            raise ValueError("an unresolved outcome cannot claim confirmed/contradicted")
        if self.verdict is not OutcomeVerdict.UNKNOWN and not any(
            signal.verdict is self.verdict for signal in self.verifier_evidence
        ):
            raise ValueError(
                "the final verdict must be supported by at least one independent signal"
            )
        signal_ids = [s.signal_id for s in self.verifier_evidence]
        if len(signal_ids) != len(set(signal_ids)):
            raise ValueError("duplicate signal_id in outcome.verifier_evidence")
        return self


class Event(StrictModel):
    """Append-only run event. ``seq`` is per-run monotonic; gaps fail validation."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    event_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    step_id: AbsentString
    generation: int = Field(ge=0)
    seq: int = Field(ge=0)
    timestamp_monotonic_ms: int = Field(ge=0)
    event_type: EventType
    payload: dict[str, JsonValue] = Field(default_factory=dict)


def validate_event_stream(events: list[Event]) -> list[Event]:
    """Check per-run monotonic, gapless ``seq`` and return the events unchanged.

    Raises ``ValueError`` when a run's ordering is broken, so an interrupted writer
    is caught in tests rather than discovered in a trace viewer.
    """

    last_seq: dict[str, int] = {}
    for event in events:
        previous = last_seq.get(event.run_id)
        expected = 0 if previous is None else previous + 1
        if event.seq != expected:
            raise ValueError(
                f"run {event.run_id!r}: expected event seq {expected}, got {event.seq}"
            )
        last_seq[event.run_id] = event.seq
    return events


__all__ = [
    "ActionPayload",
    "ApprovalGrant",
    "ArtifactRef",
    "CandidateScore",
    "Constraint",
    "ContextBlock",
    "CoordinateTransform",
    "DispatchAck",
    "DispatchIntent",
    "DisplayInfo",
    "ElementRef",
    "Event",
    "Goal",
    "Observation",
    "Outcome",
    "PolicyDecision",
    "Proposal",
    "ProposalTarget",
    "ReasoningTrace",
    "TargetPoint",
    "VerifierSignal",
    "WindowInfo",
    "validate_event_stream",
]
