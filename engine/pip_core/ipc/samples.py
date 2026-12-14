"""Invented fixture builders for the permission-free handshake and contract tests.

These helpers contain no runtime assumption and no real desktop data: every value
is synthetic and stable. Product code paths never read them.
"""

from __future__ import annotations

import hashlib

from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    AbsentString,
    ActionType,
    ApprovalGrant,
    CoordinateSpace,
    DispatchIntent,
    ElementRef,
    FocusState,
    Point,
    Proposal,
    ProposalTarget,
    Region,
    TargetPoint,
    TrustLabel,
)

SYNTHETIC_RUN_ID = "run_synthetic_001"
SYNTHETIC_STEP_ID = "step_synthetic_002"
SYNTHETIC_OBSERVATION_ID = "obs_synthetic_003"
SYNTHETIC_DISPATCH_ID = "dsp_synthetic_004"
SYNTHETIC_SESSION_ID = "ses_synthetic_005"
SYNTHETIC_GENERATION = 0


def sha256_hex(text: str) -> str:
    """Deterministic 64-hex digest for an invented payload."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def absent_text(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentString:
    """Explicitly absent string, used where a fixture has no value."""

    return AbsentField[str](absent_reason=reason)


def absent_int(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentField[int]:
    """Explicitly absent integer."""

    return AbsentField[int](absent_reason=reason)


def sample_proposal(
    *,
    proposal_id: str = "prop_synthetic_006",
    observation_id: str = SYNTHETIC_OBSERVATION_ID,
    observation_hash: str | None = None,
    action_type: ActionType = ActionType.CLICK,
) -> Proposal:
    """A single click on an invented button inside an invented window."""

    return Proposal(
        proposal_id=proposal_id,
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        observation_id=observation_id,
        observation_hash=observation_hash or sha256_hex("synthetic-observation-frame"),
        generation=SYNTHETIC_GENERATION,
        action_type=action_type,
        target=ProposalTarget(
            coordinates=TargetPoint(
                display_id="disp_synthetic_main",
                space=CoordinateSpace.DESKTOP_POINTS,
                point=Point(x=420.0, y=318.0),
                display_bounds=Region(x=0.0, y=0.0, width=1512.0, height=982.0),
            )
        ),
        payload=None,
        expected_visible_change="The 'Continue' button highlights and a progress line appears.",
        rationale=absent_text(AbsentReason.NOT_EXPOSED),
    )


def sample_element_proposal() -> Proposal:
    """An AX-element click, used to prove element targets validate bounds."""

    return Proposal(
        proposal_id="prop_synthetic_007",
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        observation_id=SYNTHETIC_OBSERVATION_ID,
        observation_hash=sha256_hex("synthetic-observation-frame"),
        generation=SYNTHETIC_GENERATION,
        action_type=ActionType.CLICK,
        target=ProposalTarget(
            element_ref=ElementRef(
                ref_type="ax",
                identifier="AXButton[1]/AXTitle:Continue",
                bounds=Region(x=360.0, y=300.0, width=120.0, height=36.0),
                role="AXButton",
            )
        ),
        payload=None,
        expected_visible_change="The button state changes from idle to pressed.",
        rationale="Element reference avoids a coordinate guess.",
    )


def sample_approval_grant(
    *,
    dispatch_id: str = SYNTHETIC_DISPATCH_ID,
    proposal_id: str = "prop_synthetic_006",
    observation_id: str = SYNTHETIC_OBSERVATION_ID,
    observation_hash: str | None = None,
    bound_target_hash: str | None = None,
    bound_payload_hash: str | None = None,
    origin_trust: TrustLabel = TrustLabel.USER,
    session_id: str = SYNTHETIC_SESSION_ID,
    generation: int = SYNTHETIC_GENERATION,
) -> ApprovalGrant:
    """An explicit user confirmation bound to one exact dispatch."""

    return ApprovalGrant(
        grant_id="grant_synthetic_008",
        proposal_id=proposal_id,
        observation_id=observation_id,
        observation_hash=observation_hash or sha256_hex("synthetic-observation-frame"),
        session_id=session_id,
        generation=generation,
        bound_target_hash=bound_target_hash or sha256_hex("synthetic-target"),
        bound_payload_hash=bound_payload_hash or sha256_hex("synthetic-payload"),
        scope="single_dispatch",
        granted_at_ms=10_000,
        expires_at_ms=70_000,
        displayed_content_fingerprint=sha256_hex("synthetic-displayed-content"),
        dispatch_id=dispatch_id,
        origin_trust=origin_trust,
        origin="native_shell_confirm",
    )


def sample_dispatch_intent(
    *,
    session_id: str = SYNTHETIC_SESSION_ID,
    dispatch_id: str = SYNTHETIC_DISPATCH_ID,
    generation: int = SYNTHETIC_GENERATION,
    with_grant: bool = False,
    created_at_monotonic_ms: int = 12_000,
) -> DispatchIntent:
    """A fully bound dispatch intent for an invented click."""

    target_hash = sha256_hex("synthetic-target")
    payload_hash = sha256_hex("synthetic-payload")
    proposal = sample_proposal()
    grant = (
        sample_approval_grant(
            dispatch_id=dispatch_id,
            bound_target_hash=target_hash,
            bound_payload_hash=payload_hash,
            session_id=session_id,
            generation=generation,
        )
        if with_grant
        else None
    )
    return DispatchIntent(
        intent_id="intent_synthetic_009",
        dispatch_id=dispatch_id,
        session_id=session_id,
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        generation=generation,
        proposal=proposal,
        observation_hash=proposal.observation_hash,
        observation_age_ms=120,
        geometry_epoch=3,
        scoped_window_id="win_synthetic_dialog",
        focus_state=FocusState.FOCUSED,
        target_hash=target_hash,
        payload_hash=payload_hash,
        approval_grant=grant,
        created_at_monotonic_ms=created_at_monotonic_ms,
    )


__all__ = [
    "SYNTHETIC_DISPATCH_ID",
    "SYNTHETIC_GENERATION",
    "SYNTHETIC_OBSERVATION_ID",
    "SYNTHETIC_RUN_ID",
    "SYNTHETIC_SESSION_ID",
    "SYNTHETIC_STEP_ID",
    "absent_int",
    "absent_text",
    "sample_approval_grant",
    "sample_dispatch_intent",
    "sample_element_proposal",
    "sample_proposal",
    "sha256_hex",
]
