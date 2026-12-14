"""Multi-signal verification: settling, strict verdicts and no pixel-only success."""

from __future__ import annotations

import pytest
from decision_support import (
    FakeClock,
    make_proposal,
    make_world_observation,
    png_frame,
)

from pip_core.operator.protocols import CancellationToken
from pip_core.operator.verifier import (
    CompletionSemanticCheck,
    CompositeSemanticCheck,
    MultiSignalVerifier,
    RegionChangeCheck,
    SemanticCheckResult,
    SemanticVerdict,
    SettlingConfig,
    TextDeltaCheck,
    channel_delta,
    measure_change,
    target_region,
)
from pip_core.schemas import (
    ActionType,
    CoordinateSpace,
    OutcomeVerdict,
    Point,
    Proposal,
    ProposalTarget,
    Region,
    VerifierSignalType,
)

DEFAULT_CONFIG = SettlingConfig()

BACKGROUND = (245, 243, 236)
ACCENT = (165, 60, 18)

# 1 desktop point = 2 frame pixels in the fixture transform.
TARGET = Region(x=20.0, y=10.0, width=40.0, height=24.0)


def token() -> CancellationToken:
    return CancellationToken(run_id="run-decision", generation=0, deadline_ms=0)


def region_proposal(
    region: Region = TARGET,
    *,
    action_type: ActionType = ActionType.CLICK,
    proposal_id: str = "prop-region",
    expected: str = "the invented target toggles to its active state",
) -> Proposal:
    """Proposal that names an explicit target region in desktop points."""

    if action_type is ActionType.WAIT:
        return make_proposal(action_type=ActionType.WAIT, expected=expected)
    return make_proposal(
        action_type=action_type,
        expected=expected,
        proposal_id=proposal_id,
    ).model_copy(update={"target": ProposalTarget(region=region)})


def observation(
    *,
    frame: bytes,
    observation_id: str = "obs-before",
    ax_text: str | None = None,
    ocr_text: str | None = None,
) -> object:
    from pip_core.schemas import PerceptionChannel

    channels = [PerceptionChannel.PIXELS]
    if ax_text is not None:
        channels.append(PerceptionChannel.AX)
    if ocr_text is not None:
        channels.append(PerceptionChannel.OCR)
    return make_world_observation(
        frame_bytes=frame,
        observation_id=observation_id,
        channels=tuple(channels),
        ax_text=ax_text,
        ocr_text=ocr_text,
    )


def before_frame() -> bytes:
    return png_frame(background=BACKGROUND)


def changed_inside() -> bytes:
    return png_frame(background=BACKGROUND, rect=(40, 20, 80, 48), rect_color=ACCENT)


def changed_outside() -> bytes:
    return png_frame(background=BACKGROUND, rect=(2, 140, 42, 156), rect_color=ACCENT)


def tiny_flicker_inside() -> bytes:
    return png_frame(background=BACKGROUND, rect=(46, 26, 48, 28), rect_color=ACCENT)


def verify(
    *,
    before: object | None = None,
    after: object | None = None,
    proposal: Proposal | None = None,
    expectation: str = "the invented target toggles to its active state",
    capture=None,
    semantic=None,
    completion=None,
    config: SettlingConfig = DEFAULT_CONFIG,
    clock: FakeClock | None = None,
    deadline_ms: int = 0,
    cancel_token: CancellationToken | None = None,
    sleeper=None,
):
    clock = clock or FakeClock()
    verifier = MultiSignalVerifier(
        capture=capture,
        semantic=semantic,
        completion=completion,
        config=config,
        clock=clock,
        sleeper=sleeper or (lambda seconds: clock.advance(int(seconds * 1_000))),
    )
    return verifier.verify(
        before=before or observation(frame=before_frame()),
        after=after or observation(frame=changed_inside(), observation_id="obs-after"),
        proposal=proposal or region_proposal(),
        expectation=expectation,
        deadline_ms=deadline_ms,
        cancel_token=cancel_token or token(),
    )


# --------------------------------------------------------------------------- #
# Signal measurement
# --------------------------------------------------------------------------- #


def test_target_region_maps_through_the_capture_transform() -> None:
    before = observation(frame=before_frame())
    change = measure_change(
        before,
        observation(frame=changed_inside(), observation_id="obs-after"),
        region=TARGET,
    )
    assert change.target_available
    assert change.target_changed_fraction > 0.2
    assert change.outside_target_changed_fraction == 0.0
    assert change.frame_changed_fraction > 0.0


def test_channel_delta_reports_added_and_removed_lines() -> None:
    added, removed = channel_delta("a\nb\n", "b\nc\n")
    assert added == ("c",)
    assert removed == ("a",)
    assert target_region(region_proposal()) == TARGET
    assert target_region(make_proposal(action_type=ActionType.WAIT)) is None


# --------------------------------------------------------------------------- #
# Strict verdicts
# --------------------------------------------------------------------------- #


def test_localized_target_change_confirms() -> None:
    outcome = verify()
    assert outcome.verdict is OutcomeVerdict.CONFIRMED
    assert outcome.unresolved is False
    assert outcome.verifier_evidence
    assert {signal.signal_type for signal in outcome.verifier_evidence} >= {
        VerifierSignalType.PIXEL_DIFF,
        VerifierSignalType.MODEL_CRITIQUE,
    }


def test_an_unrelated_banner_change_never_confirms() -> None:
    outcome = verify(
        after=observation(frame=changed_outside(), observation_id="obs-after")
    )
    assert outcome.verdict is OutcomeVerdict.UNKNOWN
    assert outcome.unresolved is True
    assert outcome.verdict is not OutcomeVerdict.CONFIRMED


def test_no_change_at_all_is_contradicted() -> None:
    outcome = verify(after=observation(frame=before_frame(), observation_id="obs-after"))
    assert outcome.verdict is OutcomeVerdict.CONTRADICTED


def test_tiny_flicker_inside_the_target_never_confirms() -> None:
    outcome = verify(
        after=observation(frame=tiny_flicker_inside(), observation_id="obs-after")
    )
    assert outcome.verdict is not OutcomeVerdict.CONFIRMED


def test_pixel_delta_alone_without_a_semantic_signal_is_unknown() -> None:
    class NoEvidence:
        def check(self, before, after, proposal, expectation):
            return SemanticCheckResult(
                verdict=SemanticVerdict.NONE,
                detail="invented semantic checker saw nothing decisive",
            )

    outcome = verify(semantic=NoEvidence())
    assert outcome.verdict is OutcomeVerdict.UNKNOWN


def test_semantic_positive_without_any_structural_change_is_unknown() -> None:
    class AlwaysPositive:
        def check(self, before, after, proposal, expectation):
            return SemanticCheckResult(
                verdict=SemanticVerdict.POSITIVE,
                detail="invented always-positive checker",
            )

    outcome = verify(
        after=observation(frame=before_frame(), observation_id="obs-after"),
        semantic=AlwaysPositive(),
    )
    assert outcome.verdict is OutcomeVerdict.UNKNOWN


def test_semantic_negative_is_contradicted() -> None:
    class AlwaysNegative:
        def check(self, before, after, proposal, expectation):
            return SemanticCheckResult(
                verdict=SemanticVerdict.NEGATIVE,
                detail="invented negative checker",
            )

    outcome = verify(semantic=AlwaysNegative())
    assert outcome.verdict is OutcomeVerdict.CONTRADICTED


# --------------------------------------------------------------------------- #
# Adaptive settling
# --------------------------------------------------------------------------- #


def test_settling_exits_early_once_two_captures_agree() -> None:
    clock = FakeClock()
    frames = iter(
        [
            changed_inside(),
            changed_inside(),
            changed_inside(),
        ]
    )
    calls: list[int] = []

    def capture():
        calls.append(1)
        return observation(
            frame=next(frames, changed_inside()), observation_id=f"obs-{len(calls)}"
        )

    outcome = verify(
        capture=capture,
        clock=clock,
        deadline_ms=10_000,
        config=SettlingConfig(
            min_stable_polls=2, min_settle_ms=150, poll_interval_ms=100
        ),
    )
    # The post-step capture is the first sample; two agreeing captures after the
    # minimum settle window exit the loop early.
    assert len(calls) == 2
    assert len(calls) < SettlingConfig().max_polls
    assert outcome.verdict is OutcomeVerdict.CONFIRMED
    assert outcome.settling_time_ms is not None


def test_a_delayed_transition_is_not_declared_settled_too_early() -> None:
    clock = FakeClock(now=1_000)
    frames = iter(
        [
            before_frame(),
            before_frame(),
            changed_inside(),
            changed_inside(),
            changed_inside(),
        ]
    )
    calls: list[int] = []

    def capture():
        calls.append(1)
        return observation(frame=next(frames), observation_id=f"obs-{len(calls)}")

    outcome = verify(
        capture=capture,
        clock=clock,
        deadline_ms=20_000,
        config=SettlingConfig(
            min_settle_ms=300, poll_interval_ms=100, min_stable_polls=2
        ),
    )
    # Two unchanged captures are not enough: the transition had not started yet.
    # The loop keeps polling through the delayed update and only then settles.
    assert len(calls) == 5
    assert outcome.verdict is OutcomeVerdict.CONFIRMED


def test_verifier_timeout_returns_unknown_and_never_guesses() -> None:
    clock = FakeClock(now=1_000)

    def capture():
        return observation(
            frame=png_frame(background=(1, 2, 3)), observation_id="obs-mutating"
        )

    outcome = verify(
        capture=capture,
        clock=clock,
        deadline_ms=1_050,
        config=SettlingConfig(poll_interval_ms=40),
    )
    assert outcome.verdict is OutcomeVerdict.UNKNOWN
    assert outcome.unresolved is True


def test_cancellation_during_settling_returns_unknown() -> None:
    clock = FakeClock(now=1_000)
    cancel = token()
    calls: list[int] = []

    def capture():
        calls.append(1)
        cancel.cancel("invented stop during settling")
        return observation(frame=changed_inside(), observation_id="obs-x")

    outcome = verify(capture=capture, clock=clock, deadline_ms=10_000, cancel_token=cancel)
    assert outcome.verdict is OutcomeVerdict.UNKNOWN
    assert calls


def test_settling_capture_error_is_a_clean_unknown() -> None:
    def capture():
        raise RuntimeError("invented capture transport failure")

    outcome = verify(capture=capture, clock=FakeClock(), deadline_ms=10_000)
    assert outcome.verdict is OutcomeVerdict.UNKNOWN


# --------------------------------------------------------------------------- #
# Wait and completion claims
# --------------------------------------------------------------------------- #


def test_wait_is_confirmed_by_a_stable_screen() -> None:
    outcome = verify(
        after=observation(frame=before_frame(), observation_id="obs-after"),
        proposal=make_proposal(action_type=ActionType.WAIT),
        expectation="the screen settles with no further change",
    )
    assert outcome.verdict is OutcomeVerdict.CONFIRMED


def test_wait_that_never_settles_is_unknown() -> None:
    clock = FakeClock(now=1_000)
    counter = [0]

    def capture():
        counter[0] += 1
        return observation(
            frame=png_frame(background=(counter[0] % 250 + 1, 2, 3)),
            observation_id=f"obs-{counter[0]}",
        )

    outcome = verify(
        proposal=make_proposal(action_type=ActionType.WAIT),
        expectation="the screen settles with no further change",
        capture=capture,
        clock=clock,
        deadline_ms=1_050,
    )
    assert outcome.verdict is OutcomeVerdict.UNKNOWN


def test_wait_with_a_changing_screen_confirms_the_transition_landed() -> None:
    outcome = verify(
        proposal=make_proposal(action_type=ActionType.WAIT),
        expectation="the screen settles with no further change",
    )
    assert outcome.verdict is OutcomeVerdict.CONFIRMED


def test_completion_claim_needs_a_corroborating_predicate() -> None:
    completion = CompletionSemanticCheck(predicate=lambda observation: False)
    outcome = verify(
        proposal=make_proposal(action_type=ActionType.FINISH),
        completion=completion,
        expectation="the invented goal is complete",
    )
    assert outcome.verdict is not OutcomeVerdict.CONFIRMED


def test_completion_claim_with_a_true_predicate_confirms() -> None:
    completion = CompletionSemanticCheck(predicate=lambda observation: True)
    outcome = verify(
        proposal=make_proposal(action_type=ActionType.FINISH),
        after=observation(frame=before_frame(), observation_id="obs-after"),
        completion=completion,
        expectation="the invented goal is complete",
    )
    assert outcome.verdict is OutcomeVerdict.CONFIRMED


# --------------------------------------------------------------------------- #
# Text semantics and composition
# --------------------------------------------------------------------------- #


def test_text_delta_matches_new_visible_text() -> None:
    before = observation(frame=before_frame(), ax_text="ax-1 role=AXStaticText name='Ready'")
    after = observation(
        frame=before_frame(),
        observation_id="obs-after",
        ax_text="ax-1 role=AXStaticText name='Saving'",
    )
    result = TextDeltaCheck().check(
        before, after, region_proposal(), "the status line shows Saving"
    )
    assert result.verdict is SemanticVerdict.POSITIVE


def test_text_delta_negatively_matches_unrelated_text() -> None:
    before = observation(frame=before_frame(), ax_text="ax-1 name='Ready'")
    after = observation(
        frame=before_frame(), observation_id="obs-after", ax_text="ax-1 name='Another'"
    )
    result = TextDeltaCheck().check(
        before, after, region_proposal(), "the status line shows Saving"
    )
    assert result.verdict is SemanticVerdict.NEGATIVE


def test_composite_check_uses_the_first_decisive_result() -> None:
    class Negative:
        def check(self, before, after, proposal, expectation):
            return SemanticCheckResult(
                verdict=SemanticVerdict.NEGATIVE, detail="invented negative"
            )

    composite = CompositeSemanticCheck((Negative(), RegionChangeCheck()))
    result = composite.check(
        observation(frame=before_frame()),
        observation(frame=changed_inside(), observation_id="obs-after"),
        region_proposal(),
        "ignored",
    )
    assert result.verdict is SemanticVerdict.NEGATIVE


def test_text_delta_semantics_are_recorded_as_their_own_signal_type() -> None:
    before = observation(frame=before_frame(), ax_text="ax-1 name='Ready'")
    after = observation(
        frame=before_frame(), observation_id="obs-after", ax_text="ax-1 name='Saving'"
    )
    outcome = verify(
        before=before,
        after=after,
        semantic=TextDeltaCheck(),
        expectation="the status line shows Saving",
    )
    assert outcome.verdict is OutcomeVerdict.CONFIRMED
    assert any(
        signal.signal_type is VerifierSignalType.MODEL_CRITIQUE
        for signal in outcome.verifier_evidence
    )


def test_verdict_is_supported_by_a_signal_of_the_same_verdict() -> None:
    for after, proposal in (
        (changed_inside(), region_proposal()),
        (before_frame(), region_proposal()),
        (changed_outside(), region_proposal()),
    ):
        outcome = verify(
            after=observation(frame=after, observation_id="obs-after"),
            proposal=proposal,
        )
        if outcome.verdict is not OutcomeVerdict.UNKNOWN:
            assert any(
                signal.verdict is outcome.verdict
                for signal in outcome.verifier_evidence
            )


def test_point_target_uses_a_minimal_region() -> None:
    proposal = make_proposal(x=40.0, y=30.0)
    region = target_region(proposal)
    assert region is not None
    assert region.width == pytest.approx(1.0)
    assert region.contains(Point(x=40.0, y=30.0))
    coordinates = proposal.target.coordinates if proposal.target else None
    assert coordinates is not None
    assert coordinates.space is CoordinateSpace.DESKTOP_POINTS


def test_verifier_config_is_exposed_and_validated() -> None:
    verifier = MultiSignalVerifier(config=SettlingConfig(poll_interval_ms=10))
    assert verifier.config.poll_interval_ms == 10
    assert verifier.verifier_version
    with pytest.raises(ValueError):
        SettlingConfig(target_change_floor=2.0)
    with pytest.raises(ValueError):
        SettlingConfig(min_target_changed_pixels=0)


def test_region_change_check_requires_both_fraction_and_pixel_floor() -> None:
    check = RegionChangeCheck(
        SettlingConfig(target_change_floor=0.9, min_target_changed_pixels=10_000)
    )
    result = check.check(
        observation(frame=before_frame()),
        observation(frame=changed_inside(), observation_id="obs-after"),
        region_proposal(),
        "ignored",
    )
    assert result.verdict is not SemanticVerdict.NEGATIVE
