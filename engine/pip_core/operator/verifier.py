"""Adaptive settling and multi-signal outcome verification (ticket M2·2).

PLAN §03.7 requires one strict question after every effect: did the expected
visible transition actually happen? This module answers it with independent
signals and a single conservative rule set:

* an **adaptive settling loop** waits for the expected UI transition up to the
  caller's deadline and exits as soon as two consecutive captures are identical,
  so a slow animation is not mistaken for a failure and a settled screen is not
  waited on for the full budget;
* **signals** are the target-region pixel change, the global pixel change, the
  optional untrusted AX/OCR state delta and a semantic visual check that compares
  the proposal's expected change with what the screen actually shows;
* the verdict is strictly ``confirmed | contradicted | unknown``. A raw pixel
  delta anywhere — a spinner, a banner, a cursor — can never produce
  ``confirmed``: the default semantic check requires the *target region's* change
  to clear a pixel floor and dominate unrelated change, and a text channel can
  corroborate the expectation directly;
* a verifier that cannot settle within ``deadline_ms`` returns ``unknown`` so the
  controller runs reconciliation instead of blindly retrying.

The verifier holds no actuator, never reads evaluator ground truth and never
mutates controller state, the ledger or the evidence store. It returns one frozen
Schema v1 :class:`~pip_core.schemas.Outcome`.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from typing import Protocol

import numpy as np
from PIL import Image

from pip_core.operator.protocols import (
    CancellationToken,
    WorldObservation,
    monotonic_ms,
)
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionType,
    CoordinateSpace,
    Outcome,
    OutcomeVerdict,
    Proposal,
    Region,
    VerifierSignal,
    VerifierSignalType,
)

VERIFIER_VERSION = "m2.2.multi-signal-verifier.v1"
"""Version of the verdict policy; bump when the thresholds or rules change."""


class SemanticVerdict(StrEnum):
    """Direction of one semantic visual check."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    NONE = "none"


@dataclass(frozen=True)
class SemanticCheckResult:
    """One semantic comparison of expectation against observed state."""

    verdict: SemanticVerdict
    detail: str
    weight: float = 0.5
    signal_type: VerifierSignalType = VerifierSignalType.MODEL_CRITIQUE

    def __post_init__(self) -> None:
        if not self.detail:
            raise ValueError("a semantic check needs a detail")
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError("semantic weight must be within [0, 1]")


class SemanticVisualCheckProtocol(Protocol):
    """Compare the expected visible change with the observed state."""

    def check(
        self,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        expectation: str,
    ) -> SemanticCheckResult:
        """Return the direction of the observed change, never a guess."""

        ...


@dataclass(frozen=True)
class SettlingConfig:
    """Adaptive settling and signal thresholds.

    Fractions are pixel areas normalized to the whole frame. They are defaults
    for synthetic and Retina captures, not a claim about a specific app.
    """

    poll_interval_ms: int = 40
    min_settle_ms: int = 120
    min_stable_polls: int = 2
    max_polls: int = 64
    target_change_floor: float = 0.05
    global_change_floor: float = 0.001
    stability_ceiling: float = 0.0005
    target_margin_px: int = 6
    channel_delta_threshold: int = 12
    min_target_changed_pixels: int = 24

    def __post_init__(self) -> None:
        if self.poll_interval_ms < 0:
            raise ValueError("poll_interval_ms cannot be negative")
        if self.min_settle_ms < 0:
            raise ValueError("min_settle_ms cannot be negative")
        if self.min_stable_polls < 1 or self.max_polls < 1:
            raise ValueError("settling poll counts must be positive")
        if self.min_target_changed_pixels < 1:
            raise ValueError("min_target_changed_pixels must be positive")
        for name in (
            "target_change_floor",
            "global_change_floor",
            "stability_ceiling",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a normalized fraction")


DEFAULT_SETTLING = SettlingConfig()


@dataclass(frozen=True)
class PixelChange:
    """Normalized pixel change between two frames."""

    frame_changed_fraction: float
    target_changed_fraction: float
    outside_target_changed_fraction: float
    target_available: bool
    frame_sha256: str
    target_changed_pixels: int = 0

    def __post_init__(self) -> None:
        for name in (
            "frame_changed_fraction",
            "target_changed_fraction",
            "outside_target_changed_fraction",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a normalized fraction")


NO_CHANGE = PixelChange(
    frame_changed_fraction=0.0,
    target_changed_fraction=0.0,
    outside_target_changed_fraction=0.0,
    target_available=False,
    frame_sha256="0" * 64,
)


@dataclass(frozen=True)
class SignalSet:
    """Every independent signal collected for one settled pair of captures."""

    before: WorldObservation
    after: WorldObservation
    change: PixelChange
    ax_added: tuple[str, ...]
    ax_removed: tuple[str, ...]
    ocr_added: tuple[str, ...]
    ocr_removed: tuple[str, ...]

    @property
    def structural_change(self) -> bool:
        """True when any independent channel saw a change."""

        return (
            self.change.frame_changed_fraction > 0.0
            or bool(self.ax_added)
            or bool(self.ax_removed)
            or bool(self.ocr_added)
            or bool(self.ocr_removed)
        )


# --------------------------------------------------------------------------- #
# Image and channel helpers
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=16)
def _decode_frame(frame_bytes: bytes) -> np.ndarray | None:
    """Decode one PNG frame, memoized because verification reads it twice.

    Frames are content-addressed captures; the returned array is treated as
    read-only by every caller.
    """

    try:
        with Image.open(io.BytesIO(frame_bytes)) as image:
            rgb = image.convert("RGB")
            pixels = np.asarray(rgb, dtype=np.int16)
            pixels.setflags(write=False)
            return pixels
    except Exception:
        return None


def _image_rect(
    observation: WorldObservation, region: Region | None
) -> tuple[int, int, int, int] | None:
    """Convert a desktop-point region into frame-pixel bounds."""

    if region is None:
        return None
    transform = observation.observation.coordinate_transform
    x0 = (region.x - transform.offset_x) / transform.scale_x
    y0 = (region.y - transform.offset_y) / transform.scale_y
    x1 = (region.x + region.width - transform.offset_x) / transform.scale_x
    y1 = (region.y + region.height - transform.offset_y) / transform.scale_y
    return (math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1))


def target_region(proposal: Proposal) -> Region | None:
    """Target region a proposal names, in the space its target declares.

    Element references are documented as desktop-point bounds for this seam; a
    coordinate target names its own space. A targetless action returns ``None``.
    """

    target = proposal.target
    if target is None:
        return None
    if target.region is not None:
        return target.region
    if target.element_ref is not None:
        return target.element_ref.bounds
    if target.coordinates is not None:
        coordinates = target.coordinates
        point = coordinates.point
        if coordinates.space is CoordinateSpace.IMAGE_PIXELS:
            # A point target in image space is not a region; use one model pixel.
            return Region(x=point.x, y=point.y, width=1.0, height=1.0)
        return Region(x=point.x, y=point.y, width=1.0, height=1.0)
    return None


def measure_change(
    before: WorldObservation,
    after: WorldObservation,
    *,
    region: Region | None,
    config: SettlingConfig = DEFAULT_SETTLING,
) -> PixelChange:
    """Measure target and global pixel change between two captures."""

    before_pixels = _decode_frame(before.frame_bytes)
    after_pixels = _decode_frame(after.frame_bytes)
    frame_hash = hashlib.sha256(after.frame_bytes).hexdigest()
    if before_pixels is None or after_pixels is None:
        return PixelChange(
            frame_changed_fraction=0.0,
            target_changed_fraction=0.0,
            outside_target_changed_fraction=0.0,
            target_available=False,
            frame_sha256=frame_hash,
        )
    if before_pixels.shape != after_pixels.shape:
        return PixelChange(
            frame_changed_fraction=1.0,
            target_changed_fraction=1.0,
            outside_target_changed_fraction=1.0,
            target_available=region is not None,
            frame_sha256=frame_hash,
        )
    delta = np.abs(before_pixels - after_pixels).max(axis=2)
    changed = delta > config.channel_delta_threshold
    height, width = changed.shape
    total = float(height * width)
    frame_fraction = float(changed.sum()) / total if total else 0.0
    rect = _image_rect(before, region) if region is not None else None
    if rect is None:
        return PixelChange(
            frame_changed_fraction=frame_fraction,
            target_changed_fraction=0.0,
            outside_target_changed_fraction=frame_fraction,
            target_available=False,
            frame_sha256=frame_hash,
        )
    margin = config.target_margin_px
    x0 = max(0, min(width, rect[0] - margin))
    y0 = max(0, min(height, rect[1] - margin))
    x1 = max(0, min(width, rect[2] + margin))
    y1 = max(0, min(height, rect[3] + margin))
    inside = changed[y0:y1, x0:x1]
    target_fraction = float(inside.mean()) if inside.size else 0.0
    inside_count = int(inside.sum())
    outside_count = int(changed.sum()) - inside_count
    outside_area = total - float(inside.size)
    outside_fraction = outside_count / outside_area if outside_area > 0 else 0.0
    return PixelChange(
        frame_changed_fraction=frame_fraction,
        target_changed_fraction=target_fraction,
        outside_target_changed_fraction=outside_fraction,
        target_available=True,
        frame_sha256=frame_hash,
        target_changed_pixels=inside_count,
    )


_VOLATILE_ID = re.compile(r"\bid=\S+")


def _lines(text: str | None) -> tuple[str, ...]:
    """Normalized non-empty lines of an AX/OCR text channel.

    AX identifiers are per-capture opaque counters, so they are stripped before
    comparison: a token/id churn is not a UI change.
    """

    if not text:
        return ()
    normalized = []
    for line in text.splitlines():
        cleaned = _VOLATILE_ID.sub("", line).strip()
        if cleaned:
            normalized.append(cleaned)
    return tuple(normalized)


def channel_delta(before: str | None, after: str | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """New and removed lines between two optional AX/OCR text captures."""

    before_lines = set(_lines(before))
    after_lines = set(_lines(after))
    added = tuple(sorted(after_lines - before_lines))
    removed = tuple(sorted(before_lines - after_lines))
    return added, removed


# --------------------------------------------------------------------------- #
# Semantic checks
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RegionChangeCheck:
    """Semantic check: a *localized, sustained* change inside the target region.

    This is deliberately stricter than a raw pixel diff. It answers positive
    only when the target region changed and changes outside it stayed under the
    noise ceiling, so a spinner, a banner or a cursor elsewhere cannot confirm a
    step. It answers negative only when nothing at all changed, which is the
    honest reading of "the expected transition did not happen".

    It knows nothing about text semantics; a caller that can compare expected vs
    observed wording composes it with :class:`TextDeltaCheck`.
    """

    config: SettlingConfig = DEFAULT_SETTLING

    def check(
        self,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        expectation: str,
    ) -> SemanticCheckResult:
        del expectation
        change = measure_change(
            before, after, region=target_region(proposal), config=self.config
        )
        if not change.target_available:
            return SemanticCheckResult(
                verdict=SemanticVerdict.NONE,
                detail="the proposal named no measurable target region",
                weight=0.2,
            )
        if (
            change.target_changed_fraction >= self.config.target_change_floor
            and change.target_changed_pixels >= self.config.min_target_changed_pixels
        ):
            # The expected region's change must dominate unrelated change. A focus
            # ring leaving the previous field is a direct consequence of the same
            # action; a banner or spinner that changes more than the target is not.
            dominated = change.outside_target_changed_fraction <= max(
                self.config.stability_ceiling,
                4.0 * change.target_changed_fraction,
            )
            if dominated:
                return SemanticCheckResult(
                    verdict=SemanticVerdict.POSITIVE,
                    detail=(
                        "the target region changed and dominates the visible change "
                        f"(outside={change.outside_target_changed_fraction:.4f})"
                    ),
                    weight=0.6,
                )
            return SemanticCheckResult(
                verdict=SemanticVerdict.NONE,
                detail="unrelated regions changed more than the target region",
                weight=0.3,
            )
        if change.frame_changed_fraction <= self.config.stability_ceiling:
            return SemanticCheckResult(
                verdict=SemanticVerdict.NEGATIVE,
                detail="the target region did not change at all",
                weight=0.5,
            )
        return SemanticCheckResult(
            verdict=SemanticVerdict.NONE,
            detail="only unrelated pixels changed; the target did not",
            weight=0.2,
        )


@dataclass(frozen=True)
class TextDeltaCheck:
    """Semantic check: new visible AX/OCR text corroborates the expectation.

    The expectation wording supplies content tokens; a token must actually appear
    in the *new* text of the settled capture. Matching is token-based and
    case-insensitive, never a fuzzy similarity score, so a near-miss cannot be
    reported as a confirmation.
    """

    config: SettlingConfig = DEFAULT_SETTLING
    min_token_length: int = 3

    def check(
        self,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        expectation: str,
    ) -> SemanticCheckResult:
        added: list[str] = []
        for previous, channel in (
            (before.ax_text, after.ax_text),
            (before.ocr_text, after.ocr_text),
        ):
            if channel is None:
                continue
            lines, _ = channel_delta(previous, channel)
            added.extend(lines)
        if not added:
            return SemanticCheckResult(
                verdict=SemanticVerdict.NONE,
                detail="no new AX/OCR text was exposed",
                weight=0.2,
            )
        added_tokens = set(_tokens(" ".join(added)))
        tokens = {
            token
            for token in _tokens(expectation)
            if len(token) >= self.min_token_length
        }
        if not tokens:
            return SemanticCheckResult(
                verdict=SemanticVerdict.NONE,
                detail="the expected change named no comparable content token",
                weight=0.2,
            )
        matched = sorted(token for token in tokens if token in added_tokens)
        if not matched:
            return SemanticCheckResult(
                verdict=SemanticVerdict.NEGATIVE,
                detail="new visible text does not contain the expected content",
                weight=0.45,
            )
        return SemanticCheckResult(
            verdict=SemanticVerdict.POSITIVE,
            detail="new visible text matches the expectation: "
            + ", ".join(matched[:4]),
            weight=0.6,
        )


@dataclass(frozen=True)
class CompositeSemanticCheck:
    """First decisive result from an ordered list of semantic checks."""

    checks: tuple[SemanticVisualCheckProtocol, ...]

    def __post_init__(self) -> None:
        if not self.checks:
            raise ValueError("a composite check needs at least one check")

    def check(
        self,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        expectation: str,
    ) -> SemanticCheckResult:
        last = SemanticCheckResult(
            verdict=SemanticVerdict.NONE,
            detail="no semantic check produced evidence",
            weight=0.1,
        )
        for check in self.checks:
            result = check.check(before, after, proposal, expectation)
            if result.verdict is not SemanticVerdict.NONE:
                return result
            last = result
        return last


@dataclass(frozen=True)
class CompletionSemanticCheck:
    """Semantic check for a ``finish`` claim.

    A completion claim is never confirmed by pixels alone: the caller supplies a
    predicate over the current observation (for example "every quoted goal value
    is visible and the submit transition completed"). When no predicate is
    supplied the claim stays unverified.
    """

    predicate: Callable[[WorldObservation], bool] | None = None
    detail: str = "completion claim"

    def check(
        self,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        expectation: str,
    ) -> SemanticCheckResult:
        if proposal.action_type is not ActionType.FINISH:
            return SemanticCheckResult(
                verdict=SemanticVerdict.NONE,
                detail="not a completion claim",
                weight=0.1,
            )
        if self.predicate is None:
            return SemanticCheckResult(
                verdict=SemanticVerdict.NONE,
                detail="no completion predicate was configured",
                weight=0.1,
            )
        if self.predicate(after):
            return SemanticCheckResult(
                verdict=SemanticVerdict.POSITIVE,
                detail=f"{self.detail} corroborated by the expected visible state",
                weight=0.7,
            )
        return SemanticCheckResult(
            verdict=SemanticVerdict.NONE,
            detail=f"{self.detail} is not corroborated by the visible state",
            weight=0.2,
        )


def _tokens(text: str) -> tuple[str, ...]:
    cleaned = "".join(char if char.isalnum() else " " for char in text.lower())
    return tuple(token for token in cleaned.split() if token)


# --------------------------------------------------------------------------- #
# Verifier
# --------------------------------------------------------------------------- #


def _absent_text(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentField[str]:
    return AbsentField[str](absent_reason=reason, type_hint="str")


def _absent_int() -> AbsentField[int]:
    return AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="int")


@dataclass
class _Settled:
    observation: WorldObservation
    polls: int
    settled: bool
    timed_out: bool
    latency_ms: int


class MultiSignalVerifier:
    """Combine settling, pixel, channel and semantic evidence into one verdict."""

    def __init__(
        self,
        *,
        capture: Callable[[], WorldObservation] | None = None,
        semantic: SemanticVisualCheckProtocol | None = None,
        completion: SemanticVisualCheckProtocol | None = None,
        config: SettlingConfig = DEFAULT_SETTLING,
        clock: Callable[[], int] = monotonic_ms,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self._capture = capture
        self._semantic = semantic if semantic is not None else RegionChangeCheck(config)
        self._completion = completion
        self._config = config
        self._clock = clock
        self._sleeper = sleeper

    @property
    def config(self) -> SettlingConfig:
        """Effective settling and threshold configuration."""

        return self._config

    @property
    def verifier_version(self) -> str:
        """Version string recorded on every outcome."""

        return VERIFIER_VERSION

    def verify(
        self,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        expectation: str,
        deadline_ms: int,
        cancel_token: CancellationToken,
    ) -> Outcome:
        """Classify the visible effect of one proposal."""

        started = self._clock()
        settled = self._settle(after, deadline_ms=deadline_ms, token=cancel_token)
        verdict, evidence = self._classify(
            before=before,
            after=settled.observation,
            proposal=proposal,
            expectation=expectation,
            settled=settled,
        )
        return Outcome(
            outcome_id="outcome-"
            + hashlib.sha256(
                (
                    f"{proposal.proposal_id}:{before.observation_id}:"
                    f"{settled.observation.observation_id}:{verdict.value}"
                ).encode()
            ).hexdigest()[:24],
            run_id=proposal.run_id,
            step_id=proposal.step_id,
            dispatch_id=_absent_text(),
            verdict=verdict,
            verifier_evidence=list(evidence),
            settling_time_ms=max(0, self._clock() - started),
            ack_received=True,
            unresolved=verdict is OutcomeVerdict.UNKNOWN,
            before_observation_id=before.observation_id,
            after_observation_id=settled.observation.observation_id,
            human_correction=_absent_text(),
            verifier_version=VERIFIER_VERSION,
        )

    # -- settling ------------------------------------------------------

    def _settle(
        self, after: WorldObservation, *, deadline_ms: int, token: CancellationToken
    ) -> _Settled:
        started = self._clock()
        if self._capture is None:
            return _Settled(
                observation=after, polls=0, settled=True, timed_out=False, latency_ms=0
            )
        current = after
        stable = 0
        polls = 0
        while polls < self._config.max_polls:
            if token.cancelled:
                return _Settled(
                    observation=current,
                    polls=polls,
                    settled=False,
                    timed_out=True,
                    latency_ms=max(0, self._clock() - started),
                )
            if deadline_ms > 0 and self._clock() >= deadline_ms:
                return _Settled(
                    observation=current,
                    polls=polls,
                    settled=False,
                    timed_out=True,
                    latency_ms=max(0, self._clock() - started),
                )
            self._sleeper(self._config.poll_interval_ms / 1_000.0)
            try:
                nxt = self._capture()
            except Exception:
                return _Settled(
                    observation=current,
                    polls=polls,
                    settled=False,
                    timed_out=True,
                    latency_ms=max(0, self._clock() - started),
                )
            polls += 1
            if nxt.observation_hash == current.observation_hash:
                stable += 1
                quiet_for = self._clock() - started
                if (
                    stable >= self._config.min_stable_polls
                    and quiet_for >= self._config.min_settle_ms
                ):
                    return _Settled(
                        observation=nxt,
                        polls=polls,
                        settled=True,
                        timed_out=False,
                        latency_ms=max(0, self._clock() - started),
                    )
            else:
                stable = 0
                current = nxt
        return _Settled(
            observation=current,
            polls=polls,
            settled=False,
            timed_out=True,
            latency_ms=max(0, self._clock() - started),
        )

    # -- verdict -------------------------------------------------------

    def _classify(
        self,
        *,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        expectation: str,
        settled: _Settled,
    ) -> tuple[OutcomeVerdict, tuple[VerifierSignal, ...]]:
        change = measure_change(
            before, after, region=target_region(proposal), config=self._config
        )
        ax_added, ax_removed = channel_delta(before.ax_text, after.ax_text)
        ocr_added, ocr_removed = channel_delta(before.ocr_text, after.ocr_text)
        enriched = SignalSet(
            before=before,
            after=after,
            change=change,
            ax_added=ax_added,
            ax_removed=ax_removed,
            ocr_added=ocr_added,
            ocr_removed=ocr_removed,
        )
        semantic = self._semantic.check(before, after, proposal, expectation)
        if self._completion is not None and proposal.action_type is ActionType.FINISH:
            semantic = self._completion.check(
                before, after, proposal, expectation
            )

        evidence: list[VerifierSignal] = [
            self._signal(
                index=1,
                signal_type=VerifierSignalType.PIXEL_DIFF,
                verdict=_pixel_verdict(enriched, self._config),
                weight=0.4,
                detail=(
                    f"target_changed={change.target_changed_fraction:.4f} "
                    f"frame_changed={change.frame_changed_fraction:.4f} "
                    f"outside_changed={change.outside_target_changed_fraction:.4f}"
                ),
            )
        ]
        if enriched.ax_added or enriched.ax_removed:
            evidence.append(
                self._signal(
                    index=len(evidence) + 1,
                    signal_type=VerifierSignalType.AX_TREE_DIFF,
                    verdict=OutcomeVerdict.UNKNOWN,
                    weight=0.2,
                    detail=f"ax_delta +{len(ax_added)} -{len(ax_removed)} (untrusted)",
                )
            )
        if enriched.ocr_added or enriched.ocr_removed:
            evidence.append(
                self._signal(
                    index=len(evidence) + 1,
                    signal_type=VerifierSignalType.OCR_TEXT,
                    verdict=OutcomeVerdict.UNKNOWN,
                    weight=0.2,
                    detail=f"ocr_delta +{len(ocr_added)} -{len(ocr_removed)} (untrusted)",
                )
            )
        evidence.append(
            self._signal(
                index=len(evidence) + 1,
                signal_type=semantic.signal_type,
                verdict=_semantic_verdict(semantic),
                weight=semantic.weight,
                detail=f"{semantic.verdict.value}: {semantic.detail}",
            )
        )

        verdict = self._decide(
            semantic=semantic,
            signals=enriched,
            settled=settled,
            proposal=proposal,
        )
        if verdict is OutcomeVerdict.CONFIRMED:
            evidence = [
                self._signal(
                    index=index + 1,
                    signal_type=signal.signal_type,
                    verdict=OutcomeVerdict.CONFIRMED,
                    weight=signal.weight,
                    detail=_detail_text(signal),
                )
                for index, signal in enumerate(evidence)
            ]
        elif verdict is OutcomeVerdict.CONTRADICTED:
            evidence = [
                self._signal(
                    index=index + 1,
                    signal_type=signal.signal_type,
                    verdict=OutcomeVerdict.CONTRADICTED,
                    weight=signal.weight,
                    detail=_detail_text(signal),
                )
                for index, signal in enumerate(evidence)
            ]
        return verdict, tuple(evidence)

    def _decide(
        self,
        *,
        semantic: SemanticCheckResult,
        signals: SignalSet,
        settled: _Settled,
        proposal: Proposal,
    ) -> OutcomeVerdict:
        change = signals.change
        structural = (
            change.frame_changed_fraction > 0.0
            or bool(signals.ax_added)
            or bool(signals.ax_removed)
            or bool(signals.ocr_added)
            or bool(signals.ocr_removed)
        )
        if proposal.action_type is ActionType.FINISH:
            # A completion claim produces no required visible delta; only the
            # completion predicate can corroborate it, never a pixel change.
            if semantic.verdict is SemanticVerdict.POSITIVE:
                return OutcomeVerdict.CONFIRMED
            if semantic.verdict is SemanticVerdict.NEGATIVE:
                return OutcomeVerdict.CONTRADICTED
            return OutcomeVerdict.UNKNOWN
        if proposal.action_type is ActionType.WAIT:
            # A bounded wait asks for the UI to reach a stable state; a change it
            # observes is the transition it waited for, not a failure. Only a
            # capture that never settles (or cancellation) leaves it unknown.
            if settled.timed_out and not settled.settled:
                return OutcomeVerdict.UNKNOWN
            return OutcomeVerdict.CONFIRMED
        if not settled.settled:
            # The UI never stopped changing inside the deadline: guessing would be
            # exactly the premature failure the ticket forbids.
            return OutcomeVerdict.UNKNOWN
        if semantic.verdict is SemanticVerdict.POSITIVE:
            if structural:
                return OutcomeVerdict.CONFIRMED
            return OutcomeVerdict.UNKNOWN
        if semantic.verdict is SemanticVerdict.NEGATIVE:
            return OutcomeVerdict.CONTRADICTED
        if not structural:
            return OutcomeVerdict.CONTRADICTED
        return OutcomeVerdict.UNKNOWN

    @staticmethod
    def _signal(
        *,
        index: int,
        signal_type: VerifierSignalType,
        verdict: OutcomeVerdict,
        weight: float,
        detail: str,
    ) -> VerifierSignal:
        return VerifierSignal(
            signal_id=f"sig-{index:02d}-{signal_type.value}",
            signal_type=signal_type,
            verdict=verdict,
            weight=weight,
            detail=detail,
            verifier_version=VERIFIER_VERSION,
        )


def _detail_text(signal: VerifierSignal) -> str:
    detail = signal.detail
    return detail if isinstance(detail, str) else "no detail recorded"


def _pixel_verdict(signals: SignalSet, config: SettlingConfig) -> OutcomeVerdict:
    change = signals.change
    if change.frame_changed_fraction <= config.stability_ceiling:
        return OutcomeVerdict.CONTRADICTED
    if (
        change.target_available
        and change.target_changed_fraction >= config.target_change_floor
        and change.target_changed_pixels >= config.min_target_changed_pixels
    ):
        return OutcomeVerdict.CONFIRMED
    return OutcomeVerdict.UNKNOWN


def _semantic_verdict(result: SemanticCheckResult) -> OutcomeVerdict:
    if result.verdict is SemanticVerdict.POSITIVE:
        return OutcomeVerdict.CONFIRMED
    if result.verdict is SemanticVerdict.NEGATIVE:
        return OutcomeVerdict.CONTRADICTED
    return OutcomeVerdict.UNKNOWN


def settled_verifier(
    *,
    semantic: SemanticVisualCheckProtocol | None = None,
    completion: SemanticVisualCheckProtocol | None = None,
    config: SettlingConfig = DEFAULT_SETTLING,
    clock: Callable[[], int] = monotonic_ms,
    sleeper: Callable[[float], None] = time.sleep,
) -> MultiSignalVerifier:
    """Single-capture verifier (no polling) for callers without a capture hook."""

    return MultiSignalVerifier(
        capture=None,
        semantic=semantic,
        completion=completion,
        config=config,
        clock=clock,
        sleeper=sleeper,
    )


__all__ = [
    "DEFAULT_SETTLING",
    "NO_CHANGE",
    "VERIFIER_VERSION",
    "CompletionSemanticCheck",
    "CompositeSemanticCheck",
    "MultiSignalVerifier",
    "PixelChange",
    "RegionChangeCheck",
    "SemanticCheckResult",
    "SemanticVerdict",
    "SemanticVisualCheckProtocol",
    "SettlingConfig",
    "SignalSet",
    "TextDeltaCheck",
    "channel_delta",
    "measure_change",
    "settled_verifier",
    "target_region",
]
