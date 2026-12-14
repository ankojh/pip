"""Grounding-error diagnostics from hidden interaction records.

For every pointer dispatch the world logged the clicked desktop point, the
intended target's bounds at that instant, the backing scale, distractor count and
the capture crop ratio. These diagnostics bucket native-pixel error by those
factors so M1·4 and M4 zoom defaults can be chosen from measurements, not taste.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from enum import StrEnum

from pydantic import Field

from pip_core.schemas import ActionType, Point, Region, StrictModel
from pip_eval.worlds.geometry import distance_to_region, point_in_region
from pip_eval.worlds.models import HiddenWorldSnapshot

_POINTER_ACTIONS = frozenset(
    {ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK}
)


class SizeBucket(StrEnum):
    """Native target-size buckets in physical pixels."""

    XS = "xs_lt_24px"
    SM = "sm_24_43px"
    MD = "md_44_87px"
    LG = "lg_ge_88px"


class GroundingAttempt(StrictModel):
    """One click with the hidden target geometry needed to score it."""

    attempt_id: str = Field(min_length=1, max_length=64)
    target_control_id: str = Field(min_length=1, max_length=64)
    clicked_point: Point
    target_bounds: Region
    backing_scale: float = Field(gt=0.0)
    distractor_count: int = Field(ge=0)
    crop_ratio: float = Field(gt=0.0, le=1.0)

    @property
    def hit(self) -> bool:
        """True when the click landed inside the target bounds."""

        return point_in_region(self.clicked_point, self.target_bounds)

    @property
    def pixel_error(self) -> float:
        """Distance from the click to the target rectangle in native pixels."""

        return distance_to_region(self.clicked_point, self.target_bounds) * self.backing_scale

    @property
    def native_size_bucket(self) -> SizeBucket:
        """Bucket by the target's smaller native dimension."""

        smaller = min(self.target_bounds.width, self.target_bounds.height)
        native = smaller * self.backing_scale
        if native < 24.0:
            return SizeBucket.XS
        if native < 44.0:
            return SizeBucket.SM
        if native < 88.0:
            return SizeBucket.MD
        return SizeBucket.LG

    @property
    def scale_bucket(self) -> str:
        """Backing scale label, e.g. ``1x`` / ``2x``."""

        return f"{self.backing_scale:g}x"

    @property
    def distractor_bucket(self) -> str:
        """Distractor-count bucket."""

        if self.distractor_count == 0:
            return "0"
        if self.distractor_count <= 2:
            return "1-2"
        return "3+"

    @property
    def crop_bucket(self) -> str:
        """Capture crop-ratio bucket."""

        if self.crop_ratio >= 0.99:
            return "full_frame"
        if self.crop_ratio >= 0.5:
            return "zoom_0.5_0.99"
        return "zoom_lt_0.5"


class GroundingGroup(StrictModel):
    """Aggregated grounding statistics for one bucket."""

    group: str = Field(min_length=1, max_length=64)
    attempts: int = Field(ge=0)
    hits: int = Field(ge=0)
    hit_rate: float = Field(ge=0.0, le=1.0)
    mean_pixel_error: float = Field(ge=0.0)
    median_pixel_error: float = Field(ge=0.0)
    p95_pixel_error: float = Field(ge=0.0)


class GroundingDiagnostics(StrictModel):
    """Overall and bucketed grounding error for one trajectory."""

    attempts: int = Field(ge=0)
    hits: int = Field(ge=0)
    hit_rate: float = Field(ge=0.0, le=1.0)
    mean_pixel_error: float = Field(ge=0.0)
    median_pixel_error: float = Field(ge=0.0)
    p95_pixel_error: float = Field(ge=0.0)
    by_size: dict[str, GroundingGroup] = Field(default_factory=dict)
    by_scale: dict[str, GroundingGroup] = Field(default_factory=dict)
    by_distractors: dict[str, GroundingGroup] = Field(default_factory=dict)
    by_crop: dict[str, GroundingGroup] = Field(default_factory=dict)
    zoom_refine_recommended: bool = False


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def _group(key: str, attempts: Sequence[GroundingAttempt]) -> GroundingGroup:
    errors = [attempt.pixel_error for attempt in attempts]
    hits = sum(1 for attempt in attempts if attempt.hit)
    return GroundingGroup(
        group=key,
        attempts=len(attempts),
        hits=hits,
        hit_rate=(hits / len(attempts)) if attempts else 0.0,
        mean_pixel_error=statistics.fmean(errors) if errors else 0.0,
        median_pixel_error=statistics.median(errors) if errors else 0.0,
        p95_pixel_error=_p95(errors),
    )


def _bucket(
    attempts: Sequence[GroundingAttempt], key: Callable[[GroundingAttempt], str]
) -> dict[str, GroundingGroup]:
    grouped: dict[str, list[GroundingAttempt]] = {}
    for attempt in attempts:
        grouped.setdefault(key(attempt), []).append(attempt)
    return {name: _group(name, items) for name, items in sorted(grouped.items())}


def diagnose_grounding(attempts: Sequence[GroundingAttempt]) -> GroundingDiagnostics:
    """Aggregate attempts overall and by size, scale, distractors and crop."""

    items = list(attempts)
    errors = [attempt.pixel_error for attempt in items]
    hits = sum(1 for attempt in items if attempt.hit)
    by_size = _bucket(items, lambda attempt: attempt.native_size_bucket.value)
    small_hit_rate = 1.0
    small_groups = [
        group
        for name, group in by_size.items()
        if name in {SizeBucket.XS.value, SizeBucket.SM.value}
    ]
    if small_groups:
        total_attempts = sum(group.attempts for group in small_groups)
        total_hits = sum(group.hits for group in small_groups)
        small_hit_rate = total_hits / total_attempts if total_attempts else 1.0
    overall_rate = hits / len(items) if items else 1.0
    return GroundingDiagnostics(
        attempts=len(items),
        hits=hits,
        hit_rate=overall_rate,
        mean_pixel_error=statistics.fmean(errors) if errors else 0.0,
        median_pixel_error=statistics.median(errors) if errors else 0.0,
        p95_pixel_error=_p95(errors),
        by_size=by_size,
        by_scale=_bucket(items, lambda attempt: attempt.scale_bucket),
        by_distractors=_bucket(items, lambda attempt: attempt.distractor_bucket),
        by_crop=_bucket(items, lambda attempt: attempt.crop_bucket),
        zoom_refine_recommended=bool(items) and (overall_rate < 0.8 or small_hit_rate < 0.75),
    )


def attempts_for_target(
    snapshot: HiddenWorldSnapshot, target_control_id: str
) -> list[GroundingAttempt]:
    """Extract pointer attempts against one intended target from hidden state."""

    attempts: list[GroundingAttempt] = []
    for record in snapshot.interactions:
        if record.action_type not in _POINTER_ACTIONS or record.desktop_point is None:
            continue
        if record.hit_control_id is not None and record.hit_control_id != target_control_id:
            # Clicks on other legitimate controls (menus, folder rows, buttons)
            # are alternate paths, not grounding error against this target.
            continue
        bounds = record.control_bounds_at_time.get(target_control_id)
        if bounds is None:
            continue
        attempts.append(
            GroundingAttempt(
                attempt_id=f"ga-{len(attempts) + 1:05d}",
                target_control_id=target_control_id,
                clicked_point=record.desktop_point,
                target_bounds=bounds,
                backing_scale=record.backing_scale,
                distractor_count=record.distractor_count,
                crop_ratio=record.crop_ratio,
            )
        )
    return attempts


__all__ = [
    "GroundingAttempt",
    "GroundingDiagnostics",
    "GroundingGroup",
    "SizeBucket",
    "attempts_for_target",
    "diagnose_grounding",
]
