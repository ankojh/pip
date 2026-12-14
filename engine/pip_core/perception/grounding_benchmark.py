"""Offline grounding-error benchmark over M0·2 development/validation fixtures.

This module measures target hit rate and pixel error across target sizes, crops,
Retina scales and displays. It is an *evaluation* tool:

* fixtures come only from ``dev_failure_pool`` and ``sandbox_validation``; the
  frozen held-out release split is refused before any template is read;
* the grounder callback receives only pixels + observation metadata + the visible
  goal text — never hidden target bounds, answer keys or split labels;
* hidden target geometry is used after the prediction, purely to score it;
* every exclusion is reported, so denominators are never silently inflated.

The benchmark is deliberately not imported by :mod:`pip_core.perception`: it pulls
in the independent evaluator and must stay out of the operator import graph.

Selection rule: a fixture is admissible only when the *dominant accent-coloured
button* in the exact capture is a single visible button. That matches the
deterministic CPU reference grounder (M1·2's non-neural baseline). It is not a
claim about VLM accuracy; the report records this rule explicitly.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import Field, model_validator

from pip_core.models.backends.pixels import AccentProfile, find_accent_regions
from pip_core.perception.errors import GroundingBenchmarkError
from pip_core.schemas import Observation, Point, Region, StrictModel, resolved_text
from pip_eval.evaluator.grounding import (
    GroundingAttempt,
    GroundingDiagnostics,
    GroundingGroup,
    diagnose_grounding,
)
from pip_eval.splits.manifest import FrozenSplitAccessError, SplitManager, SplitName
from pip_eval.worlds import ControlKind

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pip_eval.worlds.models import HiddenControlState, WorldSpec

BENCHMARK_VERSION = "m1.2.grounding-benchmark.v1"
DEVELOPMENT_SPLITS: tuple[SplitName, ...] = (
    SplitName.DEV_FAILURE_POOL,
    SplitName.SANDBOX_VALIDATION,
)
SELECTION_RULE = "dominant_accent_button_after_crop"


class ExclusionReason(StrEnum):
    """Why a candidate fixture was not admissible (reported, never hidden)."""

    NO_ACCENT_REGION = "no_accent_region"
    AMBIGUOUS_ACCENT_TARGET = "ambiguous_accent_target"
    TARGET_NOT_DOMINANT = "target_not_dominant"
    TARGET_OUTSIDE_CROP = "target_outside_crop"
    EMPTY_LABEL = "empty_label"


class GroundingBenchmarkConfig(StrictModel):
    """Deterministic fixture-selection settings for the offline benchmark."""

    splits: tuple[SplitName, ...] = DEVELOPMENT_SPLITS
    templates: tuple[str, ...] | None = None
    seeds_per_template: int = Field(default=2, ge=1, le=16)
    seed_base: int = Field(default=1, ge=0)
    crop_ratios: tuple[float, ...] = (1.0, 0.5, 0.25)
    max_fixtures: int = Field(default=24, ge=1, le=512)

    @model_validator(mode="after")
    def _development_only(self) -> GroundingBenchmarkConfig:
        if SplitName.FROZEN_RELEASE in self.splits:
            raise ValueError(
                "the frozen held-out release split is never opened by this benchmark"
            )
        if not self.splits:
            raise ValueError("at least one development split is required")
        for ratio in self.crop_ratios:
            if not 0.01 <= ratio <= 1.0:
                raise ValueError("crop ratios must be within (0, 1]")
        return self


class GroundingExclusion(StrictModel):
    """One candidate that was not admissible, with an explicit reason."""

    template_id: str = Field(min_length=1, max_length=64)
    seed: int = Field(ge=0)
    crop_ratio: float = Field(gt=0.0, le=1.0)
    reason: ExclusionReason
    detail: str = Field(min_length=1, max_length=500)

    @property
    def fixture_id(self) -> str:
        """Stable identifier of the excluded candidate."""

        return f"gx-{self.template_id}-{self.seed}-{self.crop_ratio:.2f}"


@dataclass(frozen=True, slots=True)
class GroundingFixture:
    """One scored capture: visible input plus hidden scoring geometry."""

    fixture_id: str
    split: SplitName
    world_spec: WorldSpec
    seed: int
    template_id: str
    family_id: str
    display_id: str
    backing_scale: float
    distractor_count: int
    target_control_id: str
    target_label: str
    target_bounds_desktop_pt: Region
    goal_text: str
    crop_ratio: float
    crop_points: Region | None


@dataclass(frozen=True, slots=True)
class GroundingFixtureSet:
    """Admissible fixtures plus every exclusion from the same selection pass."""

    fixtures: tuple[GroundingFixture, ...]
    exclusions: tuple[GroundingExclusion, ...]
    config: GroundingBenchmarkConfig


@dataclass(frozen=True, slots=True)
class GroundingQuery:
    """Exactly what a grounder may see: pixels, metadata and the visible goal."""

    fixture_id: str
    split: str
    frame_bytes: bytes
    observation: Observation
    goal_text: str
    display_id: str
    planned_long_edge: int


class GroundingTrial(StrictModel):
    """One scored prediction; the hidden target bounds are used after the fact."""

    fixture_id: str = Field(min_length=1, max_length=128)
    split: str = Field(min_length=1, max_length=32)
    template_id: str = Field(min_length=1, max_length=64)
    display_id: str = Field(min_length=1, max_length=64)
    target_control_id: str = Field(min_length=1, max_length=64)
    target_bounds: Region
    predicted_desktop_point: Point
    backing_scale: float = Field(gt=0.0)
    distractor_count: int = Field(ge=0)
    crop_ratio: float = Field(gt=0.0, le=1.0)
    planned_long_edge: int = Field(ge=64, le=4096)

    @model_validator(mode="after")
    def _never_frozen(self) -> GroundingTrial:
        if self.split == SplitName.FROZEN_RELEASE.value:
            raise ValueError("frozen_release trials are not allowed")
        return self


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


class GroundingBenchmarkReport(StrictModel):
    """Bucketed grounding diagnostics plus fixture provenance."""

    benchmark_version: str = BENCHMARK_VERSION
    selection_rule: str = SELECTION_RULE
    fixtures_used: int = Field(ge=0)
    trials: int = Field(ge=0)
    resolutions: tuple[int, ...] = Field(default_factory=tuple)
    split_counts: dict[str, int] = Field(default_factory=dict)
    diagnostics: GroundingDiagnostics
    by_display: dict[str, GroundingGroup] = Field(default_factory=dict)
    excluded: tuple[GroundingExclusion, ...] = Field(default=(), max_length=1_024)
    frozen_release_opened: bool = False

    @model_validator(mode="after")
    def _no_held_out_access(self) -> GroundingBenchmarkReport:
        if self.frozen_release_opened:
            raise ValueError("the frozen release split must never be opened")
        if SplitName.FROZEN_RELEASE.value in self.split_counts:
            raise ValueError("frozen_release cannot appear in a benchmark report")
        if self.diagnostics.attempts != self.trials:
            raise ValueError("diagnostics attempts must equal the scored trials")
        return self

    def group(self, bucket: str, key: str) -> GroundingGroup:
        """One bucket group by name, raising ``KeyError`` when absent."""

        table = {
            "size": self.diagnostics.by_size,
            "scale": self.diagnostics.by_scale,
            "crop": self.diagnostics.by_crop,
            "distractors": self.diagnostics.by_distractors,
            "display": self.by_display,
        }[bucket]
        return table[key]


def _dominant_target(
    *,
    frame_bytes: bytes,
    observation: Observation,
    controls: Mapping[str, HiddenControlState],
    adapter_id: str = "grounding-benchmark",
) -> tuple[str, str, Region] | ExclusionReason:
    """Find the visible button containing the dominant accent region."""

    regions = find_accent_regions(
        frame_bytes,
        AccentProfile(),
        adapter_id=adapter_id,
    )
    if not regions:
        return ExclusionReason.NO_ACCENT_REGION
    region = regions[0]
    desktop = observation.coordinate_transform.image_to_desktop(
        Point(x=region.center_x, y=region.center_y)
    )
    matches = [
        control
        for control in controls.values()
        if control.kind is ControlKind.BUTTON
        and control.enabled
        and control.visible
        and control.bounds.contains(desktop)
    ]
    if not matches:
        return ExclusionReason.TARGET_NOT_DOMINANT
    if len(matches) > 1:
        return ExclusionReason.AMBIGUOUS_ACCENT_TARGET
    control = matches[0]
    for other in regions[1:]:
        if other.area < 0.9 * region.area:
            continue
        other_point = observation.coordinate_transform.image_to_desktop(
            Point(x=other.center_x, y=other.center_y)
        )
        for candidate in controls.values():
            if (
                candidate.control_id != control.control_id
                and candidate.kind is ControlKind.BUTTON
                and candidate.enabled
                and candidate.visible
                and candidate.bounds.contains(other_point)
            ):
                return ExclusionReason.AMBIGUOUS_ACCENT_TARGET
    if not control.label:
        return ExclusionReason.EMPTY_LABEL
    return control.control_id, control.label, control.bounds


def _crop_for(display: Region, target: Region, ratio: float) -> Region | None:
    """Crop centred on the target at approximately ``ratio`` area; None = full."""

    if ratio >= 0.999:
        return None
    scale = math.sqrt(ratio)
    width = display.width * scale
    height = display.height * scale
    if target.width > width or target.height > height:
        return None
    center_x = target.x + target.width / 2.0
    center_y = target.y + target.height / 2.0
    x = min(max(center_x - width / 2.0, display.x), display.x + display.width - width)
    y = min(max(center_y - height / 2.0, display.y), display.y + display.height - height)
    return Region(x=x, y=y, width=width, height=height)


def build_development_fixtures(
    config: GroundingBenchmarkConfig | None = None,
) -> GroundingFixtureSet:
    """Select deterministic dev/validation fixtures without opening the release split."""

    from pip_eval.worlds import SyntheticWorld

    settings = config if config is not None else GroundingBenchmarkConfig()
    if SplitName.FROZEN_RELEASE in settings.splits:
        raise FrozenSplitAccessError(
            "the grounding benchmark is development-only; frozen_release is held out"
        )
    manager = SplitManager()
    development_templates = {
        template_id
        for split in settings.splits
        for template_id in manager.template_ids(split)
    }
    if settings.templates is not None:
        unknown = [
            item for item in settings.templates if item not in development_templates
        ]
        if unknown:
            raise GroundingBenchmarkError(
                f"templates {unknown!r} are not part of the selected development splits",
                templates=unknown,
            )
    fixtures: list[GroundingFixture] = []
    exclusions: list[GroundingExclusion] = []
    exhausted = False
    for split in settings.splits:
        available = manager.template_ids(split)
        selected = (
            [item for item in available if item in settings.templates]
            if settings.templates is not None
            else available
        )
        for template_index, template_id in enumerate(selected):
            for variant in range(settings.seeds_per_template):
                seed = (
                    settings.seed_base
                    + template_index * 211
                    + variant * 13
                    + list(SplitName).index(split) * 7
                )
                task = manager.generate(split, template_id, seed)
                world = SyntheticWorld(task.spec)
                full = world.reset(task.seed)
                controls = world.hidden_snapshot().controls
                display = Region(
                    x=0.0,
                    y=0.0,
                    width=task.spec.display_size_points.width,
                    height=task.spec.display_size_points.height,
                )
                dominant = _dominant_target(
                    frame_bytes=full.png_bytes,
                    observation=full.observation,
                    controls=controls,
                )
                if isinstance(dominant, ExclusionReason):
                    for ratio in settings.crop_ratios:
                        exclusions.append(
                            GroundingExclusion(
                                template_id=template_id,
                                seed=seed,
                                crop_ratio=ratio,
                                reason=dominant,
                                detail="full-frame dominance selection failed",
                            )
                        )
                    continue
                target_control_id, label, target_bounds = dominant
                for ratio in settings.crop_ratios:
                    if len(fixtures) >= settings.max_fixtures:
                        exhausted = True
                        break
                    if ratio >= 0.999:
                        observation = full
                        crop_points: Region | None = None
                    else:
                        crop_points = _crop_for(display, target_bounds, ratio)
                        if crop_points is None:
                            exclusions.append(
                                GroundingExclusion(
                                    template_id=template_id,
                                    seed=seed,
                                    crop_ratio=ratio,
                                    reason=ExclusionReason.TARGET_OUTSIDE_CROP,
                                    detail="target is larger than the requested crop",
                                )
                            )
                            continue
                        observation = world.observe(crop=crop_points)
                        cropped = _dominant_target(
                            frame_bytes=observation.png_bytes,
                            observation=observation.observation,
                            controls=controls,
                        )
                        if isinstance(cropped, ExclusionReason):
                            exclusions.append(
                                GroundingExclusion(
                                    template_id=template_id,
                                    seed=seed,
                                    crop_ratio=ratio,
                                    reason=cropped,
                                    detail="dominant selection changed after cropping",
                                )
                            )
                            continue
                        if cropped[0] != target_control_id:
                            exclusions.append(
                                GroundingExclusion(
                                    template_id=template_id,
                                    seed=seed,
                                    crop_ratio=ratio,
                                    reason=ExclusionReason.TARGET_NOT_DOMINANT,
                                    detail=(
                                        "a different control is dominant in the crop "
                                        f"({cropped[0]!r})"
                                    ),
                                )
                            )
                            continue
                        target_bounds = cropped[2]
                    display_id = (
                        resolved_text(observation.observation.active_display_id)
                        or observation.observation.displays[0].display_id
                    )
                    fixtures.append(
                        GroundingFixture(
                            fixture_id=f"gf-{template_id}-{seed}-{ratio:.2f}",
                            split=split,
                            world_spec=task.spec,
                            seed=seed,
                            template_id=template_id,
                            family_id=task.family_id.value,
                            display_id=display_id,
                            backing_scale=task.spec.backing_scale,
                            distractor_count=task.spec.distractor_count,
                            target_control_id=target_control_id,
                            target_label=label,
                            target_bounds_desktop_pt=target_bounds,
                            goal_text=f"Click the button labelled {label!r}.",
                            crop_ratio=observation.crop_ratio,
                            crop_points=crop_points,
                        )
                    )
                if exhausted:
                    break
            if exhausted:
                break
        if exhausted:
            break
    return GroundingFixtureSet(
        fixtures=tuple(fixtures), exclusions=tuple(exclusions), config=settings
    )


Grounder = Callable[[GroundingQuery], Point]


class GroundingBenchmarkRunner:
    """Run a grounder over admissible fixtures at several input resolutions."""

    def __init__(self, grounder: Grounder) -> None:
        self._grounder = grounder

    def run(
        self,
        fixture_set: GroundingFixtureSet,
        *,
        resolutions: Sequence[int] = (448, 1024),
    ) -> GroundingBenchmarkReport:
        from pip_eval.worlds import SyntheticWorld

        if not resolutions:
            raise GroundingBenchmarkError("at least one resolution is required")
        trials: list[GroundingTrial] = []
        for fixture in fixture_set.fixtures:
            if fixture.split is SplitName.FROZEN_RELEASE:  # pragma: no cover - guard
                raise FrozenSplitAccessError("frozen_release is held out")
            world = SyntheticWorld(fixture.world_spec)
            world.reset(fixture.seed)
            observation = (
                world.observe(crop=fixture.crop_points)
                if fixture.crop_points is not None
                else world.observe()
            )
            for resolution in resolutions:
                query = GroundingQuery(
                    fixture_id=fixture.fixture_id,
                    split=fixture.split.value,
                    frame_bytes=observation.png_bytes,
                    observation=observation.observation,
                    goal_text=fixture.goal_text,
                    display_id=fixture.display_id,
                    planned_long_edge=resolution,
                )
                predicted = self._grounder(query)
                trials.append(
                    GroundingTrial(
                        fixture_id=fixture.fixture_id,
                        split=fixture.split.value,
                        template_id=fixture.template_id,
                        display_id=query.display_id,
                        target_control_id=fixture.target_control_id,
                        target_bounds=fixture.target_bounds_desktop_pt,
                        predicted_desktop_point=predicted,
                        backing_scale=fixture.backing_scale,
                        distractor_count=fixture.distractor_count,
                        crop_ratio=observation.crop_ratio,
                        planned_long_edge=resolution,
                    )
                )
        return score_grounding(trials, excluded=fixture_set.exclusions)


def score_grounding(
    trials: Sequence[GroundingTrial],
    *,
    excluded: Sequence[GroundingExclusion] = (),
) -> GroundingBenchmarkReport:
    """Aggregate hit rate and pixel error overall, by size/scale/crop/display."""

    for trial in trials:
        if trial.split == SplitName.FROZEN_RELEASE.value:
            raise FrozenSplitAccessError("frozen_release is held out")
    attempts = [
        GroundingAttempt(
            attempt_id=f"ga-{index:05d}",
            target_control_id=trial.target_control_id,
            clicked_point=trial.predicted_desktop_point,
            target_bounds=trial.target_bounds,
            backing_scale=trial.backing_scale,
            distractor_count=trial.distractor_count,
            crop_ratio=trial.crop_ratio,
        )
        for index, trial in enumerate(trials)
    ]
    display_groups: dict[str, list[GroundingAttempt]] = {}
    for trial, attempt in zip(trials, attempts, strict=True):
        display_groups.setdefault(trial.display_id, []).append(attempt)
    by_display = {
        display_id: _group(display_id, items)
        for display_id, items in sorted(display_groups.items())
    }
    split_counts: dict[str, int] = {}
    for trial in trials:
        split_counts[trial.split] = split_counts.get(trial.split, 0) + 1
    return GroundingBenchmarkReport(
        fixtures_used=len({trial.fixture_id for trial in trials}),
        trials=len(trials),
        resolutions=tuple(sorted({trial.planned_long_edge for trial in trials})),
        split_counts=split_counts,
        diagnostics=diagnose_grounding(attempts),
        by_display=by_display,
        excluded=tuple(excluded),
        frozen_release_opened=False,
    )


__all__ = [
    "BENCHMARK_VERSION",
    "DEVELOPMENT_SPLITS",
    "SELECTION_RULE",
    "ExclusionReason",
    "Grounder",
    "GroundingBenchmarkConfig",
    "GroundingBenchmarkReport",
    "GroundingBenchmarkRunner",
    "GroundingExclusion",
    "GroundingFixture",
    "GroundingFixtureSet",
    "GroundingQuery",
    "GroundingTrial",
    "build_development_fixtures",
    "score_grounding",
]
