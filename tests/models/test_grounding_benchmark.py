"""Offline grounding benchmark over dev/validation fixtures (release split closed)."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from pip_core.models.backends.reference import ReferenceGroundingBackend
from pip_core.models.contracts import (
    AdapterRequest,
    ImagePayload,
    ReasoningMode,
    SamplingConfig,
)
from pip_core.perception import PerceptionPreprocessor, PerceptionSource, PreprocessConfig
from pip_core.perception.errors import GroundingBenchmarkError
from pip_core.perception.grounding_benchmark import (
    ExclusionReason,
    GroundingBenchmarkConfig,
    GroundingBenchmarkRunner,
    GroundingExclusion,
    GroundingQuery,
    GroundingTrial,
    build_development_fixtures,
    score_grounding,
)
from pip_core.schemas import Point, Region
from pip_eval.splits.manifest import FrozenSplitAccessError, SplitName
from pip_eval.worlds import SyntheticWorld

PREPROCESSOR = PerceptionPreprocessor()
ADAPTER = ReferenceGroundingBackend()


def reference_grounder(query: GroundingQuery) -> Point:
    result = PREPROCESSOR.preprocess(
        PerceptionSource(observation=query.observation, image_bytes=query.frame_bytes),
        PreprocessConfig(target_long_edge=query.planned_long_edge),
    )
    request = AdapterRequest(
        request_id="req-benchmark",
        run_id="run-benchmark",
        step_id="step-benchmark",
        observation_id=query.observation.observation_id,
        prompt_text=query.goal_text,
        images=(
            ImagePayload(
                media_type=result.media_type,
                width_px=result.output_width_px,
                height_px=result.output_height_px,
                sha256=result.model_input_sha256,
                data=result.transient_image_bytes,
            ),
        ),
        reasoning_mode=ReasoningMode.DIRECT,
        sampling=SamplingConfig(),
        max_output_tokens=64,
    )
    document = json.loads(ADAPTER.generate(request).raw_text)
    return result.transform.model_to_desktop(Point(x=document["x"], y=document["y"]))


@pytest.fixture(scope="module")
def fixture_set():
    return build_development_fixtures(
        GroundingBenchmarkConfig(seeds_per_template=3, max_fixtures=32)
    )


def test_fixtures_are_development_only_and_cover_both_scales(fixture_set) -> None:
    assert len(fixture_set.fixtures) >= 6
    splits = {fixture.split for fixture in fixture_set.fixtures}
    assert splits == {
        SplitName.DEV_FAILURE_POOL,
        SplitName.SANDBOX_VALIDATION,
    }
    scales = {fixture.backing_scale for fixture in fixture_set.fixtures}
    assert scales == {1.0, 2.0}
    for fixture in fixture_set.fixtures:
        assert fixture.split is not SplitName.FROZEN_RELEASE
        assert fixture.target_label in fixture.goal_text
        assert fixture.crop_ratio > 0.0
        assert fixture.target_bounds_desktop_pt.width > 0
    assert fixture_set.exclusions
    reasons = {exclusion.reason for exclusion in fixture_set.exclusions}
    assert reasons <= set(ExclusionReason)


def test_hidden_target_geometry_comes_from_the_runtime_snapshot(fixture_set) -> None:
    fixture = next(
        item
        for item in fixture_set.fixtures
        if item.template_id == "tmpl-form-a"
        and item.crop_ratio == pytest.approx(1.0)
    )
    world = SyntheticWorld(fixture.world_spec)
    world.reset(fixture.seed)
    controls = world.hidden_snapshot().controls
    submit = next(
        control
        for control in controls.values()
        if control.kind.value == "button" and control.label == "Submit"
    )
    assert fixture.target_control_id == submit.control_id
    assert fixture.target_bounds_desktop_pt == submit.bounds
    assert fixture.target_bounds_desktop_pt != next(
        item.bounds for item in fixture.world_spec.controls if item.label == "Submit"
    )


def test_benchmark_measures_hit_rate_by_size_scale_crop_and_display(fixture_set) -> None:
    report = GroundingBenchmarkRunner(reference_grounder).run(
        fixture_set, resolutions=(224, 448, 1024)
    )
    assert report.frozen_release_opened is False
    assert report.trials == len(fixture_set.fixtures) * 3
    assert report.fixtures_used == len(fixture_set.fixtures)
    assert report.diagnostics.hit_rate >= 0.95
    assert report.diagnostics.mean_pixel_error <= 2.0
    assert report.diagnostics.p95_pixel_error <= 4.0
    assert set(report.split_counts) == {
        SplitName.DEV_FAILURE_POOL.value,
        SplitName.SANDBOX_VALIDATION.value,
    }
    assert SplitName.FROZEN_RELEASE.value not in report.split_counts
    assert report.resolutions == (224, 448, 1024)
    assert report.diagnostics.by_size
    assert {
        group
        for group in report.diagnostics.by_size
    } <= {"xs_lt_24px", "sm_24_43px", "md_44_87px", "lg_ge_88px"}
    assert set(report.diagnostics.by_scale) == {"1x", "2x"}
    assert set(report.diagnostics.by_crop) == {
        "full_frame",
        "zoom_0.5_0.99",
        "zoom_lt_0.5",
    }
    assert set(report.by_display) == {"display-0"}
    assert report.by_display["display-0"].attempts == report.trials
    assert report.group("size", "sm_24_43px").attempts >= 1
    assert report.group("size", "md_44_87px").attempts >= 1
    assert report.excluded == fixture_set.exclusions


def test_benchmark_exclusions_are_explicit_and_bounded() -> None:
    fixture_set = build_development_fixtures(
        GroundingBenchmarkConfig(
            seeds_per_template=1, crop_ratios=(1.0, 0.25), max_fixtures=12
        )
    )
    for exclusion in fixture_set.exclusions:
        assert exclusion.detail
        assert exclusion.reason in set(ExclusionReason)
        assert exclusion.crop_ratio <= 1.0


def test_frozen_release_config_is_refused_by_the_typed_config() -> None:
    with pytest.raises(ValidationError, match="frozen held-out release"):
        GroundingBenchmarkConfig(splits=(SplitName.FROZEN_RELEASE,))


def test_frozen_release_is_refused_even_with_a_bypassed_config() -> None:
    forged = GroundingBenchmarkConfig.model_construct(
        splits=(SplitName.FROZEN_RELEASE,),
        templates=None,
        seeds_per_template=1,
        seed_base=0,
        crop_ratios=(1.0,),
        max_fixtures=1,
    )
    with pytest.raises(FrozenSplitAccessError):
        build_development_fixtures(forged)


def test_unknown_templates_are_refused() -> None:
    with pytest.raises(GroundingBenchmarkError, match="not part of the selected"):
        build_development_fixtures(
            GroundingBenchmarkConfig(
                templates=("tmpl-impossible-missing",), seeds_per_template=1
            )
        )


def synthetic_trial(
    *,
    target: Region,
    predicted: Point,
    split: str = SplitName.DEV_FAILURE_POOL.value,
    display: str = "display-0",
) -> GroundingTrial:
    return GroundingTrial(
        fixture_id="fixture-synthetic",
        split=split,
        template_id="tmpl-synthetic",
        display_id=display,
        target_control_id="control-synthetic",
        target_bounds=target,
        predicted_desktop_point=predicted,
        backing_scale=1.0,
        distractor_count=0,
        crop_ratio=1.0,
        planned_long_edge=448,
    )


def test_scoring_buckets_every_target_size_and_counts_misses() -> None:
    trials = [
        synthetic_trial(
            target=Region(x=10.0, y=10.0, width=12.0, height=12.0),
            predicted=Point(x=16.0, y=16.0),
        ),
        synthetic_trial(
            target=Region(x=100.0, y=10.0, width=30.0, height=30.0),
            predicted=Point(x=115.0, y=25.0),
        ),
        synthetic_trial(
            target=Region(x=200.0, y=10.0, width=50.0, height=50.0),
            predicted=Point(x=260.0, y=90.0),
        ),
        synthetic_trial(
            target=Region(x=400.0, y=10.0, width=120.0, height=120.0),
            predicted=Point(x=460.0, y=70.0),
            display="display-1",
        ),
    ]
    report = score_grounding(trials)
    assert set(report.diagnostics.by_size) == {
        "xs_lt_24px",
        "sm_24_43px",
        "md_44_87px",
        "lg_ge_88px",
    }
    assert report.diagnostics.by_size["md_44_87px"].hits == 0
    assert report.diagnostics.by_size["md_44_87px"].mean_pixel_error > 0.0
    assert report.diagnostics.hit_rate == pytest.approx(0.75)
    assert set(report.by_display) == {"display-0", "display-1"}
    assert report.by_display["display-1"].attempts == 1


def test_frozen_trials_are_rejected_by_the_record() -> None:
    with pytest.raises(ValidationError, match="frozen_release"):
        synthetic_trial(
            target=Region(x=1.0, y=1.0, width=10.0, height=10.0),
            predicted=Point(x=5.0, y=5.0),
            split=SplitName.FROZEN_RELEASE.value,
        )


def test_frozen_trial_is_refused_even_when_constructed_around_validation() -> None:
    forged = GroundingTrial.model_construct(
        fixture_id="forged",
        split=SplitName.FROZEN_RELEASE.value,
        template_id="tmpl",
        display_id="display-0",
        target_control_id="control",
        target_bounds=Region(x=0.0, y=0.0, width=1.0, height=1.0),
        predicted_desktop_point=Point(x=0.0, y=0.0),
        backing_scale=1.0,
        distractor_count=0,
        crop_ratio=1.0,
        planned_long_edge=448,
    )
    with pytest.raises(FrozenSplitAccessError):
        score_grounding([forged])


def test_grounding_query_carries_no_hidden_fields(fixture_set) -> None:
    assert GroundingQuery.__dataclass_fields__.keys() == {
        "fixture_id",
        "split",
        "frame_bytes",
        "observation",
        "goal_text",
        "display_id",
        "planned_long_edge",
    }
    exclusion = GroundingExclusion(
        template_id="tmpl-form-a",
        seed=1,
        crop_ratio=0.5,
        reason=ExclusionReason.TARGET_OUTSIDE_CROP,
        detail="target larger than crop",
    )
    assert exclusion.fixture_id.startswith("gx-tmpl-form-a")
