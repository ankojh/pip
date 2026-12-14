"""Paired synthetic benchmark: pixel-only vs AX/OCR/hybrid/zoom/role routing (M4·1).

All fixture worlds are synthetic and resettable; no real model, desktop or
permission is involved. Paired cluster statistics come from M0·4
``compute_clustered_stats`` over identical initial worlds per seed.
"""

from __future__ import annotations

import math

from benchmark_harness import (
    GOAL_TEXT,
    VARIANT_ORDER,
    AccentCropGrounder,
    HybridVariant,
    PixelOnlyVariant,
    RoleRoutedVariant,
    ZoomRefineVariant,
    detect_coarse_pixel_candidate,
    missing_channel_fallback_cases,
    run_paired_benchmark,
    small_target_world_spec,
    target_bounds_for_seed,
    zoom_refinement,
)

from pip_core.models.backends.pixels import AccentProfile, find_accent_regions
from pip_core.perception.fusion import FusionChannel
from pip_core.perception.transforms import ModelCoordinateTransform
from pip_core.perception.zoom_refine import CoarseGrounding, ZoomRefineGrounder
from pip_core.schemas import PerceptionChannel, Point, Region
from pip_eval.experiments import ComparisonDirection, ExperimentVerdict, TrialOutcomeStatus
from pip_eval.worlds import SyntheticWorld
from pip_eval.worlds.models import WorldSpec


def test_paired_small_target_benchmark_reports_precision_tails_memory_and_stats() -> None:
    report = run_paired_benchmark()
    assert report.stats.cluster_count == 10
    assert report.stats.small_sample_warning is None
    assert report.paired_frame_hashes_identical is True
    assert set(report.observed_channel_sets) == set(VARIANT_ORDER)
    assert report.observed_channel_sets["pixel_only"] == ("pixels",)
    assert report.observed_channel_sets["zoom_refine"] == ("pixels",)
    assert set(report.observed_channel_sets["hybrid"]) == {"pixels", "ax", "ocr"}
    assert set(report.observed_channel_sets["role_routed"]) == {"pixels", "ax", "ocr"}

    # Pixel-only baseline stands on its own where included; on tiny targets the
    # synthetic coarse error leaves a measurable deficit that variants close.
    baseline_precision = report.precision["pixel_only"]
    assert 0.3 <= baseline_precision < 1.0
    for variant in ("ax", "ocr", "hybrid", "zoom_refine", "role_routed"):
        assert report.precision[variant] == 1.0

    denominators = {arm.arm_id: arm for arm in report.stats.arm_denominators}
    assert set(denominators) == set(VARIANT_ORDER)
    for variant in VARIANT_ORDER:
        assert denominators[variant].total_attempted == 20
        assert denominators[variant].false_completions == 0
        assert math.isclose(
            denominators[variant].primary_metric_value,
            report.precision[variant],
            abs_tol=1e-12,
        )
    comparisons = {c.variant_arm_id: c for c in report.stats.comparisons}
    for variant in ("ax", "ocr", "hybrid", "zoom_refine", "role_routed"):
        comparison = comparisons[variant]
        assert comparison.baseline_arm_id == "pixel_only"
        assert comparison.improvement_delta == 1.0 - baseline_precision
        assert comparison.direction is ComparisonDirection.IMPROVED
        assert comparison.meets_minimum_effect is True
    assert report.stats.verdict is ExperimentVerdict.IMPROVED
    assert report.stats.finalist_arm_id in {
        "ax",
        "ocr",
        "hybrid",
        "zoom_refine",
        "role_routed",
    }
    assert all(guardrail.passed for guardrail in report.stats.guardrails)

    # Controlled warmness: every paired arm ran a cold attempt then a warm cached
    # attempt on the same frame; cold latency tails and warm p50 are reported.
    for trial in report.trials:
        assert trial.initial_state_hash == trial.reset_log[0].expected_state_hash
        for reset in trial.reset_log:
            assert (
                reset.expected_state_hash
                == reset.restored_state_hash
                == trial.initial_state_hash
            )
            assert reset.cache_reset is True
            assert reset.memory_reset is True
        for arm in trial.arms:
            assert [attempt.attempt_index for attempt in arm.attempts] == [0, 1]
            assert all(
                attempt.status is TrialOutcomeStatus.COMPLETED for attempt in arm.attempts
            )
            assert arm.total_attempted == 2
    for variant in VARIANT_ORDER:
        tails = report.cold_latency_tails_ms[variant]
        assert set(tails) == {"p50_ms", "p95_ms", "max_ms"}
        assert 0.0 <= tails["p50_ms"] <= tails["p95_ms"] <= tails["max_ms"]
        assert math.isfinite(tails["max_ms"])
        assert report.warm_latency_p50_ms[variant] >= 0.0
        assert report.warm_latency_p50_ms[variant] < report.cold_latency_p50_ms[variant]
        assert report.peak_memory_bytes[variant] > 0
        # Every variant decodes the native frame; zoom adds a crop buffer.
        assert report.peak_memory_bytes[variant] >= report.peak_memory_bytes["pixel_only"]
    assert report.peak_memory_bytes["zoom_refine"] > report.peak_memory_bytes["pixel_only"]


def test_missing_stale_denied_and_disabled_channels_fall_back_to_pixels() -> None:
    cases = missing_channel_fallback_cases(seed=3)

    for name in ("missing_both", "denied_both", "disabled_all"):
        case = cases[name]
        assert case["pixel_only_fallback"] is True
        assert case["falls_back_to_pixel_point"] is True
        assert case["fused"].active_channels == (FusionChannel.PIXELS,)
        assert case["fused"].elements == ()
        assert all(not report["user_prompt_issued"] for report in case["reports"].values())

    missing = cases["missing_both"]["reports"]
    assert missing["ax"]["drop_reason"] == "missing"
    assert missing["ax"]["absent_reason"] == "missing_artifact"
    assert missing["ocr"]["drop_reason"] == "missing"
    assert missing["ocr"]["absent_reason"] == "missing_artifact"

    denied = cases["denied_both"]["reports"]
    assert denied["ax"]["drop_reason"] == "denied"
    assert denied["ax"]["absent_reason"] == "unsupported_capability"
    assert denied["ocr"]["drop_reason"] == "revoked"
    assert denied["ocr"]["absent_reason"] == "unsupported_capability"

    disabled = cases["disabled_all"]["reports"]
    assert disabled["ax"]["drop_reason"] == "disabled"
    assert disabled["ax"]["absent_reason"] == "not_applicable"
    assert disabled["ocr"]["drop_reason"] == "disabled"
    assert disabled["ocr"]["absent_reason"] == "not_applicable"

    # One channel failing drops visibly while the other fresh channel still
    # contributes; it never names a stale/denied element as active.
    denied_ax = cases["denied_ax"]
    assert denied_ax["fused"].active_channels == (
        FusionChannel.PIXELS,
        FusionChannel.OCR,
    )
    assert denied_ax["pixel_only_fallback"] is False
    assert denied_ax["reports"]["ax"]["drop_reason"] == "denied"
    assert denied_ax["reports"]["ocr"]["active"] is True
    assert denied_ax["point"] != cases["missing_both"]["point"]

    revoked_ocr = cases["revoked_ocr"]
    assert revoked_ocr["fused"].active_channels == (
        FusionChannel.PIXELS,
        FusionChannel.AX,
    )
    assert revoked_ocr["reports"]["ocr"]["drop_reason"] == "revoked"
    assert revoked_ocr["reports"]["ax"]["active"] is True

    stale_ax = cases["stale_ax"]
    assert stale_ax["fused"].active_channels == (
        FusionChannel.PIXELS,
        FusionChannel.OCR,
    )
    assert stale_ax["reports"]["ax"]["drop_reason"] == "stale"
    assert stale_ax["reports"]["ax"]["absent_reason"] == "expired"

    epoch_ocr = cases["epoch_ocr"]
    assert epoch_ocr["fused"].active_channels == (
        FusionChannel.PIXELS,
        FusionChannel.AX,
    )
    assert epoch_ocr["reports"]["ocr"]["drop_reason"] == "geometry_epoch_mismatch"
    assert epoch_ocr["reports"]["ocr"]["absent_reason"] == "expired"

    for name in ("denied_ax", "revoked_ocr", "stale_ax", "epoch_ocr"):
        assert all(
            not report["user_prompt_issued"] for report in cases[name]["reports"].values()
        )

    # Same behaviour for the single-channel and disabled-zoom evidence paths.
    assert cases["single_ax_denied"]["pixel_only_fallback"] is True
    assert cases["single_ocr_revoked"]["pixel_only_fallback"] is True


def test_zoom_and_role_routed_variants_produce_expected_structured_evidence() -> None:
    seed = 1
    world = SyntheticWorld(small_target_world_spec(seed))
    world.reset(seed)
    observation = world.observe(
        (
            PerceptionChannel.PIXELS,
            PerceptionChannel.AX,
            PerceptionChannel.OCR,
        )
    )
    target = target_bounds_for_seed(seed)

    zoom_point, refined, _memory, evidence = zoom_refinement(observation)
    assert refined is True
    assert evidence["trigger"] == "small_target"
    assert target.contains(zoom_point)

    disabled_point, disabled_refined, _memory, disabled_evidence = zoom_refinement(
        observation, fault="disabled"
    )
    assert disabled_refined is False
    assert disabled_evidence["trigger"] == "disabled"
    assert disabled_evidence["attempted"] is False
    assert disabled_point == detect_coarse_pixel_candidate(observation).coarse_point_desktop

    hybrid_variant = HybridVariant()
    hybrid_outcome = hybrid_variant.ground(observation, GOAL_TEXT)
    assert target.contains(hybrid_outcome.point)
    assert set(hybrid_outcome.active_channels) >= {
        FusionChannel.PIXELS,
        FusionChannel.AX,
        FusionChannel.OCR,
    }
    assert hybrid_outcome.conflicts >= 1  # AX wins over the overlapping OCR label
    assert hybrid_outcome.used_role_routing is False

    role_variant = RoleRoutedVariant()
    role_outcome = role_variant.ground(observation, GOAL_TEXT)
    assert target.contains(role_outcome.point)
    assert role_outcome.used_role_routing is True
    assert role_outcome.conflicts >= 1
    assert set(role_outcome.active_channels) >= {
        FusionChannel.PIXELS,
        FusionChannel.AX,
        FusionChannel.OCR,
    }

    zoom_variant = ZoomRefineVariant()
    zoom_outcome = zoom_variant.ground(observation, GOAL_TEXT)
    assert target.contains(zoom_outcome.point)
    assert zoom_outcome.used_zoom_refine is True

    pixel_variant = PixelOnlyVariant()
    pixel_outcome = pixel_variant.ground(observation, GOAL_TEXT)
    assert pixel_outcome.active_channels == (FusionChannel.PIXELS,)
    assert pixel_outcome.pixel_only_fallback is True
    # Seed 1 is a coarse hit; the refined zoom point still lands on the exact target.
    assert target.contains(pixel_outcome.point)


def test_pixel_only_baseline_stands_on_its_own_for_regular_large_targets() -> None:
    # The pixel-only baseline is not weak by construction: on regular-sized
    # controls it hits every time with no optional channel and no zoom trigger.
    for seed in range(1, 7):
        spec = small_target_world_spec(seed)
        large_controls = []
        for control in spec.controls:
            if control.control_id == "target":
                size = 56.0
                center = (
                    control.bounds.x + control.bounds.width / 2.0,
                    control.bounds.y + control.bounds.height / 2.0,
                )
                large_controls.append(
                    control.model_copy(
                        update={
                            "bounds": Region(
                                x=center[0] - size / 2.0,
                                y=center[1] - size / 2.0,
                                width=size,
                                height=size,
                            )
                        }
                    )
                )
            else:
                large_controls.append(control)
        large_spec: WorldSpec = spec.model_copy(update={"controls": large_controls})
        world = SyntheticWorld(large_spec)
        world.reset(seed)
        target = world.hidden_snapshot().controls["target"].bounds
        observation = world.observe((PerceptionChannel.PIXELS,))
        detection = detect_coarse_pixel_candidate(observation)
        assert target.contains(detection.coarse_point_desktop), f"pixel baseline missed seed {seed}"
        assert detection.native_size_px > 44.0
        point, refined, _memory, evidence = zoom_refinement(observation)
        assert refined is False
        assert evidence["trigger"] == "not_needed"
        assert target.contains(point)
        assert point == detection.coarse_point_desktop


def test_zoom_roi_is_actually_native_fidelity_on_synthetic_world() -> None:
    world = SyntheticWorld(small_target_world_spec(2))
    world.reset(2)
    observation = world.observe((PerceptionChannel.PIXELS,))
    frame = observation.frame
    detection = detect_coarse_pixel_candidate(observation)
    transform = ModelCoordinateTransform.build(
        model_width_px=frame.width_px,
        model_height_px=frame.height_px,
        crop_region_px=Region(
            x=0.0, y=0.0, width=float(frame.width_px), height=float(frame.height_px)
        ),
        capture_width_px=frame.width_px,
        capture_height_px=frame.height_px,
        capture_transform=observation.observation.coordinate_transform,
        backing_scale=frame.backing_scale,
    )
    coarse = CoarseGrounding(
        point_desktop=detection.coarse_point_desktop,
        bounds_desktop_points=detection.bounds_desktop,
    )
    result = ZoomRefineGrounder().refine(
        image_bytes=frame.png_bytes,
        transform=transform,
        coarse=coarse,
        refiner=AccentCropGrounder(),
        observation_id=observation.observation_id,
    )
    assert result.refined is True
    assert result.roi is not None
    assert result.refined_transform is not None
    assert result.refined_transform.model_width_px == result.roi.crop_width_px
    assert result.refined_transform.model_height_px == result.roi.crop_height_px
    crop_point = result.refined_point_crop_px
    assert crop_point is not None
    capture_point = Point(
        x=result.roi.crop_region_capture_px.x + crop_point.x,
        y=result.roi.crop_region_capture_px.y + crop_point.y,
    )
    expected_desktop = observation.observation.coordinate_transform.image_to_desktop(
        capture_point
    )
    assert abs(expected_desktop.x - (result.refined_point_desktop or Point(x=0, y=0)).x) < 1e-9
    assert abs(expected_desktop.y - (result.refined_point_desktop or Point(x=0, y=0)).y) < 1e-9
    # Crop region lies inside the native frame.
    assert result.roi.crop_region_capture_px.x >= 0.0
    assert result.roi.crop_region_capture_px.y >= 0.0
    assert (
        result.roi.crop_region_capture_px.x + result.roi.crop_width_px
        <= frame.width_px
    )
    assert (
        result.roi.crop_region_capture_px.y + result.roi.crop_height_px
        <= frame.height_px
    )
    # The synthetic world actually contains one accent target region.
    regions = find_accent_regions(
        frame.png_bytes,
        AccentProfile(min_area_px=4),
        adapter_id="test-verify",
    )
    assert len(regions) == 1
    assert regions[0].area > 0
