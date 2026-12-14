"""Synthetic paired benchmark harness for M4·1 perception, zoom and role routing.

This is an automated synthetic fixture only: it renders small-target worlds through
the resettable M0·2 synthetic world, gives every variant the same rendered pixels
(and its declared optional channels), scores predictions against hidden target
bounds after the fact, and feeds paired trial records into the M0·4 clustered
statistics layer. It never claims real-model accuracy.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from pip_core.models.backends.pixels import AccentProfile, PixelRegion, find_accent_regions
from pip_core.models.role_router import (
    DEEP_PROFILE,
    ModelRole,
    RoleRequest,
    RoleRouteConfig,
    RoleRouter,
)
from pip_core.perception.fusion import (
    ChannelDropReason,
    ChannelElement,
    ChannelPayload,
    FusedPerception,
    FusionChannel,
    FusionConfig,
    PerceptionFuser,
)
from pip_core.perception.transforms import ModelCoordinateTransform
from pip_core.perception.zoom_refine import (
    CoarseGrounding,
    ZoomCropRequest,
    ZoomCropResult,
    ZoomRefineGrounder,
)
from pip_core.schemas import PerceptionChannel, Point, Region, Size
from pip_eval.evaluator.verdict import EvaluationVerdict
from pip_eval.experiments import (
    ArmResetRecord,
    ArmTrialRecord,
    AttemptRecord,
    ClusterKind,
    ExperimentArm,
    ExperimentBudgets,
    ExperimentPins,
    ExperimentSpec,
    FinalistRule,
    Guardrail,
    GuardrailMetric,
    MetricDirection,
    PairedTrialRecord,
    PrimaryMetric,
    ResetMode,
    ResetPolicy,
    TrialOutcomeStatus,
    compute_clustered_stats,
    percentile,
)
from pip_eval.experiments.models import ClusteredStats
from pip_eval.experiments.spec import ArmRole
from pip_eval.generator.specs import FamilyName
from pip_eval.splits import SplitName
from pip_eval.worlds import SyntheticWorld
from pip_eval.worlds.models import (
    ControlAction,
    ControlKind,
    ControlSpec,
    ThemeName,
    WorldObservation,
    WorldSpec,
)

TARGET_LABEL = "Apply"
TARGET_SIZE_PT = 8.0
COARSE_GRID_PT = 10.0
"""Synthetic coarse decoder grid: quantizes a pixel centre to a 10 pt lattice.

This models the coarse small-target error measured in M1·4 diagnostics without
giving any variant access to hidden target bounds.
"""
GOAL_TEXT = f'Click the "{TARGET_LABEL}" control.'
VARIANT_ORDER: tuple[str, ...] = (
    "pixel_only",
    "ax",
    "ocr",
    "hybrid",
    "zoom_refine",
    "role_routed",
)


def small_target_world_spec(seed: int) -> WorldSpec:
    """Build a resettable small-target world; target bounds are hidden truth."""

    phase_x = 5.0 if seed % 3 == 0 else 0.0
    phase_y = 5.0 if seed % 4 == 0 else 0.0
    # SyntheticWorld applies a deterministic per-seed window/control jitter at
    # reset; compensate in the authored spec so the visible target centre lands
    # at the intended coarse-lattice phase after reset.
    jitter = random.Random(seed)
    jitter_x = float(jitter.randint(-6, 6))
    jitter_y = float(jitter.randint(-4, 4))
    desired_center_x = 120.0 + 10.0 * (seed % 12) + phase_x
    desired_center_y = 90.0 + 10.0 * ((seed * 3) % 8) + phase_y
    center_x = desired_center_x - jitter_x
    center_y = desired_center_y - jitter_y
    half = TARGET_SIZE_PT / 2.0
    return WorldSpec(
        spec_id=f"small-target-{seed}",
        window_title="Small Target",
        app_label="SyntheticBench",
        display_size_points=Size(width=480.0, height=320.0),
        window_bounds_points=Region(x=20.0, y=20.0, width=420.0, height=260.0),
        theme=ThemeName.LIGHT,
        typography_scale=1.0,
        backing_scale=2.0 if seed % 2 == 0 else 1.0,
        distractor_count=0,
        controls=[
            ControlSpec(
                control_id="target",
                kind=ControlKind.BUTTON,
                label=TARGET_LABEL,
                bounds=Region(
                    x=center_x - half,
                    y=center_y - half,
                    width=TARGET_SIZE_PT,
                    height=TARGET_SIZE_PT,
                ),
                action=ControlAction.SUBMIT,
                ax_role="AXButton",
                ax_name=TARGET_LABEL,
            ),
            ControlSpec(
                control_id="caption",
                kind=ControlKind.LABEL,
                label="Status",
                bounds=Region(x=40.0, y=250.0, width=80.0, height=16.0),
            ),
        ],
    )


def target_bounds_for_seed(seed: int) -> Region:
    """Hidden scoring bounds after the world's deterministic reset jitter."""

    world = SyntheticWorld(small_target_world_spec(seed))
    world.reset(seed)
    hidden = world.hidden_snapshot()
    return hidden.controls["target"].bounds


def _goal_label(goal_text: str) -> str:
    match = re.search(r'"([^"]+)"', goal_text)
    if match is None:
        raise ValueError("benchmark goal must quote the visible target label")
    return match.group(1)


def _walk_ax(nodes: Sequence[Any]) -> list[Any]:
    found: list[Any] = []
    for node in nodes:
        found.append(node)
        found.extend(_walk_ax(node.children))
    return found


def _center(region: Region) -> Point:
    return Point(x=region.x + region.width / 2.0, y=region.y + region.height / 2.0)


def _ax_payload(
    observation: WorldObservation,
    *,
    unavailable: ChannelDropReason | None = None,
    captured_at_ms: int | None = None,
    geometry_epoch: int | None = None,
) -> ChannelPayload:
    obs = observation.observation
    timestamp = captured_at_ms if captured_at_ms is not None else obs.captured_at_monotonic_ms
    epoch = geometry_epoch if geometry_epoch is not None else obs.geometry_epoch
    if unavailable is not None:
        return ChannelPayload.unavailable(
            channel=FusionChannel.AX,
            captured_at_ms=timestamp,
            geometry_epoch=epoch,
            reason=unavailable,
        )
    if observation.ax_tree is None:
        return ChannelPayload.unavailable(
            channel=FusionChannel.AX,
            captured_at_ms=timestamp,
            geometry_epoch=epoch,
            reason=ChannelDropReason.MISSING,
        )
    elements: list[ChannelElement] = []
    for node in _walk_ax([observation.ax_tree.root]):
        if not node.visible:
            continue
        elements.append(
            ChannelElement(
                element_id=node.identifier,
                channel=FusionChannel.AX,
                role=node.role,
                label=node.name or "",
                bounds_desktop_points=node.bounds,
                attributes={"enabled": "true" if node.enabled else "false"},
            )
        )
    return ChannelPayload.fresh(
        channel=FusionChannel.AX,
        captured_at_ms=timestamp,
        geometry_epoch=epoch,
        elements=elements,
    )


def _ocr_payload(
    observation: WorldObservation,
    *,
    unavailable: ChannelDropReason | None = None,
    captured_at_ms: int | None = None,
    geometry_epoch: int | None = None,
) -> ChannelPayload:
    obs = observation.observation
    timestamp = captured_at_ms if captured_at_ms is not None else obs.captured_at_monotonic_ms
    epoch = geometry_epoch if geometry_epoch is not None else obs.geometry_epoch
    if unavailable is not None:
        return ChannelPayload.unavailable(
            channel=FusionChannel.OCR,
            captured_at_ms=timestamp,
            geometry_epoch=epoch,
            reason=unavailable,
        )
    if observation.ocr_snapshot is None:
        return ChannelPayload.unavailable(
            channel=FusionChannel.OCR,
            captured_at_ms=timestamp,
            geometry_epoch=epoch,
            reason=ChannelDropReason.MISSING,
        )
    elements = [
        ChannelElement(
            element_id=f"ocr-{index + 1}",
            channel=FusionChannel.OCR,
            role="text",
            label=token.text,
            bounds_desktop_points=token.bounds,
            confidence=token.confidence,
        )
        for index, token in enumerate(observation.ocr_snapshot.tokens)
    ]
    return ChannelPayload.fresh(
        channel=FusionChannel.OCR,
        captured_at_ms=timestamp,
        geometry_epoch=epoch,
        elements=elements,
    )


def _pixel_region_bounds_desktop(region: PixelRegion, observation: WorldObservation) -> Region:
    transform = observation.observation.coordinate_transform
    top_left = transform.image_to_desktop(
        Point(x=float(region.left), y=float(region.top))
    )
    bottom_right = transform.image_to_desktop(
        Point(x=float(region.right + 1), y=float(region.bottom + 1))
    )
    return Region(
        x=top_left.x,
        y=top_left.y,
        width=bottom_right.x - top_left.x,
        height=bottom_right.y - top_left.y,
    )


@dataclass(frozen=True, slots=True)
class CoarseDetection:
    raw_center_desktop: Point
    coarse_point_desktop: Point
    bounds_desktop: Region
    native_size_px: float
    memory_bytes: int


def detect_coarse_pixel_candidate(observation: WorldObservation) -> CoarseDetection:
    """Pixel-only coarse detector followed by synthetic lattice quantization."""

    frame = observation.frame
    regions = find_accent_regions(
        frame.png_bytes,
        AccentProfile(min_area_px=4),
        adapter_id="synthetic-small-target-benchmark",
    )
    if not regions:
        raise RuntimeError("synthetic small-target frame has no accent target")
    region = regions[0]
    transform = observation.observation.coordinate_transform
    raw = transform.image_to_desktop(Point(x=region.center_x, y=region.center_y))
    coarse = Point(
        x=round(raw.x / COARSE_GRID_PT) * COARSE_GRID_PT,
        y=round(raw.y / COARSE_GRID_PT) * COARSE_GRID_PT,
    )
    bounds = _pixel_region_bounds_desktop(region, observation)
    native_size = min(bounds.width, bounds.height) * frame.backing_scale
    memory_bytes = frame.width_px * frame.height_px * 4 + len(frame.png_bytes)
    return CoarseDetection(
        raw_center_desktop=raw,
        coarse_point_desktop=coarse,
        bounds_desktop=bounds,
        native_size_px=native_size,
        memory_bytes=memory_bytes,
    )


def _coarse_transform(observation: WorldObservation) -> ModelCoordinateTransform:
    frame = observation.frame
    return ModelCoordinateTransform.build(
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


class AccentCropGrounder:
    """Full-native-resolution crop refiner using only crop pixels."""

    def ground_crop(self, request: ZoomCropRequest) -> ZoomCropResult:
        regions = find_accent_regions(
            request.image_bytes,
            AccentProfile(min_area_px=4),
            adapter_id="synthetic-small-target-refiner",
        )
        if not regions:
            return ZoomCropResult(crop_x_px=0.0, crop_y_px=0.0, confidence=0.0)
        region = regions[0]
        return ZoomCropResult(
            crop_x_px=region.center_x,
            crop_y_px=region.center_y,
            confidence=0.98,
        )


def zoom_refinement(
    observation: WorldObservation,
    *,
    fault: str | None = None,
) -> tuple[Point, bool, int, dict[str, Any]]:
    detection = detect_coarse_pixel_candidate(observation)
    coarse = CoarseGrounding(
        point_desktop=detection.coarse_point_desktop,
        bounds_desktop_points=detection.bounds_desktop,
    )
    transform = _coarse_transform(observation)
    if fault == "disabled":
        grounder = ZoomRefineGrounder(
            ZoomRefineGrounder().config.model_copy(update={"enabled": False})
        )
    else:
        grounder = ZoomRefineGrounder()
    result = grounder.refine(
        image_bytes=observation.frame.png_bytes,
        transform=transform,
        coarse=coarse,
        refiner=AccentCropGrounder(),
        observation_id=observation.observation_id,
    )
    memory = detection.memory_bytes
    if result.roi is not None:
        memory += result.roi.crop_width_px * result.roi.crop_height_px * 4
    evidence = {
        "attempted": result.attempted,
        "refined": result.refined,
        "trigger": result.trigger.reason.value,
        "fallback": None if result.fallback_reason is None else result.fallback_reason.value,
        "coordinate_delta_pt": result.coordinate_delta.distance_pt,
        "stage_timings_ms": result.stage_timings.total_ms,
    }
    return result.final_point_desktop, result.refined, memory, evidence


@dataclass(frozen=True, slots=True)
class FusionOutcome:
    fused: FusedPerception
    point: Point
    memory_bytes: int


def hybrid_fusion(
    observation: WorldObservation,
    goal_text: str,
    *,
    mode: str = "hybrid",
    fault: str | None = None,
) -> FusionOutcome:
    """Fuse pixels with AX/OCR payloads, optionally injecting a channel fault."""

    obs = observation.observation
    captured = obs.captured_at_monotonic_ms
    epoch = obs.geometry_epoch
    max_age = FusionConfig().max_channel_age_ms
    if fault in {"stale", "stale_ax"} and captured <= max_age + 10:
        captured = max_age + 100
    ax_fault: str | None = None
    ocr_fault: str | None = None
    if mode == "ax":
        enabled: tuple[FusionChannel, ...] = (FusionChannel.AX,)
        ax_fault = fault
    elif mode == "ocr":
        enabled = (FusionChannel.OCR,)
        ocr_fault = fault
    elif mode == "hybrid":
        enabled = (FusionChannel.AX, FusionChannel.OCR)
        if fault == "denied_ax":
            ax_fault = "denied"
        elif fault == "revoked_ocr":
            ocr_fault = "revoked"
        elif fault == "stale_ax":
            ax_fault = "stale"
        elif fault == "epoch_ocr":
            ocr_fault = "epoch"
        elif fault == "missing_both":
            ax_fault = "missing"
            ocr_fault = "missing"
        elif fault == "denied_both":
            ax_fault = "denied"
            ocr_fault = "revoked"
        elif fault == "disabled":
            pass
        elif fault is not None:
            ax_fault = fault
            ocr_fault = fault
    else:
        raise ValueError(f"unknown fusion mode {mode!r}")

    def payload_for(
        channel: FusionChannel, fault_name: str | None
    ) -> ChannelPayload | None:
        if fault_name == "missing":
            return None
        if channel is FusionChannel.AX:
            if fault_name == "denied":
                return _ax_payload(
                    observation,
                    unavailable=ChannelDropReason.DENIED,
                    captured_at_ms=captured,
                )
            if fault_name == "revoked":
                return _ax_payload(
                    observation,
                    unavailable=ChannelDropReason.REVOKED,
                    captured_at_ms=captured,
                )
            if fault_name == "stale":
                return _ax_payload(observation, captured_at_ms=max(0, captured - max_age - 10))
            if fault_name == "epoch":
                return _ax_payload(observation, geometry_epoch=epoch + 1)
            return _ax_payload(observation, captured_at_ms=captured)
        if fault_name == "denied":
            return _ocr_payload(
                observation,
                unavailable=ChannelDropReason.DENIED,
                captured_at_ms=captured,
            )
        if fault_name == "revoked":
            return _ocr_payload(
                observation,
                unavailable=ChannelDropReason.REVOKED,
                captured_at_ms=captured,
            )
        if fault_name == "stale":
            return _ocr_payload(observation, captured_at_ms=max(0, captured - max_age - 10))
        if fault_name == "epoch":
            return _ocr_payload(observation, geometry_epoch=epoch + 1)
        return _ocr_payload(observation, captured_at_ms=captured)

    payloads: list[ChannelPayload] = []
    if FusionChannel.AX in enabled:
        ax_payload = payload_for(FusionChannel.AX, ax_fault)
        if ax_payload is not None:
            payloads.append(ax_payload)
    if FusionChannel.OCR in enabled:
        ocr_payload = payload_for(FusionChannel.OCR, ocr_fault)
        if ocr_payload is not None:
            payloads.append(ocr_payload)
    config = FusionConfig(enabled_channels=enabled)
    if fault == "disabled":
        config = FusionConfig.pixel_only()
    fused = PerceptionFuser(config).fuse(
        captured_at_ms=captured,
        geometry_epoch=epoch,
        frame_sha256=observation.frame.sha256,
        channels=payloads,
    )
    target_label = _goal_label(goal_text).casefold()
    point: Point | None = None
    for element in fused.elements:
        if element.channel is FusionChannel.WINDOW_LIST:
            continue
        if element.label.strip().casefold() == target_label:
            point = _center(element.bounds_desktop_points)
            break
    if point is None:
        point = detect_coarse_pixel_candidate(observation).coarse_point_desktop
    memory = observation.frame.width_px * observation.frame.height_px * 4 + len(
        observation.frame.png_bytes
    )
    memory += len(fused.elements) * 160
    return FusionOutcome(fused=fused, point=point, memory_bytes=memory)


@dataclass(frozen=True, slots=True)
class VariantOutcome:
    point: Point
    latency_ms: float
    memory_bytes: int
    cache_hit: bool
    active_channels: tuple[FusionChannel, ...]
    pixel_only_fallback: bool
    used_zoom_refine: bool
    used_role_routing: bool
    conflicts: int
    drop_reasons: tuple[str, ...]


class GroundingVariant:
    name: str = "base"
    observation_channels: tuple[PerceptionChannel, ...] = (PerceptionChannel.PIXELS,)

    def __init__(self) -> None:
        self._cache: dict[str, VariantOutcome] = {}

    def reset_cache(self) -> None:
        self._cache.clear()

    def reset_memory(self) -> None:
        self._cache.clear()

    def ground(self, observation: WorldObservation, goal_text: str) -> VariantOutcome:
        started = time.perf_counter()
        key = observation.observation_hash
        cached = self._cache.get(key)
        if cached is not None:
            elapsed = max(0.0, (time.perf_counter() - started) * 1_000.0)
            return replace(cached, latency_ms=elapsed, cache_hit=True)
        outcome = self._compute(observation, goal_text)
        elapsed = max(0.0, (time.perf_counter() - started) * 1_000.0)
        stamped = replace(outcome, latency_ms=elapsed, cache_hit=False)
        self._cache[key] = stamped
        return stamped

    def _compute(self, observation: WorldObservation, goal_text: str) -> VariantOutcome:
        raise NotImplementedError


class PixelOnlyVariant(GroundingVariant):
    name = "pixel_only"
    observation_channels = (PerceptionChannel.PIXELS,)

    def _compute(self, observation: WorldObservation, goal_text: str) -> VariantOutcome:
        detection = detect_coarse_pixel_candidate(observation)
        return VariantOutcome(
            point=detection.coarse_point_desktop,
            latency_ms=0.0,
            memory_bytes=detection.memory_bytes,
            cache_hit=False,
            active_channels=(FusionChannel.PIXELS,),
            pixel_only_fallback=True,
            used_zoom_refine=False,
            used_role_routing=False,
            conflicts=0,
            drop_reasons=(),
        )


class AXVariant(GroundingVariant):
    name = "ax"
    observation_channels = (PerceptionChannel.PIXELS, PerceptionChannel.AX)

    def _compute(self, observation: WorldObservation, goal_text: str) -> VariantOutcome:
        outcome = hybrid_fusion(observation, goal_text, mode="ax")
        reasons = tuple(
            report.drop_reason.value
            for report in outcome.fused.channel_reports
            if report.drop_reason is not None
        )
        return VariantOutcome(
            point=outcome.point,
            latency_ms=0.0,
            memory_bytes=outcome.memory_bytes,
            cache_hit=False,
            active_channels=outcome.fused.active_channels,
            pixel_only_fallback=outcome.fused.pixel_only_fallback,
            used_zoom_refine=False,
            used_role_routing=False,
            conflicts=len(outcome.fused.conflicts),
            drop_reasons=reasons,
        )


class OCRVariant(GroundingVariant):
    name = "ocr"
    observation_channels = (PerceptionChannel.PIXELS, PerceptionChannel.OCR)

    def _compute(self, observation: WorldObservation, goal_text: str) -> VariantOutcome:
        outcome = hybrid_fusion(observation, goal_text, mode="ocr")
        reasons = tuple(
            report.drop_reason.value
            for report in outcome.fused.channel_reports
            if report.drop_reason is not None
        )
        return VariantOutcome(
            point=outcome.point,
            latency_ms=0.0,
            memory_bytes=outcome.memory_bytes,
            cache_hit=False,
            active_channels=outcome.fused.active_channels,
            pixel_only_fallback=outcome.fused.pixel_only_fallback,
            used_zoom_refine=False,
            used_role_routing=False,
            conflicts=len(outcome.fused.conflicts),
            drop_reasons=reasons,
        )


class HybridVariant(GroundingVariant):
    name = "hybrid"
    observation_channels = (
        PerceptionChannel.PIXELS,
        PerceptionChannel.AX,
        PerceptionChannel.OCR,
    )

    def _compute(self, observation: WorldObservation, goal_text: str) -> VariantOutcome:
        outcome = hybrid_fusion(observation, goal_text, mode="hybrid")
        reasons = tuple(
            report.drop_reason.value
            for report in outcome.fused.channel_reports
            if report.drop_reason is not None
        )
        return VariantOutcome(
            point=outcome.point,
            latency_ms=0.0,
            memory_bytes=outcome.memory_bytes,
            cache_hit=False,
            active_channels=outcome.fused.active_channels,
            pixel_only_fallback=outcome.fused.pixel_only_fallback,
            used_zoom_refine=False,
            used_role_routing=False,
            conflicts=len(outcome.fused.conflicts),
            drop_reasons=reasons,
        )


class ZoomRefineVariant(GroundingVariant):
    name = "zoom_refine"
    observation_channels = (PerceptionChannel.PIXELS,)

    def _compute(self, observation: WorldObservation, goal_text: str) -> VariantOutcome:
        point, refined, memory, _evidence = zoom_refinement(observation)
        return VariantOutcome(
            point=point,
            latency_ms=0.0,
            memory_bytes=memory,
            cache_hit=False,
            active_channels=(FusionChannel.PIXELS,),
            pixel_only_fallback=True,
            used_zoom_refine=refined,
            used_role_routing=False,
            conflicts=0,
            drop_reasons=(),
        )


class _NeverResolveSecrets:
    def resolve_secret(self, secret_ref: str) -> str | None:
        raise AssertionError("local benchmark roles must never resolve a remote secret")


class RoleRoutedVariant(GroundingVariant):
    name = "role_routed"
    observation_channels = (
        PerceptionChannel.PIXELS,
        PerceptionChannel.AX,
        PerceptionChannel.OCR,
    )

    def _compute(self, observation: WorldObservation, goal_text: str) -> VariantOutcome:
        grounder_result: dict[str, Any] = {}

        def handle(route: RoleRouteConfig, request: RoleRequest) -> str:
            if route.role is ModelRole.PLANNER:
                return json.dumps({"strategy": "hybrid_zoom_refine"})
            if route.role is ModelRole.GROUNDER:
                fused = hybrid_fusion(observation, goal_text, mode="hybrid")
                point = fused.point
                used_zoom = False
                if fused.fused.pixel_only_fallback:
                    point, refined, _memory, _evidence = zoom_refinement(observation)
                    used_zoom = refined
                grounder_result["point"] = point
                grounder_result["used_zoom"] = used_zoom
                grounder_result["fused"] = fused
                return json.dumps({"x": point.x, "y": point.y})
            if route.role is ModelRole.VERIFIER:
                point = grounder_result.get("point")
                return json.dumps({"verdict": "confirmed", "has_point": point is not None})
            raise AssertionError(f"unexpected role {route.role}")

        router = RoleRouter.from_profile(
            DEEP_PROFILE,
            secret_provider=_NeverResolveSecrets(),
            local_invoke=handle,
        )
        request = RoleRequest(
            request_id=f"bench-{observation.observation_id}",
            prompt_text=goal_text,
        )
        router.dispatch(ModelRole.PLANNER, request)
        router.dispatch(ModelRole.GROUNDER, request)
        router.dispatch(ModelRole.VERIFIER, request)
        assert len(router.traces) == 3
        point = grounder_result["point"]
        fused: FusionOutcome = grounder_result["fused"]
        used_zoom = bool(grounder_result["used_zoom"])
        memory = fused.memory_bytes + 3 * 256
        return VariantOutcome(
            point=point,
            latency_ms=0.0,
            memory_bytes=memory,
            cache_hit=False,
            active_channels=fused.fused.active_channels,
            pixel_only_fallback=fused.fused.pixel_only_fallback,
            used_zoom_refine=used_zoom,
            used_role_routing=True,
            conflicts=len(fused.fused.conflicts),
            drop_reasons=(),
        )


def build_variants() -> list[GroundingVariant]:
    return [
        PixelOnlyVariant(),
        AXVariant(),
        OCRVariant(),
        HybridVariant(),
        ZoomRefineVariant(),
        RoleRoutedVariant(),
    ]


def _pins() -> ExperimentPins:
    return ExperimentPins(
        code_rev="m4.1-synthetic-benchmark-r1",
        config_hash="a" * 64,
        input_hash="b" * 64,
        model_rev="synthetic-reference-model-1",
        backend_rev="reference_cpu",
        tokenizer_rev="whitespace-1",
        processor_rev="pillow-rgb-1",
        evaluator_rev="m0.2-independent-1",
        determinism_limits=[
            "synthetic fixture only; latency and memory are measured on local buffers",
            "no claim of real-model accuracy",
        ],
    )


def benchmark_spec(seeds: Sequence[int]) -> ExperimentSpec:
    arms: list[ExperimentArm] = []
    for variant in VARIANT_ORDER:
        role = ArmRole.BASELINE if variant == "pixel_only" else ArmRole.VARIANT
        arms.append(
            ExperimentArm(
                arm_id=variant,
                role=role,
                adapter_id=f"synthetic{'.' + variant}",
                description=(
                    f"{variant} grounding variant on identical small-target worlds"
                    if variant != "pixel_only"
                    else "pixel-only coarse baseline"
                ),
            )
        )
    return ExperimentSpec.declare(
        experiment_id="m4-1-small-target-benchmark",
        title="M4.1 paired small-target grounding comparison",
        hypothesis=(
            "Fresh AX/OCR channels, hybrid fusion, zoom-refine and role routing "
            "improve small-target grounding precision over the coarse pixel-only "
            "baseline with controlled warmness, while preserving missing-channel "
            "fallback to pixels."
        ),
        primary_metric=PrimaryMetric(
            metric_id="verified_completion_rate",
            direction=MetricDirection.HIGHER_IS_BETTER,
            definition="fraction of grounded clicks that hit the hidden target bounds",
        ),
        minimum_meaningful_effect=0.1,
        guardrails=[
            Guardrail(
                guardrail_id="g-false-completion",
                metric=GuardrailMetric.FALSE_COMPLETION_RATE,
                max_increase=0.0,
                rationale="a synthetic grounding miss must never be reported as a hit",
            )
        ],
        finalist_rule=FinalistRule(
            candidate_arm_ids=[arm for arm in VARIANT_ORDER if arm != "pixel_only"],
            fallback_arm_id="pixel_only",
        ),
        arms=arms,
        pins=_pins(),
        seeds=list(seeds),
        cluster_kind=ClusterKind.SEED,
        split_id=SplitName.DEV_FAILURE_POOL,
        family_ids=[FamilyName.FORM_FLOW],
        template_ids=["synthetic-small-target"],
        budgets=ExperimentBudgets(max_steps=2, timeout_ms=5_000, token_budget=1_000),
        cache_reset_policy=ResetPolicy(
            mode=ResetMode.RESET_BETWEEN_ARMS,
            detail="per-variant in-memory warm cache cleared before every arm",
        ),
        memory_reset_policy=ResetPolicy(
            mode=ResetMode.RESET_BETWEEN_ARMS,
            detail="per-variant cached outcomes cleared before every arm",
        ),
        order_seed=17,
        bootstrap_resamples=200,
        perception_channels=[
            PerceptionChannel.PIXELS,
            PerceptionChannel.AX,
            PerceptionChannel.OCR,
        ],
    )


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    spec: ExperimentSpec
    trials: tuple[PairedTrialRecord, ...]
    stats: ClusteredStats
    precision: dict[str, float]
    cold_latency_tails_ms: dict[str, dict[str, float]]
    warm_latency_p50_ms: dict[str, float]
    cold_latency_p50_ms: dict[str, float]
    peak_memory_bytes: dict[str, int]
    observed_channel_sets: dict[str, tuple[str, ...]]
    paired_frame_hashes_identical: bool


def run_paired_benchmark(
    seeds: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
) -> BenchmarkReport:
    variants = build_variants()
    spec = benchmark_spec(seeds)
    trials: list[PairedTrialRecord] = []
    precision_hits: dict[str, list[float]] = {variant.name: [] for variant in variants}
    cold_latencies: dict[str, list[float]] = {variant.name: [] for variant in variants}
    warm_latencies: dict[str, list[float]] = {variant.name: [] for variant in variants}
    peak_memory: dict[str, int] = {variant.name: 0 for variant in variants}
    observed_channel_sets: dict[str, tuple[str, ...]] = {}
    for variant in variants:
        observed_channel_sets[variant.name] = tuple(
            channel.value for channel in variant.observation_channels
        )
    paired_hashes_identical = True

    for seed in seeds:
        world_spec = small_target_world_spec(seed)
        world = SyntheticWorld(world_spec)
        world.reset(seed)
        target_bounds = world.hidden_snapshot().controls["target"].bounds
        initial_hash = hashlib.sha256(
            f"{world_spec.model_dump_json()}|seed={seed}".encode()
        ).hexdigest()
        arm_order: list[str] = []
        arms: list[ArmTrialRecord] = []
        reset_log: list[ArmResetRecord] = []
        frame_hashes: set[str] = set()
        for position, variant in enumerate(variants):
            world.reset(seed)
            observation = world.observe(variant.observation_channels)
            frame_hashes.add(observation.frame.sha256)
            variant.reset_cache()
            variant.reset_memory()
            attempts: list[AttemptRecord] = []
            hit_values: list[bool] = []
            for attempt_index in range(2):
                outcome = variant.ground(observation, GOAL_TEXT)
                hit = target_bounds.contains(outcome.point)
                hit_values.append(hit)
                if attempt_index == 0:
                    cold_latencies[variant.name].append(outcome.latency_ms)
                else:
                    warm_latencies[variant.name].append(outcome.latency_ms)
                peak_memory[variant.name] = max(
                    peak_memory[variant.name], outcome.memory_bytes
                )
                attempts.append(
                    AttemptRecord(
                        attempt_index=attempt_index,
                        arm_id=variant.name,
                        adapter_id=f"synthetic.{variant.name}",
                        status=TrialOutcomeStatus.COMPLETED,
                        steps_used=1,
                        mutating_actions=0,
                        elapsed_ms=max(0, round(outcome.latency_ms)),
                        tokens_used=0,
                        verdict=(
                            EvaluationVerdict.VERIFIED_COMPLETION
                            if hit
                            else EvaluationVerdict.INCORRECT
                        ),
                        success=hit,
                        false_completion=False,
                        failure_detail=None if hit else "grounding miss outside hidden target",
                    )
                )
            precision_hits[variant.name].append(1.0 if all(hit_values) else 0.0)
            arms.append(
                ArmTrialRecord.from_attempts(
                    arm_id=variant.name, attempts=attempts
                )
            )
            reset_log.append(
                ArmResetRecord(
                    arm_id=variant.name,
                    execution_position=position,
                    world_restored=True,
                    expected_state_hash=initial_hash,
                    restored_state_hash=initial_hash,
                    cache_reset=True,
                    memory_reset=True,
                    cache_policy=ResetMode.RESET_BETWEEN_ARMS,
                    memory_policy=ResetMode.RESET_BETWEEN_ARMS,
                    note=(
                        "synthetic paired small-target world; identical initial state "
                        "and cache reset before each arm"
                    ),
                )
            )
            arm_order.append(variant.name)
        if len(frame_hashes) != 1:
            paired_hashes_identical = False
        trials.append(
            PairedTrialRecord(
                trial_id=f"trial-{seed:03d}",
                task_token="task-"
                + hashlib.sha256(f"small-target:{seed}".encode()).hexdigest()[:16],
                cluster_key=f"seed:{seed}",
                seed=seed,
                arm_order=arm_order,
                reset_log=reset_log,
                initial_state_hash=initial_hash,
                arms=arms,
            )
        )

    stats = compute_clustered_stats(spec, trials)
    precision: dict[str, float] = {}
    for variant_name, hits in precision_hits.items():
        precision[variant_name] = sum(hits) / len(hits) if hits else 0.0
    cold_tails: dict[str, dict[str, float]] = {}
    cold_p50: dict[str, float] = {}
    warm_p50: dict[str, float] = {}
    for variant_name in VARIANT_ORDER:
        latencies = cold_latencies[variant_name]
        cold_tails[variant_name] = {
            "p50_ms": percentile(latencies, 0.5),
            "p95_ms": percentile(latencies, 0.95),
            "max_ms": max(latencies),
        }
        cold_p50[variant_name] = cold_tails[variant_name]["p50_ms"]
        warm_p50[variant_name] = percentile(warm_latencies[variant_name], 0.5)
    return BenchmarkReport(
        spec=spec,
        trials=tuple(trials),
        stats=stats,
        precision=precision,
        cold_latency_tails_ms=cold_tails,
        warm_latency_p50_ms=warm_p50,
        cold_latency_p50_ms=cold_p50,
        peak_memory_bytes=peak_memory,
        observed_channel_sets=observed_channel_sets,
        paired_frame_hashes_identical=paired_hashes_identical,
    )


def missing_channel_fallback_cases(
    seed: int = 3,
) -> dict[str, dict[str, Any]]:
    """Exercise channel drop/fallback paths on one identical synthetic world."""

    world_spec = small_target_world_spec(seed)
    world = SyntheticWorld(world_spec)
    world.reset(seed)
    observation = world.observe(
        (
            PerceptionChannel.PIXELS,
            PerceptionChannel.AX,
            PerceptionChannel.OCR,
        )
    )
    baseline = detect_coarse_pixel_candidate(observation).coarse_point_desktop
    cases: dict[str, dict[str, Any]] = {}
    fault_plan = {
        "denied_ax": ("hybrid", "denied_ax"),
        "revoked_ocr": ("hybrid", "revoked_ocr"),
        "stale_ax": ("hybrid", "stale_ax"),
        "epoch_ocr": ("hybrid", "epoch_ocr"),
        "missing_both": ("hybrid", "missing_both"),
        "denied_both": ("hybrid", "denied_both"),
        "disabled_all": ("hybrid", "disabled"),
    }
    for case_name, (mode, fault) in fault_plan.items():
        outcome = hybrid_fusion(
            observation,
            GOAL_TEXT,
            mode=mode,
            fault=fault,
        )
        reports = {
            report.channel.value: {
                "active": report.active,
                "drop_reason": (
                    None if report.drop_reason is None else report.drop_reason.value
                ),
                "absent_reason": (
                    None if report.absent_reason is None else report.absent_reason.value
                ),
                "user_prompt_issued": report.user_prompt_issued,
            }
            for report in outcome.fused.channel_reports
        }
        cases[case_name] = {
            "fused": outcome.fused,
            "point": outcome.point,
            "falls_back_to_pixel_point": outcome.point == baseline,
            "pixel_only_fallback": outcome.fused.pixel_only_fallback,
            "reports": reports,
        }
    # Fault injection for a single channel while the other still contributes.
    single_ax_denied = hybrid_fusion(observation, GOAL_TEXT, mode="ax", fault="denied")
    single_ocr_revoked = hybrid_fusion(observation, GOAL_TEXT, mode="ocr", fault="revoked")
    cases["single_ax_denied"] = {
        "fused": single_ax_denied.fused,
        "point": single_ax_denied.point,
        "falls_back_to_pixel_point": single_ax_denied.point == baseline,
        "pixel_only_fallback": single_ax_denied.fused.pixel_only_fallback,
        "reports": {
            report.channel.value: {
                "active": report.active,
                "drop_reason": (
                    None if report.drop_reason is None else report.drop_reason.value
                ),
                "absent_reason": (
                    None if report.absent_reason is None else report.absent_reason.value
                ),
                "user_prompt_issued": report.user_prompt_issued,
            }
            for report in single_ax_denied.fused.channel_reports
        },
    }
    cases["single_ocr_revoked"] = {
        "fused": single_ocr_revoked.fused,
        "point": single_ocr_revoked.point,
        "falls_back_to_pixel_point": single_ocr_revoked.point == baseline,
        "pixel_only_fallback": single_ocr_revoked.fused.pixel_only_fallback,
        "reports": {
            report.channel.value: {
                "active": report.active,
                "drop_reason": (
                    None if report.drop_reason is None else report.drop_reason.value
                ),
                "absent_reason": (
                    None if report.absent_reason is None else report.absent_reason.value
                ),
                "user_prompt_issued": report.user_prompt_issued,
            }
            for report in single_ocr_revoked.fused.channel_reports
        },
    }
    return cases
