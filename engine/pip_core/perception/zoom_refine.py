"""Zoom-and-refine high-resolution crop grounding (M4·1).

When a coarse grounding proposal lands on a small target or after a grounding
miss, :class:`ZoomRefineGrounder` crops an ROI in *native capture pixels* from
the full Retina frame with Pillow, hands that crop at 1:1 native pixel fidelity
to a crop grounder, and maps the refined crop pixel back to desktop points
through an explicit :class:`~pip_core.perception.transforms.ModelCoordinateTransform`.

The default small-target threshold (44 native pixels) is justified by the M1·4
grounding diagnostics: ``pip_eval.evaluator.grounding.SizeBucket`` defines the
small buckets as ``xs_lt_24px`` and ``sm_24_43px`` (under 44 native pixels) and
``diagnose_grounding`` recommends zoom-refine when the small-target hit rate
falls below 0.75. The threshold is configurable for L3 tuning, and this
synthetic suite does not claim a real-VLM calibration; a real-model baseline is
still required before locking the default for release.

Coordinate fidelity:

* the crop is never downsampled (model pixels are 1:1 with native crop pixels);
* the crop transform reuses the exact capture transform (scale, offset and
  backing scale) from the coarse transform and changes only the crop origin;
* mapping a point through the refined transform therefore produces the exact
  same desktop point as mapping that capture pixel through the coarse capture
  transform, within floating-point noise, with zero extra transform drift.
"""

from __future__ import annotations

import hashlib
import io
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol, Self

from PIL import Image, UnidentifiedImageError
from pydantic import Field, model_validator

from pip_core.perception.transforms import ModelCoordinateTransform
from pip_core.schemas import CoordinateTransform, Point, Region, StrictModel

ZOOM_REFINE_SCHEMA_VERSION: Literal["m4.1.zoom-refine.v1"] = "m4.1.zoom-refine.v1"
"""Version of the zoom-refine evidence records."""

DEFAULT_SMALL_TARGET_THRESHOLD_NATIVE_PX = 44.0
"""Upper bound of the M1·4 small-target buckets (XS < 24 px, SM 24-43 px)."""

DEFAULT_MIN_ROI_NATIVE_PX = 320
"""Minimum ROI width/height in native pixels (still well under a full Retina frame)."""

DEFAULT_MAX_ROI_NATIVE_PX = 1024
"""Maximum ROI width/height in native pixels, bounding crop memory and tokens."""

DEFAULT_ROI_MARGIN_NATIVE_PX = 96
"""Context margin around a coarse target box in native pixels."""

MAX_ROI_PIXELS = 16_000_000
"""Hard cap on one crop allocation (16M pixels = 64 MB RGBA)."""


class ZoomRefineError(ValueError):
    """A structurally invalid zoom-refine input or crop geometry."""


class ZoomTriggerReason(StrEnum):
    """Why the zoom-refine stage did or did not run."""

    SMALL_TARGET = "small_target"
    GROUNDING_MISS = "grounding_miss"
    NOT_NEEDED = "not_needed"
    DISABLED = "disabled"


class ZoomFallbackReason(StrEnum):
    """Why an attempted crop refinement fell back to the coarse proposal."""

    REFINER_ERROR = "refiner_error"
    MALFORMED_OUTPUT = "malformed_output"
    POINT_OUTSIDE_CROP = "point_outside_crop"


class ZoomRefineConfig(StrictModel):
    """L3-tunable zoom-and-refine settings."""

    enabled: bool = True
    small_target_threshold_native_px: float = Field(
        default=DEFAULT_SMALL_TARGET_THRESHOLD_NATIVE_PX,
        gt=0.0,
        le=2_048.0,
        description=(
            "Targets whose smaller native-pixel dimension is at or below this trigger "
            "zoom-refine automatically."
        ),
    )
    trigger_on_miss: bool = True
    min_roi_native_px: int = Field(default=DEFAULT_MIN_ROI_NATIVE_PX, ge=16, le=4_096)
    max_roi_native_px: int = Field(default=DEFAULT_MAX_ROI_NATIVE_PX, ge=16, le=8_192)
    roi_margin_native_px: int = Field(default=DEFAULT_ROI_MARGIN_NATIVE_PX, ge=0, le=2_048)

    @model_validator(mode="after")
    def _roi_bounds_are_ordered(self) -> Self:
        if self.max_roi_native_px < self.min_roi_native_px:
            raise ValueError("max_roi_native_px must be >= min_roi_native_px")
        if self.max_roi_native_px * self.max_roi_native_px > MAX_ROI_PIXELS:
            raise ValueError("max_roi_native_px would exceed the crop pixel budget")
        return self


class CoarseGrounding(StrictModel):
    """The coarse stage proposal, expressed in desktop points."""

    point_desktop: Point
    bounds_desktop_points: Region | None = None
    target_size_native_px: float | None = Field(default=None, gt=0.0, le=100_000.0)
    missed: bool = False
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class ZoomTrigger(StrictModel):
    """Decision about whether this coarse proposal needs zoom-refine."""

    should_refine: bool
    reason: ZoomTriggerReason
    target_size_native_px: float | None = Field(default=None, gt=0.0, le=100_000.0)
    threshold_native_px: float = Field(gt=0.0, le=2_048.0)

    @model_validator(mode="after")
    def _decision_matches_reason(self) -> Self:
        refining_reasons = {
            ZoomTriggerReason.SMALL_TARGET,
            ZoomTriggerReason.GROUNDING_MISS,
        }
        if self.should_refine != (self.reason in refining_reasons):
            raise ValueError("should_refine must agree with the trigger reason")
        return self


class ZoomCropResult(StrictModel):
    """One crop grounder reply in refined crop-model pixels."""

    crop_x_px: float
    crop_y_px: float
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    notes: str | None = Field(default=None, max_length=300)


@dataclass(frozen=True, slots=True)
class ZoomCropRequest:
    """Frozen input handed to a crop grounder: native crop PNG plus exact geometry."""

    observation_id: str
    image_bytes: bytes
    media_type: str
    crop_region_capture_px: Region
    crop_width_px: int
    crop_height_px: int
    coarse_point_in_crop_px: Point
    coarse_point_desktop: Point
    transform: ModelCoordinateTransform
    capture_transform: CoordinateTransform
    backing_scale: float
    attempt_index: int = 1


class CropGrounder(Protocol):
    """A full-native-resolution crop grounder (local or explicit remote)."""

    def ground_crop(self, request: ZoomCropRequest) -> ZoomCropResult: ...


class FunctionCropGrounder:
    """Adapter that lets a plain callable serve as a :class:`CropGrounder`."""

    def __init__(self, function: Callable[[ZoomCropRequest], ZoomCropResult]) -> None:
        if not callable(function):
            raise TypeError("function must be callable")
        self._function = function

    def ground_crop(self, request: ZoomCropRequest) -> ZoomCropResult:
        return self._function(request)


class ZoomRoi(StrictModel):
    """The exact native-pixel crop taken for refinement."""

    crop_region_capture_px: Region
    crop_width_px: int = Field(ge=1, le=20_000)
    crop_height_px: int = Field(ge=1, le=20_000)
    crop_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    coarse_point_in_crop_px: Point

    @model_validator(mode="after")
    def _region_matches_dimensions(self) -> Self:
        region = self.crop_region_capture_px
        if round(region.width) != self.crop_width_px or round(region.height) != self.crop_height_px:
            raise ValueError("crop region dimensions must equal crop width/height")
        return self


class CoordinateDelta(StrictModel):
    """Refined desktop point minus coarse desktop point, in points."""

    dx_pt: float
    dy_pt: float
    distance_pt: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _distance_matches_delta(self) -> Self:
        expected = math.hypot(self.dx_pt, self.dy_pt)
        if not math.isclose(self.distance_pt, expected, abs_tol=1e-9):
            raise ValueError("distance_pt must equal hypot(dx_pt, dy_pt)")
        return self

    @classmethod
    def zero(cls) -> CoordinateDelta:
        """No movement (coarse proposal kept)."""

        return cls(dx_pt=0.0, dy_pt=0.0, distance_pt=0.0)

    @classmethod
    def between(cls, coarse: Point, refined: Point) -> CoordinateDelta:
        """Delta from a coarse desktop point to a refined desktop point."""

        dx = refined.x - coarse.x
        dy = refined.y - coarse.y
        return cls(dx_pt=dx, dy_pt=dy, distance_pt=math.hypot(dx, dy))


class ZoomStageTimings(StrictModel):
    """Measured stage timings for one zoom-refine attempt."""

    crop_ms: float = Field(ge=0.0)
    refine_ms: float = Field(ge=0.0)
    map_ms: float = Field(ge=0.0)
    total_ms: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _total_covers_stages(self) -> Self:
        if self.total_ms + 1e-6 < self.crop_ms + self.refine_ms + self.map_ms:
            raise ValueError("total_ms must cover the sequential stage timings")
        return self

    @classmethod
    def zero(cls) -> ZoomStageTimings:
        """Timings for a pass that did not attempt a crop."""

        return cls(crop_ms=0.0, refine_ms=0.0, map_ms=0.0, total_ms=0.0)


class ZoomRefineResult(StrictModel):
    """Complete evidence for one coarse proposal's zoom-refine decision and result."""

    schema_version: Literal["m4.1.zoom-refine.v1"] = ZOOM_REFINE_SCHEMA_VERSION
    observation_id: str = Field(default="", max_length=128)
    trigger: ZoomTrigger
    attempted: bool
    refined: bool
    coarse: CoarseGrounding
    coarse_point_capture_px: Point
    roi: ZoomRoi | None = None
    refined_transform: ModelCoordinateTransform | None = None
    refined_point_crop_px: Point | None = None
    refined_point_desktop: Point | None = None
    final_point_desktop: Point
    coordinate_delta: CoordinateDelta
    refiner_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    stage_timings: ZoomStageTimings
    fallback_reason: ZoomFallbackReason | None = None
    fallback_detail: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _result_is_coherent(self) -> Self:
        original = self.coarse.point_desktop
        if not self.attempted:
            if self.refined:
                raise ValueError("an unattempted refinement cannot be refined")
            if (
                self.roi is not None
                or self.refined_transform is not None
                or self.refined_point_crop_px is not None
                or self.refined_point_desktop is not None
            ):
                raise ValueError("an unattempted refinement must not carry crop artifacts")
            if self.fallback_reason is not None or self.fallback_detail is not None:
                raise ValueError("an unattempted refinement has no fallback reason")
            if (
                self.final_point_desktop.x != original.x
                or self.final_point_desktop.y != original.y
            ):
                raise ValueError("final point must equal the coarse proposal when not attempted")
            if self.coordinate_delta.distance_pt != 0.0:
                raise ValueError("an unattempted refinement has zero coordinate delta")
            return self
        if self.roi is None or self.refined_transform is None:
            raise ValueError("an attempted refinement must record its ROI and refined transform")
        if self.refined:
            if self.refined_point_crop_px is None or self.refined_point_desktop is None:
                raise ValueError("a refined result requires crop and desktop points")
            if self.fallback_reason is not None or self.fallback_detail is not None:
                raise ValueError("a successful refinement cannot carry a fallback reason")
            if (
                self.final_point_desktop.x != self.refined_point_desktop.x
                or self.final_point_desktop.y != self.refined_point_desktop.y
            ):
                raise ValueError("final point must equal the refined desktop point")
            expected_delta = CoordinateDelta.between(original, self.refined_point_desktop)
            if not math.isclose(
                expected_delta.distance_pt, self.coordinate_delta.distance_pt, abs_tol=1e-9
            ):
                raise ValueError("coordinate delta must match coarse to refined desktop points")
        else:
            if self.fallback_reason is None:
                raise ValueError("a failed refinement requires an explicit fallback reason")
            if (
                self.refined_point_crop_px is not None
                or self.refined_point_desktop is not None
            ):
                raise ValueError("a fallback result must not claim refined points")
            if self.final_point_desktop.x != original.x or self.final_point_desktop.y != original.y:
                raise ValueError("fallback must restore the exact coarse desktop point")
            if self.coordinate_delta.distance_pt != 0.0:
                raise ValueError("fallback must carry a zero coordinate delta")
        return self


class ZoomRefineGrounder:
    """Automatic small-target/miss zoom-and-refine grounding stage."""

    def __init__(
        self,
        config: ZoomRefineConfig | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._config = config if config is not None else ZoomRefineConfig()
        self._clock = clock

    @property
    def config(self) -> ZoomRefineConfig:
        """Effective zoom-refine settings."""

        return self._config

    def evaluate_trigger(
        self,
        coarse: CoarseGrounding,
        transform: ModelCoordinateTransform,
        *,
        config: ZoomRefineConfig | None = None,
    ) -> ZoomTrigger:
        """Decide whether a coarse proposal needs native-resolution refinement."""

        active = config if config is not None else self._config
        target_size = self._target_size_native(coarse, transform)
        if not active.enabled:
            return ZoomTrigger(
                should_refine=False,
                reason=ZoomTriggerReason.DISABLED,
                target_size_native_px=target_size,
                threshold_native_px=active.small_target_threshold_native_px,
            )
        if coarse.missed and active.trigger_on_miss:
            return ZoomTrigger(
                should_refine=True,
                reason=ZoomTriggerReason.GROUNDING_MISS,
                target_size_native_px=target_size,
                threshold_native_px=active.small_target_threshold_native_px,
            )
        if (
            target_size is not None
            and target_size <= active.small_target_threshold_native_px
        ):
            return ZoomTrigger(
                should_refine=True,
                reason=ZoomTriggerReason.SMALL_TARGET,
                target_size_native_px=target_size,
                threshold_native_px=active.small_target_threshold_native_px,
            )
        return ZoomTrigger(
            should_refine=False,
            reason=ZoomTriggerReason.NOT_NEEDED,
            target_size_native_px=target_size,
            threshold_native_px=active.small_target_threshold_native_px,
        )

    def refine(
        self,
        *,
        image_bytes: bytes,
        transform: ModelCoordinateTransform,
        coarse: CoarseGrounding,
        refiner: CropGrounder,
        observation_id: str = "",
    ) -> ZoomRefineResult:
        """Crop a native Retina ROI and re-ground the coarse candidate at full fidelity."""

        trigger = self.evaluate_trigger(coarse, transform)
        coarse_capture_x, coarse_capture_y = transform.desktop_to_capture(coarse.point_desktop)
        clamped_capture_x = min(max(coarse_capture_x, 0.0), float(transform.capture_width_px))
        clamped_capture_y = min(max(coarse_capture_y, 0.0), float(transform.capture_height_px))
        coarse_capture_point = Point(x=clamped_capture_x, y=clamped_capture_y)

        if not trigger.should_refine:
            return ZoomRefineResult(
                observation_id=observation_id,
                trigger=trigger,
                attempted=False,
                refined=False,
                coarse=coarse,
                coarse_point_capture_px=coarse_capture_point,
                final_point_desktop=coarse.point_desktop,
                coordinate_delta=CoordinateDelta.zero(),
                stage_timings=ZoomStageTimings.zero(),
            )

        started = self._clock()
        crop_image, crop_region = self._crop_native_frame(
            image_bytes=image_bytes,
            transform=transform,
            coarse=coarse,
            coarse_capture=coarse_capture_point,
        )
        crop_width = round(crop_region.width)
        crop_height = round(crop_region.height)
        buffer = io.BytesIO()
        crop_image.save(buffer, format="PNG", optimize=False)
        crop_bytes = buffer.getvalue()
        crop_sha = hashlib.sha256(crop_bytes).hexdigest()
        refined_transform = ModelCoordinateTransform.build(
            model_width_px=crop_width,
            model_height_px=crop_height,
            crop_region_px=crop_region,
            capture_width_px=transform.capture_width_px,
            capture_height_px=transform.capture_height_px,
            capture_transform=transform.capture_transform,
            backing_scale=transform.backing_scale,
        )
        crop_model_x, crop_model_y = refined_transform.capture_to_model(coarse_capture_point)
        coarse_in_crop = Point(
            x=min(max(crop_model_x, 0.0), float(crop_width)),
            y=min(max(crop_model_y, 0.0), float(crop_height)),
        )
        roi = ZoomRoi(
            crop_region_capture_px=crop_region,
            crop_width_px=crop_width,
            crop_height_px=crop_height,
            crop_sha256=crop_sha,
            coarse_point_in_crop_px=coarse_in_crop,
        )
        request = ZoomCropRequest(
            observation_id=observation_id,
            image_bytes=crop_bytes,
            media_type="image/png",
            crop_region_capture_px=crop_region,
            crop_width_px=crop_width,
            crop_height_px=crop_height,
            coarse_point_in_crop_px=coarse_in_crop,
            coarse_point_desktop=coarse.point_desktop,
            transform=refined_transform,
            capture_transform=transform.capture_transform,
            backing_scale=transform.backing_scale,
            attempt_index=1,
        )
        crop_done = self._clock()
        crop_ms = max(0.0, (crop_done - started) * 1_000.0)

        fallback_reason: ZoomFallbackReason | None = None
        fallback_detail: str | None = None
        refined_crop_point: Point | None = None
        refiner_confidence: float | None = None
        response_x: float | None = None
        response_y: float | None = None
        try:
            response = refiner.ground_crop(request)
            response_x = response.crop_x_px
            response_y = response.crop_y_px
            refiner_confidence = response.confidence
        except Exception as exc:
            fallback_reason = ZoomFallbackReason.REFINER_ERROR
            fallback_detail = f"{type(exc).__name__}: {exc}"[:300]
        refine_done = self._clock()
        refine_ms = max(0.0, (refine_done - crop_done) * 1_000.0)

        refined_desktop_point: Point | None = None
        if fallback_reason is None and response_x is not None and response_y is not None:
            if not (math.isfinite(response_x) and math.isfinite(response_y)):
                fallback_reason = ZoomFallbackReason.MALFORMED_OUTPUT
                fallback_detail = "crop grounder returned a non-finite point"
            elif not (
                -1e-6 <= response_x <= crop_width + 1e-6
                and -1e-6 <= response_y <= crop_height + 1e-6
            ):
                fallback_reason = ZoomFallbackReason.POINT_OUTSIDE_CROP
                fallback_detail = (
                    f"crop grounder point ({response_x:.2f}, {response_y:.2f}) lies "
                    f"outside the {crop_width}x{crop_height} crop"
                )
            else:
                refined_crop_point = Point(
                    x=min(max(response_x, 0.0), float(crop_width)),
                    y=min(max(response_y, 0.0), float(crop_height)),
                )
                refined_desktop_point = refined_transform.model_to_desktop(
                    refined_crop_point
                )
        elif fallback_reason is None:
            fallback_reason = ZoomFallbackReason.MALFORMED_OUTPUT
            fallback_detail = "crop grounder produced no point"

        map_done = self._clock()
        map_ms = max(0.0, (map_done - refine_done) * 1_000.0)
        timings = ZoomStageTimings(
            crop_ms=crop_ms,
            refine_ms=refine_ms,
            map_ms=map_ms,
            total_ms=crop_ms + refine_ms + map_ms,
        )

        if (
            fallback_reason is not None
            or refined_desktop_point is None
            or refined_crop_point is None
        ):
            return ZoomRefineResult(
                observation_id=observation_id,
                trigger=trigger,
                attempted=True,
                refined=False,
                coarse=coarse,
                coarse_point_capture_px=coarse_capture_point,
                roi=roi,
                refined_transform=refined_transform,
                refined_point_crop_px=None,
                refined_point_desktop=None,
                final_point_desktop=coarse.point_desktop,
                coordinate_delta=CoordinateDelta.zero(),
                refiner_confidence=refiner_confidence,
                stage_timings=timings,
                fallback_reason=fallback_reason or ZoomFallbackReason.MALFORMED_OUTPUT,
                fallback_detail=fallback_detail,
            )

        delta = CoordinateDelta.between(coarse.point_desktop, refined_desktop_point)
        return ZoomRefineResult(
            observation_id=observation_id,
            trigger=trigger,
            attempted=True,
            refined=True,
            coarse=coarse,
            coarse_point_capture_px=coarse_capture_point,
            roi=roi,
            refined_transform=refined_transform,
            refined_point_crop_px=refined_crop_point,
            refined_point_desktop=refined_desktop_point,
            final_point_desktop=refined_desktop_point,
            coordinate_delta=delta,
            refiner_confidence=refiner_confidence,
            stage_timings=timings,
        )

    def _crop_native_frame(
        self,
        *,
        image_bytes: bytes,
        transform: ModelCoordinateTransform,
        coarse: CoarseGrounding,
        coarse_capture: Point,
    ) -> tuple[Image.Image, Region]:
        if not image_bytes:
            raise ZoomRefineError("capture frame has no image bytes")
        try:
            with Image.open(io.BytesIO(image_bytes)) as decoded:
                decoded.load()
                image = decoded.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ZoomRefineError(f"capture frame is not decodable: {exc}") from exc
        capture_width, capture_height = image.size
        if (
            capture_width != transform.capture_width_px
            or capture_height != transform.capture_height_px
        ):
            raise ZoomRefineError(
                "capture frame dimensions do not match the coarse transform capture size"
            )

        config = self._config
        margin = float(config.roi_margin_native_px)
        anchor_x = coarse_capture.x
        anchor_y = coarse_capture.y
        desired_width = float(config.min_roi_native_px)
        desired_height = float(config.min_roi_native_px)
        if coarse.bounds_desktop_points is not None:
            bounds = coarse.bounds_desktop_points
            left_cap, top_cap = transform.desktop_to_capture(
                Point(x=bounds.x, y=bounds.y)
            )
            right_cap, bottom_cap = transform.desktop_to_capture(
                Point(x=bounds.x + bounds.width, y=bounds.y + bounds.height)
            )
            left_cap = min(max(left_cap, 0.0), float(capture_width))
            right_cap = min(max(right_cap, 0.0), float(capture_width))
            top_cap = min(max(top_cap, 0.0), float(capture_height))
            bottom_cap = min(max(bottom_cap, 0.0), float(capture_height))
            target_width = max(1.0, right_cap - left_cap)
            target_height = max(1.0, bottom_cap - top_cap)
            anchor_x = (left_cap + right_cap) / 2.0
            anchor_y = (top_cap + bottom_cap) / 2.0
            desired_width = max(desired_width, target_width + 2.0 * margin)
            desired_height = max(desired_height, target_height + 2.0 * margin)
            desired_width = max(
                desired_width, 2.0 * abs(coarse_capture.x - anchor_x) + 2.0
            )
            desired_height = max(
                desired_height, 2.0 * abs(coarse_capture.y - anchor_y) + 2.0
            )

        max_width = min(config.max_roi_native_px, capture_width)
        max_height = min(config.max_roi_native_px, capture_height)
        crop_width = max(1, min(max_width, round(desired_width)))
        crop_height = max(1, min(max_height, round(desired_height)))
        if crop_width * crop_height > MAX_ROI_PIXELS:
            raise ZoomRefineError("ROI exceeds the bounded crop pixel budget")
        left = round(anchor_x - crop_width / 2.0)
        top = round(anchor_y - crop_height / 2.0)
        left = min(max(left, 0), capture_width - crop_width)
        top = min(max(top, 0), capture_height - crop_height)
        box = (left, top, left + crop_width, top + crop_height)
        crop_image = image.crop(box)
        region = Region(
            x=float(left),
            y=float(top),
            width=float(crop_width),
            height=float(crop_height),
        )
        return crop_image, region

    @staticmethod
    def _target_size_native(
        coarse: CoarseGrounding, transform: ModelCoordinateTransform
    ) -> float | None:
        if coarse.target_size_native_px is not None:
            return coarse.target_size_native_px
        if coarse.bounds_desktop_points is not None:
            bounds = coarse.bounds_desktop_points
            return min(bounds.width, bounds.height) * transform.backing_scale
        return None


__all__ = [
    "DEFAULT_MAX_ROI_NATIVE_PX",
    "DEFAULT_MIN_ROI_NATIVE_PX",
    "DEFAULT_ROI_MARGIN_NATIVE_PX",
    "DEFAULT_SMALL_TARGET_THRESHOLD_NATIVE_PX",
    "MAX_ROI_PIXELS",
    "ZOOM_REFINE_SCHEMA_VERSION",
    "CoarseGrounding",
    "CoordinateDelta",
    "CropGrounder",
    "FunctionCropGrounder",
    "ZoomCropRequest",
    "ZoomCropResult",
    "ZoomFallbackReason",
    "ZoomRefineConfig",
    "ZoomRefineError",
    "ZoomRefineGrounder",
    "ZoomRefineResult",
    "ZoomRoi",
    "ZoomStageTimings",
    "ZoomTrigger",
    "ZoomTriggerReason",
]
