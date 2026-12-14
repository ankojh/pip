"""Perception and grounding lab for the L4 Agent Workbench (M5·1).

The lab works only on a :class:`FrozenCapture`: invented or already-authorized
frozen bytes plus the exact :class:`~pip_core.perception.transforms.ModelCoordinateTransform`.
It never captures a screen or requests a permission.

Capabilities:

* mix pixels, zoom crops, AX, OCR and window metadata with the M4·1
  :class:`~pip_core.perception.fusion.PerceptionFuser`;
* annotate labelled target boxes with a Set-of-Mark overlay drawn on an
  **isolated Pillow copy** (the source bytes are never modified);
* compare grounding backends head-to-head on identical frozen bytes with
  per-backend latency, coordinate error and a deterministic ordering;
* debug the exact ``model_px <-> capture_px <-> desktop_pt`` Retina transform,
  including the half-model-pixel rounding bound.
"""

from __future__ import annotations

import hashlib
import io
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol

from PIL import Image, ImageDraw, UnidentifiedImageError

from pip_core.perception.fusion import (
    ChannelPayload,
    FusedPerception,
    FusionConfig,
    PerceptionFuser,
)
from pip_core.perception.transforms import ModelCoordinateTransform
from pip_core.perception.zoom_refine import (
    CoarseGrounding,
    CropGrounder,
    ZoomRefineConfig,
    ZoomRefineGrounder,
    ZoomRefineResult,
)
from pip_core.schemas import JsonValue, Point, Region

SET_OF_MARK_STYLE_VERSION: Final = "m5.1.set-of-mark.v1"
"""Version of the Set-of-Mark label/drawing style recorded with every overlay."""

MAX_MARK_LABEL_CHARS: Final = 24


class GroundingLabError(ValueError):
    """A structurally invalid grounding-lab input."""


@dataclass(frozen=True)
class FrozenCapture:
    """One frozen capture with its exact coordinate transform.

    ``image_bytes`` is decoded on demand. Every operation copies the decoded RGB
    image, so a lab operation can never mutate the frozen fixture.
    """

    capture_id: str
    image_bytes: bytes
    transform: ModelCoordinateTransform
    captured_at_ms: int = 0
    geometry_epoch: int = 0
    media_type: str = "image/png"

    def __post_init__(self) -> None:
        if not self.capture_id:
            raise GroundingLabError("a frozen capture requires an id")
        if not self.image_bytes:
            raise GroundingLabError("a frozen capture requires image bytes")
        if self.media_type != "image/png":
            raise GroundingLabError("only frozen PNG captures are supported")
        if self.captured_at_ms < 0 or self.geometry_epoch < 0:
            raise GroundingLabError("capture timestamps cannot be negative")

    @property
    def image_sha256(self) -> str:
        """SHA-256 of the exact frozen bytes."""

        return hashlib.sha256(self.image_bytes).hexdigest()

    def image(self) -> Image.Image:
        """A private RGB copy of the frozen capture."""

        try:
            with Image.open(io.BytesIO(self.image_bytes)) as decoded:
                decoded.load()
                image = decoded.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise GroundingLabError(f"frozen capture is not decodable: {exc}") from exc
        if image.size != (self.transform.capture_width_px, self.transform.capture_height_px):
            raise GroundingLabError(
                "frozen capture dimensions do not match its declared capture size"
            )
        return image


@dataclass(frozen=True)
class LabTarget:
    """One labelled target box in desktop points, with optional ground truth."""

    target_id: str
    label: str
    bounds_desktop_points: Region
    ground_truth_point_desktop: Point | None = None

    def __post_init__(self) -> None:
        if not self.target_id or not self.label:
            raise GroundingLabError("a lab target requires an id and a label")


@dataclass(frozen=True)
class SetOfMarkMark:
    """One labelled box drawn on the Set-of-Mark overlay."""

    mark_id: str
    label: str
    bounds_capture_px: Region
    center_capture_px: Point
    center_desktop_pt: Point


@dataclass(frozen=True)
class SetOfMarkOverlay:
    """An annotated PNG plus its exact marks; the source capture is untouched."""

    overlay_id: str
    capture_id: str
    source_sha256: str
    overlay_sha256: str
    media_type: str
    width_px: int
    height_px: int
    marks: tuple[SetOfMarkMark, ...]
    png_bytes: bytes = field(repr=False)
    style_version: str = SET_OF_MARK_STYLE_VERSION

    def __post_init__(self) -> None:
        if hashlib.sha256(self.png_bytes).hexdigest() != self.overlay_sha256:
            raise GroundingLabError("overlay hash does not match the annotated PNG bytes")
        if self.overlay_sha256 == self.source_sha256:
            raise GroundingLabError(
                "an overlay must differ from its source capture; nothing was annotated"
            )


@dataclass(frozen=True)
class CoordinateStagePoint:
    """One point in an explicitly named coordinate space."""

    space: Literal["model_px", "capture_px", "desktop_pt"]
    point: Point


@dataclass(frozen=True)
class RetinaCoordinateDebug:
    """Exact model/capture/desktop coordinate debug record for one capture."""

    capture_id: str
    capture_sha256: str
    backing_scale: float
    capture_scale_x: float
    capture_scale_y: float
    model_width_px: int
    model_height_px: int
    capture_width_px: int
    capture_height_px: int
    crop_region_px: Region
    resize_scale_x: float
    resize_scale_y: float
    stages: tuple[CoordinateStagePoint, ...]
    model_roundtrip_error_px: float
    desktop_roundtrip_error_pt: float
    rounding_bound_pt: float
    exact_roundtrip: bool
    note: str = (
        "Exact float transforms; the only honest error is half a model pixel, "
        "reported as rounding_bound_pt."
    )

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe view for the Swift Retina debugger."""

        return {
            "capture_id": self.capture_id,
            "capture_sha256": self.capture_sha256,
            "backing_scale": self.backing_scale,
            "capture_scale": [self.capture_scale_x, self.capture_scale_y],
            "model_size_px": [self.model_width_px, self.model_height_px],
            "capture_size_px": [self.capture_width_px, self.capture_height_px],
            "crop_region_px": {
                "x": self.crop_region_px.x,
                "y": self.crop_region_px.y,
                "width": self.crop_region_px.width,
                "height": self.crop_region_px.height,
            },
            "resize_scale": [self.resize_scale_x, self.resize_scale_y],
            "stages": [
                {
                    "space": stage.space,
                    "x": stage.point.x,
                    "y": stage.point.y,
                }
                for stage in self.stages
            ],
            "model_roundtrip_error_px": self.model_roundtrip_error_px,
            "desktop_roundtrip_error_pt": self.desktop_roundtrip_error_pt,
            "rounding_bound_pt": self.rounding_bound_pt,
            "exact_roundtrip": self.exact_roundtrip,
            "note": self.note,
        }


class GrounderFunction(Protocol):
    """A grounding backend evaluated on frozen bytes and an exact transform."""

    def __call__(
        self,
        image_bytes: bytes,
        transform: ModelCoordinateTransform,
        query: str,
    ) -> Point: ...


@dataclass(frozen=True)
class GrounderBackend:
    """One named grounding backend/config under head-to-head comparison."""

    backend_id: str
    label: str
    config_hash: str
    ground: GrounderFunction

    def __post_init__(self) -> None:
        if not self.backend_id or not self.label:
            raise GroundingLabError("a grounder backend requires an id and label")
        if len(self.config_hash) != 64:
            raise GroundingLabError("a backend config_hash must be a SHA-256 digest")


@dataclass(frozen=True)
class GrounderTrial:
    """One backend's measured result on the shared frozen capture."""

    backend_id: str
    label: str
    config_hash: str
    status: Literal["succeeded", "failed"]
    point_desktop_pt: Point | None
    latency_ms: float
    error_pt: float | None
    within_tolerance: bool | None
    failure_detail: str | None = None


@dataclass(frozen=True)
class HeadToHeadComparison:
    """Deterministic, shared-scale grounding comparison on one frozen capture."""

    query: str
    capture_id: str
    capture_sha256: str
    tolerance_pt: float
    ground_truth_point_desktop: Point | None
    trials: tuple[GrounderTrial, ...]
    winner_ids: tuple[str, ...]
    note: str = (
        "All backends receive the same frozen bytes and exact transform; latency is "
        "measured locally for comparison only and is not a release benchmark."
    )

    @property
    def succeeded(self) -> tuple[GrounderTrial, ...]:
        """Trials that returned a point."""

        return tuple(trial for trial in self.trials if trial.status == "succeeded")

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe view for the Swift side-by-side table."""

        return {
            "query": self.query,
            "capture_id": self.capture_id,
            "capture_sha256": self.capture_sha256,
            "tolerance_pt": self.tolerance_pt,
            "ground_truth_point_desktop": (
                None
                if self.ground_truth_point_desktop is None
                else {
                    "x": self.ground_truth_point_desktop.x,
                    "y": self.ground_truth_point_desktop.y,
                }
            ),
            "winner_ids": list(self.winner_ids),
            "trials": [
                {
                    "backend_id": trial.backend_id,
                    "label": trial.label,
                    "config_hash": trial.config_hash,
                    "status": trial.status,
                    "point_desktop_pt": (
                        None
                        if trial.point_desktop_pt is None
                        else {
                            "x": trial.point_desktop_pt.x,
                            "y": trial.point_desktop_pt.y,
                        }
                    ),
                    "latency_ms": trial.latency_ms,
                    "error_pt": trial.error_pt,
                    "within_tolerance": trial.within_tolerance,
                    "failure_detail": trial.failure_detail,
                }
                for trial in self.trials
            ],
            "note": self.note,
        }


class GroundingLab:
    """Mix perception channels, annotate targets and compare grounders."""

    def __init__(
        self,
        capture: FrozenCapture,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not callable(clock):
            raise GroundingLabError("clock must be callable")
        self._capture = capture
        self._clock = clock

    @property
    def capture(self) -> FrozenCapture:
        """The frozen capture every operation reads."""

        return self._capture

    def channel_mix(
        self,
        payloads: Sequence[ChannelPayload] = (),
        *,
        config: FusionConfig | None = None,
    ) -> FusedPerception:
        """Fuse optional channel payloads with pixels on the frozen timebase."""

        fuser = PerceptionFuser(config)
        return fuser.fuse(
            captured_at_ms=self._capture.captured_at_ms,
            geometry_epoch=self._capture.geometry_epoch,
            frame_sha256=self._capture.image_sha256,
            channels=payloads,
        )

    def refine_zoom(
        self,
        *,
        coarse: CoarseGrounding,
        refiner: CropGrounder,
        observation_id: str | None = None,
        config: ZoomRefineConfig | None = None,
    ) -> ZoomRefineResult:
        """Run the M4·1 zoom-and-refine grounder on this frozen capture."""

        grounder = ZoomRefineGrounder(config, clock=self._clock)
        return grounder.refine(
            image_bytes=self._capture.image_bytes,
            transform=self._capture.transform,
            coarse=coarse,
            refiner=refiner,
            observation_id=observation_id or self._capture.capture_id,
        )

    def set_of_mark(
        self,
        targets: Sequence[LabTarget],
        *,
        overlay_id: str | None = None,
    ) -> SetOfMarkOverlay:
        """Draw numbered target boxes on an isolated RGB copy of the capture."""

        if not targets:
            raise GroundingLabError("a Set-of-Mark overlay needs at least one target")
        image = self._capture.image()
        draw = ImageDraw.Draw(image)
        marks: list[SetOfMarkMark] = []
        width = float(self._capture.transform.capture_width_px)
        height = float(self._capture.transform.capture_height_px)
        for index, target in enumerate(targets, start=1):
            left, top = self._capture.transform.desktop_to_capture(
                Point(x=target.bounds_desktop_points.x, y=target.bounds_desktop_points.y)
            )
            right, bottom = self._capture.transform.desktop_to_capture(
                Point(
                    x=target.bounds_desktop_points.x + target.bounds_desktop_points.width,
                    y=target.bounds_desktop_points.y + target.bounds_desktop_points.height,
                )
            )
            left = min(max(left, 0.0), width)
            right = min(max(right, 0.0), width)
            top = min(max(top, 0.0), height)
            bottom = min(max(bottom, 0.0), height)
            if right - left < 1.0 or bottom - top < 1.0:
                raise GroundingLabError(
                    f"target {target.target_id!r} maps outside the frozen capture"
                )
            bounds = Region(
                x=left,
                y=top,
                width=max(1.0, right - left),
                height=max(1.0, bottom - top),
            )
            label = _mark_label(index, target.label)
            draw.rectangle(
                [bounds.x, bounds.y, bounds.x + bounds.width, bounds.y + bounds.height],
                outline=(165, 60, 18),
                width=3,
            )
            text_x = bounds.x + 4.0
            text_y = max(0.0, bounds.y - 14.0)
            draw.rectangle(
                [text_x - 2.0, text_y - 1.0, text_x + 7 * len(label) + 2.0, text_y + 13.0],
                fill=(165, 60, 18),
            )
            draw.text((text_x, text_y), label, fill=(255, 254, 250))
            center_capture = Point(
                x=bounds.x + bounds.width / 2.0,
                y=bounds.y + bounds.height / 2.0,
            )
            marks.append(
                SetOfMarkMark(
                    mark_id=f"mark-{index:02d}",
                    label=label,
                    bounds_capture_px=bounds,
                    center_capture_px=center_capture,
                    center_desktop_pt=self._capture.transform.capture_to_desktop(
                        center_capture
                    ),
                )
            )
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=False)
        png_bytes = buffer.getvalue()
        return SetOfMarkOverlay(
            overlay_id=overlay_id or f"som-{self._capture.capture_id}",
            capture_id=self._capture.capture_id,
            source_sha256=self._capture.image_sha256,
            overlay_sha256=hashlib.sha256(png_bytes).hexdigest(),
            media_type="image/png",
            width_px=self._capture.transform.capture_width_px,
            height_px=self._capture.transform.capture_height_px,
            marks=tuple(marks),
            png_bytes=png_bytes,
        )

    def debug_transform(
        self,
        *,
        model_point_px: Point | None = None,
        desktop_point_pt: Point | None = None,
    ) -> RetinaCoordinateDebug:
        """Trace one point exactly through model px, capture px and desktop pt."""

        if (model_point_px is None) == (desktop_point_pt is None):
            raise GroundingLabError(
                "provide exactly one of a model-pixel or desktop-point probe"
            )
        transform = self._capture.transform
        stages: list[CoordinateStagePoint] = []
        if model_point_px is not None:
            if not _point_inside(
                model_point_px, transform.model_width_px, transform.model_height_px
            ):
                raise GroundingLabError("model probe lies outside the model input")
            capture_point = transform.model_to_capture(model_point_px)
            desktop_point = transform.capture_to_desktop(capture_point)
            back_x, back_y = transform.desktop_to_model(desktop_point)
            model_error = math.hypot(back_x - model_point_px.x, back_y - model_point_px.y)
            desktop_back = transform.model_to_desktop(Point(x=back_x, y=back_y))
            desktop_error = math.hypot(
                desktop_back.x - desktop_point.x,
                desktop_back.y - desktop_point.y,
            )
            stages = [
                CoordinateStagePoint(space="model_px", point=model_point_px),
                CoordinateStagePoint(space="capture_px", point=capture_point),
                CoordinateStagePoint(space="desktop_pt", point=desktop_point),
            ]
        else:
            assert desktop_point_pt is not None
            capture_x, capture_y = transform.desktop_to_capture(desktop_point_pt)
            capture_point = Point(x=capture_x, y=capture_y)
            model_x, model_y = transform.capture_to_model(capture_point)
            model_point = Point(x=model_x, y=model_y)
            back_capture = transform.model_to_capture(model_point)
            desktop_back = transform.capture_to_desktop(back_capture)
            desktop_error = math.hypot(
                desktop_back.x - desktop_point_pt.x,
                desktop_back.y - desktop_point_pt.y,
            )
            back_model_x, back_model_y = transform.capture_to_model(back_capture)
            model_error = math.hypot(
                back_model_x - model_point.x, back_model_y - model_point.y
            )
            stages = [
                CoordinateStagePoint(space="desktop_pt", point=desktop_point_pt),
                CoordinateStagePoint(space="capture_px", point=capture_point),
                CoordinateStagePoint(space="model_px", point=model_point),
            ]
        exact = model_error <= 1e-6 and desktop_error <= 1e-6
        return RetinaCoordinateDebug(
            capture_id=self._capture.capture_id,
            capture_sha256=self._capture.image_sha256,
            backing_scale=transform.backing_scale,
            capture_scale_x=transform.capture_scale_x,
            capture_scale_y=transform.capture_scale_y,
            model_width_px=transform.model_width_px,
            model_height_px=transform.model_height_px,
            capture_width_px=transform.capture_width_px,
            capture_height_px=transform.capture_height_px,
            crop_region_px=transform.crop_region_px,
            resize_scale_x=transform.resize_scale_x,
            resize_scale_y=transform.resize_scale_y,
            stages=tuple(stages),
            model_roundtrip_error_px=model_error,
            desktop_roundtrip_error_pt=desktop_error,
            rounding_bound_pt=transform.rounding_bound_pt,
            exact_roundtrip=exact,
        )

    def compare(
        self,
        *,
        query: str,
        backends: Sequence[GrounderBackend],
        tolerance_pt: float = 8.0,
        ground_truth_point_desktop: Point | None = None,
    ) -> HeadToHeadComparison:
        """Compare grounding backends head-to-head on identical frozen bytes."""

        if not query:
            raise GroundingLabError("a grounding comparison needs a query")
        if not backends:
            raise GroundingLabError("a grounding comparison needs at least one backend")
        if tolerance_pt <= 0.0:
            raise GroundingLabError("tolerance_pt must be positive")
        ids = [backend.backend_id for backend in backends]
        if len(ids) != len(set(ids)):
            raise GroundingLabError("duplicate backend_id in a grounding comparison")
        trials: list[GrounderTrial] = []
        for backend in sorted(backends, key=lambda item: item.backend_id):
            started = self._clock()
            try:
                point = backend.ground(
                    self._capture.image_bytes, self._capture.transform, query
                )
            except Exception as exc:  # a failing backend is evidence, not a crash
                elapsed_ms = max(0.0, (self._clock() - started) * 1_000.0)
                trials.append(
                    GrounderTrial(
                        backend_id=backend.backend_id,
                        label=backend.label,
                        config_hash=backend.config_hash,
                        status="failed",
                        point_desktop_pt=None,
                        latency_ms=elapsed_ms,
                        error_pt=None,
                        within_tolerance=None,
                        failure_detail=f"{type(exc).__name__}: {exc}"[:300],
                    )
                )
                continue
            elapsed_ms = max(0.0, (self._clock() - started) * 1_000.0)
            error: float | None = None
            within: bool | None = None
            if ground_truth_point_desktop is not None:
                error = math.hypot(
                    point.x - ground_truth_point_desktop.x,
                    point.y - ground_truth_point_desktop.y,
                )
                within = error <= tolerance_pt
            trials.append(
                GrounderTrial(
                    backend_id=backend.backend_id,
                    label=backend.label,
                    config_hash=backend.config_hash,
                    status="succeeded",
                    point_desktop_pt=point,
                    latency_ms=elapsed_ms,
                    error_pt=error,
                    within_tolerance=within,
                )
            )
        eligible = [
            trial
            for trial in trials
            if trial.status == "succeeded"
            and (trial.within_tolerance is not False)
        ]
        winner_ids: tuple[str, ...] = ()
        if eligible:
            if ground_truth_point_desktop is not None:
                best_error = min(
                    trial.error_pt if trial.error_pt is not None else math.inf
                    for trial in eligible
                )
                winners = [
                    trial.backend_id
                    for trial in eligible
                    if trial.error_pt is not None
                    and math.isclose(trial.error_pt, best_error, abs_tol=1e-6)
                ]
            else:
                best_latency = min(trial.latency_ms for trial in eligible)
                winners = [
                    trial.backend_id
                    for trial in eligible
                    if math.isclose(trial.latency_ms, best_latency, abs_tol=1e-6)
                ]
            winner_ids = tuple(sorted(winners))
        return HeadToHeadComparison(
            query=query,
            capture_id=self._capture.capture_id,
            capture_sha256=self._capture.image_sha256,
            tolerance_pt=tolerance_pt,
            ground_truth_point_desktop=ground_truth_point_desktop,
            trials=tuple(trials),
            winner_ids=winner_ids,
        )


def _mark_label(index: int, label: str) -> str:
    trimmed = " ".join(label.split())[:MAX_MARK_LABEL_CHARS]
    return f"{index}:{trimmed}"


def _point_inside(point: Point, width: int, height: int) -> bool:
    return 0.0 <= point.x <= float(width) and 0.0 <= point.y <= float(height)


def grounding_lab_descriptor(capture: FrozenCapture) -> Mapping[str, JsonValue]:
    """Small JSON-safe descriptor a Swift view can render before any operation."""

    transform = capture.transform
    return {
        "capture_id": capture.capture_id,
        "capture_sha256": capture.image_sha256,
        "media_type": capture.media_type,
        "captured_at_ms": capture.captured_at_ms,
        "geometry_epoch": capture.geometry_epoch,
        "backing_scale": transform.backing_scale,
        "model_size_px": [transform.model_width_px, transform.model_height_px],
        "capture_size_px": [transform.capture_width_px, transform.capture_height_px],
        "style_version": SET_OF_MARK_STYLE_VERSION,
    }


__all__ = [
    "MAX_MARK_LABEL_CHARS",
    "SET_OF_MARK_STYLE_VERSION",
    "CoarseGrounding",
    "CoordinateStagePoint",
    "CropGrounder",
    "FrozenCapture",
    "GrounderBackend",
    "GrounderFunction",
    "GrounderTrial",
    "GroundingLab",
    "GroundingLabError",
    "HeadToHeadComparison",
    "LabTarget",
    "RetinaCoordinateDebug",
    "SetOfMarkMark",
    "SetOfMarkOverlay",
    "ZoomRefineConfig",
    "ZoomRefineGrounder",
    "ZoomRefineResult",
    "grounding_lab_descriptor",
]
