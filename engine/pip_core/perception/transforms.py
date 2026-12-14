"""Exact, invertible model-pixel ↔ capture-pixel ↔ desktop-point transforms.

A preprocessed model input is a *crop* of a Retina capture, *resized* to a target
long edge. Neither the crop offset nor the resize factor may be inferred from a
display scale at the point of use: PLAN §03.2 requires the exact transform between
model pixels and desktop points to be recorded with every capture. This module is
that record.

All mappings are linear and exact in floating point:

    capture_px = model_px * (crop_px / model_px) + crop_origin_px
    desktop_pt = capture_px * capture_scale + capture_offset_pt

``capture_scale`` is the reciprocal Retina backing scale (1.0 or 0.5 for 1x/2x),
so both 1x and 2x displays round-trip with only floating-point noise. The remaining
honest error is the model pixel grid itself: half a model pixel maps to
``rounding_bound_pt`` desktop points, which callers can compare against their
grounding tolerance instead of pretending the resize is lossless.
"""

from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator

from pip_core.schemas import MAX_COORDINATE, CoordinateTransform, Point, Region, StrictModel


class ModelCoordinateTransform(StrictModel):
    """The exact transform for one preprocessed model input."""

    model_width_px: int = Field(ge=1, le=20_000)
    model_height_px: int = Field(ge=1, le=20_000)
    capture_width_px: int = Field(ge=1, le=20_000)
    capture_height_px: int = Field(ge=1, le=20_000)
    crop_origin_x_px: float = Field(ge=-1e-6, le=MAX_COORDINATE)
    crop_origin_y_px: float = Field(ge=-1e-6, le=MAX_COORDINATE)
    crop_width_px: float = Field(gt=0.0, le=MAX_COORDINATE)
    crop_height_px: float = Field(gt=0.0, le=MAX_COORDINATE)
    capture_scale_x: float = Field(gt=0.0, le=16.0)
    capture_scale_y: float = Field(gt=0.0, le=16.0)
    capture_offset_x_pt: float = Field(ge=-MAX_COORDINATE, le=MAX_COORDINATE)
    capture_offset_y_pt: float = Field(ge=-MAX_COORDINATE, le=MAX_COORDINATE)
    backing_scale: float = Field(gt=0.0, le=8.0)

    @model_validator(mode="after")
    def _geometry_is_coherent(self) -> Self:
        if self.crop_origin_x_px + self.crop_width_px > self.capture_width_px + 0.5:
            raise ValueError("crop extends past the captured image width")
        if self.crop_origin_y_px + self.crop_height_px > self.capture_height_px + 0.5:
            raise ValueError("crop extends past the captured image height")
        expected = 1.0 / self.backing_scale
        if abs(self.capture_scale_x - expected) > 1e-6 * expected:
            raise ValueError(
                "capture_scale_x disagrees with the declared backing scale"
            )
        if abs(self.capture_scale_y - expected) > 1e-6 * expected:
            raise ValueError(
                "capture_scale_y disagrees with the declared backing scale"
            )
        return self

    @classmethod
    def build(
        cls,
        *,
        model_width_px: int,
        model_height_px: int,
        crop_region_px: Region,
        capture_width_px: int,
        capture_height_px: int,
        capture_transform: CoordinateTransform,
        backing_scale: float,
    ) -> ModelCoordinateTransform:
        """Construct a transform from a resolved crop and capture metadata."""

        return cls(
            model_width_px=model_width_px,
            model_height_px=model_height_px,
            capture_width_px=capture_width_px,
            capture_height_px=capture_height_px,
            crop_origin_x_px=crop_region_px.x,
            crop_origin_y_px=crop_region_px.y,
            crop_width_px=crop_region_px.width,
            crop_height_px=crop_region_px.height,
            capture_scale_x=capture_transform.scale_x,
            capture_scale_y=capture_transform.scale_y,
            capture_offset_x_pt=capture_transform.offset_x,
            capture_offset_y_pt=capture_transform.offset_y,
            backing_scale=backing_scale,
        )

    @property
    def crop_region_px(self) -> Region:
        """The source-image crop this model input came from, in capture pixels."""

        return Region(
            x=self.crop_origin_x_px,
            y=self.crop_origin_y_px,
            width=self.crop_width_px,
            height=self.crop_height_px,
        )

    @property
    def capture_transform(self) -> CoordinateTransform:
        """The frozen Schema v1 capture-pixel → desktop-point transform."""

        return CoordinateTransform(
            scale_x=self.capture_scale_x,
            scale_y=self.capture_scale_y,
            offset_x=self.capture_offset_x_pt,
            offset_y=self.capture_offset_y_pt,
        )

    @property
    def resize_scale_x(self) -> float:
        """Horizontal model-pixels per capture-pixel."""

        return self.model_width_px / self.crop_width_px

    @property
    def resize_scale_y(self) -> float:
        """Vertical model-pixels per capture-pixel."""

        return self.model_height_px / self.crop_height_px

    @property
    def upscaled(self) -> bool:
        """True when the model input was enlarged relative to the capture crop."""

        return self.resize_scale_x > 1.0 or self.resize_scale_y > 1.0

    @property
    def rounding_bound_pt(self) -> float:
        """Half a model pixel expressed in desktop points (the honesty bound)."""

        x_bound = 0.5 * self.capture_scale_x / self.resize_scale_x
        y_bound = 0.5 * self.capture_scale_y / self.resize_scale_y
        return max(x_bound, y_bound)

    def model_to_capture(self, point: Point) -> Point:
        """Map model-input pixels into source capture pixels."""

        return Point(
            x=point.x / self.resize_scale_x + self.crop_origin_x_px,
            y=point.y / self.resize_scale_y + self.crop_origin_y_px,
        )

    def capture_to_model(self, point: Point) -> tuple[float, float]:
        """Map capture pixels into model-input pixels (may fall outside the crop)."""

        return (
            (point.x - self.crop_origin_x_px) * self.resize_scale_x,
            (point.y - self.crop_origin_y_px) * self.resize_scale_y,
        )

    def capture_to_desktop(self, point: Point) -> Point:
        """Map source capture pixels into desktop points."""

        return Point(
            x=point.x * self.capture_scale_x + self.capture_offset_x_pt,
            y=point.y * self.capture_scale_y + self.capture_offset_y_pt,
        )

    def desktop_to_capture(self, point: Point) -> tuple[float, float]:
        """Map desktop points into source capture pixels (may fall outside)."""

        return (
            (point.x - self.capture_offset_x_pt) / self.capture_scale_x,
            (point.y - self.capture_offset_y_pt) / self.capture_scale_y,
        )

    def model_to_desktop(self, point: Point) -> Point:
        """Map model-input pixels directly into desktop points."""

        return self.capture_to_desktop(self.model_to_capture(point))

    def desktop_to_model(self, point: Point) -> tuple[float, float]:
        """Map desktop points into model-input pixels (may fall outside the crop)."""

        capture_x, capture_y = self.desktop_to_capture(point)
        return (
            (capture_x - self.crop_origin_x_px) * self.resize_scale_x,
            (capture_y - self.crop_origin_y_px) * self.resize_scale_y,
        )

    def desktop_to_model_point(self, point: Point) -> Point | None:
        """Desktop point in model pixels, or ``None`` when outside the model crop."""

        x, y = self.desktop_to_model(point)
        if not (0.0 <= x <= self.model_width_px and 0.0 <= y <= self.model_height_px):
            return None
        return Point(x=x, y=y)

    def model_region_to_desktop(self, region: Region) -> Region:
        """Map a model-pixel rectangle into desktop points."""

        top_left = self.model_to_desktop(Point(x=region.x, y=region.y))
        bottom_right = self.model_to_desktop(
            Point(x=region.x + region.width, y=region.y + region.height)
        )
        return Region(
            x=top_left.x,
            y=top_left.y,
            width=bottom_right.x - top_left.x,
            height=bottom_right.y - top_left.y,
        )

    def desktop_region_to_model(self, region: Region) -> Region:
        """Map a desktop rectangle into model pixels.

        Raises a validation error when the rectangle is not fully inside the model
        crop, so a caller cannot silently clamp an annotation.
        """

        x, y = self.desktop_to_model(Point(x=region.x, y=region.y))
        right, bottom = self.desktop_to_model(
            Point(x=region.x + region.width, y=region.y + region.height)
        )
        return Region(x=x, y=y, width=right - x, height=bottom - y)

    def roundtrip_error(self, desktop_point: Point) -> float:
        """Largest axis error after desktop → model → desktop."""

        model_x, model_y = self.desktop_to_model(desktop_point)
        back = self.model_to_desktop(Point(x=model_x, y=model_y))
        return max(abs(back.x - desktop_point.x), abs(back.y - desktop_point.y))


__all__ = ["ModelCoordinateTransform"]
