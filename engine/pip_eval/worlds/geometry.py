"""Pixel/desktop geometry for synthetic captures.

The evaluator's worlds live in *desktop points*; a capture rasterises them at a
Retina backing scale into *image pixels*. Every capture therefore records an
explicit :class:`~pip_core.schemas.CoordinateTransform` instead of letting a
consumer infer a scale, and these helpers are the only place the inverse
transform is defined.

``image_to_desktop`` is provided by the frozen Schema v1 model. This module adds
the inverse and the region/round-trip helpers M1·4 and M3·1 need.
"""

from __future__ import annotations

import math

from pip_core.schemas import CoordinateTransform, Point, Region, Size


def capture_transform(
    *,
    backing_scale: float,
    crop_points: Region,
) -> CoordinateTransform:
    """Transform for one capture cropped from the desktop at ``crop_points``.

    Image pixel ``(0, 0)`` is the crop's top-left desktop point, so the offset is
    the crop origin and the scale is the reciprocal backing scale.
    """

    if backing_scale <= 0.0:
        raise ValueError("backing_scale must be positive")
    scale = 1.0 / backing_scale
    return CoordinateTransform(
        scale_x=scale,
        scale_y=scale,
        offset_x=crop_points.x,
        offset_y=crop_points.y,
    )


def desktop_to_image(point: Point, transform: CoordinateTransform) -> Point:
    """Inverse of :meth:`CoordinateTransform.image_to_desktop`."""

    return Point(
        x=(point.x - transform.offset_x) / transform.scale_x,
        y=(point.y - transform.offset_y) / transform.scale_y,
    )


def image_region_to_desktop(region: Region, transform: CoordinateTransform) -> Region:
    """Map a captured-image rectangle into desktop points."""

    top_left = transform.image_to_desktop(Point(x=region.x, y=region.y))
    bottom_right = transform.image_to_desktop(
        Point(x=region.x + region.width, y=region.y + region.height)
    )
    return Region(
        x=top_left.x,
        y=top_left.y,
        width=bottom_right.x - top_left.x,
        height=bottom_right.y - top_left.y,
    )


def desktop_region_to_image(region: Region, transform: CoordinateTransform) -> Region:
    """Map a desktop rectangle into captured-image pixels."""

    top_left = desktop_to_image(Point(x=region.x, y=region.y), transform)
    bottom_right = desktop_to_image(
        Point(x=region.x + region.width, y=region.y + region.height), transform
    )
    return Region(
        x=top_left.x,
        y=top_left.y,
        width=bottom_right.x - top_left.x,
        height=bottom_right.y - top_left.y,
    )


def roundtrip_error(point: Point, transform: CoordinateTransform) -> float:
    """Largest axis error after desktop → image → desktop round-trip."""

    image_point = desktop_to_image(point, transform)
    back = transform.image_to_desktop(image_point)
    return max(abs(back.x - point.x), abs(back.y - point.y))


def image_size_for(crop_points: Region, backing_scale: float) -> tuple[int, int]:
    """Native pixel dimensions of a crop at ``backing_scale``."""

    width = round(crop_points.width * backing_scale)
    height = round(crop_points.height * backing_scale)
    if width < 1 or height < 1:
        raise ValueError("a capture crop must rasterise to at least one pixel")
    return width, height


def point_in_region(point: Point, region: Region) -> bool:
    """Inclusive point-in-rectangle test used for hit testing and diagnostics."""

    return region.contains(point)


def distance_to_region(point: Point, region: Region) -> float:
    """Euclidean distance from a point to the nearest point inside ``region``."""

    nearest_x = min(max(point.x, region.x), region.x + region.width)
    nearest_y = min(max(point.y, region.y), region.y + region.height)
    return math.hypot(point.x - nearest_x, point.y - nearest_y)


def centered_point(region: Region) -> Point:
    """Centre point of a desktop rectangle."""

    return Point(x=region.x + region.width / 2.0, y=region.y + region.height / 2.0)


def offset_region(region: Region, dx: float, dy: float) -> Region:
    """Translate a rectangle, refusing a negative origin."""

    x = region.x + dx
    y = region.y + dy
    if x < 0.0 or y < 0.0:
        raise ValueError("translated region would leave the non-negative desktop plane")
    return Region(x=x, y=y, width=region.width, height=region.height)


def clamp_region_into(region: Region, container: Region) -> Region:
    """Translate ``region`` minimally so it stays inside ``container``.

    The region is never resized; a region larger than its container is an error.
    """

    if region.width > container.width or region.height > container.height:
        raise ValueError("region is larger than the container it must fit")
    x = min(max(region.x, container.x), container.x + container.width - region.width)
    y = min(max(region.y, container.y), container.y + container.height - region.height)
    return Region(x=x, y=y, width=region.width, height=region.height)


def display_region(size: Size) -> Region:
    """Full-display desktop rectangle at the origin."""

    return Region(x=0.0, y=0.0, width=size.width, height=size.height)


def region_area(region: Region) -> float:
    """Area of a rectangle in squared desktop points."""

    return region.width * region.height


__all__ = [
    "capture_transform",
    "centered_point",
    "clamp_region_into",
    "desktop_region_to_image",
    "desktop_to_image",
    "display_region",
    "distance_to_region",
    "image_region_to_desktop",
    "image_size_for",
    "offset_region",
    "point_in_region",
    "region_area",
    "roundtrip_error",
]
