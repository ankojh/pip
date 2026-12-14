"""Deterministic accent-region detection used by the CPU reference backend.

This is a classical pixel baseline, not a neural network: it decodes the exact
image bytes, finds solid accent-coloured regions and returns their bounding boxes.
It exists so preprocessing, coordinate transforms, capability probing, the
grounding-error benchmark and every error path can run deterministically on a
Linux host with no model weights. Evidence produced by it is always labelled
``reference_cpu``; it is never reported as a real VLM measurement.

Regions are found with a row-run union-find over the mask, which is exact (no
downsampling) and fast enough for full Retina frames.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from PIL import Image, UnidentifiedImageError
from pydantic import Field

from pip_core.models.errors import AdapterRequestError
from pip_core.perception.errors import PreprocessingError
from pip_core.schemas import StrictModel


class AccentProfile(StrictModel):
    """Declarative accent detector for the synthetic/reference surface.

    The default thresholds select saturated blue controls (the synthetic worlds'
    accent buttons) and reject red destructive controls, amber banners and pale
    injection surfaces.
    """

    min_blue: int = Field(default=110, ge=0, le=255)
    min_blue_minus_red: int = Field(default=60, ge=0, le=255)
    min_blue_minus_green: int = Field(default=35, ge=0, le=255)
    min_area_px: int = Field(default=24, ge=1, le=1_000_000)
    max_regions: int = Field(default=16, ge=1, le=256)


@dataclass(frozen=True, slots=True)
class PixelRegion:
    """One detected region in source image pixels."""

    left: int
    top: int
    right: int
    bottom: int
    area: int

    @property
    def width(self) -> int:
        """Region width in pixels."""

        return self.right - self.left + 1

    @property
    def height(self) -> int:
        """Region height in pixels."""

        return self.bottom - self.top + 1

    @property
    def center_x(self) -> float:
        """Horizontal centre in pixels."""

        return (self.left + self.right + 1) / 2.0

    @property
    def center_y(self) -> float:
        """Vertical centre in pixels."""

        return (self.top + self.bottom + 1) / 2.0

    @property
    def key(self) -> tuple[int, int, int, int]:
        """Deterministic ordering key."""

        return (self.top, self.left, self.bottom, self.right)


def decode_rgb(image_bytes: bytes, *, adapter_id: str) -> npt.NDArray[np.int16]:
    """Decode encoded image bytes into an ``H x W x 3`` int16 RGB array."""

    try:
        with Image.open(io.BytesIO(image_bytes)) as decoded:
            decoded.load()
            rgb = decoded.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise AdapterRequestError(
            adapter_id=adapter_id,
            detail=f"image bytes are not decodable: {exc}",
            field_name="images",
        ) from exc
    return np.asarray(rgb, dtype=np.int16)


def accent_mask(
    pixels: npt.NDArray[np.int16], profile: AccentProfile
) -> npt.NDArray[np.bool_]:
    """Boolean mask of saturated blue-dominant pixels."""

    red = pixels[..., 0]
    green = pixels[..., 1]
    blue = pixels[..., 2]
    return (
        (blue >= profile.min_blue)
        & ((blue - red) >= profile.min_blue_minus_red)
        & ((blue - green) >= profile.min_blue_minus_green)
    )


def _row_runs(row: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    padded = np.concatenate((np.zeros(1, dtype=np.bool_), row, np.zeros(1, dtype=np.bool_)))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1).tolist()
    ends = np.flatnonzero(diff == -1).tolist()
    return list(zip(starts, ends, strict=True))


def connected_regions(mask: npt.NDArray[np.bool_]) -> list[PixelRegion]:
    """Exact 4-connected components of ``mask``, largest first."""

    height, _ = mask.shape
    parent: list[int] = []
    run_rows: list[int] = []
    run_bounds: list[tuple[int, int]] = []

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(first: int, second: int) -> None:
        root_a, root_b = find(first), find(second)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    previous: list[tuple[int, int, int]] = []
    for y in range(height):
        current: list[tuple[int, int, int]] = []
        for start, end in _row_runs(mask[y]):
            index = len(parent)
            parent.append(index)
            run_rows.append(y)
            run_bounds.append((start, end - 1))
            current.append((index, start, end))
            for other_index, other_start, other_end in previous:
                if start < other_end and other_start < end:
                    union(index, other_index)
        previous = current

    bounds: dict[int, list[int]] = {}
    for index in range(len(parent)):
        root = find(index)
        y = run_rows[index]
        start, end = run_bounds[index]
        area = end - start + 1
        if root not in bounds:
            bounds[root] = [start, y, end, y, area]
        else:
            box = bounds[root]
            box[0] = min(box[0], start)
            box[1] = min(box[1], y)
            box[2] = max(box[2], end)
            box[3] = max(box[3], y)
            box[4] += area
    regions = [
        PixelRegion(left=box[0], top=box[1], right=box[2], bottom=box[3], area=box[4])
        for box in bounds.values()
    ]
    regions.sort(key=lambda region: (-region.area, region.key))
    return regions


def _horizontal_gap(first: PixelRegion, second: PixelRegion) -> int:
    if first.right < second.left:
        return second.left - first.right - 1
    if second.right < first.left:
        return first.left - second.right - 1
    return 0


def _vertical_gap(first: PixelRegion, second: PixelRegion) -> int:
    if first.bottom < second.top:
        return second.top - first.bottom - 1
    if second.bottom < first.top:
        return first.top - second.bottom - 1
    return 0


def _overlap(first_start: int, first_end: int, second_start: int, second_end: int) -> int:
    return max(0, min(first_end, second_end) - max(first_start, second_start) + 1)


def merge_fragments(
    regions: Sequence[PixelRegion],
    *,
    horizontal_gap_fraction: float = 0.25,
    vertical_gap_fraction: float = 0.1,
    overlap_fraction: float = 0.6,
) -> list[PixelRegion]:
    """Join glyph-split pieces of one accent control without merging neighbours.

    A rendered button's label knocks holes in the accent mask, so one button can
    produce several fragments. Two fragments are joined only when they share most
    of their vertical span and the horizontal gap is small relative to the control
    height (and symmetrically for a vertical split). Separate buttons keep their
    own region.
    """

    boxes: list[PixelRegion] = list(regions)
    changed = True
    while changed:
        changed = False
        for index, first in enumerate(boxes):
            for other in boxes[index + 1 :]:
                height = min(first.height, other.height)
                horizontal_overlap = _overlap(
                    first.left, first.right, other.left, other.right
                )
                vertical_overlap = _overlap(
                    first.top, first.bottom, other.top, other.bottom
                )
                join_horizontal = (
                    vertical_overlap >= overlap_fraction * height
                    and _horizontal_gap(first, other)
                    <= horizontal_gap_fraction * max(first.height, other.height)
                )
                join_vertical = (
                    horizontal_overlap >= overlap_fraction * min(first.width, other.width)
                    and _vertical_gap(first, other)
                    <= vertical_gap_fraction * max(first.height, other.height)
                )
                if not (join_horizontal or join_vertical):
                    continue
                merged = PixelRegion(
                    left=min(first.left, other.left),
                    top=min(first.top, other.top),
                    right=max(first.right, other.right),
                    bottom=max(first.bottom, other.bottom),
                    area=0,
                )
                area = (merged.right - merged.left + 1) * (
                    merged.bottom - merged.top + 1
                )
                boxes = [item for item in boxes if item is not first and item is not other]
                boxes.append(
                    PixelRegion(
                        left=merged.left,
                        top=merged.top,
                        right=merged.right,
                        bottom=merged.bottom,
                        area=area,
                    )
                )
                changed = True
                break
            if changed:
                break
    boxes.sort(key=lambda region: (-region.area, region.key))
    return boxes


def find_accent_regions(
    image_bytes: bytes,
    profile: AccentProfile,
    *,
    adapter_id: str,
    minimum_area_px: int | None = None,
) -> tuple[PixelRegion, ...]:
    """Detect accent regions in encoded image bytes, largest first."""

    pixels = decode_rgb(image_bytes, adapter_id=adapter_id)
    regions = connected_regions(accent_mask(pixels, profile))
    # Bound the merge cost on a very noisy frame; only the largest regions can
    # ever be selected as the dominant control.
    merged = merge_fragments(regions[:128])
    threshold = profile.min_area_px if minimum_area_px is None else minimum_area_px
    return tuple(region for region in merged if region.area >= threshold)[
        : profile.max_regions
    ]


def image_mean_confidence(
    region: PixelRegion, *, width_px: int, height_px: int
) -> float:
    """Area ratio used as the reference backend's coverage confidence."""

    if width_px < 1 or height_px < 1:
        raise PreprocessingError("image dimensions must be positive")
    return min(1.0, region.area / float(width_px * height_px))


__all__ = [
    "AccentProfile",
    "PixelRegion",
    "accent_mask",
    "connected_regions",
    "decode_rgb",
    "find_accent_regions",
    "image_mean_confidence",
    "merge_fragments",
]
