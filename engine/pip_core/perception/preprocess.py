"""Perception preprocessing: crop, resize, encode and retain exact evidence.

This module turns one captured frame into the exact image handed to a model, and
records enough evidence to reconstruct the geometry (never the pixels at Minimal
depth). The processing order is fixed and reproducible:

1. mask any configured regions (opaque black) in the captured image;
2. crop to the configured source-image region (default: the whole capture);
3. resize so the long edge equals ``target_long_edge`` (aspect preserved);
4. encode with the configured format/quality and hash the exact bytes;
5. build the exact :class:`~pip_core.perception.transforms.ModelCoordinateTransform`.

Recording depth governs *retention*, not inference: Minimal keeps hashes, settings,
dimensions, token estimate and timings and discards the retained pixels with
``AbsentReason.PRUNED``; Inspect/Deep keep the masked model-input bytes and their
SHA-256 so the exact input can be replayed.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Annotated, Protocol, Self

from PIL import Image, ImageDraw, UnidentifiedImageError
from pydantic import Field, model_validator

from pip_core.perception.errors import PreprocessingError
from pip_core.perception.tokens import ImageTokenEstimate, Resolution
from pip_core.perception.transforms import ModelCoordinateTransform
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    Observation,
    Region,
    StrictModel,
    resolved_text,
)
from pip_core.store.depth import RecordingDepth

MEDIA_TYPES: dict[str, str] = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
}


class ImageFormat(StrEnum):
    """Supported model-input encodings."""

    PNG = "png"
    JPEG = "jpeg"
    WEBP = "webp"

    @property
    def pillow_name(self) -> str:
        """Pillow's format name."""

        return {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}[self.value]

    @property
    def media_type(self) -> str:
        """IANA media type of the encoded bytes."""

        return MEDIA_TYPES[self.pillow_name]


class ImageTokenPolicy(StrictModel):
    """Patch/merge arithmetic used to estimate image prompt tokens.

    This is the checkpoint processor's declared arithmetic (documented subset),
    not a measurement of a real tokenizer; the estimate is labelled honestly on
    the resulting evidence.
    """

    patch_size: int = Field(default=14, ge=1, le=64)
    merge_factor: int = Field(default=2, ge=1, le=16)
    notes: str = Field(
        default="processor patch/merge arithmetic; not a tokenizer measurement",
        max_length=300,
    )

    def estimate(self, *, width_px: int, height_px: int) -> int:
        """Estimated image tokens for one preprocessed image."""

        patches_w = (width_px + self.patch_size - 1) // self.patch_size
        patches_h = (height_px + self.patch_size - 1) // self.patch_size
        merged_w = (patches_w + self.merge_factor - 1) // self.merge_factor
        merged_h = (patches_h + self.merge_factor - 1) // self.merge_factor
        return max(1, merged_w * merged_h)


class PreprocessConfig(StrictModel):
    """User-facing preprocessing settings (L3 perception stage)."""

    target_long_edge: int = Field(
        default=1024,
        ge=64,
        le=4096,
        description="Long edge of the exact model input, in pixels.",
    )
    crop_region_px: Region | None = Field(
        default=None,
        description=(
            "Optional crop in source capture pixels; None uses the full capture. "
            "Offsets are recorded exactly in the coordinate transform."
        ),
    )
    compression_format: ImageFormat = Field(
        default=ImageFormat.PNG,
        description="Encoding handed to the model (PNG, JPEG or WEBP).",
    )
    jpeg_quality: int = Field(
        default=90,
        ge=1,
        le=100,
        description="Quality for JPEG/WEBP encoding; ignored for PNG.",
    )
    recording_depth: RecordingDepth = Field(
        default=RecordingDepth.MINIMAL,
        description=(
            "Minimal prunes retained pixels; Inspect/Deep retain the exact masked "
            "model input for replay."
        ),
    )
    mask_regions_px: tuple[Region, ...] = Field(
        default=(),
        max_length=16,
        description="Regions in source capture pixels painted opaque black before encoding.",
    )
    image_token_policy: ImageTokenPolicy = Field(
        default_factory=ImageTokenPolicy,
        description="Declared patch/merge arithmetic for the image-token estimate.",
    )
    allow_upscale: bool = Field(
        default=True,
        description="Whether a target longer than the crop may enlarge the input.",
    )

    def fingerprint(self) -> str:
        """Stable SHA-256 of every effective preprocessing setting."""

        payload = self.model_dump(mode="json")
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


class ObservationLike(Protocol):
    """Structural view of a capture provider (e.g. a synthetic world observation)."""

    @property
    def observation(self) -> Observation: ...

    @property
    def png_bytes(self) -> bytes: ...


@dataclass(frozen=True, slots=True)
class PerceptionSource:
    """One capture: typed observation metadata plus the encoded frame bytes."""

    observation: Observation
    image_bytes: bytes = field(repr=False)
    media_type: str = "image/png"

    @classmethod
    def from_observation_like(cls, source: ObservationLike) -> PerceptionSource:
        """Build a source from any object exposing ``observation`` and PNG bytes."""

        return cls(observation=source.observation, image_bytes=source.png_bytes)

    @property
    def display_id(self) -> str:
        """Active display id, falling back to the first captured display."""

        observation = self.observation
        active = resolved_text(observation.active_display_id)
        for display in observation.displays:
            if display.display_id == active:
                return display.display_id
        return observation.displays[0].display_id

    @property
    def backing_scale(self) -> float:
        """Retina backing scale of the active display."""

        display_id = self.display_id
        for display in self.observation.displays:
            if display.display_id == display_id:
                return display.backing_scale
        raise PreprocessingError(
            "observation has no display metadata",
            observation_id=self.observation.observation_id,
        )


@dataclass(frozen=True, slots=True)
class PreprocessResult:
    """Transient preprocessing output plus everything needed for its evidence record.

    ``transient_image_bytes`` is the exact model input for *this* prediction. It is
    never serialized at Minimal depth: :meth:`to_evidence` replaces it with an
    :class:`~pip_core.schemas.AbsentField` carrying ``AbsentReason.PRUNED``.
    """

    source_sha256: str
    model_input_sha256: str
    transient_image_bytes: bytes = field(repr=False)
    media_type: str
    source_width_px: int
    source_height_px: int
    crop_region_px: Region
    output_width_px: int
    output_height_px: int
    format: ImageFormat
    jpeg_quality: int
    target_long_edge: int
    upscaled: bool
    image_token_estimate: ImageTokenEstimate
    transform: ModelCoordinateTransform
    preprocess_ms: float
    recording_depth: RecordingDepth
    mask_regions_px: tuple[Region, ...]
    work_pixels: int
    config_fingerprint: str
    crop_clamped: bool

    def to_evidence(self) -> PreprocessEvidence:
        """Build the retention-aware evidence record for this preprocessing run."""

        if self.recording_depth is RecordingDepth.MINIMAL:
            retained: bytes | AbsentField[bytes] = AbsentField[bytes](
                absent_reason=AbsentReason.PRUNED, type_hint="bytes"
            )
        else:
            retained = self.transient_image_bytes
        return PreprocessEvidence(
            source_sha256=self.source_sha256,
            model_input_sha256=self.model_input_sha256,
            media_type=self.media_type,
            source_width_px=self.source_width_px,
            source_height_px=self.source_height_px,
            crop_region_px=self.crop_region_px,
            output_width_px=self.output_width_px,
            output_height_px=self.output_height_px,
            format=self.format,
            jpeg_quality=self.jpeg_quality,
            target_long_edge=self.target_long_edge,
            upscaled=self.upscaled,
            image_token_estimate=self.image_token_estimate,
            transform=self.transform,
            preprocess_ms=self.preprocess_ms,
            recording_depth=self.recording_depth,
            mask_regions_px=self.mask_regions_px,
            work_pixels=self.work_pixels,
            config_fingerprint=self.config_fingerprint,
            crop_clamped=self.crop_clamped,
            retained_image_bytes=retained,
            replayable=not isinstance(retained, AbsentField),
        )


class PreprocessEvidence(StrictModel):
    """Retained record of one preprocessing run.

    At Minimal depth ``retained_image_bytes`` is explicitly absent with
    ``AbsentReason.PRUNED`` and ``replayable`` is false. At Inspect/Deep depth the
    exact masked bytes are retained and their SHA-256 must match.
    """

    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    media_type: str = Field(min_length=1, max_length=64)
    source_width_px: int = Field(ge=1, le=20_000)
    source_height_px: int = Field(ge=1, le=20_000)
    crop_region_px: Region
    output_width_px: int = Field(ge=1, le=20_000)
    output_height_px: int = Field(ge=1, le=20_000)
    format: ImageFormat
    jpeg_quality: int = Field(ge=1, le=100)
    target_long_edge: int = Field(ge=64, le=4096)
    upscaled: bool
    image_token_estimate: ImageTokenEstimate
    transform: ModelCoordinateTransform
    preprocess_ms: float = Field(ge=0.0)
    recording_depth: RecordingDepth
    mask_regions_px: tuple[Region, ...] = Field(default=(), max_length=16)
    work_pixels: int = Field(ge=0)
    config_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    crop_clamped: bool
    retained_image_bytes: Annotated[
        bytes | AbsentField[bytes], Field(union_mode="left_to_right")
    ] = Field(repr=False)
    replayable: bool

    @model_validator(mode="after")
    def _retention_matches_depth(self) -> Self:
        if self.recording_depth is RecordingDepth.MINIMAL:
            if not isinstance(self.retained_image_bytes, AbsentField):
                raise ValueError("Minimal recording depth must not retain model input")
            if self.retained_image_bytes.absent_reason is not AbsentReason.PRUNED:
                raise ValueError("a discarded Minimal input must be marked pruned")
            if self.replayable:
                raise ValueError("pruned pixels cannot be replayable")
        else:
            if isinstance(self.retained_image_bytes, AbsentField):
                raise ValueError(
                    f"recording depth {self.recording_depth.value!r} must retain "
                    "the masked model input"
                )
            if (
                hashlib.sha256(self.retained_image_bytes).hexdigest()
                != self.model_input_sha256
            ):
                raise ValueError("retained model input sha256 does not match its bytes")
            if not self.replayable:
                raise ValueError("retained model input must be replayable")
        return self


def _compute_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _round_rect(region: Region, *, width: int, height: int) -> tuple[int, int, int, int]:
    left = max(0, min(width, round(region.x)))
    top = max(0, min(height, round(region.y)))
    right = max(0, min(width, round(region.x + region.width)))
    bottom = max(0, min(height, round(region.y + region.height)))
    if right - left < 1 or bottom - top < 1:
        raise PreprocessingError(
            "crop region does not contain at least one pixel after rounding",
            requested=region.model_dump(mode="json"),
        )
    return left, top, right, bottom


class PerceptionPreprocessor:
    """Deterministic crop/resize/encode pipeline for model input."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._clock = clock

    def preprocess(
        self,
        source: PerceptionSource,
        config: PreprocessConfig,
        *,
        observation: Observation | None = None,
    ) -> PreprocessResult:
        """Produce the exact model input and its geometry for one capture."""

        started = self._clock()
        metadata = observation if observation is not None else source.observation
        if metadata.observation_id != source.observation.observation_id:
            raise PreprocessingError(
                "observation metadata does not match the capture source",
                source_observation=source.observation.observation_id,
                provided_observation=metadata.observation_id,
            )
        if not source.image_bytes:
            raise PreprocessingError(
                "capture has no image bytes",
                observation_id=metadata.observation_id,
            )
        source_sha = _compute_hash(source.image_bytes)
        try:
            with Image.open(io.BytesIO(source.image_bytes)) as decoded:
                decoded.load()
                image = decoded.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise PreprocessingError(
                f"capture is not a decodable image: {exc}",
                observation_id=metadata.observation_id,
                source_sha256=source_sha,
            ) from exc
        width, height = image.size
        if width < 1 or height < 1:
            raise PreprocessingError(
                "capture decoded to an empty image",
                observation_id=metadata.observation_id,
            )

        if config.mask_regions_px:
            draw = ImageDraw.Draw(image)
            for region in config.mask_regions_px:
                if (
                    region.x < 0
                    or region.y < 0
                    or region.x + region.width > width
                    or region.y + region.height > height
                ):
                    raise PreprocessingError(
                        "mask region falls outside the captured image",
                        region=region.model_dump(mode="json"),
                        capture_width_px=width,
                        capture_height_px=height,
                    )
                draw.rectangle(
                    (
                        round(region.x),
                        round(region.y),
                        round(region.x + region.width),
                        round(region.y + region.height),
                    ),
                    fill=(0, 0, 0),
                )

        requested_crop = config.crop_region_px
        if requested_crop is None:
            left, top, right, bottom = 0, 0, width, height
            crop_clamped = False
        else:
            left, top, right, bottom = _round_rect(
                requested_crop, width=width, height=height
            )
            crop_clamped = (
                left != requested_crop.x
                or top != requested_crop.y
                or right != requested_crop.x + requested_crop.width
                or bottom != requested_crop.y + requested_crop.height
            )
        crop_width = right - left
        crop_height = bottom - top
        if (left, top, right, bottom) != (0, 0, width, height):
            image = image.crop((left, top, right, bottom))

        long_edge = max(crop_width, crop_height)
        if config.target_long_edge < long_edge or (
            config.target_long_edge > long_edge and config.allow_upscale
        ):
            scale = config.target_long_edge / long_edge
            if crop_width >= crop_height:
                output_width = config.target_long_edge
                output_height = max(1, round(crop_height * scale))
            else:
                output_height = config.target_long_edge
                output_width = max(1, round(crop_width * scale))
            image = image.resize((output_width, output_height), Image.Resampling.LANCZOS)
        else:
            output_width, output_height = crop_width, crop_height

        encoded, media_type = self._encode(image, config)
        model_input_sha = _compute_hash(encoded)
        display_backing = self._backing_scale(metadata, source)
        try:
            transform = ModelCoordinateTransform.build(
                model_width_px=output_width,
                model_height_px=output_height,
                crop_region_px=Region(
                    x=float(left),
                    y=float(top),
                    width=float(crop_width),
                    height=float(crop_height),
                ),
                capture_width_px=width,
                capture_height_px=height,
                capture_transform=metadata.coordinate_transform,
                backing_scale=display_backing,
            )
        except ValueError as exc:
            raise PreprocessingError(
                f"capture coordinate metadata is inconsistent: {exc}",
                observation_id=metadata.observation_id,
                crop_region_px=[left, top, crop_width, crop_height],
                backing_scale=display_backing,
            ) from exc
        estimate = config.image_token_policy.estimate(
            width_px=output_width, height_px=output_height
        )
        preprocess_ms = max(0.0, (self._clock() - started) * 1_000.0)
        return PreprocessResult(
            source_sha256=source_sha,
            model_input_sha256=model_input_sha,
            transient_image_bytes=encoded,
            media_type=media_type,
            source_width_px=width,
            source_height_px=height,
            crop_region_px=Region(
                x=float(left),
                y=float(top),
                width=float(crop_width),
                height=float(crop_height),
            ),
            output_width_px=output_width,
            output_height_px=output_height,
            format=config.compression_format,
            jpeg_quality=config.jpeg_quality,
            target_long_edge=config.target_long_edge,
            upscaled=transform.upscaled,
            image_token_estimate=ImageTokenEstimate(
                tokens=estimate,
                method="processor_formula",
                resolution=Resolution(
                    width_px=output_width, height_px=output_height
                ),
                notes=AbsentField[str](
                    absent_reason=AbsentReason.NOT_EXPOSED, type_hint="str"
                ),
            ),
            transform=transform,
            preprocess_ms=preprocess_ms,
            recording_depth=config.recording_depth,
            mask_regions_px=config.mask_regions_px,
            work_pixels=crop_width * crop_height + output_width * output_height,
            config_fingerprint=config.fingerprint(),
            crop_clamped=crop_clamped,
        )

    @staticmethod
    def _backing_scale(observation: Observation, source: PerceptionSource) -> float:
        display_id = resolved_text(observation.active_display_id)
        candidates = observation.displays
        for display in candidates:
            if display.display_id == display_id:
                return display.backing_scale
        return source.backing_scale

    @staticmethod
    def _encode(image: Image.Image, config: PreprocessConfig) -> tuple[bytes, str]:
        buffer = io.BytesIO()
        format_name = config.compression_format.pillow_name
        if format_name == "PNG":
            image.save(buffer, format="PNG", optimize=False)
        elif format_name == "JPEG":
            image.save(
                buffer,
                format="JPEG",
                quality=config.jpeg_quality,
                subsampling=0,
                optimize=False,
            )
        else:
            image.save(
                buffer,
                format="WEBP",
                quality=config.jpeg_quality,
                method=4,
            )
        return buffer.getvalue(), config.compression_format.media_type


def retention_flags(evidence: PreprocessEvidence) -> tuple[bool, AbsentReason | None]:
    """Convenience: (replayable, absent reason) for a retained-input record."""

    retained = evidence.retained_image_bytes
    if isinstance(retained, AbsentField):
        return False, retained.absent_reason
    return True, None


__all__ = [
    "MEDIA_TYPES",
    "ImageFormat",
    "ImageTokenPolicy",
    "ObservationLike",
    "PerceptionPreprocessor",
    "PerceptionSource",
    "PreprocessConfig",
    "PreprocessEvidence",
    "PreprocessResult",
    "retention_flags",
]
