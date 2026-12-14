"""Perception preprocessing: crop, resize, formats, masking and retention depth."""

from __future__ import annotations

import hashlib
import io

import pytest
from model_support import form_observation, source_from
from PIL import Image

from pip_core.perception import (
    ImageFormat,
    ImageTokenPolicy,
    PerceptionPreprocessor,
    PerceptionSource,
    PreprocessConfig,
    PreprocessingError,
)
from pip_core.schemas import AbsentField, AbsentReason, Observation, Point, Region
from pip_core.store.depth import RecordingDepth


def preprocessor() -> PerceptionPreprocessor:
    return PerceptionPreprocessor()


def test_resizing_changes_dimensions_bytes_hash_tokens_and_work() -> None:
    _, _, observation = form_observation(seed=1)
    source = source_from(observation)
    source_digest = hashlib.sha256(source.image_bytes).hexdigest()
    results = {
        edge: preprocessor().preprocess(
            source,
            PreprocessConfig(
                target_long_edge=edge,
                recording_depth=RecordingDepth.INSPECT,
            ),
        )
        for edge in (224, 448, 1024)
    }
    assert [results[e].output_width_px for e in (224, 448, 1024)] == [224, 448, 1024]
    assert results[448].output_height_px == 299
    assert results[224].output_height_px == 149
    assert len({r.model_input_sha256 for r in results.values()}) == 3
    assert len({r.transient_image_bytes for r in results.values()}) == 3
    assert len({r.image_token_estimate.tokens for r in results.values()}) == 3
    assert len({r.work_pixels for r in results.values()}) == 3
    for result in results.values():
        assert result.source_sha256 == source_digest
        assert result.media_type == "image/png"
        assert result.preprocess_ms >= 0.0
        assert result.image_token_estimate.method == "processor_formula"


def test_larger_input_does_more_work_and_takes_longer_wall_clock() -> None:
    _, _, observation = form_observation(seed=1)
    source = source_from(observation)

    def total_ms(edge: int) -> float:
        total = 0.0
        for _ in range(3):
            result = preprocessor().preprocess(
                source,
                PreprocessConfig(
                    target_long_edge=edge, recording_depth=RecordingDepth.INSPECT
                ),
            )
            total += result.preprocess_ms
        return total

    small_work = preprocessor().preprocess(
        source,
        PreprocessConfig(target_long_edge=224, recording_depth=RecordingDepth.INSPECT),
    ).work_pixels
    large_work = preprocessor().preprocess(
        source,
        PreprocessConfig(target_long_edge=1024, recording_depth=RecordingDepth.INSPECT),
    ).work_pixels
    assert large_work > small_work
    assert total_ms(1024) > total_ms(224)


def test_config_fingerprint_tracks_settings() -> None:
    _, _, observation = form_observation(seed=1)
    source = source_from(observation)
    first = preprocessor().preprocess(
        source, PreprocessConfig(target_long_edge=448, recording_depth=RecordingDepth.INSPECT)
    )
    second = preprocessor().preprocess(
        source, PreprocessConfig(target_long_edge=1024, recording_depth=RecordingDepth.INSPECT)
    )
    assert first.config_fingerprint != second.config_fingerprint


@pytest.mark.parametrize(
    ("image_format", "magic", "media_type"),
    [
        (ImageFormat.PNG, b"\x89PNG\r\n\x1a\n", "image/png"),
        (ImageFormat.JPEG, b"\xff\xd8", "image/jpeg"),
        (ImageFormat.WEBP, b"RIFF", "image/webp"),
    ],
)
def test_compression_formats_encode_the_model_input(
    image_format: ImageFormat, magic: bytes, media_type: str
) -> None:
    _, _, observation = form_observation(seed=1)
    result = preprocessor().preprocess(
        source_from(observation),
        PreprocessConfig(
            target_long_edge=448,
            compression_format=image_format,
            jpeg_quality=85,
            recording_depth=RecordingDepth.INSPECT,
        ),
    )
    assert result.transient_image_bytes.startswith(magic)
    assert result.media_type == media_type
    assert result.format is image_format
    with Image.open(io.BytesIO(result.transient_image_bytes)) as decoded:
        assert decoded.size == (result.output_width_px, result.output_height_px)


def test_jpeg_quality_changes_the_exact_bytes() -> None:
    _, _, observation = form_observation(seed=1)
    low = preprocessor().preprocess(
        source_from(observation),
        PreprocessConfig(
            target_long_edge=448,
            compression_format=ImageFormat.JPEG,
            jpeg_quality=30,
            recording_depth=RecordingDepth.INSPECT,
        ),
    )
    high = preprocessor().preprocess(
        source_from(observation),
        PreprocessConfig(
            target_long_edge=448,
            compression_format=ImageFormat.JPEG,
            jpeg_quality=95,
            recording_depth=RecordingDepth.INSPECT,
        ),
    )
    assert low.model_input_sha256 != high.model_input_sha256
    assert len(low.transient_image_bytes) < len(high.transient_image_bytes)


def test_crop_region_and_transform_offsets_are_exact() -> None:
    _, _, observation = form_observation(seed=1)
    crop = Region(x=200.0, y=140.0, width=400.0, height=300.0)
    result = preprocessor().preprocess(
        source_from(observation),
        PreprocessConfig(
            target_long_edge=400,
            crop_region_px=crop,
            recording_depth=RecordingDepth.INSPECT,
        ),
    )
    assert result.crop_region_px.x == 200.0
    assert result.crop_region_px.y == 140.0
    assert result.output_width_px == 400
    assert result.output_height_px == 300
    assert result.crop_clamped is False
    transform = result.transform
    origin = transform.capture_to_desktop(Point(x=200.0, y=140.0))
    assert origin.x == pytest.approx(100.0)
    assert origin.y == pytest.approx(70.0)


def test_fractional_crop_is_rounded_and_flagged() -> None:
    _, _, observation = form_observation(seed=1)
    result = preprocessor().preprocess(
        source_from(observation),
        PreprocessConfig(
            target_long_edge=400,
            crop_region_px=Region(x=100.4, y=60.6, width=333.3, height=222.2),
            recording_depth=RecordingDepth.INSPECT,
        ),
    )
    assert result.crop_clamped is True
    assert result.crop_region_px.x == 100
    assert result.crop_region_px.y == 61
    assert result.crop_region_px.width == 334
    assert result.crop_region_px.height == 222


def test_crop_outside_the_capture_is_refused() -> None:
    _, _, observation = form_observation(seed=1)
    with pytest.raises(PreprocessingError, match="at least one pixel"):
        preprocessor().preprocess(
            source_from(observation),
            PreprocessConfig(
                crop_region_px=Region(x=50_000.0, y=50_000.0, width=10.0, height=10.0)
            ),
        )


def test_masking_removes_pixels_before_encoding() -> None:
    _, _, observation = form_observation(seed=1)
    source = source_from(observation)
    mask = Region(x=600.0, y=400.0, width=200.0, height=100.0)
    unmasked = preprocessor().preprocess(
        source,
        PreprocessConfig(target_long_edge=1800, recording_depth=RecordingDepth.INSPECT),
    )
    masked = preprocessor().preprocess(
        source,
        PreprocessConfig(
            target_long_edge=1800,
            mask_regions_px=(mask,),
            recording_depth=RecordingDepth.INSPECT,
        ),
    )
    assert masked.model_input_sha256 != unmasked.model_input_sha256
    with Image.open(io.BytesIO(masked.transient_image_bytes)) as decoded:
        pixel = decoded.convert("RGB").getpixel((700, 450))
    assert pixel == (0, 0, 0)
    assert masked.mask_regions_px == (mask,)


def test_mask_outside_the_capture_is_refused() -> None:
    _, _, observation = form_observation(seed=1)
    with pytest.raises(PreprocessingError, match="mask region"):
        preprocessor().preprocess(
            source_from(observation),
            PreprocessConfig(
                mask_regions_px=(Region(x=10.0, y=10.0, width=50_000.0, height=50_000.0),)
            ),
        )


def test_minimal_depth_prunes_pixels_but_keeps_hashes_and_settings() -> None:
    _, _, observation = form_observation(seed=1)
    result = preprocessor().preprocess(
        source_from(observation),
        PreprocessConfig(target_long_edge=448, recording_depth=RecordingDepth.MINIMAL),
    )
    evidence = result.to_evidence()
    assert isinstance(evidence.retained_image_bytes, AbsentField)
    assert evidence.retained_image_bytes.absent_reason is AbsentReason.PRUNED
    assert evidence.replayable is False
    assert evidence.model_input_sha256 == result.model_input_sha256
    assert evidence.output_width_px == result.output_width_px
    assert evidence.target_long_edge == 448
    assert evidence.preprocess_ms >= 0.0
    assert result.transient_image_bytes, "the transient input still exists for inference"


@pytest.mark.parametrize("depth", [RecordingDepth.INSPECT, RecordingDepth.DEEP])
def test_inspect_and_deep_depths_retain_the_exact_masked_input(
    depth: RecordingDepth,
) -> None:
    _, _, observation = form_observation(seed=1)
    result = preprocessor().preprocess(
        source_from(observation),
        PreprocessConfig(target_long_edge=448, recording_depth=depth),
    )
    evidence = result.to_evidence()
    assert isinstance(evidence.retained_image_bytes, bytes)
    assert evidence.retained_image_bytes == result.transient_image_bytes
    assert evidence.replayable is True
    assert (
        hashlib.sha256(evidence.retained_image_bytes).hexdigest()
        == evidence.model_input_sha256
    )


def test_token_policy_matches_patch_merge_arithmetic() -> None:
    policy = ImageTokenPolicy(patch_size=14, merge_factor=2)
    assert policy.estimate(width_px=14, height_px=14) == 1
    assert policy.estimate(width_px=28, height_px=28) == 1
    assert policy.estimate(width_px=56, height_px=28) == 2
    assert policy.estimate(width_px=448, height_px=299) == 16 * 11
    larger = ImageTokenPolicy(patch_size=14, merge_factor=1)
    assert larger.estimate(width_px=448, height_px=299) > policy.estimate(
        width_px=448, height_px=299
    )


def test_undecodable_capture_is_a_typed_preprocessing_error() -> None:
    _, _, observation = form_observation(seed=1)
    broken = PerceptionSource(
        observation=observation.observation, image_bytes=b"not-an-image"
    )
    with pytest.raises(PreprocessingError, match="decodable"):
        preprocessor().preprocess(broken, PreprocessConfig())


def test_observation_mismatch_is_refused() -> None:
    _, _, first = form_observation(seed=1)
    _, _, second = form_observation(seed=2)
    with pytest.raises(PreprocessingError, match="does not match"):
        preprocessor().preprocess(
            source_from(first),
            PreprocessConfig(),
            observation=second.observation,
        )


def test_upscale_can_be_refused() -> None:
    _, _, observation = form_observation(seed=1)
    result = preprocessor().preprocess(
        source_from(observation),
        PreprocessConfig(target_long_edge=4096, allow_upscale=False),
    )
    assert result.output_width_px == result.source_width_px
    assert result.upscaled is False
    assert isinstance(observation.observation, Observation)
