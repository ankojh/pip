"""Deterministic invented fixtures for the M1·3 customization suite.

Everything here is synthetic: PIL-drawn frames, an invented Retina display and the
M1·2 reference CPU backend. No network, no downloaded weights, no macOS API, no
desktop input.
"""

from __future__ import annotations

import io
from collections.abc import Sequence

from PIL import Image, ImageDraw

from pip_core.catalog import FrameBundle, FrameCapture
from pip_core.models.backends.reference import (
    ReferenceBackendConfig,
    ReferenceBehaviour,
    ReferenceClaims,
    ReferenceGroundingBackend,
)
from pip_core.models.capabilities import CapabilityProbeReport, probe_adapter_capabilities
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    Constraint,
    CoordinateTransform,
    DisplayInfo,
    Goal,
    Observation,
    PerceptionChannel,
    Point,
    Region,
    Size,
    TrustLabel,
    WindowInfo,
)
from pip_core.store.depth import RecordingDepth

FRAME_WIDTH_PX = 1600
FRAME_HEIGHT_PX = 1000
BACKING_SCALE = 2.0
ACCENT_RGB = (37, 99, 235)


def png_frame(
    *,
    accent_left: int = 620,
    accent_top: int = 420,
    width_px: int = FRAME_WIDTH_PX,
    height_px: int = FRAME_HEIGHT_PX,
    accent_width: int = 240,
    accent_height: int = 120,
) -> bytes:
    """A deterministic synthetic desktop frame with one blue accent control."""

    image = Image.new("RGB", (width_px, height_px), (248, 248, 246))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width_px - 1, 48), fill=(226, 226, 222))
    draw.rectangle(
        (
            accent_left,
            accent_top,
            accent_left + accent_width,
            accent_top + accent_height,
        ),
        fill=ACCENT_RGB,
    )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def make_observation(
    *,
    observation_id: str = "obs_m1_frame",
    run_id: str = "run_m1_3",
    step_id: str = "step_m1_3",
    captured_at_monotonic_ms: int = 0,
    width_px: int = FRAME_WIDTH_PX,
    height_px: int = FRAME_HEIGHT_PX,
    backing_scale: float = BACKING_SCALE,
) -> Observation:
    """A coherent single-display Retina observation for a synthetic frame."""

    return Observation(
        observation_id=observation_id,
        run_id=run_id,
        step_id=step_id,
        captured_at_monotonic_ms=captured_at_monotonic_ms,
        geometry_epoch=0,
        displays=[
            DisplayInfo(
                display_id="display_main",
                native_size=Size(width=width_px, height=height_px),
                backing_scale=backing_scale,
                origin_desktop_points=Point(x=0.0, y=0.0),
                is_primary=True,
            )
        ],
        windows=[
            WindowInfo(
                window_id="window_main",
                app_bundle_id=AbsentField[str](
                    absent_reason=AbsentReason.NOT_EXPOSED, type_hint="str"
                ),
                title="Synthetic form",
                bounds_desktop_points=Region(
                    x=0.0, y=0.0, width=float(width_px) / backing_scale,
                    height=float(height_px) / backing_scale,
                ),
                is_focused=True,
                layer=0,
            )
        ],
        active_display_id="display_main",
        scoped_window_id="window_main",
        mask_version=AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
        ),
        crop_region=Region(x=0.0, y=0.0, width=float(width_px), height=float(height_px)),
        coordinate_transform=CoordinateTransform(
            scale_x=1.0 / backing_scale,
            scale_y=1.0 / backing_scale,
            offset_x=0.0,
            offset_y=0.0,
        ),
        enabled_perception_channels=[PerceptionChannel.PIXELS],
    )


def frame_capture(
    *,
    frame_id: str,
    image_bytes: bytes,
    captured_at_monotonic_ms: int = 0,
    media_type: str = "image/png",
) -> FrameCapture:
    """One retained frozen frame with its exact hash."""

    import hashlib

    with Image.open(io.BytesIO(image_bytes)) as decoded:
        width_px, height_px = decoded.size
    return FrameCapture(
        frame_id=frame_id,
        media_type=media_type,  # type: ignore[arg-type]
        width_px=width_px,
        height_px=height_px,
        sha256=hashlib.sha256(image_bytes).hexdigest(),
        captured_at_monotonic_ms=captured_at_monotonic_ms,
        retained_bytes=image_bytes,
    )


def make_frame_bundle(
    frame_count: int = 1,
    *,
    pruned_frame_ids: Sequence[str] = (),
    recording_depth: RecordingDepth = RecordingDepth.MINIMAL,
    bundle_id: str = "bundle_m1_3",
) -> FrameBundle:
    """A multi-frame bundle whose accent control drifts one step per frame.

    The newest frame is always at ``accent_left=620`` so the grounded desktop point
    is stable across configurations; older frames differ so their image hashes and
    contents are provably distinct.
    """

    from pip_core.schemas import AbsentField, AbsentReason

    frames: list[FrameCapture] = []
    for index in range(frame_count):
        frame_id = f"frame_{index:02d}"
        is_newest = index == frame_count - 1
        left = 620 if is_newest else 260 + 90 * index
        image = png_frame(accent_left=left)
        capture = frame_capture(
            frame_id=frame_id,
            image_bytes=image,
            captured_at_monotonic_ms=index * 100,
        )
        if frame_id in pruned_frame_ids:
            capture = FrameCapture(
                frame_id=frame_id,
                media_type="image/png",
                width_px=capture.width_px,
                height_px=capture.height_px,
                sha256=capture.sha256,
                captured_at_monotonic_ms=capture.captured_at_monotonic_ms,
                retained_bytes=AbsentField[bytes](
                    absent_reason=AbsentReason.PRUNED, type_hint="bytes"
                ),
            )
        frames.append(capture)
    return FrameBundle(
        bundle_id=bundle_id,
        observation=make_observation(),
        frames=tuple(frames),
        recording_depth=recording_depth,
    )


def missing_artifact_bundle() -> FrameBundle:
    """A bundle whose newest frame is retained but an older one is gone."""

    from pip_core.schemas import AbsentField, AbsentReason

    bundle = make_frame_bundle(frame_count=2)
    oldest = bundle.frames[0]
    replaced = FrameCapture(
        frame_id=oldest.frame_id,
        media_type="image/png",
        width_px=oldest.width_px,
        height_px=oldest.height_px,
        sha256=oldest.sha256,
        captured_at_monotonic_ms=oldest.captured_at_monotonic_ms,
        retained_bytes=AbsentField[bytes](
            absent_reason=AbsentReason.MISSING_ARTIFACT, type_hint="bytes"
        ),
    )
    return FrameBundle(
        bundle_id=bundle.bundle_id,
        observation=bundle.observation,
        frames=(replaced, bundle.frames[1]),
        recording_depth=bundle.recording_depth,
    )


def goal_for(
    text: str = "Click the blue Submit control.",
    *,
    goal_id: str = "goal_m1_3",
) -> Goal:
    """A pinned predict-mode goal for the synthetic frame."""

    return Goal(
        goal_id=goal_id,
        text=text,
        success_description="the form reports success",
        mode="predict",
        created_at_monotonic_ms=0,
        constraints=[
            Constraint(
                constraint_id="c_1",
                text="Never act outside the visible scope.",
                hard=True,
                source=TrustLabel.USER,
            )
        ],
    )


def _probe(config: ReferenceBackendConfig) -> CapabilityProbeReport:
    adapter = ReferenceGroundingBackend(config)
    return probe_adapter_capabilities(adapter)


def supported_report() -> CapabilityProbeReport:
    """Probe of the default reference backend (all claimed operations proven)."""

    return _probe(ReferenceBackendConfig())


def limited_report(limit_px: int = 1024) -> CapabilityProbeReport:
    """Probe of a backend whose vision limit is ``limit_px``."""

    return _probe(ReferenceBackendConfig(vision_max_long_edge=limit_px))


def no_thinking_report() -> CapabilityProbeReport:
    """Probe of a backend without an exposed thinking channel."""

    return _probe(
        ReferenceBackendConfig(
            claims=ReferenceClaims(exposed_thinking_tokens=False),
            behaviour=ReferenceBehaviour(emit_thinking=False),
        )
    )


def no_sampling_report() -> CapabilityProbeReport:
    """Probe of a backend with neither deterministic repeat nor logprobs."""

    return _probe(
        ReferenceBackendConfig(
            claims=ReferenceClaims(
                deterministic_repeat=False, exposed_logprobs=False
            )
        )
    )


__all__ = [
    "ACCENT_RGB",
    "BACKING_SCALE",
    "FRAME_HEIGHT_PX",
    "FRAME_WIDTH_PX",
    "frame_capture",
    "goal_for",
    "limited_report",
    "make_frame_bundle",
    "make_observation",
    "missing_artifact_bundle",
    "no_sampling_report",
    "no_thinking_report",
    "png_frame",
    "supported_report",
]
