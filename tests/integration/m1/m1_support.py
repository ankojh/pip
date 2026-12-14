"""Invented M1.4 integration fixtures and typed failure adapters.

Everything here is synthetic: resettable worlds, PNG frames rendered by the M0.2
world, the deterministic CPU reference backend, and private temporary sockets. No
network, macOS API, personal data or desktop input is involved.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from pip_core.catalog import FrameBundle, FrameCapture
from pip_core.models.backends.reference import ReferenceGroundingBackend
from pip_core.models.contracts import AdapterRequest, AdapterResponse
from pip_core.models.errors import InferenceTimeoutError
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    Goal,
    Region,
)
from pip_core.store.depth import RecordingDepth
from pip_eval.generator.specs import TaskInstance
from pip_eval.splits import SplitManager, SplitName
from pip_eval.worlds import SyntheticWorld, WorldObservation

FORM_TEMPLATE = "tmpl-form-a"


def form_task(seed: int = 1) -> TaskInstance:
    """One deterministic development form task."""

    return SplitManager().generate(SplitName.DEV_FAILURE_POOL, FORM_TEMPLATE, seed)


def frame_capture(
    observation: WorldObservation, *, frame_id: str
) -> FrameCapture:
    return FrameCapture(
        frame_id=frame_id,
        media_type="image/png",
        width_px=observation.frame.width_px,
        height_px=observation.frame.height_px,
        sha256=observation.frame.sha256,
        captured_at_monotonic_ms=observation.observation.captured_at_monotonic_ms,
        retained_bytes=observation.png_bytes,
    )


def single_frame_bundle(
    task: TaskInstance,
) -> tuple[WorldObservation, FrameBundle, Goal]:
    """One fresh full-frame observation plus its exact frozen bundle and goal."""

    world = SyntheticWorld(task.spec)
    observation = world.reset(task.seed)
    bundle = FrameBundle(
        bundle_id="bundle-m1-flow",
        observation=observation.observation,
        frames=(frame_capture(observation, frame_id="frame-current"),),
        recording_depth=RecordingDepth.INSPECT,
    )
    return observation, bundle, goal_for(bundle)


def multi_frame_bundle(
    task: TaskInstance,
) -> tuple[FrameBundle, Goal]:
    """A four-frame bundle whose history frames are provably distinct crops."""

    world = SyntheticWorld(task.spec)
    full = world.reset(task.seed)
    size = task.spec.display_size_points
    regions = [
        (0.1, 0.1, 0.6, 0.6),
        (0.2, 0.2, 0.5, 0.5),
        (0.3, 0.3, 0.4, 0.4),
    ]
    history = [
        world.observe(
            crop=Region(
                x=size.width * left,
                y=size.height * top,
                width=size.width * width,
                height=size.height * height,
            )
        )
        for left, top, width, height in regions
    ]
    history_frames = tuple(
        frame_capture(observation, frame_id=f"frame-history-{index}")
        for index, observation in enumerate(reversed(history))
    )
    frames = (*history_frames, frame_capture(full, frame_id="frame-current"))
    bundle = FrameBundle(
        bundle_id="bundle-m1-history",
        observation=full.observation,
        frames=frames,
        recording_depth=RecordingDepth.INSPECT,
    )
    return bundle, goal_for(bundle)


def goal_for(bundle: FrameBundle) -> Goal:
    return Goal(
        goal_id="goal-m1-flow",
        text="Click the button labelled 'Submit'.",
        success_description="The pointer lands inside the Submit control.",
        mode="predict",
        created_at_monotonic_ms=0,
    )


def pruned_bundle() -> FrameBundle:
    """A bundle whose newest frame is explicitly pruned, never substituted."""

    task = form_task()
    _observation, bundle, _goal = single_frame_bundle(task)
    newest = bundle.frames[0]
    pruned = newest.model_copy(
        update={
            "retained_bytes": AbsentField[bytes](
                absent_reason=AbsentReason.PRUNED, type_hint="bytes"
            )
        }
    )
    return FrameBundle(
        bundle_id="bundle-m1-pruned",
        observation=bundle.observation,
        frames=(pruned,),
        recording_depth=RecordingDepth.MINIMAL,
    )


def absent_string() -> AbsentField[str]:
    return AbsentField[str](
        absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class MalformedJSONAdapter(ReferenceGroundingBackend):
    """A reference backend that emits unparseable text (parse-error path)."""

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        response = super().generate(request)
        return response.model_copy(update={"raw_text": "not a typed action"})


class SchemaInvalidAdapter(ReferenceGroundingBackend):
    """A reference backend that emits valid JSON with missing required fields."""

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        response = super().generate(request)
        return response.model_copy(update={"raw_text": '{"action": "click"}'})


class TimeoutAdapter(ReferenceGroundingBackend):
    """A reference backend whose generation exceeds its bounded deadline."""

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        raise InferenceTimeoutError(
            timeout_ms=1,
            elapsed_ms=2.0,
            stage="generate",
            attempts=1,
            adapter_id=self.identity.adapter_id,
        )


def socket_path(directory: Path) -> Path:
    return directory / "engine.sock"


class ManualClock:
    """A deterministic float clock for pipeline-only tests."""

    def __init__(self, step: float = 0.001) -> None:
        self._now = 0.0
        self._step = step

    def __call__(self) -> float:
        self._now += self._step
        return self._now


__all__ = [
    "FORM_TEMPLATE",
    "MalformedJSONAdapter",
    "ManualClock",
    "SchemaInvalidAdapter",
    "TimeoutAdapter",
    "absent_string",
    "form_task",
    "frame_capture",
    "goal_for",
    "multi_frame_bundle",
    "pruned_bundle",
    "sha256_text",
    "single_frame_bundle",
    "socket_path",
]
