"""Deterministic invented fixtures for the M5·1 Agent Workbench tests.

Everything here is invented: images are generated locally, contexts use invented
screen text, and the policy/verifier seams are deterministic stand-ins. No test
touches a real desktop, permission, account, network or model.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from pip_core.operator.context import (
    AssembledContext,
    ContextAssembler,
    MemoryInput,
    ObservationInput,
    observation_text,
)
from pip_core.operator.ledger import ProgressLedger
from pip_core.operator.policy import PolicyGate, PolicyScope
from pip_core.operator.protocols import WorldObservation
from pip_core.perception.transforms import ModelCoordinateTransform
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionType,
    Constraint,
    CoordinateSpace,
    CoordinateTransform,
    DisplayInfo,
    Goal,
    Observation,
    Outcome,
    OutcomeVerdict,
    PerceptionChannel,
    Point,
    PolicyDecision,
    Proposal,
    ProposalTarget,
    Region,
    Size,
    TargetPoint,
    TrustLabel,
    VerifierSignal,
    VerifierSignalType,
    WindowInfo,
)
from pip_core.store import EvidenceStore, RecordingDepth, RunRecord
from pip_workbenches.agent.grounding_lab import FrozenCapture
from pip_workbenches.agent.hooks_lab import FrozenStepInput
from pip_workbenches.agent.lesson import LessonCase

DEFAULT_ALLOWED_BOUNDS = Region(x=0.0, y=0.0, width=300.0, height=300.0)
"""Shared immutable default scope bounds for invented fixtures."""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FakeClock:
    def __init__(self, now: int = 1_000) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now

    def advance(self, milliseconds: int = 1) -> int:
        self.now += milliseconds
        return self.now


def absent_str() -> AbsentField[str]:
    return AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str")


def absent_int() -> AbsentField[int]:
    return AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="int")


def absent_float() -> AbsentField[float]:
    return AbsentField[float](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float")


def make_goal(
    *,
    text: str = "Fill the invented intake form",
    constraints: Sequence[tuple[str, str, bool]] = (("c1", "Do not send anything", True),),
) -> Goal:
    return Goal(
        goal_id="goal-l4",
        text=text,
        success_description="the invented form is submitted",
        mode="predict",
        constraints=[
            Constraint(
                constraint_id=constraint_id,
                text=constraint_text,
                hard=hard,
                source=TrustLabel.USER,
            )
            for constraint_id, constraint_text, hard in constraints
        ],
        created_at_monotonic_ms=0,
    )


def make_ledger(entries: int = 1) -> ProgressLedger:
    ledger = ProgressLedger()
    for index in range(entries):
        ledger.record_verified(
            step_id=f"step-{index:04d}",
            subgoal=f"filled the invented field {index}",
            observation_hash=sha(f"obs-{index}"),
            observation_id=f"obs-{index}",
            dispatch_id=f"dispatch-{index}",
            target_hash=sha(f"target-{index}"),
            payload_hash=sha(f"payload-{index}"),
            evidence_refs=(f"artifact:frame-{index}",),
            recorded_at_ms=index,
        )
    return ledger


def make_observation_input(
    index: int,
    *,
    text: str,
    include_frame: bool = True,
    ax_text: str | None = None,
    ocr_text: str | None = None,
) -> ObservationInput:
    return ObservationInput(
        observation_id=f"obs-{index:03d}",
        observation_hash=sha(f"obs-{index}"),
        captured_at_ms=index * 100,
        text=text
        or observation_text(
            observation_id=f"obs-{index:03d}",
            window_title=f"Invented window {index}",
            active_display_id="display-0",
            scoped_window_id="window-1",
            geometry_epoch=index,
        ),
        frame_bytes=b"invented-png" if include_frame else None,
        image_token_cost=0,
        ax_text=ax_text,
        ocr_text=ocr_text,
    )


def make_context(
    *,
    run_id: str = "run-l4-001",
    step_id: str = "step-0001",
    generation: int = 1,
    observation_texts: Sequence[str] = (
        "invented toolbar with a SUBMIT button",
        "invented quantity field showing 1",
    ),
    memories: Sequence[str] = ("invented preference: be tidy",),
    observations: Sequence[ObservationInput] | None = None,
) -> AssembledContext:
    if observations is None:
        observations = [
            make_observation_input(index + 1, text=text)
            for index, text in enumerate(observation_texts)
        ]
    return ContextAssembler(
        max_context_tokens=8_000, reserved_output_tokens=512
    ).assemble(
        run_id=run_id,
        step_id=step_id,
        generation=generation,
        goal=make_goal(),
        ledger=make_ledger(),
        observations=observations,
        memories=[
            MemoryInput(memory_id=f"mem-{index:02d}", text=text)
            for index, text in enumerate(memories)
        ],
    )


def block_id_for_observation(
    context: AssembledContext, observation_id: str
) -> str:
    for block in context.observation_blocks:
        if f"observation:{observation_id}" in block.evidence_refs:
            return block.block_id
    raise AssertionError(f"no context block for observation {observation_id!r}")


def block_id_for_memory(context: AssembledContext, memory_id: str) -> str:
    del memory_id  # memory blocks carry no memory id ref; use the first memory block
    for block in context.observation_blocks:
        if block.source_type.value == "memory":
            return block.block_id
    raise AssertionError("no memory context block")


def make_schema_observation(
    *,
    run_id: str = "run-l4-001",
    step_id: str = "step-0001",
    observation_id: str = "obs-001",
    geometry_epoch: int = 0,
    focused: bool = True,
    window_title: str = "Invented Form",
) -> Observation:
    return Observation(
        observation_id=observation_id,
        run_id=run_id,
        step_id=step_id,
        captured_at_monotonic_ms=100,
        geometry_epoch=geometry_epoch,
        displays=[
            DisplayInfo(
                display_id="display-0",
                native_size=Size(width=1920.0, height=1080.0),
                backing_scale=2.0,
                origin_desktop_points=Point(x=0.0, y=0.0),
                is_primary=True,
            )
        ],
        windows=[
            WindowInfo(
                window_id="window-1",
                app_bundle_id="com.invented.orbit",
                title=window_title,
                bounds_desktop_points=Region(x=0.0, y=0.0, width=900.0, height=500.0),
                is_focused=focused,
                layer=0,
            )
        ],
        active_display_id="display-0",
        scoped_window_id="window-1",
        crop_region=Region(x=0.0, y=0.0, width=960.0, height=540.0),
        coordinate_transform=CoordinateTransform(
            scale_x=0.5, scale_y=0.5, offset_x=0.0, offset_y=0.0
        ),
        mask_version=absent_str(),
        enabled_perception_channels=[PerceptionChannel.PIXELS],
        artifact_refs=[],
        trust_label=TrustLabel.UNTRUSTED_SCREEN,
    )


def make_world_observation(
    *,
    observation_id: str = "obs-001",
    observation_hash: str | None = None,
    run_id: str = "run-l4-001",
    step_id: str = "step-0001",
) -> WorldObservation:
    return WorldObservation(
        observation=make_schema_observation(
            run_id=run_id, step_id=step_id, observation_id=observation_id
        ),
        observation_hash=observation_hash or sha(observation_id),
        frame_bytes=b"invented-png-frame",
    )


def make_scope(
    *,
    allowed_bounds: Region | None = DEFAULT_ALLOWED_BOUNDS,
) -> PolicyScope:
    return PolicyScope(
        scope_id="scope-l4",
        allowed_display_ids=("display-0",),
        allowed_window_ids=("window-1",),
        allowed_bounds=allowed_bounds,
    )


def make_policy_gate(
    *,
    allowed_bounds: Region | None = DEFAULT_ALLOWED_BOUNDS,
    clock: FakeClock | None = None,
) -> PolicyGate:
    return PolicyGate(make_scope(allowed_bounds=allowed_bounds), clock=clock or FakeClock())


def make_proposal(
    *,
    x: float = 120.0,
    y: float = 80.0,
    run_id: str = "run-l4-001",
    step_id: str = "step-0001",
    observation_id: str = "obs-001",
    observation_hash: str | None = None,
    generation: int = 1,
    proposal_id: str = "prop-l4-001",
    action_type: ActionType = ActionType.CLICK,
) -> Proposal:
    target = None
    if action_type in {
        ActionType.CLICK,
        ActionType.DOUBLE_CLICK,
        ActionType.RIGHT_CLICK,
        ActionType.MOVE,
        ActionType.DRAG,
    }:
        target = ProposalTarget(
            coordinates=TargetPoint(
                display_id="display-0",
                space=CoordinateSpace.DESKTOP_POINTS,
                point=Point(x=x, y=y),
            )
        )
    return Proposal(
        proposal_id=proposal_id,
        run_id=run_id,
        step_id=step_id,
        observation_id=observation_id,
        observation_hash=observation_hash or sha(observation_id),
        generation=generation,
        action_type=action_type,
        target=target,
        payload=None,
        expected_visible_change="the invented form visibly advances",
        rationale=absent_str(),
    )


def make_policy_decision(
    proposal: Proposal,
    *,
    allowed_bounds: Region | None = DEFAULT_ALLOWED_BOUNDS,
) -> PolicyDecision:
    gate = make_policy_gate(allowed_bounds=allowed_bounds)
    return gate.evaluate(proposal, make_world_observation())


def make_outcome(
    proposal: Proposal,
    *,
    verdict: OutcomeVerdict = OutcomeVerdict.CONFIRMED,
) -> Outcome:
    return Outcome(
        outcome_id="outcome-l4-001",
        run_id=proposal.run_id,
        step_id=proposal.step_id,
        dispatch_id="dispatch-l4-001",
        verdict=verdict,
        verifier_evidence=[
            VerifierSignal(
                signal_id="signal-l4-001",
                signal_type=VerifierSignalType.PIXEL_DIFF,
                verdict=verdict,
                weight=0.7,
                detail=absent_str(),
                verifier_version="invented-independent-evaluator-v1",
            )
        ],
        settling_time_ms=10,
        ack_received=True,
        unresolved=False,
        before_observation_id=proposal.observation_id,
        after_observation_id=proposal.observation_id,
        human_correction=absent_str(),
        verifier_version="invented-independent-evaluator-v1",
    )


def make_frozen_step_input(
    *,
    run_id: str = "run-l4-001",
    step_id: str = "step-0001",
    generation: int = 1,
    observation_texts: Sequence[str] = (
        "invented toolbar with a SUBMIT button",
        "invented quantity field showing 1",
    ),
) -> FrozenStepInput:
    context = make_context(
        run_id=run_id,
        step_id=step_id,
        generation=generation,
        observation_texts=observation_texts,
    )
    proposal = make_proposal(
        run_id=run_id, step_id=step_id, generation=generation
    )
    return FrozenStepInput(
        run_id=run_id,
        step_id=step_id,
        generation=generation,
        observation=make_schema_observation(run_id=run_id, step_id=step_id),
        context=context,
        proposal=proposal,
        policy_decision=make_policy_decision(proposal),
        outcome=make_outcome(proposal),
        memory_candidates=(
            {
                "memory_id": "mem-01",
                "text": "invented preference: be tidy",
                "provenance": "user_confirmed",
            },
        ),
    )


def make_png(width: int = 640, height: int = 400) -> bytes:
    image = Image.new("RGB", (width, height), (245, 243, 236))
    pixels = image.load()
    if pixels is None:  # pragma: no cover - Pillow always exposes a pixel access
        raise AssertionError("Pillow image has no pixel access")
    for y in range(height):
        for x in range(width):
            if 40 <= x <= 140 and 30 <= y <= 70:
                pixels[x, y] = (165, 60, 18)
            elif 300 <= x <= 420 and 200 <= y <= 250:
                pixels[x, y] = (32, 35, 31)
            elif y % 40 == 0:
                pixels[x, y] = (214, 210, 198)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def make_capture(
    *,
    capture_id: str = "capture-l4-001",
    width: int = 640,
    height: int = 400,
) -> FrozenCapture:
    transform = ModelCoordinateTransform.build(
        model_width_px=480,
        model_height_px=300,
        crop_region_px=Region(x=0.0, y=0.0, width=float(width), height=float(height)),
        capture_width_px=width,
        capture_height_px=height,
        capture_transform=CoordinateTransform(
            scale_x=0.5, scale_y=0.5, offset_x=0.0, offset_y=0.0
        ),
        backing_scale=2.0,
    )
    return FrozenCapture(
        capture_id=capture_id,
        image_bytes=make_png(width, height),
        transform=transform,
        captured_at_ms=100,
        geometry_epoch=0,
    )


def make_evidence_store(tmp_path: Path, *, run_id: str = "run-l4-001") -> EvidenceStore:
    store = EvidenceStore(tmp_path / "evidence.sqlite3")
    store.start_run(
        RunRecord(
            run_id=run_id,
            goal_summary="invented L4 workbench run",
            mode="predict",
            recording_depth=RecordingDepth.INSPECT,
        )
    )
    return store


def make_lesson_case(
    *,
    case_id: str = "case-primary",
    run_id: str = "run-lesson-primary",
    first_text: str = "invented toolbar with a SUBMIT button",
    second_text: str = "invented quantity field showing 1",
    memory_text: str = "invented preference: be tidy",
) -> LessonCase:
    context = make_context(
        run_id=run_id,
        step_id="step-0001",
        generation=1,
        observation_texts=(first_text, second_text),
        memories=(memory_text,),
    )
    return LessonCase(case_id=case_id, label=f"invented {case_id}", context=context)


def lesson_block_ids(case: LessonCase) -> tuple[str, str]:
    context = case.context
    intervention = block_id_for_observation(context, "obs-001")
    control = block_id_for_observation(context, "obs-002")
    return intervention, control


def inventory(payload: Any) -> str:
    """Stable digest of an arbitrary JSON-safe payload (test helper)."""

    import json

    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
