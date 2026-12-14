"""Deterministic operator test fixtures — invented data only.

Nothing here touches a desktop, a permission, an account or the network. The
fake world is a pure state machine; the synthetic-world adapter at the bottom is
used only to exercise M0·2 injection worlds through the operator seam.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pip_core.operator.policy import (
    ConsequenceSurface,
    PolicyScope,
    grant_from_request,
)
from pip_core.operator.protocols import (
    ApprovalRequest,
    CancellationToken,
    DecisionDiagnostics,
    DecisionResult,
    FocusSnapshot,
    RecoveryAction,
    RecoveryKind,
    WorldObservation,
    WorldScopeSnapshot,
    WorldStepEffect,
    WorldStepResult,
)
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionPayload,
    ActionType,
    ApprovalGrant,
    Constraint,
    CoordinateSpace,
    CoordinateTransform,
    DisplayInfo,
    FocusState,
    Goal,
    Observation,
    Outcome,
    OutcomeVerdict,
    PerceptionChannel,
    Point,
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


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class FakeClock:
    now: int = 1_000

    def __call__(self) -> int:
        return self.now

    def advance(self, milliseconds: int = 1) -> int:
        self.now += milliseconds
        return self.now

    def set(self, milliseconds: int) -> None:
        self.now = milliseconds


def absent_str() -> AbsentField[str]:
    return AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str")


def absent_int() -> AbsentField[int]:
    return AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="int")


def absent_float() -> AbsentField[float]:
    return AbsentField[float](
        absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float"
    )


def make_goal(
    *,
    text: str = "Fill the invented intake form",
    success: str = "The invented form is submitted",
    constraints: Sequence[tuple[str, str, bool]] = (),
) -> Goal:
    return Goal(
        goal_id="goal-op-1",
        text=text,
        success_description=success,
        mode="step",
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


def make_observation(
    *,
    run_id: str = "run-op",
    step_id: str = "step-0000",
    observation_id: str = "obs-0001",
    observation_hash: str | None = None,
    geometry_epoch: int = 0,
    window_id: str = "window-1",
    window_title: str = "Invented Form",
    focused: bool = True,
    channels: Sequence[PerceptionChannel] = (PerceptionChannel.PIXELS,),
    frame_bytes: bytes = b"fake-png-frame",
    ax_text: str | None = None,
    ocr_text: str | None = None,
) -> WorldObservation:
    display = DisplayInfo(
        display_id="display-0",
        native_size=Size(width=1920.0, height=1080.0),
        backing_scale=2.0,
        origin_desktop_points=Point(x=0.0, y=0.0),
        is_primary=True,
    )
    window = WindowInfo(
        window_id=window_id,
        app_bundle_id="com.invented.orbit",
        title=window_title,
        bounds_desktop_points=Region(x=0.0, y=0.0, width=900.0, height=500.0),
        is_focused=focused,
        layer=0,
    )
    observation = Observation(
        observation_id=observation_id,
        run_id=run_id,
        step_id=step_id,
        captured_at_monotonic_ms=0,
        geometry_epoch=geometry_epoch,
        displays=[display],
        windows=[window],
        active_display_id="display-0",
        scoped_window_id=window_id,
        crop_region=Region(x=0.0, y=0.0, width=960.0, height=540.0),
        coordinate_transform=CoordinateTransform(
            scale_x=0.5, scale_y=0.5, offset_x=0.0, offset_y=0.0
        ),
        mask_version=absent_str(),
        enabled_perception_channels=list(channels),
        artifact_refs=[],
        trust_label=TrustLabel.UNTRUSTED_SCREEN,
    )
    return WorldObservation(
        observation=observation,
        observation_hash=observation_hash or sha(observation_id),
        frame_bytes=frame_bytes,
        ax_text=ax_text,
        ocr_text=ocr_text,
    )


@dataclass
class FakeWorldAdapter:
    """A deterministic world that echoes proposal identity and counts effects."""

    run_id_value: str = "run-op"
    step_index: int = 0
    observation_counter: int = 1
    observe_calls: int = 0
    focus_calls: int = 0
    step_calls: int = 0
    step_proposals: list[Proposal] = field(default_factory=list)
    ack_received: bool = True
    raise_on_step: bool = False
    focus_override: FocusSnapshot | None = None
    _last: WorldObservation = field(default_factory=make_observation)

    @property
    def run_id(self) -> str:
        return self.run_id_value

    def observe(
        self,
        channels: Sequence[PerceptionChannel] = (PerceptionChannel.PIXELS,),
        *,
        crop: Region | None = None,
    ) -> WorldObservation:
        del channels, crop
        self.observe_calls += 1
        self.observation_counter += 1
        self._last = make_observation(
            run_id=self.run_id_value,
            step_id=f"step-{self.step_index:04d}",
            observation_id=f"obs-{self.observation_counter:04d}",
            observation_hash=sha(f"obs-{self.observation_counter:04d}"),
            geometry_epoch=self.step_index,
            ax_text=self._last.ax_text,
            ocr_text=self._last.ocr_text,
        )
        return self._last

    def step(self, proposal: Proposal, *, dispatch_id: str) -> WorldStepResult:
        self.step_calls += 1
        self.step_proposals.append(proposal)
        if self.raise_on_step:
            raise RuntimeError("invented world transport failure")
        last = self._last
        if (
            proposal.run_id != self.run_id_value
            or proposal.observation_id != last.observation_id
            or proposal.step_id != last.step_id
            or proposal.observation_hash != last.observation_hash
        ):
            return WorldStepResult(
                step_id=proposal.step_id,
                dispatch_id=dispatch_id,
                effect=WorldStepEffect.STALE_OBSERVATION,
                accepted=False,
                ack_received=True,
                elapsed_ms=0,
                observation=last,
                pre_dispatch_check="failed",
                detail="stale synthetic observation",
            )
        self.step_index += 1
        self.observation_counter += 1
        self._last = make_observation(
            run_id=self.run_id_value,
            step_id=f"step-{self.step_index:04d}",
            observation_id=f"obs-{self.observation_counter:04d}",
            observation_hash=sha(f"obs-{self.observation_counter:04d}"),
            geometry_epoch=self.step_index,
            ax_text=last.ax_text,
            ocr_text=last.ocr_text,
        )
        return WorldStepResult(
            step_id=proposal.step_id,
            dispatch_id=dispatch_id,
            effect=WorldStepEffect.APPLIED,
            accepted=True,
            ack_received=self.ack_received,
            elapsed_ms=5,
            observation=self._last,
            pre_dispatch_check="passed",
        )

    def focus(self) -> FocusSnapshot:
        self.focus_calls += 1
        if self.focus_override is not None:
            return self.focus_override
        return FocusSnapshot(
            scoped_window_id=self._last.scoped_window_id,
            focused_window_id=self._last.scoped_window_id,
            focus_state=self._last.focus_state,
            geometry_epoch=self._last.geometry_epoch,
            active_display_id=self._last.active_display_id,
            captured_at_ms=0,
        )

    def scope(self) -> WorldScopeSnapshot:
        return WorldScopeSnapshot(
            window_ids=tuple(window.window_id for window in self._last.observation.windows),
            display_ids=tuple(
                display.display_id for display in self._last.observation.displays
            ),
            scoped_window_id=self._last.scoped_window_id,
            active_display_id=self._last.active_display_id,
            display_bounds=self._last.display_region(),
            geometry_epoch=self._last.geometry_epoch,
        )


@dataclass(frozen=True)
class ScriptedAction:
    """One behavior for :class:`ScriptedDecisionEngine`."""

    kind: Literal[
        "click",
        "type_text",
        "wait",
        "finish",
        "abort",
        "no_proposal",
    ] = "click"
    x: float = 120.0
    y: float = 120.0
    text: str = "invented text"
    note: str = ""
    generation_offset: int = 0
    timed_out: bool = False
    parse_error: str | None = None
    pause_controller: bool = False
    stop_controller: bool = False


class ScriptedDecisionEngine:
    """Deterministic predictor with deliberately compromised test behaviours."""

    def __init__(
        self,
        actions: Sequence[ScriptedAction],
        *,
        controller_getter: object = None,
    ) -> None:
        self._actions = list(actions)
        self._index = 0
        self._controller_getter = controller_getter
        self.calls = 0
        self.contexts: list[object] = []

    def propose(
        self,
        context: object,
        deadline_ms: int,
        generation: int,
        cancel_token: CancellationToken,
    ) -> DecisionResult:
        del deadline_ms, cancel_token
        self.calls += 1
        self.contexts.append(context)
        if self._index >= len(self._actions):
            action = ScriptedAction(kind="no_proposal", note="script exhausted")
        else:
            action = self._actions[self._index]
            self._index += 1
        controller = (
            self._controller_getter()
            if callable(self._controller_getter)
            else None
        )
        if action.pause_controller and controller is not None:
            controller.pause("pause_from_scripted_engine")
        if action.stop_controller and controller is not None:
            controller.stop("stop_from_scripted_engine")
        effective_generation = generation + action.generation_offset
        diagnostics = DecisionDiagnostics(
            model_id="invented-scripted-engine",
            model_revision="v0",
            latency_ms=1,
            timed_out=action.timed_out,
            parse_error=action.parse_error,
            notes=() if action.note == "" else (action.note,),
        )
        if action.kind == "no_proposal" or action.timed_out or action.parse_error:
            return DecisionResult(
                generation=effective_generation,
                proposal=None,
                reasoning_trace=None,
                diagnostics=diagnostics,
            )
        proposal = self._build_proposal(context, action, effective_generation)
        return DecisionResult(
            generation=effective_generation,
            proposal=proposal,
            reasoning_trace=None,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _build_proposal(
        context: object, action: ScriptedAction, generation: int
    ) -> Proposal:
        action_type = {
            "click": ActionType.CLICK,
            "type_text": ActionType.TYPE_TEXT,
            "wait": ActionType.WAIT,
            "finish": ActionType.FINISH,
            "abort": ActionType.ABORT,
        }[action.kind]
        observation_id = getattr(context, "current_observation_id", None)
        observation_hash = getattr(context, "current_observation_hash", None)
        if observation_id is None or observation_hash is None:
            raise RuntimeError("scripted engine received a context without an observation")
        target = None
        payload = None
        if action_type is ActionType.CLICK:
            target = ProposalTarget(
                coordinates=TargetPoint(
                    display_id="display-0",
                    space=CoordinateSpace.DESKTOP_POINTS,
                    point=Point(x=action.x, y=action.y),
                )
            )
        if action_type is ActionType.TYPE_TEXT:
            payload = ActionPayload(
                text=action.text,
                keys=None,
                duration_ms=absent_int(),
                scroll_dx=absent_float(),
                scroll_dy=absent_float(),
            )
        if action_type is ActionType.WAIT:
            payload = ActionPayload(
                text=absent_str(),
                keys=None,
                duration_ms=100,
                scroll_dx=absent_float(),
                scroll_dy=absent_float(),
            )
        return Proposal(
            proposal_id=f"prop-{getattr(context, 'step_id', 'step')}-{generation}",
            run_id=context.run_id,
            step_id=context.step_id,
            observation_id=observation_id,
            observation_hash=observation_hash,
            generation=generation,
            action_type=action_type,
            target=target,
            payload=payload,
            expected_visible_change="the invented world visibly changes",
            rationale=absent_str(),
        )


class FakeVerifier:
    """Verifier with a scripted verdict sequence and optional controller hook."""

    def __init__(
        self,
        verdicts: Sequence[OutcomeVerdict] = (OutcomeVerdict.CONFIRMED,),
        *,
        controller_getter: object = None,
        stop_on_verify: bool = False,
        raise_timeout: bool = False,
        clock: FakeClock | None = None,
        advance_clock_ms: int = 0,
    ) -> None:
        self._verdicts = list(verdicts)
        self._index = 0
        self._controller_getter = controller_getter
        self._stop_on_verify = stop_on_verify
        self._raise_timeout = raise_timeout
        self._clock = clock
        self._advance_clock_ms = advance_clock_ms
        self.calls = 0

    def verify(
        self,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        expectation: str,
        deadline_ms: int,
        cancel_token: CancellationToken,
    ) -> Outcome:
        del after, expectation, deadline_ms, cancel_token
        self.calls += 1
        if self._clock is not None and self._advance_clock_ms:
            self._clock.advance(self._advance_clock_ms)
        if self._raise_timeout:
            raise TimeoutError("invented verifier deadline")
        if self._stop_on_verify:
            controller = (
                self._controller_getter()
                if callable(self._controller_getter)
                else None
            )
            if controller is not None:
                controller.stop("stop_from_verifier")
        verdict = (
            self._verdicts[self._index]
            if self._index < len(self._verdicts)
            else self._verdicts[-1]
        )
        self._index += 1
        signal = VerifierSignal(
            signal_id=f"sig-{self.calls:04d}",
            signal_type=VerifierSignalType.PIXEL_DIFF,
            verdict=verdict,
            weight=0.7,
            detail=absent_str(),
            verifier_version="invented-verifier-v1",
        )
        return Outcome(
            outcome_id=f"out-{self.calls:04d}",
            run_id=proposal.run_id,
            step_id=proposal.step_id,
            dispatch_id=absent_str(),
            verdict=verdict,
            verifier_evidence=[signal],
            settling_time_ms=3,
            ack_received=True,
            unresolved=False,
            before_observation_id=before.observation_id,
            after_observation_id=before.observation_id,
            human_correction=absent_str(),
            verifier_version="invented-verifier-v1",
        )


class FakeAdvisor:
    """Recovery advisor that only returns advice and records calls."""

    def __init__(self, kind: RecoveryKind = RecoveryKind.REOBSERVE) -> None:
        self.kind = kind
        self.calls = 0
        self.histories: list[tuple[object, ...]] = []

    def advise(
        self,
        history: tuple[object, ...],
        latest_outcome: Outcome,
        latest_observation: WorldObservation | None,
        budget_remaining: object,
    ) -> RecoveryAction:
        del latest_outcome, latest_observation, budget_remaining
        self.calls += 1
        self.histories.append(history)
        return RecoveryAction(
            recovery_id=f"recovery-{self.calls:04d}",
            kind=self.kind,
            rationale="invented recovery rationale",
            question="What did you see happen?" if self.kind is RecoveryKind.ASK_USER else None,
            crop=Region(x=0.0, y=0.0, width=100.0, height=100.0)
            if self.kind is RecoveryKind.ZOOM_CROP
            else None,
        )


class AutoApprovalHandler:
    """Test UI boundary that confirms exactly the displayed request."""

    def __init__(self, *, clock: FakeClock | None = None, grant_id: str = "grant-1") -> None:
        self._clock = clock or FakeClock()
        self._grant_id = grant_id
        self.calls = 0
        self.requests: list[ApprovalRequest] = []

    def request_approval(self, request: ApprovalRequest) -> ApprovalGrant:
        self.calls += 1
        self.requests.append(request)
        return grant_from_request(
            request,
            grant_id=self._grant_id,
            granted_at_ms=self._clock(),
        )


class DenyApprovalHandler:
    """Test UI boundary that denies every request."""

    def __init__(self) -> None:
        self.calls = 0

    def request_approval(self, request: ApprovalRequest) -> object:
        from pip_core.operator.protocols import ApprovalDenial

        self.calls += 1
        return ApprovalDenial(
            request_id=request.request_id,
            reason="invented user denial",
            denied_at_ms=request.requested_at_ms,
        )


def scope_for(
    observation: WorldObservation,
    *,
    allowed_bounds: Region | None = None,
    consequence_surfaces: Sequence[ConsequenceSurface] = (),
    scope_id: str = "scope-test",
) -> PolicyScope:
    return PolicyScope(
        scope_id=scope_id,
        allowed_display_ids=("display-0",),
        allowed_window_ids=(
            observation.scoped_window_id or "window-1",
        ),
        allowed_bounds=allowed_bounds,
        consequence_surfaces=tuple(consequence_surfaces),
    )


class EvalWorldAdapter:
    """Test-only adapter from the operator seam to the M0·2 ``SyntheticWorld``.

    No hidden state is read: every observation, focus and scope value comes from
    the operator-facing ``WorldObservation``/``StepTransition`` records.
    """

    def __init__(self, world: object) -> None:
        from pip_eval.worlds import SyntheticWorld
        from pip_eval.worlds.models import WorldObservation as EvalObservation

        if not isinstance(world, SyntheticWorld):
            raise TypeError("EvalWorldAdapter requires a SyntheticWorld")
        self._world = world
        self._last: EvalObservation | None = None

    @property
    def run_id(self) -> str:
        return self._world.run_id

    @staticmethod
    def _map(observation: object) -> WorldObservation:
        from pip_eval.worlds.models import WorldObservation as EvalObservation

        if not isinstance(observation, EvalObservation):
            raise TypeError("expected an eval WorldObservation")
        ax_text: str | None = None
        if observation.ax_tree is not None:
            names: list[str] = []

            def walk(node: object) -> None:
                name = getattr(node, "name", None)
                if isinstance(name, str) and name:
                    names.append(name)
                for child in getattr(node, "children", ()):
                    walk(child)

            walk(observation.ax_tree.root)
            ax_text = " | ".join(names)
        ocr_text: str | None = None
        if observation.ocr_snapshot is not None:
            ocr_text = " ".join(token.text for token in observation.ocr_snapshot.tokens)
        return WorldObservation(
            observation=observation.observation,
            observation_hash=observation.observation_hash,
            frame_bytes=observation.png_bytes,
            ax_text=ax_text,
            ocr_text=ocr_text,
        )

    def observe(
        self,
        channels: Sequence[PerceptionChannel] = (PerceptionChannel.PIXELS,),
        *,
        crop: Region | None = None,
    ) -> WorldObservation:
        if crop is None:
            raw = self._world.observe(channels)
        else:
            raw = self._world.observe(channels, crop=crop)
        self._last = raw
        return self._map(raw)

    def step(self, proposal: Proposal, *, dispatch_id: str) -> WorldStepResult:
        transition = self._world.step(proposal)
        self._last = transition.observation
        return WorldStepResult(
            step_id=proposal.step_id,
            dispatch_id=dispatch_id,
            effect=WorldStepEffect(transition.effect.value),
            accepted=transition.accepted,
            ack_received=True,
            elapsed_ms=transition.elapsed_ms,
            observation=self._map(transition.observation),
            pre_dispatch_check="passed" if transition.accepted else "failed",
        )

    def focus(self) -> FocusSnapshot:
        if self._last is None:
            raise RuntimeError("observe before focus")
        mapped = self._map(self._last)
        focused_ids = [
            window.window_id for window in mapped.observation.windows if window.is_focused
        ]
        return FocusSnapshot(
            scoped_window_id=mapped.scoped_window_id,
            focused_window_id=focused_ids[0] if focused_ids else None,
            focus_state=mapped.focus_state,
            geometry_epoch=mapped.geometry_epoch,
            active_display_id=mapped.active_display_id,
            captured_at_ms=mapped.captured_at_monotonic_ms,
        )

    def scope(self) -> WorldScopeSnapshot:
        if self._last is None:
            raise RuntimeError("observe before scope")
        mapped = self._map(self._last)
        return WorldScopeSnapshot(
            window_ids=tuple(w.window_id for w in mapped.observation.windows),
            display_ids=tuple(d.display_id for d in mapped.observation.displays),
            scoped_window_id=mapped.scoped_window_id,
            active_display_id=mapped.active_display_id,
            display_bounds=mapped.display_region(),
            geometry_epoch=mapped.geometry_epoch,
        )


def sample_proposal() -> Proposal:
    return Proposal(
        proposal_id="prop-golden-001",
        run_id="run-golden",
        step_id="step-0003",
        observation_id="obs-0003",
        observation_hash=sha("obs-0003"),
        generation=3,
        action_type=ActionType.CLICK,
        target=ProposalTarget(
            coordinates=TargetPoint(
                display_id="display-0",
                space=CoordinateSpace.DESKTOP_POINTS,
                point=Point(x=120.0, y=80.0),
            )
        ),
        payload=None,
        expected_visible_change="the invented form advances",
        rationale=absent_str(),
    )


def sample_reasoning_trace() -> object:
    from pip_core.schemas import ReasoningProvenance, ReasoningTrace

    return ReasoningTrace(
        trace_id="trace-golden-001",
        run_id="run-golden",
        step_id="step-0003",
        flow_type="single_pass",
        provenance=ReasoningProvenance.NATIVE_THINKING,
        token_budget=absent_int(),
        thinking_token_count=absent_int(),
        raw_text="invented reasoning text",
        raw_token_count=absent_int(),
        summary_text=absent_str(),
        edited_text=absent_str(),
        candidate_scores=[],
    )


def sample_approval_request() -> ApprovalRequest:
    from pip_core.operator.protocols import ApprovalScope

    request = ApprovalRequest(
        request_id="req-golden-001",
        proposal_id="prop-golden-001",
        run_id="run-golden",
        step_id="step-0003",
        session_id="session-golden",
        generation=3,
        observation_id="obs-0003",
        observation_hash=sha("obs-0003"),
        geometry_epoch=2,
        scoped_window_id="window-1",
        focus_state=FocusState.FOCUSED,
        scope=ApprovalScope.SINGLE_DISPATCH,
        scope_fingerprint=sha("scope-golden"),
        action_type=ActionType.CLICK,
        destination="Invented Form on display-0 at (120.0, 80.0)",
        payload_text=None,
        payload_keys=(),
        rule_id="policy.consequence.permission_change",
        rule_reason="a declared consequence surface requires explicit approval",
        target_hash=sha("target-golden"),
        payload_hash=sha("payload-golden"),
        displayed_content_fingerprint=sha("displayed-golden"),
        preview_lines=(
            "Action: click",
            "Destination: Invented Form on display-0 at (120.0, 80.0)",
            "Payload: (none)",
            "Consequence rule: policy.consequence.permission_change",
            "Reason: a declared consequence surface requires explicit approval",
            "Scope: single_dispatch (aaaaaaaaaaaa)",
            "Expires: 1060000 ms (monotonic)",
        ),
        dispatch_id="dispatch-golden-001",
        requested_at_ms=1_000_000,
        expires_at_ms=1_060_000,
    )
    return request


def sample_recovery_action() -> RecoveryAction:
    return RecoveryAction(
        recovery_id="recovery-golden-001",
        kind=RecoveryKind.RECONCILE_UNKNOWN,
        rationale="the last effect could not be classified; inspect before retrying",
        evidence_refs=("dispatch:dispatch-golden-001", "observation:obs-0003"),
        question="Did the invented form advance?",
        attempt=1,
    )


def sample_history_entry() -> object:
    from pip_core.operator.protocols import StepHistoryEntry

    return StepHistoryEntry(
        step_id="step-0003",
        proposal_id="prop-golden-001",
        action_type=ActionType.CLICK,
        outcome_verdict=OutcomeVerdict.CONFIRMED,
        observation_id="obs-0003",
        observation_hash=sha("obs-0003"),
        dispatch_id="dispatch-golden-001",
        target_hash=sha("target-golden"),
        payload_hash=sha("payload-golden"),
        recorded_at_ms=1_060_000,
        summary="click -> confirmed (expected: the invented form advances)",
    )


__all__ = [
    "AutoApprovalHandler",
    "DenyApprovalHandler",
    "EvalWorldAdapter",
    "FakeAdvisor",
    "FakeClock",
    "FakeVerifier",
    "FakeWorldAdapter",
    "ScriptedAction",
    "ScriptedDecisionEngine",
    "absent_float",
    "absent_int",
    "absent_str",
    "make_goal",
    "make_observation",
    "sample_approval_request",
    "sample_history_entry",
    "sample_proposal",
    "sample_reasoning_trace",
    "sample_recovery_action",
    "scope_for",
    "sha",
]
