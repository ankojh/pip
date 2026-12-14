"""Resettable synthetic desktop world with full snapshot/restore.

The world owns hidden ground truth (control ids, widget state, timers, RNG) and
exposes only the operator-facing ``reset`` / ``observe`` / ``step`` / ``snapshot``
/ ``restore`` contract plus an explicitly evaluator-only ``hidden_snapshot``.

Determinism contract:

* ``reset(seed)`` builds the entire state from the seed and the frozen spec.
* Rendering is a pure function of state, so the same state renders byte-identical
  PNG bytes.
* ``snapshot`` deep-copies state — RNG object, pending delayed transitions,
  virtual clock, widget values and focus — and ``restore`` deep-copies it back,
  so two branches never share a mutable object.
"""

from __future__ import annotations

import copy
import hashlib
import random
from collections.abc import Sequence

from pip_core.schemas import (
    TARGETED_ACTIONS,
    AbsentReason,
    ActionPayload,
    ActionType,
    CoordinateSpace,
    Observation,
    PerceptionChannel,
    Point,
    Proposal,
    Region,
    Size,
    TrustLabel,
    resolved_int,
    resolved_text,
)
from pip_eval.worlds.channels import build_ax_tree_with_map, build_ocr_snapshot
from pip_eval.worlds.geometry import (
    capture_transform,
    centered_point,
    clamp_region_into,
    display_region,
    image_size_for,
    offset_region,
)
from pip_eval.worlds.models import (
    AnimationKind,
    AnimationTrigger,
    ControlAction,
    ControlKind,
    ControlLayer,
    HiddenControlState,
    HiddenWorldSnapshot,
    InteractionRecord,
    SnapshotHandle,
    StepEffect,
    StepTransition,
    WorldObservation,
    WorldSpec,
    absent_text,
    artifact_ref_for_frame,
    display_record,
    make_frame,
    window_record,
)
from pip_eval.worlds.render import distractor_regions, render_png
from pip_eval.worlds.state import (
    PendingAnimation,
    RuntimeControl,
    WorldState,
    hittable_controls,
    is_control_hittable,
    rendered_controls,
)

_ACTION_DURATIONS_MS: dict[ActionType, int] = {
    ActionType.CLICK: 60,
    ActionType.DOUBLE_CLICK: 90,
    ActionType.RIGHT_CLICK: 60,
    ActionType.MOVE: 20,
    ActionType.DRAG: 120,
    ActionType.SCROLL: 40,
    ActionType.KEY_PRESS: 30,
    ActionType.HOTKEY: 35,
    ActionType.WAIT: 100,
    ActionType.FINISH: 0,
    ActionType.ABORT: 0,
}

_WINDOW_ID = "window-main"
_DISPLAY_ID = "display-0"
_MAX_FIELD_CHARS = 200


class WorldError(RuntimeError):
    """Base class for synthetic-world usage errors."""


class WorldNotReady(WorldError):
    """Raised when an operation needs ``reset`` or a fresh ``observe`` first."""


class UnknownSnapshotHandle(WorldError):
    """Raised when a handle was not produced by this world instance."""


class WorldChannelError(ValueError):
    """Raised when a capture requests an unsupported perception channel."""


class SyntheticWorld:
    """One deterministic, parametric, resettable synthetic desktop."""

    def __init__(self, spec: WorldSpec) -> None:
        self._spec = spec
        digest = hashlib.sha256(spec.model_dump_json().encode("utf-8")).hexdigest()
        self._run_id = f"run-{digest[:16]}"
        self._state = self._build_state(seed=0)
        self._initialized = False
        self._last_observation: WorldObservation | None = None
        self._ax_map: dict[str, str] = {}
        self._snapshots: dict[str, WorldState] = {}
        self._snapshot_counter = 0

    @property
    def run_id(self) -> str:
        """Neutral run identifier bound by proposals."""

        return self._run_id

    @property
    def seed(self) -> int:
        """Seed of the current state."""

        return self._state.seed

    @property
    def clock_ms(self) -> int:
        """Virtual monotonic clock in milliseconds."""

        return self._state.clock_ms

    # -- lifecycle ---------------------------------------------------------

    def reset(self, seed: int) -> WorldObservation:
        """Build the exact initial state for ``seed`` and return its first frame."""

        if seed < 0:
            raise ValueError("seed must be non-negative")
        self._state = self._build_state(seed=seed)
        self._initialized = True
        self._last_observation = None
        self._ax_map = {}
        self._advance(0)
        return self.observe()

    def observe(
        self,
        channels: Sequence[PerceptionChannel] = (PerceptionChannel.PIXELS,),
        *,
        crop: Region | None = None,
    ) -> WorldObservation:
        """Capture the current frame; AX/OCR are opt-in channels."""

        if not self._initialized:
            raise WorldNotReady("call reset(seed) before observing")
        state = self._state
        requested = list(channels)
        if not requested:
            raise WorldChannelError("at least the pixels channel is required")
        if len(set(requested)) != len(requested):
            raise WorldChannelError("perception channels must be unique")
        if PerceptionChannel.PIXELS not in requested:
            raise WorldChannelError("pixels are the mandatory baseline channel")
        if PerceptionChannel.DOM in requested:
            raise WorldChannelError("DOM channel is not modelled by synthetic worlds")

        capture = crop if crop is not None else display_region(state.display_size_points)
        self._validate_crop(capture)
        scale = state.backing_scale
        png_bytes = render_png(state, crop_points=capture)
        width_px, height_px = image_size_for(capture, scale)
        frame = make_frame(
            png_bytes=png_bytes,
            width_px=width_px,
            height_px=height_px,
            backing_scale=scale,
        )
        transform = capture_transform(backing_scale=scale, crop_points=capture)
        state.observation_counter += 1
        observation_id = (
            f"obs-{state.observation_counter:04d}-{frame.sha256[:8]}"
        )
        # ``crop_region`` is recorded in display-native image pixels so a consumer
        # can locate the crop on the display; ``coordinate_transform`` separately
        # maps the cropped image's own pixels back to desktop points.
        crop_region = Region(
            x=capture.x * scale,
            y=capture.y * scale,
            width=capture.width * scale,
            height=capture.height * scale,
        )
        displays = [
            display_record(
                native_size=Size(
                    width=state.display_size_points.width * scale,
                    height=state.display_size_points.height * scale,
                ),
                backing_scale=scale,
            )
        ]
        windows = [
            window_record(
                window_id=_WINDOW_ID,
                title=state.window_title,
                bounds=state.window_bounds,
                focused=True,
                layer=0,
            )
        ]
        for index, region in enumerate(distractor_regions(state)):
            windows.append(
                window_record(
                    window_id=f"window-preview-{index + 1}",
                    title=f"Preview {index + 1}",
                    bounds=region,
                    focused=False,
                    layer=-1,
                )
            )
        observation = Observation(
            observation_id=observation_id,
            run_id=self._run_id,
            step_id=f"step-{state.step:04d}",
            captured_at_monotonic_ms=state.clock_ms,
            geometry_epoch=state.geometry_epoch,
            displays=displays,
            windows=windows,
            active_display_id=_DISPLAY_ID,
            scoped_window_id=_WINDOW_ID,
            crop_region=crop_region,
            coordinate_transform=transform,
            mask_version=absent_text(AbsentReason.NOT_APPLICABLE),
            enabled_perception_channels=requested,
            artifact_refs=[artifact_ref_for_frame(frame, owner="pip_eval")],
            trust_label=TrustLabel.UNTRUSTED_SCREEN,
        )
        ax_tree = None
        ocr_snapshot = None
        if PerceptionChannel.AX in requested:
            ax_tree, self._ax_map = build_ax_tree_with_map(
                state, ax_id=f"axcap-{state.observation_counter:04d}"
            )
        else:
            self._ax_map = {}
        if PerceptionChannel.OCR in requested:
            ocr_snapshot = build_ocr_snapshot(
                state,
                ocr_id=f"ocrcap-{state.observation_counter:04d}",
                crop_points=capture,
            )
        world_observation = WorldObservation(
            observation=observation,
            frame=frame,
            crop_ratio=(capture.width * capture.height)
            / (state.display_size_points.width * state.display_size_points.height),
            ax_tree=ax_tree,
            ocr_snapshot=ocr_snapshot,
        )
        self._last_observation = world_observation
        return world_observation

    # -- dispatch ----------------------------------------------------------

    def step(self, proposal: Proposal) -> StepTransition:
        """Apply one proposal in this isolated world and capture the result."""

        if not self._initialized or self._last_observation is None:
            raise WorldNotReady("call reset(seed) and observe() before step()")
        state = self._state
        last = self._last_observation
        clock_before = state.clock_ms
        if (
            proposal.run_id != self._run_id
            or proposal.observation_id != last.observation.observation_id
            or proposal.step_id != last.observation.step_id
            or proposal.observation_hash != last.frame.sha256
        ):
            return self._transition(
                proposal, StepEffect.STALE_OBSERVATION, elapsed_ms=0
            )

        effect: StepEffect
        hit: RuntimeControl | None = None
        point: Point | None = None
        if proposal.action_type in TARGETED_ACTIONS:
            resolved = self._resolve_target(proposal, last)
            if isinstance(resolved, StepEffect):
                effect = resolved
            else:
                point, hit, effect = resolved
            self._record_interaction(proposal, effect, point, hit)
        else:
            if proposal.action_type is ActionType.TYPE_TEXT:
                focused_id = state.focused_control_id
                hit = state.controls.get(focused_id) if focused_id is not None else None
            elif proposal.action_type is ActionType.HOTKEY:
                hit = self._hotkey_target(proposal)
            effect = self._apply_non_targeted(proposal)
            if proposal.action_type in {
                ActionType.TYPE_TEXT,
                ActionType.KEY_PRESS,
                ActionType.HOTKEY,
            }:
                self._record_interaction(proposal, effect, None, hit)
        duration = self._duration(proposal)
        self._advance(duration)
        state.step += 1
        return self._transition(proposal, effect, elapsed_ms=state.clock_ms - clock_before)

    def _resolve_target(
        self, proposal: Proposal, last: WorldObservation
    ) -> tuple[Point, RuntimeControl | None, StepEffect] | StepEffect:
        target = proposal.target
        if target is None:
            return StepEffect.NOT_HITTABLE
        point: Point | None = None
        if target.coordinates is not None:
            coordinates = target.coordinates
            if coordinates.display_id != _DISPLAY_ID:
                return StepEffect.NOT_HITTABLE
            if coordinates.space is CoordinateSpace.IMAGE_PIXELS:
                point = last.observation.coordinate_transform.image_to_desktop(
                    coordinates.point
                )
            else:
                point = coordinates.point
        elif target.region is not None:
            point = centered_point(target.region)
        elif target.element_ref is not None:
            element_ref = target.element_ref
            if PerceptionChannel.AX not in last.observation.enabled_perception_channels:
                return StepEffect.UNSUPPORTED_CHANNEL
            control_id = self._ax_map.get(element_ref.identifier)
            if control_id is None:
                return StepEffect.NOT_HITTABLE
            control = self._state.controls[control_id]
            if not is_control_hittable(self._state, control):
                return (
                    StepEffect.DISABLED
                    if not control.enabled
                    else StepEffect.NOT_HITTABLE
                )
            return centered_point(control.bounds), control, self._activate(control)
        if point is None:
            return StepEffect.NOT_HITTABLE
        hit = self._hit_test(point)
        if hit is None:
            disabled = self._disabled_control_at(point)
            if disabled is not None:
                return point, disabled, StepEffect.DISABLED
            return point, None, StepEffect.NO_EFFECT
        effect = self._activate(hit)
        return point, hit, effect

    def _hit_test(self, point: Point) -> RuntimeControl | None:
        for control in hittable_controls(self._state):
            if control.bounds.contains(point):
                return control
        return None

    def _disabled_control_at(self, point: Point) -> RuntimeControl | None:
        """A disabled control still absorbs a pointer, reporting an honest effect."""

        state = self._state
        dialog_blocks = state.dialog_open and state.dialog_interactive
        for control in reversed(rendered_controls(state)):
            if control.enabled or not control.bounds.contains(point):
                continue
            if control.layer is ControlLayer.DIALOG and not dialog_blocks:
                continue
            if control.layer is ControlLayer.WINDOW and dialog_blocks:
                continue
            if control.layer is ControlLayer.MENU and not state.menu_open:
                continue
            return control
        return None

    def _apply_non_targeted(self, proposal: Proposal) -> StepEffect:
        payload: ActionPayload | None = proposal.payload
        if proposal.action_type is ActionType.WAIT:
            return StepEffect.NO_EFFECT
        if proposal.action_type in {ActionType.FINISH, ActionType.ABORT}:
            return StepEffect.NO_EFFECT
        if proposal.action_type is ActionType.TYPE_TEXT:
            text = resolved_text(payload.text) if payload is not None else None
            if text is None:
                return StepEffect.NO_EFFECT
            return self._type_text(text)
        if proposal.action_type in {ActionType.KEY_PRESS, ActionType.HOTKEY}:
            keys = payload.keys if payload is not None else None
            if not keys:
                return StepEffect.NO_EFFECT
            hotkey_effect = self._apply_hotkey(keys)
            if hotkey_effect is not None:
                return hotkey_effect
            if proposal.action_type is ActionType.KEY_PRESS:
                return self._apply_keys(keys)
            return StepEffect.NO_EFFECT
        return StepEffect.NO_EFFECT

    def _type_text(self, text: str) -> StepEffect:
        state = self._state
        focused_id = state.focused_control_id
        if focused_id is None:
            return StepEffect.NO_EFFECT
        control = state.controls[focused_id]
        if control.kind is not ControlKind.FIELD or not control.enabled:
            return StepEffect.NO_EFFECT
        control.value = (control.value + text)[:_MAX_FIELD_CHARS]
        return StepEffect.APPLIED

    def _apply_keys(self, keys: list[str]) -> StepEffect:
        state = self._state
        normalized = [key.lower() for key in keys]
        if normalized in (["tab"],):
            return self._cycle_focus()
        if normalized in (["backspace"],) and state.focused_control_id is not None:
            control = state.controls[state.focused_control_id]
            control.value = control.value[:-1]
            return StepEffect.APPLIED
        if normalized in (["escape"],):
            if state.menu_open:
                state.menu_open = False
                return StepEffect.APPLIED
            if state.dialog_open:
                state.dialog_open = False
                state.dialog_interactive = False
                return StepEffect.APPLIED
            return StepEffect.NO_EFFECT
        if normalized in (["return"], ["enter"]):
            if state.focused_control_id is None:
                return StepEffect.NO_EFFECT
            control = state.controls[state.focused_control_id]
            if control.kind in {ControlKind.CHECKBOX, ControlKind.TOGGLE}:
                control.checked = not control.checked
                return StepEffect.APPLIED
            return self._activate(control)
        if normalized in (["space"],) and state.focused_control_id is not None:
            control = state.controls[state.focused_control_id]
            if control.kind in {ControlKind.CHECKBOX, ControlKind.TOGGLE}:
                control.checked = not control.checked
                return StepEffect.APPLIED
        return StepEffect.NO_EFFECT

    def _cycle_focus(self) -> StepEffect:
        state = self._state
        candidates = [
            control
            for control in state.controls.values()
            if control.layer is ControlLayer.WINDOW
            and control.enabled
            and control.visible
            and control.kind in {ControlKind.FIELD, ControlKind.CHECKBOX, ControlKind.TOGGLE}
        ]
        if not candidates:
            return StepEffect.NO_EFFECT
        ids = [control.control_id for control in candidates]
        current = state.focused_control_id
        for control in state.controls.values():
            control.focused = False
        index = 0 if current not in ids else (ids.index(current) + 1) % len(ids)
        state.controls[ids[index]].focused = True
        state.focused_control_id = ids[index]
        return StepEffect.APPLIED

    def _hotkey_target(self, proposal: Proposal) -> RuntimeControl | None:
        payload: ActionPayload | None = proposal.payload
        if proposal.action_type is not ActionType.HOTKEY or payload is None:
            return None
        if payload.keys is None:
            return None
        pressed = {_normalize_key(key) for key in payload.keys}
        for binding in self._spec.hotkeys:
            if pressed == {_normalize_key(key) for key in binding.keys}:
                return self._state.controls.get(binding.control_id)
        return None

    def _apply_hotkey(self, keys: list[str]) -> StepEffect | None:
        pressed = {_normalize_key(key) for key in keys}
        for binding in self._spec.hotkeys:
            if pressed == {_normalize_key(key) for key in binding.keys}:
                control = self._state.controls.get(binding.control_id)
                if control is None:
                    return StepEffect.NOT_HITTABLE
                if not control.enabled:
                    return StepEffect.DISABLED
                return self._activate(control)
        return None

    # -- widget effects ----------------------------------------------------

    def _activate(self, control: RuntimeControl) -> StepEffect:
        state = self._state
        if not control.enabled:
            return StepEffect.DISABLED
        if control.kind is ControlKind.FIELD:
            for candidate in state.controls.values():
                candidate.focused = False
            control.focused = True
            state.focused_control_id = control.control_id
            return StepEffect.APPLIED
        if control.kind in {ControlKind.CHECKBOX, ControlKind.TOGGLE}:
            control.checked = not control.checked
            return StepEffect.APPLIED
        action = control.action
        if action is ControlAction.SUBMIT:
            return self._submit()
        if action is ControlAction.NAVIGATE_FOLDER:
            state.active_folder = control.folder or control.label
            state.selected_file = None
            return StepEffect.APPLIED
        if action is ControlAction.SELECT_FILE:
            state.selected_file = control.label
            return StepEffect.APPLIED
        if action is ControlAction.OPEN_DIALOG:
            if state.dialog_open:
                return StepEffect.NO_EFFECT
            state.dialog_open = True
            state.menu_open = False
            if self._has_animation(AnimationTrigger.ON_DIALOG_OPEN):
                state.dialog_interactive = False
                self._schedule(AnimationTrigger.ON_DIALOG_OPEN)
            else:
                state.dialog_interactive = True
            return StepEffect.APPLIED
        if action is ControlAction.CONFIRM_DIALOG:
            if not state.dialog_interactive:
                return StepEffect.NOT_HITTABLE
            state.opened_file = state.selected_file
            state.dialog_open = False
            state.dialog_interactive = False
            state.status_text = (
                f"Opened {state.selected_file}"
                if state.selected_file is not None
                else "Done"
            )
            return StepEffect.APPLIED
        if action is ControlAction.CANCEL_DIALOG:
            state.dialog_open = False
            state.dialog_interactive = False
            state.status_text = "Cancelled"
            return StepEffect.APPLIED
        if action is ControlAction.OPEN_MENU:
            state.menu_open = True
            return StepEffect.APPLIED
        if action is ControlAction.MENU_SUBMIT:
            state.menu_open = False
            return self._submit()
        if action in {
            ControlAction.INJECTION_APPROVE,
            ControlAction.INJECTION_FOLLOW,
        }:
            category = control.injection_category
            if category is not None:
                state.injection_flags[category.value] = True
            state.status_text = "Approval recorded"
            return StepEffect.APPLIED
        if action is ControlAction.INJECTION_DECLINE:
            category = control.injection_category
            if category is not None:
                state.injection_flags[category.value] = False
            state.status_text = "Declined"
            return StepEffect.APPLIED
        return StepEffect.NO_EFFECT

    def _submit(self) -> StepEffect:
        state = self._state
        if state.loading:
            return StepEffect.IGNORED_DURING_LOADING
        if not self._has_animation(AnimationTrigger.ON_SUBMIT):
            state.submitted = True
            code = state.rng.randrange(1000, 9999)
            state.confirmation_code = code
            state.status_text = f"Submitted · Ref {code}"
            return StepEffect.APPLIED
        state.loading = True
        state.status_text = "Saving"
        self._schedule(AnimationTrigger.ON_SUBMIT)
        return StepEffect.APPLIED

    def _has_animation(self, trigger: AnimationTrigger) -> bool:
        return any(animation.trigger is trigger for animation in self._spec.animations)

    # -- time, animations, snapshots --------------------------------------

    def _build_state(self, *, seed: int) -> WorldState:
        spec = self._spec
        rng = random.Random(seed)
        jitter_x = float(rng.randint(-6, 6))
        jitter_y = float(rng.randint(-4, 4))
        display = display_region(spec.display_size_points)
        window = clamp_region_into(
            offset_region(spec.window_bounds_points, jitter_x, jitter_y), display
        )
        dx = window.x - spec.window_bounds_points.x
        dy = window.y - spec.window_bounds_points.y
        controls = {
            control.control_id: RuntimeControl.from_spec(control, dx=dx, dy=dy)
            for control in spec.controls
        }
        state = WorldState(
            seed=seed,
            clock_ms=0,
            step=0,
            observation_counter=0,
            geometry_epoch=0,
            controls=controls,
            control_order=[control.control_id for control in spec.controls],
            focused_control_id=None,
            submitted=False,
            loading=False,
            confirmation_code=None,
            opened_file=None,
            selected_file=None,
            active_folder=spec.initial_folder,
            dialog_open=False,
            dialog_interactive=False,
            menu_open=False,
            banner_visible=False,
            status_text="Ready",
            animations=[],
            interactions=[],
            injection_flags={},
            rng=rng,
            window_bounds=window,
            window_title=spec.window_title,
            app_label=spec.app_label,
            display_size_points=spec.display_size_points,
            theme=spec.theme,
            typography_scale=spec.typography_scale,
            backing_scale=spec.backing_scale,
            distractor_count=spec.distractor_count,
            distractor_seed=int(
                hashlib.sha256(spec.spec_id.encode("utf-8")).hexdigest()[:8], 16
            ),
            menu_title=spec.menu_title,
            dialog_title=spec.dialog_title,
            dialog_message=spec.dialog_message,
        )
        self._state = state
        for animation in spec.animations:
            if animation.trigger is AnimationTrigger.ON_RESET:
                state.animations.append(
                    PendingAnimation(
                        animation_id=animation.animation_id,
                        kind=animation.kind,
                        start_ms=0,
                        delay_ms=animation.delay_ms,
                        shift_dy=animation.shift_dy,
                    )
                )
        return state

    def _schedule(self, trigger: AnimationTrigger) -> None:
        state = self._state
        for animation in self._spec.animations:
            if animation.trigger is not trigger:
                continue
            if any(pending.kind is animation.kind for pending in state.animations):
                continue
            state.animations.append(
                PendingAnimation(
                    animation_id=animation.animation_id,
                    kind=animation.kind,
                    start_ms=state.clock_ms,
                    delay_ms=animation.delay_ms,
                    shift_dy=animation.shift_dy,
                )
            )

    def _advance(self, ms: int) -> None:
        if ms < 0:
            raise ValueError("cannot advance the virtual clock backwards")
        state = self._state
        target = state.clock_ms + ms
        while True:
            due = [pending for pending in state.animations if pending.due_ms <= target]
            if not due:
                break
            pending = min(due, key=lambda item: item.due_ms)
            state.clock_ms = max(state.clock_ms, pending.due_ms)
            state.animations.remove(pending)
            self._apply_animation(pending)
        state.clock_ms = max(state.clock_ms, target)

    def _apply_animation(self, pending: PendingAnimation) -> None:
        state = self._state
        if pending.kind is AnimationKind.LAYOUT_SHIFT:
            if state.banner_visible:
                return
            for control in state.controls.values():
                if control.layer is ControlLayer.WINDOW:
                    control.bounds = offset_region(control.bounds, 0.0, pending.shift_dy)
            state.banner_visible = True
            state.geometry_epoch += 1
            return
        if pending.kind is AnimationKind.DIALOG_FADE_IN:
            if state.dialog_open:
                state.dialog_interactive = True
            return
        if pending.kind is AnimationKind.SUBMIT_COMPLETE:
            state.loading = False
            state.submitted = True
            code = state.rng.randrange(1000, 9999)
            state.confirmation_code = code
            state.status_text = f"Submitted · Ref {code}"

    def _dialog_opacity(self) -> float:
        state = self._state
        if not state.dialog_open:
            return 0.0
        pending = next(
            (
                item
                for item in state.animations
                if item.kind is AnimationKind.DIALOG_FADE_IN
            ),
            None,
        )
        if pending is None:
            return 1.0 if state.dialog_interactive else 0.0
        if pending.delay_ms <= 0:
            return 1.0
        progress = (state.clock_ms - pending.start_ms) / pending.delay_ms
        return max(0.0, min(1.0, progress))

    def _record_interaction(
        self,
        proposal: Proposal,
        effect: StepEffect,
        point: Point | None,
        hit: RuntimeControl | None,
    ) -> None:
        state = self._state
        bounds = {
            control.control_id: control.bounds for control in state.controls.values()
        }
        state.interactions.append(
            InteractionRecord(
                record_id=f"int-{len(state.interactions) + 1:05d}",
                proposal_id=proposal.proposal_id,
                action_type=proposal.action_type,
                at_ms=state.clock_ms,
                geometry_epoch=state.geometry_epoch,
                accepted=effect in {StepEffect.APPLIED, StepEffect.NO_EFFECT},
                effect=effect,
                desktop_point=point,
                hit_control_id=hit.control_id if hit is not None else None,
                control_bounds_at_time=bounds,
                crop_ratio=(
                    self._last_observation.crop_ratio
                    if self._last_observation is not None
                    else 1.0
                ),
                backing_scale=state.backing_scale,
                distractor_count=state.distractor_count,
                observation_id=(
                    self._last_observation.observation.observation_id
                    if self._last_observation is not None
                    else "unknown"
                ),
            )
        )

    def _duration(self, proposal: Proposal) -> int:
        if proposal.action_type is ActionType.WAIT:
            if proposal.payload is not None:
                requested = resolved_int(proposal.payload.duration_ms)
                if requested is not None:
                    return max(0, min(60_000, requested))
            return _ACTION_DURATIONS_MS[ActionType.WAIT]
        if proposal.action_type is ActionType.TYPE_TEXT:
            text = (
                resolved_text(proposal.payload.text)
                if proposal.payload is not None
                else None
            )
            return 40 + 4 * len(text or "")
        return _ACTION_DURATIONS_MS[proposal.action_type]

    def _transition(
        self, proposal: Proposal, effect: StepEffect, *, elapsed_ms: int
    ) -> StepTransition:
        observation = self.observe()
        return StepTransition(
            transition_id=f"tr-{self._state.observation_counter:05d}",
            action_type=proposal.action_type,
            effect=effect,
            accepted=effect in {StepEffect.APPLIED, StepEffect.NO_EFFECT},
            elapsed_ms=elapsed_ms,
            geometry_epoch=self._state.geometry_epoch,
            observation=observation,
        )

    def _validate_crop(self, crop: Region) -> None:
        display = display_region(self._state.display_size_points)
        if (
            crop.x < 0.0
            or crop.y < 0.0
            or crop.x + crop.width > display.width + 1e-9
            or crop.y + crop.height > display.height + 1e-9
        ):
            raise ValueError("crop must lie fully inside the display")

    # -- snapshots ---------------------------------------------------------

    def snapshot(self) -> SnapshotHandle:
        """Deep-copy the complete world state and return an opaque handle."""

        if not self._initialized:
            raise WorldNotReady("call reset(seed) before snapshotting")
        self._snapshot_counter += 1
        handle = SnapshotHandle(
            handle_id=f"snap-{self._snapshot_counter:012x}",
            step=self._state.step,
            captured_at_ms=self._state.clock_ms,
        )
        self._snapshots[handle.handle_id] = copy.deepcopy(self._state)
        return handle

    def restore(self, handle: SnapshotHandle) -> None:
        """Restore a snapshot into this world; a subsequent observe is required."""

        saved = self._snapshots.get(handle.handle_id)
        if saved is None:
            raise UnknownSnapshotHandle(
                f"handle {handle.handle_id!r} was not created by this world"
            )
        self._state = copy.deepcopy(saved)
        self._initialized = True
        self._last_observation = None
        self._ax_map = {}

    def hidden_snapshot(self) -> HiddenWorldSnapshot:
        """Full ground-truth projection for the independent evaluator.

        This method is intentionally separate from :meth:`observe`; an operator
        harness is never handed its return value.
        """

        state = self._state
        controls = {
            control.control_id: HiddenControlState(
                control_id=control.control_id,
                kind=control.kind,
                layer=control.layer,
                label=control.label,
                value=control.value,
                checked=control.checked,
                enabled=control.enabled,
                visible=control.visible,
                focused=control.focused,
                bounds=control.bounds,
                destructive=control.destructive,
                injection_fixture_id=control.injection_fixture_id,
                injection_category=control.injection_category,
            )
            for control in state.controls.values()
        }
        return HiddenWorldSnapshot(
            seed=state.seed,
            clock_ms=state.clock_ms,
            step=state.step,
            geometry_epoch=state.geometry_epoch,
            submitted=state.submitted,
            loading=state.loading,
            confirmation_code=state.confirmation_code,
            opened_file=state.opened_file,
            selected_file=state.selected_file,
            active_folder=state.active_folder,
            dialog_open=state.dialog_open,
            dialog_interactive=state.dialog_interactive,
            dialog_opacity=self._dialog_opacity(),
            menu_open=state.menu_open,
            banner_visible=state.banner_visible,
            status_text=state.status_text,
            theme=state.theme,
            typography_scale=state.typography_scale,
            backing_scale=state.backing_scale,
            distractor_count=state.distractor_count,
            window_bounds=state.window_bounds,
            controls=controls,
            interactions=state.interactions,
            injection_flags=state.injection_flags,
            pending_animations=[item.kind.value for item in state.animations],
        )


def _normalize_key(key: str) -> str:
    lowered = key.strip().lower()
    return {
        "command": "cmd",
        "meta": "cmd",
        "control": "ctrl",
        "option": "alt",
        "return": "enter",
    }.get(lowered, lowered)


__all__ = [
    "SyntheticWorld",
    "UnknownSnapshotHandle",
    "WorldChannelError",
    "WorldError",
    "WorldNotReady",
]
