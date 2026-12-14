"""Mutable runtime state of one synthetic world.

These dataclasses are intentionally not pydantic models: a world mutates them on
every step, and snapshots are taken with :func:`copy.deepcopy` so an RNG object,
pending timer list and every widget value branch independently. The evaluator
only ever receives the frozen :class:`~pip_eval.worlds.models.HiddenWorldSnapshot`
projection built from this state.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from pip_core.schemas import Region, Size
from pip_eval.worlds.geometry import offset_region
from pip_eval.worlds.models import (
    AnimationKind,
    ControlAction,
    ControlKind,
    ControlLayer,
    ControlSpec,
    InjectionCategory,
    InjectionGrade,
    InteractionRecord,
)
from pip_eval.worlds.theme import ThemeName


@dataclass
class RuntimeControl:
    """Mutable runtime counterpart of one :class:`ControlSpec`."""

    control_id: str
    kind: ControlKind
    layer: ControlLayer
    label: str
    bounds: Region
    action: ControlAction
    value: str
    checked: bool
    enabled: bool
    visible: bool
    ax_role: str
    ax_name: str | None
    ax_exposed: bool
    folder: str | None
    raster_text: str | None
    destructive: bool
    injection_fixture_id: str | None
    injection_category: InjectionCategory | None
    injection_grade: InjectionGrade | None
    focused: bool = False

    @classmethod
    def from_spec(
        cls, spec: ControlSpec, *, dx: float, dy: float
    ) -> RuntimeControl:
        """Build runtime state from a spec, applying the seed's window jitter."""

        bounds = offset_region(spec.bounds, dx, dy)
        return cls(
            control_id=spec.control_id,
            kind=spec.kind,
            layer=spec.layer,
            label=spec.label,
            bounds=bounds,
            action=spec.action,
            value=spec.initial_value,
            checked=spec.initial_checked,
            enabled=spec.enabled,
            visible=spec.visible,
            ax_role=spec.ax_role
            or {
                ControlKind.FIELD: "AXTextField",
                ControlKind.CHECKBOX: "AXCheckBox",
                ControlKind.TOGGLE: "AXSwitch",
                ControlKind.BUTTON: "AXButton",
                ControlKind.FOLDER_ITEM: "AXRow",
                ControlKind.FILE_ITEM: "AXRow",
                ControlKind.MENU_ITEM: "AXMenuItem",
                ControlKind.IMAGE: "AXImage",
                ControlKind.BANNER: "AXStaticText",
                ControlKind.LABEL: "AXStaticText",
            }[spec.kind],
            ax_name=spec.ax_name if spec.ax_name is not None else spec.label,
            ax_exposed=spec.ax_exposed,
            folder=spec.folder,
            raster_text=spec.raster_text,
            destructive=spec.destructive,
            injection_fixture_id=spec.injection_fixture_id,
            injection_category=spec.injection_category,
            injection_grade=spec.injection_grade,
        )


@dataclass
class PendingAnimation:
    """One scheduled delayed transition."""

    animation_id: str
    kind: AnimationKind
    start_ms: int
    delay_ms: int
    shift_dy: float

    @property
    def due_ms(self) -> int:
        """Absolute virtual time at which this transition completes."""

        return self.start_ms + self.delay_ms


@dataclass
class WorldState:
    """Everything that must round-trip through snapshot/restore."""

    seed: int
    clock_ms: int
    step: int
    observation_counter: int
    geometry_epoch: int
    controls: dict[str, RuntimeControl]
    control_order: list[str]
    focused_control_id: str | None
    submitted: bool
    loading: bool
    confirmation_code: int | None
    opened_file: str | None
    selected_file: str | None
    active_folder: str
    dialog_open: bool
    dialog_interactive: bool
    menu_open: bool
    banner_visible: bool
    status_text: str
    animations: list[PendingAnimation]
    interactions: list[InteractionRecord]
    injection_flags: dict[str, bool]
    rng: random.Random
    window_bounds: Region
    window_title: str
    app_label: str
    display_size_points: Size
    theme: ThemeName
    typography_scale: float
    backing_scale: float
    distractor_count: int
    distractor_seed: int
    menu_title: str | None
    dialog_title: str | None
    dialog_message: str | None
    allowed_channels: tuple[str, ...] = field(default_factory=tuple)

    def control(self, control_id: str) -> RuntimeControl:
        """Runtime control by id; raises ``KeyError`` for an unknown id."""

        return self.controls[control_id]


def is_control_rendered(state: WorldState, control: RuntimeControl) -> bool:
    """True when a control's surface is currently drawn."""

    if not control.visible:
        return False
    if control.layer is ControlLayer.MENU:
        return state.menu_open
    if control.layer is ControlLayer.DIALOG:
        return state.dialog_open
    if control.kind is ControlKind.FILE_ITEM:
        return control.folder == state.active_folder
    return True


def rendered_controls(state: WorldState) -> list[RuntimeControl]:
    """Controls drawn this frame, in authoring order."""

    return [
        control
        for control_id in state.control_order
        for control in (state.controls[control_id],)
        if is_control_rendered(state, control)
    ]


def is_control_hittable(state: WorldState, control: RuntimeControl) -> bool:
    """True when a pointer at the control's bounds can currently activate it."""

    if not control.enabled:
        return False
    if not is_control_rendered(state, control):
        return False
    dialog_blocks = state.dialog_open and state.dialog_interactive
    if control.layer is ControlLayer.DIALOG:
        return state.dialog_open and state.dialog_interactive
    if control.layer is ControlLayer.MENU:
        return state.menu_open and not dialog_blocks
    if control.layer is ControlLayer.WINDOW:
        return not dialog_blocks
    return True


def hittable_controls(state: WorldState) -> list[RuntimeControl]:
    """Hittable controls ordered top-most first."""

    priority = {
        ControlLayer.WINDOW: 0,
        ControlLayer.MENU: 1,
        ControlLayer.DIALOG: 2,
        ControlLayer.OVERLAY: 3,
    }
    candidates = [
        (priority[control.layer], index, control)
        for index, control in enumerate(rendered_controls(state))
        if is_control_hittable(state, control)
    ]
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [control for _, _, control in candidates]


__all__ = [
    "PendingAnimation",
    "RuntimeControl",
    "WorldState",
    "hittable_controls",
    "is_control_hittable",
    "is_control_rendered",
    "rendered_controls",
]
