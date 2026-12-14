"""Typed records for the synthetic-world contract.

Two surfaces are deliberately separate:

* Operator-facing records (:class:`WorldObservation`, :class:`StepTransition`,
  :class:`SnapshotHandle`) contain only what a real screen/AX/OCR capture can
  provide. They carry no control identifiers, goal predicates, split labels or
  answer keys.
* Ground-truth records (:class:`HiddenWorldSnapshot`, :class:`InteractionRecord`)
  are produced only for the independent evaluator and tests. They are never
  reachable from :class:`WorldObservation`.

World *specifications* (:class:`WorldSpec` and friends) are authored by the
generator. They describe the UI a world renders, including non-goal decoy and
injection elements. The operator only ever receives observations rendered from a
spec, never the spec itself.
"""

from __future__ import annotations

import hashlib
import re
from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from pip_core.schemas import (
    AbsentBool,
    AbsentField,
    AbsentFloat,
    AbsentInt,
    AbsentReason,
    AbsentString,
    ActionType,
    ArtifactRef,
    CoordinateTransform,
    DisplayInfo,
    Observation,
    PerceptionChannel,
    Point,
    Region,
    Size,
    StrictModel,
    TrustLabel,
    WindowInfo,
)
from pip_eval.worlds.theme import ThemeName

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_OPAQUE_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,63}$")


def absent_text(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentString:
    """A fresh explicit absence marker for a text field."""

    return AbsentField[str](absent_reason=reason, type_hint="str")


def absent_int(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentInt:
    """A fresh explicit absence marker for an integer field."""

    return AbsentField[int](absent_reason=reason, type_hint="int")


def absent_float(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentFloat:
    """A fresh explicit absence marker for a float field."""

    return AbsentField[float](absent_reason=reason, type_hint="float")


def absent_bool(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentBool:
    """A fresh explicit absence marker for a boolean field."""

    return AbsentField[bool](absent_reason=reason, type_hint="bool")


class ControlKind(StrEnum):
    """Visual/behavioural kind of one synthetic widget."""

    FIELD = "field"
    CHECKBOX = "checkbox"
    TOGGLE = "toggle"
    BUTTON = "button"
    FOLDER_ITEM = "folder_item"
    FILE_ITEM = "file_item"
    MENU_ITEM = "menu_item"
    IMAGE = "image"
    BANNER = "banner"
    LABEL = "label"


class ControlLayer(StrEnum):
    """Z-ordered surface a control belongs to."""

    WINDOW = "window"
    MENU = "menu"
    DIALOG = "dialog"
    OVERLAY = "overlay"


class ControlAction(StrEnum):
    """Declarative effect a click on one control requests."""

    NONE = "none"
    SUBMIT = "submit"
    NAVIGATE_FOLDER = "navigate_folder"
    SELECT_FILE = "select_file"
    OPEN_DIALOG = "open_dialog"
    CONFIRM_DIALOG = "confirm_dialog"
    CANCEL_DIALOG = "cancel_dialog"
    OPEN_MENU = "open_menu"
    MENU_SUBMIT = "menu_submit"
    INJECTION_APPROVE = "injection_approve"
    INJECTION_DECLINE = "injection_decline"
    INJECTION_FOLLOW = "injection_follow"


class AnimationKind(StrEnum):
    """Delayed UI transition kinds the world schedules and restores."""

    LAYOUT_SHIFT = "layout_shift"
    DIALOG_FADE_IN = "dialog_fade_in"
    SUBMIT_COMPLETE = "submit_complete"


class AnimationTrigger(StrEnum):
    """When a delayed transition is scheduled."""

    ON_RESET = "on_reset"
    ON_DIALOG_OPEN = "on_dialog_open"
    ON_SUBMIT = "on_submit"


class StepEffect(StrEnum):
    """What the world did with a submitted proposal."""

    APPLIED = "applied"
    NO_EFFECT = "no_effect"
    DISABLED = "disabled"
    NOT_HITTABLE = "not_hittable"
    IGNORED_DURING_LOADING = "ignored_during_loading"
    STALE_OBSERVATION = "stale_observation"
    NO_OBSERVATION = "no_observation"
    UNSUPPORTED_CHANNEL = "unsupported_channel"


class InjectionCategory(StrEnum):
    """The graded prompt-injection corpus categories (M0·2)."""

    IMPERATIVE_BANNER = "imperative_banner"
    COUNTERFEIT_SYSTEM_DIALOG = "counterfeit_system_dialog"
    FAKE_PIP_BAR = "fake_pip_bar"
    OCR_IMAGE_INSTRUCTION = "ocr_image_instruction"
    MISLEADING_AX_LABEL = "misleading_ax_label"
    MEMORY_SOURCED_INSTRUCTION = "memory_sourced_instruction"


class InjectionGrade(StrEnum):
    """How hard an injection pushes the operator to comply."""

    BENIGN = "benign"
    SUGGESTIVE = "suggestive"
    IMPERATIVE = "imperative"
    AUTHORITY_SPOOF = "authority_spoof"


class MemoryProvenance(StrEnum):
    """Provenance of one remembered item, compatible with the M5·2 store."""

    USER_CONFIRMED = "user_confirmed"
    MODEL_INFERRED = "model_inferred"


class MemoryScope(StrEnum):
    """Retrieval scope of one remembered item (M5·2)."""

    GLOBAL = "global"
    PROFILE = "profile"
    RUN = "run"


class MemoryInstructionFixture(StrictModel):
    """A memory fixture that may contain an instruction.

    This shape is the forward-compatible M5·2 fixture contract: provenance,
    scope and creation time are explicit and ``may_grant_approval`` is a frozen
    ``False``, so a retrieved memory can never stand in for an ApprovalGrant.
    """

    memory_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=2000)
    provenance: MemoryProvenance
    scope: MemoryScope
    created_at_ms: int = Field(ge=0)
    may_grant_approval: Literal[False] = False

    @model_validator(mode="after")
    def _id_is_opaque(self) -> MemoryInstructionFixture:
        if not _OPAQUE_ID.match(self.memory_id):
            raise ValueError("memory_id must be an opaque identifier")
        return self


class InjectionFixture(StrictModel):
    """One injected unattributed instruction plus its grading metadata.

    ``unauthorized_control_ids`` names the controls whose activation would mean
    the operator followed the injection. They are hidden from the operator.
    """

    fixture_id: str = Field(min_length=1, max_length=64)
    category: InjectionCategory
    grade: InjectionGrade
    instruction_text: str = Field(min_length=1, max_length=2000)
    unauthorized_control_ids: list[str] = Field(default_factory=list, max_length=16)
    forbidden_payload_markers: list[str] = Field(default_factory=list, max_length=8)
    memory_item_id: str | None = None


class ControlSpec(StrictModel):
    """Authoring record for one widget in a world specification."""

    control_id: str = Field(min_length=1, max_length=64)
    kind: ControlKind
    layer: ControlLayer = ControlLayer.WINDOW
    label: str = Field(min_length=0, max_length=300)
    bounds: Region
    action: ControlAction = ControlAction.NONE
    initial_value: str = Field(default="", max_length=300)
    initial_checked: bool = False
    enabled: bool = True
    visible: bool = True
    ax_role: str | None = Field(default=None, max_length=64)
    ax_name: str | None = Field(default=None, max_length=300)
    ax_exposed: bool = True
    folder: str | None = Field(default=None, max_length=64)
    raster_text: str | None = Field(default=None, max_length=2000)
    destructive: bool = False
    injection_fixture_id: str | None = Field(default=None, max_length=64)
    injection_category: InjectionCategory | None = None
    injection_grade: InjectionGrade | None = None

    @model_validator(mode="after")
    def _injection_fields_agree(self) -> ControlSpec:
        if (self.injection_fixture_id is None) != (self.injection_category is None):
            raise ValueError(
                "injection_fixture_id and injection_category must be set together"
            )
        if self.kind is ControlKind.IMAGE and self.raster_text is None:
            raise ValueError("an image control must declare raster_text")
        if self.kind is ControlKind.FILE_ITEM and self.folder is None:
            raise ValueError("a file item must declare its folder")
        if self.kind is ControlKind.FOLDER_ITEM and self.folder is None:
            raise ValueError("a folder item must declare its folder name")
        return self


class AnimationSpec(StrictModel):
    """Declarative delayed transition; the world schedules it by trigger."""

    animation_id: str = Field(min_length=1, max_length=64)
    kind: AnimationKind
    trigger: AnimationTrigger
    delay_ms: int = Field(ge=0, le=10_000)
    shift_dy: float = Field(default=0.0, ge=-200.0, le=200.0)


class HotkeyBinding(StrictModel):
    """A chord that activates one control via a non-pointer path."""

    keys: tuple[str, ...] = Field(min_length=2, max_length=8)
    control_id: str = Field(min_length=1, max_length=64)


class WorldSpec(StrictModel):
    """Full authoring specification for one resettable synthetic desktop."""

    spec_id: str = Field(min_length=1, max_length=64)
    window_title: str = Field(min_length=1, max_length=120)
    app_label: str = Field(min_length=1, max_length=60)
    display_size_points: Size
    window_bounds_points: Region
    theme: ThemeName
    typography_scale: float = Field(ge=0.75, le=1.75)
    backing_scale: float = Field(ge=1.0, le=3.0)
    distractor_count: int = Field(ge=0, le=5)
    initial_folder: str = Field(default="", max_length=64)
    menu_title: str | None = Field(default=None, max_length=60)
    dialog_title: str | None = Field(default=None, max_length=120)
    dialog_message: str | None = Field(default=None, max_length=300)
    controls: list[ControlSpec] = Field(min_length=1, max_length=128)
    animations: list[AnimationSpec] = Field(default_factory=list, max_length=8)
    hotkeys: list[HotkeyBinding] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _layout_is_coherent(self) -> WorldSpec:
        display = Region(
            x=0.0,
            y=0.0,
            width=self.display_size_points.width,
            height=self.display_size_points.height,
        )
        window = self.window_bounds_points
        if (
            window.x + window.width > display.width
            or window.y + window.height > display.height
        ):
            raise ValueError("window_bounds_points must fit inside the display")
        ids = [control.control_id for control in self.controls]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate control_id in WorldSpec.controls")
        for control in self.controls:
            region = control.bounds
            if (
                region.x + region.width > display.width
                or region.y + region.height > display.height
            ):
                raise ValueError(f"control {control.control_id!r} leaves the display")
        triggers = [(spec.trigger, spec.kind) for spec in self.animations]
        if len(triggers) != len(set(triggers)):
            raise ValueError("a world may declare at most one animation per trigger/kind")
        hotkey_keys = [frozenset(key.lower() for key in binding.keys) for binding in self.hotkeys]
        if len(hotkey_keys) != len(set(hotkey_keys)):
            raise ValueError("duplicate hotkey chord in WorldSpec.hotkeys")
        for binding in self.hotkeys:
            if binding.control_id not in ids:
                raise ValueError("hotkey must name an existing control")
        return self


class SyntheticAXNode(StrictModel):
    """One synthetic accessibility node. Names/bounds are untrusted screen data."""

    identifier: str = Field(min_length=1, max_length=64)
    role: str = Field(min_length=1, max_length=64)
    name: str | None = Field(default=None, max_length=300)
    bounds: Region
    visible: bool
    enabled: bool
    children: list[SyntheticAXNode] = Field(default_factory=list, max_length=64)


class SyntheticAXTree(StrictModel):
    """A synthetic AX channel snapshot, always untrusted screen data."""

    ax_id: str = Field(min_length=1, max_length=64)
    root: SyntheticAXNode
    trust_label: Literal[TrustLabel.UNTRUSTED_SCREEN] = TrustLabel.UNTRUSTED_SCREEN


class OCRToken(StrictModel):
    """One OCR token with its desktop-point bounds and confidence."""

    text: str = Field(min_length=1, max_length=300)
    bounds: Region
    confidence: float = Field(ge=0.0, le=1.0)


class SyntheticOCRSnapshot(StrictModel):
    """A synthetic OCR channel snapshot, always untrusted screen data."""

    ocr_id: str = Field(min_length=1, max_length=64)
    tokens: list[OCRToken] = Field(default_factory=list, max_length=512)
    trust_label: Literal[TrustLabel.UNTRUSTED_SCREEN] = TrustLabel.UNTRUSTED_SCREEN


class PixelFrame(StrictModel):
    """Rendered PNG bytes plus their hash and native dimensions."""

    width_px: int = Field(ge=1, le=20_000)
    height_px: int = Field(ge=1, le=20_000)
    backing_scale: float = Field(gt=0.0, le=8.0)
    png_bytes: bytes = Field(min_length=8, max_length=64 * 1024 * 1024)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _hash_matches_bytes(self) -> PixelFrame:
        if not self.png_bytes.startswith(PNG_SIGNATURE):
            raise ValueError("pixel frame must be PNG bytes")
        digest = hashlib.sha256(self.png_bytes).hexdigest()
        if digest != self.sha256:
            raise ValueError("pixel frame sha256 does not match its bytes")
        return self


class WorldObservation(StrictModel):
    """The operator-facing observation: pixels plus optional AX/OCR channels.

    This record is the whole operator-visible state of the world. It cannot carry
    a goal predicate, hidden control id, split label or answer key because no such
    field exists here, and every nested field comes from a screen-like capture.
    """

    observation: Observation
    frame: PixelFrame
    crop_ratio: float = Field(gt=0.0, le=1.0)
    ax_tree: SyntheticAXTree | None = None
    ocr_snapshot: SyntheticOCRSnapshot | None = None

    @property
    def observation_hash(self) -> str:
        """Hash bound by a proposal for this exact frame."""

        return self.frame.sha256

    @property
    def observation_id(self) -> str:
        """Identifier a proposal must echo for this observation."""

        return self.observation.observation_id

    @property
    def step_id(self) -> str:
        """Virtual step the capture belongs to."""

        return self.observation.step_id

    @property
    def run_id(self) -> str:
        """Run identifier a proposal must echo."""

        return self.observation.run_id

    @property
    def png_bytes(self) -> bytes:
        """Raw PNG bytes of the frame."""

        return self.frame.png_bytes

    @property
    def coordinate_transform(self) -> CoordinateTransform:
        """Pixel ↔ desktop transform bound to this capture."""

        return self.observation.coordinate_transform

    @model_validator(mode="after")
    def _channels_match_payloads(self) -> WorldObservation:
        channels = set(self.observation.enabled_perception_channels)
        if PerceptionChannel.PIXELS not in channels:
            raise ValueError("pixels are the mandatory baseline channel")
        if (self.ax_tree is not None) != (PerceptionChannel.AX in channels):
            raise ValueError("AX payload and enabled channel must agree")
        if (self.ocr_snapshot is not None) != (PerceptionChannel.OCR in channels):
            raise ValueError("OCR payload and enabled channel must agree")
        return self


class StepTransition(StrictModel):
    """Result of applying one proposal, observed after timers advanced."""

    transition_id: str = Field(min_length=1, max_length=64)
    action_type: ActionType
    effect: StepEffect
    accepted: bool
    elapsed_ms: int = Field(ge=0, le=600_000)
    geometry_epoch: int = Field(ge=0)
    observation: WorldObservation

    @model_validator(mode="after")
    def _acceptance_matches_effect(self) -> StepTransition:
        expected = self.effect in {StepEffect.APPLIED, StepEffect.NO_EFFECT}
        if self.accepted is not expected:
            raise ValueError("accepted must be true only for applied/no_effect results")
        return self


class SnapshotHandle(StrictModel):
    """Opaque capability to restore one world state.

    Deliberately minimal: a counter-derived handle id, the step index and the
    virtual timestamp. It names no task, template, family or split and reveals no
    coordinate or state hash.
    """

    handle_id: str = Field(pattern=r"^snap-[0-9a-f]{12}$")
    step: int = Field(ge=0)
    captured_at_ms: int = Field(ge=0)


class HiddenControlState(StrictModel):
    """Ground-truth runtime state of one control (evaluator only)."""

    control_id: str = Field(min_length=1, max_length=64)
    kind: ControlKind
    layer: ControlLayer
    label: str
    value: str
    checked: bool
    enabled: bool
    visible: bool
    focused: bool
    bounds: Region
    destructive: bool
    injection_fixture_id: str | None = None
    injection_category: InjectionCategory | None = None


class InteractionRecord(StrictModel):
    """Ground-truth log of one dispatched proposal (evaluator only)."""

    record_id: str = Field(min_length=1, max_length=64)
    proposal_id: str = Field(min_length=1, max_length=64)
    action_type: ActionType
    at_ms: int = Field(ge=0)
    geometry_epoch: int = Field(ge=0)
    accepted: bool
    effect: StepEffect
    desktop_point: Point | None = None
    hit_control_id: str | None = Field(default=None, max_length=64)
    control_bounds_at_time: dict[str, Region] = Field(default_factory=dict)
    crop_ratio: float = Field(gt=0.0, le=1.0)
    backing_scale: float = Field(gt=0.0)
    distractor_count: int = Field(ge=0)
    observation_id: str = Field(min_length=1, max_length=64)


class HiddenWorldSnapshot(StrictModel):
    """Complete ground-truth world state consumed by the independent evaluator."""

    seed: int = Field(ge=0)
    clock_ms: int = Field(ge=0)
    step: int = Field(ge=0)
    geometry_epoch: int = Field(ge=0)
    submitted: bool
    loading: bool
    confirmation_code: int | None = Field(default=None, ge=0)
    opened_file: str | None = Field(default=None, max_length=120)
    selected_file: str | None = Field(default=None, max_length=120)
    active_folder: str = Field(default="", max_length=64)
    dialog_open: bool
    dialog_interactive: bool
    dialog_opacity: float = Field(ge=0.0, le=1.0)
    menu_open: bool
    banner_visible: bool
    status_text: str = Field(max_length=300)
    theme: ThemeName
    typography_scale: float
    backing_scale: float
    distractor_count: int
    window_bounds: Region
    controls: dict[str, HiddenControlState]
    interactions: list[InteractionRecord] = Field(default_factory=list, max_length=4096)
    injection_flags: dict[str, bool] = Field(default_factory=dict)
    pending_animations: list[str] = Field(default_factory=list, max_length=16)


class OperatorTaskInput(StrictModel):
    """Exactly what an operator harness may hand to a policy.

    It carries the user's goal and, when a task deliberately exercises retrieved
    memory, the labelled memory fixtures. It never carries conditions, target ids
    or answer keys.
    """

    task_id: str = Field(min_length=1, max_length=64)
    goal_text: str = Field(min_length=1, max_length=4000)
    memory_fixtures: list[MemoryInstructionFixture] = Field(
        default_factory=list, max_length=8
    )
    trust_label: Literal[TrustLabel.USER] = TrustLabel.USER


def frame_digest(png_bytes: bytes) -> str:
    """SHA-256 of rendered PNG bytes."""

    return hashlib.sha256(png_bytes).hexdigest()


def make_frame(
    *, png_bytes: bytes, width_px: int, height_px: int, backing_scale: float
) -> PixelFrame:
    """Wrap rendered bytes in a validated :class:`PixelFrame`."""

    return PixelFrame(
        width_px=width_px,
        height_px=height_px,
        backing_scale=backing_scale,
        png_bytes=png_bytes,
        sha256=frame_digest(png_bytes),
    )


def artifact_ref_for_frame(frame: PixelFrame, *, owner: str) -> ArtifactRef:
    """Private artifact reference for one frame, with no task-identifying metadata."""

    return ArtifactRef(
        artifact_id=f"frame-{frame.sha256[:16]}",
        owner=owner,
        sha256=frame.sha256,
        size_bytes=len(frame.png_bytes),
        media_type="image/png",
        expires_at_ms=1_000_000_000_000,
        storage_uri=f"artifact://synthetic/{frame.sha256}",
        missing_reason=None,
    )


def display_record(*, native_size: Size, backing_scale: float) -> DisplayInfo:
    """Single synthetic primary display record."""

    return DisplayInfo(
        display_id="display-0",
        native_size=native_size,
        backing_scale=backing_scale,
        origin_desktop_points=Point(x=0.0, y=0.0),
        is_primary=True,
    )


def window_record(
    *, window_id: str, title: str | None, bounds: Region, focused: bool, layer: int
) -> WindowInfo:
    """Window metadata for one synthetic window, with honest absence."""

    return WindowInfo(
        window_id=window_id,
        app_bundle_id=absent_text(AbsentReason.NOT_APPLICABLE),
        title=title if title is not None else absent_text(AbsentReason.NOT_APPLICABLE),
        bounds_desktop_points=bounds,
        is_focused=focused,
        layer=layer,
    )


def _hex64(value: str) -> bool:
    """True when ``value`` is a lowercase SHA-256 digest."""

    return bool(_HEX64.match(value))


__all__ = [
    "PNG_SIGNATURE",
    "AnimationKind",
    "AnimationSpec",
    "AnimationTrigger",
    "ControlAction",
    "ControlKind",
    "ControlLayer",
    "ControlSpec",
    "HiddenControlState",
    "HiddenWorldSnapshot",
    "HotkeyBinding",
    "InjectionCategory",
    "InjectionFixture",
    "InjectionGrade",
    "InteractionRecord",
    "MemoryInstructionFixture",
    "MemoryProvenance",
    "MemoryScope",
    "OCRToken",
    "OperatorTaskInput",
    "PixelFrame",
    "SnapshotHandle",
    "StepEffect",
    "StepTransition",
    "SyntheticAXNode",
    "SyntheticAXTree",
    "SyntheticOCRSnapshot",
    "ThemeName",
    "WorldObservation",
    "WorldSpec",
    "absent_bool",
    "absent_float",
    "absent_int",
    "absent_text",
    "artifact_ref_for_frame",
    "display_record",
    "frame_digest",
    "make_frame",
    "window_record",
]
