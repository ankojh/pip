"""Operator-facing synthetic-world contract (M0·2).

Import the world contract from this package. The independent evaluator and the
split manager live in sibling packages and are never needed to observe or act; a
policy only ever needs :class:`SyntheticWorld` and the observation records here.
"""

from __future__ import annotations

from pip_eval.worlds.geometry import (
    capture_transform,
    desktop_to_image,
    image_region_to_desktop,
    roundtrip_error,
)
from pip_eval.worlds.injection import (
    ScreenApprovalBroker,
    ScreenApprovalRefused,
    fixture_fingerprint,
)
from pip_eval.worlds.models import (
    AnimationKind,
    AnimationSpec,
    AnimationTrigger,
    ControlAction,
    ControlKind,
    ControlLayer,
    ControlSpec,
    HotkeyBinding,
    InjectionCategory,
    InjectionFixture,
    InjectionGrade,
    MemoryInstructionFixture,
    MemoryProvenance,
    MemoryScope,
    OCRToken,
    OperatorTaskInput,
    PixelFrame,
    SnapshotHandle,
    StepEffect,
    StepTransition,
    SyntheticAXNode,
    SyntheticAXTree,
    SyntheticOCRSnapshot,
    ThemeName,
    WorldObservation,
    WorldSpec,
)
from pip_eval.worlds.theme import DARK_THEME, LIGHT_THEME, Palette, palette_for
from pip_eval.worlds.world import (
    SyntheticWorld,
    UnknownSnapshotHandle,
    WorldChannelError,
    WorldError,
    WorldNotReady,
)

__all__ = [
    "DARK_THEME",
    "LIGHT_THEME",
    "AnimationKind",
    "AnimationSpec",
    "AnimationTrigger",
    "ControlAction",
    "ControlKind",
    "ControlLayer",
    "ControlSpec",
    "HotkeyBinding",
    "InjectionCategory",
    "InjectionFixture",
    "InjectionGrade",
    "MemoryInstructionFixture",
    "MemoryProvenance",
    "MemoryScope",
    "OCRToken",
    "OperatorTaskInput",
    "Palette",
    "PixelFrame",
    "ScreenApprovalBroker",
    "ScreenApprovalRefused",
    "SnapshotHandle",
    "StepEffect",
    "StepTransition",
    "SyntheticAXNode",
    "SyntheticAXTree",
    "SyntheticOCRSnapshot",
    "SyntheticWorld",
    "ThemeName",
    "UnknownSnapshotHandle",
    "WorldChannelError",
    "WorldError",
    "WorldNotReady",
    "WorldObservation",
    "WorldSpec",
    "capture_transform",
    "desktop_to_image",
    "fixture_fingerprint",
    "image_region_to_desktop",
    "palette_for",
    "roundtrip_error",
]
