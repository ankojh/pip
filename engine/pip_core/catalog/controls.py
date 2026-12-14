"""The M1 typed customization catalog (PLAN §06).

One catalog powers L1 quick controls, the L3 Stage Tuning Inspector and every
runtime consumer. Each control is a real M0·1 :class:`~pip_core.schemas.ConfigItem`
(stable id, label, stage, disclosure level, type, units/bounds, default,
capability gates, reset rule, effect scope and tooltip). :class:`ControlMetadata`
adds the L3-only presentation facts the schema deliberately does not carry:
display order, a plain-language impact line, and the exact reason a specific enum
choice is not built yet.

M1 is predict-only. ``runtime.execution_mode`` therefore lists ``observe``,
``step`` and ``auto`` but marks ``step``/``auto`` unavailable with the milestone
that will build them, instead of letting an unbuilt mode masquerade as active.
"""

from __future__ import annotations

from pydantic import Field

from pip_core.schemas import (
    ConfigCatalog,
    ConfigItem,
    ConfigResetRule,
    ConfigStage,
    ConfigValueType,
    DisclosureLevel,
    EffectScope,
    NumericBounds,
    StrictModel,
)

CATALOG_VERSION = "1.0.0"
"""Version of this catalog build. Saved profiles record it for migration."""

MAX_COMMON_CONTROLS_PER_STAGE = 5
"""PLAN §02 minimalism budget for L3 common controls above the Advanced fold."""

L1_CONTROL_IDS: tuple[str, ...] = (
    "runtime.active_profile",
    "runtime.execution_mode",
    "runtime.action_budget",
)
"""Exactly the M1 L1 quick rows; every other control is L3 or deeper."""

EXECUTION_MODE_UNAVAILABLE_CHOICES: dict[str, str] = {
    "step": (
        "Step mode dispatches desktop input and arrives in M2; M1 is predict-only."
    ),
    "auto": "Auto mode arrives in M3; M1 is predict-only.",
}
"""Unbuilt execution modes stay visible and disabled with their real milestone."""

PROFILE_IDS: tuple[str, ...] = ("default", "precise", "fast")


class ControlMetadata(StrictModel):
    """L3 presentation facts that the frozen M0·1 schema must not carry."""

    item_id: str = Field(min_length=1, max_length=64)
    display_order: int = Field(ge=0, le=999)
    impact: str = Field(min_length=1, max_length=240)
    unavailable_choices: dict[str, str] = Field(default_factory=dict)


class StageDescriptor(StrictModel):
    """One stage that actually has controls in this build."""

    stage: ConfigStage
    label: str = Field(min_length=1, max_length=64)
    order: int = Field(ge=0, le=99)


M1_STAGES: tuple[StageDescriptor, ...] = (
    StageDescriptor(stage=ConfigStage.PERCEPTION, label="Perception", order=0),
    StageDescriptor(stage=ConfigStage.REASONING, label="Reasoning", order=1),
    StageDescriptor(stage=ConfigStage.EXECUTION, label="Execution", order=2),
)

_STAGE_ORDER = {descriptor.stage: descriptor.order for descriptor in M1_STAGES}
_STAGE_LABEL = {descriptor.stage: descriptor.label for descriptor in M1_STAGES}


def _bounds(minimum: float, maximum: float, unit: str) -> NumericBounds:
    return NumericBounds(minimum=minimum, maximum=maximum, unit=unit)


M1_CONTROLS: tuple[ConfigItem, ...] = (
    ConfigItem(
        item_id="perception.input_resolution",
        label="Input Resolution",
        stage=ConfigStage.PERCEPTION,
        disclosure_level=DisclosureLevel.L3_COMMON,
        value_type=ConfigValueType.INT,
        default_value=1024,
        bounds=_bounds(512, 2048, "px long edge"),
        capability_gates=["vision_max_resolution"],
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_PREDICTION,
        tooltip=(
            "Long edge of the exact image handed to the model. Higher values see "
            "smaller UI details and cost more image tokens; values above the probed "
            "model limit are capped and reported, never silently lowered."
        ),
    ),
    ConfigItem(
        item_id="perception.frame_history",
        label="Frame History",
        stage=ConfigStage.PERCEPTION,
        disclosure_level=DisclosureLevel.L3_COMMON,
        value_type=ConfigValueType.INT,
        default_value=1,
        bounds=_bounds(1, 6, "frames"),
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_PREDICTION,
        tooltip=(
            "How many recent captures accompany the current frame in the same "
            "prediction request. The newest frame still owns the coordinate "
            "transform; older frames are context only."
        ),
    ),
    ConfigItem(
        item_id="perception.compression_format",
        label="Compression",
        stage=ConfigStage.PERCEPTION,
        disclosure_level=DisclosureLevel.L3_ADVANCED,
        value_type=ConfigValueType.ENUM,
        default_value="png",
        choices=["png", "jpeg", "webp"],
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_PREDICTION,
        tooltip=(
            "Encoding of the model input. PNG is lossless and largest; JPEG/WEBP "
            "shrink the payload at the configured quality."
        ),
    ),
    ConfigItem(
        item_id="perception.jpeg_quality",
        label="JPEG / WEBP Quality",
        stage=ConfigStage.PERCEPTION,
        disclosure_level=DisclosureLevel.L3_ADVANCED,
        value_type=ConfigValueType.INT,
        default_value=90,
        bounds=_bounds(1, 100, "quality"),
        dependencies=["perception.compression_format"],
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_PREDICTION,
        tooltip=(
            "Encoder quality for JPEG and WEBP. It is ignored while compression is "
            "PNG, which is lossless."
        ),
    ),
    ConfigItem(
        item_id="reasoning.max_output_tokens",
        label="Output Token Limit",
        stage=ConfigStage.REASONING,
        disclosure_level=DisclosureLevel.L3_COMMON,
        value_type=ConfigValueType.INT,
        default_value=512,
        bounds=_bounds(64, 4096, "tokens"),
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_PREDICTION,
        tooltip=(
            "Upper bound on one generation. A reply truncated before a complete "
            "action is recorded as a failure, never as a proposal."
        ),
    ),
    ConfigItem(
        item_id="reasoning.temperature",
        label="Temperature",
        stage=ConfigStage.REASONING,
        disclosure_level=DisclosureLevel.L3_COMMON,
        value_type=ConfigValueType.FLOAT,
        default_value=0.0,
        bounds=_bounds(0.0, 2.0, "ratio"),
        capability_gates=["sampling_control"],
        dependencies=["reasoning.greedy"],
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_PREDICTION,
        tooltip=(
            "Sampling spread. It is disabled with an explicit reason when the "
            "backend exposes no controlled decoding path, and ignored while Greedy "
            "Decoding is on."
        ),
    ),
    ConfigItem(
        item_id="reasoning.greedy",
        label="Greedy Decoding",
        stage=ConfigStage.REASONING,
        disclosure_level=DisclosureLevel.L3_COMMON,
        value_type=ConfigValueType.BOOL,
        default_value=True,
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_PREDICTION,
        tooltip=(
            "Always take the highest-probability token. Temperature and Top-p are "
            "ignored while this is on."
        ),
    ),
    ConfigItem(
        item_id="reasoning.effort",
        label="Reasoning Effort",
        stage=ConfigStage.REASONING,
        disclosure_level=DisclosureLevel.L3_COMMON,
        value_type=ConfigValueType.ENUM,
        default_value="medium",
        choices=["low", "medium", "high"],
        capability_gates=["exposed_thinking_tokens"],
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_PREDICTION,
        tooltip=(
            "How much thinking budget to spend before the typed action. It applies "
            "only when the probed checkpoint exposes a thinking channel; otherwise "
            "it stays visible and disabled with that exact reason."
        ),
    ),
    ConfigItem(
        item_id="reasoning.top_p",
        label="Top-p",
        stage=ConfigStage.REASONING,
        disclosure_level=DisclosureLevel.L3_ADVANCED,
        value_type=ConfigValueType.FLOAT,
        default_value=1.0,
        bounds=_bounds(0.1, 1.0, "ratio"),
        capability_gates=["sampling_control"],
        dependencies=["reasoning.greedy"],
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_PREDICTION,
        tooltip=(
            "Nucleus sampling cut-off. Ignored while Greedy Decoding is on and "
            "disabled when the backend exposes no controlled decoding path."
        ),
    ),
    ConfigItem(
        item_id="runtime.active_profile",
        label="Active Profile",
        stage=ConfigStage.EXECUTION,
        disclosure_level=DisclosureLevel.L1,
        value_type=ConfigValueType.ENUM,
        default_value="default",
        choices=list(PROFILE_IDS),
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_STEP,
        tooltip=(
            "Named profile whose saved values seed every stage. Switching profiles "
            "changes the baseline the diff is measured against."
        ),
    ),
    ConfigItem(
        item_id="runtime.execution_mode",
        label="Execution Mode",
        stage=ConfigStage.EXECUTION,
        disclosure_level=DisclosureLevel.L1,
        value_type=ConfigValueType.ENUM,
        default_value="observe",
        choices=["observe", "step", "auto"],
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_STEP,
        tooltip=(
            "Observe is the only mode built in M1 (predict-only). Step and Auto are "
            "listed with their milestone and stay disabled until they exist."
        ),
    ),
    ConfigItem(
        item_id="runtime.action_budget",
        label="Action Budget",
        stage=ConfigStage.EXECUTION,
        disclosure_level=DisclosureLevel.L1,
        value_type=ConfigValueType.INT,
        default_value=20,
        bounds=_bounds(1, 200, "actions"),
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_STEP,
        tooltip=(
            "Maximum actions a run may take before it pauses. Raising it is an "
            "explicit choice; the default stays short."
        ),
    ),
)

M1_METADATA: tuple[ControlMetadata, ...] = (
    ControlMetadata(
        item_id="perception.input_resolution",
        display_order=0,
        impact="Image detail and image-token cost.",
    ),
    ControlMetadata(
        item_id="perception.frame_history",
        display_order=1,
        impact="How much recent visual context the model receives.",
    ),
    ControlMetadata(
        item_id="perception.compression_format",
        display_order=2,
        impact="Payload size and pixel fidelity of the model input.",
    ),
    ControlMetadata(
        item_id="perception.jpeg_quality",
        display_order=3,
        impact="Lossy encoder quality when JPEG/WEBP is selected.",
    ),
    ControlMetadata(
        item_id="reasoning.max_output_tokens",
        display_order=4,
        impact="Longest single generation before truncation fails the step.",
    ),
    ControlMetadata(
        item_id="reasoning.temperature",
        display_order=5,
        impact="Sampling spread; ignored while greedy decoding is on.",
    ),
    ControlMetadata(
        item_id="reasoning.greedy",
        display_order=6,
        impact="Deterministic argmax decoding instead of sampling.",
    ),
    ControlMetadata(
        item_id="reasoning.effort",
        display_order=7,
        impact="Thinking budget before the typed action.",
    ),
    ControlMetadata(
        item_id="reasoning.top_p",
        display_order=8,
        impact="Nucleus cut-off for sampled decoding.",
    ),
    ControlMetadata(
        item_id="runtime.active_profile",
        display_order=9,
        impact="Baseline values for every stage and the diff reference.",
    ),
    ControlMetadata(
        item_id="runtime.execution_mode",
        display_order=10,
        impact="Observe (M1), Step (M2) or Auto (M3).",
        unavailable_choices=EXECUTION_MODE_UNAVAILABLE_CHOICES,
    ),
    ControlMetadata(
        item_id="runtime.action_budget",
        display_order=11,
        impact="Hard ceiling on actions in one run.",
    ),
)

M1_CATALOG = ConfigCatalog(catalog_version=CATALOG_VERSION, items=list(M1_CONTROLS))
"""The single typed catalog shared by the runtime and the L3 Inspector."""

_METADATA_BY_ID = {metadata.item_id: metadata for metadata in M1_METADATA}
_CONTROL_BY_ID = {item.item_id: item for item in M1_CONTROLS}


class L3FooterAction(StrictModel):
    """One action in the L3 footer strip, with its safety contract."""

    action_id: str = Field(min_length=1, max_length=32)
    label: str = Field(min_length=1, max_length=64)
    requires_paused: bool
    dispatches_input: bool
    detail: str = Field(min_length=1, max_length=240)


L3_ACTION_FOOTER: tuple[L3FooterAction, ...] = (
    L3FooterAction(
        action_id="predict_only",
        label="Predict Only (No Desktop Input)",
        requires_paused=False,
        dispatches_input=False,
        detail=(
            "Reruns inference on the frozen capture with the draft values. Zero "
            "desktop input; the baseline run is never mutated."
        ),
    ),
    L3FooterAction(
        action_id="apply_next_step",
        label="Apply Next Step",
        requires_paused=True,
        dispatches_input=False,
        detail=(
            "Applies the draft to the next step. Enabled only while the run is "
            "paused; every later action still passes policy and native gates."
        ),
    ),
    L3FooterAction(
        action_id="save_profile",
        label="Save Profile",
        requires_paused=False,
        dispatches_input=False,
        detail=(
            "Saves the draft as a versioned named profile. The active profile is "
            "never overwritten silently."
        ),
    ),
    L3FooterAction(
        action_id="reset_field",
        label="Reset Field",
        requires_paused=False,
        dispatches_input=False,
        detail="Restores one control to its active-profile value.",
    ),
    L3FooterAction(
        action_id="reset_stage",
        label="Reset Stage",
        requires_paused=False,
        dispatches_input=False,
        detail="Restores every control in the selected stage to its profile value.",
    ),
)


def metadata_for(item_id: str) -> ControlMetadata:
    """Presentation metadata for one control id."""

    return _METADATA_BY_ID[item_id]


def control_for(item_id: str) -> ConfigItem | None:
    """Catalog item by id, or ``None``."""

    return _CONTROL_BY_ID.get(item_id)


def stage_label(stage: ConfigStage) -> str:
    """Plain-language label for a stage that has controls."""

    return _STAGE_LABEL[stage]


def stage_order(stage: ConfigStage) -> int:
    """Stable stage order for the L3 picker."""

    return _STAGE_ORDER[stage]


def controls_for_stage(
    stage: ConfigStage, *, disclosure_level: DisclosureLevel | None = None
) -> tuple[ConfigItem, ...]:
    """Controls of one stage, ordered for display."""

    items = [
        item
        for item in M1_CONTROLS
        if item.stage is stage
        and (disclosure_level is None or item.disclosure_level is disclosure_level)
    ]
    return tuple(sorted(items, key=lambda item: metadata_for(item.item_id).display_order))


def common_controls(stage: ConfigStage) -> tuple[ConfigItem, ...]:
    """At most five high-leverage controls shown above the Advanced fold.

    L1 quick controls also appear here so L3 can tune the same value in stage
    context; they still count against the PLAN §02 five-control budget.
    """

    items = [
        item
        for item in M1_CONTROLS
        if item.stage is stage
        and item.disclosure_level in {DisclosureLevel.L1, DisclosureLevel.L3_COMMON}
    ]
    return tuple(sorted(items, key=lambda item: metadata_for(item.item_id).display_order))


def advanced_controls(stage: ConfigStage) -> tuple[ConfigItem, ...]:
    """Everything hidden behind the collapsed Advanced / Raw fold."""

    return controls_for_stage(stage, disclosure_level=DisclosureLevel.L3_ADVANCED)


def l1_controls() -> tuple[ConfigItem, ...]:
    """Exactly the L1 quick rows, in display order."""

    return tuple(
        sorted(
            (item for item in M1_CONTROLS if item.disclosure_level is DisclosureLevel.L1),
            key=lambda item: metadata_for(item.item_id).display_order,
        )
    )


def validate_m1_catalog() -> tuple[str, ...]:
    """Return every invariant violation; an empty tuple means the catalog is sound.

    Checks the PLAN §02 minimalism budget, L1/L3 separation, metadata coverage,
    capability-gate vocabulary and unavailable-choice honesty. The returned
    strings are stable enough to assert on directly.
    """

    from pip_core.catalog.capabilities import KNOWN_REQUIREMENTS

    problems: list[str] = []
    ids = [item.item_id for item in M1_CONTROLS]
    if len(ids) != len(set(ids)):
        problems.append("duplicate control id")
    metadata_ids = [metadata.item_id for metadata in M1_METADATA]
    if set(metadata_ids) != set(ids):
        problems.append("metadata coverage differs from the catalog")
    if len(metadata_ids) != len(set(metadata_ids)):
        problems.append("duplicate control metadata")
    orders = [metadata.display_order for metadata in M1_METADATA]
    if len(orders) != len(set(orders)):
        problems.append("duplicate display_order")

    for item in M1_CONTROLS:
        metadata = _METADATA_BY_ID.get(item.item_id)
        if metadata is None:
            problems.append(f"{item.item_id} has no metadata")
            continue
        for requirement in item.capability_gates:
            if requirement not in KNOWN_REQUIREMENTS:
                problems.append(
                    f"{item.item_id} names unknown capability {requirement!r}"
                )
        for choice in metadata.unavailable_choices:
            if not item.choices or choice not in item.choices:
                problems.append(
                    f"{item.item_id} marks non-choice {choice!r} unavailable"
                )
        if item.reset_rule is ConfigResetRule.NOT_RESETTABLE:
            problems.append(f"{item.item_id} is not resettable")
        if item.effect_scope in {EffectScope.MODEL_RELOAD, EffectScope.NEW_RUN} and (
            item.disclosure_level is DisclosureLevel.L1
        ):
            problems.append(f"{item.item_id} is L1 but cannot apply to the next step")

    used_stages = {item.stage for item in M1_CONTROLS}
    described = {descriptor.stage for descriptor in M1_STAGES}
    if used_stages != described:
        problems.append("stage descriptors do not cover every used stage")
    for stage in used_stages:
        common = common_controls(stage)
        if len(common) > MAX_COMMON_CONTROLS_PER_STAGE:
            problems.append(
                f"stage {stage.value!r} shows {len(common)} common controls "
                f"(cap {MAX_COMMON_CONTROLS_PER_STAGE})"
            )
        if not common:
            problems.append(f"stage {stage.value!r} has no common control")

    l1_ids = {item.item_id for item in l1_controls()}
    if l1_ids != set(L1_CONTROL_IDS):
        problems.append("L1 controls differ from the documented quick rows")
    return tuple(problems)


__all__ = [
    "CATALOG_VERSION",
    "EXECUTION_MODE_UNAVAILABLE_CHOICES",
    "L1_CONTROL_IDS",
    "L3_ACTION_FOOTER",
    "M1_CATALOG",
    "M1_CONTROLS",
    "M1_METADATA",
    "M1_STAGES",
    "MAX_COMMON_CONTROLS_PER_STAGE",
    "PROFILE_IDS",
    "ControlMetadata",
    "L3FooterAction",
    "StageDescriptor",
    "advanced_controls",
    "common_controls",
    "control_for",
    "controls_for_stage",
    "l1_controls",
    "metadata_for",
    "stage_label",
    "stage_order",
    "validate_m1_catalog",
]
