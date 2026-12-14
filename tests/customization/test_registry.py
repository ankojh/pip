"""Catalog registry invariants, L1/L3 separation and the Swift export document."""

from __future__ import annotations

import json

from pip_core.catalog import (
    CATALOG_DOCUMENT_SCHEMA_VERSION,
    CATALOG_VERSION,
    EXECUTION_MODE_UNAVAILABLE_CHOICES,
    L1_CONTROL_IDS,
    L3_ACTION_FOOTER,
    M1_CATALOG,
    M1_CONTROLS,
    M1_STAGES,
    MAX_COMMON_CONTROLS_PER_STAGE,
    PROFILE_IDS,
    advanced_controls,
    catalog_document,
    common_controls,
    controls_for_stage,
    export_catalog_json,
    l1_controls,
    metadata_for,
    validate_m1_catalog,
)
from pip_core.schemas import (
    ConfigResetRule,
    ConfigStage,
    ConfigValueType,
    DisclosureLevel,
    EffectScope,
)

EXPECTED_CONTROL_IDS = (
    "perception.input_resolution",
    "perception.frame_history",
    "perception.compression_format",
    "perception.jpeg_quality",
    "reasoning.max_output_tokens",
    "reasoning.temperature",
    "reasoning.greedy",
    "reasoning.effort",
    "reasoning.top_p",
    "runtime.active_profile",
    "runtime.execution_mode",
    "runtime.action_budget",
)


def test_catalog_passes_every_invariant() -> None:
    assert validate_m1_catalog() == ()
    assert M1_CATALOG.catalog_version == CATALOG_VERSION
    assert tuple(item.item_id for item in M1_CONTROLS) == EXPECTED_CONTROL_IDS


def test_every_control_is_typed_resettable_and_explained() -> None:
    for item in M1_CONTROLS:
        assert item.reset_rule is not ConfigResetRule.NOT_RESETTABLE
        assert item.tooltip
        assert item.effect_scope in {
            EffectScope.NEXT_PREDICTION,
            EffectScope.NEXT_STEP,
            EffectScope.MODEL_RELOAD,
            EffectScope.NEW_RUN,
        }
        if item.value_type in {ConfigValueType.INT, ConfigValueType.FLOAT}:
            assert item.bounds is not None
            assert isinstance(item.bounds.unit, str) and item.bounds.unit
        if item.value_type is ConfigValueType.ENUM:
            assert item.choices
        metadata = metadata_for(item.item_id)
        assert metadata.impact
        assert metadata.display_order >= 0


def test_stage_common_control_cap_is_five_and_l1_rows_are_exact() -> None:
    assert MAX_COMMON_CONTROLS_PER_STAGE == 5
    for descriptor in M1_STAGES:
        common = common_controls(descriptor.stage)
        assert 0 < len(common) <= MAX_COMMON_CONTROLS_PER_STAGE
        assert all(
            item.disclosure_level in {DisclosureLevel.L1, DisclosureLevel.L3_COMMON}
            for item in common
        )
    assert tuple(item.item_id for item in l1_controls()) == L1_CONTROL_IDS
    assert set(L1_CONTROL_IDS) == {
        "runtime.active_profile",
        "runtime.execution_mode",
        "runtime.action_budget",
    }


def test_advanced_fold_holds_only_deep_controls() -> None:
    perception_advanced = advanced_controls(ConfigStage.PERCEPTION)
    assert {item.item_id for item in perception_advanced} == {
        "perception.compression_format",
        "perception.jpeg_quality",
    }
    reasoning_advanced = advanced_controls(ConfigStage.REASONING)
    assert {item.item_id for item in reasoning_advanced} == {"reasoning.top_p"}
    assert advanced_controls(ConfigStage.EXECUTION) == ()
    for descriptor in M1_STAGES:
        assert controls_for_stage(descriptor.stage)
    assert controls_for_stage(ConfigStage.MEMORY) == ()


def test_perception_and_reasoning_controls_declare_real_units_and_bounds() -> None:
    resolution = M1_CATALOG.item("perception.input_resolution")
    assert resolution is not None and resolution.bounds is not None
    assert resolution.bounds.minimum == 512
    assert resolution.bounds.maximum == 2048
    assert resolution.bounds.unit == "px long edge"
    assert resolution.default_value == 1024
    history = M1_CATALOG.item("perception.frame_history")
    assert history is not None and history.bounds is not None
    assert (history.bounds.minimum, history.bounds.maximum) == (1, 6)
    tokens = M1_CATALOG.item("reasoning.max_output_tokens")
    assert tokens is not None and tokens.bounds is not None
    assert (tokens.bounds.minimum, tokens.bounds.maximum) == (64, 4096)


def test_execution_modes_are_honest_about_unbuilt_milestones() -> None:
    mode = M1_CATALOG.item("runtime.execution_mode")
    assert mode is not None
    assert mode.choices == ["observe", "step", "auto"]
    assert mode.default_value == "observe"
    assert mode.disclosure_level is DisclosureLevel.L1
    metadata = metadata_for("runtime.execution_mode")
    assert set(metadata.unavailable_choices) == {"step", "auto"}
    assert "M2" in EXECUTION_MODE_UNAVAILABLE_CHOICES["step"]
    assert "M3" in EXECUTION_MODE_UNAVAILABLE_CHOICES["auto"]
    assert metadata.unavailable_choices == EXECUTION_MODE_UNAVAILABLE_CHOICES


def test_capability_gated_controls_name_known_requirements() -> None:
    gates = {
        item.item_id: set(item.capability_gates)
        for item in M1_CONTROLS
        if item.capability_gates
    }
    assert gates == {
        "perception.input_resolution": {"vision_max_resolution"},
        "reasoning.temperature": {"sampling_control"},
        "reasoning.effort": {"exposed_thinking_tokens"},
        "reasoning.top_p": {"sampling_control"},
    }


def test_action_footer_separates_predict_apply_save_and_reset() -> None:
    ids = tuple(action.action_id for action in L3_ACTION_FOOTER)
    assert ids == (
        "predict_only",
        "apply_next_step",
        "save_profile",
        "reset_field",
        "reset_stage",
    )
    by_id = {action.action_id: action for action in L3_ACTION_FOOTER}
    assert by_id["predict_only"].label == "Predict Only (No Desktop Input)"
    assert by_id["predict_only"].requires_paused is False
    assert by_id["apply_next_step"].requires_paused is True
    assert by_id["save_profile"].requires_paused is False
    assert all(action.dispatches_input is False for action in L3_ACTION_FOOTER)


def test_export_document_carries_every_control_and_stage_count() -> None:
    document = catalog_document()
    assert document["schema_version"] == CATALOG_DOCUMENT_SCHEMA_VERSION
    assert document["catalog_version"] == CATALOG_VERSION
    assert document["max_common_controls_per_stage"] == 5
    controls = document["controls"]
    assert isinstance(controls, list)
    assert [control["item_id"] for control in controls] == list(EXPECTED_CONTROL_IDS)
    orders = [control["display_order"] for control in controls]
    assert len(orders) == len(set(orders))
    stages = document["stages"]
    assert isinstance(stages, list)
    assert {entry["stage"] for entry in stages} == {
        descriptor.stage.value for descriptor in M1_STAGES
    }
    for entry in stages:
        assert entry["common_count"] <= 5
        assert entry["common_count"] + entry["advanced_count"] > 0
    profiles = document["profiles"]
    assert isinstance(profiles, list)
    assert {profile["profile_id"] for profile in profiles} == set(PROFILE_IDS)
    footer = document["action_footer"]
    assert isinstance(footer, list)
    assert [action["action_id"] for action in footer] == [
        action.action_id for action in L3_ACTION_FOOTER
    ]


def test_export_json_is_canonical_and_round_trips() -> None:
    text = export_catalog_json()
    parsed = json.loads(text)
    assert parsed == catalog_document()
    assert text == json.dumps(parsed, sort_keys=True, indent=2)
    for control in parsed["controls"]:
        assert control["schema_version"] == "1.0"
        assert control["value_type"] in {member.value for member in ConfigValueType}
        assert control["disclosure_level"] in {
            member.value for member in DisclosureLevel
        }
        assert control["effect_scope"] in {member.value for member in EffectScope}
        assert isinstance(control["unavailable_choices"], dict)
        assert control["impact"]
