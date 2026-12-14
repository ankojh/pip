"""Live draft diff and per-field / per-stage reset."""

from __future__ import annotations

import pytest

from pip_core.catalog import (
    M1_CATALOG,
    CatalogDraft,
    ControlValueError,
    compute_diff,
    profile_values,
)
from pip_core.schemas import (
    ConfigCatalog,
    ConfigItem,
    ConfigResetRule,
    ConfigStage,
    ConfigValueType,
    DisclosureLevel,
    EffectScope,
    NumericBounds,
)


def test_a_fresh_draft_matches_the_profile_exactly() -> None:
    draft = CatalogDraft(profile_values=profile_values("precise"), profile_id="precise")
    assert draft.is_modified is False
    assert draft.diff().changes == []
    assert draft.diff().baseline_profile_id == "precise"
    assert draft.values == draft.baseline_values


def test_setting_one_value_produces_a_typed_diff() -> None:
    draft = CatalogDraft(profile_values=profile_values("default"), profile_id="default")
    draft.set_value("perception.frame_history", 4)
    diff = draft.diff()
    assert diff.is_modified is True
    assert diff.modified_count == 1
    assert diff.modified_ids == ("perception.frame_history",)
    assert diff.by_stage == {ConfigStage.PERCEPTION: 1}
    change = diff.changes[0]
    assert change.before == 1
    assert change.after == 4
    assert change.effect_scope is EffectScope.NEXT_PREDICTION
    assert "Frame History: 1 frames -> 4 frames" in draft.preview(
        "perception.frame_history"
    )


def test_reset_field_restores_the_profile_value() -> None:
    draft = CatalogDraft(profile_values=profile_values("precise"), profile_id="precise")
    draft.set_value("reasoning.effort", "low")
    draft.set_value("perception.input_resolution", 512)
    assert draft.modified_count == 2
    restored = draft.reset_field("reasoning.effort")
    assert restored == "high"
    assert draft.diff().modified_ids == ("perception.input_resolution",)
    draft.reset_field("perception.input_resolution")
    assert draft.is_modified is False


def test_reset_stage_only_touches_that_stage() -> None:
    draft = CatalogDraft(profile_values=profile_values("default"), profile_id="default")
    draft.set_value("perception.frame_history", 5)
    draft.set_value("perception.compression_format", "jpeg")
    draft.set_value("reasoning.effort", "high")
    reset = draft.reset_stage(ConfigStage.PERCEPTION)
    assert set(reset) == {
        "perception.input_resolution",
        "perception.frame_history",
        "perception.compression_format",
        "perception.jpeg_quality",
    }
    assert draft.diff().modified_ids == ("reasoning.effort",)
    draft.reset_stage(ConfigStage.REASONING)
    assert draft.is_modified is False


def test_reset_all_discards_the_whole_draft() -> None:
    draft = CatalogDraft()
    draft.set_value("runtime.action_budget", 40)
    assert draft.is_modified is True
    draft.reset_all()
    assert draft.is_modified is False


def test_reset_to_default_uses_the_catalog_default_not_the_profile() -> None:
    """A ``reset_to_default`` control resets to its default, even if the profile
    overrode it — so the draft then differs from the profile and the diff says so."""

    catalog = ConfigCatalog(
        catalog_version="9.9.9",
        items=[
            ConfigItem(
                item_id="perception.test_default",
                label="Test Default",
                stage=ConfigStage.PERCEPTION,
                disclosure_level=DisclosureLevel.L3_COMMON,
                value_type=ConfigValueType.INT,
                default_value=10,
                bounds=NumericBounds(minimum=1, maximum=100, unit="units"),
                reset_rule=ConfigResetRule.RESET_TO_DEFAULT,
                effect_scope=EffectScope.NEXT_PREDICTION,
                tooltip="A test control that resets to its catalog default.",
            )
        ],
    )
    draft = CatalogDraft(
        catalog,
        profile_values={"perception.test_default": 42},
        profile_id="test",
    )
    assert draft.value("perception.test_default") == 42
    assert draft.reset_field("perception.test_default") == 10
    diff = draft.diff()
    assert diff.is_modified is True
    assert diff.changes[0].before == 42
    assert diff.changes[0].after == 10


def test_compute_diff_rejects_invalid_candidates() -> None:
    with pytest.raises(ControlValueError):
        compute_diff(M1_CATALOG, {}, {"perception.input_resolution": 1})


def test_unknown_control_ids_are_rejected() -> None:
    draft = CatalogDraft()
    with pytest.raises(KeyError):
        draft.set_value("perception.nope", 1)
    with pytest.raises(KeyError):
        draft.reset_field("perception.nope")
    with pytest.raises(KeyError):
        draft.preview("perception.nope")
