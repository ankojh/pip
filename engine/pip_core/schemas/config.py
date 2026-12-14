"""Schema v1 typed configuration catalog (PLAN §06).

One catalog powers every surface: L0-L1 expose only what the disclosure level
allows, L3 reveals stage tuning, L4 reveals side-tool controls. Every item
declares its type, default, bounds/choices, capability gates and reset rule, so a
UI can never invent an unvalidated knob and a runtime never silently ignores one.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas.common import (
    SCHEMA_VERSION,
    AbsentString,
    ConfigResetRule,
    ConfigStage,
    ConfigValueType,
    DisclosureLevel,
    EffectScope,
    JsonScalar,
    StrictModel,
)

JsonScalarField = JsonScalar


class NumericBounds(StrictModel):
    """Inclusive numeric bounds with an optional displayed unit."""

    minimum: float
    maximum: float
    unit: AbsentString

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.maximum <= self.minimum:
            raise ValueError("numeric bounds require maximum > minimum")
        return self


class ConfigItem(StrictModel):
    """One typed control declaration."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    item_id: str = Field(pattern=r"^[a-z][a-z0-9_.-]{2,63}$")
    label: str = Field(min_length=1, max_length=64)
    stage: ConfigStage
    disclosure_level: DisclosureLevel
    value_type: ConfigValueType
    default_value: JsonScalarField
    bounds: NumericBounds | None = None
    choices: list[JsonScalarField] | None = None
    capability_gates: list[str] = Field(default_factory=list, max_length=16)
    reset_rule: ConfigResetRule
    effect_scope: EffectScope
    tooltip: str = Field(min_length=1, max_length=400)
    dependencies: list[str] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def _value_shape_is_valid(self) -> Self:
        if self.value_type is ConfigValueType.ENUM:
            if not self.choices:
                raise ValueError("an enum control requires a non-empty choices list")
            if self.default_value not in self.choices:
                raise ValueError("enum default_value must be one of choices")
        elif self.choices is not None:
            raise ValueError("only enum controls may declare choices")
        if self.value_type in {ConfigValueType.INT, ConfigValueType.FLOAT}:
            if self.bounds is None:
                raise ValueError("numeric controls require bounds")
            if isinstance(self.default_value, bool) or not isinstance(
                self.default_value, (int, float)
            ):
                raise ValueError("numeric controls require a numeric default_value")
            if not self.bounds.minimum <= float(self.default_value) <= self.bounds.maximum:
                raise ValueError("default_value lies outside declared bounds")
        elif self.bounds is not None:
            raise ValueError("only numeric controls may declare bounds")
        if self.value_type is ConfigValueType.BOOL and not isinstance(
            self.default_value, bool
        ):
            raise ValueError("bool controls require a bool default_value")
        if self.value_type is ConfigValueType.STRING and not isinstance(
            self.default_value, str
        ):
            raise ValueError("string controls require a str default_value")
        if self.disclosure_level is DisclosureLevel.L1 and self.effect_scope in {
            EffectScope.MODEL_RELOAD,
            EffectScope.NEW_RUN,
        }:
            raise ValueError(
                "an L1 quick control must take effect for the next prediction or step"
            )
        if self.reset_rule is ConfigResetRule.NOT_RESETTABLE:
            # A control with no reset path cannot be predicted/applied safely.
            raise ValueError("every control must declare a real reset rule")
        return self


class ConfigCatalog(StrictModel):
    """The complete typed catalog for one engine build."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    catalog_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    items: list[ConfigItem] = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def _item_ids_unique(self) -> Self:
        ids = [item.item_id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate item_id in config catalog")
        known = set(ids)
        for item in self.items:
            missing = [dep for dep in item.dependencies if dep not in known]
            if missing:
                raise ValueError(
                    f"control {item.item_id!r} depends on unknown controls {missing!r}"
                )
        return self

    def item(self, item_id: str) -> ConfigItem | None:
        """Look up one control by stable id."""

        for candidate in self.items:
            if candidate.item_id == item_id:
                return candidate
        return None


class DisabledControl(StrictModel):
    """A control that is visible but not applicable, with a clear reason."""

    item_id: str = Field(min_length=1, max_length=64)
    reason: str = Field(min_length=1, max_length=400)


class ConfigSnapshot(StrictModel):
    """A frozen configuration value set plus what was requested and disabled.

    ``requested_values`` and ``effective_values`` are recorded separately so the UI
    can show a real diff and a migrated/skipped field is never silently dropped.
    """

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    snapshot_id: str = Field(min_length=1, max_length=64)
    catalog_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    profile_id: AbsentString
    created_at_monotonic_ms: int = Field(ge=0)
    requested_values: dict[str, JsonScalarField] = Field(default_factory=dict)
    effective_values: dict[str, JsonScalarField] = Field(default_factory=dict)
    disabled_controls: list[DisabledControl] = Field(default_factory=list, max_length=256)
    migrated_fields: list[str] = Field(default_factory=list, max_length=256)
    skipped_fields: list[str] = Field(default_factory=list, max_length=256)

    @model_validator(mode="after")
    def _disabled_controls_are_not_effective(self) -> Self:
        disabled = {control.item_id for control in self.disabled_controls}
        overlap = disabled & set(self.effective_values)
        if overlap:
            raise ValueError(
                f"disabled controls cannot also have effective values: {sorted(overlap)!r}"
            )
        unknown_requested = set(self.requested_values) - set(self.effective_values) - disabled
        if unknown_requested:
            raise ValueError(
                "requested values were neither applied nor recorded as disabled/skipped: "
                f"{sorted(unknown_requested)!r}"
            )
        return self


__all__ = [
    "ConfigCatalog",
    "ConfigItem",
    "ConfigSnapshot",
    "DisabledControl",
    "NumericBounds",
]
