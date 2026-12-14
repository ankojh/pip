"""Typed live diff and reset for L3 stage tuning.

A draft never mutates the active profile. :class:`CatalogDraft` holds the draft
values, computes a real :class:`ConfigDiff` against the profile baseline, and
supports per-field and per-stage reset with the control's declared reset rule
(``reset_to_profile`` or ``reset_to_default``). The diff carries the before and
after value of every changed field so the L3 badge and preview can never claim a
change the runtime would not see.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import Field

from pip_core.catalog.controls import M1_CATALOG
from pip_core.catalog.values import baseline_values, coerce_value, format_value
from pip_core.schemas import (
    ConfigCatalog,
    ConfigResetRule,
    ConfigStage,
    DisclosureLevel,
    EffectScope,
    JsonScalar,
    StrictModel,
)


class ConfigChange(StrictModel):
    """One field's before/after pair in a draft diff."""

    item_id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=64)
    stage: ConfigStage
    disclosure_level: DisclosureLevel
    effect_scope: EffectScope
    reset_rule: ConfigResetRule
    before: JsonScalar
    after: JsonScalar

    @property
    def summary(self) -> str:
        """Plain-language ``label: before -> after`` line for the preview."""

        return f"{self.label}: {self.before} -> {self.after}"


class ConfigDiff(StrictModel):
    """The exact set of draft values that differ from the active profile."""

    catalog_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    baseline_profile_id: str | None = Field(default=None, max_length=64)
    changes: list[ConfigChange] = Field(default_factory=list, max_length=1_000)

    @property
    def is_modified(self) -> bool:
        """True when the draft differs from the profile in at least one field."""

        return bool(self.changes)

    @property
    def modified_count(self) -> int:
        """Number of changed fields, for the live Modified badge."""

        return len(self.changes)

    @property
    def modified_ids(self) -> tuple[str, ...]:
        """Changed control ids in catalog order."""

        return tuple(change.item_id for change in self.changes)

    @property
    def by_stage(self) -> dict[ConfigStage, int]:
        """Changed-field count per stage."""

        counts: dict[ConfigStage, int] = {}
        for change in self.changes:
            counts[change.stage] = counts.get(change.stage, 0) + 1
        return counts

    @property
    def summary_lines(self) -> tuple[str, ...]:
        """One line per change, safe to render directly."""

        return tuple(change.summary for change in self.changes)


def compute_diff(
    catalog: ConfigCatalog,
    baseline: Mapping[str, JsonScalar],
    candidate: Mapping[str, JsonScalar],
    *,
    baseline_profile_id: str | None = None,
) -> ConfigDiff:
    """Compare two value sets field by field, in catalog order."""

    changes: list[ConfigChange] = []
    for item in catalog.items:
        before = coerce_value(item, baseline.get(item.item_id, item.default_value))
        after = coerce_value(item, candidate.get(item.item_id, item.default_value))
        if before == after:
            continue
        changes.append(
            ConfigChange(
                item_id=item.item_id,
                label=item.label,
                stage=item.stage,
                disclosure_level=item.disclosure_level,
                effect_scope=item.effect_scope,
                reset_rule=item.reset_rule,
                before=before,
                after=after,
            )
        )
    return ConfigDiff(
        catalog_version=catalog.catalog_version,
        baseline_profile_id=baseline_profile_id,
        changes=changes,
    )


class CatalogDraft:
    """Mutable draft values with profile-relative diff and reset.

    The active profile values are immutable here: :meth:`reset_field` and
    :meth:`reset_stage` restore from the profile (or the catalog default when the
    control declares ``reset_to_default``), and :meth:`diff` always compares
    against that same baseline.
    """

    def __init__(
        self,
        catalog: ConfigCatalog = M1_CATALOG,
        *,
        profile_values: Mapping[str, JsonScalar] | None = None,
        profile_id: str | None = None,
    ) -> None:
        self._catalog = catalog
        self._profile_id = profile_id
        self._baseline = baseline_values(catalog, profile_values)
        self._values = dict(self._baseline)

    @property
    def catalog(self) -> ConfigCatalog:
        """Catalog this draft validates against."""

        return self._catalog

    @property
    def profile_id(self) -> str | None:
        """Active profile id the diff is measured against."""

        return self._profile_id

    @property
    def baseline_values(self) -> dict[str, JsonScalar]:
        """Immutable profile/default baseline."""

        return dict(self._baseline)

    @property
    def values(self) -> dict[str, JsonScalar]:
        """Current draft values."""

        return dict(self._values)

    def value(self, item_id: str) -> JsonScalar:
        """Current draft value for one control."""

        return self._values[item_id]

    def set_value(self, item_id: str, value: JsonScalar) -> JsonScalar:
        """Validate and store one draft value; returns its canonical form."""

        item = self._catalog.item(item_id)
        if item is None:
            raise KeyError(f"unknown control {item_id!r}")
        canonical = coerce_value(item, value)
        self._values[item_id] = canonical
        return canonical

    def reset_field(self, item_id: str) -> JsonScalar:
        """Restore one control using its declared reset rule."""

        item = self._catalog.item(item_id)
        if item is None:
            raise KeyError(f"unknown control {item_id!r}")
        if item.reset_rule is ConfigResetRule.RESET_TO_DEFAULT:
            restored: JsonScalar = item.default_value
        else:
            restored = self._baseline[item_id]
        self._values[item_id] = restored
        return restored

    def reset_stage(self, stage: ConfigStage) -> tuple[str, ...]:
        """Restore every control in ``stage``; returns the reset ids."""

        reset: list[str] = []
        for item in self._catalog.items:
            if item.stage is not stage:
                continue
            self.reset_field(item.item_id)
            reset.append(item.item_id)
        return tuple(reset)

    def reset_all(self) -> None:
        """Discard the whole draft."""

        self._values = dict(self._baseline)

    def diff(self) -> ConfigDiff:
        """Live diff against the active profile."""

        return compute_diff(
            self._catalog,
            self._baseline,
            self._values,
            baseline_profile_id=self._profile_id,
        )

    @property
    def modified_count(self) -> int:
        """Number of fields that differ from the profile."""

        return self.diff().modified_count

    @property
    def is_modified(self) -> bool:
        """True when the draft differs from the profile."""

        return self.diff().is_modified

    def preview(self, item_id: str) -> str:
        """Exact ``label: before -> after`` line for one control."""

        item = self._catalog.item(item_id)
        if item is None:
            raise KeyError(f"unknown control {item_id!r}")
        before = format_value(item, self._baseline[item_id])
        after = format_value(item, self._values[item_id])
        return f"{item.label}: {before} -> {after}"


__all__ = [
    "CatalogDraft",
    "ConfigChange",
    "ConfigDiff",
    "compute_diff",
]
