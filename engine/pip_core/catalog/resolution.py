"""Requested vs. effective control resolution against a probed adapter.

The user edits a draft; the runtime may only honor what the exact backend proved.
This module is the single place that reconciles the two:

* an unsupported control is **disabled** with an explicit
  :class:`~pip_core.schemas.AbsentReason` and reason — it is never silently
  ignored;
* a numeric request above a probed limit is **capped** and both the requested and
  effective values stay visible in the trace;
* an enum choice that names an unbuilt milestone is **unavailable_choice** and
  falls back to the profile value with the milestone reason;
* a disabled control's requested value is never applied: the runtime falls back
  to the profile/default value recorded in ``baseline_values``.

The result also carries a real :class:`~pip_core.schemas.ConfigSnapshot`, so the
existing M0·1 evidence contract records the same requested/effective/disabled
triple the UI shows.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from pip_core.catalog.capabilities import VISION_MAX_RESOLUTION, evaluate_requirement
from pip_core.catalog.controls import M1_CATALOG, metadata_for
from pip_core.catalog.values import baseline_values, coerce_value
from pip_core.models.capabilities import CapabilityProbeReport
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    AbsentString,
    ConfigCatalog,
    ConfigItem,
    ConfigSnapshot,
    ConfigStage,
    ConfigValueType,
    DisabledControl,
    DisclosureLevel,
    JsonScalar,
    StrictModel,
)


class ControlStatus(StrEnum):
    """What happened to one requested value."""

    APPLIED = "applied"
    CAPPED = "capped"
    DISABLED = "disabled"
    UNAVAILABLE_CHOICE = "unavailable_choice"


class ControlResolution(StrictModel):
    """One control's requested/effective pair plus the reason for any gap."""

    item_id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=64)
    stage: ConfigStage
    disclosure_level: DisclosureLevel
    status: ControlStatus
    requested_value: JsonScalar = None
    effective_value: JsonScalar = None
    reason: str | None = Field(default=None, max_length=400)
    absent_reason: str | None = Field(default=None, max_length=64)
    capability: str | None = Field(default=None, max_length=64)

    @property
    def is_requested(self) -> bool:
        """True when the user explicitly asked for this value."""

        return self.requested_value is not None

    @property
    def is_enabled(self) -> bool:
        """True when the control can influence the runtime right now."""

        return self.status is not ControlStatus.DISABLED


class ResolutionReport(StrictModel):
    """Every control's resolution plus the frozen evidence snapshot."""

    catalog_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    profile_id: str | None = Field(default=None, max_length=64)
    adapter_id: str = Field(min_length=1, max_length=128)
    registry_key: str = Field(min_length=1, max_length=512)
    resolutions: list[ControlResolution] = Field(min_length=1, max_length=1_000)
    snapshot: ConfigSnapshot
    baseline_values: dict[str, JsonScalar] = Field(default_factory=dict)

    def resolution(self, item_id: str) -> ControlResolution | None:
        """One control's resolution, or ``None``."""

        for resolution in self.resolutions:
            if resolution.item_id == item_id:
                return resolution
        return None

    @property
    def effective_values(self) -> dict[str, JsonScalar]:
        """Values the runtime may apply (disabled controls are excluded)."""

        return dict(self.snapshot.effective_values)

    @property
    def disabled_controls(self) -> tuple[DisabledControl, ...]:
        """Visible-but-disabled controls with their reasons."""

        return tuple(self.snapshot.disabled_controls)

    @property
    def runtime_values(self) -> dict[str, JsonScalar]:
        """Every control value the pipeline should use.

        Disabled controls fall back to their profile/default value, so a rejected
        override can never leak into inference. Capped values use the cap.
        """

        values = dict(self.baseline_values)
        values.update(self.snapshot.effective_values)
        return values

    @property
    def disabled_ids(self) -> tuple[str, ...]:
        """Ids of controls the backend cannot honor."""

        return tuple(control.item_id for control in self.disabled_controls)


def _resolution(
    item: ConfigItem,
    *,
    status: ControlStatus,
    requested: JsonScalar = None,
    effective: JsonScalar = None,
    reason: str | None = None,
    absent_reason: str | None = None,
    capability: str | None = None,
) -> ControlResolution:
    return ControlResolution(
        item_id=item.item_id,
        label=item.label,
        stage=item.stage,
        disclosure_level=item.disclosure_level,
        status=status,
        requested_value=requested,
        effective_value=effective,
        reason=reason,
        absent_reason=absent_reason,
        capability=capability,
    )


def _resolve_one(
    item: ConfigItem,
    *,
    base: JsonScalar,
    requested: JsonScalar | None,
    report: CapabilityProbeReport,
) -> ControlResolution:
    """Resolve one control, whether the value came from a request or the profile.

    A profile value is subject to the same capability rules as a request: a saved
    profile must not smuggle an unsupported knob past the probe.
    """

    candidate: JsonScalar = base if requested is None else requested
    unavailable = metadata_for(item.item_id).unavailable_choices.get(str(candidate))
    if unavailable is not None:
        return _resolution(
            item,
            status=ControlStatus.UNAVAILABLE_CHOICE,
            requested=requested,
            effective=item.default_value,
            reason=unavailable,
        )
    for requirement in item.capability_gates:
        outcome = evaluate_requirement(requirement, report)
        if not outcome.satisfied:
            return _resolution(
                item,
                status=ControlStatus.DISABLED,
                requested=requested,
                reason=outcome.detail,
                absent_reason=(
                    outcome.absent_reason.value
                    if outcome.absent_reason is not None
                    else None
                ),
                capability=requirement,
            )
        limit = outcome.limit_long_edge_px
        if (
            requirement == VISION_MAX_RESOLUTION
            and limit is not None
            and item.value_type is ConfigValueType.INT
            and isinstance(candidate, int)
            and not isinstance(candidate, bool)
            and candidate > limit
        ):
            if item.bounds is not None and limit < item.bounds.minimum:
                return _resolution(
                    item,
                    status=ControlStatus.DISABLED,
                    requested=requested,
                    reason=(
                        f"the probed vision limit {limit} px is below this control's "
                        f"minimum {item.bounds.minimum:g} px"
                    ),
                    absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY.value,
                    capability=requirement,
                )
            return _resolution(
                item,
                status=ControlStatus.CAPPED,
                requested=requested,
                effective=limit,
                reason=(
                    f"requested {candidate} px exceeds the probed vision limit of "
                    f"{limit} px; the effective value is the probed maximum"
                ),
                capability=requirement,
            )
    return _resolution(
        item,
        status=ControlStatus.APPLIED,
        requested=requested,
        effective=candidate,
    )


def resolve_controls(
    report: CapabilityProbeReport,
    requested: dict[str, JsonScalar] | None = None,
    *,
    profile_values: dict[str, JsonScalar] | None = None,
    profile_id: str | None = None,
    catalog: ConfigCatalog = M1_CATALOG,
    snapshot_id: str = "cfg_snap_m1",
    created_at_ms: int = 0,
) -> ResolutionReport:
    """Reconcile requested values with one probed adapter.

    ``profile_values`` is the active profile's saved set; anything it omits keeps
    the catalog default. Unknown ids and invalid values raise
    :class:`~pip_core.catalog.errors.ControlValueError` instead of being ignored.
    """

    baseline = baseline_values(catalog, profile_values)
    explicit = dict(requested or {})
    unknown = sorted(set(explicit) - {item.item_id for item in catalog.items})
    if unknown:
        raise ValueError(f"requested values name unknown controls: {unknown}")
    resolutions: list[ControlResolution] = []
    for item in catalog.items:
        base = coerce_value(item, baseline[item.item_id])
        raw: JsonScalar = None
        if item.item_id in explicit:
            raw = coerce_value(item, explicit[item.item_id])
        resolutions.append(_resolve_one(item, base=base, requested=raw, report=report))

    # Propagate disabled dependencies to a fixed point: a control whose
    # dependency cannot be honored is not silently applied.
    disabled = {
        resolution.item_id
        for resolution in resolutions
        if resolution.status is ControlStatus.DISABLED
    }
    changed = True
    while changed:
        changed = False
        for index, resolution in enumerate(resolutions):
            if resolution.status is ControlStatus.DISABLED:
                continue
            catalog_item = catalog.item(resolution.item_id)
            assert catalog_item is not None
            blocked = [dep for dep in catalog_item.dependencies if dep in disabled]
            if not blocked:
                continue
            resolutions[index] = resolution.model_copy(
                update={
                    "status": ControlStatus.DISABLED,
                    "effective_value": None,
                    "reason": (
                        f"depends on {blocked[0]!r}, which this backend cannot honor"
                    ),
                    "absent_reason": AbsentReason.UNSUPPORTED_CAPABILITY.value,
                    "capability": blocked[0],
                }
            )
            disabled.add(resolution.item_id)
            changed = True

    # Greedy decoding forces the sampling controls to their deterministic values.
    # The draft may still hold a temperature, but the effective value must say so.
    greedy = next(
        (
            resolution
            for resolution in resolutions
            if resolution.item_id == "reasoning.greedy"
        ),
        None,
    )
    if greedy is not None and greedy.effective_value is True:
        forced = {"reasoning.temperature": 0.0, "reasoning.top_p": 1.0}
        for index, resolution in enumerate(resolutions):
            if resolution.item_id not in forced:
                continue
            if resolution.status is ControlStatus.DISABLED:
                continue
            target = forced[resolution.item_id]
            if resolution.effective_value == target:
                continue
            resolutions[index] = resolution.model_copy(
                update={
                    "status": ControlStatus.CAPPED,
                    "effective_value": target,
                    "reason": (
                        "Greedy Decoding is on, so sampling is fixed at "
                        f"{target:g}; turn Greedy off to sample."
                    ),
                }
            )

    effective: dict[str, JsonScalar] = {}
    disabled_controls: list[DisabledControl] = []
    requested_values: dict[str, JsonScalar] = {}
    for resolution in resolutions:
        if resolution.requested_value is not None:
            requested_values[resolution.item_id] = resolution.requested_value
        if resolution.status is ControlStatus.DISABLED:
            disabled_controls.append(
                DisabledControl(
                    item_id=resolution.item_id,
                    reason=resolution.reason or "unavailable on this backend",
                )
            )
            continue
        assert resolution.effective_value is not None
        effective[resolution.item_id] = resolution.effective_value

    profile_field: AbsentString = (
        profile_id
        if profile_id is not None
        else AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
        )
    )
    snapshot = ConfigSnapshot(
        snapshot_id=snapshot_id,
        catalog_version=catalog.catalog_version,
        profile_id=profile_field,
        created_at_monotonic_ms=created_at_ms,
        requested_values=requested_values,
        effective_values=effective,
        disabled_controls=disabled_controls,
    )
    return ResolutionReport(
        catalog_version=catalog.catalog_version,
        profile_id=profile_id,
        adapter_id=report.adapter_id,
        registry_key=report.registry_key,
        resolutions=resolutions,
        snapshot=snapshot,
        baseline_values=baseline,
    )


__all__ = [
    "ControlResolution",
    "ControlStatus",
    "ResolutionReport",
    "resolve_controls",
]
