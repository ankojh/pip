"""Typed validation and canonical hashing of catalog control values.

Every value that reaches a profile, a resolution or a runtime config passes
through :func:`coerce_value` first, so a UI typo or a stale profile can never
reach the pipeline as an unvalidated knob. Values are never clamped here: an
out-of-bounds value is rejected with a typed :class:`ControlValueError`, and the
caller decides whether that means "capped against a capability" (resolution) or
"skipped with a notice" (profile migration).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

from pip_core.catalog.errors import ControlValueError
from pip_core.schemas import (
    ConfigCatalog,
    ConfigItem,
    ConfigValueType,
    JsonScalar,
)


def coerce_value(item: ConfigItem, value: JsonScalar) -> JsonScalar:
    """Validate ``value`` against ``item`` and return its canonical form.

    ``bool`` is never accepted for a numeric control (Python's ``bool`` is an
    ``int`` subclass) and an ``int`` is promoted to ``float`` for float controls,
    so downstream equality checks compare like with like.
    """

    if item.value_type is ConfigValueType.INT:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ControlValueError(
                control_id=item.item_id, reason="expected an integer"
            )
        if item.bounds is None:  # pragma: no cover - catalog invariant
            raise ControlValueError(
                control_id=item.item_id, reason="numeric control has no bounds"
            )
        if not item.bounds.minimum <= value <= item.bounds.maximum:
            raise ControlValueError(
                control_id=item.item_id,
                reason=(
                    f"{value} is outside {item.bounds.minimum:g}.."
                    f"{item.bounds.maximum:g}"
                ),
            )
        return value
    if item.value_type is ConfigValueType.FLOAT:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ControlValueError(
                control_id=item.item_id, reason="expected a number"
            )
        number = float(value)
        if item.bounds is None:  # pragma: no cover - catalog invariant
            raise ControlValueError(
                control_id=item.item_id, reason="numeric control has no bounds"
            )
        if not item.bounds.minimum <= number <= item.bounds.maximum:
            raise ControlValueError(
                control_id=item.item_id,
                reason=(
                    f"{number:g} is outside {item.bounds.minimum:g}.."
                    f"{item.bounds.maximum:g}"
                ),
            )
        return number
    if item.value_type is ConfigValueType.BOOL:
        if not isinstance(value, bool):
            raise ControlValueError(
                control_id=item.item_id, reason="expected true or false"
            )
        return value
    if item.value_type is ConfigValueType.STRING:
        if not isinstance(value, str):
            raise ControlValueError(
                control_id=item.item_id, reason="expected text"
            )
        if not 1 <= len(value) <= 400:
            raise ControlValueError(
                control_id=item.item_id, reason="text must be 1..400 characters"
            )
        return value
    if item.value_type is ConfigValueType.ENUM:
        if not isinstance(value, str) or not item.choices or value not in item.choices:
            allowed = ", ".join(str(choice) for choice in item.choices or [])
            raise ControlValueError(
                control_id=item.item_id,
                reason=f"expected one of: {allowed}",
            )
        return value
    raise ControlValueError(  # pragma: no cover - closed enum
        control_id=item.item_id, reason="unsupported value type"
    )


def canonical_values(
    catalog: ConfigCatalog, values: Mapping[str, JsonScalar]
) -> dict[str, JsonScalar]:
    """Validate every named value and reject ids this catalog does not know."""

    canonical: dict[str, JsonScalar] = {}
    for control_id, value in values.items():
        item = catalog.item(control_id)
        if item is None:
            raise ControlValueError(
                control_id=control_id, reason="not part of this catalog"
            )
        canonical[control_id] = coerce_value(item, value)
    return canonical


def baseline_values(
    catalog: ConfigCatalog, overrides: Mapping[str, JsonScalar] | None = None
) -> dict[str, JsonScalar]:
    """Every control's value: its default with optional validated overrides."""

    resolved: dict[str, JsonScalar] = {
        item.item_id: item.default_value for item in catalog.items
    }
    resolved.update(canonical_values(catalog, overrides or {}))
    return resolved


def values_hash(values: Mapping[str, JsonScalar]) -> str:
    """Stable SHA-256 of a canonical value set, used by fork config binding."""

    payload = json.dumps(
        {key: values[key] for key in sorted(values)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def format_value(item: ConfigItem, value: JsonScalar) -> str:
    """Plain-language value with its unit, for tooltips and diff previews."""

    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (int, float)):
        text = f"{value:g}" if isinstance(value, float) else str(value)
        if item.bounds is not None and isinstance(item.bounds.unit, str):
            return f"{text} {item.bounds.unit}"
        return text
    if value is None:
        return "none"
    return str(value)


__all__ = [
    "baseline_values",
    "canonical_values",
    "coerce_value",
    "format_value",
    "values_hash",
]
