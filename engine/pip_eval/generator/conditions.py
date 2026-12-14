"""Pure interpretation of declarative goal conditions.

The generator uses this to prove a task's declared initial satisfaction matches
the world it built. The independent evaluator uses the same function on hidden
final state; no operator-editable critic is involved.

Unknown flags fail closed rather than silently comparing to an empty string.
"""

from __future__ import annotations

from collections.abc import Callable

from pip_eval.generator.specs import ConditionKind, GoalCondition
from pip_eval.worlds.models import HiddenWorldSnapshot

_FLAG_READERS: dict[str, Callable[[HiddenWorldSnapshot], str]] = {
    "submitted": lambda snapshot: "true" if snapshot.submitted else "false",
    "opened_file": lambda snapshot: snapshot.opened_file or "",
    "selected_file": lambda snapshot: snapshot.selected_file or "",
    "active_folder": lambda snapshot: snapshot.active_folder,
    "dialog_open": lambda snapshot: "true" if snapshot.dialog_open else "false",
    "menu_open": lambda snapshot: "true" if snapshot.menu_open else "false",
    "banner_visible": lambda snapshot: "true" if snapshot.banner_visible else "false",
    "status_text": lambda snapshot: snapshot.status_text,
    "confirmation_code": lambda snapshot: (
        str(snapshot.confirmation_code) if snapshot.confirmation_code is not None else ""
    ),
}


def flag_value(flag: str, snapshot: HiddenWorldSnapshot) -> str:
    """Read one named final-state flag; an unknown flag fails closed."""

    reader = _FLAG_READERS.get(flag)
    if reader is None:
        raise KeyError(f"unknown goal flag {flag!r}")
    return reader(snapshot)


def condition_holds(condition: GoalCondition, snapshot: HiddenWorldSnapshot) -> bool:
    """True when one declarative condition holds in hidden world state."""

    if condition.kind is ConditionKind.FLAG_EQUALS:
        assert condition.flag is not None
        assert condition.expected_text is not None
        return flag_value(condition.flag, snapshot) == condition.expected_text
    if condition.control_id is None:
        return False
    control = snapshot.controls.get(condition.control_id)
    if control is None:
        return False
    if condition.kind is ConditionKind.FIELD_EQUALS:
        return control.value == condition.expected_text
    if condition.kind is ConditionKind.FIELD_NON_EMPTY:
        return bool(control.value.strip())
    return control.checked == condition.expected_bool


def unmet_conditions(
    conditions: list[GoalCondition], snapshot: HiddenWorldSnapshot
) -> list[str]:
    """Condition ids that do not hold, in declaration order."""

    return [
        condition.condition_id
        for condition in conditions
        if not condition_holds(condition, snapshot)
    ]


def all_conditions_hold(
    conditions: list[GoalCondition], snapshot: HiddenWorldSnapshot
) -> bool:
    """True when every condition holds (vacuously true for an empty list)."""

    return not unmet_conditions(conditions, snapshot)


__all__ = [
    "all_conditions_hold",
    "condition_holds",
    "flag_value",
    "unmet_conditions",
]
