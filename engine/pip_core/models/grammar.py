"""The documented JSON-schema grammar subset used by constrained decoding.

PLAN §03.3 requires an *explicit* grammar contract: a grammar guarantees
permitted syntax only, so the parser still validates types, bounds and action
legality after decoding. This module is that contract for M1·2.

Supported keywords: ``type`` (object/array/string/number/integer/boolean),
``properties``, ``required``, ``additionalProperties: false``, ``items``,
``enum``, ``minimum`` and ``maximum``. Anything else is rejected at load time so a
backend can never quietly implement a different grammar dialect.
"""

from __future__ import annotations

import json
from typing import Final

from pip_core.schemas import ActionType

_SUPPORTED_KEYWORDS: Final = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "minimum",
        "maximum",
        "description",
        "title",
    }
)

ACTION_SCHEMA: Final[dict[str, object]] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "expected_visible_change"],
    "properties": {
        "action": {"type": "string", "enum": [action.value for action in ActionType]},
        "expected_visible_change": {"type": "string"},
        "x": {"type": "number", "minimum": 0.0, "maximum": 100_000.0},
        "y": {"type": "number", "minimum": 0.0, "maximum": 100_000.0},
        "space": {"type": "string", "enum": ["model_px", "image_px"]},
        "text": {"type": "string"},
        "keys": {"type": "array", "items": {"type": "string"}},
        "duration_ms": {"type": "integer", "minimum": 0, "maximum": 600_000},
        "scroll_dx": {"type": "number"},
        "scroll_dy": {"type": "number"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
}
"""The exact action envelope a grounder/reasoner is asked to emit."""

ACTION_SCHEMA_JSON: Final = json.dumps(ACTION_SCHEMA, sort_keys=True, separators=(",", ":"))

PROBE_SCHEMA: Final[dict[str, object]] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "expected_visible_change"],
    "properties": {
        "action": {"type": "string", "enum": ["click", "finish", "abort"]},
        "expected_visible_change": {"type": "string"},
        "x": {"type": "number", "minimum": 0.0, "maximum": 100_000.0},
        "y": {"type": "number", "minimum": 0.0, "maximum": 100_000.0},
        "space": {"type": "string", "enum": ["model_px", "image_px"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
}
"""A tiny grammar used by the capability probe, never by the operator loop."""

PROBE_SCHEMA_JSON: Final = json.dumps(PROBE_SCHEMA, sort_keys=True, separators=(",", ":"))


class GrammarError(ValueError):
    """A schema uses an unsupported keyword; concert grammar dialects are refused."""


def _assert_supported_schema(schema: dict[str, object], path: str = "$") -> None:
    for key in schema:
        if key not in _SUPPORTED_KEYWORDS:
            raise GrammarError(f"unsupported grammar keyword {key!r} at {path}")
    schema_type = schema.get("type")
    if schema_type == "object":
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise GrammarError(f"{path}.properties must be an object")
        for name, child in properties.items():
            if not isinstance(child, dict):
                raise GrammarError(f"{path}.properties[{name!r}] must be an object")
            _assert_supported_schema(child, f"{path}.{name}")
        required = schema.get("required", [])
        if not isinstance(required, list):
            raise GrammarError(f"{path}.required must be an array")
        for name in required:
            if not isinstance(name, str):
                raise GrammarError(f"{path}.required entries must be strings")
            if name not in properties:
                raise GrammarError(f"{path}.required names unknown property {name!r}")
        additional = schema.get("additionalProperties", True)
        if additional not in (True, False):
            raise GrammarError(f"{path}.additionalProperties must be true or false")
    elif schema_type == "array":
        items = schema.get("items")
        if not isinstance(items, dict):
            raise GrammarError(f"{path}.items must be an object")
        _assert_supported_schema(items, f"{path}[]")
    elif schema_type not in {"string", "number", "integer", "boolean"}:
        raise GrammarError(f"unsupported grammar type {schema_type!r} at {path}")
    enum = schema.get("enum")
    if enum is not None and not isinstance(enum, list):
        raise GrammarError(f"{path}.enum must be an array")


def _type_matches(value: object, expected: object) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    return False


def _validate(value: object, schema: dict[str, object], path: str) -> list[str]:
    errors: list[str] = []
    expected = schema.get("type")
    if expected is not None and not _type_matches(value, expected):
        return [f"{path}: expected {expected!r}, got {type(value).__name__}"]
    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        errors.append(f"{path}: {value!r} is not one of {enum!r}")
    if expected == "object":
        assert isinstance(value, dict)
        properties = schema.get("properties", {})
        assert isinstance(properties, dict)
        required = schema.get("required", [])
        assert isinstance(required, list)
        for name in required:
            if name not in value:
                errors.append(f"{path}: missing required property {name!r}")
        additional = schema.get("additionalProperties", True)
        for name, child in value.items():
            if name in properties:
                child_schema = properties[name]
                assert isinstance(child_schema, dict)
                errors.extend(_validate(child, child_schema, f"{path}.{name}"))
            elif additional is False:
                errors.append(f"{path}: unexpected property {name!r}")
    elif expected == "array":
        assert isinstance(value, list)
        items = schema.get("items")
        if isinstance(items, dict):
            for index, child in enumerate(value):
                errors.extend(_validate(child, items, f"{path}[{index}]"))
    minimum = schema.get("minimum")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(minimum, (int, float)) and value < minimum:
            errors.append(f"{path}: {value!r} is below minimum {minimum!r}")
        maximum = schema.get("maximum")
        if isinstance(maximum, (int, float)) and value > maximum:
            errors.append(f"{path}: {value!r} is above maximum {maximum!r}")
    return errors


def validate_json_instance(
    instance: object, schema: dict[str, object]
) -> tuple[str, ...]:
    """Validate ``instance`` against the supported grammar subset.

    Returns a tuple of human-readable errors (empty means valid). The schema is
    checked first, so an unsupported schema raises :class:`GrammarError` instead
    of silently accepting everything.
    """

    _assert_supported_schema(schema)
    return tuple(_validate(instance, schema, "$"))


def validate_action_document(instance: object) -> tuple[str, ...]:
    """Validate a parsed action document against the documented action schema."""

    return validate_json_instance(instance, ACTION_SCHEMA)


__all__ = [
    "ACTION_SCHEMA",
    "ACTION_SCHEMA_JSON",
    "PROBE_SCHEMA",
    "PROBE_SCHEMA_JSON",
    "GrammarError",
    "validate_action_document",
    "validate_json_instance",
]
