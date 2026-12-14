"""Redaction helpers for the evidence store and redacted manifest export.

Redaction is deliberately boring and total: any mapping key in
:data:`SENSITIVE_KEYS` has its value replaced with an explicit
``AbsentField``-shaped JSON object, so "unavailable" is never confused with an
empty string. Nothing here guesses that a payload is safe.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, cast

from pip_core.schemas import AbsentReason, JsonValue

SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "authorization",
        "content",
        "cookie",
        "detail",
        "goal_text",
        "human_correction",
        "input_text",
        "keys",
        "password",
        "payload_text",
        "prompt",
        "rationale",
        "raw_text",
        "reason",
        "reasoning",
        "secret",
        "system_prompt",
        "text",
        "token",
        "user_message",
    }
)
"""Mapping keys whose values are stripped by Minimal recording and manifest export."""


def absent_marker(*, type_hint: str = "redacted") -> dict[str, JsonValue]:
    """The JSON shape of an :class:`~pip_core.schemas.AbsentField`."""

    return {
        "absent_reason": AbsentReason.REDACTED_BY_POLICY.value,
        "type_hint": type_hint,
        "field_hint": None,
    }


def redact_json(value: Any, *, keys: frozenset[str] = SENSITIVE_KEYS) -> tuple[JsonValue, int]:
    """Recursively redact sensitive mapping values.

    Returns ``(redacted_value, redaction_count)`` so a caller can record how many
    fields were stripped without retaining the original values.
    """

    if isinstance(value, Mapping):
        redacted: dict[str, JsonValue] = {}
        count = 0
        for key, item in value.items():
            key_text = str(key)
            if key_text in keys:
                redacted[key_text] = absent_marker()
                count += 1
            else:
                item_value, item_count = redact_json(item, keys=keys)
                redacted[key_text] = item_value
                count += item_count
        return redacted, count
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        items: list[JsonValue] = []
        count = 0
        for item in value:
            item_value, item_count = redact_json(item, keys=keys)
            items.append(item_value)
            count += item_count
        return items, count
    if value is None or isinstance(value, (bool, int, float, str)):
        return value, 0
    # Defensive fallback: never leak an object repr into evidence.
    return absent_marker(type_hint=type(value).__name__), 1


def count_sensitive_keys(value: Any, *, keys: frozenset[str] = SENSITIVE_KEYS) -> int:
    """Count sensitive mapping keys anywhere inside ``value``."""

    if isinstance(value, Mapping):
        count = 0
        for key, item in value.items():
            if str(key) in keys:
                count += 1
            count += count_sensitive_keys(item, keys=keys)
        return count
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return sum(count_sensitive_keys(item, keys=keys) for item in value)
    return 0


def canonical_json(value: Any) -> bytes:
    """Deterministic UTF-8 JSON bytes used for content hashing.

    ``allow_nan`` is off: a NaN in evidence would not round-trip through the wire.
    """

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def jsonable(value: Any) -> Any:
    """Convert a model/dataclass-ish value into a JSON-friendly representation."""

    if hasattr(value, "model_dump"):
        return cast(Any, value).model_dump(mode="json")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [jsonable(item) for item in value]
    return str(value)


__all__ = [
    "SENSITIVE_KEYS",
    "absent_marker",
    "canonical_json",
    "count_sensitive_keys",
    "jsonable",
    "redact_json",
]
