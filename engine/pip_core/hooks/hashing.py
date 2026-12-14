"""Deterministic payload hashing and bounded JSON diffs for hook evidence.

A hook result is recorded as before/after SHA-256 digests plus a *path-only*
diff summary. Payload values are never copied into the invocation record, so a
trace cannot become a second copy of a secret.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, cast

from pydantic import BaseModel

from pip_core.schemas import JsonValue


def to_jsonable(value: Any) -> Any:
    """Convert a model/mapping/bytes payload into a deterministic JSON shape."""

    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        return {"__bytes_sha256__": hashlib.sha256(raw).hexdigest(), "__bytes_size__": len(raw)}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [to_jsonable(item) for item in value]
    raise TypeError(f"payload value {type(value).__name__} is not JSON-representable")


def payload_bytes(payload: Any) -> bytes:
    """Canonical bytes for hashing.

    Raw ``bytes`` payloads hash their actual bytes; every other supported payload
    hashes a sorted-key JSON encoding.
    """

    if isinstance(payload, (bytes, bytearray, memoryview)):
        return bytes(payload)
    return json.dumps(
        to_jsonable(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def payload_sha256(payload: Any) -> str:
    """SHA-256 of :func:`payload_bytes`."""

    return hashlib.sha256(payload_bytes(payload)).hexdigest()


def json_diff(before: Any, after: Any, *, path: tuple[str | int, ...] = ()) -> list[dict[str, Any]]:
    """A deterministic, bounded-change list between two JSON-shaped values."""

    left = to_jsonable(before)
    right = to_jsonable(after)
    if left == right:
        return []
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        changes: list[dict[str, Any]] = []
        for key in sorted(set(left) | set(right)):
            key_text = str(key)
            if key_text not in left:
                changes.append(
                    {"op": "add", "path": [*list(path), key_text], "value": right[key_text]}
                )
            elif key_text not in right:
                changes.append({"op": "remove", "path": [*list(path), key_text]})
            else:
                changes.extend(
                    json_diff(left[key_text], right[key_text], path=(*path, key_text))
                )
        return changes
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        changes = []
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
            changes.extend(json_diff(left_item, right_item, path=(*path, index)))
        return changes
    return [{"op": "replace", "path": list(path), "value": right}]


def diff_paths(changes: Sequence[Mapping[str, Any]], *, limit: int = 25) -> list[str]:
    """Human-readable JSON paths for a diff, capped for trace size."""

    paths: list[str] = []
    for change in changes[:limit]:
        raw_path = change.get("path", [])
        rendered = "$"
        if isinstance(raw_path, list):
            for element in raw_path:
                if isinstance(element, int):
                    rendered += f"[{element}]"
                else:
                    rendered += f".{element}"
        paths.append(rendered)
    return paths


def diff_size(changes: Sequence[Mapping[str, Any]]) -> int:
    """Canonical byte count of a diff, the value charged to a mutation budget."""

    return len(
        json.dumps(
            list(changes),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    )


def as_json_mapping(changes: Sequence[Mapping[str, Any]]) -> dict[str, JsonValue]:
    """A JSON-safe summary of a diff's paths and size (never its values)."""

    summary: dict[str, JsonValue] = {
        "change_count": len(changes),
        "diff_bytes": diff_size(changes),
        "paths": cast(list[JsonValue], diff_paths(changes)),
    }
    return summary


__all__ = [
    "as_json_mapping",
    "diff_paths",
    "diff_size",
    "json_diff",
    "payload_bytes",
    "payload_sha256",
    "to_jsonable",
]
