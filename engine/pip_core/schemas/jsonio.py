"""JSON-boundary validation helpers for Schema v1 models.

Schema models use pydantic's strict mode, which (correctly) refuses to invent enum
members from arbitrary Python objects but also refuses to turn a JSON string into an
enum member when validating a Python ``dict``. The wire is JSON, so every boundary
uses :func:`validate_json`, which applies strict mode to *decoded JSON*: enum values
are accepted, while numeric-string coercion, floats for ints and unknown keys are
rejected.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def validate_json(model: type[M], data: Mapping[str, Any]) -> M:
    """Validate JSON-decoded ``data`` against ``model`` with strict JSON semantics."""

    body = json.dumps(data, separators=(",", ":"), allow_nan=False)
    return model.model_validate_json(body)


def dump_json(model: BaseModel) -> dict[str, Any]:
    """Serialize a model to a JSON-safe dict, keeping explicit absence markers."""

    dumped: dict[str, Any] = model.model_dump(mode="json")
    return dumped


__all__ = ["dump_json", "validate_json"]
