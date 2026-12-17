"""Bounded deterministic reward checks for untrusted model completions.

The JSON checker deliberately accepts only a documented subset of JSON Schema;
unknown keywords are errors, never silently ignored. No model code is executed.
"""

from __future__ import annotations

import ast
import json
import math
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

from pip_workbenches.training.contracts import RewardVerification

_LIMIT = 16384
_KEYWORDS = frozenset({
    "type", "properties", "required", "additionalProperties", "items", "enum",
    "minimum", "maximum", "title", "description",
})
_TYPES = frozenset({"object", "array", "string", "number", "integer", "boolean", "null"})


class VerifierUnavailableError(RuntimeError):
    """A verifier cannot establish the required security boundary."""


def _result(passed: bool, detail: str) -> RewardVerification:
    return RewardVerification(reward=float(passed), passed=passed, detail=detail)


def parse_finite_json_float(value: str) -> float:
    """Reject JSON decimals that do not round-trip through a finite float string."""
    try:
        number = float(value)
        if not math.isfinite(number) or Decimal(value) != Decimal(str(number)):
            raise ValueError("non-finite or inexact number")
        return number
    except InvalidOperation as exc:
        raise ValueError("invalid number") from exc


def _expression(text: str) -> tuple[Fraction, ...]:
    """Parse rational polynomials in x, with bounded size and degree (no eval)."""
    if len(text) > 256:
        raise ValueError("expression too long")
    tree = ast.parse(text.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("expression too complex")

    def checked(coefficients: list[Fraction]) -> tuple[Fraction, ...]:
        while len(coefficients) > 1 and not coefficients[-1]:
            coefficients.pop()
        if len(coefficients) > 9 or any(
            n.numerator.bit_length() > 4096 or n.denominator.bit_length() > 4096
            for n in coefficients
        ):
            raise ValueError("polynomial exceeds limits")
        return tuple(coefficients)

    def visit(node: ast.AST) -> tuple[Fraction, ...]:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            segment = ast.get_source_segment(text.strip(), node)
            if segment is None or len(segment) > 64 or "e" in segment.lower():
                raise ValueError("invalid number")
            return (Fraction(segment),)
        if isinstance(node, ast.Name) and node.id == "x":
            return (Fraction(0), Fraction(1))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else tuple(-n for n in value)
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                sign = 1 if isinstance(node.op, ast.Add) else -1
                return checked([
                    (left[i] if i < len(left) else Fraction(0))
                    + sign * (right[i] if i < len(right) else Fraction(0))
                    for i in range(max(len(left), len(right)))
                ])
            if isinstance(node.op, ast.Div):
                if len(right) != 1:
                    raise ValueError("division by symbolic expression unsupported")
                return checked([a / right[0] for a in left])

            def multiply(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
                if len(a) + len(b) - 1 > 9:
                    raise ValueError("polynomial degree exceeds limit")
                result = [Fraction(0)] * (len(a) + len(b) - 1)
                for i, x in enumerate(a):
                    for j, y in enumerate(b):
                        result[i + j] += x * y
                return checked(result)

            if isinstance(node.op, ast.Mult):
                return multiply(left, right)
            if len(right) != 1 or right[0].denominator != 1 or not 0 <= right[0] <= 8:
                raise ValueError("unsupported exponent")
            result: tuple[Fraction, ...] = (Fraction(1),)
            for _ in range(int(right[0])):
                result = multiply(result, left)
            return result
        raise ValueError("unsupported expression")

    return checked(list(visit(tree.body)))


def verify_math(completion: str, expected: str) -> RewardVerification:
    """Compare exact rational polynomials in x, bounded to degree eight."""
    try:
        answer = _expression(expected)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("invalid trusted math answer") from exc
    try:
        passed = _expression(completion) == answer
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
        return _result(False, "invalid or unsupported arithmetic answer")
    return _result(passed, "arithmetic answer matched" if passed else "arithmetic answer differed")


def _validate_schema(schema: Mapping[str, Any], depth: int = 0) -> None:
    if depth > 20 or set(schema) - _KEYWORDS:
        raise ValueError("unsupported or excessively nested schema")
    kind = schema.get("type")
    if not isinstance(kind, str) or kind not in _TYPES:
        raise ValueError("schema requires a supported type")
    props = schema.get("properties", {})
    required = schema.get("required", [])
    additional = schema.get("additionalProperties", True)
    if not isinstance(props, dict) or any(not isinstance(k, str) for k in props) or not isinstance(
        required, list
    ) or any(
        not isinstance(x, str) for x in required
    ) or not isinstance(additional, bool):
        raise ValueError("invalid object schema")
    if kind != "object" and set(schema) & {"properties", "required", "additionalProperties"}:
        raise ValueError("object keywords require object type")
    if kind != "array" and "items" in schema:
        raise ValueError("items requires array type")
    for name in ("title", "description"):
        if name in schema and not isinstance(schema[name], str):
            raise ValueError(f"{name} must be a string")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ValueError("enum must be a nonempty array")
    for name in ("minimum", "maximum"):
        if name in schema:
            bound = schema[name]
            if kind not in ("number", "integer") or type(bound) not in (int, float):
                raise ValueError(f"{name} requires a numeric type and bound")
            if isinstance(bound, float) and not math.isfinite(bound):
                raise ValueError(f"{name} must be finite")
    if "minimum" in schema and "maximum" in schema and schema["minimum"] > schema["maximum"]:
        raise ValueError("minimum exceeds maximum")
    for value in props.values():
        if not isinstance(value, dict):
            raise ValueError("invalid property schema")
        _validate_schema(value, depth + 1)
    if "items" in schema:
        if not isinstance(schema["items"], dict):
            raise ValueError("invalid items schema")
        _validate_schema(schema["items"], depth + 1)


def validate_json_schema(schema: Mapping[str, Any]) -> None:
    """Reject malformed or unsupported trusted schemas before starting a job."""
    if not isinstance(schema, Mapping):
        raise ValueError("schema must be an object")
    try:
        encoded = json.dumps(dict(schema), allow_nan=False)
        if len(encoded) > _LIMIT:
            raise ValueError("schema exceeds size limit")
        _validate_schema(schema)
    except (TypeError, RecursionError) as exc:
        raise ValueError("schema must contain finite JSON values") from exc


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return bool(left == right)


def _matches(value: Any, schema: Mapping[str, Any]) -> bool:
    if "enum" in schema and not any(_json_equal(value, option) for option in schema["enum"]):
        return False
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, dict):
            return False
        props = schema.get("properties", {})
        return all(k in value for k in schema.get("required", [])) and all(
            _matches(v, props[k]) if k in props else schema.get("additionalProperties", True)
            for k, v in value.items()
        )
    if kind == "array":
        return isinstance(value, list) and (
            "items" not in schema or all(_matches(v, schema["items"]) for v in value)
        )
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "null":
        return value is None
    numeric_type = type(value) is int if kind == "integer" else type(value) in (int, float)
    return bool(numeric_type and value >= schema.get("minimum", value)
                and value <= schema.get("maximum", value))


def verify_json(completion: str, schema: Mapping[str, Any]) -> RewardVerification:
    """Validate JSON with the supported schema subset, rejecting duplicate keys."""
    validate_json_schema(schema)
    try:
        size = len(completion.encode("utf-8"))
    except UnicodeEncodeError:
        return _result(False, "invalid JSON answer encoding")
    if size > _LIMIT:
        return _result(False, "JSON answer exceeds size limit")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    def invalid_constant(value: str) -> Any:
        raise ValueError(f"invalid JSON constant: {value}")

    try:
        parsed = json.loads(
            completion,
            object_pairs_hook=pairs,
            parse_constant=invalid_constant,
            parse_float=parse_finite_json_float,
        )
        passed = _matches(parsed, schema)
    except (ValueError, InvalidOperation, RecursionError):
        return _result(False, "invalid JSON answer")
    return _result(passed, "JSON schema matched" if passed else "JSON schema mismatch")
