"""Deterministic CFG / JSON-schema mask generator for M6·1.

Generates byte-level valid-token masks that consume the M5·3
:class:`TokenConstraint` contract, validates structured CoT/action-tag output,
and reports honest capability fallback when constrained logits are unavailable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.reasoning.inspector import OperationGate, constrained_logits_gate
from pip_workbenches.session.probes import CapabilityProbeReport
from pip_workbenches.session.reference_backend import (
    EOS_TOKEN_ID,
    TOKENIZER_VOCAB_SIZE,
    TokenConstraint,
)

STRUCTURED_COT_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "think": {"type": "string"},
        "action": {
            "type": "string",
            "enum": ["click", "type", "wait", "finish", "abort"],
        },
    },
    "required": ["think", "action"],
    "additionalProperties": False,
}
DEFAULT_ACTION_TAGS: Final = ("click", "type", "wait", "finish", "abort")
_WHITESPACE = frozenset(" \t\n\r")
_JSON_START = frozenset('"{}[]tfn-0123456789')
_STRING_CONTENT = frozenset(
    chr(code) for code in range(0x20, 0x7F) if chr(code) not in {'"', "\\"}
)
_ESCAPES = frozenset('"\\/bfnrtu')
_HEX = frozenset("0123456789abcdefABCDEF")


class GrammarMaskError(ValueError):
    """Invalid grammar prefix, schema or mask request."""


class _NeedMore(Exception):
    def __init__(self, allowed: frozenset[str]) -> None:
        super().__init__("more input required")
        self.allowed = allowed


class _InvalidPrefix(ValueError):
    pass


def structured_cot_schema() -> dict[str, Any]:
    """Return a fresh copy of the canonical structured CoT/action schema."""

    return {
        "type": "object",
        "properties": {
            "think": {"type": "string"},
            "action": {
                "type": "string",
                "enum": list(STRUCTURED_COT_SCHEMA["properties"]["action"]["enum"]),
            },
        },
        "required": list(STRUCTURED_COT_SCHEMA["required"]),
        "additionalProperties": False,
    }


def _types(node: Mapping[str, Any]) -> frozenset[str]:
    raw = node.get("type")
    if isinstance(raw, str):
        return frozenset({raw})
    if isinstance(raw, list):
        return frozenset(str(item) for item in raw)
    if "properties" in node:
        return frozenset({"object"})
    if "items" in node:
        return frozenset({"array"})
    if "enum" in node:
        return frozenset({type(item).__name__ for item in node["enum"]})
    return frozenset({"object", "array", "string", "number", "integer", "boolean", "null"})


def _value_start_chars(node: Mapping[str, Any]) -> frozenset[str]:
    types = _types(node)
    chars: set[str] = set()
    if types & {"string"}:
        chars.add('"')
    if types & {"number", "integer"}:
        chars.update("-0123456789")
    if "boolean" in types:
        chars.update({"t", "f"})
    if "null" in types:
        chars.add("n")
    if "object" in types:
        chars.add("{")
    if "array" in types:
        chars.add("[")
    if not chars:
        chars.update(_JSON_START)
    return frozenset(chars)


def _validate_json_value(value: Any, node: Mapping[str, Any]) -> bool:
    types = _types(node)
    if isinstance(value, bool):
        if "boolean" not in types:
            return False
    elif value is None:
        if "null" not in types:
            return False
    elif isinstance(value, str):
        if "string" not in types:
            return False
    elif isinstance(value, int):
        if not ({"integer", "number"} & types):
            return False
    elif isinstance(value, float):
        if "number" not in types:
            return False
    elif isinstance(value, list):
        if "array" not in types:
            return False
        item_node = node.get("items")
        if isinstance(item_node, Mapping) and not all(
            _validate_json_value(item, item_node) for item in value
        ):
            return False
    elif isinstance(value, dict):
        if "object" not in types:
            return False
        properties = node.get("properties", {})
        required = node.get("required", [])
        for key in required:
            if key not in value:
                return False
        if node.get("additionalProperties") is False and any(
            key not in properties for key in value
        ):
            return False
        for key, item in value.items():
            if (
                isinstance(properties, Mapping)
                and key in properties
                and not _validate_json_value(item, properties[key])
            ):
                return False
    else:
        return False
    enum = node.get("enum")
    return not (enum is not None and value not in enum)


class _JsonPrefixParser:
    def __init__(self, text: str, schema: Mapping[str, Any]) -> None:
        self.text = text
        self.schema = schema
        self.pos = 0

    def at_end(self) -> bool:
        return self.pos >= len(self.text)

    def peek(self) -> str:
        if self.at_end():
            raise _NeedMore(_WHITESPACE | frozenset())
        return self.text[self.pos]

    def skip_ws_until(self, allowed: frozenset[str] | None = None) -> None:
        while not self.at_end() and self.text[self.pos] in _WHITESPACE:
            self.pos += 1
        if self.at_end() and allowed is not None:
            raise _NeedMore(_WHITESPACE | allowed)

    def parse_value(self, node: Mapping[str, Any], follow: frozenset[str]) -> None:
        while not self.at_end() and self.text[self.pos] in _WHITESPACE:
            self.pos += 1
        if self.at_end():
            raise _NeedMore(_WHITESPACE | _value_start_chars(node))
        ch = self.text[self.pos]
        types = _types(node)
        if ch == '"':
            if not (types & {"string"}):
                raise _InvalidPrefix("string not allowed here")
            self.parse_string(node.get("enum") if isinstance(node.get("enum"), list) else None)
            return
        if ch == "{":
            if "object" not in types:
                raise _InvalidPrefix("object not allowed here")
            self.parse_object(node, follow)
            return
        if ch == "[":
            if "array" not in types:
                raise _InvalidPrefix("array not allowed here")
            self.parse_array(node, follow)
            return
        if ch in "tfn":
            literal = {"t": ("true", "boolean"), "f": ("false", "boolean"), "n": ("null", "null")}[
                ch
            ]
            word, kind = literal
            if kind not in types:
                raise _InvalidPrefix(f"{kind} literal not allowed here")
            self.parse_literal(word)
            return
        if ch == "-" or ch.isdigit():
            if not (types & {"number", "integer"}):
                raise _InvalidPrefix("number not allowed here")
            self.parse_number(follow)
            return
        raise _InvalidPrefix(f"unexpected character {ch!r}")

    def parse_literal(self, word: str) -> None:
        for expected in word:
            if self.at_end():
                raise _NeedMore(frozenset({expected}))
            if self.text[self.pos] != expected:
                raise _InvalidPrefix(f"expected literal {word!r}")
            self.pos += 1

    def parse_string(self, enum: list[Any] | None) -> None:
        if self.peek() != '"':
            raise _InvalidPrefix("expected opening quote")
        self.pos += 1
        buffer = ""
        enum_values = (
            [str(item) for item in enum if isinstance(item, str)] if enum is not None else None
        )

        def allowed_for_buffer() -> frozenset[str]:
            if enum_values is None:
                return _STRING_CONTENT | {'"', "\\"}
            chars: set[str] = set()
            for value in enum_values:
                if value.startswith(buffer):
                    if len(value) == len(buffer):
                        chars.add('"')
                    else:
                        nxt = value[len(buffer)]
                        if nxt == "\\" or nxt not in _STRING_CONTENT:
                            chars.add("\\")
                        else:
                            chars.add(nxt)
            return frozenset(chars)

        while True:
            if self.at_end():
                raise _NeedMore(allowed_for_buffer())
            ch = self.text[self.pos]
            if ch == '"':
                if enum_values is not None and buffer not in enum_values:
                    raise _InvalidPrefix(f"string {buffer!r} is not in enum")
                self.pos += 1
                return
            if ch == "\\":
                self.pos += 1
                if self.at_end():
                    raise _NeedMore(_ESCAPES)
                esc = self.text[self.pos]
                if esc not in _ESCAPES:
                    raise _InvalidPrefix(f"invalid escape \\{esc}")
                self.pos += 1
                if esc == "u":
                    for _index in range(4):
                        if self.at_end():
                            raise _NeedMore(_HEX)
                        if self.text[self.pos] not in _HEX:
                            raise _InvalidPrefix("invalid unicode escape")
                        self.pos += 1
                    buffer += "?"
                else:
                    buffer += {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f"}.get(
                        esc, esc
                    )
                continue
            if enum_values is not None:
                if ch not in allowed_for_buffer():
                    raise _InvalidPrefix("string does not match enum")
            elif ch not in _STRING_CONTENT:
                raise _InvalidPrefix(f"invalid string character {ch!r}")
            buffer += ch
            self.pos += 1

    def parse_number(self, follow: frozenset[str]) -> None:
        terminators = follow | _WHITESPACE
        start = self.pos
        if self.text[self.pos] == "-":
            self.pos += 1
            if self.at_end():
                raise _NeedMore(frozenset("0123456789"))
        if self.at_end():
            raise _NeedMore(frozenset("0123456789.") | frozenset("eE") | terminators)
        if self.text[self.pos] == "0":
            self.pos += 1
            if self.at_end():
                raise _NeedMore(frozenset(".eE") | terminators)
        elif self.text[self.pos].isdigit():
            while not self.at_end() and self.text[self.pos].isdigit():
                self.pos += 1
            if self.at_end():
                raise _NeedMore(frozenset("0123456789.eE") | terminators)
        else:
            raise _InvalidPrefix("invalid number")
        if not self.at_end() and self.text[self.pos] == ".":
            self.pos += 1
            if self.at_end() or not self.text[self.pos].isdigit():
                if self.at_end():
                    raise _NeedMore(frozenset("0123456789"))
                raise _InvalidPrefix("expected digit after decimal point")
            while not self.at_end() and self.text[self.pos].isdigit():
                self.pos += 1
            if self.at_end():
                raise _NeedMore(frozenset("0123456789eE") | terminators)
        if not self.at_end() and self.text[self.pos] in "eE":
            self.pos += 1
            if self.at_end():
                raise _NeedMore(frozenset("+-0123456789"))
            if self.text[self.pos] in "+-":
                self.pos += 1
                if self.at_end():
                    raise _NeedMore(frozenset("0123456789"))
            if not self.text[self.pos].isdigit():
                raise _InvalidPrefix("expected exponent digit")
            while not self.at_end() and self.text[self.pos].isdigit():
                self.pos += 1
            if self.at_end():
                raise _NeedMore(frozenset("0123456789") | terminators)
        if self.pos == start:
            raise _InvalidPrefix("invalid number")

    def parse_object(self, node: Mapping[str, Any], follow: frozenset[str]) -> None:
        del follow
        properties = node.get("properties")
        props: Mapping[str, Any] = properties if isinstance(properties, Mapping) else {}
        required = [str(item) for item in node.get("required", [])]
        additional = node.get("additionalProperties", True) is not False
        seen: set[str] = set()
        self.pos += 1  # {
        first = True
        while True:
            while not self.at_end() and self.text[self.pos] in _WHITESPACE:
                self.pos += 1
            if self.at_end():
                chars: set[str] = set(_WHITESPACE)
                missing = [key for key in required if key not in seen]
                if (missing or first) and (props or additional):
                    chars.add('"')
                if not missing and not first:
                    chars.add("}")
                elif not missing and first:
                    chars.add('"')
                    chars.add("}")
                elif (not additional and props) or additional:
                    chars.add('"')
                raise _NeedMore(frozenset(chars))
            ch = self.text[self.pos]
            if ch == "}":
                if first and (required or not additional) and required:
                    raise _InvalidPrefix("missing required object keys")
                for key in required:
                    if key not in seen:
                        raise _InvalidPrefix(f"missing required object key {key!r}")
                self.pos += 1
                return
            if not first:
                if ch != ",":
                    raise _InvalidPrefix("expected ',' or '}' in object")
                self.pos += 1
                while not self.at_end() and self.text[self.pos] in _WHITESPACE:
                    self.pos += 1
                if self.at_end():
                    raise _NeedMore(_WHITESPACE | frozenset({'"'}))
                if self.text[self.pos] != '"':
                    raise _InvalidPrefix("expected object key string")
            elif ch != '"':
                raise _InvalidPrefix("expected object key string")
            key = self.parse_object_key(props, additional)
            if key in seen:
                raise _InvalidPrefix(f"duplicate object key {key!r}")
            if not additional and key not in props:
                raise _InvalidPrefix(f"unexpected object key {key!r}")
            seen.add(key)
            while not self.at_end() and self.text[self.pos] in _WHITESPACE:
                self.pos += 1
            if self.at_end():
                raise _NeedMore(_WHITESPACE | frozenset({":"}))
            if self.text[self.pos] != ":":
                raise _InvalidPrefix("expected ':' after object key")
            self.pos += 1
            value_node = props.get(key, {}) if key in props else {}
            follow_value = _WHITESPACE | frozenset({","})
            if all(name in seen for name in required):
                follow_value = follow_value | frozenset({"}"})
            self.parse_value(value_node, follow_value)
            first = False
            while not self.at_end() and self.text[self.pos] in _WHITESPACE:
                self.pos += 1
            if self.at_end():
                chars = set(_WHITESPACE) | {","}
                if all(name in seen for name in required):
                    chars.add("}")
                raise _NeedMore(frozenset(chars))

    def parse_object_key(self, props: Mapping[str, Any], additional: bool) -> str:
        if not additional:
            candidates = list(props.keys())
            prefix = ""
            self.pos += 1  # opening quote
            while True:
                if self.at_end():
                    allowed = {
                        value[len(prefix)]
                        for value in candidates
                        if value.startswith(prefix) and len(value) > len(prefix)
                    }
                    if prefix in candidates:
                        allowed.add('"')
                    raise _NeedMore(frozenset(allowed))
                ch = self.text[self.pos]
                if ch == '"':
                    if prefix not in candidates:
                        raise _InvalidPrefix(f"unknown object key {prefix!r}")
                    self.pos += 1
                    return prefix
                allowed = {
                    value[len(prefix)]
                    for value in candidates
                    if value.startswith(prefix) and len(value) > len(prefix)
                }
                if ch not in allowed:
                    raise _InvalidPrefix(f"key prefix {prefix + ch!r} matches no property")
                prefix += ch
                self.pos += 1
        before = self.pos
        self.parse_string(None)
        return self.text[before + 1 : self.pos - 1]

    def parse_array(self, node: Mapping[str, Any], follow: frozenset[str]) -> None:
        del follow
        items = node.get("items")
        item_node: Mapping[str, Any] = items if isinstance(items, Mapping) else {}
        self.pos += 1  # [
        first = True
        while True:
            while not self.at_end() and self.text[self.pos] in _WHITESPACE:
                self.pos += 1
            if self.at_end():
                chars = _WHITESPACE | _value_start_chars(item_node)
                chars = chars | {",", "]"} if not first else chars | {"]"}
                raise _NeedMore(chars)
            ch = self.text[self.pos]
            if ch == "]":
                self.pos += 1
                return
            if not first:
                if ch != ",":
                    raise _InvalidPrefix("expected ',' or ']' in array")
                self.pos += 1
                while not self.at_end() and self.text[self.pos] in _WHITESPACE:
                    self.pos += 1
                if self.at_end():
                    raise _NeedMore(_WHITESPACE | _value_start_chars(item_node))
            self.parse_value(item_node, _WHITESPACE | frozenset({",", "]"}))
            first = False
            while not self.at_end() and self.text[self.pos] in _WHITESPACE:
                self.pos += 1
            if self.at_end():
                raise _NeedMore(_WHITESPACE | frozenset({",", "]"}))
            if self.text[self.pos] not in {",", "]"}:
                raise _InvalidPrefix("expected ',' or ']' in array")


class Grammar(Protocol):
    """Minimal grammar protocol consumed by mask generation."""

    def allowed_next_characters(self, prefix: str) -> tuple[str, ...]: ...

    def is_complete(self, prefix: str) -> bool: ...


class JsonSchemaGrammar:
    """Deterministic prefix-realizable JSON-schema mask generator."""

    def __init__(self, schema: Mapping[str, Any]) -> None:
        if not isinstance(schema, Mapping):
            raise GrammarMaskError("schema must be a mapping")
        self._schema = dict(schema)

    @property
    def schema(self) -> dict[str, Any]:
        return dict(self._schema)

    def is_complete(self, prefix: str) -> bool:
        import json

        try:
            value = json.loads(prefix)
        except (json.JSONDecodeError, ValueError):
            return False
        return _validate_json_value(value, self._schema)

    def allowed_next_characters(self, prefix: str) -> tuple[str, ...]:
        if self.is_complete(prefix):
            return ()
        parser = _JsonPrefixParser(prefix, self._schema)
        try:
            while not parser.at_end() and parser.text[parser.pos] in _WHITESPACE:
                parser.pos += 1
            if parser.at_end():
                return tuple(sorted(_WHITESPACE | _value_start_chars(self._schema)))
            parser.parse_value(self._schema, frozenset())
            while not parser.at_end() and parser.text[parser.pos] in _WHITESPACE:
                parser.pos += 1
            if parser.at_end():
                return ()
            raise _InvalidPrefix("trailing characters after JSON value")
        except _NeedMore as need:
            return tuple(sorted(need.allowed))
        except _InvalidPrefix as exc:
            raise GrammarMaskError(str(exc)) from exc

    def mask_for_prefix(
        self, prefix: str, *, vocab_size: int = TOKENIZER_VOCAB_SIZE
    ) -> GrammarMask:
        return _build_mask(
            prefix,
            complete=self.is_complete(prefix),
            allowed_characters=self.allowed_next_characters(prefix),
            vocab_size=vocab_size,
        )


class ActionTagGrammar:
    """Deterministic finite grammar for `<action>label</action>` tags."""

    def __init__(self, actions: Sequence[str] = DEFAULT_ACTION_TAGS) -> None:
        resolved = tuple(str(action) for action in actions)
        if not resolved or any(not action.isalnum() for action in resolved):
            raise GrammarMaskError("action tags must be non-empty alphanumeric labels")
        self._candidates = tuple(f"<action>{action}</action>" for action in resolved)

    @property
    def candidates(self) -> tuple[str, ...]:
        return self._candidates

    def is_complete(self, prefix: str) -> bool:
        return prefix in self._candidates

    def allowed_next_characters(self, prefix: str) -> tuple[str, ...]:
        if self.is_complete(prefix):
            return ()
        characters: set[str] = set()
        for candidate in self._candidates:
            if candidate.startswith(prefix) and len(candidate) > len(prefix):
                characters.add(candidate[len(prefix)])
        if not characters:
            raise GrammarMaskError(f"invalid action-tag prefix {prefix!r}")
        return tuple(sorted(characters))

    def mask_for_prefix(
        self, prefix: str, *, vocab_size: int = TOKENIZER_VOCAB_SIZE
    ) -> GrammarMask:
        return _build_mask(
            prefix,
            complete=self.is_complete(prefix),
            allowed_characters=self.allowed_next_characters(prefix),
            vocab_size=vocab_size,
        )


@dataclass(frozen=True)
class GrammarMask:
    """Concrete vocabulary mask plus M5·3 TokenConstraint for one prefix."""

    prefix: str
    complete: bool
    allowed_characters: tuple[str, ...]
    allowed_token_ids: tuple[int, ...]
    vocab_size: int
    constraint: TokenConstraint
    mask: npt.NDArray[np.bool_]

    def token_is_allowed(self, token_id: int) -> bool:
        if not 0 <= token_id < self.vocab_size:
            return False
        return bool(self.mask[token_id])

    def descriptor(self) -> dict[str, object]:
        return {
            "prefix": self.prefix,
            "complete": self.complete,
            "allowed_characters": list(self.allowed_characters),
            "allowed_token_ids": list(self.allowed_token_ids),
            "vocab_size": self.vocab_size,
        }


def _build_mask(
    prefix: str,
    *,
    complete: bool,
    allowed_characters: tuple[str, ...],
    vocab_size: int,
) -> GrammarMask:
    if vocab_size < TOKENIZER_VOCAB_SIZE:
        raise GrammarMaskError("vocab_size is smaller than the reference tokenizer vocabulary")
    if complete:
        allowed_ids: tuple[int, ...] = (EOS_TOKEN_ID,)
    else:
        ids = sorted({ord(char) for char in allowed_characters if ord(char) < 256})
        if not ids:
            raise GrammarMaskError(
                f"grammar prefix {prefix!r} has no valid next token and is not complete"
            )
        allowed_ids = tuple(ids)
    mask = np.zeros(vocab_size, dtype=np.bool_)
    for token_id in allowed_ids:
        if token_id >= vocab_size:
            raise GrammarMaskError("allowed token exceeds vocabulary size")
        mask[token_id] = True
    constraint = TokenConstraint.from_mask(mask)
    return GrammarMask(
        prefix=prefix,
        complete=complete,
        allowed_characters=allowed_characters if not complete else (),
        allowed_token_ids=allowed_ids,
        vocab_size=vocab_size,
        constraint=constraint,
        mask=mask,
    )




class MaskValidityReport(StrictModel):
    """Validity check that disallowed logits are masked to -inf and allowed kept."""

    valid: bool
    allowed_count: int = Field(ge=0)
    masked_count: int = Field(ge=0)
    disallowed_finite_count: int = Field(ge=0)
    allowed_max_abs_error: float = Field(ge=0.0)
    detail: str = Field(min_length=1, max_length=1_000)


def apply_grammar_mask(
    logits: npt.NDArray[np.floating],
    grammar: JsonSchemaGrammar | ActionTagGrammar,
    prefix: str,
) -> tuple[npt.NDArray[np.float64], GrammarMask]:
    """Return raw-preserving masked logits (disallowed -> -inf) and the mask."""

    array = np.asarray(logits, dtype=np.float64)
    if array.ndim < 1:
        raise GrammarMaskError("logits must have a vocabulary dimension")
    vocab_size = int(array.shape[-1])
    mask = grammar.mask_for_prefix(prefix, vocab_size=vocab_size)
    masked = np.array(array, copy=True)
    masked[..., ~mask.mask] = -np.inf
    return masked, mask


def check_grammar_mask(
    raw_logits: npt.NDArray[np.floating],
    constrained_logits: npt.NDArray[np.floating],
    mask: GrammarMask,
    *,
    atol: float = 1e-6,
) -> MaskValidityReport:
    """Check that constrained logits are -inf on invalid tokens and match raw on valid."""

    raw = np.asarray(raw_logits, dtype=np.float64)
    constrained = np.asarray(constrained_logits, dtype=np.float64)
    if raw.shape != constrained.shape:
        raise GrammarMaskError("raw and constrained logits shapes differ")
    if raw.ndim < 1 or raw.shape[-1] != mask.vocab_size:
        raise GrammarMaskError("logits vocabulary dimension does not match grammar mask")
    allowed = mask.mask
    allowed_count = int(np.count_nonzero(allowed))
    masked_count = int(np.count_nonzero(~allowed))
    disallowed = constrained[..., ~allowed]
    disallowed_finite = int(np.count_nonzero(np.isfinite(disallowed)))
    allowed_ok = np.isfinite(raw[..., allowed]) & np.isfinite(constrained[..., allowed])
    with np.errstate(invalid="ignore"):
        overlap_ok = np.abs(constrained[..., allowed] - raw[..., allowed]) <= atol
    allowed_ok_all = bool(np.all(allowed_ok & overlap_ok)) if allowed_count else True
    if allowed_count:
        with np.errstate(invalid="ignore"):
            max_err = float(
                np.max(np.abs(constrained[..., allowed] - raw[..., allowed]))
            )
    else:
        max_err = 0.0
    valid = disallowed_finite == 0 and allowed_ok_all
    return MaskValidityReport(
        valid=valid,
        allowed_count=allowed_count,
        masked_count=masked_count,
        disallowed_finite_count=disallowed_finite,
        allowed_max_abs_error=max_err if np.isfinite(max_err) else 0.0,
        detail=(
            f"disallowed_finite={disallowed_finite}, allowed_max_abs_error="
            f"{max_err:.3e}, allowed_preserved={allowed_ok_all}"
        ),
    )


def validate_structured_cot_output(text: str) -> bool:
    """Validate structured CoT/action JSON output deterministically."""

    import json

    try:
        value = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return False
    return _validate_json_value(value, STRUCTURED_COT_SCHEMA)


def grammar_lock_gate(
    report: CapabilityProbeReport | None,
    *,
    operation: str = "cfg_grammar_lock",
) -> OperationGate:
    """Honest capability gate for CFG grammar lock / constrained logits."""

    return constrained_logits_gate(report, operation=operation)


class GrammarForwardResult(StrictModel):
    """Optional constrained forward outcome with explicit fallback reporting."""

    supported: bool
    gate: OperationGate
    raw_logits: tuple[float, ...] | None = None
    constrained_logits: tuple[float, ...] | None = None
    validity: MaskValidityReport | None = None
    fallback_reason: str | None = None


def constrain_logits_or_fallback(
    raw_logits: npt.NDArray[np.floating],
    grammar: JsonSchemaGrammar | ActionTagGrammar,
    prefix: str,
    *,
    report: CapabilityProbeReport | None,
) -> GrammarForwardResult:
    """Apply the grammar mask only when the backend proved constrained logits."""

    gate = grammar_lock_gate(report)
    if not gate.supported:
        return GrammarForwardResult(
            supported=False,
            gate=gate,
            fallback_reason=gate.reason,
        )
    masked, mask = apply_grammar_mask(raw_logits, grammar, prefix)
    validity = check_grammar_mask(raw_logits, masked, mask)
    return GrammarForwardResult(
        supported=True,
        gate=gate,
        raw_logits=tuple(float(v) for v in np.asarray(raw_logits).reshape(-1)),
        constrained_logits=tuple(float(v) for v in masked.reshape(-1)),
        validity=validity,
    )


__all__ = [
    "DEFAULT_ACTION_TAGS",
    "STRUCTURED_COT_SCHEMA",
    "ActionTagGrammar",
    "Grammar",
    "GrammarForwardResult",
    "GrammarMask",
    "GrammarMaskError",
    "JsonSchemaGrammar",
    "MaskValidityReport",
    "apply_grammar_mask",
    "check_grammar_mask",
    "constrain_logits_or_fallback",
    "grammar_lock_gate",
    "structured_cot_schema",
    "validate_structured_cot_output",
]
