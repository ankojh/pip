"""Live MLX decoder trace: ordered toggleable logits processors, JSON grammar, logprobs (P3·1).

This module bridges the deterministic numpy decoder processors in
:mod:`pip_workbenches.decoder.processors` to ``mlx_lm`` generation hooks. A
:class:`DecoderTraceSession` is exposed to ``mlx_lm.generate.generate_step`` as
one ``logits_processors`` callable plus one ``sampler`` callable, so the real
model forward pass, prompt prefill and KV cache stay inside ``mlx_lm`` while
every processor runs in float64 numpy and is measured exactly.

Processors run in the caller-supplied order and each can be toggled:

* ``temperature`` (``value == 0`` keeps only the argmax: greedy as a limit),
* ``top_k`` / ``top_p`` / ``min_p`` / ``typical_p`` (Meister et al., 2023),
* ``repetition_penalty`` (HF-style divide/multiply on seen tokens),
* ``frequency_penalty`` (additive ``penalty * count`` over a context window),
* ``logit_bias`` (explicit token-id -> additive bias map),
* ``grammar`` (JSON-schema subset of :mod:`pip_core.models.grammar`, compiled
  into an incremental byte-level pushdown recognizer and projected onto the
  real tokenizer vocabulary as an exact allowed-token mask).

Each step records the chosen token id/text, its logprob and probability under
the final sampling distribution and under the raw model distribution, Shannon
entropy, the raw top-k candidates (with the stage that eliminated each one) and
the post-stage top-k candidates with exact masked-token counts after every
enabled stage.

Sampling uses the Gumbel-max trick with a per-step noise vector drawn from
``numpy.random.PCG64(seed)``: exactly one vocabulary-sized noise vector per
step regardless of configuration, so toggling a single processor on the same
prompt and seed yields an apples-to-apples diff (the choice changes only when
the processor actually moves the winning token).

Token-probability margins are model preference measurements only; they are not
grounding certainty, truth, action safety, or permission evidence.
"""

from __future__ import annotations

import bisect
import hashlib
import importlib
import json
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pip_core.models.grammar import GrammarError, validate_json_instance
from pip_workbenches.decoder.processors import (
    MARGIN_DISCLAIMER,
    DecoderConfigurationError,
    DecoderError,
    LogitBiasConfig,
    UnsupportedGrammarConstructError,
    apply_logit_bias,
    apply_repetition_presence_penalty,
)

MLX_DECODER_API_VERSION: Final = "p3.1.mlx-decoder-trace.v1"
SAMPLER_ID: Final = "gumbel_max.pcg64.v1"
GRAMMAR_DIALECT: Final = "pip_core.models.grammar.json-schema-subset.v1"
PROCESSOR_NAMES: Final[tuple[str, ...]] = (
    "repetition_penalty",
    "frequency_penalty",
    "logit_bias",
    "grammar",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "typical_p",
)
DEFAULT_PROCESSOR_ORDER: Final[tuple[str, ...]] = PROCESSOR_NAMES
RAW_STAGE_NAME: Final = "raw_logits"
MAX_TRACE_NEW_TOKENS: Final = 256
MAX_PROMPT_TOKENS: Final = 8192
TRACE_TOP_K: Final = 5
MAX_STRUCTURAL_WHITESPACE: Final = 24
MAX_NUMBER_LITERAL_BYTES: Final = 40
MASK_CACHE_SIZE: Final = 128

KV_CACHE_EDIT_REASON: Final = (
    "The live MLX decoder path exposes logits processors and samplers only; it does not "
    "edit KV cache tensors. Named KV edits stay on the NumPy reference KV lab."
)
SPECULATIVE_REASON: Final = (
    "No pinned draft model is loaded in the MLX worker. Speculative draft/verify needs a "
    "second checkpoint with an identical tokenizer and is not an ordinary logits processor, "
    "so it is not wired on the live decoder trace path."
)

ProcessorName = Literal[
    "repetition_penalty",
    "frequency_penalty",
    "logit_bias",
    "grammar",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "typical_p",
]

_PARAM_FIELDS: Final[dict[str, frozenset[str]]] = {
    "temperature": frozenset({"value"}),
    "top_k": frozenset({"k"}),
    "top_p": frozenset({"p"}),
    "min_p": frozenset({"p"}),
    "typical_p": frozenset({"p"}),
    "repetition_penalty": frozenset({"penalty", "context_size"}),
    "frequency_penalty": frozenset({"penalty", "context_size"}),
    "logit_bias": frozenset({"biases"}),
    "grammar": frozenset({"json_schema"}),
}
_ALL_PARAM_FIELDS: Final = frozenset(
    {"value", "k", "p", "penalty", "context_size", "biases", "json_schema"}
)
_PARAM_DEFAULTS: Final[dict[str, dict[str, Any]]] = {
    "temperature": {"value": 0.7},
    "top_k": {"k": 40},
    "top_p": {"p": 0.95},
    "min_p": {"p": 0.05},
    "typical_p": {"p": 0.9},
    "repetition_penalty": {"penalty": 1.1, "context_size": 64},
    "frequency_penalty": {"penalty": 0.3, "context_size": 64},
    "logit_bias": {"biases": {}},
    "grammar": {"json_schema": None},
}


class DecoderTraceCancelled(DecoderError):
    """The trace was cancelled cooperatively between decoder steps."""


# MARK: - Request contract


class ProcessorSpec(BaseModel):
    """One ordered, toggleable logits processor and its explicit parameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: ProcessorName
    enabled: bool = True
    value: float | None = None
    k: int | None = None
    p: float | None = None
    penalty: float | None = None
    context_size: int | None = None
    biases: dict[int, float] | None = None
    json_schema: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _params_valid(self) -> ProcessorSpec:
        allowed = _PARAM_FIELDS[self.name]
        for param in sorted(_ALL_PARAM_FIELDS - allowed):
            if getattr(self, param) is not None:
                raise ValueError(f"processor {self.name!r} does not accept parameter {param!r}")
        if self.value is not None and (
            not math.isfinite(self.value) or not 0.0 <= self.value <= 10.0
        ):
            raise ValueError("temperature value must be within 0.0...10.0 (0 = greedy argmax)")
        if self.k is not None and not 1 <= self.k <= 1_000_000:
            raise ValueError("top_k k must be within 1...1000000")
        if self.p is not None:
            if not math.isfinite(self.p):
                raise ValueError(f"{self.name} p must be finite")
            if self.name == "min_p" and not 0.0 <= self.p <= 1.0:
                raise ValueError("min_p p must be within 0.0...1.0")
            if self.name in {"top_p", "typical_p"} and not 0.0 < self.p <= 1.0:
                raise ValueError(f"{self.name} p must be within (0.0, 1.0]")
        if self.penalty is not None:
            if not math.isfinite(self.penalty):
                raise ValueError(f"{self.name} penalty must be finite")
            if self.name == "repetition_penalty" and not 1.0 <= self.penalty <= 10.0:
                raise ValueError("repetition_penalty penalty must be within 1.0...10.0")
            if self.name == "frequency_penalty" and not -2.0 <= self.penalty <= 2.0:
                raise ValueError("frequency_penalty penalty must be within -2.0...2.0")
        if self.context_size is not None and not 1 <= self.context_size <= 8192:
            raise ValueError("context_size must be within 1...8192")
        if self.biases is not None:
            if len(self.biases) > 4096:
                raise ValueError("logit_bias accepts at most 4096 entries")
            LogitBiasConfig(biases={int(k): float(v) for k, v in self.biases.items()})
        if self.name == "grammar" and self.enabled and self.json_schema is None:
            raise ValueError("an enabled grammar processor requires json_schema")
        return self

    def effective_params(self) -> dict[str, Any]:
        """Explicit parameters merged over the documented defaults."""

        params = dict(_PARAM_DEFAULTS[self.name])
        for param in _PARAM_FIELDS[self.name]:
            current = getattr(self, param)
            if current is not None:
                params[param] = current
        if self.name == "logit_bias":
            params["biases"] = {int(k): float(v) for k, v in dict(params["biases"]).items()}
        return params

    def echo(self) -> dict[str, Any]:
        """JSON-ready echo of this processor with effective parameters."""

        params = self.effective_params()
        if self.name == "logit_bias":
            params["biases"] = {str(k): v for k, v in sorted(params["biases"].items())}
        return {"name": self.name, "enabled": self.enabled, "params": params}


def default_processor_specs() -> tuple[ProcessorSpec, ...]:
    """Documented default ordered pipeline (grammar/penalties/typical/top-k off)."""

    return (
        ProcessorSpec(name="repetition_penalty", enabled=False),
        ProcessorSpec(name="frequency_penalty", enabled=False),
        ProcessorSpec(name="logit_bias", enabled=True),
        ProcessorSpec(name="grammar", enabled=False),
        ProcessorSpec(name="temperature", enabled=True),
        ProcessorSpec(name="top_k", enabled=False),
        ProcessorSpec(name="top_p", enabled=True),
        ProcessorSpec(name="min_p", enabled=True),
        ProcessorSpec(name="typical_p", enabled=False),
    )


class TraceMessage(BaseModel):
    """One chat message for chat-template prompt rendering."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=32_000)


class DecoderTraceRequest(BaseModel):
    """``POST /v1/labs/decoder/trace`` request body."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str | None = Field(default=None, min_length=1, max_length=1024)
    prompt: str | None = Field(default=None, max_length=32_000)
    messages: tuple[TraceMessage, ...] | None = Field(default=None, max_length=64)
    system_prompt: str | None = Field(default=None, max_length=8_000)
    use_chat_template: bool = True
    enable_thinking: bool = False
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    max_new_tokens: int = Field(default=32, ge=1, le=MAX_TRACE_NEW_TOKENS)
    top_k_trace: int = Field(default=TRACE_TOP_K, ge=1, le=10)
    processors: tuple[ProcessorSpec, ...] = Field(
        default_factory=default_processor_specs, max_length=16
    )

    @model_validator(mode="after")
    def _prompt_and_processors_valid(self) -> DecoderTraceRequest:
        has_prompt = self.prompt is not None and bool(self.prompt.strip())
        has_messages = bool(self.messages)
        if has_prompt == has_messages:
            raise ValueError("provide exactly one of a non-empty prompt or messages")
        names = [spec.name for spec in self.processors]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"each processor may appear once; duplicated: {duplicates}")
        return self

    def chat_messages(self) -> list[dict[str, str]]:
        """Messages for chat-template rendering (system prompt first)."""

        rendered: list[dict[str, str]] = []
        if self.system_prompt:
            rendered.append({"role": "system", "content": self.system_prompt})
        if self.messages:
            rendered.extend({"role": m.role, "content": m.content} for m in self.messages)
        elif self.prompt is not None:
            rendered.append({"role": "user", "content": self.prompt})
        return rendered

    def enabled_processors(self) -> list[ProcessorSpec]:
        return [spec for spec in self.processors if spec.enabled]

    def grammar_schema(self) -> dict[str, Any] | None:
        for spec in self.processors:
            if spec.name == "grammar" and spec.enabled:
                return spec.json_schema
        return None

    def compile_grammar(self) -> JsonSchemaGrammar | None:
        """Compile the enabled grammar schema or fail closed with an exact reason."""

        schema = self.grammar_schema()
        return compile_json_schema(schema) if schema is not None else None


# MARK: - Vocabulary


def _gpt2_unicode_to_byte() -> dict[str, int]:
    """Inverse of the GPT-2 byte-level BPE ``bytes_to_unicode`` table."""

    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    byte_values = list(printable)
    code_points = list(printable)
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            code_points.append(256 + extra)
            extra += 1
    return {chr(cp): bv for bv, cp in zip(byte_values, code_points, strict=True)}


_UNICODE_TO_BYTE: Final = _gpt2_unicode_to_byte()


@dataclass(frozen=True)
class TokenVocabulary:
    """Exact token-id -> raw byte table aligned with the model's logits axis."""

    token_bytes: tuple[bytes | None, ...]
    eos_token_ids: tuple[int, ...]
    special_text: Mapping[int, str] = field(default_factory=dict)
    source: str = "tokenizer"

    @property
    def size(self) -> int:
        return len(self.token_bytes)

    def text(self, token_id: int) -> str:
        if token_id in self.special_text:
            return self.special_text[token_id]
        if not 0 <= token_id < len(self.token_bytes):
            return f"<id:{token_id}>"
        raw = self.token_bytes[token_id]
        if raw is None:
            return f"<id:{token_id}>"
        return raw.decode("utf-8", errors="replace")

    def decode(self, token_ids: Sequence[int]) -> bytes:
        out = bytearray()
        for token in token_ids:
            raw = self.token_bytes[token] if 0 <= token < len(self.token_bytes) else None
            if raw is not None:
                out.extend(raw)
        return bytes(out)


def build_vocabulary_from_tokenizer(tokenizer: Any, vocab_size: int) -> TokenVocabulary:
    """Build the exact byte table from an ``mlx_lm`` ``TokenizerWrapper``.

    Byte-level BPE tokens are mapped through the GPT-2 unicode table, SPM tokens
    through ``<0xXX>`` byte fallback and ``U+2581`` spaces. Special/added tokens
    and logits-axis padding have no bytes and are never grammar-legal (EOS is
    handled separately).
    """

    count = len(tokenizer)
    detokenizer = getattr(tokenizer, "_detokenizer", None)
    kind = type(detokenizer).__name__ if detokenizer is not None else ""
    tokenmap = getattr(detokenizer, "tokenmap", None)
    special: dict[int, str] = {}
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(added, Mapping):
        for token_id, token in added.items():
            special[int(token_id)] = str(getattr(token, "content", token))
    for token_id in list(getattr(tokenizer, "all_special_ids", None) or []):
        special.setdefault(int(token_id), f"<special:{int(token_id)}>")

    table: list[bytes | None] = []
    if tokenmap is not None and len(tokenmap) >= count and "BPE" in kind:
        for piece in tokenmap[:count]:
            try:
                table.append(bytes(_UNICODE_TO_BYTE[ch] for ch in str(piece)))
            except KeyError:
                table.append(None)
    elif tokenmap is not None and len(tokenmap) >= count and "SPM" in kind:
        for piece in tokenmap[:count]:
            raw = piece if isinstance(piece, bytes) else str(piece).encode("utf-8")
            table.append(raw.replace("▁".encode(), b" "))
    else:
        for token_id in range(count):
            text = str(tokenizer.decode([token_id]))
            table.append(None if "�" in text else text.encode("utf-8"))
    for token_id in special:
        if 0 <= token_id < len(table):
            table[token_id] = None
    if len(table) < vocab_size:
        table.extend([None] * (vocab_size - len(table)))
    table = table[:vocab_size]

    eos: set[int] = set()
    for token_id in list(getattr(tokenizer, "eos_token_ids", None) or []):
        eos.add(int(token_id))
    eos_single = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_single, int):
        eos.add(eos_single)
    eos_ids = tuple(sorted(token for token in eos if 0 <= token < vocab_size))
    for token_id in eos_ids:
        special.setdefault(token_id, f"<eos:{token_id}>")
    return TokenVocabulary(
        token_bytes=tuple(table),
        eos_token_ids=eos_ids,
        special_text=special,
        source=f"tokenizer:{kind or 'naive'}",
    )


# MARK: - JSON-schema grammar (pip_core.models.grammar subset)


@dataclass(frozen=True, eq=False)
class _SchemaNode:
    """Compiled schema node; identity-hashed so parser frames can reference it."""

    kind: str  # object | array | string | number | integer | literal | any
    properties: tuple[tuple[str, _SchemaNode], ...] = ()
    required: frozenset[str] = frozenset()
    additional: bool = True
    items: _SchemaNode | None = None
    literals: tuple[bytes, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def property_node(self, key: str) -> _SchemaNode | None:
        for name, node in self.properties:
            if name == key:
                return node
        return None


_ANY: Final = _SchemaNode(kind="any")
_ANY_OBJECT: Final = _SchemaNode(kind="object", additional=True)
_ANY_ARRAY: Final = _SchemaNode(kind="array", items=_ANY)
_ANY_NUMBER: Final = _SchemaNode(kind="number")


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


def _bound(schema: Mapping[str, Any], key: str, path: str) -> float | None:
    raw = schema.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        raise UnsupportedGrammarConstructError(f"{path}.{key} must be a finite number")
    return float(raw)


def _compile_node(schema: Mapping[str, Any], path: str) -> _SchemaNode:
    schema_type = schema.get("type")
    enum = schema.get("enum")
    if enum is not None:
        if not isinstance(enum, list) or not enum:
            raise UnsupportedGrammarConstructError(f"{path}.enum must be a non-empty array")
        literals: list[bytes] = []
        for value in enum:
            if not _type_matches(value, schema_type):
                raise UnsupportedGrammarConstructError(
                    f"{path}.enum value {value!r} does not match type {schema_type!r}"
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise UnsupportedGrammarConstructError(f"{path}.enum values must be finite")
            rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
            if rendered not in literals:
                literals.append(rendered)
        return _SchemaNode(kind="literal", literals=tuple(literals))
    if schema_type == "boolean":
        return _SchemaNode(kind="literal", literals=(b"true", b"false"))
    if schema_type == "string":
        return _SchemaNode(kind="string")
    if schema_type in {"number", "integer"}:
        minimum = _bound(schema, "minimum", path)
        maximum = _bound(schema, "maximum", path)
        if minimum is not None and maximum is not None and minimum > maximum:
            raise UnsupportedGrammarConstructError(f"{path} minimum exceeds maximum")
        return _SchemaNode(kind=str(schema_type), minimum=minimum, maximum=maximum)
    if schema_type == "object":
        raw_props = schema.get("properties", {})
        assert isinstance(raw_props, Mapping)
        props = tuple(
            (str(name), _compile_node(child, f"{path}.{name}"))
            for name, child in raw_props.items()
        )
        required = frozenset(str(name) for name in schema.get("required", []))
        additional = schema.get("additionalProperties", True) is True
        return _SchemaNode(
            kind="object", properties=props, required=required, additional=additional
        )
    if schema_type == "array":
        items = schema.get("items")
        assert isinstance(items, Mapping)
        return _SchemaNode(kind="array", items=_compile_node(items, f"{path}[]"))
    raise UnsupportedGrammarConstructError(f"unsupported grammar type {schema_type!r} at {path}")


@dataclass(frozen=True, eq=False)
class JsonSchemaGrammar:
    """A compiled JSON-schema subset grammar with final runtime validation."""

    schema: dict[str, Any]
    root: _SchemaNode
    schema_sha256: str
    dialect: str = GRAMMAR_DIALECT

    def validate_output(self, raw: bytes, *, complete: bool) -> dict[str, Any]:
        """Final runtime validation: strict UTF-8, JSON parse and schema check."""

        errors: list[str] = []
        parsed_ok = False
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"invalid UTF-8 output: {exc}")
            text = None
        if text is not None:
            try:
                parsed = json.loads(text)
                parsed_ok = True
            except json.JSONDecodeError as exc:
                errors.append(f"json_parse_error: {exc.msg} at char {exc.pos}")
            else:
                errors.extend(validate_json_instance(parsed, self.schema))
        return {
            "dialect": self.dialect,
            "schema_sha256": self.schema_sha256,
            "grammar_complete": complete,
            "json_parse_ok": parsed_ok,
            "valid": parsed_ok and not errors and complete,
            "errors": errors,
        }


def compile_json_schema(schema: Any) -> JsonSchemaGrammar:
    """Compile a schema in the :mod:`pip_core.models.grammar` subset or fail closed."""

    if not isinstance(schema, Mapping):
        raise UnsupportedGrammarConstructError("grammar json_schema must be a JSON object")
    schema_dict = dict(schema)
    try:
        validate_json_instance(None, schema_dict)
    except GrammarError as exc:
        raise UnsupportedGrammarConstructError(
            f"{exc}; supported dialect {GRAMMAR_DIALECT}: type object/array/string/number/"
            "integer/boolean, properties, required, additionalProperties, items, enum, "
            "minimum, maximum"
        ) from exc
    root = _compile_node(schema_dict, "$")
    canonical = json.dumps(schema_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return JsonSchemaGrammar(
        schema=schema_dict,
        root=root,
        schema_sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )


GrammarState = tuple[tuple[Any, ...], ...]

_WS: Final = frozenset(b" \t\n\r")
_DIGITS: Final = frozenset(b"0123456789")
_HEX: Final = frozenset(b"0123456789abcdefABCDEF")
_ESCAPES: Final = frozenset(b'"\\/bfnrt')
_NUM_ACCEPT: Final = frozenset({"zero", "int", "frac", "expdig"})
_DONE: Final[GrammarState] = (("D",),)


class _Refeed:
    __slots__ = ("stack",)

    def __init__(self, stack: GrammarState) -> None:
        self.stack = stack


def _json_key(name: str) -> bytes:
    return json.dumps(name, ensure_ascii=False).encode("utf-8")


class JsonGrammarMatcher:
    """Incremental byte-level pushdown recognizer for a compiled JSON grammar.

    States are immutable tuples of frames, so they can be cached and shared
    across candidate tokens. ``feed_byte`` returns ``None`` when a byte can
    never be extended to a document accepted by the grammar.
    """

    def __init__(self, grammar: JsonSchemaGrammar) -> None:
        self._grammar = grammar

    @property
    def grammar(self) -> JsonSchemaGrammar:
        return self._grammar

    def initial_state(self) -> GrammarState:
        # Root values start immediately: no leading whitespace.
        return (("V", self._grammar.root, 0, False),)

    def feed_bytes(self, state: GrammarState | None, raw: bytes) -> GrammarState | None:
        current = state
        for byte in raw:
            if current is None:
                return None
            current = self.feed_byte(current, byte)
        return current

    def accepts_eof(self, state: GrammarState) -> bool:
        if state == _DONE:
            return True
        if len(state) == 1:
            top = state[0]
            if top[0] == "N":
                return bool(top[2] in _NUM_ACCEPT) and self._number_in_bounds(top[1], top[3])
            if top[0] == "L":
                return any(len(candidate) == top[2] for candidate in top[1])
        return False

    def is_free_string(self, state: GrammarState) -> bool:
        top = state[-1]
        return bool(top[0] == "S" and top[2] == 0 and top[3] == 0)

    def feed_byte(self, state: GrammarState, byte: int) -> GrammarState | None:
        stack = state
        while True:
            if not stack:
                return None
            top = stack[-1]
            rest = stack[:-1]
            kind = top[0]
            result: GrammarState | _Refeed | None
            if kind == "S":
                result = self._feed_string(rest, top, byte)
            elif kind == "V":
                result = self._feed_value_start(rest, top, byte)
            elif kind == "O":
                result = self._feed_object(rest, top, byte)
            elif kind == "A":
                result = self._feed_array(rest, top, byte)
            elif kind == "L":
                result = self._feed_literal(rest, top, byte)
            elif kind == "N":
                result = self._feed_number(rest, top, byte)
            else:
                return None
            if isinstance(result, _Refeed):
                stack = result.stack
                continue
            return result

    # Completion -----------------------------------------------------------

    def _complete(self, rest: GrammarState, key: str | None) -> GrammarState | None:
        if not rest:
            return _DONE
        parent = rest[-1]
        prest = rest[:-1]
        if parent[0] == "O":
            _, node, phase, seen, pkey, _ws = parent
            if phase == 5:
                if key is None:
                    return None
                if not node.additional and node.property_node(key) is None:
                    return None
                return (*prest, ("O", node, 1, seen, key, 0))
            if phase == 4:
                return (*prest, ("O", node, 2, seen | {pkey}, None, 0))
            return None
        if parent[0] == "A":
            _, node, phase, count, _ws = parent
            if phase == 4:
                return (*prest, ("A", node, 2, count + 1, 0))
            return None
        return None

    # Frames ---------------------------------------------------------------

    def _feed_value_start(
        self, rest: GrammarState, top: tuple[Any, ...], byte: int
    ) -> GrammarState | _Refeed | None:
        _, node, ws, allow_ws = top
        if byte in _WS:
            if allow_ws and ws < MAX_STRUCTURAL_WHITESPACE:
                return (*rest, ("V", node, ws + 1, allow_ws))
            return None
        kind = node.kind
        if kind == "literal":
            return self._start_literal(rest, node.literals, byte, "v")
        if kind in {"object", "any"} and byte == 0x7B:
            target = node if kind == "object" else _ANY_OBJECT
            return (*rest, ("O", target, 0, frozenset(), None, 0))
        if kind in {"array", "any"} and byte == 0x5B:
            target = node if kind == "array" else _ANY_ARRAY
            return (*rest, ("A", target, 0, 0, 0))
        if kind in {"string", "any"} and byte == 0x22:
            return (*rest, ("S", "v", 0, 0, None))
        if kind in {"number", "integer", "any"} and (byte == 0x2D or byte in _DIGITS):
            target = node if kind != "any" else _ANY_NUMBER
            state = "sign" if byte == 0x2D else ("zero" if byte == 0x30 else "int")
            buf = bytes([byte])
            if not self._integer_prefix_viable(target, buf):
                return None
            return (*rest, ("N", target, state, buf))
        if kind == "any" and byte in (0x74, 0x66, 0x6E):
            return self._start_literal(rest, (b"true", b"false", b"null"), byte, "v")
        return None

    def _start_literal(
        self, rest: GrammarState, candidates: tuple[bytes, ...], byte: int, role: str
    ) -> GrammarState | None:
        matched = tuple(c for c in candidates if c and c[0] == byte)
        if not matched:
            return None
        return self._literal_after(rest, matched, 1, role)

    def _literal_after(
        self, rest: GrammarState, candidates: tuple[bytes, ...], pos: int, role: str
    ) -> GrammarState | None:
        if all(len(c) == pos for c in candidates):
            key = json.loads(candidates[0].decode("utf-8")) if role == "k" else None
            return self._complete(rest, key)
        return (*rest, ("L", candidates, pos, role))

    def _feed_literal(
        self, rest: GrammarState, top: tuple[Any, ...], byte: int
    ) -> GrammarState | _Refeed | None:
        _, candidates, pos, role = top
        cont = tuple(c for c in candidates if len(c) > pos and c[pos] == byte)
        if cont:
            return self._literal_after(rest, cont, pos + 1, role)
        done = [c for c in candidates if len(c) == pos]
        if done:
            key = json.loads(done[0].decode("utf-8")) if role == "k" else None
            completed = self._complete(rest, key)
            return None if completed is None else _Refeed(completed)
        return None

    def _feed_string(
        self, rest: GrammarState, top: tuple[Any, ...], byte: int
    ) -> GrammarState | None:
        _, role, esc, u8, buf = top
        collect = buf is not None
        nbuf = (buf + bytes([byte])) if collect else None
        if u8:
            if 0x80 <= byte <= 0xBF:
                return (*rest, ("S", role, esc, u8 - 1, nbuf))
            return None
        if esc == 1:
            if byte in _ESCAPES:
                return (*rest, ("S", role, 0, 0, nbuf))
            if byte == 0x75:
                return (*rest, ("S", role, 5, 0, nbuf))
            return None
        if esc >= 2:
            if byte not in _HEX:
                return None
            return (*rest, ("S", role, esc - 1 if esc > 2 else 0, 0, nbuf))
        if byte == 0x22:
            if role == "k":
                try:
                    key = json.loads(b'"' + (buf or b"") + b'"')
                except (json.JSONDecodeError, UnicodeDecodeError):
                    return None
                return self._complete(rest, str(key))
            return self._complete(rest, None)
        if byte == 0x5C:
            return (*rest, ("S", role, 1, 0, nbuf))
        if byte < 0x20:
            return None
        if byte < 0x80:
            return (*rest, ("S", role, 0, 0, nbuf))
        if 0xC2 <= byte <= 0xDF:
            need = 1
        elif 0xE0 <= byte <= 0xEF:
            need = 2
        elif 0xF0 <= byte <= 0xF4:
            need = 3
        else:
            return None
        return (*rest, ("S", role, 0, need, nbuf))

    def _feed_object(
        self, rest: GrammarState, top: tuple[Any, ...], byte: int
    ) -> GrammarState | None:
        _, node, phase, seen, key, ws = top
        if byte in _WS:
            if phase in (0, 1, 2, 3) and ws < MAX_STRUCTURAL_WHITESPACE:
                return (*rest, ("O", node, phase, seen, key, ws + 1))
            return None
        if phase in (0, 3):
            if byte == 0x7D and phase == 0:
                return self._complete(rest, None) if node.required <= seen else None
            if byte == 0x22:
                base = (*rest, ("O", node, 5, seen, None, 0))
                if node.additional:
                    return (*base, ("S", "k", 0, 0, b""))
                remaining = tuple(
                    _json_key(name) for name, _child in node.properties if name not in seen
                )
                if not remaining:
                    return None
                return self._literal_after(base, remaining, 1, "k")
            return None
        if phase == 1:
            if byte == 0x3A:
                value_node = node.property_node(key)
                if value_node is None:
                    value_node = _ANY if node.additional else None
                if value_node is None:
                    return None
                return (*rest, ("O", node, 4, seen, key, 0), ("V", value_node, 0, True))
            return None
        if phase == 2:
            if byte == 0x2C:
                more = node.additional or any(n not in seen for n, _c in node.properties)
                return (*rest, ("O", node, 3, seen, None, 0)) if more else None
            if byte == 0x7D:
                return self._complete(rest, None) if node.required <= seen else None
        return None

    def _feed_array(
        self, rest: GrammarState, top: tuple[Any, ...], byte: int
    ) -> GrammarState | _Refeed | None:
        _, node, phase, count, ws = top
        if byte in _WS:
            if phase in (0, 2, 3) and ws < MAX_STRUCTURAL_WHITESPACE:
                return (*rest, ("A", node, phase, count, ws + 1))
            return None
        if phase == 0 and byte == 0x5D:
            return self._complete(rest, None)
        if phase in (0, 3):
            items = node.items or _ANY
            return _Refeed((*rest, ("A", node, 4, count, 0), ("V", items, 0, True)))
        if phase == 2:
            if byte == 0x2C:
                return (*rest, ("A", node, 3, count, 0))
            if byte == 0x5D:
                return self._complete(rest, None)
        return None

    def _feed_number(
        self, rest: GrammarState, top: tuple[Any, ...], byte: int
    ) -> GrammarState | _Refeed | None:
        _, node, state, buf = top
        integer = node.kind == "integer"
        nxt: str | None = None
        if byte in _DIGITS:
            nxt = {
                "sign": "zero" if byte == 0x30 else "int",
                "int": "int",
                "dot": "frac",
                "frac": "frac",
                "exp": "expdig",
                "expsign": "expdig",
                "expdig": "expdig",
            }.get(state)
        elif byte == 0x2E and not integer and state in ("zero", "int"):
            nxt = "dot"
        elif byte in (0x65, 0x45) and not integer and state in ("zero", "int", "frac"):
            nxt = "exp"
        elif byte in (0x2B, 0x2D) and state == "exp":
            nxt = "expsign"
        if nxt is not None:
            nbuf = buf + bytes([byte])
            if len(nbuf) > MAX_NUMBER_LITERAL_BYTES:
                return None
            if not self._integer_prefix_viable(node, nbuf):
                return None
            return (*rest, ("N", node, nxt, nbuf))
        if state in _NUM_ACCEPT and self._number_in_bounds(node, buf):
            completed = self._complete(rest, None)
            return None if completed is None else _Refeed(completed)
        return None

    @staticmethod
    def _number_in_bounds(node: _SchemaNode, buf: bytes) -> bool:
        if node.minimum is None and node.maximum is None:
            return True
        try:
            value = float(buf.decode("ascii"))
        except ValueError:
            return False
        if not math.isfinite(value):
            return False
        if node.minimum is not None and value < node.minimum:
            return False
        return not (node.maximum is not None and value > node.maximum)

    @staticmethod
    def _integer_prefix_viable(node: _SchemaNode, buf: bytes) -> bool:
        """Prune integer prefixes whose every extension leaves the bounds."""

        if node.kind != "integer" or buf in (b"-", b""):
            return True
        value = int(buf.decode("ascii"))
        negative = buf.startswith(b"-")
        if node.maximum is not None and not negative and value > node.maximum:
            return False
        return not (node.minimum is not None and negative and value < node.minimum)


class GrammarTokenIndex:
    """Sorted byte index of a vocabulary for exact grammar token masking."""

    def __init__(self, vocabulary: TokenVocabulary) -> None:
        self.vocab_size = vocabulary.size
        entries = sorted(
            (raw, token_id)
            for token_id, raw in enumerate(vocabulary.token_bytes)
            if raw is not None and len(raw) > 0
        )
        self.sorted_bytes: list[bytes] = [raw for raw, _ in entries]
        self.sorted_ids: npt.NDArray[np.int64] = np.array(
            [token_id for _, token_id in entries], dtype=np.int64
        )
        plain = np.zeros(self.vocab_size, dtype=np.bool_)
        special_ids: list[int] = []
        special_bytes: list[bytes] = []
        for raw, token_id in entries:
            if _is_plain_string_chunk(raw):
                plain[token_id] = True
            else:
                special_ids.append(token_id)
                special_bytes.append(raw)
        self.plain_string_mask = plain
        self.special_ids = special_ids
        self.special_bytes = special_bytes
        self.eos_token_ids = tuple(
            token for token in vocabulary.eos_token_ids if 0 <= token < self.vocab_size
        )
        self.token_bytes = vocabulary.token_bytes


def _is_plain_string_chunk(raw: bytes) -> bool:
    if b'"' in raw or b"\\" in raw or any(byte < 0x20 for byte in raw):
        return False
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


class GrammarMasker:
    """Exact allowed-token masks for a grammar over one vocabulary index."""

    def __init__(self, grammar: JsonSchemaGrammar, index: GrammarTokenIndex) -> None:
        self.matcher = JsonGrammarMatcher(grammar)
        self.index = index
        self._cache: OrderedDict[GrammarState, npt.NDArray[np.bool_]] = OrderedDict()

    def initial_state(self) -> GrammarState:
        return self.matcher.initial_state()

    def advance(self, state: GrammarState, token_id: int) -> GrammarState | None:
        if token_id in self.index.eos_token_ids:
            return _DONE if self.matcher.accepts_eof(state) else None
        if not 0 <= token_id < self.index.vocab_size:
            return None
        raw = self.index.token_bytes[token_id]
        if not raw:
            return None
        return self.matcher.feed_bytes(state, raw)

    def allowed_mask(self, state: GrammarState) -> npt.NDArray[np.bool_]:
        cached = self._cache.get(state)
        if cached is not None:
            self._cache.move_to_end(state)
            return cached
        mask = np.zeros(self.index.vocab_size, dtype=np.bool_)
        if state != _DONE:
            if self.matcher.is_free_string(state):
                mask |= self.index.plain_string_mask
                feed = self.matcher.feed_bytes
                for token_id, raw in zip(
                    self.index.special_ids, self.index.special_bytes, strict=True
                ):
                    if feed(state, raw) is not None:
                        mask[token_id] = True
            else:
                self._dfs(state, 0, len(self.index.sorted_bytes), 0, mask)
        if self.matcher.accepts_eof(state):
            for token in self.index.eos_token_ids:
                mask[token] = True
        self._cache[state] = mask
        if len(self._cache) > MASK_CACHE_SIZE:
            self._cache.popitem(last=False)
        return mask

    def _dfs(
        self,
        state: GrammarState,
        lo: int,
        hi: int,
        depth: int,
        mask: npt.NDArray[np.bool_],
    ) -> None:
        sorted_bytes = self.index.sorted_bytes
        sorted_ids = self.index.sorted_ids
        pos = lo
        while pos < hi:
            raw = sorted_bytes[pos]
            if len(raw) == depth:
                pos += 1
                continue
            byte = raw[depth]
            if byte < 255:
                upper = raw[:depth] + bytes([byte + 1])
                end = bisect.bisect_left(sorted_bytes, upper, pos, hi)
            else:
                end = hi
            next_state = self.matcher.feed_byte(state, byte)
            if next_state is not None:
                cursor = pos
                while cursor < end and len(sorted_bytes[cursor]) == depth + 1:
                    mask[sorted_ids[cursor]] = True
                    cursor += 1
                if cursor < end:
                    self._dfs(next_state, cursor, end, depth + 1, mask)
            pos = end


# MARK: - Numeric helpers


def _logsumexp(x: npt.NDArray[np.float64]) -> float:
    finite = np.isfinite(x)
    if not bool(np.any(finite)):
        return -math.inf
    peak = float(np.max(x[finite]))
    return peak + math.log(float(np.sum(np.exp(x[finite] - peak))))


def _log_probs(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    lse = _logsumexp(x)
    if not math.isfinite(lse):
        return np.full_like(x, -np.inf)
    return np.where(np.isfinite(x), x - lse, -np.inf)


def _entropy_nats(log_probs: npt.NDArray[np.float64]) -> float:
    finite = np.isfinite(log_probs)
    if not bool(np.any(finite)):
        return 0.0
    lp = log_probs[finite]
    return max(0.0, -float(np.sum(np.exp(lp) * lp)))


def _descending_finite(x: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    """Finite token ids by descending value, ties broken by ascending id."""

    idx = np.flatnonzero(np.isfinite(x))
    order = np.argsort(-x[idx], kind="stable")
    return np.asarray(idx[order], dtype=np.int64)


def _top_ids(x: npt.NDArray[np.float64], count: int) -> list[int]:
    """Top ``count`` finite ids by value, ties broken by ascending id."""

    finite = np.isfinite(x)
    total = int(np.count_nonzero(finite))
    if total == 0:
        return []
    if total > count * 4:
        filled = np.where(finite, x, -np.inf)
        part = np.argpartition(-filled, count - 1)[:count]
        # Every id tied with the boundary value joins the candidates so the
        # ascending-id tie-break stays deterministic.
        boundary = float(np.min(filled[part]))
        candidates = np.flatnonzero(filled >= boundary)
    else:
        candidates = np.flatnonzero(finite)
    order = np.lexsort((candidates, -x[candidates]))
    return [int(candidates[i]) for i in order[:count]]


def _keep_only(x: npt.NDArray[np.float64], keep: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
    out = np.full_like(x, -np.inf)
    out[keep] = x[keep]
    return out


def _rank_of(x: npt.NDArray[np.float64], token_id: int) -> int | None:
    value = x[token_id]
    if not math.isfinite(float(value)):
        return None
    greater = int(np.count_nonzero(x > value))
    ties_before = int(np.count_nonzero(x[:token_id] == value))
    return greater + ties_before + 1


# MARK: - Processors (float64 numpy, -inf == masked)


def stage_temperature(x: npt.NDArray[np.float64], value: float) -> npt.NDArray[np.float64]:
    if value == 0.0:
        finite = np.isfinite(x)
        if not bool(np.any(finite)):
            return np.array(x, copy=True)
        best = int(np.argmax(np.where(finite, x, -np.inf)))
        return _keep_only(x, np.array([best], dtype=np.int64))
    return np.asarray(x / value, dtype=np.float64)


def stage_top_k(x: npt.NDArray[np.float64], k: int) -> npt.NDArray[np.float64]:
    order = _descending_finite(x)
    if order.size <= k:
        return np.array(x, copy=True)
    return _keep_only(x, order[:k])


def _nucleus_prefix(probs: npt.NDArray[np.float64], order: npt.NDArray[np.int64], p: float) -> int:
    cumulative = np.cumsum(probs[order])
    cut = int(np.searchsorted(cumulative, p - 1e-12, side="left"))
    return max(1, min(order.size, cut + 1))


def stage_top_p(x: npt.NDArray[np.float64], p: float) -> npt.NDArray[np.float64]:
    if p >= 1.0:
        return np.array(x, copy=True)
    order = _descending_finite(x)
    if order.size == 0:
        return np.array(x, copy=True)
    probs = np.exp(_log_probs(x))
    return _keep_only(x, order[: _nucleus_prefix(probs, order, p)])


def stage_min_p(x: npt.NDArray[np.float64], p: float) -> npt.NDArray[np.float64]:
    finite = np.isfinite(x)
    if p <= 0.0 or not bool(np.any(finite)):
        return np.array(x, copy=True)
    probs = np.exp(_log_probs(x))
    threshold = p * float(np.max(probs))
    keep = np.flatnonzero(finite & (probs >= threshold))
    return _keep_only(x, np.asarray(keep, dtype=np.int64))


def stage_typical_p(x: npt.NDArray[np.float64], p: float) -> npt.NDArray[np.float64]:
    if p >= 1.0:
        return np.array(x, copy=True)
    log_probs = _log_probs(x)
    idx = np.flatnonzero(np.isfinite(log_probs))
    if idx.size == 0:
        return np.array(x, copy=True)
    probs = np.exp(log_probs[idx])
    entropy = -float(np.sum(probs * log_probs[idx]))
    score = np.abs(-log_probs[idx] - entropy)
    order = np.asarray(idx[np.argsort(score, kind="stable")], dtype=np.int64)
    full_probs = np.zeros_like(x)
    full_probs[idx] = probs
    return _keep_only(x, order[: _nucleus_prefix(full_probs, order, p)])


def stage_repetition_penalty(
    x: npt.NDArray[np.float64], history: Sequence[int], penalty: float, context_size: int
) -> npt.NDArray[np.float64]:
    window = list(history[-context_size:]) if context_size > 0 else []
    if penalty == 1.0 or not window:
        return np.array(x, copy=True)
    return apply_repetition_presence_penalty(
        x, seen_token_ids=window, repetition_penalty=penalty, presence_penalty=0.0
    )


def stage_frequency_penalty(
    x: npt.NDArray[np.float64], history: Sequence[int], penalty: float, context_size: int
) -> npt.NDArray[np.float64]:
    window = np.asarray(list(history[-context_size:]), dtype=np.int64)
    if penalty == 0.0 or window.size == 0:
        return np.array(x, copy=True)
    counts = np.bincount(window, minlength=x.shape[0])[: x.shape[0]]
    return np.asarray(x - penalty * counts, dtype=np.float64)


def stage_logit_bias(
    x: npt.NDArray[np.float64], biases: Mapping[int, float]
) -> npt.NDArray[np.float64]:
    if not biases:
        return np.array(x, copy=True)
    config = LogitBiasConfig(biases={int(k): float(v) for k, v in biases.items()})
    return apply_logit_bias(x, config)


# MARK: - Trace session


@dataclass
class _PendingStep:
    index: int
    raw: npt.NDArray[np.float64]
    raw_log_probs: npt.NDArray[np.float64]
    stage_outputs: list[tuple[str, dict[str, Any], npt.NDArray[np.float64]]]
    stage_records: list[dict[str, Any]]
    final: npt.NDArray[np.float64]
    grammar_allowed: int | None
    grammar_masked: int | None


class DecoderTraceSession:
    """Ordered processor pipeline + seeded sampler + per-step trace recorder.

    The same session drives the live ``mlx_lm`` hooks (:meth:`mlx_hooks`) and the
    synthetic reference loop (:func:`run_reference_decoder_trace`).
    """

    def __init__(
        self,
        request: DecoderTraceRequest,
        *,
        prompt_token_ids: Sequence[int],
        vocabulary_factory: Callable[[int], TokenVocabulary],
        index_factory: Callable[[TokenVocabulary], GrammarTokenIndex] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if not prompt_token_ids:
            raise DecoderConfigurationError("prompt rendered to zero tokens")
        if len(prompt_token_ids) > MAX_PROMPT_TOKENS:
            raise DecoderConfigurationError(
                f"prompt has {len(prompt_token_ids)} tokens; decoder traces accept at most "
                f"{MAX_PROMPT_TOKENS}"
            )
        self.request = request
        self.prompt_token_ids = tuple(int(t) for t in prompt_token_ids)
        self._vocabulary_factory = vocabulary_factory
        self._index_factory = index_factory or GrammarTokenIndex
        self._cancel_event = cancel_event
        self._stages = [
            (spec.name, spec.effective_params()) for spec in request.enabled_processors()
        ]
        self.grammar = request.compile_grammar()
        self.vocabulary: TokenVocabulary | None = None
        self._masker: GrammarMasker | None = None
        self._grammar_states: list[GrammarState] = []
        self._rng = np.random.Generator(np.random.PCG64(request.seed))
        self._pending: _PendingStep | None = None
        self._pending_failed = False
        self.steps: list[dict[str, Any]] = []
        self.failure_step: int | None = None
        self.failure_reason: str | None = None
        self.raw_logits_demonstrated = False
        self.grammar_demonstrated = False
        self.overflow_calls = 0
        self.noise_draws = 0

    # Setup ------------------------------------------------------------------

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        return self.vocabulary.eos_token_ids if self.vocabulary is not None else ()

    def _ensure_vocabulary(self, vocab_size: int) -> TokenVocabulary:
        if self.vocabulary is None:
            vocabulary = self._vocabulary_factory(vocab_size)
            if vocabulary.size != vocab_size:
                raise DecoderConfigurationError(
                    f"vocabulary has {vocabulary.size} entries but logits have {vocab_size}"
                )
            for name, params in self._stages:
                if name == "logit_bias":
                    bad = sorted(t for t in params["biases"] if t >= vocab_size)
                    if bad:
                        raise DecoderConfigurationError(
                            f"logit_bias token ids {bad[:8]} are outside vocabulary "
                            f"[0, {vocab_size})"
                        )
            if self.grammar is not None:
                if not vocabulary.eos_token_ids:
                    raise DecoderConfigurationError(
                        "grammar masking needs at least one EOS token id to terminate"
                    )
                self._masker = GrammarMasker(self.grammar, self._index_factory(vocabulary))
                self._grammar_states = [self._masker.initial_state()]
            self.vocabulary = vocabulary
        return self.vocabulary

    def _grammar_state_for(self, generated: Sequence[int]) -> GrammarState | None:
        assert self._masker is not None
        while len(self._grammar_states) <= len(generated):
            previous = self._grammar_states[-1]
            token = generated[len(self._grammar_states) - 1]
            advanced = self._masker.advance(previous, int(token))
            if advanced is None:
                return None
            self._grammar_states.append(advanced)
        return self._grammar_states[len(generated)]

    # Hot path ---------------------------------------------------------------

    def process(self, history: Sequence[int], raw_logits: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Run the ordered enabled processors for the next token; record the step."""

        if self._cancel_event is not None and self._cancel_event.is_set():
            raise DecoderTraceCancelled("decoder trace cancelled")
        raw = np.asarray(raw_logits, dtype=np.float64).reshape(-1)
        vocabulary = self._ensure_vocabulary(int(raw.shape[0]))
        generated = [int(t) for t in history[len(self.prompt_token_ids) :]]
        index = len(generated)
        eos = set(vocabulary.eos_token_ids)
        if self.failure_step is not None or (generated and generated[-1] in eos):
            # Look-ahead call past the stop point (mlx_lm computes one step ahead).
            self.overflow_calls += 1
            self._pending = None
            self._pending_failed = True
            return self._forced_eos(raw)
        if index != len(self.steps):
            raise DecoderError(
                f"decoder step {index} arrived out of order (recorded {len(self.steps)})"
            )
        self._pending_failed = False
        if not bool(np.all(np.isfinite(raw))):
            return self._fail(index, raw, "non_finite_raw_logits: model returned NaN/inf logits")
        self.raw_logits_demonstrated = True
        raw_log_probs = _log_probs(raw)
        records: list[dict[str, Any]] = [
            self._stage_record(RAW_STAGE_NAME, {}, raw, raw_log_probs, masked_before=0)
        ]
        outputs: list[tuple[str, dict[str, Any], npt.NDArray[np.float64]]] = []
        current = raw
        masked_before = int(raw.shape[0] - np.count_nonzero(np.isfinite(raw)))
        grammar_allowed: int | None = None
        grammar_masked: int | None = None
        for name, params in self._stages:
            if name == "grammar":
                state = self._grammar_state_for(generated)
                if state is None:
                    return self._fail(
                        index, raw, "grammar_violation: generated prefix left the grammar"
                    )
                assert self._masker is not None
                mask = self._masker.allowed_mask(state)
                grammar_allowed = int(np.count_nonzero(mask))
                grammar_masked = int(mask.shape[0] - grammar_allowed)
                if grammar_allowed == 0:
                    return self._fail(
                        index, raw, "grammar_dead_end: no token can extend the prefix"
                    )
                nxt = np.where(mask, current, -np.inf)
                if not bool(np.any(np.isfinite(nxt))):
                    return self._fail(
                        index,
                        raw,
                        "grammar_conflict: earlier stages removed every grammar-legal token",
                    )
                self.grammar_demonstrated = True
            else:
                nxt = self._apply(name, params, current, history)
                if not bool(np.any(np.isfinite(nxt))):
                    return self._fail(index, raw, f"{name}_removed_every_token")
            log_probs = _log_probs(nxt)
            record = self._stage_record(name, params, nxt, log_probs, masked_before=masked_before)
            if name == "grammar":
                record["grammar_allowed_count"] = grammar_allowed
                record["grammar_masked_count"] = grammar_masked
            records.append(record)
            outputs.append((name, params, nxt))
            masked_before = record["masked_count"]
            current = nxt
        self._pending = _PendingStep(
            index=index,
            raw=raw,
            raw_log_probs=raw_log_probs,
            stage_outputs=outputs,
            stage_records=records,
            final=current,
            grammar_allowed=grammar_allowed,
            grammar_masked=grammar_masked,
        )
        return current

    def sample(self, final_log_probs: npt.ArrayLike) -> int:
        """Gumbel-max draw from the final distribution with the step's seeded noise."""

        log_probs = np.asarray(final_log_probs, dtype=np.float64).reshape(-1)
        noise = self._gumbel(log_probs.shape[0])
        if self._pending_failed or self._pending is None:
            return self._first_eos()
        scores = np.where(np.isfinite(log_probs), log_probs + noise, -np.inf)
        if not bool(np.any(np.isfinite(scores))):
            raise DecoderError("sampler received a distribution with no finite logprob")
        token = int(np.argmax(scores))
        self._record_choice(self._pending, token)
        self._pending = None
        return token

    def _gumbel(self, size: int) -> npt.NDArray[np.float64]:
        uniform = self._rng.random(size)
        self.noise_draws += 1
        return np.asarray(-np.log(-np.log(np.clip(uniform, 1e-300, None))), dtype=np.float64)

    def _first_eos(self) -> int:
        eos = self.eos_token_ids
        return eos[0] if eos else 0

    def _forced_eos(self, raw: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        out = np.full(raw.shape[0], -np.inf, dtype=np.float64)
        out[self._first_eos()] = 0.0
        return out

    def _fail(
        self, index: int, raw: npt.NDArray[np.float64], reason: str
    ) -> npt.NDArray[np.float64]:
        self.failure_step = index
        self.failure_reason = reason
        self._pending = None
        self._pending_failed = True
        self.steps.append(
            {
                "index": index,
                "position": len(self.prompt_token_ids) + index,
                "token_id": None,
                "token_text": None,
                "is_eos": False,
                "failure_reason": reason,
                "stages": [],
                "raw_top": [],
            }
        )
        return self._forced_eos(raw)

    def _apply(
        self,
        name: str,
        params: Mapping[str, Any],
        x: npt.NDArray[np.float64],
        history: Sequence[int],
    ) -> npt.NDArray[np.float64]:
        if name == "temperature":
            return stage_temperature(x, float(params["value"]))
        if name == "top_k":
            return stage_top_k(x, int(params["k"]))
        if name == "top_p":
            return stage_top_p(x, float(params["p"]))
        if name == "min_p":
            return stage_min_p(x, float(params["p"]))
        if name == "typical_p":
            return stage_typical_p(x, float(params["p"]))
        if name == "repetition_penalty":
            return stage_repetition_penalty(
                x, history, float(params["penalty"]), int(params["context_size"])
            )
        if name == "frequency_penalty":
            return stage_frequency_penalty(
                x, history, float(params["penalty"]), int(params["context_size"])
            )
        if name == "logit_bias":
            return stage_logit_bias(x, params["biases"])
        raise DecoderConfigurationError(f"unknown processor {name!r}")

    # Records ----------------------------------------------------------------

    def _candidate(
        self, token_id: int, x: npt.NDArray[np.float64], log_probs: npt.NDArray[np.float64]
    ) -> dict[str, Any]:
        assert self.vocabulary is not None
        lp = float(log_probs[token_id])
        return {
            "token_id": token_id,
            "text": self.vocabulary.text(token_id),
            "logit": float(x[token_id]),
            "logprob": lp,
            "probability": math.exp(lp),
        }

    def _stage_record(
        self,
        name: str,
        params: Mapping[str, Any],
        x: npt.NDArray[np.float64],
        log_probs: npt.NDArray[np.float64],
        *,
        masked_before: int,
    ) -> dict[str, Any]:
        allowed = int(np.count_nonzero(np.isfinite(x)))
        masked = int(x.shape[0] - allowed)
        entropy = _entropy_nats(log_probs)
        return {
            "name": name,
            "masked_count": masked,
            "newly_masked": masked - masked_before,
            "allowed_count": allowed,
            "entropy_nats": entropy,
            "entropy_bits": entropy / math.log(2.0),
            "top": [
                self._candidate(token, x, log_probs)
                for token in _top_ids(x, self.request.top_k_trace)
            ],
        }

    def _record_choice(self, pending: _PendingStep, token: int) -> None:
        assert self.vocabulary is not None
        final_log_probs = _log_probs(pending.final)
        if not math.isfinite(float(final_log_probs[token])):
            raise DecoderError(f"sampler chose masked token {token}")
        stage_arrays: list[tuple[str, npt.NDArray[np.float64]]] = [
            (RAW_STAGE_NAME, pending.raw)
        ] + [(name, out) for name, _params, out in pending.stage_outputs]
        for record, (_name, arr) in zip(pending.stage_records, stage_arrays, strict=True):
            lp = _log_probs(arr)
            value = float(lp[token])
            record["chosen_probability"] = math.exp(value) if math.isfinite(value) else 0.0
            record["chosen_rank"] = _rank_of(arr, token)
        raw_top: list[dict[str, Any]] = []
        for candidate in pending.stage_records[0]["top"]:
            tid = int(candidate["token_id"])
            eliminated_by: str | None = None
            for name, _params, out in pending.stage_outputs:
                if not math.isfinite(float(out[tid])):
                    eliminated_by = name
                    break
            final_lp = float(final_log_probs[tid])
            raw_top.append(
                {
                    **candidate,
                    "eliminated_by": eliminated_by,
                    "final_probability": math.exp(final_lp) if math.isfinite(final_lp) else 0.0,
                    "final_logit": float(pending.final[tid])
                    if math.isfinite(float(pending.final[tid]))
                    else None,
                }
            )
        raw_lp = float(pending.raw_log_probs[token])
        final_lp = float(final_log_probs[token])
        raw_entropy = float(pending.stage_records[0]["entropy_nats"])
        final_entropy = _entropy_nats(final_log_probs)
        final_allowed = int(np.count_nonzero(np.isfinite(pending.final)))
        self.steps.append(
            {
                "index": pending.index,
                "position": len(self.prompt_token_ids) + pending.index,
                "token_id": token,
                "token_text": self.vocabulary.text(token),
                "is_eos": token in self.vocabulary.eos_token_ids,
                "logprob": final_lp,
                "probability": math.exp(final_lp),
                "raw_logprob": raw_lp,
                "raw_probability": math.exp(raw_lp),
                "raw_rank": _rank_of(pending.raw, token),
                "raw_entropy_nats": raw_entropy,
                "raw_entropy_bits": raw_entropy / math.log(2.0),
                "final_entropy_nats": final_entropy,
                "final_entropy_bits": final_entropy / math.log(2.0),
                "final_allowed_count": final_allowed,
                "final_masked_count": int(pending.final.shape[0] - final_allowed),
                "grammar_allowed_count": pending.grammar_allowed,
                "grammar_masked_count": pending.grammar_masked,
                "raw_top": raw_top,
                "stages": pending.stage_records,
                "failure_reason": None,
            }
        )

    # Result -----------------------------------------------------------------

    def build_result(
        self,
        *,
        emitted_token_ids: Sequence[int],
        finish_reason: str,
        model_id: str,
        backend: str,
        provenance: str,
        evidence: str,
        chat_template_applied: bool,
        timing: Mapping[str, Any],
        probe: Mapping[str, Any],
        memory: Mapping[str, Any] | None = None,
        adapter_path: str | None = None,
        adapter_scale: float | None = None,
    ) -> dict[str, Any]:
        vocabulary = self.vocabulary
        eos = set(vocabulary.eos_token_ids) if vocabulary is not None else set()
        emitted = [int(t) for t in emitted_token_ids]
        step_count = len(emitted)
        if self.failure_step is not None and self.failure_step == step_count:
            step_count += 1  # include the failed step record
        steps = self.steps[:step_count]
        text_ids = [t for t in emitted if t not in eos]
        raw_output = vocabulary.decode(text_ids) if vocabulary is not None else b""
        grammar_block: dict[str, Any] | None = None
        if self.grammar is not None:
            complete = bool(emitted) and emitted[-1] in eos and self.failure_step is None
            grammar_block = self.grammar.validate_output(raw_output, complete=complete)
            grammar_block["masked_counts"] = [
                step.get("grammar_masked_count")
                for step in steps
                if step.get("token_id") is not None
            ]
        return {
            "api_version": MLX_DECODER_API_VERSION,
            "provenance": provenance,
            "backend": backend,
            "evidence": evidence,
            "model_id": model_id,
            "adapter_path": adapter_path,
            "adapter_scale": adapter_scale,
            "seed": self.request.seed,
            "sampler": SAMPLER_ID,
            "max_new_tokens": self.request.max_new_tokens,
            "top_k_trace": self.request.top_k_trace,
            "processors": [spec.echo() for spec in self.request.processors],
            "stage_order": [RAW_STAGE_NAME] + [name for name, _ in self._stages],
            "vocab_size": vocabulary.size if vocabulary is not None else 0,
            "eos_token_ids": list(vocabulary.eos_token_ids) if vocabulary is not None else [],
            "prompt_token_count": len(self.prompt_token_ids),
            "chat_template_applied": chat_template_applied,
            "generated_token_ids": text_ids,
            "generated_text": raw_output.decode("utf-8", errors="replace"),
            "finish_reason": finish_reason,
            "failure_reason": self.failure_reason,
            "step_count": len(steps),
            "steps": steps,
            "grammar": grammar_block,
            "timing": dict(timing),
            "memory": dict(memory) if memory is not None else None,
            "probe": dict(probe),
            "margin_disclaimer": MARGIN_DISCLAIMER,
        }


def decoder_probe(
    *,
    backend: str,
    raw_logits_demonstrated: bool,
    grammar_demonstrated: bool,
    cache_classes: Sequence[str] = (),
    cache_trimmable: bool | None = None,
    draft_model_loaded: bool = False,
) -> dict[str, Any]:
    """Honest live capability flags for the Protocol Gates panel."""

    trim_note = (
        "unknown"
        if cache_trimmable is None
        else ("trimmable" if cache_trimmable else "not trimmable")
    )
    classes = ", ".join(cache_classes) if cache_classes else "n/a"
    return {
        "backend": backend,
        "raw_logits": {
            "supported": True,
            "demonstrated": raw_logits_demonstrated,
            "detail": "next-token logits read through the generation logits_processors hook",
        },
        "constrained_logits": {
            "supported": True,
            "demonstrated": grammar_demonstrated,
            "detail": f"exact token mask from the {GRAMMAR_DIALECT} grammar",
        },
        "token_logprobs": {
            "supported": True,
            "demonstrated": raw_logits_demonstrated,
            "detail": "per-step raw and post-processor logprobs, entropy and top-k",
        },
        "kv_cache_edit": {
            "supported": False,
            "demonstrated": False,
            "reason": f"{KV_CACHE_EDIT_REASON} Prompt cache ({classes}) is {trim_note}.",
        },
        "speculative_draft_verify": {
            "supported": False,
            "demonstrated": False,
            "reason": SPECULATIVE_REASON
            if not draft_model_loaded
            else "draft model loaded but speculative verification is not wired",
        },
        "kv_cache_trimmable": cache_trimmable,
        "cache_classes": list(cache_classes),
    }


# MARK: - Live MLX runner


class DecoderVocabularyCache:
    """Per-checkpoint cache of the byte vocabulary and grammar token index."""

    def __init__(self) -> None:
        self._key: str | None = None
        self._vocabulary: TokenVocabulary | None = None
        self._index: GrammarTokenIndex | None = None
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._key = None
            self._vocabulary = None
            self._index = None

    def vocabulary(
        self, key: str, vocab_size: int, builder: Callable[[int], TokenVocabulary]
    ) -> TokenVocabulary:
        with self._lock:
            if (
                self._key != key
                or self._vocabulary is None
                or self._vocabulary.size != vocab_size
            ):
                self._key = key
                self._vocabulary = builder(vocab_size)
                self._index = None
            return self._vocabulary

    def index(self, vocabulary: TokenVocabulary) -> GrammarTokenIndex:
        with self._lock:
            if self._index is None or self._vocabulary is not vocabulary:
                self._index = GrammarTokenIndex(vocabulary)
            return self._index


def render_prompt(tokenizer: Any, request: DecoderTraceRequest) -> tuple[str, bool]:
    """Render the prompt through the chat template when requested and available."""

    messages = request.chat_messages()
    has_template = bool(getattr(tokenizer, "has_chat_template", False)) or bool(
        getattr(tokenizer, "chat_template", None)
    )
    if request.use_chat_template and has_template:
        attempts: list[dict[str, Any]] = [{"enable_thinking": request.enable_thinking}, {}]
        for kwargs in attempts:
            try:
                rendered = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False, **kwargs
                )
            except TypeError:
                continue
            if isinstance(rendered, str) and rendered:
                return rendered, True
    if request.prompt is not None and not request.system_prompt:
        return request.prompt, False
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:", False


def encode_prompt(tokenizer: Any, text: str) -> list[int]:
    bos = getattr(tokenizer, "bos_token", None)
    add_special = bos is None or not text.startswith(str(bos))
    return [int(t) for t in tokenizer.encode(text, add_special_tokens=add_special)]


def run_mlx_decoder_trace(
    model: Any,
    tokenizer: Any,
    request: DecoderTraceRequest,
    *,
    model_id: str,
    cancel_event: threading.Event | None = None,
    vocabulary_cache: DecoderVocabularyCache | None = None,
    cache_key: str | None = None,
    adapter_path: str | None = None,
    adapter_scale: float | None = None,
) -> dict[str, Any]:
    """Run one live MLX decoder trace through ``mlx_lm.generate.generate_step``."""

    mx: Any = importlib.import_module("mlx.core")
    generate_mod: Any = importlib.import_module("mlx_lm.generate")
    cache_mod: Any = importlib.import_module("mlx_lm.models.cache")

    prompt_text, template_applied = render_prompt(tokenizer, request)
    prompt_ids = encode_prompt(tokenizer, prompt_text)
    cache = vocabulary_cache or DecoderVocabularyCache()
    key = cache_key or model_id

    def _vocab(size: int) -> TokenVocabulary:
        return cache.vocabulary(key, size, lambda n: build_vocabulary_from_tokenizer(tokenizer, n))

    session = DecoderTraceSession(
        request,
        prompt_token_ids=prompt_ids,
        vocabulary_factory=_vocab,
        index_factory=cache.index,
        cancel_event=cancel_event,
    )

    def _processor(tokens: Any, logits: Any) -> Any:
        history = np.asarray(tokens).reshape(-1).astype(np.int64).tolist()
        raw = np.asarray(logits.astype(mx.float32)).reshape(-1)
        final = session.process(history, raw)
        return mx.array(final.astype(np.float32))[None]

    def _sampler(logprobs: Any) -> Any:
        log_probs = np.asarray(logprobs.astype(mx.float32)).reshape(-1)
        return mx.array([session.sample(log_probs)], dtype=mx.uint32)

    prompt_cache = cache_mod.make_prompt_cache(model)
    cache_classes = sorted({type(entry).__name__ for entry in prompt_cache})
    trimmable: bool | None
    try:
        trimmable = bool(cache_mod.can_trim_prompt_cache(prompt_cache))
    except Exception:
        trimmable = None

    with_reset = getattr(mx, "reset_peak_memory", None)
    if callable(with_reset):
        with_reset()
    started = time.perf_counter()
    first_at: float | None = None
    emitted: list[int] = []
    finish_reason = "length"
    generator = generate_mod.generate_step(
        mx.array(prompt_ids, dtype=mx.uint32),
        model,
        max_tokens=request.max_new_tokens,
        sampler=_sampler,
        logits_processors=[_processor],
        prompt_cache=prompt_cache,
    )
    try:
        for position, (token, _logprobs) in enumerate(generator):
            if first_at is None:
                first_at = time.perf_counter()
            if session.failure_step is not None and position >= session.failure_step:
                finish_reason = (session.failure_reason or "failed").split(":", 1)[0]
                break
            token_id = int(token)
            emitted.append(token_id)
            if token_id in session.eos_token_ids:
                finish_reason = "eos"
                break
            if cancel_event is not None and cancel_event.is_set():
                raise DecoderTraceCancelled("decoder trace cancelled")
    finally:
        close = getattr(generator, "close", None)
        if callable(close):
            close()
    finished = time.perf_counter()
    decode_tokens = max(0, len(emitted) - 1)
    decode_window = finished - (first_at or finished)
    memory = {
        "active_bytes": int(mx.get_active_memory()),
        "peak_bytes": int(mx.get_peak_memory()),
        "cache_bytes": int(mx.get_cache_memory()),
    }
    clear_cache = getattr(mx, "clear_cache", None)
    if callable(clear_cache):
        clear_cache()
    return session.build_result(
        emitted_token_ids=emitted,
        finish_reason=finish_reason,
        model_id=model_id,
        backend="mlx",
        provenance="live_mlx",
        evidence="real_model",
        chat_template_applied=template_applied,
        timing={
            "total_ms": round((finished - started) * 1000.0, 3),
            "ttft_ms": None if first_at is None else round((first_at - started) * 1000.0, 3),
            "decode_tokens_per_s": round(decode_tokens / decode_window, 3)
            if decode_window > 0 and decode_tokens > 0
            else None,
            "overflow_lookahead_calls": session.overflow_calls,
        },
        probe=decoder_probe(
            backend="mlx",
            raw_logits_demonstrated=session.raw_logits_demonstrated,
            grammar_demonstrated=session.grammar_demonstrated,
            cache_classes=cache_classes,
            cache_trimmable=trimmable,
        ),
        memory=memory,
        adapter_path=adapter_path,
        adapter_scale=adapter_scale,
    )


# MARK: - Synthetic reference backend (fake worker + tests)


FAKE_DECODER_MERGES: Final[tuple[bytes, ...]] = (
    b'{"',
    b'":',
    b'",',
    b'"}',
    b'":"',
    b' "',
    b"true",
    b"false",
    b"null",
    b"answer",
    b"city",
    b"Paris",
    b"Rome",
    b" the",
    b"\n",
    b"  ",
    b'"\n',
    b"\xe2\x82",
    b"\xac",
)
FAKE_DECODER_SPECIALS: Final[tuple[str, ...]] = ("<|im_start|>", "<|im_end|>")
FAKE_DECODER_PADDING: Final = 6
FAKE_CANNED_REPLY: Final = b"Paris is the capital of France."
_FAKE_WHITESPACE_IDS: Final = (0x09, 0x0A, 0x0D, 0x20)


@dataclass(frozen=True)
class FakeDecoderModel:
    """Deterministic synthetic logits source over an invented byte-level vocabulary."""

    vocabulary: TokenVocabulary
    noise_scale: float = 1.5
    preference: float = 6.0

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def logits_fn(self, prompt_len: int) -> Callable[[Sequence[int]], npt.NDArray[np.float64]]:
        size = self.vocabulary.size
        eos = self.vocabulary.eos_token_ids[0]

        def _logits(history: Sequence[int]) -> npt.NDArray[np.float64]:
            last = int(history[-1]) if history else 0
            rng = np.random.default_rng([len(history), last, 7919])
            logits = rng.normal(0.0, self.noise_scale, size)
            logits[size - FAKE_DECODER_PADDING :] = -30.0  # padded logits axis
            logits[list(_FAKE_WHITESPACE_IDS)] -= 3.0  # keep the fixture from idling
            position = len(history) - prompt_len
            if position < len(FAKE_CANNED_REPLY):
                logits[FAKE_CANNED_REPLY[position]] += self.preference
            else:
                logits[eos] += self.preference
            return np.asarray(logits, dtype=np.float64)

        return _logits


def build_fake_decoder_model() -> FakeDecoderModel:
    table: list[bytes | None] = [bytes([value]) for value in range(256)]
    table.extend(FAKE_DECODER_MERGES)
    special: dict[int, str] = {}
    for name in FAKE_DECODER_SPECIALS:
        special[len(table)] = name
        table.append(None)
    table.extend([None] * FAKE_DECODER_PADDING)
    eos_id = next(token for token, name in special.items() if name == "<|im_end|>")
    return FakeDecoderModel(
        vocabulary=TokenVocabulary(
            token_bytes=tuple(table),
            eos_token_ids=(eos_id,),
            special_text=special,
            source="synthetic:fake_decoder",
        )
    )


def run_reference_decoder_trace(
    logits_source: Callable[[Sequence[int]], npt.ArrayLike],
    vocabulary: TokenVocabulary,
    prompt_token_ids: Sequence[int],
    request: DecoderTraceRequest,
    *,
    model_id: str,
    backend: str = "fake",
    provenance: str = "numpy_reference",
    evidence: str = "synthetic_fixture",
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run the same session semantics against a synthetic numpy logits source."""

    session = DecoderTraceSession(
        request,
        prompt_token_ids=prompt_token_ids,
        vocabulary_factory=lambda _size: vocabulary,
        cancel_event=cancel_event,
    )
    history = [int(t) for t in prompt_token_ids]
    emitted: list[int] = []
    finish_reason = "length"
    started = time.perf_counter()
    for position in range(request.max_new_tokens):
        raw = np.asarray(logits_source(history), dtype=np.float64)
        final = session.process(history, raw)
        token = session.sample(_log_probs(final))
        if session.failure_step is not None and position >= session.failure_step:
            finish_reason = (session.failure_reason or "failed").split(":", 1)[0]
            break
        emitted.append(token)
        history.append(token)
        if token in vocabulary.eos_token_ids:
            finish_reason = "eos"
            break
    finished = time.perf_counter()
    return session.build_result(
        emitted_token_ids=emitted,
        finish_reason=finish_reason,
        model_id=model_id,
        backend=backend,
        provenance=provenance,
        evidence=evidence,
        chat_template_applied=False,
        timing={
            "total_ms": round((finished - started) * 1000.0, 3),
            "ttft_ms": None,
            "decode_tokens_per_s": None,
            "overflow_lookahead_calls": session.overflow_calls,
        },
        probe=decoder_probe(
            backend=backend,
            raw_logits_demonstrated=session.raw_logits_demonstrated,
            grammar_demonstrated=session.grammar_demonstrated,
        ),
    )


def run_fake_decoder_trace(
    request: DecoderTraceRequest,
    *,
    model_id: str,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Synthetic fixture trace used by the fake MLX worker backend."""

    fake = build_fake_decoder_model()
    prompt = "\n".join(m["content"] for m in request.chat_messages())
    prompt_ids = fake.encode(prompt) or [0]
    return run_reference_decoder_trace(
        fake.logits_fn(len(prompt_ids)),
        fake.vocabulary,
        prompt_ids,
        request,
        model_id=model_id,
        cancel_event=cancel_event,
    )


__all__ = [
    "DEFAULT_PROCESSOR_ORDER",
    "GRAMMAR_DIALECT",
    "KV_CACHE_EDIT_REASON",
    "MAX_TRACE_NEW_TOKENS",
    "MLX_DECODER_API_VERSION",
    "PROCESSOR_NAMES",
    "RAW_STAGE_NAME",
    "SAMPLER_ID",
    "SPECULATIVE_REASON",
    "TRACE_TOP_K",
    "DecoderTraceCancelled",
    "DecoderTraceRequest",
    "DecoderTraceSession",
    "DecoderVocabularyCache",
    "FakeDecoderModel",
    "GrammarMasker",
    "GrammarTokenIndex",
    "JsonGrammarMatcher",
    "JsonSchemaGrammar",
    "ProcessorSpec",
    "TokenVocabulary",
    "TraceMessage",
    "build_fake_decoder_model",
    "build_vocabulary_from_tokenizer",
    "compile_json_schema",
    "decoder_probe",
    "default_processor_specs",
    "encode_prompt",
    "render_prompt",
    "run_fake_decoder_trace",
    "run_mlx_decoder_trace",
    "run_reference_decoder_trace",
    "stage_frequency_penalty",
    "stage_logit_bias",
    "stage_min_p",
    "stage_repetition_penalty",
    "stage_temperature",
    "stage_top_k",
    "stage_top_p",
    "stage_typical_p",
]
