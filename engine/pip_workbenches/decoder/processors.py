"""Deterministic ordered decoder processors and explicit grammar subset (M7·3).

The processor family is deterministic and ordered::

    raw_logits -> logit_bias -> supported_grammar_mask -> sampling

``sampling`` contains temperature, repetition/presence penalty, top-k, top-p,
min-p and deterministic seeded RNG selection. The supported grammar subset is
an intentionally tiny, finite JSON literal subset documented by
:data:`SUPPORTED_GRAMMAR_SUBSET`; every decoded grammar output also passes a
separate final runtime schema validation. Unsupported schema constructs fail
closed with an exact reason rather than silently approximating a grammar.

Token-probability margins are model preference measurements only. They are not
grounding certainty, truth, action safety, or permission evidence.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.session.reference_backend import (
    BYTE_VOCAB_SIZE,
    EOS_TOKEN_ID,
)

PIPELINE_DEFINITION_VERSION: Final = "m7.3.decoder-pipeline.v1"
GRAMMAR_SUBSET_VERSION: Final = "m7.3.json-literal-subset.v1"
MARGIN_DISCLAIMER: Final = (
    "Token-probability/top-k margin measures model preference only and is not "
    "grounding certainty, truth, action safety, or permission evidence."
)
PIPELINE_STAGE_ORDER: Final[tuple[str, ...]] = (
    "raw_logits",
    "logit_bias",
    "supported_grammar_mask",
    "sampling",
)
SUPPORTED_GRAMMAR_SUBSET: Final[tuple[str, ...]] = (
    "root type object|string|integer|boolean",
    "object properties are finite closed fields rendered in declaration order",
    "object additionalProperties must be false or omitted (closed object)",
    "object properties are all required (optional properties rejected)",
    "string values require enum or const with at least one finite value",
    "integer values require enum or const with at least one finite value",
    "boolean values allow exactly true and false",
    "literal const string/integer/boolean allowed at root or property",
    "unsupported: arbitrary/unbounded strings, pattern/regex, floats not in enum, "
    "arrays, nested objects, anyOf/oneOf/allOf/not, additionalProperties=true, "
    "optional fields, refs, dependent/conditional schemas",
)
MAX_GRAMMAR_LANGUAGE_SIZE: Final = 4096


class DecoderError(RuntimeError):
    """Base error for decoder processor and grammar failures."""


class GrammarConstraintError(DecoderError):
    """A grammar prefix dead-ended or a token sequence violated the grammar."""


class UnsupportedGrammarConstructError(GrammarConstraintError):
    """A schema uses a construct outside the documented supported subset."""


class DecoderConfigurationError(DecoderError):
    """Decoder pipeline configuration is invalid for this input."""


class LogitBiasConfig(StrictModel):
    """Explicit token-id -> additive logit bias mapping (finite, bounded)."""

    biases: dict[int, float] = Field(default_factory=dict, max_length=4096)

    @model_validator(mode="after")
    def _biases_valid(self) -> Self:
        for token_id, value in self.biases.items():
            if token_id < 0:
                raise ValueError("logit bias token ids must be non-negative")
            if not math.isfinite(value):
                raise ValueError("logit bias values must be finite")
            if abs(value) > 1_000.0:
                raise ValueError("logit bias magnitude must be <= 1000")
        return self


class SamplingConfig(StrictModel):
    """Sampling configuration applied inside the ``sampling`` stage."""

    temperature: float = Field(default=1.0, ge=0.0, le=100.0)
    top_k: int | None = Field(default=None, ge=1, le=100_000)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=10.0)
    presence_penalty: float = Field(default=0.0, ge=0.0, le=10.0)
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    eos_token_ids: tuple[int, ...] = (EOS_TOKEN_ID,)

    @model_validator(mode="after")
    def _eos_ids_unique(self) -> Self:
        if any(token < 0 for token in self.eos_token_ids):
            raise ValueError("eos_token_ids must be non-negative")
        if len(set(self.eos_token_ids)) != len(self.eos_token_ids):
            raise ValueError("eos_token_ids must be unique")
        return self


class GrammarField(StrictModel):
    """One closed field of the finite JSON literal subset."""

    name: str = Field(min_length=1, max_length=200)
    kind: Literal["string_enum", "integer_enum", "boolean", "literal"]
    string_values: tuple[str, ...] = ()
    integer_values: tuple[int, ...] = ()
    literal_value: str | int | bool | None = None

    @model_validator(mode="after")
    def _kind_has_values(self) -> Self:
        if self.kind == "string_enum":
            if not self.string_values:
                raise ValueError("string_enum field requires at least one value")
            if len(set(self.string_values)) != len(self.string_values):
                raise ValueError("string_enum values must be unique")
        elif self.kind == "integer_enum":
            if not self.integer_values:
                raise ValueError("integer_enum field requires at least one value")
            if len(set(self.integer_values)) != len(self.integer_values):
                raise ValueError("integer_enum values must be unique")
        elif self.kind == "literal" and self.literal_value is None:
            raise ValueError("literal field requires literal_value")
        if self.kind != "string_enum" and self.string_values:
            raise ValueError("string_values only apply to string_enum fields")
        if self.kind != "integer_enum" and self.integer_values:
            raise ValueError("integer_values only apply to integer_enum fields")
        if self.kind != "literal" and self.literal_value is not None:
            raise ValueError("literal_value only applies to literal fields")
        return self

    def rendered_values(self) -> tuple[str, ...]:
        """Canonical compact JSON fragments for this field value."""

        if self.kind == "string_enum":
            return tuple(_json_string(value) for value in self.string_values)
        if self.kind == "integer_enum":
            return tuple(str(value) for value in self.integer_values)
        if self.kind == "boolean":
            return ("true", "false")
        assert self.literal_value is not None
        return (_json_literal(self.literal_value),)

    def validate_value(self, value: Any) -> str | None:
        """Validate one parsed JSON value against this field (runtime check)."""

        if self.kind == "string_enum":
            if not isinstance(value, str) or value not in self.string_values:
                return f"value must be one of {list(self.string_values)!r}"
            return None
        if self.kind == "integer_enum":
            if isinstance(value, bool) or not isinstance(value, int):
                return "value must be an integer"
            if value not in self.integer_values:
                return f"value must be one of {list(self.integer_values)!r}"
            return None
        if self.kind == "boolean":
            if not isinstance(value, bool):
                return "value must be a boolean"
            return None
        if self.literal_value != value or type(self.literal_value) is not type(value):
            return f"value must equal literal {self.literal_value!r}"
        return None


class GrammarSpec(StrictModel):
    """Finite JSON grammar specification in the documented supported subset."""

    schema_id: str = Field(min_length=1, max_length=128)
    subset_version: str = GRAMMAR_SUBSET_VERSION
    root_kind: Literal["object", "string_enum", "integer_enum", "boolean", "literal"]
    fields: tuple[GrammarField, ...] = ()
    string_values: tuple[str, ...] = ()
    integer_values: tuple[int, ...] = ()
    literal_value: str | int | bool | None = None

    @model_validator(mode="after")
    def _root_has_values(self) -> Self:
        if self.subset_version != GRAMMAR_SUBSET_VERSION:
            raise ValueError("unsupported grammar subset_version")
        if self.root_kind == "object":
            names = [field.name for field in self.fields]
            if not self.fields:
                raise ValueError("object grammar needs at least one closed field")
            if len(set(names)) != len(names):
                raise ValueError("object grammar field names must be unique")
        elif self.root_kind == "string_enum":
            if not self.string_values:
                raise ValueError("string_enum grammar needs at least one value")
            if len(set(self.string_values)) != len(self.string_values):
                raise ValueError("string grammar values must be unique")
        elif self.root_kind == "integer_enum":
            if not self.integer_values:
                raise ValueError("integer_enum grammar needs at least one value")
            if len(set(self.integer_values)) != len(self.integer_values):
                raise ValueError("integer grammar values must be unique")
        elif self.root_kind == "literal" and self.literal_value is None:
            raise ValueError("literal grammar needs literal_value")
        return self

    @classmethod
    def from_json_schema(
        cls, schema: Mapping[str, Any], *, schema_id: str = "inline"
    ) -> GrammarSpec:
        """Parse the documented finite JSON literal subset or fail closed."""

        if not isinstance(schema, Mapping):
            raise UnsupportedGrammarConstructError(
                "grammar schema must be a JSON object mapping"
            )
        allowed_root_keys = {
            "type",
            "properties",
            "required",
            "additionalProperties",
            "title",
            "description",
            "enum",
            "const",
        }
        unsupported = sorted(set(schema) - allowed_root_keys)
        if unsupported:
            raise UnsupportedGrammarConstructError(
                f"unsupported grammar schema keywords: {unsupported!r}; supported "
                f"subset: {'; '.join(SUPPORTED_GRAMMAR_SUBSET)}"
            )
        schema_type = schema.get("type")
        if schema_type == "object":
            if "enum" in schema or "const" in schema:
                raise UnsupportedGrammarConstructError(
                    "object grammar cannot also declare enum/const"
                )
            additional = schema.get("additionalProperties", False)
            if additional is not False:
                raise UnsupportedGrammarConstructError(
                    "additionalProperties=true is outside the closed-object subset"
                )
            properties = schema.get("properties")
            if not isinstance(properties, Mapping) or not properties:
                raise UnsupportedGrammarConstructError(
                    "object grammar requires a non-empty properties mapping"
                )
            required = schema.get("required")
            prop_names = list(properties.keys())
            if required is not None:
                if not isinstance(required, Sequence) or isinstance(
                    required, (str, bytes)
                ):
                    raise UnsupportedGrammarConstructError(
                        "required must be a list of property names"
                    )
                required_list = [str(item) for item in required]
                if set(required_list) != set(prop_names):
                    raise UnsupportedGrammarConstructError(
                        "optional or extra required properties are outside the supported subset"
                    )
            fields = tuple(
                _parse_field(str(name), prop_schema)
                for name, prop_schema in properties.items()
            )
            return cls(
                schema_id=schema_id,
                root_kind="object",
                fields=fields,
            )
        if schema_type == "string":
            string_values = _parse_string_values(schema)
            return cls(
                schema_id=schema_id,
                root_kind="string_enum",
                string_values=string_values,
            )
        if schema_type == "integer":
            integer_values = _parse_integer_values(schema)
            return cls(
                schema_id=schema_id,
                root_kind="integer_enum",
                integer_values=integer_values,
            )
        if schema_type == "boolean":
            if "enum" in schema or "const" in schema:
                raise UnsupportedGrammarConstructError(
                    "boolean grammar cannot also declare enum/const"
                )
            return cls(schema_id=schema_id, root_kind="boolean")
        if schema_type is None and "const" in schema:
            literal = schema["const"]
            if not isinstance(literal, (str, int, bool)):
                raise UnsupportedGrammarConstructError(
                    "literal const must be string, integer or boolean"
                )
            return cls(
                schema_id=schema_id,
                root_kind="literal",
                literal_value=literal,
            )
        raise UnsupportedGrammarConstructError(
            f"unsupported grammar root type {schema_type!r}; supported subset: "
            f"{'; '.join(SUPPORTED_GRAMMAR_SUBSET)}"
        )

    def language(self) -> tuple[str, ...]:
        """Finite canonical JSON language represented by this grammar."""

        if self.root_kind == "object":
            per_field = [
                [
                    f"{_json_string(field.name)}:{value}"
                    for value in field.rendered_values()
                ]
                for field in self.fields
            ]
            size = 1
            for values in per_field:
                size *= len(values)
            if size > MAX_GRAMMAR_LANGUAGE_SIZE:
                raise UnsupportedGrammarConstructError(
                    f"grammar language size {size} exceeds bound "
                    f"{MAX_GRAMMAR_LANGUAGE_SIZE}"
                )
            docs: list[str] = []
            for combo in itertools.product(*per_field):
                docs.append("{" + ",".join(combo) + "}")
            return tuple(docs)
        if self.root_kind == "string_enum":
            return tuple(_json_string(value) for value in self.string_values)
        if self.root_kind == "integer_enum":
            return tuple(str(value) for value in self.integer_values)
        if self.root_kind == "boolean":
            return ("true", "false")
        assert self.literal_value is not None
        return (_json_literal(self.literal_value),)

    def validate_text(self, text: str) -> GrammarValidationResult:
        """Final runtime schema validation of a decoded output string."""

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            return GrammarValidationResult(
                schema_id=self.schema_id,
                valid=False,
                reason=f"json_parse_error: {exc.msg}",
            )
        reason = self._validate_value(parsed)
        if reason is not None:
            return GrammarValidationResult(
                schema_id=self.schema_id,
                valid=False,
                reason=reason,
            )
        return GrammarValidationResult(
            schema_id=self.schema_id,
            valid=True,
            reason="runtime schema validation passed",
        )

    def _validate_value(self, value: Any) -> str | None:
        if self.root_kind == "object":
            if not isinstance(value, dict):
                return "root value must be a JSON object"
            expected_keys = [field.name for field in self.fields]
            if list(value.keys()) != expected_keys:
                return (
                    f"object keys {list(value.keys())!r} do not match closed schema "
                    f"order {expected_keys!r}"
                )
            for field in self.fields:
                field_reason = field.validate_value(value[field.name])
                if field_reason is not None:
                    return f"field {field.name!r}: {field_reason}"
            return None
        if self.root_kind == "string_enum":
            if not isinstance(value, str) or value not in self.string_values:
                return f"value must be one of {list(self.string_values)!r}"
            return None
        if self.root_kind == "integer_enum":
            if isinstance(value, bool) or not isinstance(value, int):
                return "value must be an integer"
            if value not in self.integer_values:
                return f"value must be one of {list(self.integer_values)!r}"
            return None
        if self.root_kind == "boolean":
            if not isinstance(value, bool):
                return "value must be a boolean"
            return None
        if self.literal_value != value or type(self.literal_value) is not type(value):
            return f"value must equal literal {self.literal_value!r}"
        return None


class GrammarValidationResult(StrictModel):
    """Outcome of final runtime JSON schema validation."""

    schema_id: str
    valid: bool
    reason: str = Field(min_length=1, max_length=600)


class GrammarTrie:
    """Byte-level deterministic trie for the finite grammar language."""

    def __init__(self, spec: GrammarSpec) -> None:
        self._spec = spec
        # Each node is [terminal, children_dict]
        self._nodes: list[tuple[bool, dict[int, int]]] = [(False, {})]
        for document in spec.language():
            self._insert(document.encode("utf-8"))

    @property
    def spec(self) -> GrammarSpec:
        """Grammar specification represented by this trie."""

        return self._spec

    def _insert(self, raw: bytes) -> None:
        _terminal, children = self._nodes[0]
        index = 0
        for byte in raw:
            child = children.get(int(byte))
            if child is None:
                child = len(self._nodes)
                children[int(byte)] = child
                self._nodes.append((False, {}))
            index = child
            _terminal, children = self._nodes[index]
        self._nodes[index] = (True, children)

    def allowed_bytes(self, prefix: bytes) -> tuple[bool, tuple[int, ...]]:
        """Return (is_terminal, sorted next byte tokens) for a byte prefix."""

        index = 0
        for byte in prefix:
            terminal, children = self._nodes[index]
            _ = terminal
            child = children.get(int(byte))
            if child is None:
                raise GrammarConstraintError(
                    f"grammar {self._spec.schema_id!r} dead-ended at prefix byte "
                    f"{int(byte)} (prefix length {len(prefix)})"
                )
            index = child
        terminal, children = self._nodes[index]
        return terminal, tuple(sorted(children))

    def allowed_token_mask(
        self,
        prefix_token_ids: Sequence[int],
        vocab_size: int,
        *,
        eos_token_id: int = EOS_TOKEN_ID,
    ) -> npt.NDArray[np.bool_]:
        """Boolean vocabulary mask of tokens legal after ``prefix_token_ids``."""

        if vocab_size < BYTE_VOCAB_SIZE:
            raise DecoderConfigurationError(
                f"vocab_size {vocab_size} cannot represent byte grammar tokens"
            )
        prefix_bytes = bytearray()
        for raw_token in prefix_token_ids:
            token = int(raw_token)
            if not 0 <= token < BYTE_VOCAB_SIZE:
                raise GrammarConstraintError(
                    f"grammar prefix contains non-byte token {token}; only generated "
                    "byte tokens belong to the grammar prefix"
                )
            prefix_bytes.append(token)
        terminal, allowed_bytes = self.allowed_bytes(bytes(prefix_bytes))
        mask = np.zeros(vocab_size, dtype=np.bool_)
        for byte in allowed_bytes:
            mask[byte] = True
        if terminal and 0 <= eos_token_id < vocab_size:
            mask[eos_token_id] = True
        if not bool(np.any(mask)):
            raise GrammarConstraintError(
                f"grammar {self._spec.schema_id!r} produced an empty allowed mask at "
                f"prefix length {len(prefix_token_ids)}"
            )
        return mask


def _json_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _json_literal(value: str | int | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    return _json_string(value)


def _parse_string_values(schema: Mapping[str, Any]) -> tuple[str, ...]:
    if "const" in schema:
        value = schema["const"]
        if not isinstance(value, str):
            raise UnsupportedGrammarConstructError("string const must be a string")
        if "enum" in schema:
            raise UnsupportedGrammarConstructError("string schema cannot have enum and const")
        return (value,)
    values = schema.get("enum")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise UnsupportedGrammarConstructError(
            "unbounded strings are unsupported; provide a non-empty string enum or const"
        )
    if any(not isinstance(item, str) for item in values):
        raise UnsupportedGrammarConstructError("string enum values must all be strings")
    return tuple(str(item) for item in values)


def _parse_integer_values(schema: Mapping[str, Any]) -> tuple[int, ...]:
    if "const" in schema:
        value = schema["const"]
        if isinstance(value, bool) or not isinstance(value, int):
            raise UnsupportedGrammarConstructError("integer const must be an integer")
        if "enum" in schema:
            raise UnsupportedGrammarConstructError(
                "integer schema cannot have enum and const"
            )
        return (int(value),)
    values = schema.get("enum")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise UnsupportedGrammarConstructError(
            "unbounded integers are unsupported; provide a non-empty integer enum or const"
        )
    parsed: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int):
            raise UnsupportedGrammarConstructError("integer enum values must all be integers")
        parsed.append(int(item))
    return tuple(parsed)


def _parse_field(name: str, schema: Any) -> GrammarField:
    if not isinstance(schema, Mapping):
        raise UnsupportedGrammarConstructError(
            f"property {name!r} schema must be a JSON object mapping"
        )
    allowed = {"type", "enum", "const", "title", "description"}
    unsupported = sorted(set(schema) - allowed)
    if unsupported:
        raise UnsupportedGrammarConstructError(
            f"property {name!r} uses unsupported keywords {unsupported!r}; supported "
            f"subset: {'; '.join(SUPPORTED_GRAMMAR_SUBSET)}"
        )
    schema_type = schema.get("type")
    if schema_type == "string":
        return GrammarField(
            name=name,
            kind="string_enum",
            string_values=_parse_string_values(schema),
        )
    if schema_type == "integer":
        return GrammarField(
            name=name,
            kind="integer_enum",
            integer_values=_parse_integer_values(schema),
        )
    if schema_type == "boolean":
        if "enum" in schema or "const" in schema:
            raise UnsupportedGrammarConstructError(
                f"property {name!r} boolean cannot also declare enum/const"
            )
        return GrammarField(name=name, kind="boolean")
    if schema_type is None and "const" in schema:
        literal = schema["const"]
        if not isinstance(literal, (str, int, bool)):
            raise UnsupportedGrammarConstructError(
                f"property {name!r} const must be string, integer or boolean"
            )
        return GrammarField(name=name, kind="literal", literal_value=literal)
    raise UnsupportedGrammarConstructError(
        f"property {name!r} uses unsupported type {schema_type!r}; supported subset: "
        f"{'; '.join(SUPPORTED_GRAMMAR_SUBSET)}"
    )


def apply_logit_bias(
    logits: npt.ArrayLike, bias: LogitBiasConfig
) -> npt.NDArray[np.float64]:
    """Add configured logit biases without mutating the input vector."""

    vector = _as_logit_vector(logits)
    biased = np.array(vector, dtype=np.float64, copy=True)
    vocab_size = int(biased.shape[0])
    for token_id, value in bias.biases.items():
        if token_id >= vocab_size:
            raise DecoderConfigurationError(
                f"logit bias token id {token_id} is outside vocabulary [0, {vocab_size})"
            )
        biased[token_id] = biased[token_id] + float(value)
    return biased


def apply_grammar_mask(
    logits: npt.ArrayLike, allowed_mask: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Mask disallowed logits to ``-inf`` while leaving allowed logits untouched."""

    vector = _as_logit_vector(logits)
    mask = np.asarray(allowed_mask, dtype=np.bool_)
    if mask.ndim != 1 or mask.shape[0] != vector.shape[0]:
        raise DecoderConfigurationError(
            f"grammar mask shape {mask.shape} does not match logits {vector.shape}"
        )
    if not bool(np.any(mask)):
        raise GrammarConstraintError("grammar mask allows no token")
    return np.where(mask, vector, -np.inf).astype(np.float64, copy=False)


def apply_repetition_presence_penalty(
    logits: npt.ArrayLike,
    *,
    seen_token_ids: Sequence[int],
    repetition_penalty: float,
    presence_penalty: float,
) -> npt.NDArray[np.float64]:
    """Apply HF-style repetition penalty and additive presence penalty."""

    vector = _as_logit_vector(logits)
    result = np.array(vector, dtype=np.float64, copy=True)
    seen = sorted({int(token) for token in seen_token_ids})
    vocab_size = int(result.shape[0])
    for token in seen:
        if token < 0 or token >= vocab_size:
            raise DecoderConfigurationError(
                f"seen token id {token} is outside vocabulary [0, {vocab_size})"
            )
        current = result[token]
        if not math.isfinite(current):
            continue
        if repetition_penalty != 1.0:
            current = (
                current / repetition_penalty
                if current > 0
                else current * repetition_penalty
            )
        if presence_penalty > 0.0:
            current = current - presence_penalty
        result[token] = current
    return result


def softmax_probabilities(logits: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Numerically stable softmax over finite logits; ``-inf`` becomes 0."""

    vector = _as_logit_vector(logits)
    finite = np.isfinite(vector)
    if not bool(np.any(finite)):
        raise DecoderConfigurationError("cannot softmax a vector with no finite logits")
    max_logit = float(np.max(vector[finite]))
    shifted = np.where(finite, vector - max_logit, -np.inf)
    with np.errstate(over="ignore"):
        exp_values = np.where(finite, np.exp(shifted), 0.0)
    total = float(np.sum(exp_values))
    if not math.isfinite(total) or total <= 0.0:
        raise DecoderConfigurationError("softmax normalizer is not finite")
    return np.asarray(exp_values / total, dtype=np.float64)


def log_softmax_nats(logits: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Log-softmax in natural-log units (nats); ``-inf`` stays ``-inf``."""

    vector = _as_logit_vector(logits)
    finite = np.isfinite(vector)
    if not bool(np.any(finite)):
        raise DecoderConfigurationError("cannot normalize a vector with no finite logits")
    max_logit = float(np.max(vector[finite]))
    shifted = np.where(finite, vector - max_logit, -np.inf)
    log_total = math.log(float(np.sum(np.exp(shifted[finite]))))
    return np.where(finite, shifted - log_total, -np.inf)


def shannon_entropy_nats(probabilities: npt.ArrayLike) -> float:
    """Shannon entropy in nats for a normalized probability vector."""

    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 1:
        raise DecoderConfigurationError("entropy requires a 1-D probability vector")
    positive = probs[probs > 0.0]
    if positive.size == 0:
        return 0.0
    total = float(np.sum(positive))
    if total > 0.0:
        positive = positive / total
    entropy = -float(np.sum(positive * np.log(positive)))
    return max(0.0, entropy)


def distribution_metrics(logits: npt.ArrayLike) -> DistributionMetrics:
    """Compute pre/post-style distribution measurements for one logit vector."""

    vector = _as_logit_vector(logits)
    finite = np.isfinite(vector)
    finite_logits = vector[finite]
    if finite_logits.size == 0:
        return DistributionMetrics(
            vocab_size=int(vector.shape[0]),
            allowed_token_count=0,
            masked_token_count=int(vector.shape[0]),
            log_partition_nats=0.0,
            log_partition_bits=0.0,
            entropy_nats=0.0,
            entropy_bits=0.0,
            top_k_margin=0.0,
            top_k_probability_margin=0.0,
        )
    probs = softmax_probabilities(vector)
    log_probs = log_softmax_nats(vector)
    entropy_nats = shannon_entropy_nats(probs)
    log_partition_nats = float(np.max(finite_logits)) + math.log(
        float(np.sum(np.exp(finite_logits - float(np.max(finite_logits)))))
    )
    order = sorted(
        range(int(vector.shape[0])),
        key=lambda index: (-float(vector[index]), index),
    )
    best = order[0]
    top_probabilities = sorted(
        (float(probs[index]) for index in order if probs[index] > 0.0),
        reverse=True,
    )
    if len(order) >= 2:
        margin = float(vector[order[0]] - vector[order[1]])
        # -inf - -inf would be NaN; clamp to 0 when top-2 invalid.
        if not math.isfinite(margin):
            margin = 0.0
    else:
        margin = 0.0
    if len(top_probabilities) >= 2:
        probability_margin = top_probabilities[0] - top_probabilities[1]
    else:
        probability_margin = top_probabilities[0] if top_probabilities else 0.0
    _ = log_probs, best
    return DistributionMetrics(
        vocab_size=int(vector.shape[0]),
        allowed_token_count=int(np.sum(finite)),
        masked_token_count=int(np.sum(~finite)),
        log_partition_nats=log_partition_nats,
        log_partition_bits=log_partition_nats / math.log(2.0),
        entropy_nats=entropy_nats,
        entropy_bits=entropy_nats / math.log(2.0),
        top_k_margin=margin,
        top_k_probability_margin=float(probability_margin),
    )


class DistributionMetrics(StrictModel):
    """Measured distribution statistics for one decoder step."""

    vocab_size: int = Field(ge=0)
    allowed_token_count: int = Field(ge=0)
    masked_token_count: int = Field(ge=0)
    log_partition_nats: float
    log_partition_bits: float
    entropy_nats: float = Field(ge=0.0)
    entropy_bits: float = Field(ge=0.0)
    top_k_margin: float
    top_k_probability_margin: float


def filter_sampling_logits(
    masked_logits: npt.ArrayLike,
    config: SamplingConfig,
    *,
    seen_token_ids: Sequence[int] = (),
) -> npt.NDArray[np.float64]:
    """Apply sampling-stage penalties and filters in deterministic order."""

    logits = apply_repetition_presence_penalty(
        masked_logits,
        seen_token_ids=seen_token_ids,
        repetition_penalty=config.repetition_penalty,
        presence_penalty=config.presence_penalty,
    )
    # Greedy still applies penalties and all deterministic filters below so
    # top-k/top-p/min-p selected support is identical to sampling support.
    temperature = 1.0 if config.temperature == 0.0 else config.temperature
    logits = logits / temperature
    finite_indices = np.flatnonzero(np.isfinite(logits))
    if finite_indices.size == 0:
        raise DecoderConfigurationError("no finite logits after penalties")
    # Stable deterministic order: descending logit, then ascending token id.
    ordered = sorted(
        (int(index) for index in finite_indices),
        key=lambda index: (-float(logits[index]), index),
    )
    kept = list(ordered)
    if config.top_k is not None:
        kept = kept[: config.top_k]
    if config.top_p is not None:
        probs = softmax_probabilities(logits)
        cumulative = 0.0
        selected: list[int] = []
        for index in kept:
            selected.append(index)
            cumulative += float(probs[index])
            if cumulative >= config.top_p:
                break
        kept = selected
    if config.min_p is not None:
        probs = softmax_probabilities(logits)
        if kept:
            threshold = config.min_p * float(probs[kept[0]])
            kept = [index for index in kept if float(probs[index]) >= threshold]
    keep_mask = np.zeros(logits.shape[0], dtype=np.bool_)
    keep_mask[kept] = True
    filtered = np.where(keep_mask, logits, -np.inf).astype(np.float64, copy=False)
    if not bool(np.any(np.isfinite(filtered))):
        raise DecoderConfigurationError("sampling filters removed every token")
    return filtered


def sample_token_from_logits(
    filtered_logits: npt.ArrayLike,
    *,
    greedy: bool,
    rng: np.random.Generator | None,
) -> int:
    """Select one token deterministically by greedy argmax or seeded RNG."""

    vector = _as_logit_vector(filtered_logits)
    finite = np.flatnonzero(np.isfinite(vector))
    if finite.size == 0:
        raise DecoderConfigurationError("cannot sample from an empty support")
    if greedy:
        # Deterministic tie-break by smallest token id.
        best_index = int(finite[0])
        best_value = float(vector[best_index])
        for index in finite[1:]:
            value = float(vector[index])
            if value > best_value:
                best_value = value
                best_index = int(index)
        return best_index
    if rng is None:
        raise DecoderConfigurationError("stochastic sampling requires a seeded RNG")
    probs = softmax_probabilities(vector)
    draw = float(rng.random())
    cumulative = 0.0
    for index in finite:
        cumulative += float(probs[index])
        if draw < cumulative:
            return int(index)
    return int(finite[-1])


def _as_logit_vector(logits: npt.ArrayLike) -> npt.NDArray[np.float64]:
    array = np.asarray(logits, dtype=np.float64)
    if array.ndim == 2:
        if array.shape[0] != 1:
            raise DecoderConfigurationError(
                "decoder processors accept a single next-token logit vector "
                f"(1, vocab); got shape {array.shape}"
            )
        array = array[0]
    if array.ndim != 1 or array.shape[0] < 1:
        raise DecoderConfigurationError(
            f"decoder processors require 1-D logits; got shape {array.shape}"
        )
    return array


__all__ = [
    "GRAMMAR_SUBSET_VERSION",
    "MARGIN_DISCLAIMER",
    "MAX_GRAMMAR_LANGUAGE_SIZE",
    "PIPELINE_DEFINITION_VERSION",
    "PIPELINE_STAGE_ORDER",
    "SUPPORTED_GRAMMAR_SUBSET",
    "DecoderConfigurationError",
    "DecoderError",
    "DistributionMetrics",
    "GrammarConstraintError",
    "GrammarField",
    "GrammarSpec",
    "GrammarTrie",
    "GrammarValidationResult",
    "LogitBiasConfig",
    "SamplingConfig",
    "UnsupportedGrammarConstructError",
    "apply_grammar_mask",
    "apply_logit_bias",
    "apply_repetition_presence_penalty",
    "distribution_metrics",
    "filter_sampling_logits",
    "log_softmax_nats",
    "sample_token_from_logits",
    "shannon_entropy_nats",
    "softmax_probabilities",
]
