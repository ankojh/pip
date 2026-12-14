"""Two-phase reasoning plus constrained output decoding (ticket M2·2).

PLAN §03.3 requires an explicit *constrained output decision* pipeline:

    raw logits -> optional logit bias -> CFG / JSON-schema finite-state mask -> decode

This module implements that order for one decision call and keeps the three
confidence questions strictly separate:

* **syntax confidence** — exposed token scores, their unit (``logit``,
  ``log_prob`` or normalized ``prob``), token positions and pre/post-mask
  values. When a backend does not expose scores this is an explicit
  :class:`~pip_core.schemas.AbsentField`, never a fabricated zero.
* **semantic-target correctness** — whether the decoded document names a legal
  action whose bounds and payload are valid. A grammar proves permitted syntax
  only; it never proves the target is right.
* **action legality** — the final validator passed by the caller always runs
  after decoding. Truncation, timeout, dead-end masks and parse/validation
  failures stay typed failures and can never become a successful action.

Two decoding modes are supported and always labelled:

* ``native_mask=True`` — the backend can expose per-step alternatives, so the
  finite-state mask filters each step before selection (a real constrained
  decode).
* ``native_mask=False`` — a capability-restricted or remote backend exposes no
  mask/logit hook. The decoder decodes honestly, validates at the end and
  retries within a bounded budget. No mask claim is ever made.

The module holds no desktop handle, no evaluator ground truth and no controller
state; it returns frozen records to its caller.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from pip_core.models.grammar import validate_json_instance
from pip_core.operator.protocols import (
    CancellationToken,
    OperationCancelledError,
    monotonic_ms,
)
from pip_core.schemas import AbsentField, AbsentReason

DECODING_VERSION = "m2.2.constrained-decoding.v1"
"""Version of the decoding procedure; bump when the mask or records change."""

CLOSE_OUT_TOKEN = "</think>"
"""Clean close-out trigger emitted before the structured action phase."""

END_OF_SEQUENCE = ""
"""Backend alternative that ends the action phase (an empty text piece)."""


class DecodeStatus(StrEnum):
    """Typed result of one constrained decode."""

    OK = "ok"
    THINK_BUDGET_EXHAUSTED = "think_budget_exhausted"
    TRUNCATED = "truncated"
    TIMEOUT = "timeout"
    MASK_DEAD_END = "mask_dead_end"
    PARSE_ERROR = "parse_error"
    SCHEMA_INVALID = "schema_invalid"
    NO_VALID_ACTION = "no_valid_action"


class ScoreUnit(StrEnum):
    """Unit of a token score. Never conflate logits with probabilities."""

    LOGIT = "logit"
    LOG_PROB = "log_prob"
    PROB = "prob"


class ProbeResult(StrEnum):
    """Prefix viability of one partially decoded JSON document."""

    VALID = "valid"
    INCOMPLETE = "incomplete"
    INVALID = "invalid"


@dataclass(frozen=True)
class TokenAlternative:
    """One candidate text piece and its raw backend score."""

    token: str
    score: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.score):
            raise ValueError("token scores must be finite")


@dataclass(frozen=True)
class LogitBias:
    """Optional per-token additive bias applied *before* the grammar mask."""

    entries: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        for token, value in self.entries:
            if not token:
                raise ValueError("a logit bias entry needs a token")
            if not math.isfinite(value):
                raise ValueError("logit bias values must be finite")

    def bias_for(self, token: str) -> float:
        """Additive bias for ``token`` (zero when unlisted)."""

        for candidate, value in self.entries:
            if candidate == token:
                return value
        return 0.0

    @classmethod
    def uniform(cls, entries: Mapping[str, float]) -> LogitBias:
        """Deterministic constructor from a mapping (sorted for reproducibility)."""

        return cls(tuple(sorted(entries.items())))


NO_BIAS = LogitBias()


@dataclass(frozen=True)
class DecodingCapabilities:
    """What one backend can honestly do for constrained decoding."""

    native_grammar_mask: bool
    exposed_logprobs: bool
    score_unit: ScoreUnit
    max_steps: int = 512
    label: str = "backend"

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        if not self.label:
            raise ValueError("decoding capabilities require a label")


@dataclass(frozen=True)
class ThinkRequest:
    """One bounded thinking phase request."""

    budget_tokens: int
    max_tokens: int
    deadline_ms: int
    token: CancellationToken | None = None

    def __post_init__(self) -> None:
        if self.budget_tokens < 0:
            raise ValueError("thinking budget cannot be negative")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")


@dataclass(frozen=True)
class ThinkPhase:
    """Result of the exposed reasoning phase.

    ``closed_out`` is true only when the phase ended with the explicit close-out
    trigger. A phase that hit its budget without one is a typed failure, never a
    silent truncation.
    """

    text: str = ""
    tokens: int = 0
    budget_tokens: int = 0
    closed_out: bool = True
    truncated: bool = False
    provenance: str = "native_thinking"

    def __post_init__(self) -> None:
        if self.tokens < 0 or self.budget_tokens < 0:
            raise ValueError("thinking token counts cannot be negative")
        if self.tokens > self.budget_tokens and self.closed_out:
            raise ValueError("a closed-out phase cannot exceed its budget")


@dataclass(frozen=True)
class SamplingSpec:
    """Deterministic sampling controls. Greedy is the default."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.temperature < 0.0:
            raise ValueError("temperature cannot be negative")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError("top_k must be positive when set")


GREEDY = SamplingSpec()


@dataclass(frozen=True)
class TokenRecord:
    """One decoded step with pre-mask and post-mask provenance.

    ``raw_score`` is exactly what the backend exposed. ``biased_score`` adds the
    optional logit bias. ``post_mask_logprob`` is the renormalized log-probability
    over the mask-allowed alternatives at this step, and is absent when no mask
    was applied (never silently equal to the raw score).
    """

    position: int
    token: str
    raw_score: float
    biased_score: float
    unit: ScoreUnit
    allowed_by_mask: bool = True
    post_mask_logprob: float | AbsentField[float] = field(
        default_factory=lambda: AbsentField[float](
            absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float"
        )
    )


@dataclass(frozen=True)
class SyntaxConfidence:
    """Token-level confidence, kept apart from semantic correctness.

    The record names its unit and aggregation so a consumer cannot mistake a
    confident punctuation token for a correct target. When the backend exposes no
    scores, ``available`` is false and every value is an explicit
    :class:`AbsentField` whose reason distinguishes "not exposed" from
    "unsupported capability".
    """

    available: bool
    unit: ScoreUnit
    grammar_enforced: bool
    token_count: int
    sequence_logprob: float | AbsentField[float]
    mean_token_probability: float | AbsentField[float]
    min_token_probability: float | AbsentField[float]
    absent_reason: AbsentReason | None = None

    def __post_init__(self) -> None:
        if self.token_count < 0:
            raise ValueError("token_count cannot be negative")
        if not self.available and self.absent_reason is None:
            raise ValueError("unavailable token scores require an explicit reason")
        for name in (
            "sequence_logprob",
            "mean_token_probability",
            "min_token_probability",
        ):
            value = getattr(self, name)
            if self.available and isinstance(value, AbsentField):
                raise ValueError(f"available syntax confidence needs {name}")


@dataclass(frozen=True)
class SemanticAssessment:
    """Whether the decoded document names a legal, in-bounds action.

    This is deliberately *not* derived from token scores. A caller-supplied
    validator decides schema/type/bounds/legality; a grammar pass alone leaves
    this record with ``schema_valid=True`` but ``legality_valid=False``.
    """

    schema_valid: bool
    legality_valid: bool
    problems: tuple[str, ...] = ()
    action_type: str | None = None
    target_hash: str | None = None

    def __post_init__(self) -> None:
        if not self.schema_valid and not self.problems:
            raise ValueError("an invalid document needs at least one problem")
        if not self.legality_valid and self.schema_valid and not self.problems:
            raise ValueError("an illegal action needs at least one problem")


@dataclass(frozen=True)
class DecodeRequest:
    """Everything one constrained decode needs, with no hidden defaults."""

    schema: Mapping[str, object]
    validate: Callable[[Mapping[str, object]], tuple[str, ...]]
    generation: int
    think_budget_tokens: int = 0
    max_output_tokens: int = 96
    deadline_ms: int = 0
    token: CancellationToken | None = None
    sampling: SamplingSpec = GREEDY
    logit_bias: LogitBias = NO_BIAS
    native_mask: bool = True
    attempt: int = 1

    def __post_init__(self) -> None:
        if self.think_budget_tokens < 0:
            raise ValueError("think_budget_tokens cannot be negative")
        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        if self.deadline_ms < 0:
            raise ValueError("deadline_ms cannot be negative")
        if self.generation < 0:
            raise ValueError("generation cannot be negative")
        if self.attempt < 1:
            raise ValueError("attempt starts at one")


@dataclass(frozen=True)
class DecodedDecision:
    """One typed decode outcome. Failures never carry a document."""

    status: DecodeStatus
    generation: int
    document: Mapping[str, object] | None
    action_text: str
    think: ThinkPhase
    syntax: SyntaxConfidence
    semantic: SemanticAssessment | None
    tokens: tuple[TokenRecord, ...]
    mask_applied: bool
    attempt: int
    latency_ms: int
    failure_detail: str | None = None

    @property
    def ok(self) -> bool:
        """True only for a validated document."""

        return self.status is DecodeStatus.OK

    def __post_init__(self) -> None:
        if self.status is DecodeStatus.OK and self.document is None:
            raise ValueError("a successful decode must carry its document")
        if self.status is not DecodeStatus.OK and self.document is not None:
            raise ValueError("a failed decode cannot carry a document")
        if self.status is not DecodeStatus.OK and not self.failure_detail:
            raise ValueError("a failed decode must explain the failure")
        if self.latency_ms < 0:
            raise ValueError("latency_ms cannot be negative")


# --------------------------------------------------------------------------- #
# Documented JSON-schema subset prefix probe (the finite-state mask)
# --------------------------------------------------------------------------- #


def _as_mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError("schema fragment must be an object")
    return value


def _string_list(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError("schema list must be an array")
    return tuple(str(item) for item in value)


class _Probe:
    """Incremental probe for one partially decoded JSON document."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._pos = 0

    def run(self, schema: Mapping[str, object]) -> ProbeResult:
        result = self._value(schema)
        if result is not ProbeResult.VALID:
            return result
        self._skip_ws()
        if self._pos != len(self._text):
            return ProbeResult.INVALID
        return ProbeResult.VALID

    # -- primitives ----------------------------------------------------

    def _skip_ws(self) -> None:
        while self._pos < len(self._text) and self._text[self._pos] in " \t\r\n":
            self._pos += 1

    def _peek(self) -> str | None:
        return self._text[self._pos] if self._pos < len(self._text) else None

    def _value(self, schema: Mapping[str, object]) -> ProbeResult:
        self._skip_ws()
        if self._pos >= len(self._text):
            return ProbeResult.INCOMPLETE
        schema_type = schema.get("type")
        if schema_type == "object":
            return self._object(schema)
        if schema_type == "array":
            return self._array(schema)
        if schema_type == "string":
            return self._string(schema)
        if schema_type in {"number", "integer"}:
            return self._number(schema, integer=schema_type == "integer")
        if schema_type == "boolean":
            return self._boolean()
        return ProbeResult.INVALID

    def _object(self, schema: Mapping[str, object]) -> ProbeResult:
        if self._peek() != "{":
            return ProbeResult.INVALID
        self._pos += 1
        properties = _as_mapping(schema.get("properties", {}))
        required = _string_list(schema.get("required"))
        additional = schema.get("additionalProperties", True)
        seen: set[str] = set()
        self._skip_ws()
        char = self._peek()
        if char is None:
            return ProbeResult.INCOMPLETE
        if char == "}":
            self._pos += 1
            return (
                ProbeResult.VALID
                if all(name in seen for name in required)
                else ProbeResult.INVALID
            )
        while True:
            self._skip_ws()
            char = self._peek()
            if char is None:
                return ProbeResult.INCOMPLETE
            if char != '"':
                return ProbeResult.INVALID
            key, state = self._raw_string()
            if state is not ProbeResult.VALID:
                return state
            assert key is not None
            if key in seen:
                return ProbeResult.INVALID
            seen.add(key)
            self._skip_ws()
            if self._peek() != ":":
                return ProbeResult.INCOMPLETE if self._peek() is None else (
                    ProbeResult.INVALID
                )
            self._pos += 1
            child = properties.get(key)
            if child is None:
                if additional is False:
                    return ProbeResult.INVALID
                result = self._value({})
            else:
                result = self._value(_as_mapping(child))
            if result is not ProbeResult.VALID:
                return result
            self._skip_ws()
            char = self._peek()
            if char == ",":
                self._pos += 1
                continue
            if char == "}":
                self._pos += 1
                return (
                    ProbeResult.VALID
                    if all(name in seen for name in required)
                    else ProbeResult.INVALID
                )
            return ProbeResult.INCOMPLETE if char is None else ProbeResult.INVALID

    def _array(self, schema: Mapping[str, object]) -> ProbeResult:
        if self._peek() != "[":
            return ProbeResult.INVALID
        self._pos += 1
        items = _as_mapping(schema.get("items", {}))
        self._skip_ws()
        char = self._peek()
        if char is None:
            return ProbeResult.INCOMPLETE
        if char == "]":
            self._pos += 1
            return ProbeResult.VALID
        while True:
            result = self._value(items)
            if result is not ProbeResult.VALID:
                return result
            self._skip_ws()
            char = self._peek()
            if char == ",":
                self._pos += 1
                continue
            if char == "]":
                self._pos += 1
                return ProbeResult.VALID
            return ProbeResult.INCOMPLETE if char is None else ProbeResult.INVALID

    def _string(self, schema: Mapping[str, object]) -> ProbeResult:
        value, state = self._raw_string(enum=_string_list(schema.get("enum")) or None)
        if state is not ProbeResult.VALID:
            return state
        enum = _string_list(schema.get("enum"))
        if enum and value not in enum:
            return ProbeResult.INVALID
        return ProbeResult.VALID

    def _raw_string(
        self, *, enum: Sequence[str] | None = None
    ) -> tuple[str | None, ProbeResult]:
        if self._peek() != '"':
            return None, ProbeResult.INVALID
        self._pos += 1
        literal: list[str] = []
        while True:
            char = self._peek()
            if char is None:
                if enum is not None and not any(
                    option.startswith("".join(literal)) for option in enum
                ):
                    return None, ProbeResult.INVALID
                return None, ProbeResult.INCOMPLETE
            if char == "\\":
                self._pos += 1
                escaped = self._peek()
                if escaped is None:
                    return None, ProbeResult.INCOMPLETE
                literal.append(self._decode_escape(escaped))
                self._pos += 1
                continue
            if char == '"':
                self._pos += 1
                return "".join(literal), ProbeResult.VALID
            if ord(char) < 0x20:
                return None, ProbeResult.INVALID
            literal.append(char)
            self._pos += 1

    @staticmethod
    def _decode_escape(char: str) -> str:
        return {
            '"': '"',
            "\\": "\\",
            "/": "/",
            "b": "\b",
            "f": "\f",
            "n": "\n",
            "r": "\r",
            "t": "\t",
        }.get(char, char)

    def _number(self, schema: Mapping[str, object], *, integer: bool) -> ProbeResult:
        start = self._pos
        allowed = set("0123456789+-.eE")
        while self._pos < len(self._text) and self._text[self._pos] in allowed:
            self._pos += 1
        literal = self._text[start : self._pos]
        if not literal:
            return ProbeResult.INVALID
        if self._pos >= len(self._text):
            return ProbeResult.INCOMPLETE
        if integer and any(marker in literal for marker in ".eE"):
            return ProbeResult.INVALID
        try:
            value = float(literal)
        except ValueError:
            return ProbeResult.INVALID
        if not math.isfinite(value):
            return ProbeResult.INVALID
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if isinstance(minimum, (int, float)) and value < float(minimum):
            return ProbeResult.INVALID
        if isinstance(maximum, (int, float)) and value > float(maximum):
            return ProbeResult.INVALID
        return ProbeResult.VALID

    def _boolean(self) -> ProbeResult:
        for literal in ("true", "false"):
            remaining = self._text[self._pos :]
            if literal.startswith(remaining) and remaining:
                self._pos += len(remaining)
                return (
                    ProbeResult.VALID if len(remaining) == len(literal)
                    else ProbeResult.INCOMPLETE
                )
        return ProbeResult.INVALID


class JsonSchemaMask:
    """Finite-state mask over the documented JSON-schema grammar subset.

    The mask answers ``viable(prefix)``: can this text still become a document
    that satisfies the schema? It filters *syntax* only. It never claims that the
    action named by the document is correct, in bounds or legal; that is
    :class:`SemanticAssessment`.
    """

    def __init__(self, schema: Mapping[str, object]) -> None:
        # Fail at construction (not mid-decode) for an unsupported dialect.
        validate_json_instance({}, dict(schema))
        self._schema = dict(schema)

    @property
    def schema(self) -> Mapping[str, object]:
        """The schema this mask enforces."""

        return dict(self._schema)

    def probe(self, prefix: str) -> ProbeResult:
        """Whether ``prefix`` is valid, incomplete or impossible."""

        return _Probe(prefix).run(self._schema)

    def viable(self, prefix: str) -> bool:
        """True when ``prefix`` can still grow into a valid document."""

        return self.probe(prefix) is not ProbeResult.INVALID

    def errors(self, text: str) -> tuple[str, ...]:
        """Validation problems for a *finished* document (empty means valid)."""

        if self.probe(text) is not ProbeResult.VALID:
            return ("document is not a complete valid instance of the schema",)
        try:
            document: object = json.loads(text)
        except json.JSONDecodeError as exc:  # pragma: no cover - probe already checked
            return (f"json decode failed: {exc.msg}",)
        return validate_json_instance(document, self._schema)


# --------------------------------------------------------------------------- #
# Decoder
# --------------------------------------------------------------------------- #


class ConstrainedDecoderBackendProtocol(Protocol):
    """Token-lattice surface a decoder needs. It holds no desktop handle."""

    def capabilities(self) -> DecodingCapabilities:
        """Honest capability report for this backend."""

        ...

    def think(self, request: ThinkRequest) -> ThinkPhase:
        """Run (or skip) the exposed reasoning phase."""

        ...

    def score_action(
        self, prefix: str, position: int, *, deadline_ms: int
    ) -> Sequence[TokenAlternative]:
        """Score the next action text piece after ``prefix``."""

        ...


def _softmax(scores: Sequence[tuple[str, float]]) -> list[tuple[str, float]]:
    if not scores:
        return []
    best = max(score for _, score in scores)
    weights = [(token, math.exp(score - best)) for token, score in scores]
    total = sum(weight for _, weight in weights)
    return [(token, weight / total) for token, weight in weights]


def _to_log_prob(unit: ScoreUnit, score: float) -> float:
    if unit is ScoreUnit.LOG_PROB:
        return score
    if unit is ScoreUnit.PROB:
        return math.log(max(score, 1e-12))
    return score  # a raw logit is recorded as-is, never relabelled a probability


@dataclass(frozen=True)
class _Choice:
    token: str
    index: int
    post_mask_logprob: float | AbsentField[float]


class ConstrainedDecoder:
    """Decode one action document under the documented grammar mask."""

    def __init__(
        self,
        backend: ConstrainedDecoderBackendProtocol,
        *,
        clock: Callable[[], int] = monotonic_ms,
    ) -> None:
        self._backend = backend
        self._clock = clock

    @property
    def backend(self) -> ConstrainedDecoderBackendProtocol:
        """The wrapped backend, for diagnostics only."""

        return self._backend

    def decode(self, request: DecodeRequest) -> DecodedDecision:
        """One attempt. Bounded retries belong to :meth:`decode_with_retries`."""

        started = self._clock()
        capabilities = self._backend.capabilities()
        self._check_liveness(request)
        think = self._run_think(request)
        if not think.closed_out:
            return self._failed(
                DecodeStatus.THINK_BUDGET_EXHAUSTED,
                request,
                think,
                started,
                detail=(
                    "thinking budget was exhausted before the close-out trigger; "
                    "no action was produced"
                ),
            )
        if self._expired(request, started):
            return self._timeout(request, think, started)

        mask = (
            JsonSchemaMask(request.schema)
            if request.native_mask and capabilities.native_grammar_mask
            else None
        )
        rng = random.Random(request.sampling.seed * 1_000 + request.attempt)
        text = ""
        records: list[TokenRecord] = []
        status: DecodeStatus | None = None
        detail: str | None = None
        steps = min(request.max_output_tokens, capabilities.max_steps)
        for position in range(steps):
            if self._expired(request, started):
                status, detail = DecodeStatus.TIMEOUT, "decoding deadline expired"
                break
            self._check_liveness(request)
            alternatives = self._backend.score_action(
                text, position, deadline_ms=request.deadline_ms
            )
            if not alternatives:
                status = (
                    DecodeStatus.MASK_DEAD_END
                    if mask is not None
                    else DecodeStatus.PARSE_ERROR
                )
                detail = "the backend returned no token alternatives"
                break
            biased = [
                TokenAlternative(
                    token=item.token,
                    score=item.score + request.logit_bias.bias_for(item.token),
                )
                for item in alternatives
            ]
            choice = self._select(biased, mask, text, request.sampling, rng)
            if choice is None:
                status = DecodeStatus.MASK_DEAD_END
                detail = "no alternative keeps the document viable under the grammar mask"
                break
            record = self._record(
                position=position,
                chosen=choice,
                raw=alternatives,
                biased=biased,
                unit=capabilities.score_unit,
                masked=mask is not None,
            )
            if choice.token == END_OF_SEQUENCE:
                records.append(record)
                break
            text += choice.token
            records.append(record)
        else:
            status = DecodeStatus.TRUNCATED
            detail = f"decoding exceeded {steps} tokens without a close-out"
        if status is not None:
            return self._failed(
                status, request, think, started, detail=detail, records=records, text=text
            )

        syntax = self._syntax_confidence(
            capabilities=capabilities, records=records, masked=mask is not None
        )
        if mask is not None:
            problems = mask.errors(text)
            if problems:
                return self._failed(
                    DecodeStatus.SCHEMA_INVALID,
                    request,
                    think,
                    started,
                    detail="; ".join(problems),
                    records=records,
                    text=text,
                    syntax=syntax,
                )
        document = self._parse(text)
        if isinstance(document, str):
            return self._failed(
                DecodeStatus.PARSE_ERROR,
                request,
                think,
                started,
                detail=document,
                records=records,
                text=text,
                syntax=syntax,
            )
        problems = request.validate(document)
        semantic = SemanticAssessment(
            schema_valid=True,
            legality_valid=not problems,
            problems=tuple(problems),
            action_type=str(document.get("action")) if "action" in document else None,
        )
        if problems:
            return DecodedDecision(
                status=DecodeStatus.NO_VALID_ACTION,
                generation=request.generation,
                document=None,
                action_text=text,
                think=think,
                syntax=syntax,
                semantic=semantic,
                tokens=tuple(records),
                mask_applied=mask is not None,
                attempt=request.attempt,
                latency_ms=max(0, self._clock() - started),
                failure_detail="final validation rejected the decoded action: "
                + "; ".join(problems),
            )
        return DecodedDecision(
            status=DecodeStatus.OK,
            generation=request.generation,
            document=document,
            action_text=text,
            think=think,
            syntax=syntax,
            semantic=semantic,
            tokens=tuple(records),
            mask_applied=mask is not None,
            attempt=request.attempt,
            latency_ms=max(0, self._clock() - started),
        )

    def decode_with_retries(
        self, request: DecodeRequest, *, max_attempts: int = 2
    ) -> tuple[DecodedDecision, ...]:
        """Bounded-retry fallback, used when the backend lacks a native mask.

        Every attempt is returned so a caller records failures instead of hiding
        them. The last attempt's status is the caller-visible outcome.
        """

        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        attempts: list[DecodedDecision] = []
        for index in range(max_attempts):
            attempt_request = DecodeRequest(
                schema=request.schema,
                validate=request.validate,
                generation=request.generation,
                think_budget_tokens=request.think_budget_tokens,
                max_output_tokens=request.max_output_tokens,
                deadline_ms=request.deadline_ms,
                token=request.token,
                sampling=request.sampling,
                logit_bias=request.logit_bias,
                native_mask=request.native_mask,
                attempt=index + 1,
            )
            decision = self.decode(attempt_request)
            attempts.append(decision)
            if decision.ok:
                break
        return tuple(attempts)

    # -- internals -----------------------------------------------------

    def _run_think(self, request: DecodeRequest) -> ThinkPhase:
        if request.think_budget_tokens <= 0:
            return ThinkPhase(budget_tokens=request.think_budget_tokens, closed_out=True)
        return self._backend.think(
            ThinkRequest(
                budget_tokens=request.think_budget_tokens,
                max_tokens=request.think_budget_tokens + 16,
                deadline_ms=request.deadline_ms,
                token=request.token,
            )
        )

    def _expired(self, request: DecodeRequest, started: int) -> bool:
        if request.deadline_ms <= 0:
            return False
        return self._clock() >= request.deadline_ms

    @staticmethod
    def _check_liveness(request: DecodeRequest) -> None:
        if request.token is None:
            return
        if request.token.cancelled:
            raise OperationCancelledError(
                f"generation {request.token.generation} was cancelled during decoding"
            )

    def _select(
        self,
        alternatives: Sequence[TokenAlternative],
        mask: JsonSchemaMask | None,
        prefix: str,
        sampling: SamplingSpec,
        rng: random.Random,
    ) -> _Choice | None:
        allowed: list[tuple[int, TokenAlternative]] = []
        for index, item in enumerate(alternatives):
            if item.token == END_OF_SEQUENCE:
                if mask is None or not mask.errors(prefix):
                    allowed.append((index, item))
                continue
            if mask is None or mask.viable(prefix + item.token):
                allowed.append((index, item))
        if not allowed:
            return None
        if sampling.temperature <= 0.0:
            index, chosen = max(
                allowed, key=lambda pair: (pair[1].score, -pair[0])
            )
        else:
            top = sorted(allowed, key=lambda pair: (-pair[1].score, pair[0]))
            if sampling.top_k is not None:
                top = top[: sampling.top_k]
            weights = _softmax([(item.token, item.score / sampling.temperature)
                                for _, item in top])
            cutoff = 0.0
            kept: list[tuple[int, float]] = []
            for (index, _), (_, weight) in zip(top, weights, strict=True):
                kept.append((index, weight))
                cutoff += weight
                if cutoff >= sampling.top_p:
                    break
            total = sum(weight for _, weight in kept)
            draw = rng.random() * total
            cursor = 0.0
            selected_index = kept[-1][0]
            for index, weight in kept:
                cursor += weight
                if draw <= cursor:
                    selected_index = index
                    break
            index = selected_index
            chosen = next(item for candidate, item in allowed if candidate == index)
        masked_probability: float | AbsentField[float]
        if mask is None:
            masked_probability = AbsentField[float](
                absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float"
            )
        else:
            scores = [(item.token, item.score) for _, item in allowed]
            distribution = dict(_softmax(scores))
            probability = max(distribution.get(chosen.token, 0.0), 1e-12)
            masked_probability = math.log(probability)
        return _Choice(
            token=chosen.token, index=index, post_mask_logprob=masked_probability
        )

    @staticmethod
    def _record(
        *,
        position: int,
        chosen: _Choice,
        raw: Sequence[TokenAlternative],
        biased: Sequence[TokenAlternative],
        unit: ScoreUnit,
        masked: bool,
    ) -> TokenRecord:
        return TokenRecord(
            position=position,
            token=chosen.token,
            raw_score=raw[chosen.index].score,
            biased_score=biased[chosen.index].score,
            unit=unit,
            allowed_by_mask=masked,
            post_mask_logprob=chosen.post_mask_logprob,
        )

    @staticmethod
    def _syntax_confidence(
        *,
        capabilities: DecodingCapabilities,
        records: Sequence[TokenRecord],
        masked: bool,
    ) -> SyntaxConfidence:
        if not capabilities.exposed_logprobs:
            absent = AbsentField[float](
                absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
            )
            return SyntaxConfidence(
                available=False,
                unit=capabilities.score_unit,
                grammar_enforced=masked,
                token_count=len(records),
                sequence_logprob=absent,
                mean_token_probability=absent,
                min_token_probability=absent,
                absent_reason=AbsentReason.NOT_EXPOSED,
            )
        log_probs: list[float] = []
        for record in records:
            if record.token == END_OF_SEQUENCE:
                continue
            if isinstance(record.post_mask_logprob, AbsentField):
                log_probs.append(_to_log_prob(record.unit, record.biased_score))
            else:
                log_probs.append(record.post_mask_logprob)
        if not log_probs:
            return SyntaxConfidence(
                available=True,
                unit=capabilities.score_unit,
                grammar_enforced=masked,
                token_count=0,
                sequence_logprob=0.0,
                mean_token_probability=1.0,
                min_token_probability=1.0,
            )
        probabilities = [min(1.0, max(1e-12, math.exp(value))) for value in log_probs]
        return SyntaxConfidence(
            available=True,
            unit=capabilities.score_unit,
            grammar_enforced=masked,
            token_count=len(log_probs),
            sequence_logprob=sum(log_probs),
            mean_token_probability=sum(probabilities) / len(probabilities),
            min_token_probability=min(probabilities),
        )

    @staticmethod
    def _parse(text: str) -> Mapping[str, object] | str:
        stripped = text.strip()
        if not stripped:
            return "the backend produced an empty action document"
        try:
            parsed: object = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return f"json decode failed: {exc.msg} at char {exc.pos}"
        if not isinstance(parsed, Mapping):
            return "the top-level action document is not a JSON object"
        return parsed

    def _timeout(
        self, request: DecodeRequest, think: ThinkPhase, started: int
    ) -> DecodedDecision:
        return self._failed(
            DecodeStatus.TIMEOUT,
            request,
            think,
            started,
            detail="decoding deadline expired before any action was produced",
        )

    def _failed(
        self,
        status: DecodeStatus,
        request: DecodeRequest,
        think: ThinkPhase,
        started: int,
        *,
        detail: str | None = None,
        records: Sequence[TokenRecord] = (),
        text: str = "",
        syntax: SyntaxConfidence | None = None,
    ) -> DecodedDecision:
        capabilities = self._backend.capabilities()
        return DecodedDecision(
            status=status,
            generation=request.generation,
            document=None,
            action_text=text,
            think=think,
            syntax=syntax
            if syntax is not None
            else self._syntax_confidence(
                capabilities=capabilities, records=records, masked=False
            ),
            semantic=None,
            tokens=tuple(records),
            mask_applied=request.native_mask and capabilities.native_grammar_mask,
            attempt=request.attempt,
            latency_ms=max(0, self._clock() - started),
            failure_detail=detail or status.value,
        )


__all__ = [
    "CLOSE_OUT_TOKEN",
    "DECODING_VERSION",
    "END_OF_SEQUENCE",
    "GREEDY",
    "NO_BIAS",
    "ConstrainedDecoder",
    "ConstrainedDecoderBackendProtocol",
    "DecodeRequest",
    "DecodeStatus",
    "DecodedDecision",
    "DecodingCapabilities",
    "JsonSchemaMask",
    "LogitBias",
    "ProbeResult",
    "SamplingSpec",
    "ScoreUnit",
    "SemanticAssessment",
    "SyntaxConfidence",
    "ThinkPhase",
    "ThinkRequest",
    "TokenAlternative",
    "TokenRecord",
]
