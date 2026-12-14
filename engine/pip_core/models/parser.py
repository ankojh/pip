"""Typed parsing of model output into a Schema v1 :class:`Proposal`.

The parser is the only place raw model text becomes a typed action. It enforces
the documented grammar subset, then semantic action legality and coordinate
bounds, and finally maps model-pixel coordinates through the exact
:class:`~pip_core.perception.transforms.ModelCoordinateTransform` into desktop
points. It never clamps an out-of-bounds point, never invents reasoning text, and
never performs an effect: the result is a proposal, which still needs policy,
approval (where required) and a native pre-dispatch check.

A malformed reply raises :class:`~pip_core.models.errors.MalformedModelOutputError`
carrying one bounded :class:`~pip_core.models.errors.ModelOutputFailure`; the
prediction pipeline owns the bounded retry budget.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Callable
from typing import Literal, Self

from pydantic import Field, model_validator

from pip_core.models.contracts import (
    AdapterResponse,
    ReasoningMode,
    TokenLogprob,
)
from pip_core.models.errors import MalformedModelOutputError, ModelOutputFailure
from pip_core.models.grammar import validate_action_document
from pip_core.models.prompts import PromptBuild
from pip_core.perception.transforms import ModelCoordinateTransform
from pip_core.schemas import (
    MAX_TEXT_PAYLOAD_CHARS,
    AbsentField,
    AbsentFloat,
    AbsentInt,
    AbsentReason,
    AbsentString,
    ActionPayload,
    ActionType,
    CoordinateSpace,
    Point,
    Proposal,
    ProposalTarget,
    ReasoningProvenance,
    ReasoningTrace,
    StrictModel,
    TargetPoint,
    is_absent,
)

_CODE_FENCE = re.compile(r"^```(?:json)?\s*\n?(?P<body>.*?)\n?```$", re.DOTALL)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def absent_text(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentString:
    """A fresh explicit absence marker for text."""

    return AbsentField[str](absent_reason=reason, type_hint="str")


def absent_int(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentInt:
    """A fresh explicit absence marker for an integer."""

    return AbsentField[int](absent_reason=reason, type_hint="int")


def absent_float(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentFloat:
    """A fresh explicit absence marker for a float."""

    return AbsentField[float](absent_reason=reason, type_hint="float")


class ProposalContext(StrictModel):
    """The frozen identity a proposal must echo from its observation."""

    run_id: str = Field(min_length=1, max_length=64)
    step_id: str = Field(min_length=1, max_length=64)
    observation_id: str = Field(min_length=1, max_length=64)
    observation_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    display_id: str = Field(min_length=1, max_length=64)
    generation: int = Field(default=0, ge=0)


class ParsedAction(StrictModel):
    """A validated action in the preprocessed model pixel space.

    ``point_model_px`` is expressed in the exact pixels of the model input. The
    :class:`Proposal` in :class:`ParsedPrediction` carries the desktop-point
    conversion, so both spaces remain inspectable in evidence.
    """

    action_type: ActionType
    point_model_px: Point | None = None
    space: str | None = Field(default=None, max_length=16)
    expected_visible_change: str = Field(min_length=1, max_length=1_000)
    confidence: AbsentFloat
    payload_text: AbsentString
    payload_keys: tuple[str, ...] | None = None
    duration_ms: AbsentInt
    scroll_dx: AbsentFloat
    scroll_dy: AbsentFloat

    @model_validator(mode="after")
    def _shape_is_complete(self) -> Self:
        if self.space is not None and self.space not in {"model_px", "image_px"}:
            raise ValueError(f"unknown coordinate space {self.space!r}")
        if self.action_type in {
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.RIGHT_CLICK,
            ActionType.MOVE,
            ActionType.DRAG,
            ActionType.SCROLL,
        } and self.point_model_px is None:
            raise ValueError(f"action {self.action_type.value!r} requires a point")
        if self.action_type is ActionType.TYPE_TEXT:
            text = self.payload_text
            if isinstance(text, AbsentField) or not text:
                raise ValueError("type_text requires non-empty payload text")
            if len(text) > MAX_TEXT_PAYLOAD_CHARS:
                raise ValueError("type_text payload exceeds the bounded text limit")
        if self.action_type in {ActionType.KEY_PRESS, ActionType.HOTKEY} and (
            not self.payload_keys
        ):
            raise ValueError(f"{self.action_type.value!r} requires keys")
        if self.action_type is ActionType.SCROLL and (
            is_absent(self.scroll_dx) and is_absent(self.scroll_dy)
        ):
            raise ValueError("scroll requires a non-absent scroll delta")
        return self


class ParsedPrediction(StrictModel):
    """A typed proposal plus its reasoning provenance and parse metadata."""

    action: ParsedAction
    proposal: Proposal
    reasoning: ReasoningTrace
    reasoning_text: AbsentString
    raw_text: str = Field(min_length=0, max_length=60_000)
    logprobs: tuple[TokenLogprob, ...] | AbsentField[tuple[TokenLogprob, ...]]
    parse_ms: float = Field(ge=0.0)
    attempt: int = Field(ge=1, le=64)
    warnings: tuple[str, ...] = Field(default_factory=tuple)


def _failure(
    *,
    attempt: int,
    stage: Literal["json_decode", "grammar", "action_validation", "reasoning"],
    detail: str,
    raw_text: str,
) -> ModelOutputFailure:
    return ModelOutputFailure(
        attempt=attempt,
        stage=stage,
        detail=detail[:2_000],
        raw_text_sha256=hashlib.sha256(raw_text.encode()).hexdigest()
        if raw_text
        else None,
        raw_text_excerpt=raw_text[:500] if raw_text else None,
    )


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = _CODE_FENCE.match(stripped)
    if match is not None:
        return match.group("body").strip()
    return stripped


def _extract_between(text: str, open_tag: str, close_tag: str) -> str | None:
    start = text.find(open_tag)
    if start < 0:
        return None
    end = text.find(close_tag, start + len(open_tag))
    if end < 0:
        return None
    return text[start + len(open_tag) : end]


class ModelOutputParser:
    """Parse one model reply into a typed proposal; measured parse timing included."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock

    def parse(
        self,
        response: AdapterResponse,
        *,
        prompt: PromptBuild,
        context: ProposalContext,
        transform: ModelCoordinateTransform,
        attempt: int = 1,
    ) -> ParsedPrediction:
        """Parse ``response`` or raise a one-attempt malformed-output error."""

        started = self._clock()
        warnings: list[str] = []
        mode = prompt.reasoning_mode_effective
        action_text = self._action_text(
            response.raw_text, prompt, attempt=attempt, warnings=warnings
        )
        document = self._decode(action_text, attempt=attempt, raw_text=response.raw_text)
        action = self._build_action(
            document,
            attempt=attempt,
            raw_text=response.raw_text,
            transform=transform,
            warnings=warnings,
        )
        proposal = self._build_proposal(
            action,
            context=context,
            transform=transform,
            attempt=attempt,
            raw_text=response.raw_text,
        )
        reasoning_text, reasoning = self._build_reasoning(
            response,
            prompt=prompt,
            context=context,
            mode=mode,
            attempt=attempt,
            warnings=warnings,
        )
        parse_ms = max(0.0, (self._clock() - started) * 1_000.0)
        return ParsedPrediction(
            action=action,
            proposal=proposal,
            reasoning=reasoning,
            reasoning_text=reasoning_text,
            raw_text=response.raw_text,
            logprobs=response.logprobs,
            parse_ms=parse_ms,
            attempt=attempt,
            warnings=tuple(warnings),
        )

    def _action_text(
        self,
        raw_text: str,
        prompt: PromptBuild,
        *,
        attempt: int,
        warnings: list[str],
    ) -> str:
        mode = prompt.reasoning_mode_effective
        if mode is ReasoningMode.DIRECT:
            if "<thinking>" in raw_text or "<reasoning>" in raw_text:
                warnings.append(
                    "direct-mode reply contained reasoning tags; they were ignored, "
                    "not recorded as reasoning"
                )
            return raw_text
        open_tag = prompt.action_open_tag
        close_tag = prompt.action_close_tag
        if open_tag is None or close_tag is None:  # pragma: no cover - template invariant
            return raw_text
        extracted = _extract_between(raw_text, open_tag, close_tag)
        if extracted is None:
            raise MalformedModelOutputError(
                adapter_id="parser",
                attempts=attempt,
                max_retries=0,
                failures=(
                    _failure(
                        attempt=attempt,
                        stage="json_decode",
                        detail=f"missing action phase {open_tag}...{close_tag}",
                        raw_text=raw_text,
                    ),
                ),
                last_detail=f"missing action phase {open_tag}...{close_tag}",
            )
        return extracted

    def _decode(self, text: str, *, attempt: int, raw_text: str) -> dict[str, object]:
        cleaned = _strip_code_fence(text)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise MalformedModelOutputError(
                adapter_id="parser",
                attempts=attempt,
                max_retries=0,
                failures=(
                    _failure(
                        attempt=attempt,
                        stage="json_decode",
                        detail=f"json decode failed: {exc.msg} at char {exc.pos}",
                        raw_text=raw_text,
                    ),
                ),
                last_detail=f"json decode failed: {exc.msg}",
            ) from exc
        if not isinstance(parsed, dict):
            raise MalformedModelOutputError(
                adapter_id="parser",
                attempts=attempt,
                max_retries=0,
                failures=(
                    _failure(
                        attempt=attempt,
                        stage="json_decode",
                        detail="top-level JSON value is not an object",
                        raw_text=raw_text,
                    ),
                ),
                last_detail="top-level JSON value is not an object",
            )
        return parsed

    def _build_action(
        self,
        document: dict[str, object],
        *,
        attempt: int,
        raw_text: str,
        transform: ModelCoordinateTransform,
        warnings: list[str],
    ) -> ParsedAction:
        problems = validate_action_document(document)
        if problems:
            detail = "schema violation: " + "; ".join(problems)
            raise MalformedModelOutputError(
                adapter_id="parser",
                attempts=attempt,
                max_retries=0,
                failures=(
                    _failure(
                        attempt=attempt,
                        stage="grammar",
                        detail=detail,
                        raw_text=raw_text,
                    ),
                ),
                last_detail=detail[:300],
            )
        action_value = document.get("action")
        assert isinstance(action_value, str)
        try:
            action_type = ActionType(action_value)
        except ValueError as exc:  # pragma: no cover - schema enum already checked
            raise MalformedModelOutputError(
                adapter_id="parser",
                attempts=attempt,
                max_retries=0,
                failures=(
                    _failure(
                        attempt=attempt,
                        stage="action_validation",
                        detail=f"unsupported action {action_value!r}",
                        raw_text=raw_text,
                    ),
                ),
                last_detail=f"unsupported action {action_value!r}",
            ) from exc
        x = document.get("x")
        y = document.get("y")
        point: Point | None = None
        if x is not None or y is not None:
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                raise MalformedModelOutputError(
                    adapter_id="parser",
                    attempts=attempt,
                    max_retries=0,
                    failures=(
                        _failure(
                            attempt=attempt,
                            stage="action_validation",
                            detail="x and y must both be numbers when present",
                            raw_text=raw_text,
                        ),
                    ),
                    last_detail="x and y must both be numbers when present",
                )
            if not (math.isfinite(x) and math.isfinite(y)):
                raise MalformedModelOutputError(
                    adapter_id="parser",
                    attempts=attempt,
                    max_retries=0,
                    failures=(
                        _failure(
                            attempt=attempt,
                            stage="action_validation",
                            detail="coordinates must be finite numbers",
                            raw_text=raw_text,
                        ),
                    ),
                    last_detail="coordinates must be finite numbers",
                )
            if not (
                0.0 <= x <= transform.model_width_px
                and 0.0 <= y <= transform.model_height_px
            ):
                detail = (
                    f"point ({x}, {y}) is outside the model image "
                    f"{transform.model_width_px}x{transform.model_height_px}"
                )
                raise MalformedModelOutputError(
                    adapter_id="parser",
                    attempts=attempt,
                    max_retries=0,
                    failures=(
                        _failure(
                            attempt=attempt,
                            stage="action_validation",
                            detail=detail,
                            raw_text=raw_text,
                        ),
                    ),
                    last_detail=detail,
                )
            point = Point(x=float(x), y=float(y))
        confidence_value = document.get("confidence")
        if confidence_value is None:
            confidence: AbsentFloat = absent_float(AbsentReason.NOT_EXPOSED)
        else:
            assert isinstance(confidence_value, (int, float))
            if not math.isfinite(confidence_value):
                raise MalformedModelOutputError(
                    adapter_id="parser",
                    attempts=attempt,
                    max_retries=0,
                    failures=(
                        _failure(
                            attempt=attempt,
                            stage="action_validation",
                            detail="confidence must be a finite number",
                            raw_text=raw_text,
                        ),
                    ),
                    last_detail="confidence must be a finite number",
                )
            confidence = float(confidence_value)
        text_value = document.get("text")
        payload_text: AbsentString = (
            text_value
            if isinstance(text_value, str)
            else absent_text(AbsentReason.NOT_APPLICABLE)
        )
        keys_value = document.get("keys")
        keys: tuple[str, ...] | None = None
        if isinstance(keys_value, list):
            keys = tuple(item for item in keys_value if isinstance(item, str))
            if len(keys) != len(keys_value):
                raise MalformedModelOutputError(
                    adapter_id="parser",
                    attempts=attempt,
                    max_retries=0,
                    failures=(
                        _failure(
                            attempt=attempt,
                            stage="action_validation",
                            detail="keys must all be strings",
                            raw_text=raw_text,
                        ),
                    ),
                    last_detail="keys must all be strings",
                )
        duration = document.get("duration_ms")
        scroll_dx = document.get("scroll_dx")
        scroll_dy = document.get("scroll_dy")
        for name, value in (
            ("duration_ms", duration),
            ("scroll_dx", scroll_dx),
            ("scroll_dy", scroll_dy),
        ):
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise MalformedModelOutputError(
                    adapter_id="parser",
                    attempts=attempt,
                    max_retries=0,
                    failures=(
                        _failure(
                            attempt=attempt,
                            stage="action_validation",
                            detail=f"{name} must be a finite number",
                            raw_text=raw_text,
                        ),
                    ),
                    last_detail=f"{name} must be a finite number",
                )
        expected = document.get("expected_visible_change")
        assert isinstance(expected, str)
        space_value = document.get("space")
        space = space_value if isinstance(space_value, str) else None
        try:
            return ParsedAction(
                action_type=action_type,
                point_model_px=point,
                space=space,
                expected_visible_change=expected,
                confidence=confidence,
                payload_text=payload_text,
                payload_keys=keys,
                duration_ms=round(float(duration))
                if isinstance(duration, (int, float))
                else absent_int(AbsentReason.NOT_APPLICABLE),
                scroll_dx=float(scroll_dx)
                if isinstance(scroll_dx, (int, float))
                else absent_float(AbsentReason.NOT_APPLICABLE),
                scroll_dy=float(scroll_dy)
                if isinstance(scroll_dy, (int, float))
                else absent_float(AbsentReason.NOT_APPLICABLE),
            )
        except ValueError as exc:
            detail = f"action validation failed: {exc}"
            raise MalformedModelOutputError(
                adapter_id="parser",
                attempts=attempt,
                max_retries=0,
                failures=(
                    _failure(
                        attempt=attempt,
                        stage="action_validation",
                        detail=detail,
                        raw_text=raw_text,
                    ),
                ),
                last_detail=detail[:300],
            ) from exc

    def _build_proposal(
        self,
        action: ParsedAction,
        *,
        context: ProposalContext,
        transform: ModelCoordinateTransform,
        attempt: int,
        raw_text: str,
    ) -> Proposal:
        target: ProposalTarget | None = None
        if action.point_model_px is not None:
            desktop = transform.model_to_desktop(action.point_model_px)
            target = ProposalTarget(
                coordinates=TargetPoint(
                    display_id=context.display_id,
                    space=CoordinateSpace.DESKTOP_POINTS,
                    point=desktop,
                )
            )
        payload: ActionPayload | None = None
        if action.action_type in {
            ActionType.TYPE_TEXT,
            ActionType.KEY_PRESS,
            ActionType.HOTKEY,
            ActionType.WAIT,
            ActionType.SCROLL,
        }:
            payload = ActionPayload(
                text=action.payload_text,
                keys=list(action.payload_keys) if action.payload_keys is not None else None,
                duration_ms=action.duration_ms,
                scroll_dx=action.scroll_dx,
                scroll_dy=action.scroll_dy,
            )
        action_digest = hashlib.sha256(raw_text.encode()).hexdigest()[:8]
        try:
            return Proposal(
                proposal_id=(
                    f"p-{context.run_id[:12]}-{context.step_id[:12]}-"
                    f"{attempt}-{action_digest}"
                ),
                run_id=context.run_id,
                step_id=context.step_id,
                observation_id=context.observation_id,
                observation_hash=context.observation_hash,
                generation=context.generation,
                action_type=action.action_type,
                target=target,
                payload=payload,
                expected_visible_change=action.expected_visible_change,
                rationale=absent_text(AbsentReason.NOT_APPLICABLE),
            )
        except ValueError as exc:
            detail = f"proposal validation failed: {exc}"
            raise MalformedModelOutputError(
                adapter_id="parser",
                attempts=attempt,
                max_retries=0,
                failures=(
                    _failure(
                        attempt=attempt,
                        stage="action_validation",
                        detail=detail,
                        raw_text=raw_text,
                    ),
                ),
                last_detail=detail[:300],
            ) from exc

    def _build_reasoning(
        self,
        response: AdapterResponse,
        *,
        prompt: PromptBuild,
        context: ProposalContext,
        mode: ReasoningMode,
        attempt: int,
        warnings: list[str],
    ) -> tuple[AbsentString, ReasoningTrace]:
        trace_id = (
            "rt-"
            + hashlib.sha256(
                f"{context.run_id}:{context.step_id}:{prompt.template_id}:{attempt}".encode()
            ).hexdigest()[:24]
        )
        if mode is ReasoningMode.DIRECT:
            # Schema v1 has no "no reasoning" provenance. For a local single-pass
            # model the honest statement is that native thinking was not exposed:
            # raw text and counts stay explicitly absent, never synthesized.
            return (
                absent_text(AbsentReason.NOT_EXPOSED),
                ReasoningTrace(
                    trace_id=trace_id,
                    run_id=context.run_id,
                    step_id=context.step_id,
                    flow_type="single_pass",
                    provenance=ReasoningProvenance.NATIVE_THINKING,
                    token_budget=absent_int(AbsentReason.NOT_APPLICABLE),
                    thinking_token_count=absent_int(AbsentReason.NOT_EXPOSED),
                    raw_text=absent_text(AbsentReason.NOT_EXPOSED),
                    raw_token_count=absent_int(AbsentReason.NOT_EXPOSED),
                    summary_text=absent_text(AbsentReason.NOT_APPLICABLE),
                    edited_text=absent_text(AbsentReason.NOT_APPLICABLE),
                    candidate_scores=[],
                ),
            )
        if mode is ReasoningMode.NATIVE_THINKING:
            provenance = ReasoningProvenance.NATIVE_THINKING
            tags = ("<thinking>", "</thinking>")
            flow_type: Literal["single_pass", "cot"] = "single_pass"
        else:
            provenance = ReasoningProvenance.PROMPTED_COT
            tags = ("<reasoning>", "</reasoning>")
            flow_type = "cot"
        thinking_value = response.thinking_text
        response_text = thinking_value if isinstance(thinking_value, str) else None
        extracted = (
            response_text
            if response_text
            else _extract_between(response.raw_text, tags[0], tags[1])
        )
        if extracted is None or not extracted.strip():
            warnings.append("no reasoning text was exposed; reasoning stays absent")
            return (
                absent_text(AbsentReason.NOT_EXPOSED),
                ReasoningTrace(
                    trace_id=trace_id,
                    run_id=context.run_id,
                    step_id=context.step_id,
                    flow_type=flow_type,
                    provenance=provenance,
                    token_budget=absent_int(AbsentReason.NOT_APPLICABLE),
                    thinking_token_count=absent_int(AbsentReason.NOT_EXPOSED),
                    raw_text=absent_text(AbsentReason.NOT_EXPOSED),
                    raw_token_count=absent_int(AbsentReason.NOT_EXPOSED),
                    summary_text=absent_text(AbsentReason.NOT_APPLICABLE),
                    edited_text=absent_text(AbsentReason.NOT_APPLICABLE),
                    candidate_scores=[],
                ),
            )
        if mode is ReasoningMode.NATIVE_THINKING and is_absent(
            response.thinking_token_count
        ):
            warnings.append("thinking text was exposed without a token count")
        return (
            extracted,
            ReasoningTrace(
                trace_id=trace_id,
                run_id=context.run_id,
                step_id=context.step_id,
                flow_type=flow_type,
                provenance=provenance,
                token_budget=absent_int(AbsentReason.NOT_APPLICABLE),
                thinking_token_count=response.thinking_token_count
                if mode is ReasoningMode.NATIVE_THINKING
                else absent_int(AbsentReason.NOT_EXPOSED),
                raw_text=extracted,
                raw_token_count=response.thinking_token_count
                if mode is ReasoningMode.NATIVE_THINKING
                else absent_int(AbsentReason.NOT_EXPOSED),
                summary_text=absent_text(AbsentReason.NOT_APPLICABLE),
                edited_text=absent_text(AbsentReason.NOT_APPLICABLE),
                candidate_scores=[],
            ),
        )


def is_hex64(value: str) -> bool:
    """True when ``value`` is a lowercase SHA-256 digest."""

    return bool(_HEX64.match(value))


__all__ = [
    "ModelOutputParser",
    "ParsedAction",
    "ParsedPrediction",
    "ProposalContext",
    "absent_float",
    "absent_int",
    "absent_text",
    "is_hex64",
]
