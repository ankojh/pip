"""The frozen Schema v1 IPC envelope and message catalogue.

The envelope is deliberately narrow: identity (boot/session/run/step/generation),
ordering (``seq``), time (monotonic send time plus an optional deadline) and a
typed payload. Unknown schema versions, unknown message types and invalid enum
values fail closed before any handler runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Final, Literal

from pydantic import Field, ValidationError, model_validator

from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.schemas import (
    AbsentInt,
    AbsentString,
    JsonValue,
    StrictModel,
    resolved_int,
)
from pip_core.schemas.jsonio import validate_json

MESSAGE_SCHEMA_VERSION: Final = "1.0"


class MessageType(StrEnum):
    """Frozen message catalogue: request/response plus push channels."""

    HELLO = "hello"
    CAPABILITIES = "capabilities"
    PREDICT = "predict"
    RESULT = "result"
    ERROR = "error"
    SUBSCRIBE = "subscribe"
    EVENTS = "events"
    PREPARE_DISPATCH = "prepare_dispatch"
    ACK = "ack"
    QUERY_INTENT = "query_intent"
    INTENT_STATUS = "intent_status"
    CANCEL = "cancel"


REQUEST_MESSAGE_TYPES = frozenset(
    {
        MessageType.HELLO,
        MessageType.PREDICT,
        MessageType.SUBSCRIBE,
        MessageType.PREPARE_DISPATCH,
        MessageType.QUERY_INTENT,
        MessageType.CANCEL,
    }
)
"""Client→engine messages. Everything else is engine→client."""

SERVER_MESSAGE_TYPES = frozenset(
    {
        MessageType.CAPABILITIES,
        MessageType.RESULT,
        MessageType.ERROR,
        MessageType.EVENTS,
        MessageType.ACK,
        MessageType.INTENT_STATUS,
    }
)


class MessagePriority(StrEnum):
    """Explicit priority, so control traffic always outranks artifact traffic."""

    CONTROL = "control"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"

    @property
    def rank(self) -> int:
        """Higher rank is dequeued first."""

        return _PRIORITY_RANK[self]


_PRIORITY_RANK: dict[MessagePriority, int] = {
    MessagePriority.CONTROL: 3,
    MessagePriority.HIGH: 2,
    MessagePriority.NORMAL: 1,
    MessagePriority.LOW: 0,
}


class Envelope(StrictModel):
    """Every IPC message shares this envelope, in both directions."""

    schema_version: Literal["1.0"] = MESSAGE_SCHEMA_VERSION
    message_type: MessageType
    request_id: str = Field(min_length=1, max_length=64)
    boot_id: str = Field(min_length=1, max_length=64)
    session_id: AbsentString
    run_id: AbsentString
    step_id: AbsentString
    generation: int = Field(ge=0)
    dispatch_id: AbsentString
    seq: int = Field(ge=0)
    sent_at_monotonic_ms: int = Field(ge=0)
    deadline_ms: AbsentInt
    priority: MessagePriority = MessagePriority.NORMAL
    payload: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _deadline_is_in_the_future(self) -> Envelope:
        deadline = resolved_int(self.deadline_ms)
        if deadline is not None and deadline <= self.sent_at_monotonic_ms:
            raise ValueError("deadline_ms must be later than sent_at_monotonic_ms")
        return self


def parse_envelope(raw: Mapping[str, Any]) -> Envelope:
    """Validate a decoded frame as an envelope, mapping failures to typed errors."""

    if not isinstance(raw, Mapping):
        raise ProtocolError(
            ErrorCode.INVALID_ENVELOPE, "a frame must be a JSON object"
        )
    version = raw.get("schema_version")
    if version != MESSAGE_SCHEMA_VERSION:
        raise ProtocolError(
            ErrorCode.SCHEMA_VERSION_UNSUPPORTED,
            f"unsupported schema_version {version!r}; this build speaks "
            f"{MESSAGE_SCHEMA_VERSION!r}",
        )
    message_type = raw.get("message_type")
    if not isinstance(message_type, str) or message_type not in {
        member.value for member in MessageType
    }:
        raise ProtocolError(
            ErrorCode.UNKNOWN_MESSAGE_TYPE,
            f"unknown message_type {message_type!r}",
        )
    try:
        return validate_json(Envelope, raw)
    except ValidationError as exc:
        raise ProtocolError(
            ErrorCode.INVALID_ENVELOPE,
            "envelope failed strict validation",
            detail=_summarize_validation_error(exc),
        ) from exc


def envelope_to_wire(envelope: Envelope) -> dict[str, Any]:
    """Serialize an envelope for the wire, keeping explicit absence markers."""

    return envelope.model_dump(mode="json")


def make_envelope(
    message_type: MessageType,
    *,
    request_id: str,
    boot_id: str,
    seq: int,
    generation: int,
    sent_at_monotonic_ms: int,
    session_id: str | None = None,
    run_id: str | None = None,
    step_id: str | None = None,
    dispatch_id: str | None = None,
    deadline_ms: int | None = None,
    priority: MessagePriority = MessagePriority.NORMAL,
    payload: Mapping[str, Any] | None = None,
) -> Envelope:
    """Build an envelope, using explicit ``not_applicable`` absence for unknowns."""

    from pip_core.schemas import AbsentField, AbsentReason

    absent = AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE)
    absent_int = AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE)
    return Envelope(
        message_type=message_type,
        request_id=request_id,
        boot_id=boot_id,
        session_id=absent if session_id is None else session_id,
        run_id=absent if run_id is None else run_id,
        step_id=absent if step_id is None else step_id,
        generation=generation,
        dispatch_id=absent if dispatch_id is None else dispatch_id,
        seq=seq,
        sent_at_monotonic_ms=sent_at_monotonic_ms,
        deadline_ms=absent_int if deadline_ms is None else deadline_ms,
        priority=priority,
        payload=dict(payload or {}),
    )


def _summarize_validation_error(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors()[:4]:
        location = ".".join(str(item) for item in error["loc"]) or "<root>"
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)


__all__ = [
    "MESSAGE_SCHEMA_VERSION",
    "REQUEST_MESSAGE_TYPES",
    "SERVER_MESSAGE_TYPES",
    "Envelope",
    "MessagePriority",
    "MessageType",
    "envelope_to_wire",
    "make_envelope",
    "parse_envelope",
]
