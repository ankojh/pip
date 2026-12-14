"""Typed payloads for every frozen IPC message.

The envelope carries routing and ordering; the payloads below carry meaning. Each
payload is a strict Schema v1 model, so a malformed ``prepare_dispatch`` cannot
reach an actuator even if the envelope itself is well formed.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, ValidationError, model_validator

from pip_core.ipc.envelope import Envelope, MessageType
from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.schemas import (
    SCHEMA_VERSION,
    AbsentField,
    AbsentInt,
    AbsentReason,
    AbsentString,
    DispatchAck,
    DispatchIntent,
    DispatchStatus,
    Event,
    Outcome,
    Proposal,
    ReasoningTrace,
    StrictModel,
    is_absent,
)
from pip_core.schemas.jsonio import validate_json


class EventTopic(StrEnum):
    """Subscription topics for the ``events`` push channel."""

    RUN_EVENTS = "run_events"
    DISPATCH_EVENTS = "dispatch_events"
    HOOK_EVENTS = "hook_events"
    CONFIG_EVENTS = "config_events"
    ARTIFACT_EVENTS = "artifact_events"


class Capability(StrictModel):
    """One advertised capability. Unsupported capabilities must state a reason."""

    name: str = Field(min_length=1, max_length=64)
    version: str = Field(min_length=1, max_length=32)
    supported: bool
    reason: AbsentString

    @model_validator(mode="after")
    def _reason_matches_support(self) -> Capability:
        if self.supported and not is_absent(self.reason):
            raise ValueError("a supported capability cannot carry a disabled reason")
        if not self.supported and not is_absent(self.reason):
            raise ValueError(
                "an unsupported capability must carry an explicit absent reason"
            )
        return self


class HelloPayload(StrictModel):
    """Client opening handshake, including its monotonic clock reading."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    client_boot_id: str = Field(min_length=1, max_length=64)
    client_version: str = Field(min_length=1, max_length=32)
    client_monotonic_ms: int = Field(ge=0)
    supported_schema_versions: list[Literal["1.0"]] = Field(min_length=1, max_length=4)
    max_frame_bytes: int = Field(ge=1024, le=64 * 1024 * 1024)
    accepts_artifacts: bool
    heartbeat_ms: AbsentInt


class CapabilitiesPayload(StrictModel):
    """Server handshake reply: identity, timebase offset and the capability list."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    server_boot_id: str = Field(min_length=1, max_length=64)
    server_version: str = Field(min_length=1, max_length=32)
    server_monotonic_ms: int = Field(ge=0)
    session_id: str = Field(min_length=1, max_length=64)
    timebase_offset_ms: int
    negotiated_schema_version: Literal["1.0"]
    max_frame_bytes: int = Field(ge=1024, le=64 * 1024 * 1024)
    control_queue_capacity: int = Field(ge=1, le=100_000)
    artifact_queue_capacity: int = Field(ge=1, le=100_000)
    heartbeat_ms: int = Field(ge=100, le=120_000)
    capabilities: list[Capability] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def _capability_names_unique(self) -> CapabilitiesPayload:
        names = [capability.name for capability in self.capabilities]
        if len(names) != len(set(names)):
            raise ValueError("duplicate capability name in capabilities payload")
        return self


class PredictPayload(StrictModel):
    """A predict request over frozen inputs. It can never carry an actuator handle."""

    prediction_id: str = Field(min_length=1, max_length=64)
    observation_id: str = Field(min_length=1, max_length=64)
    observation_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    context_digest: AbsentString
    config_snapshot_id: AbsentString
    model_id: AbsentString
    mode: Literal["predict", "step"]


class StepTimings(StrictModel):
    """Per-stage timings in milliseconds, kept separate so bottlenecks are visible."""

    capture_ms: AbsentInt
    preprocess_ms: AbsentInt
    prefill_ms: AbsentInt
    decode_ms: AbsentInt
    policy_ms: AbsentInt
    total_ms: int = Field(ge=0)


class ResultPayload(StrictModel):
    """A prediction result: proposal plus the reasoning trace that produced it."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    prediction_id: str = Field(min_length=1, max_length=64)
    proposal: Proposal
    reasoning_trace: ReasoningTrace
    timings: StepTimings
    parse_ok: bool


class ErrorPayload(StrictModel):
    """A typed failure reply."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    code: ErrorCode
    message: str = Field(min_length=1, max_length=2000)
    retryable: bool
    detail: AbsentString


class SubscribePayload(StrictModel):
    """Subscribe to event topics from a sequence number onward."""

    topics: list[EventTopic] = Field(min_length=1, max_length=8)
    from_seq: int = Field(ge=0)

    @model_validator(mode="after")
    def _topics_unique(self) -> SubscribePayload:
        if len(set(self.topics)) != len(self.topics):
            raise ValueError("subscribe topics must be unique")
        return self


class EventsPayload(StrictModel):
    """An ordered batch of events for one run."""

    events: list[Event] = Field(max_length=10_000)


class PrepareDispatchPayload(StrictModel):
    """A fully bound dispatch intent; the native shell performs the last check."""

    intent: DispatchIntent


class AckPayload(StrictModel):
    """Native acknowledgement, or a documented refusal, for one dispatch."""

    ack: DispatchAck


class QueryIntentPayload(StrictModel):
    """Ask for the recorded state of one dispatch ID."""

    dispatch_id: str = Field(min_length=1, max_length=64)


class IntentStatusPayload(StrictModel):
    """Recorded dispatch state. A missing acknowledgement is never success."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    dispatch_id: str = Field(min_length=1, max_length=64)
    status: DispatchStatus
    unresolved: bool
    ack_present: bool
    ack_missing_reason: AbsentReason | None = None
    outcome: Outcome | None = None

    @model_validator(mode="after")
    def _status_matches_evidence(self) -> IntentStatusPayload:
        if self.status is DispatchStatus.UNRESOLVED and not self.unresolved:
            raise ValueError("an unresolved dispatch must set unresolved=True")
        if self.status is not DispatchStatus.UNRESOLVED and self.unresolved:
            raise ValueError("only the unresolved status may set unresolved=True")
        if self.status in {DispatchStatus.POSTED, DispatchStatus.VERIFIED} and not self.ack_present:
            raise ValueError(
                f"a {self.status.value} dispatch must have a native acknowledgement"
            )
        if self.ack_present and self.ack_missing_reason is not None:
            raise ValueError("a present acknowledgement cannot carry a missing reason")
        if not self.ack_present and self.ack_missing_reason is None:
            raise ValueError("a missing acknowledgement requires an explicit reason")
        if self.status is DispatchStatus.VERIFIED and self.outcome is None:
            raise ValueError("a verified dispatch requires an outcome")
        if self.outcome is not None and self.outcome.dispatch_id != self.dispatch_id:
            raise ValueError("outcome dispatch_id must match the queried dispatch")
        return self


class CancelPayload(StrictModel):
    """Cancel one dispatch. Posted effects are audited, never retracted."""

    dispatch_id: str = Field(min_length=1, max_length=64)
    generation: int = Field(ge=0)
    reason: str = Field(min_length=1, max_length=400)


PAYLOAD_MODELS: dict[MessageType, type[StrictModel]] = {
    MessageType.HELLO: HelloPayload,
    MessageType.CAPABILITIES: CapabilitiesPayload,
    MessageType.PREDICT: PredictPayload,
    MessageType.RESULT: ResultPayload,
    MessageType.ERROR: ErrorPayload,
    MessageType.SUBSCRIBE: SubscribePayload,
    MessageType.EVENTS: EventsPayload,
    MessageType.PREPARE_DISPATCH: PrepareDispatchPayload,
    MessageType.ACK: AckPayload,
    MessageType.QUERY_INTENT: QueryIntentPayload,
    MessageType.INTENT_STATUS: IntentStatusPayload,
    MessageType.CANCEL: CancelPayload,
}


def parse_payload(envelope: Envelope) -> StrictModel:
    """Validate ``envelope.payload`` as the model for its message type."""

    model = PAYLOAD_MODELS[envelope.message_type]
    try:
        return validate_json(model, envelope.payload)
    except ValidationError as exc:
        raise ProtocolError(
            ErrorCode.MALFORMED_PAYLOAD,
            f"{envelope.message_type.value} payload failed strict validation",
            detail="; ".join(
                f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['msg']}"
                for error in exc.errors()[:4]
            ),
        ) from exc


def payload_to_wire(payload: StrictModel) -> dict[str, Any]:
    """Serialize a payload model for the wire."""

    dumped: dict[str, Any] = payload.model_dump(mode="json")
    return dumped


def absent_string(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentField[str]:
    """Convenience constructor for an absent string."""

    return AbsentField[str](absent_reason=reason)


__all__ = [
    "PAYLOAD_MODELS",
    "AckPayload",
    "CancelPayload",
    "CapabilitiesPayload",
    "Capability",
    "ErrorPayload",
    "EventTopic",
    "EventsPayload",
    "HelloPayload",
    "IntentStatusPayload",
    "PredictPayload",
    "PrepareDispatchPayload",
    "QueryIntentPayload",
    "ResultPayload",
    "StepTimings",
    "SubscribePayload",
    "absent_string",
    "parse_payload",
    "payload_to_wire",
]
