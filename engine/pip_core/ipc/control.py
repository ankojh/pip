"""The IPC control plane: one typed handler per frozen message type.

Everything routes through the session gate first. The plane holds no actuator: a
``prepare_dispatch`` intent is validated, registered in the ledger, and handed to a
:class:`NativeTransport`. With no native transport bound it is refused with an
explicit ``not_run`` pre-dispatch check, so a contract-only process can never
claim a desktop effect.
"""

from __future__ import annotations

import uuid
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any, Final, Protocol

from pip_core.ipc.dispatch import DispatchLedger, NativeTransport, UnboundNativeTransport
from pip_core.ipc.envelope import Envelope, MessagePriority, MessageType, make_envelope
from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.ipc.framing import MAX_FRAME_BYTES
from pip_core.ipc.messages import (
    AckPayload,
    CancelPayload,
    Capability,
    ErrorPayload,
    EventsPayload,
    EventTopic,
    HelloPayload,
    IntentStatusPayload,
    PredictPayload,
    PrepareDispatchPayload,
    QueryIntentPayload,
    ResultPayload,
    SubscribePayload,
    parse_payload,
)
from pip_core.ipc.session import DEFAULT_HEARTBEAT_MS, SessionState, monotonic_ms
from pip_core.schemas import AbsentField, AbsentReason, Event, resolved_text

SERVER_VERSION: Final = "0.1.0"
SERVER_BOOT_PREFIX: Final = "boot"
MAX_EVENT_LOG: Final = 4096


def default_capabilities() -> list[Capability]:
    """Honest startup capabilities for the M0.1 contract engine.

    Nothing here pretends a capability exists. A denied capability states exactly
    when it will arrive, so the native shell can disable the matching control with a
    real reason instead of silently ignoring it.
    """

    def absent(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentField[str]:
        return AbsentField[str](absent_reason=reason)

    return [
        Capability(
            name="ipc", version="1.0", supported=True, reason=absent()
        ),
        Capability(
            name="dispatch_ledger", version="1.0", supported=True, reason=absent()
        ),
        Capability(
            name="predict",
            version="0.0",
            supported=False,
            reason=absent(AbsentReason.UNSUPPORTED_CAPABILITY),
        ),
        Capability(
            name="hooks",
            version="0.0",
            supported=False,
            reason=absent(AbsentReason.UNSUPPORTED_CAPABILITY),
        ),
        Capability(
            name="native_actuator",
            version="0.0",
            supported=False,
            reason=absent(AbsentReason.UNSUPPORTED_CAPABILITY),
        ),
        Capability(
            name="screen_capture",
            version="0.0",
            supported=False,
            reason=absent(AbsentReason.UNSUPPORTED_CAPABILITY),
        ),
    ]


class PredictionHandler(Protocol):
    """Serve ``predict`` for one retained observation.

    The handler owns the frozen bundle and runs the pure prediction pipeline. It
    returns a typed :class:`~pip_core.ipc.messages.ResultPayload` and must never
    dispatch a desktop input: the control plane has no actuator and this protocol
    deliberately carries no such method.
    """

    def predict(self, request: PredictPayload, *, generation: int) -> ResultPayload:
        """Run one predict-only request or raise a typed ``ProtocolError``."""


def _predict_capability() -> Capability:
    return Capability(
        name="predict",
        version="1.0",
        supported=True,
        reason=AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
        ),
    )


def capabilities_with_predictor(
    capabilities: Iterable[Capability], *, predictor_bound: bool
) -> list[Capability]:
    """Advertise ``predict`` only when a predictor is actually bound.

    The default M0.1 control plane has no predictor and must keep saying so. An
    M1 process that binds one replaces that single honest refusal with the real
    supported capability; no other capability changes.
    """

    items = list(capabilities)
    if not predictor_bound:
        return items
    replaced = False
    for index, capability in enumerate(items):
        if capability.name != "predict":
            continue
        items[index] = _predict_capability()
        replaced = True
        break
    if not replaced:
        items.append(_predict_capability())
    return items


class ControlPlane:
    """Single-client control plane for one engine process."""

    def __init__(
        self,
        *,
        boot_id: str | None = None,
        clock: Callable[[], int] = monotonic_ms,
        max_frame_bytes: int = MAX_FRAME_BYTES,
        control_queue_capacity: int = 256,
        artifact_queue_capacity: int = 1024,
        capabilities: Iterable[Capability] | None = None,
        ledger: DispatchLedger | None = None,
        transport: NativeTransport | None = None,
        predictor: PredictionHandler | None = None,
        server_version: str = SERVER_VERSION,
        heartbeat_ms: int = DEFAULT_HEARTBEAT_MS,
    ) -> None:
        self._clock = clock
        self._boot_id = boot_id or f"{SERVER_BOOT_PREFIX}_{uuid.uuid4().hex[:16]}"
        self._server_version = server_version
        self._max_frame_bytes = max_frame_bytes
        self._control_queue_capacity = control_queue_capacity
        self._artifact_queue_capacity = artifact_queue_capacity
        self._heartbeat_ms = heartbeat_ms
        self._predictor = predictor
        base_capabilities = (
            list(capabilities) if capabilities is not None else default_capabilities()
        )
        self._session_capabilities = capabilities_with_predictor(
            base_capabilities, predictor_bound=predictor is not None
        )
        self.session = self._make_session()
        self.ledger = ledger or DispatchLedger(clock=clock)
        self.transport: NativeTransport = transport or UnboundNativeTransport(clock=clock)
        self._subscriptions: dict[str, set[EventTopic]] = {}
        self._events: deque[Event] = deque(maxlen=MAX_EVENT_LOG)

    def _make_session(self) -> SessionState:
        return SessionState(
            server_boot_id=self._boot_id,
            server_version=self._server_version,
            capabilities=list(self._session_capabilities),
            clock=self._clock,
            max_frame_bytes=self._max_frame_bytes,
            control_queue_capacity=self._control_queue_capacity,
            artifact_queue_capacity=self._artifact_queue_capacity,
            heartbeat_ms=self._heartbeat_ms,
        )

    def now(self) -> int:
        """Current time in the plane's monotonic timebase."""

        return self._clock()

    def reset_session(self) -> None:
        """Discard the negotiated session after a disconnect.

        The next connection must renegotiate. An old worker reusing its previous
        session id is rejected as stale instead of inheriting authority.
        """

        self.session = self._make_session()
        self._subscriptions.clear()

    @property
    def boot_id(self) -> str:
        """Identity of this engine process."""

        return self._boot_id

    @property
    def session_id(self) -> str | None:
        """Negotiated session id, or ``None`` before hello."""

        return self.session.session_id

    def handle(self, envelope: Envelope) -> list[Envelope]:
        """Handle one validated request and return the replies to send.

        Raises :class:`ProtocolError` for any rejection; see
        :meth:`handle_or_error` for the wire-facing wrapper.
        """

        if envelope.message_type is MessageType.HELLO:
            return self._handle_hello(envelope)
        if self.session.negotiation is None:
            raise ProtocolError(
                ErrorCode.SESSION_NOT_NEGOTIATED,
                "hello must be the first message on a connection",
            )
        self.session.validate(envelope)
        if envelope.message_type is MessageType.SUBSCRIBE:
            return self._handle_subscribe(envelope)
        if envelope.message_type is MessageType.QUERY_INTENT:
            return self._handle_query_intent(envelope)
        if envelope.message_type is MessageType.PREPARE_DISPATCH:
            return self._handle_prepare_dispatch(envelope)
        if envelope.message_type is MessageType.CANCEL:
            return self._handle_cancel(envelope)
        if envelope.message_type is MessageType.PREDICT:
            return self._handle_predict(envelope)
        raise ProtocolError(
            ErrorCode.UNKNOWN_MESSAGE_TYPE,
            f"message_type {envelope.message_type.value!r} is not a client request",
        )

    def handle_or_error(self, envelope: Envelope) -> list[Envelope]:
        """Handle a request, converting a typed rejection into an ``error`` reply."""

        try:
            return self.handle(envelope)
        except ProtocolError as exc:
            return [self.error_envelope(envelope, exc)]

    def error_envelope(self, request: Envelope, error: ProtocolError) -> Envelope:
        """Build the ``error`` reply for a rejected request."""

        payload = ErrorPayload(
            code=error.code,
            message=error.message,
            retryable=error.retryable,
            detail=AbsentField[str](absent_reason=AbsentReason.NOT_EXPOSED)
            if error.detail is None
            else error.detail,
        )
        return self._respond(
            request,
            MessageType.ERROR,
            payload.model_dump(mode="json"),
            priority=MessagePriority.HIGH,
        )

    def record_event(self, event: Event) -> None:
        """Append an event to the bounded in-process log."""

        self._events.append(event)

    def events_since(self, from_seq: int, topics: set[EventTopic] | None = None) -> list[Event]:
        """Events at or after ``from_seq`` (optionally filtered by topic)."""

        if topics is None:
            topics = set(EventTopic)
        selected: list[Event] = []
        for event in self._events:
            if event.seq < from_seq:
                continue
            if EventTopic.RUN_EVENTS in topics:
                selected.append(event)
        return selected

    def _handle_hello(self, envelope: Envelope) -> list[Envelope]:
        payload = parse_payload(envelope)
        assert isinstance(payload, HelloPayload)
        capabilities = self.session.negotiate(envelope, payload)
        return [
            self._respond(
                envelope,
                MessageType.CAPABILITIES,
                capabilities.model_dump(mode="json"),
                priority=MessagePriority.CONTROL,
            )
        ]

    def _handle_subscribe(self, envelope: Envelope) -> list[Envelope]:
        payload = parse_payload(envelope)
        assert isinstance(payload, SubscribePayload)
        session_id = self.session.session_id
        assert session_id is not None
        self._subscriptions[session_id] = set(payload.topics)
        events = self.events_since(payload.from_seq, self._subscriptions[session_id])
        return [
            self._respond(
                envelope,
                MessageType.EVENTS,
                EventsPayload(events=events).model_dump(mode="json"),
            )
        ]

    def _handle_query_intent(self, envelope: Envelope) -> list[Envelope]:
        payload = parse_payload(envelope)
        assert isinstance(payload, QueryIntentPayload)
        status = self.ledger.status(payload.dispatch_id)
        if status is None:
            raise ProtocolError(
                ErrorCode.UNKNOWN_DISPATCH_ID,
                f"dispatch_id {payload.dispatch_id!r} is not recorded",
            )
        return [
            self._respond(
                envelope,
                MessageType.INTENT_STATUS,
                status.model_dump(mode="json"),
                priority=MessagePriority.HIGH,
            )
        ]

    def _handle_prepare_dispatch(self, envelope: Envelope) -> list[Envelope]:
        payload = parse_payload(envelope)
        assert isinstance(payload, PrepareDispatchPayload)
        intent = payload.intent
        self.ledger.prepare(intent)
        ack = self.transport.post(intent)
        self.ledger.acknowledge(ack)
        return [
            self._respond(
                envelope,
                MessageType.ACK,
                AckPayload(ack=ack).model_dump(mode="json"),
                priority=MessagePriority.CONTROL,
            )
        ]

    def _handle_cancel(self, envelope: Envelope) -> list[Envelope]:
        payload = parse_payload(envelope)
        assert isinstance(payload, CancelPayload)
        ack = self.ledger.cancel(payload.dispatch_id, reason=payload.reason)
        return [
            self._respond(
                envelope,
                MessageType.ACK,
                AckPayload(ack=ack).model_dump(mode="json"),
                priority=MessagePriority.CONTROL,
            )
        ]

    def _handle_predict(self, envelope: Envelope) -> list[Envelope]:
        payload = parse_payload(envelope)
        assert isinstance(payload, PredictPayload)
        if self._predictor is None:
            # No predictor is registered. Returning an error is the honest answer;
            # a process with no local model must never fabricate a proposal.
            raise ProtocolError(
                ErrorCode.UNSUPPORTED_CAPABILITY,
                "no predictor is registered in this engine process "
                "(predict lands in M0.3)",
                retryable=False,
            )
        try:
            result = self._predictor.predict(
                payload, generation=envelope.generation
            )
        except ProtocolError:
            raise
        except Exception as exc:  # a predictor must never crash the control plane
            raise ProtocolError(
                ErrorCode.INTERNAL_ERROR,
                "prediction failed inside the engine process",
                retryable=False,
                detail=f"{type(exc).__name__}: {exc}"[:2_000],
            ) from exc
        if result.prediction_id != payload.prediction_id:
            raise ProtocolError(
                ErrorCode.INVALID_ENVELOPE,
                "predictor returned a result for a different prediction_id",
            )
        return [
            self._respond(
                envelope,
                MessageType.RESULT,
                result.model_dump(mode="json"),
            )
        ]

    def _respond(
        self,
        request: Envelope,
        message_type: MessageType,
        payload: dict[str, Any],
        *,
        priority: MessagePriority = MessagePriority.NORMAL,
    ) -> Envelope:
        # A reply before ``hello`` (typically a typed rejection) honestly carries no
        # session id; the client accepts it as an absent field instead of a guess.
        session_id = self.session.session_id
        run_id = resolved_text(request.run_id)
        step_id = resolved_text(request.step_id)
        dispatch_id = resolved_text(request.dispatch_id)
        return make_envelope(
            message_type,
            request_id=request.request_id,
            boot_id=self._boot_id,
            seq=self.session.next_outbound_seq(),
            generation=request.generation,
            sent_at_monotonic_ms=self._clock(),
            session_id=session_id,
            run_id=run_id,
            step_id=step_id,
            dispatch_id=dispatch_id,
            priority=priority,
            payload=payload,
        )


def intent_status_for(plane: ControlPlane, dispatch_id: str) -> IntentStatusPayload | None:
    """Convenience for diagnostics: current status of one dispatch."""

    return plane.ledger.status(dispatch_id)


__all__ = [
    "MAX_EVENT_LOG",
    "ControlPlane",
    "PredictionHandler",
    "capabilities_with_predictor",
    "default_capabilities",
    "intent_status_for",
]
