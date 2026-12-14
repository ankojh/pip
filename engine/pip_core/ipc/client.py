"""Client for the private engine socket.

The client owns the request side of the session: it sends ``hello`` first, adopts
the negotiated session id and timebase, allocates strictly increasing sequence
numbers, and validates every server reply (boot id, session id, monotonic seq).
A reply that does not belong to the current session is rejected rather than
delivered as if it did.
"""

from __future__ import annotations

import contextlib
import os
import socket
import uuid
from collections.abc import Callable
from typing import Any

from pip_core.ipc.envelope import (
    Envelope,
    MessagePriority,
    MessageType,
    envelope_to_wire,
    make_envelope,
    parse_envelope,
)
from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.ipc.framing import (
    MAX_FRAME_BYTES,
    FrameTooLargeError,
    encode_frame,
    read_frame,
)
from pip_core.ipc.messages import (
    AckPayload,
    CancelPayload,
    CapabilitiesPayload,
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
from pip_core.ipc.session import monotonic_ms
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    DispatchAck,
    DispatchIntent,
    Event,
    resolved_text,
)

DEFAULT_CLIENT_TIMEOUT_S = 5.0


class IpcClient:
    """Blocking request/response client for one engine process."""

    def __init__(
        self,
        socket_path: str | os.PathLike[str],
        *,
        client_boot_id: str | None = None,
        client_version: str = "0.1.0",
        max_frame_bytes: int = MAX_FRAME_BYTES,
        timeout_s: float = DEFAULT_CLIENT_TIMEOUT_S,
        clock: Callable[[], int] = monotonic_ms,
    ) -> None:
        self._path = str(socket_path)
        self._boot_id = client_boot_id or f"client_{uuid.uuid4().hex[:16]}"
        self._client_version = client_version
        self._max_frame_bytes = max_frame_bytes
        self._timeout_s = timeout_s
        self._clock = clock
        self._socket: socket.socket | None = None
        self._seq = 0
        self._request_counter = 0
        self._session_id: str | None = None
        self._server_boot_id: str | None = None
        self._last_server_seq = -1
        self._generation = 0
        self._run_id: str | None = None
        self._capabilities: CapabilitiesPayload | None = None
        self._pending_events: list[Event] = []

    @property
    def boot_id(self) -> str:
        """This client's own boot identity."""

        return self._boot_id

    @property
    def capabilities(self) -> CapabilitiesPayload | None:
        """Negotiated capabilities, or ``None`` before :meth:`hello`."""

        return self._capabilities

    @property
    def session_id(self) -> str | None:
        """Negotiated session id, or ``None``."""

        return self._session_id

    @property
    def pending_events(self) -> list[Event]:
        """Events pushed by the engine that no request consumed."""

        return list(self._pending_events)

    @property
    def timebase_offset_ms(self) -> int | None:
        """Server-minus-client monotonic offset agreed at handshake."""

        if self._capabilities is None:
            return None
        return self._capabilities.timebase_offset_ms

    def connect(self) -> None:
        """Connect to the engine socket."""

        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.settimeout(self._timeout_s)
        connection.connect(self._path)
        self._socket = connection

    def close(self) -> None:
        """Close the connection if open."""

        connection = self._socket
        self._socket = None
        if connection is not None:
            with contextlib.suppress(OSError):
                connection.close()

    def __enter__(self) -> IpcClient:
        self.connect()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def hello(self) -> CapabilitiesPayload:
        """Perform the opening handshake and adopt the negotiated session."""

        hello = HelloPayload(
            client_boot_id=self._boot_id,
            client_version=self._client_version,
            client_monotonic_ms=self._clock(),
            supported_schema_versions=["1.0"],
            max_frame_bytes=self._max_frame_bytes,
            accepts_artifacts=True,
            heartbeat_ms=AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE),
        )
        response = self._request(
            MessageType.HELLO,
            hello.model_dump(mode="json"),
            expect=MessageType.CAPABILITIES,
        )
        payload = parse_payload(response)
        assert isinstance(payload, CapabilitiesPayload)
        self._capabilities = payload
        self._session_id = payload.session_id
        self._server_boot_id = payload.server_boot_id
        self._max_frame_bytes = payload.max_frame_bytes
        return payload

    def subscribe(self, topics: list[EventTopic], *, from_seq: int = 0) -> None:
        """Subscribe to event topics; the first batch is returned separately."""

        self._request(
            MessageType.SUBSCRIBE,
            SubscribePayload(topics=topics, from_seq=from_seq).model_dump(mode="json"),
            expect=MessageType.EVENTS,
        )

    def predict(self, payload: PredictPayload) -> ResultPayload:
        """Request one predict-only result for a retained observation."""

        response = self._request(
            MessageType.PREDICT,
            payload.model_dump(mode="json"),
            expect=MessageType.RESULT,
        )
        result = parse_payload(response)
        assert isinstance(result, ResultPayload)
        return result

    def prepare_dispatch(self, intent: DispatchIntent) -> DispatchAck:
        """Ask the native side to post one intent; returns its typed ack."""

        self._generation = max(self._generation, intent.generation)
        response = self._request(
            MessageType.PREPARE_DISPATCH,
            PrepareDispatchPayload(intent=intent).model_dump(mode="json"),
            expect=MessageType.ACK,
            dispatch_id=intent.dispatch_id,
            priority=MessagePriority.CONTROL,
        )
        payload = parse_payload(response)
        assert isinstance(payload, AckPayload)
        return payload.ack

    def query_intent(self, dispatch_id: str) -> IntentStatusPayload:
        """Read the recorded state of one dispatch."""

        response = self._request(
            MessageType.QUERY_INTENT,
            QueryIntentPayload(dispatch_id=dispatch_id).model_dump(mode="json"),
            expect=MessageType.INTENT_STATUS,
            dispatch_id=dispatch_id,
        )
        payload = parse_payload(response)
        assert isinstance(payload, IntentStatusPayload)
        return payload

    def cancel(self, dispatch_id: str, *, reason: str = "user cancel") -> DispatchAck:
        """Cancel one dispatch."""

        response = self._request(
            MessageType.CANCEL,
            CancelPayload(
                dispatch_id=dispatch_id,
                generation=self._generation,
                reason=reason,
            ).model_dump(mode="json"),
            expect=MessageType.ACK,
            dispatch_id=dispatch_id,
            priority=MessagePriority.CONTROL,
        )
        payload = parse_payload(response)
        assert isinstance(payload, AckPayload)
        return payload.ack

    def _request(
        self,
        message_type: MessageType,
        payload: dict[str, Any],
        *,
        expect: MessageType,
        dispatch_id: str | None = None,
        priority: MessagePriority = MessagePriority.NORMAL,
        deadline_ms: int | None = None,
        request_id: str | None = None,
    ) -> Envelope:
        envelope = self._build_request(
            message_type,
            payload,
            dispatch_id=dispatch_id,
            priority=priority,
            deadline_ms=deadline_ms,
            request_id=request_id,
        )
        self._send(envelope)
        response = self._read_reply(envelope.request_id)
        if response.message_type is MessageType.ERROR:
            error = parse_payload(response)
            assert isinstance(error, ErrorPayload)
            raise ProtocolError(
                error.code,
                error.message,
                retryable=error.retryable,
                detail=resolved_text(error.detail),
            )
        if response.message_type is not expect:
            raise ProtocolError(
                ErrorCode.INVALID_ENVELOPE,
                f"expected {expect.value!r} but received {response.message_type.value!r}",
            )
        return response

    def _build_request(
        self,
        message_type: MessageType,
        payload: dict[str, Any],
        *,
        dispatch_id: str | None,
        priority: MessagePriority,
        deadline_ms: int | None,
        request_id: str | None,
    ) -> Envelope:
        self._request_counter += 1
        request_id = request_id or f"req_{self._request_counter:06d}_{uuid.uuid4().hex[:8]}"
        now = self._clock()
        envelope = make_envelope(
            message_type,
            request_id=request_id,
            boot_id=self._boot_id,
            seq=self._next_seq(),
            generation=self._generation,
            sent_at_monotonic_ms=now,
            session_id=self._session_id,
            run_id=self._run_id,
            dispatch_id=dispatch_id,
            deadline_ms=deadline_ms,
            priority=priority,
            payload=payload,
        )
        return envelope

    def _next_seq(self) -> int:
        seq = self._seq
        self._seq += 1
        return seq

    def _send(self, envelope: Envelope) -> None:
        connection = self._socket
        if connection is None:
            raise ProtocolError(
                ErrorCode.SESSION_NOT_NEGOTIATED, "client is not connected"
            )
        try:
            connection.sendall(
                encode_frame(envelope_to_wire(envelope), max_frame_bytes=self._max_frame_bytes)
            )
        except FrameTooLargeError as exc:
            raise ProtocolError(ErrorCode.FRAME_TOO_LARGE, str(exc)) from exc

    def _read_reply(self, request_id: str) -> Envelope:
        connection = self._socket
        if connection is None:
            raise ProtocolError(
                ErrorCode.SESSION_NOT_NEGOTIATED, "client is not connected"
            )
        while True:
            try:
                raw = read_frame(connection, max_frame_bytes=self._max_frame_bytes)
            except TimeoutError as exc:
                raise ProtocolError(
                    ErrorCode.DEADLINE_EXCEEDED,
                    f"timed out waiting for a reply to {request_id!r}",
                    retryable=True,
                ) from exc
            except FrameTooLargeError as exc:
                raise ProtocolError(ErrorCode.FRAME_TOO_LARGE, str(exc)) from exc
            response = parse_envelope(raw)
            self._validate_server_reply(response)
            if response.message_type is MessageType.EVENTS:
                pushed = parse_payload(response)
                assert isinstance(pushed, EventsPayload)
                self._pending_events.extend(pushed.events)
                continue
            if response.request_id == request_id:
                return response

    def _validate_server_reply(self, response: Envelope) -> None:
        if self._server_boot_id is not None and response.boot_id != self._server_boot_id:
            raise ProtocolError(
                ErrorCode.STALE_BOOT_ID,
                "reply came from an engine process this session did not negotiate",
            )
        if self._session_id is not None:
            session_id = resolved_text(response.session_id)
            if session_id != self._session_id:
                raise ProtocolError(
                    ErrorCode.STALE_SESSION_ID,
                    "reply session_id does not match the negotiated session",
                )
        if response.seq <= self._last_server_seq:
            raise ProtocolError(
                ErrorCode.NON_MONOTONIC_SEQ,
                f"server seq {response.seq} is not greater than {self._last_server_seq}",
            )
        self._last_server_seq = response.seq


__all__ = ["DEFAULT_CLIENT_TIMEOUT_S", "IpcClient"]
