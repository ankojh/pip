"""Live Unix-domain-socket round trips for the private IPC layer.

Every socket lives in a private 0o700 ``private_socket_dir`` directory. The tests
drive the real
:class:`IpcServer` and :class:`IpcClient`; nothing here captures a screen or posts a
desktop effect, and the bound native transport refuses every intent.
"""

from __future__ import annotations

import socket
import struct
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from pip_core.ipc.client import IpcClient
from pip_core.ipc.control import ControlPlane
from pip_core.ipc.envelope import (
    Envelope,
    MessageType,
    envelope_to_wire,
    make_envelope,
    parse_envelope,
)
from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.ipc.framing import MAX_FRAME_BYTES, encode_frame, read_frame
from pip_core.ipc.messages import (
    CapabilitiesPayload,
    ErrorPayload,
    EventsPayload,
    HelloPayload,
    IntentStatusPayload,
    PrepareDispatchPayload,
    QueryIntentPayload,
    parse_payload,
)
from pip_core.ipc.paths import private_socket_dir
from pip_core.ipc.samples import sample_dispatch_intent
from pip_core.ipc.server import IpcServer
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    DispatchStatus,
    Event,
    EventType,
)

SERVER_BOOT = "boot_server_socket_fixture"
CLIENT_BOOT = "client_boot_socket_fixture"
WAIT_S = 3.0


@pytest.fixture()
def server() -> Iterator[IpcServer]:
    plane = ControlPlane(boot_id=SERVER_BOOT)
    # The engine's own private 0o700 temp directory keeps the endpoint owner-only
    # and, unlike pytest's nested ``tmp_path``, stays inside the 104-byte AF_UNIX
    # ``sun_path`` limit that macOS enforces.
    with private_socket_dir() as directory:
        instance = IpcServer(directory / "engine.sock", plane=plane)
        instance.start()
        try:
            yield instance
        finally:
            instance.stop()


def hello_payload(
    client_boot_id: str,
    *,
    max_frame_bytes: int = MAX_FRAME_BYTES,
    client_monotonic_ms: int = 0,
) -> HelloPayload:
    return HelloPayload(
        client_boot_id=client_boot_id,
        client_version="0.1.0",
        client_monotonic_ms=client_monotonic_ms,
        supported_schema_versions=["1.0"],
        max_frame_bytes=max_frame_bytes,
        accepts_artifacts=True,
        heartbeat_ms=AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE),
    )


def hello_envelope(
    client_boot_id: str,
    *,
    max_frame_bytes: int = MAX_FRAME_BYTES,
    request_id: str = "req_socket_hello",
) -> Envelope:
    return make_envelope(
        MessageType.HELLO,
        request_id=request_id,
        boot_id=client_boot_id,
        seq=0,
        generation=0,
        sent_at_monotonic_ms=0,
        payload=hello_payload(
            client_boot_id, max_frame_bytes=max_frame_bytes
        ).model_dump(mode="json"),
    )


def request_envelope(
    message_type: MessageType,
    *,
    client_boot_id: str,
    session_id: str | None,
    seq: int,
    request_id: str,
    payload: dict[str, object] | None = None,
) -> Envelope:
    return make_envelope(
        message_type,
        request_id=request_id,
        boot_id=client_boot_id,
        seq=seq,
        generation=0,
        sent_at_monotonic_ms=1,
        session_id=session_id,
        payload=payload,
    )


def send_envelope(sock: socket.socket, envelope: Envelope, *, cap: int = MAX_FRAME_BYTES) -> None:
    sock.sendall(encode_frame(envelope_to_wire(envelope), max_frame_bytes=cap))


def read_envelope(sock: socket.socket, *, cap: int = MAX_FRAME_BYTES) -> Envelope:
    return parse_envelope(read_frame(sock, max_frame_bytes=cap))


def handshake(sock: socket.socket) -> CapabilitiesPayload:
    """Send a hello over a raw socket and return the typed capabilities reply."""

    send_envelope(sock, hello_envelope(CLIENT_BOOT))
    reply = read_envelope(sock)
    assert reply.message_type is MessageType.CAPABILITIES
    capabilities = parse_payload(reply)
    assert isinstance(capabilities, CapabilitiesPayload)
    return capabilities


@contextmanager
def raw_connection(path: Path | str) -> Iterator[socket.socket]:
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(5.0)
    connection.connect(str(path))
    try:
        yield connection
    finally:
        connection.close()


def wait_until_disconnected(server: IpcServer) -> None:
    """Poll until the server's session is reset after the prior client closed."""

    deadline = time.monotonic() + WAIT_S
    while server.plane.session_id is not None:
        if time.monotonic() > deadline:
            raise AssertionError("server did not reset the session after disconnect")
        time.sleep(0.01)


def test_live_socket_round_trip_records_and_refuses_one_intent(server: IpcServer) -> None:
    with IpcClient(server.socket_path, client_boot_id=CLIENT_BOOT) as client:
        capabilities = client.hello()
        assert capabilities.server_boot_id == SERVER_BOOT
        assert capabilities.session_id.startswith("ses_")
        assert client.session_id == capabilities.session_id

        intent = sample_dispatch_intent(session_id=capabilities.session_id)
        ack = client.prepare_dispatch(intent)
        assert ack.dispatch_id == intent.dispatch_id
        assert ack.status is DispatchStatus.REJECTED
        assert ack.pre_dispatch_check == "not_run"

        status = client.query_intent(intent.dispatch_id)
        assert isinstance(status, IntentStatusPayload)
        assert status.status is DispatchStatus.REJECTED
        assert status.ack_present is True
        assert status.unresolved is False

        cancelled = client.cancel(intent.dispatch_id, reason="socket fixture")
        assert cancelled.status is DispatchStatus.CANCELED


def test_unknown_dispatch_over_the_wire_is_a_typed_error(server: IpcServer) -> None:
    with IpcClient(server.socket_path, client_boot_id=CLIENT_BOOT) as client:
        client.hello()
        with pytest.raises(ProtocolError) as raised:
            client.query_intent("dsp_socket_unknown")
        assert raised.value.code is ErrorCode.UNKNOWN_DISPATCH_ID


def test_socket_file_is_owner_only(server: IpcServer) -> None:
    assert server.socket_path.exists()
    mode = server.socket_path.stat().st_mode & 0o777
    assert mode == 0o600


def test_subscribe_returns_the_recorded_event_batch(server: IpcServer) -> None:
    event = Event(
        event_id="evt_socket_0001",
        run_id="run_socket_fixture",
        step_id=AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE),
        generation=0,
        seq=0,
        timestamp_monotonic_ms=1,
        event_type=EventType.RUN_STARTED,
        payload={"note": "invented socket fixture"},
    )
    server.plane.record_event(event)

    with raw_connection(server.socket_path) as sock:
        capabilities = handshake(sock)

        send_envelope(
            sock,
            request_envelope(
                MessageType.SUBSCRIBE,
                client_boot_id=CLIENT_BOOT,
                session_id=capabilities.session_id,
                seq=1,
                request_id="req_socket_subscribe",
                payload={"topics": ["run_events"], "from_seq": 0},
            ),
        )
        reply = read_envelope(sock)
        assert reply.message_type is MessageType.EVENTS
        batch = parse_payload(reply)
        assert isinstance(batch, EventsPayload)
        assert [item.event_id for item in batch.events] == ["evt_socket_0001"]


def test_publish_event_pushes_an_events_envelope(server: IpcServer) -> None:
    with raw_connection(server.socket_path) as sock:
        capabilities = handshake(sock)
        assert capabilities.session_id.startswith("ses_")

        event = Event(
            event_id="evt_socket_push_0001",
            run_id="run_socket_fixture",
            step_id=AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE),
            generation=0,
            seq=1,
            timestamp_monotonic_ms=2,
            event_type=EventType.RUN_STARTED,
            payload={},
        )
        server.publish_event(event)
        pushed = read_envelope(sock)
        assert pushed.message_type is MessageType.EVENTS
        batch = parse_payload(pushed)
        assert isinstance(batch, EventsPayload)
        assert [item.event_id for item in batch.events] == ["evt_socket_push_0001"]


def test_oversized_frame_is_rejected_before_any_body_read(server: IpcServer) -> None:
    with raw_connection(server.socket_path) as sock:
        sock.sendall(struct.pack(">I", MAX_FRAME_BYTES + 1))
        reply = read_envelope(sock)

    assert reply.message_type is MessageType.ERROR
    payload = parse_payload(reply)
    assert isinstance(payload, ErrorPayload)
    assert payload.code is ErrorCode.FRAME_TOO_LARGE
    assert payload.retryable is False
    assert reply.seq == 0


def test_negotiated_frame_cap_is_enforced(server: IpcServer) -> None:
    negotiated_cap = 8192
    with raw_connection(server.socket_path) as sock:
        send_envelope(sock, hello_envelope(CLIENT_BOOT, max_frame_bytes=negotiated_cap))
        capabilities = parse_payload(read_envelope(sock))
        assert isinstance(capabilities, CapabilitiesPayload)
        assert capabilities.max_frame_bytes == negotiated_cap

        # Declare a body one byte past the negotiated cap; the server must refuse
        # without reading the body.
        sock.sendall(struct.pack(">I", negotiated_cap + 1))
        reply = read_envelope(sock)

    payload = parse_payload(reply)
    assert isinstance(payload, ErrorPayload)
    assert payload.code is ErrorCode.FRAME_TOO_LARGE
    assert str(negotiated_cap) in payload.message


def test_session_identity_mismatches_are_rejected_without_closing(server: IpcServer) -> None:
    with raw_connection(server.socket_path) as sock:
        capabilities = handshake(sock)
        session_id = capabilities.session_id

        send_envelope(
            sock,
            request_envelope(
                MessageType.QUERY_INTENT,
                client_boot_id=CLIENT_BOOT,
                session_id="ses_wrong_fixture",
                seq=1,
                request_id="req_socket_wrong_session",
                payload={"dispatch_id": "dsp_socket_unknown"},
            ),
        )
        wrong_session = parse_payload(read_envelope(sock))
        assert isinstance(wrong_session, ErrorPayload)
        assert wrong_session.code is ErrorCode.STALE_SESSION_ID

        send_envelope(
            sock,
            request_envelope(
                MessageType.QUERY_INTENT,
                client_boot_id="client_boot_other_fixture",
                session_id=session_id,
                seq=2,
                request_id="req_socket_wrong_boot",
                payload={"dispatch_id": "dsp_socket_unknown"},
            ),
        )
        wrong_boot = parse_payload(read_envelope(sock))
        assert isinstance(wrong_boot, ErrorPayload)
        assert wrong_boot.code is ErrorCode.STALE_BOOT_ID

        # The connection stays usable after typed rejections.
        send_envelope(
            sock,
            request_envelope(
                MessageType.QUERY_INTENT,
                client_boot_id=CLIENT_BOOT,
                session_id=session_id,
                seq=3,
                request_id="req_socket_after_errors",
                payload={"dispatch_id": "dsp_socket_unknown"},
            ),
        )
        after_errors = parse_payload(read_envelope(sock))
        assert isinstance(after_errors, ErrorPayload)
        assert after_errors.code is ErrorCode.UNKNOWN_DISPATCH_ID


def test_server_only_message_type_is_a_typed_error(server: IpcServer) -> None:
    with raw_connection(server.socket_path) as sock:
        capabilities = handshake(sock)
        send_envelope(
            sock,
            request_envelope(
                MessageType.RESULT,
                client_boot_id=CLIENT_BOOT,
                session_id=capabilities.session_id,
                seq=1,
                request_id="req_socket_result",
            ),
        )
        reply = read_envelope(sock)

    assert reply.message_type is MessageType.ERROR
    payload = parse_payload(reply)
    assert isinstance(payload, ErrorPayload)
    assert payload.code is ErrorCode.UNKNOWN_MESSAGE_TYPE


def test_unknown_message_type_is_rejected_at_the_envelope(server: IpcServer) -> None:
    with raw_connection(server.socket_path) as sock:
        hello = envelope_to_wire(hello_envelope(CLIENT_BOOT))
        hello["message_type"] = "giggle"
        sock.sendall(encode_frame(hello))
        reply = read_envelope(sock)

    payload = parse_payload(reply)
    assert isinstance(payload, ErrorPayload)
    assert payload.code is ErrorCode.UNKNOWN_MESSAGE_TYPE


def test_disconnected_session_cannot_be_resumed(server: IpcServer) -> None:
    with IpcClient(server.socket_path, client_boot_id=CLIENT_BOOT) as client:
        capabilities = client.hello()
        stale_session = capabilities.session_id

    wait_until_disconnected(server)

    with raw_connection(server.socket_path) as sock:
        send_envelope(
            sock,
            request_envelope(
                MessageType.QUERY_INTENT,
                client_boot_id=CLIENT_BOOT,
                session_id=stale_session,
                seq=10,
                request_id="req_socket_stale_resume",
                payload={"dispatch_id": "dsp_socket_unknown"},
            ),
        )
        reply = read_envelope(sock)

    payload = parse_payload(reply)
    assert isinstance(payload, ErrorPayload)
    assert payload.code is ErrorCode.SESSION_NOT_NEGOTIATED
    assert server.plane.session_id is None


def test_reconnect_negotiates_a_fresh_session(server: IpcServer) -> None:
    with IpcClient(server.socket_path, client_boot_id=CLIENT_BOOT) as first:
        first_session = first.hello().session_id

    wait_until_disconnected(server)

    with IpcClient(server.socket_path, client_boot_id=CLIENT_BOOT) as second:
        second_session = second.hello().session_id
        assert second_session != first_session
        assert server.plane.session_id == second_session


def test_prepare_dispatch_reply_matches_the_sent_intent(server: IpcServer) -> None:
    with IpcClient(server.socket_path, client_boot_id=CLIENT_BOOT) as client:
        capabilities = client.hello()
        intent = sample_dispatch_intent(session_id=capabilities.session_id)
        ack = client.prepare_dispatch(intent)
        assert ack.dispatch_id == intent.dispatch_id
        assert PrepareDispatchPayload(intent=intent).intent.dispatch_id == ack.dispatch_id
        assert QueryIntentPayload(dispatch_id=intent.dispatch_id).dispatch_id == ack.dispatch_id
