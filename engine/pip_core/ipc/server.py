"""Private Unix-domain socket server around :class:`ControlPlane`.

Properties that matter for safety:

* the socket lives at a 0o600 path the caller created inside a 0o700 directory;
* the frame cap is enforced before any body read, and an oversized frame closes
  the connection instead of allocating memory;
* outbound pushes go through a bounded control queue, so a stalled client cannot
  grow the server's memory;
* one client at a time, and the session is discarded on disconnect, so an old
  worker's reconnect is rejected instead of resuming stale authority.
"""

from __future__ import annotations

import contextlib
import os
import select
import socket
import threading
from pathlib import Path

from pip_core.ipc.control import ControlPlane
from pip_core.ipc.envelope import (
    Envelope,
    MessagePriority,
    MessageType,
    envelope_to_wire,
    make_envelope,
    parse_envelope,
)
from pip_core.ipc.errors import BackpressureError, ErrorCode, ProtocolError
from pip_core.ipc.framing import (
    MAX_FRAME_BYTES,
    FrameEOFError,
    FrameTooLargeError,
    MalformedFrameError,
    encode_frame,
    read_frame,
)
from pip_core.ipc.messages import ErrorPayload, EventsPayload
from pip_core.ipc.paths import restrict_socket
from pip_core.ipc.queues import BoundedQueue, make_control_queue, message_size
from pip_core.schemas import AbsentField, AbsentReason, Event

DEFAULT_ACCEPT_TIMEOUT_S = 0.2
DEFAULT_POLL_INTERVAL_S = 0.05
DEFAULT_FRAME_TIMEOUT_S = 10.0


class IpcServer:
    """Single-client, threaded UDS server for the M0.1 control plane."""

    def __init__(
        self,
        socket_path: str | os.PathLike[str],
        *,
        plane: ControlPlane,
        max_frame_bytes: int = MAX_FRAME_BYTES,
        backlog: int = 1,
        outbox: BoundedQueue | None = None,
        frame_timeout_s: float = DEFAULT_FRAME_TIMEOUT_S,
    ) -> None:
        self._path = Path(socket_path)
        self._plane = plane
        self._max_frame_bytes = max_frame_bytes
        self._backlog = backlog
        self._frame_timeout_s = frame_timeout_s
        self._outbox = outbox or make_control_queue()
        self._stop = threading.Event()
        self._listener: socket.socket | None = None
        self._connection: socket.socket | None = None
        self._write_lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def socket_path(self) -> Path:
        """Filesystem path of the bound socket."""

        return self._path

    @property
    def plane(self) -> ControlPlane:
        """The control plane this server drives."""

        return self._plane

    @property
    def outbox(self) -> BoundedQueue:
        """Bounded outbound queue (control priority, reject on overflow)."""

        return self._outbox

    def start(self) -> None:
        """Bind the socket and start the accept loop."""

        if self._path.exists():
            raise FileExistsError(f"socket path {self._path} already exists")
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(self._path))
        restrict_socket(self._path)
        listener.listen(self._backlog)
        listener.settimeout(DEFAULT_ACCEPT_TIMEOUT_S)
        self._listener = listener
        self._thread = threading.Thread(
            target=self._accept_loop, name="pip-ipc-accept", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop accepting, close the connection and remove the socket path."""

        self._stop.set()
        listener = self._listener
        self._listener = None
        if listener is not None:
            with contextlib.suppress(OSError):
                listener.close()
        with self._write_lock:
            connection = self._connection
            self._connection = None
        if connection is not None:
            with contextlib.suppress(OSError):
                connection.close()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=2.0)
        with contextlib.suppress(FileNotFoundError):
            self._path.unlink()

    def publish_event(self, event: Event) -> None:
        """Record and push one event, subject to the outbox's hard bounds."""

        self._plane.record_event(event)
        session_id = self._plane.session_id
        if session_id is None:
            return
        envelope = make_envelope(
            MessageType.EVENTS,
            request_id=f"push:{event.event_id}",
            boot_id=self._plane.boot_id,
            seq=self._plane.session.next_outbound_seq(),
            generation=event.generation,
            sent_at_monotonic_ms=self._clock(),
            session_id=session_id,
            run_id=event.run_id,
            priority=MessagePriority.LOW,
            payload=EventsPayload(events=[event]).model_dump(mode="json"),
        )
        try:
            self._outbox.put(envelope, message_size(envelope))
        except BackpressureError:
            # The outbox is deliberately bounded; a full control queue means the
            # consumer is not draining and the caller must know.
            raise

    def _clock(self) -> int:
        return self._plane.now()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            listener = self._listener
            if listener is None:
                return
            try:
                connection, _ = listener.accept()
            except TimeoutError:
                self._flush_outbox()
                continue
            except OSError:
                return
            self._serve_connection(connection)

    def _serve_connection(self, connection: socket.socket) -> None:
        with self._write_lock:
            self._connection = connection
        try:
            while not self._stop.is_set():
                if not _readable(connection, DEFAULT_POLL_INTERVAL_S):
                    self._flush_outbox()
                    continue
                try:
                    connection.settimeout(self._frame_timeout_s)
                except OSError:
                    return
                try:
                    raw = read_frame(connection, max_frame_bytes=self._frame_limit())
                except FrameTooLargeError as exc:
                    with contextlib.suppress(OSError):
                        self._send(
                            connection,
                            self._synthetic_error(
                                ErrorCode.FRAME_TOO_LARGE,
                                str(exc),
                                priority=MessagePriority.CONTROL,
                            ),
                        )
                    return
                except (FrameEOFError, MalformedFrameError, OSError):
                    # A closed or broken connection ends the session.
                    return
                finally:
                    with contextlib.suppress(OSError):
                        connection.settimeout(None)
                try:
                    request = parse_envelope(raw)
                except ProtocolError as exc:
                    with contextlib.suppress(OSError):
                        self._send(connection, self._synthetic_error(exc.code, exc.message))
                    continue
                replies = self._plane.handle_or_error(request)
                try:
                    for reply in replies:
                        self._send(connection, reply)
                except OSError:
                    return
                self._flush_outbox()
        except OSError:
            # ``stop`` may close the socket under a live connection; that is an
            # orderly shutdown, not an error to surface from the accept thread.
            return
        finally:
            with self._write_lock:
                self._connection = None
            with contextlib.suppress(OSError):
                connection.close()
            # A disconnected client loses its session; an old session id is stale.
            self._plane.reset_session()

    def _frame_limit(self) -> int:
        return min(self._max_frame_bytes, self._plane.session.max_frame_bytes)

    def _send(self, connection: socket.socket, envelope: Envelope) -> None:
        try:
            data = encode_frame(envelope_to_wire(envelope), max_frame_bytes=self._frame_limit())
        except FrameTooLargeError:
            fallback = self._synthetic_error(
                ErrorCode.FRAME_TOO_LARGE, "reply exceeded the negotiated frame cap"
            )
            data = encode_frame(envelope_to_wire(fallback))
        connection.sendall(data)

    def _flush_outbox(self) -> None:
        while True:
            message = self._outbox.try_get()
            if message is None:
                return
            with self._write_lock:
                connection = self._connection
                if connection is None:
                    return
            try:
                self._send(connection, message.envelope)
            except OSError:
                return

    def _synthetic_error(
        self,
        code: ErrorCode,
        message: str,
        *,
        priority: MessagePriority = MessagePriority.HIGH,
    ) -> Envelope:
        session_id = self._plane.session_id
        payload = ErrorPayload(
            code=code,
            message=message[:2000],
            retryable=False,
            detail=AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE),
        )
        return make_envelope(
            MessageType.ERROR,
            request_id="req_unavailable",
            boot_id=self._plane.boot_id,
            seq=self._plane.session.next_outbound_seq(),
            generation=0,
            sent_at_monotonic_ms=self._clock(),
            session_id=session_id,
            priority=priority,
            payload=payload.model_dump(mode="json"),
        )


def _readable(connection: socket.socket, timeout: float) -> bool:
    try:
        readable, _, _ = select.select([connection], [], [], timeout)
    except (OSError, ValueError):
        return False
    return bool(readable)


__all__ = [
    "DEFAULT_ACCEPT_TIMEOUT_S",
    "DEFAULT_FRAME_TIMEOUT_S",
    "DEFAULT_POLL_INTERVAL_S",
    "IpcServer",
]
