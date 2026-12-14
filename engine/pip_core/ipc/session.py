"""Per-connection IPC session: timebase negotiation, ordering and deduplication.

The session is the fail-closed gate in front of every handler. It enforces:

* a negotiated ``hello``/``capabilities`` exchange before any other message;
* a matching client boot id and session id (an old worker's reconnect is rejected);
* strictly increasing per-session ``seq`` (a reordered or replayed frame fails);
* unique ``request_id`` per session, so a retried send is rejected rather than
  silently applied twice;
* non-regressing run generations;
* deadline expiry evaluated in the server timebase.

None of this promises exactly-once external effects: a lost acknowledgement is
recorded as unresolved and never auto-replayed.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from pip_core.ipc.envelope import Envelope
from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.ipc.framing import MAX_FRAME_BYTES
from pip_core.ipc.messages import CapabilitiesPayload, Capability, HelloPayload
from pip_core.schemas import AbsentField, AbsentReason, resolved_int

SUPPORTED_SCHEMA_VERSIONS: Final = ("1.0",)
MAX_TRACKED_REQUESTS: Final = 4096
"""Bounded replay window; older request ids fall out of the dedupe set."""

DEFAULT_HEARTBEAT_MS: Final = 5_000


def monotonic_ms() -> int:
    """Monotonic milliseconds; the only clock used for deadlines and ordering."""

    return time.monotonic_ns() // 1_000_000


@dataclass(frozen=True)
class Negotiation:
    """Frozen result of ``hello``/``capabilities``."""

    session_id: str
    client_boot_id: str
    client_version: str
    timebase_offset_ms: int
    max_frame_bytes: int
    heartbeat_ms: int


class SessionState:
    """Server-side session state for one engine process and one client."""

    def __init__(
        self,
        *,
        server_boot_id: str,
        server_version: str = "0.1.0",
        capabilities: list[Capability] | None = None,
        clock: Callable[[], int] = monotonic_ms,
        max_frame_bytes: int = MAX_FRAME_BYTES,
        control_queue_capacity: int = 256,
        artifact_queue_capacity: int = 1024,
        heartbeat_ms: int = DEFAULT_HEARTBEAT_MS,
        session_id: str | None = None,
    ) -> None:
        self._server_boot_id = server_boot_id
        self._server_version = server_version
        self._capabilities = capabilities or []
        self._clock = clock
        self._max_frame_bytes = max_frame_bytes
        self._control_capacity = control_queue_capacity
        self._artifact_capacity = artifact_queue_capacity
        self._heartbeat_ms = heartbeat_ms
        self._requested_session_id = session_id
        self._negotiation: Negotiation | None = None
        self._outbound_seq = 0
        self._last_inbound_seq: int | None = None
        self._last_generation: int | None = None
        self._run_id: str | None = None
        self._seen_requests: deque[str] = deque(maxlen=MAX_TRACKED_REQUESTS)
        self._seen_request_set: set[str] = set()

    @property
    def server_boot_id(self) -> str:
        """Identity of this engine process, stable for the process lifetime."""

        return self._server_boot_id

    @property
    def negotiation(self) -> Negotiation | None:
        """The negotiated session, or ``None`` before a successful hello."""

        return self._negotiation

    @property
    def session_id(self) -> str | None:
        """Negotiated session id, or ``None``."""

        return None if self._negotiation is None else self._negotiation.session_id

    @property
    def max_frame_bytes(self) -> int:
        """Negotiated frame cap (never larger than the server's own cap)."""

        if self._negotiation is None:
            return self._max_frame_bytes
        return self._negotiation.max_frame_bytes

    def negotiate(self, envelope: Envelope, hello: HelloPayload) -> CapabilitiesPayload:
        """Complete the opening handshake, or reject it if already negotiated."""

        if self._negotiation is not None:
            raise ProtocolError(
                ErrorCode.ALREADY_NEGOTIATED,
                "session is already negotiated; open a new connection instead",
            )
        if hello.client_boot_id != resolved_text_or_none(envelope.boot_id):
            raise ProtocolError(
                ErrorCode.STALE_BOOT_ID,
                "hello payload client_boot_id must match the envelope boot_id",
            )
        if "1.0" not in hello.supported_schema_versions:
            raise ProtocolError(
                ErrorCode.SCHEMA_VERSION_UNSUPPORTED,
                "client does not support schema_version 1.0",
            )
        now = self._clock()
        if hello.client_monotonic_ms > now + 60_000:
            raise ProtocolError(
                ErrorCode.INVALID_ENVELOPE,
                "client monotonic clock is implausibly ahead of the server clock",
            )
        heartbeat = resolved_int(hello.heartbeat_ms)
        if heartbeat is None:
            heartbeat = self._heartbeat_ms
        if not 100 <= heartbeat <= 120_000:
            raise ProtocolError(
                ErrorCode.INVALID_ENVELOPE,
                "heartbeat_ms must be within [100, 120000]",
            )
        session_id = (
            self._requested_session_id
            or f"ses_{now:x}_{uuid.uuid4().hex[:8]}"
        )
        effective_frame_cap = min(self._max_frame_bytes, hello.max_frame_bytes)
        self._negotiation = Negotiation(
            session_id=session_id,
            client_boot_id=hello.client_boot_id,
            client_version=hello.client_version,
            timebase_offset_ms=now - hello.client_monotonic_ms,
            max_frame_bytes=effective_frame_cap,
            heartbeat_ms=heartbeat,
        )
        self._last_inbound_seq = envelope.seq
        self._last_generation = envelope.generation
        self._run_id = _text_or_none(envelope.run_id)
        self._remember_request(envelope.request_id)
        return CapabilitiesPayload(
            server_boot_id=self._server_boot_id,
            server_version=self._server_version,
            server_monotonic_ms=now,
            session_id=session_id,
            timebase_offset_ms=now - hello.client_monotonic_ms,
            negotiated_schema_version="1.0",
            max_frame_bytes=effective_frame_cap,
            control_queue_capacity=self._control_capacity,
            artifact_queue_capacity=self._artifact_capacity,
            heartbeat_ms=heartbeat,
            capabilities=self._capabilities
            or [
                Capability(
                    name="ipc",
                    version="1.0",
                    supported=True,
                    reason=AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE),
                )
            ],
        )

    def validate(self, envelope: Envelope) -> None:
        """Validate inbound ordering/identity, then advance the session state.

        Raises :class:`ProtocolError` without mutating state when anything fails,
        so a rejected frame cannot poison the sequence tracker.
        """

        negotiation = self._negotiation
        if negotiation is None:
            raise ProtocolError(
                ErrorCode.SESSION_NOT_NEGOTIATED,
                "send hello and receive capabilities before any other message",
            )
        if envelope.boot_id != negotiation.client_boot_id:
            raise ProtocolError(
                ErrorCode.STALE_BOOT_ID,
                "envelope boot_id does not match the client that negotiated this "
                "session; an old worker must not resume it",
            )
        session_id = _text_or_none(envelope.session_id)
        if session_id != negotiation.session_id:
            raise ProtocolError(
                ErrorCode.STALE_SESSION_ID,
                "envelope session_id does not match the negotiated session",
            )
        deadline = resolved_int(envelope.deadline_ms)
        now = self._clock()
        if deadline is not None and now > deadline:
            raise ProtocolError(
                ErrorCode.EXPIRED_DEADLINE,
                f"request deadline {deadline} expired at {now}",
            )
        if self._last_inbound_seq is not None and envelope.seq <= self._last_inbound_seq:
            raise ProtocolError(
                ErrorCode.NON_MONOTONIC_SEQ,
                f"seq {envelope.seq} is not greater than the last accepted "
                f"{self._last_inbound_seq}",
            )
        if envelope.request_id in self._seen_request_set:
            raise ProtocolError(
                ErrorCode.DUPLICATE_REQUEST_ID,
                f"request_id {envelope.request_id!r} was already accepted",
            )
        if self._last_generation is not None:
            if envelope.generation < self._last_generation:
                raise ProtocolError(
                    ErrorCode.STALE_GENERATION,
                    f"generation {envelope.generation} is older than the accepted "
                    f"{self._last_generation}",
                )
            run_id = _text_or_none(envelope.run_id)
            if (
                envelope.generation == self._last_generation
                and self._run_id is not None
                and run_id is not None
                and run_id != self._run_id
            ):
                raise ProtocolError(
                    ErrorCode.STALE_GENERATION,
                    "run_id changed without a generation bump",
                )
        # All checks passed; advance state atomically.
        self._last_inbound_seq = envelope.seq
        self._last_generation = envelope.generation
        run_id = _text_or_none(envelope.run_id)
        if run_id is not None:
            self._run_id = run_id
        self._remember_request(envelope.request_id)

    def has_seen_request(self, request_id: str) -> bool:
        """True when ``request_id`` is inside the bounded replay window."""

        return request_id in self._seen_request_set

    def next_outbound_seq(self) -> int:
        """Allocate the next server→client sequence number."""

        seq = self._outbound_seq
        self._outbound_seq += 1
        return seq

    def _remember_request(self, request_id: str) -> None:
        if len(self._seen_requests) == self._seen_requests.maxlen:
            evicted = self._seen_requests[0]
            self._seen_request_set.discard(evicted)
        self._seen_requests.append(request_id)
        self._seen_request_set.add(request_id)


def _text_or_none(value: str | AbsentField[str]) -> str | None:
    return None if isinstance(value, AbsentField) else value


def resolved_text_or_none(value: str | AbsentField[str]) -> str | None:
    """Public alias used for envelope identity comparisons."""

    return _text_or_none(value)


__all__ = [
    "DEFAULT_HEARTBEAT_MS",
    "MAX_TRACKED_REQUESTS",
    "SUPPORTED_SCHEMA_VERSIONS",
    "Negotiation",
    "SessionState",
    "monotonic_ms",
    "resolved_text_or_none",
]
