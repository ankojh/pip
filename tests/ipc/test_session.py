"""Session negotiation and ordering tests.

The session is the fail-closed gate in front of every handler: stale boots, stale
sessions, replayed sequences, reused request IDs, expired deadlines and regressing
generations are all rejected before a handler could run.
"""

from __future__ import annotations

import pytest

import pip_core.ipc.session as session_module
from pip_core.ipc.envelope import MessageType, make_envelope
from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.ipc.messages import Capability, HelloPayload
from pip_core.ipc.session import SessionState
from pip_core.schemas import AbsentField, AbsentReason, is_absent

SERVER_BOOT = "boot_fixture_server"
CLIENT_BOOT = "client_boot_fixture"
NOW_MS = 1_000_000


class Clock:
    def __init__(self, now: int = NOW_MS) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now


def hello_payload(**overrides: object) -> HelloPayload:
    fields: dict[str, object] = {
        "client_boot_id": CLIENT_BOOT,
        "client_version": "0.1.0",
        "client_monotonic_ms": NOW_MS - 250,
        "supported_schema_versions": ["1.0"],
        "max_frame_bytes": 64 * 1024,
        "accepts_artifacts": True,
        "heartbeat_ms": AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE),
    }
    fields.update(overrides)
    return HelloPayload(**fields)  # type: ignore[arg-type]


def hello_envelope(payload: HelloPayload | None = None) -> object:
    payload = payload or hello_payload()
    return make_envelope(
        MessageType.HELLO,
        request_id="req_hello",
        boot_id=str(payload.client_boot_id),
        seq=0,
        generation=0,
        sent_at_monotonic_ms=int(payload.client_monotonic_ms),
        payload=payload.model_dump(mode="json"),
    )


def negotiated_session() -> tuple[SessionState, str]:
    state = SessionState(server_boot_id=SERVER_BOOT, clock=Clock())
    state.negotiate(hello_envelope(), hello_payload())
    session_id = state.session_id
    assert session_id is not None
    return state, session_id


def query_envelope(
    session_id: str | None,
    *,
    seq: int,
    request_id: str,
    boot_id: str = CLIENT_BOOT,
    generation: int = 0,
    run_id: str | None = None,
    sent_at_monotonic_ms: int = NOW_MS,
    deadline_ms: int | None = None,
) -> object:
    return make_envelope(
        MessageType.QUERY_INTENT,
        request_id=request_id,
        boot_id=boot_id,
        seq=seq,
        generation=generation,
        sent_at_monotonic_ms=sent_at_monotonic_ms,
        session_id=session_id,
        run_id=run_id,
        deadline_ms=deadline_ms,
        payload={"dispatch_id": "dsp_fixture"},
    )


def test_negotiation_returns_a_bounded_session() -> None:
    state = SessionState(
        server_boot_id=SERVER_BOOT,
        clock=Clock(),
        max_frame_bytes=256 * 1024,
        control_queue_capacity=32,
        artifact_queue_capacity=64,
    )
    capabilities = state.negotiate(hello_envelope(), hello_payload())
    assert capabilities.server_boot_id == SERVER_BOOT
    assert capabilities.session_id.startswith("ses_")
    assert capabilities.negotiated_schema_version == "1.0"
    assert capabilities.timebase_offset_ms == NOW_MS - (NOW_MS - 250)
    assert capabilities.max_frame_bytes == 64 * 1024  # client cap is lower
    assert capabilities.control_queue_capacity == 32
    assert capabilities.artifact_queue_capacity == 64
    assert capabilities.heartbeat_ms == 5_000
    negotiation = state.negotiation
    assert negotiation is not None
    assert negotiation.client_boot_id == CLIENT_BOOT
    assert negotiation.max_frame_bytes == 64 * 1024


def test_negotiation_rejects_a_boot_id_mismatch() -> None:
    state = SessionState(server_boot_id=SERVER_BOOT, clock=Clock())
    payload = hello_payload(client_boot_id="client_other")
    with pytest.raises(ProtocolError) as caught:
        state.negotiate(hello_envelope(), payload)
    assert caught.value.code is ErrorCode.STALE_BOOT_ID


def test_hello_payload_cannot_declare_another_schema_version() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        hello_payload(supported_schema_versions=["2.0"])


def test_negotiation_rejects_an_implausible_client_clock() -> None:
    state = SessionState(server_boot_id=SERVER_BOOT, clock=Clock())
    payload = hello_payload(client_monotonic_ms=NOW_MS + 60_001)
    with pytest.raises(ProtocolError) as caught:
        state.negotiate(hello_envelope(payload), payload)
    assert caught.value.code is ErrorCode.INVALID_ENVELOPE


@pytest.mark.parametrize("heartbeat", [99, 120_001])
def test_negotiation_bounds_the_heartbeat(heartbeat: int) -> None:
    state = SessionState(server_boot_id=SERVER_BOOT, clock=Clock())
    payload = hello_payload(heartbeat_ms=heartbeat)
    with pytest.raises(ProtocolError) as caught:
        state.negotiate(hello_envelope(payload), payload)
    assert caught.value.code is ErrorCode.INVALID_ENVELOPE


def test_negotiation_honours_an_explicit_heartbeat() -> None:
    state = SessionState(server_boot_id=SERVER_BOOT, clock=Clock())
    capabilities = state.negotiate(hello_envelope(), hello_payload(heartbeat_ms=1_500))
    assert capabilities.heartbeat_ms == 1_500


def test_negotiation_cannot_be_repeated() -> None:
    state, _ = negotiated_session()
    with pytest.raises(ProtocolError) as caught:
        state.negotiate(hello_envelope(), hello_payload())
    assert caught.value.code is ErrorCode.ALREADY_NEGOTIATED


def test_validation_requires_a_negotiated_session() -> None:
    state = SessionState(server_boot_id=SERVER_BOOT, clock=Clock())
    with pytest.raises(ProtocolError) as caught:
        state.validate(query_envelope(None, seq=1, request_id="req_1"))
    assert caught.value.code is ErrorCode.SESSION_NOT_NEGOTIATED


def test_valid_requests_advance_the_session() -> None:
    state, session_id = negotiated_session()
    state.validate(query_envelope(session_id, seq=1, request_id="req_1"))
    assert state.has_seen_request("req_1")
    state.validate(query_envelope(session_id, seq=2, request_id="req_2"))
    assert state.has_seen_request("req_2")


def test_replayed_sequence_is_rejected_without_advancing_state() -> None:
    state, session_id = negotiated_session()
    state.validate(query_envelope(session_id, seq=1, request_id="req_1"))
    with pytest.raises(ProtocolError) as caught:
        state.validate(query_envelope(session_id, seq=1, request_id="req_2"))
    assert caught.value.code is ErrorCode.NON_MONOTONIC_SEQ
    # A rejected frame must not poison the tracker: the next good seq works.
    state.validate(query_envelope(session_id, seq=2, request_id="req_3"))


def test_duplicate_request_id_is_rejected() -> None:
    state, session_id = negotiated_session()
    state.validate(query_envelope(session_id, seq=1, request_id="req_1"))
    with pytest.raises(ProtocolError) as caught:
        state.validate(query_envelope(session_id, seq=2, request_id="req_1"))
    assert caught.value.code is ErrorCode.DUPLICATE_REQUEST_ID


def test_stale_boot_id_is_rejected() -> None:
    state, session_id = negotiated_session()
    with pytest.raises(ProtocolError) as caught:
        state.validate(
            query_envelope(session_id, seq=1, request_id="req_1", boot_id="client_old")
        )
    assert caught.value.code is ErrorCode.STALE_BOOT_ID


def test_stale_session_id_is_rejected() -> None:
    state, _ = negotiated_session()
    with pytest.raises(ProtocolError) as caught:
        state.validate(query_envelope("ses_other", seq=1, request_id="req_1"))
    assert caught.value.code is ErrorCode.STALE_SESSION_ID


def test_expired_deadline_is_rejected_in_the_server_timebase() -> None:
    state, session_id = negotiated_session()
    with pytest.raises(ProtocolError) as caught:
        state.validate(
            query_envelope(
                session_id,
                seq=1,
                request_id="req_1",
                sent_at_monotonic_ms=NOW_MS - 100,
                deadline_ms=NOW_MS - 1,
            )
        )
    assert caught.value.code is ErrorCode.EXPIRED_DEADLINE


def test_future_deadline_is_accepted() -> None:
    state, session_id = negotiated_session()
    state.validate(
        query_envelope(
            session_id,
            seq=1,
            request_id="req_1",
            deadline_ms=NOW_MS + 5_000,
        )
    )


def test_regressing_generation_is_rejected() -> None:
    state, session_id = negotiated_session()
    state.validate(query_envelope(session_id, seq=1, request_id="req_1", generation=2))
    with pytest.raises(ProtocolError) as caught:
        state.validate(query_envelope(session_id, seq=2, request_id="req_2", generation=1))
    assert caught.value.code is ErrorCode.STALE_GENERATION


def test_run_id_change_requires_a_generation_bump() -> None:
    state, session_id = negotiated_session()
    state.validate(query_envelope(session_id, seq=1, request_id="req_1", run_id="run_a"))
    with pytest.raises(ProtocolError) as caught:
        state.validate(
            query_envelope(session_id, seq=2, request_id="req_2", run_id="run_b")
        )
    assert caught.value.code is ErrorCode.STALE_GENERATION
    state.validate(
        query_envelope(
            session_id, seq=3, request_id="req_3", run_id="run_b", generation=1
        )
    )


def test_replay_window_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session_module, "MAX_TRACKED_REQUESTS", 2)
    state, session_id = negotiated_session()
    state.validate(query_envelope(session_id, seq=1, request_id="req_1"))
    state.validate(query_envelope(session_id, seq=2, request_id="req_2"))
    state.validate(query_envelope(session_id, seq=3, request_id="req_3"))
    assert state.has_seen_request("req_1") is False
    assert state.has_seen_request("req_3") is True
    # The evicted id may be reused; the duplicate window is bounded, not global.
    state.validate(query_envelope(session_id, seq=4, request_id="req_1"))


def test_outbound_sequence_starts_at_zero_and_is_monotonic() -> None:
    state, _ = negotiated_session()
    assert state.next_outbound_seq() == 0
    assert state.next_outbound_seq() == 1
    assert state.next_outbound_seq() == 2


def test_session_identity_is_stable_for_the_process() -> None:
    state, session_id = negotiated_session()
    assert state.server_boot_id == SERVER_BOOT
    assert state.session_id == session_id


def test_capabilities_carry_honest_reasons() -> None:
    state = SessionState(
        server_boot_id=SERVER_BOOT,
        clock=Clock(),
        capabilities=[
            Capability(
                name="predict",
                version="0.0",
                supported=False,
                reason=AbsentField[str](
                    absent_reason=AbsentReason.UNSUPPORTED_CAPABILITY
                ),
            )
        ],
    )
    capabilities = state.negotiate(hello_envelope(), hello_payload())
    assert capabilities.capabilities[0].supported is False
    reason = capabilities.capabilities[0].reason
    assert is_absent(reason)
    assert reason.absent_reason is AbsentReason.UNSUPPORTED_CAPABILITY
