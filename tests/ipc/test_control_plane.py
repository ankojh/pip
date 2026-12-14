"""Control plane tests: typed handlers, honest refusals and no actuator.

Everything here is contract-only. The default native transport refuses every
intent with ``pre_dispatch_check="not_run"``; no test claims a desktop effect.
"""

from __future__ import annotations

from typing import Any

from pip_core.ipc.control import ControlPlane, default_capabilities, intent_status_for
from pip_core.ipc.envelope import MessagePriority, MessageType, make_envelope
from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.ipc.messages import (
    AckPayload,
    CancelPayload,
    CapabilitiesPayload,
    ErrorPayload,
    EventsPayload,
    EventTopic,
    HelloPayload,
    IntentStatusPayload,
    PrepareDispatchPayload,
    QueryIntentPayload,
    SubscribePayload,
    parse_payload,
)
from pip_core.ipc.samples import sample_dispatch_intent
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    DispatchStatus,
    Event,
    EventType,
    is_absent,
)

CLIENT_BOOT = "client_boot_fixture"
SERVER_BOOT = "boot_fixture_server"


class Clock:
    def __init__(self, now: int = 1_000_000) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now


def hello_payload() -> HelloPayload:
    return HelloPayload(
        client_boot_id=CLIENT_BOOT,
        client_version="0.1.0",
        client_monotonic_ms=999_750,
        supported_schema_versions=["1.0"],
        max_frame_bytes=64 * 1024,
        accepts_artifacts=True,
        heartbeat_ms=AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE),
    )


class Fixture:
    """One control plane plus a deterministic request sequence."""

    def __init__(self) -> None:
        self.clock = Clock()
        self.plane = ControlPlane(boot_id=SERVER_BOOT, clock=self.clock)
        self.seq = 0
        self.counter = 0
        self.session_id: str | None = None

    def next_request_id(self) -> str:
        self.counter += 1
        return f"req_{self.counter:04d}"

    def request(
        self,
        message_type: MessageType,
        payload: dict[str, Any],
        *,
        dispatch_id: str | None = None,
        request_id: str | None = None,
        session_id: str | None = -1,  # type: ignore[assignment]
    ) -> Any:
        wire_session = self.session_id if session_id == -1 else session_id
        envelope = make_envelope(
            message_type,
            request_id=request_id or self.next_request_id(),
            boot_id=CLIENT_BOOT,
            seq=self.seq,
            generation=0,
            sent_at_monotonic_ms=self.clock(),
            session_id=wire_session,
            dispatch_id=dispatch_id,
            payload=payload,
        )
        self.seq += 1
        return envelope

    def hello(self) -> CapabilitiesPayload:
        reply = self.plane.handle(
            self.request(MessageType.HELLO, hello_payload().model_dump(mode="json"))
        )[0]
        capabilities = parse_payload(reply)
        assert isinstance(capabilities, CapabilitiesPayload)
        self.session_id = capabilities.session_id
        return capabilities

    def send(self, message_type: MessageType, payload: dict[str, Any], **kwargs: Any) -> list:
        return self.plane.handle(self.request(message_type, payload, **kwargs))

    def send_or_error(
        self, message_type: MessageType, payload: dict[str, Any], **kwargs: Any
    ) -> list:
        return self.plane.handle_or_error(self.request(message_type, payload, **kwargs))


def test_hello_returns_a_negotiated_capabilities_reply() -> None:
    fixture = Fixture()
    capabilities = fixture.hello()
    assert capabilities.session_id.startswith("ses_")
    assert capabilities.server_boot_id == SERVER_BOOT
    assert capabilities.negotiated_schema_version == "1.0"
    assert capabilities.timebase_offset_ms == 250
    assert fixture.plane.session_id == capabilities.session_id


def test_hello_reply_is_control_priority_and_ordered() -> None:
    fixture = Fixture()
    reply = fixture.plane.handle(
        fixture.request(MessageType.HELLO, hello_payload().model_dump(mode="json"))
    )[0]
    assert reply.message_type is MessageType.CAPABILITIES
    assert reply.priority is MessagePriority.CONTROL
    assert reply.seq == 0
    assert reply.boot_id == SERVER_BOOT


def test_a_request_before_hello_gets_a_typed_error_without_a_session() -> None:
    fixture = Fixture()
    replies = fixture.send_or_error(
        MessageType.QUERY_INTENT,
        QueryIntentPayload(dispatch_id="dsp_fixture").model_dump(mode="json"),
    )
    assert len(replies) == 1
    error = parse_payload(replies[0])
    assert isinstance(error, ErrorPayload)
    assert error.code is ErrorCode.SESSION_NOT_NEGOTIATED
    assert error.retryable is False
    assert is_absent(replies[0].session_id)


def test_repeated_hello_is_rejected() -> None:
    fixture = Fixture()
    fixture.hello()
    replies = fixture.send_or_error(
        MessageType.HELLO, hello_payload().model_dump(mode="json")
    )
    error = parse_payload(replies[0])
    assert isinstance(error, ErrorPayload)
    assert error.code is ErrorCode.ALREADY_NEGOTIATED


def test_duplicate_request_id_is_rejected() -> None:
    fixture = Fixture()
    fixture.hello()
    payload = QueryIntentPayload(dispatch_id="dsp_fixture").model_dump(mode="json")
    fixture.send_or_error(MessageType.QUERY_INTENT, payload, request_id="req_fixed")
    replies = fixture.send_or_error(
        MessageType.QUERY_INTENT, payload, request_id="req_fixed"
    )
    error = parse_payload(replies[0])
    assert isinstance(error, ErrorPayload)
    assert error.code is ErrorCode.DUPLICATE_REQUEST_ID


def test_predict_is_honestly_unsupported() -> None:
    fixture = Fixture()
    fixture.hello()
    replies = fixture.send_or_error(
        MessageType.PREDICT,
        {
            "prediction_id": "pred_001",
            "observation_id": "obs_fixture",
            "observation_hash": "0" * 64,
            "context_digest": {
                "absent_reason": "not_exposed",
                "type_hint": "str",
                "field_hint": None,
            },
            "config_snapshot_id": {
                "absent_reason": "not_exposed",
                "type_hint": "str",
                "field_hint": None,
            },
            "model_id": {"absent_reason": "not_exposed", "type_hint": "str", "field_hint": None},
            "mode": "predict",
        },
    )
    error = parse_payload(replies[0])
    assert isinstance(error, ErrorPayload)
    assert error.code is ErrorCode.UNSUPPORTED_CAPABILITY
    assert "M0.3" in error.message


def test_default_capabilities_are_honest_about_what_is_missing() -> None:
    capabilities = default_capabilities()
    by_name = {capability.name: capability for capability in capabilities}
    assert by_name["ipc"].supported is True
    assert by_name["dispatch_ledger"].supported is True
    for missing in ("predict", "hooks", "native_actuator", "screen_capture"):
        capability = by_name[missing]
        assert capability.supported is False
        assert is_absent(capability.reason)
        assert capability.reason.absent_reason is AbsentReason.UNSUPPORTED_CAPABILITY


def test_prepare_dispatch_is_recorded_and_refused_without_an_actuator() -> None:
    fixture = Fixture()
    fixture.hello()
    intent = sample_dispatch_intent()
    replies = fixture.send(
        MessageType.PREPARE_DISPATCH,
        PrepareDispatchPayload(intent=intent).model_dump(mode="json"),
        dispatch_id=intent.dispatch_id,
    )
    assert len(replies) == 1
    ack_payload = parse_payload(replies[0])
    assert isinstance(ack_payload, AckPayload)
    assert ack_payload.ack.status is DispatchStatus.REJECTED
    assert ack_payload.ack.pre_dispatch_check == "not_run"
    assert ack_payload.ack.dispatch_id == intent.dispatch_id

    record = fixture.plane.ledger.record(intent.dispatch_id)
    assert record is not None
    assert record.status is DispatchStatus.REJECTED
    assert record.ack is not None
    status = fixture.plane.ledger.status(intent.dispatch_id)
    assert status is not None
    assert status.ack_present is True


def test_prepare_dispatch_reply_is_control_priority() -> None:
    fixture = Fixture()
    fixture.hello()
    intent = sample_dispatch_intent()
    replies = fixture.send(
        MessageType.PREPARE_DISPATCH,
        PrepareDispatchPayload(intent=intent).model_dump(mode="json"),
        dispatch_id=intent.dispatch_id,
    )
    assert replies[0].priority is MessagePriority.CONTROL


def test_prepare_dispatch_rejects_a_duplicate_dispatch_id() -> None:
    fixture = Fixture()
    fixture.hello()
    intent = sample_dispatch_intent()
    payload = PrepareDispatchPayload(intent=intent).model_dump(mode="json")
    fixture.send(MessageType.PREPARE_DISPATCH, payload, dispatch_id=intent.dispatch_id)
    replies = fixture.send_or_error(
        MessageType.PREPARE_DISPATCH, payload, dispatch_id=intent.dispatch_id
    )
    error = parse_payload(replies[0])
    assert isinstance(error, ErrorPayload)
    assert error.code is ErrorCode.DUPLICATE_DISPATCH_ID


def test_prepare_dispatch_rejects_a_malformed_intent_payload() -> None:
    fixture = Fixture()
    fixture.hello()
    replies = fixture.send_or_error(MessageType.PREPARE_DISPATCH, {"intent": {"nope": 1}})
    error = parse_payload(replies[0])
    assert isinstance(error, ErrorPayload)
    assert error.code is ErrorCode.MALFORMED_PAYLOAD
    assert error.detail is not None


def test_query_intent_returns_recorded_status() -> None:
    fixture = Fixture()
    fixture.hello()
    intent = sample_dispatch_intent()
    fixture.send(
        MessageType.PREPARE_DISPATCH,
        PrepareDispatchPayload(intent=intent).model_dump(mode="json"),
        dispatch_id=intent.dispatch_id,
    )
    reply = fixture.send(
        MessageType.QUERY_INTENT,
        QueryIntentPayload(dispatch_id=intent.dispatch_id).model_dump(mode="json"),
        dispatch_id=intent.dispatch_id,
    )[0]
    status = parse_payload(reply)
    assert isinstance(status, IntentStatusPayload)
    assert status.dispatch_id == intent.dispatch_id
    assert status.status is DispatchStatus.REJECTED
    assert status.ack_present is True
    assert reply.message_type is MessageType.INTENT_STATUS
    assert reply.priority is MessagePriority.HIGH


def test_querying_an_unknown_dispatch_returns_a_typed_error() -> None:
    fixture = Fixture()
    fixture.hello()
    replies = fixture.send_or_error(
        MessageType.QUERY_INTENT,
        QueryIntentPayload(dispatch_id="dsp_unknown").model_dump(mode="json"),
    )
    error = parse_payload(replies[0])
    assert isinstance(error, ErrorPayload)
    assert error.code is ErrorCode.UNKNOWN_DISPATCH_ID
    assert "dsp_unknown" in error.message


def test_cancel_is_acknowledged_and_recorded() -> None:
    fixture = Fixture()
    fixture.hello()
    intent = sample_dispatch_intent()
    fixture.send(
        MessageType.PREPARE_DISPATCH,
        PrepareDispatchPayload(intent=intent).model_dump(mode="json"),
        dispatch_id=intent.dispatch_id,
    )
    reply = fixture.send(
        MessageType.CANCEL,
        CancelPayload(
            dispatch_id=intent.dispatch_id, generation=0, reason="test cancel"
        ).model_dump(mode="json"),
        dispatch_id=intent.dispatch_id,
    )[0]
    ack = parse_payload(reply)
    assert isinstance(ack, AckPayload)
    assert ack.ack.status is DispatchStatus.CANCELED
    record = fixture.plane.ledger.record(intent.dispatch_id)
    assert record is not None
    # The intent was refused before any effect, so the refusal stays the recorded
    # terminal state; cancel is a documented no-op rather than a downgrade.
    assert record.status is DispatchStatus.REJECTED


def test_subscribe_returns_recorded_events() -> None:
    fixture = Fixture()
    fixture.hello()
    event = Event(
        event_id="evt_fixture_001",
        run_id="run_fixture",
        step_id=AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE),
        generation=0,
        seq=0,
        timestamp_monotonic_ms=fixture.clock(),
        event_type=EventType.RUN_STARTED,
        payload={"note": "invented fixture"},
    )
    fixture.plane.record_event(event)
    reply = fixture.send(
        MessageType.SUBSCRIBE,
        SubscribePayload(topics=[EventTopic.RUN_EVENTS], from_seq=0).model_dump(mode="json"),
    )[0]
    assert reply.message_type is MessageType.EVENTS
    batch = parse_payload(reply)
    assert isinstance(batch, EventsPayload)
    assert [item.event_id for item in batch.events] == ["evt_fixture_001"]


def test_subscribe_from_a_later_sequence_filters_older_events() -> None:
    fixture = Fixture()
    fixture.hello()
    for index in range(3):
        fixture.plane.record_event(
            Event(
                event_id=f"evt_fixture_{index}",
                run_id="run_fixture",
                step_id=AbsentField[str](absent_reason=AbsentReason.NOT_APPLICABLE),
                generation=0,
                seq=index,
                timestamp_monotonic_ms=fixture.clock(),
                event_type=EventType.RUN_STARTED,
                payload={},
            )
        )
    reply = fixture.send(
        MessageType.SUBSCRIBE,
        SubscribePayload(topics=[EventTopic.RUN_EVENTS], from_seq=2).model_dump(mode="json"),
    )[0]
    batch = parse_payload(reply)
    assert isinstance(batch, EventsPayload)
    assert [item.seq for item in batch.events] == [2]


def test_server_only_message_type_is_not_a_client_request() -> None:
    fixture = Fixture()
    fixture.hello()
    replies = fixture.send_or_error(MessageType.RESULT, {})
    error = parse_payload(replies[0])
    assert isinstance(error, ErrorPayload)
    assert error.code is ErrorCode.UNKNOWN_MESSAGE_TYPE


def test_errors_never_claim_retryability_without_a_reason() -> None:
    fixture = Fixture()
    replies = fixture.send_or_error(
        MessageType.QUERY_INTENT,
        QueryIntentPayload(dispatch_id="dsp_unknown").model_dump(mode="json"),
    )
    error = parse_payload(replies[0])
    assert isinstance(error, ErrorPayload)
    assert error.retryable is False
    assert is_absent(error.detail)


def test_reply_boot_id_is_the_server_process_identity() -> None:
    fixture = Fixture()
    fixture.hello()
    reply = fixture.send_or_error(
        MessageType.QUERY_INTENT,
        QueryIntentPayload(dispatch_id="dsp_unknown").model_dump(mode="json"),
    )
    assert len(reply) == 1
    # The refusal carries the server boot identity even without a dispatch.
    assert reply[0].boot_id == SERVER_BOOT
    assert reply[0].message_type is MessageType.ERROR


def test_outbound_sequence_is_strictly_increasing_across_replies() -> None:
    fixture = Fixture()
    fixture.hello()
    first = fixture.send_or_error(
        MessageType.QUERY_INTENT,
        QueryIntentPayload(dispatch_id="dsp_unknown").model_dump(mode="json"),
    )[0]
    second = fixture.send_or_error(
        MessageType.QUERY_INTENT,
        QueryIntentPayload(dispatch_id="dsp_unknown").model_dump(mode="json"),
    )[0]
    assert second.seq > first.seq


def test_reset_session_forgets_the_negotiation() -> None:
    fixture = Fixture()
    capabilities = fixture.hello()
    fixture.plane.reset_session()
    assert fixture.plane.session_id is None
    replies = fixture.send_or_error(
        MessageType.QUERY_INTENT,
        QueryIntentPayload(dispatch_id="dsp_unknown").model_dump(mode="json"),
        session_id=capabilities.session_id,
    )
    error = parse_payload(replies[0])
    assert isinstance(error, ErrorPayload)
    assert error.code is ErrorCode.SESSION_NOT_NEGOTIATED


def test_intent_status_for_reports_known_dispatch_only() -> None:
    fixture = Fixture()
    fixture.hello()
    intent = sample_dispatch_intent()
    fixture.send(
        MessageType.PREPARE_DISPATCH,
        PrepareDispatchPayload(intent=intent).model_dump(mode="json"),
        dispatch_id=intent.dispatch_id,
    )
    status = intent_status_for(fixture.plane, intent.dispatch_id)
    assert status is not None
    assert status.dispatch_id == intent.dispatch_id
    assert intent_status_for(fixture.plane, "dsp_unknown") is None


def test_control_plane_hold_no_actuator() -> None:
    plane = ControlPlane()
    assert plane.transport.__class__.__name__ == "UnboundNativeTransport"
    intent = sample_dispatch_intent()
    assert plane.transport.post(intent).pre_dispatch_check == "not_run"


def test_protocol_error_as_dict_keeps_absence_honest() -> None:
    error = ProtocolError(ErrorCode.INVALID_ENVELOPE, "bad frame")
    payload = error.as_dict()
    assert payload == {
        "code": "invalid_envelope",
        "message": "bad frame",
        "retryable": False,
    }
