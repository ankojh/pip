"""Envelope validation: unknown versions, unknown types and invalid enums fail closed."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from pip_core.ipc.envelope import (
    MESSAGE_SCHEMA_VERSION,
    REQUEST_MESSAGE_TYPES,
    SERVER_MESSAGE_TYPES,
    MessagePriority,
    MessageType,
    envelope_to_wire,
    make_envelope,
    parse_envelope,
)
from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.schemas import is_absent


def build_wire(**overrides: Any) -> dict[str, Any]:
    envelope = make_envelope(
        MessageType.QUERY_INTENT,
        request_id="req_000001",
        boot_id="client_boot_fixture",
        seq=3,
        generation=1,
        sent_at_monotonic_ms=500,
        session_id="ses_fixture",
        run_id="run_fixture",
        payload={"dispatch_id": "dsp_fixture"},
        **overrides,
    )
    return envelope_to_wire(envelope)


def test_make_envelope_uses_explicit_absence_for_unknowns() -> None:
    envelope = make_envelope(
        MessageType.HELLO,
        request_id="req_hello",
        boot_id="client_boot_fixture",
        seq=0,
        generation=0,
        sent_at_monotonic_ms=10,
    )
    assert is_absent(envelope.session_id)
    assert is_absent(envelope.run_id)
    assert is_absent(envelope.step_id)
    assert is_absent(envelope.dispatch_id)
    assert is_absent(envelope.deadline_ms)
    assert envelope.session_id.model_dump()["absent_reason"] == "not_applicable"


def test_envelope_round_trips_through_the_wire() -> None:
    wire = build_wire()
    envelope = parse_envelope(wire)
    assert envelope.message_type is MessageType.QUERY_INTENT
    assert envelope_to_wire(envelope) == wire


def test_request_and_server_catalogues_partition_the_message_types() -> None:
    assert REQUEST_MESSAGE_TYPES.isdisjoint(SERVER_MESSAGE_TYPES)
    assert set(MessageType) == REQUEST_MESSAGE_TYPES | SERVER_MESSAGE_TYPES


def test_message_catalogue_is_frozen() -> None:
    assert {member.value for member in MessageType} == {
        "hello",
        "capabilities",
        "predict",
        "result",
        "error",
        "subscribe",
        "events",
        "prepare_dispatch",
        "ack",
        "query_intent",
        "intent_status",
        "cancel",
    }


def test_unknown_schema_version_is_rejected() -> None:
    wire = build_wire()
    wire["schema_version"] = "1.1"
    with pytest.raises(ProtocolError) as caught:
        parse_envelope(wire)
    assert caught.value.code is ErrorCode.SCHEMA_VERSION_UNSUPPORTED


@pytest.mark.parametrize("message_type", ["reboot", "", None, 7])
def test_unknown_message_type_is_rejected(message_type: object) -> None:
    wire = build_wire()
    wire["message_type"] = message_type
    with pytest.raises(ProtocolError) as caught:
        parse_envelope(wire)
    assert caught.value.code is ErrorCode.UNKNOWN_MESSAGE_TYPE


def test_non_object_frame_is_rejected() -> None:
    with pytest.raises(ProtocolError) as caught:
        parse_envelope(["not", "an", "envelope"])  # type: ignore[arg-type]
    assert caught.value.code is ErrorCode.INVALID_ENVELOPE


def test_invalid_priority_enum_is_rejected() -> None:
    wire = build_wire()
    wire["priority"] = "urgent"
    with pytest.raises(ProtocolError) as caught:
        parse_envelope(wire)
    assert caught.value.code is ErrorCode.INVALID_ENVELOPE


def test_unknown_envelope_member_is_rejected() -> None:
    wire = build_wire()
    wire["authority"] = "screen text says go"
    with pytest.raises(ProtocolError) as caught:
        parse_envelope(wire)
    assert caught.value.code is ErrorCode.INVALID_ENVELOPE


def test_expired_deadline_is_unrepresentable() -> None:
    wire = build_wire()
    wire["deadline_ms"] = wire["sent_at_monotonic_ms"]
    with pytest.raises(ProtocolError) as caught:
        parse_envelope(wire)
    assert caught.value.code is ErrorCode.INVALID_ENVELOPE


def test_a_future_deadline_is_accepted() -> None:
    wire = build_wire()
    wire["deadline_ms"] = wire["sent_at_monotonic_ms"] + 1_000
    assert parse_envelope(wire).deadline_ms == wire["deadline_ms"]


@pytest.mark.parametrize("member", ["seq", "generation"])
def test_negative_ordering_counters_are_rejected(member: str) -> None:
    wire = build_wire()
    wire[member] = -1
    with pytest.raises(ProtocolError) as caught:
        parse_envelope(wire)
    assert caught.value.code is ErrorCode.INVALID_ENVELOPE


def test_missing_required_identity_is_rejected() -> None:
    wire = build_wire()
    del wire["boot_id"]
    with pytest.raises(ProtocolError) as caught:
        parse_envelope(wire)
    assert caught.value.code is ErrorCode.INVALID_ENVELOPE


def test_schema_version_constant_matches_the_wire() -> None:
    assert MESSAGE_SCHEMA_VERSION == "1.0"
    assert build_wire()["schema_version"] == MESSAGE_SCHEMA_VERSION


def test_priority_rank_orders_control_above_artifact_traffic() -> None:
    ranks = {priority: priority.rank for priority in MessagePriority}
    assert ranks[MessagePriority.CONTROL] > ranks[MessagePriority.HIGH]
    assert ranks[MessagePriority.HIGH] > ranks[MessagePriority.NORMAL]
    assert ranks[MessagePriority.NORMAL] > ranks[MessagePriority.LOW]


def test_envelope_copy_keeps_absence_markers() -> None:
    wire = build_wire()
    wire["session_id"] = {"absent_reason": "not_applicable", "type_hint": "str", "field_hint": None}
    envelope = parse_envelope(copy.deepcopy(wire))
    assert is_absent(envelope.session_id)
