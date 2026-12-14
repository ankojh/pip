"""Length-prefixed JSON framing tests, including hostile length headers."""

from __future__ import annotations

import json
import socket
import struct

import pytest

from pip_core.ipc.framing import (
    HEADER_SIZE,
    MAX_FRAME_BYTES,
    FrameDecoder,
    FrameEOFError,
    FrameTooLargeError,
    MalformedFrameError,
    decode_frame_body,
    encode_frame,
    read_frame,
    write_frame,
)


def _header(length: int) -> bytes:
    return struct.pack(">I", length)


def test_encode_decode_round_trip() -> None:
    message = {"schema_version": "1.0", "message_type": "hello", "payload": {"n": 1}}
    frame = encode_frame(message)
    length = struct.unpack(">I", frame[:HEADER_SIZE])[0]
    assert length == len(frame) - HEADER_SIZE
    assert decode_frame_body(frame[HEADER_SIZE:]) == message


def test_frame_carries_no_whitespace_between_members() -> None:
    frame = encode_frame({"a": 1, "b": 2})
    assert b'{"a":1,"b":2}' in frame


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ({"x": float("nan")}, "NaN is not valid JSON"),
        ({"x": object()}, "objects are not JSON"),
        ({"x": {1, 2}}, "sets are not JSON"),
    ],
)
def test_encoder_rejects_non_json_messages(message: dict[str, object], reason: str) -> None:
    with pytest.raises(MalformedFrameError):
        encode_frame(message)


def test_encoder_rejects_a_non_positive_cap() -> None:
    with pytest.raises(ValueError):
        encode_frame({"a": 1}, max_frame_bytes=0)


def test_encoder_rejects_an_oversized_body() -> None:
    with pytest.raises(FrameTooLargeError) as caught:
        encode_frame({"pad": "x" * 512}, max_frame_bytes=64)
    assert caught.value.size > caught.value.limit


def test_read_frame_reads_a_whole_message() -> None:
    left, right = socket.socketpair()
    try:
        write_frame(left, {"hello": "world"}, max_frame_bytes=MAX_FRAME_BYTES)
        assert read_frame(right, max_frame_bytes=MAX_FRAME_BYTES) == {"hello": "world"}
    finally:
        left.close()
        right.close()


def test_read_frame_rejects_an_oversized_length_before_reading_the_body() -> None:
    left, right = socket.socketpair()
    try:
        left.sendall(_header(MAX_FRAME_BYTES + 1))
        with pytest.raises(FrameTooLargeError):
            read_frame(right, max_frame_bytes=MAX_FRAME_BYTES)
        # No body was ever written, so a reader that consumed the body would hang
        # or see EOF instead of the typed size rejection above.
    finally:
        left.close()
        right.close()


def test_read_frame_rejects_a_zero_length_body() -> None:
    left, right = socket.socketpair()
    try:
        left.sendall(_header(0))
        with pytest.raises(MalformedFrameError):
            read_frame(right)
    finally:
        left.close()
        right.close()


def test_read_frame_reports_a_truncated_body() -> None:
    left, right = socket.socketpair()
    try:
        left.sendall(_header(10) + b'{"a":')
        left.shutdown(socket.SHUT_WR)
        with pytest.raises(FrameEOFError):
            read_frame(right)
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (b"[]", "a JSON array is not an envelope"),
        (b"not json", "garbage is not JSON"),
        (b"\xff\xfe", "invalid UTF-8"),
        (b"", "empty body"),
    ],
)
def test_decode_frame_body_rejects_non_objects(body: bytes, reason: str) -> None:
    with pytest.raises(MalformedFrameError):
        decode_frame_body(body)


def test_incremental_decoder_waits_for_a_complete_frame() -> None:
    decoder = FrameDecoder(max_frame_bytes=1024)
    frame = encode_frame({"a": 1})
    for byte in frame[:-1]:
        assert decoder.feed(bytes([byte])) == []
    assert decoder.buffered_bytes == len(frame) - 1
    assert decoder.feed(frame[-1:]) == [{"a": 1}]
    assert decoder.buffered_bytes == 0


def test_incremental_decoder_returns_every_completed_frame() -> None:
    decoder = FrameDecoder(max_frame_bytes=1024)
    payload = encode_frame({"a": 1}) + encode_frame({"b": 2})
    assert decoder.feed(payload) == [{"a": 1}, {"b": 2}]


def test_incremental_decoder_rejects_an_oversized_declared_length() -> None:
    decoder = FrameDecoder(max_frame_bytes=64)
    with pytest.raises(FrameTooLargeError):
        decoder.feed(_header(65))


def test_incremental_decoder_never_buffers_past_the_cap() -> None:
    decoder = FrameDecoder(max_frame_bytes=16)
    decoder.feed(_header(16) + b"{abc")
    assert decoder.buffered_bytes <= 16 + HEADER_SIZE


def test_decoded_json_is_exactly_the_wire_shape() -> None:
    message = {"absent": {"absent_reason": "expired"}, "n": [1, None]}
    assert json.loads(encode_frame(message)[HEADER_SIZE:]) == message
