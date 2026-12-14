"""Length-prefixed JSON framing over a private Unix-domain socket.

Wire form: a 4-byte big-endian unsigned length followed by that many UTF-8 JSON
bytes. The length is checked against a hard cap *before* the body is read, so a
hostile or corrupt peer cannot make either side allocate an unbounded buffer.
"""

from __future__ import annotations

import json
import socket
import struct
from collections.abc import Mapping
from typing import Any

MAX_FRAME_BYTES = 1024 * 1024
"""Hard cap for one control frame (1 MiB). Artifact bytes never travel in frames."""

HEADER_SIZE = 4
_HEADER = struct.Struct(">I")


class FrameError(Exception):
    """Base class for framing failures."""


class FrameTooLargeError(FrameError):
    """A frame header or encoded body exceeded the negotiated hard cap."""

    def __init__(self, size: int, limit: int) -> None:
        super().__init__(f"frame of {size} bytes exceeds the {limit}-byte cap")
        self.size = size
        self.limit = limit


class MalformedFrameError(FrameError):
    """A frame was empty, truncated, or not a JSON object."""


class FrameEOFError(FrameError):
    """The peer closed the connection between frames."""


def encode_frame(message: Mapping[str, Any], *, max_frame_bytes: int = MAX_FRAME_BYTES) -> bytes:
    """Encode one message as a length-prefixed UTF-8 JSON frame.

    ``allow_nan=False`` keeps the wire strictly valid JSON so the Swift codec can
    always decode what Python produced.
    """

    if max_frame_bytes <= 0:
        raise ValueError("max_frame_bytes must be positive")
    try:
        body = json.dumps(message, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise MalformedFrameError(f"message is not JSON-serializable: {exc}") from exc
    if len(body) > max_frame_bytes:
        raise FrameTooLargeError(len(body), max_frame_bytes)
    return _HEADER.pack(len(body)) + body


def decode_frame_body(body: bytes) -> dict[str, Any]:
    """Decode a frame body that has already been length-checked."""

    if not body:
        raise MalformedFrameError("empty frame body")
    try:
        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MalformedFrameError(f"frame body is not UTF-8 JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise MalformedFrameError(
            f"frame body must be a JSON object, got {type(decoded).__name__}"
        )
    return decoded


def recv_exact(sock: socket.socket, size: int) -> bytes:
    """Read exactly ``size`` bytes or raise :class:`FrameEOFError`."""

    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise FrameEOFError(f"connection closed with {remaining} of {size} bytes unread")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(sock: socket.socket, *, max_frame_bytes: int = MAX_FRAME_BYTES) -> dict[str, Any]:
    """Read and decode one frame, rejecting an oversized length before reading it."""

    header = recv_exact(sock, HEADER_SIZE)
    (length,) = _HEADER.unpack(header)
    if length == 0:
        raise MalformedFrameError("frame declares a zero-length body")
    if length > max_frame_bytes:
        raise FrameTooLargeError(length, max_frame_bytes)
    return decode_frame_body(recv_exact(sock, length))


def write_frame(sock: socket.socket, message: Mapping[str, Any], *, max_frame_bytes: int) -> int:
    """Encode and send one frame; returns the encoded byte count."""

    data = encode_frame(message, max_frame_bytes=max_frame_bytes)
    sock.sendall(data)
    return len(data)


class FrameDecoder:
    """Incremental decoder for a byte stream, enforcing the same hard cap.

    Used by tests and by any transport that hands over chunks instead of a socket;
    the buffered bytes never exceed ``max_frame_bytes + HEADER_SIZE``.
    """

    def __init__(self, *, max_frame_bytes: int = MAX_FRAME_BYTES) -> None:
        self._max = max_frame_bytes
        self._buffer = bytearray()

    @property
    def buffered_bytes(self) -> int:
        """Bytes currently held awaiting a complete frame."""

        return len(self._buffer)

    def feed(self, chunk: bytes) -> list[dict[str, Any]]:
        """Append ``chunk`` and return every frame it completed."""

        self._buffer.extend(chunk)
        frames: list[dict[str, Any]] = []
        while True:
            if len(self._buffer) < HEADER_SIZE:
                return frames
            (length,) = _HEADER.unpack(bytes(self._buffer[:HEADER_SIZE]))
            if length == 0:
                raise MalformedFrameError("frame declares a zero-length body")
            if length > self._max:
                raise FrameTooLargeError(length, self._max)
            end = HEADER_SIZE + length
            if len(self._buffer) < end:
                return frames
            body = bytes(self._buffer[HEADER_SIZE:end])
            del self._buffer[:end]
            frames.append(decode_frame_body(body))


__all__ = [
    "HEADER_SIZE",
    "MAX_FRAME_BYTES",
    "FrameDecoder",
    "FrameEOFError",
    "FrameError",
    "FrameTooLargeError",
    "MalformedFrameError",
    "decode_frame_body",
    "encode_frame",
    "read_frame",
    "recv_exact",
    "write_frame",
]
