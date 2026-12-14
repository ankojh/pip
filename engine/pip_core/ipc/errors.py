"""Typed protocol failures shared by the framing, session and control layers.

Every failure carries an :class:`ErrorCode` that can be put on the wire in an
``error`` message. Nothing here retries an effect: a rejected dispatch stays
rejected and a lost acknowledgement becomes an unresolved intent.
"""

from __future__ import annotations

from enum import StrEnum


class ErrorCode(StrEnum):
    """Frozen wire error catalogue."""

    SCHEMA_VERSION_UNSUPPORTED = "schema_version_unsupported"
    UNKNOWN_MESSAGE_TYPE = "unknown_message_type"
    INVALID_ENVELOPE = "invalid_envelope"
    MALFORMED_PAYLOAD = "malformed_payload"
    EXPIRED_DEADLINE = "expired_deadline"
    DUPLICATE_REQUEST_ID = "duplicate_request_id"
    DUPLICATE_DISPATCH_ID = "duplicate_dispatch_id"
    NON_MONOTONIC_SEQ = "non_monotonic_seq"
    STALE_BOOT_ID = "stale_boot_id"
    STALE_SESSION_ID = "stale_session_id"
    STALE_GENERATION = "stale_generation"
    SESSION_NOT_NEGOTIATED = "session_not_negotiated"
    ALREADY_NEGOTIATED = "already_negotiated"
    FRAME_TOO_LARGE = "frame_too_large"
    BACKPRESSURE_REJECTED = "backpressure_rejected"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    UNKNOWN_DISPATCH_ID = "unknown_dispatch_id"
    CANCELLED = "cancelled"
    INTERNAL_ERROR = "internal_error"


class ProtocolError(Exception):
    """A typed protocol rejection that maps 1:1 onto an ``error`` message."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        retryable: bool = False,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.detail = detail

    def as_dict(self) -> dict[str, object]:
        """Serialize for the ``error`` payload; absent detail stays absent."""

        payload: dict[str, object] = {
            "code": self.code.value,
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.detail is not None:
            payload["detail"] = self.detail
        return payload


class BackpressureError(Exception):
    """A bounded queue refused an item; the caller must not silently drop work."""

    def __init__(self, queue: str, reason: str) -> None:
        super().__init__(f"{queue}: {reason}")
        self.queue = queue
        self.reason = reason

    def as_protocol_error(self) -> ProtocolError:
        """Expose backpressure as a retryable protocol rejection."""

        return ProtocolError(
            ErrorCode.BACKPRESSURE_REJECTED,
            f"queue {self.queue!r} is full",
            retryable=True,
            detail=self.reason,
        )


__all__ = ["BackpressureError", "ErrorCode", "ProtocolError"]
