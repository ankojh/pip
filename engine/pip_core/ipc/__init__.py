"""Private versioned IPC between the local Python engine and the native shell.

Public surface: framing, envelope/message catalogue, session negotiation, bounded
queues, the dispatch ledger and the control plane. Import specific modules for the
server/client; this package re-exports the contract types downstream milestones
consume.
"""

from __future__ import annotations

from pip_core.ipc.control import (
    SERVER_VERSION,
    ControlPlane,
    PredictionHandler,
    capabilities_with_predictor,
    default_capabilities,
)
from pip_core.ipc.dispatch import (
    DEFAULT_ACK_DEADLINE_MS,
    DispatchLedger,
    DispatchRecord,
    NativeTransport,
    UnboundNativeTransport,
)
from pip_core.ipc.envelope import (
    MESSAGE_SCHEMA_VERSION,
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
    FrameDecoder,
    FrameTooLargeError,
    MalformedFrameError,
    encode_frame,
    read_frame,
)
from pip_core.ipc.messages import (
    PAYLOAD_MODELS,
    CapabilitiesPayload,
    Capability,
    HelloPayload,
    IntentStatusPayload,
    PredictPayload,
    ResultPayload,
    StepTimings,
    parse_payload,
)
from pip_core.ipc.queues import (
    BoundedQueue,
    QueuePolicy,
    make_artifact_queue,
    make_control_queue,
)
from pip_core.ipc.session import Negotiation, SessionState, monotonic_ms

__all__ = [
    "DEFAULT_ACK_DEADLINE_MS",
    "MAX_FRAME_BYTES",
    "MESSAGE_SCHEMA_VERSION",
    "PAYLOAD_MODELS",
    "SERVER_VERSION",
    "BackpressureError",
    "BoundedQueue",
    "CapabilitiesPayload",
    "Capability",
    "ControlPlane",
    "DispatchLedger",
    "DispatchRecord",
    "Envelope",
    "ErrorCode",
    "FrameDecoder",
    "FrameTooLargeError",
    "HelloPayload",
    "IntentStatusPayload",
    "MalformedFrameError",
    "MessagePriority",
    "MessageType",
    "NativeTransport",
    "Negotiation",
    "PredictPayload",
    "PredictionHandler",
    "ProtocolError",
    "QueuePolicy",
    "ResultPayload",
    "SessionState",
    "StepTimings",
    "UnboundNativeTransport",
    "capabilities_with_predictor",
    "default_capabilities",
    "encode_frame",
    "envelope_to_wire",
    "make_artifact_queue",
    "make_control_queue",
    "make_envelope",
    "monotonic_ms",
    "parse_envelope",
    "parse_payload",
    "read_frame",
]
