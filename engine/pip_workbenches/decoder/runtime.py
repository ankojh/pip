"""Small adapters that read next-token logits from M5·3 session/backends.

This module deliberately does not own sessions, caches or model identities. It
only reads bounded M5·3 tensor handles (releasing every handle it creates) or
calls the deterministic reference backend's forward pass for read-only logits.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from pip_workbenches.session.identity import ResearchModelIdentity
from pip_workbenches.session.reference_backend import ReferenceTransformer
from pip_workbenches.session.session import ModelSession

LogitSource = ModelSession | ReferenceTransformer


@runtime_checkable
class CapabilitySource(Protocol):
    """Read-only capability report surface shared by sessions/backends."""

    @property
    def identity(self) -> ResearchModelIdentity | None: ...


def identity_of(source: LogitSource) -> ResearchModelIdentity:
    """Exact pinned identity of a session or reference backend."""

    if isinstance(source, ModelSession):
        return source.identity
    return source.identity


def vocab_size_of(source: LogitSource) -> int:
    """Vocabulary size derived from the source's pinned backend config."""

    if isinstance(source, ModelSession):
        return int(source.backend.config.vocab_size)
    return int(source.config.vocab_size)


def eos_token_id_of(source: LogitSource) -> int:
    """EOS token id from the source tokenizer/backend."""

    if isinstance(source, ModelSession):
        return int(source.backend.tokenizer.eos_token_id)
    return int(source.tokenizer.eos_token_id)


def forward_next_token_logits(
    source: LogitSource,
    token_ids: Sequence[int],
    *,
    on_forward: Callable[[LogitSource], None] | None = None,
) -> npt.NDArray[np.float64]:
    """Run one real forward pass and return the final position's raw logits.

    With a :class:`ModelSession` the raw logits stay behind bounded private
    handles; this helper reads a private copy and releases every handle it owns.
    The returned vector has explicit vocabulary axis ``vocab`` (1-D).
    """

    tokens = tuple(int(token) for token in token_ids)
    if not tokens:
        raise ValueError("token_ids must be non-empty")
    if isinstance(source, ModelSession):
        session_result = source.forward(tokens)
        try:
            raw = source.read_tensor(session_result.raw_logits_handle, copy=True)
        finally:
            source.release_handle(session_result.raw_logits_handle)
            source.release_handle(session_result.constrained_logits_handle)
            for handle in session_result.tap_handles.values():
                source.release_handle(handle)
        logits = np.asarray(raw[0, -1, :], dtype=np.float64)
    else:
        backend_result = source.forward(tokens)
        logits = np.asarray(backend_result.raw_logits[0, -1, :], dtype=np.float64)
    if on_forward is not None:
        on_forward(source)
    return np.array(logits, copy=True)


def forward_raw_logits_matrix(
    source: LogitSource,
    token_ids: Sequence[int],
    *,
    on_forward: Callable[[LogitSource], None] | None = None,
) -> npt.NDArray[np.float64]:
    """Return raw logits for every position with explicit axes (seq, vocab)."""

    tokens = tuple(int(token) for token in token_ids)
    if not tokens:
        raise ValueError("token_ids must be non-empty")
    if isinstance(source, ModelSession):
        session_result = source.forward(tokens)
        try:
            raw = source.read_tensor(session_result.raw_logits_handle, copy=True)
        finally:
            source.release_handle(session_result.raw_logits_handle)
            source.release_handle(session_result.constrained_logits_handle)
            for handle in session_result.tap_handles.values():
                source.release_handle(handle)
        logits = np.asarray(raw[0, :, :], dtype=np.float64)
    else:
        backend_result = source.forward(tokens)
        logits = np.asarray(backend_result.raw_logits[0, :, :], dtype=np.float64)
    if on_forward is not None:
        on_forward(source)
    return np.array(logits, copy=True)


__all__ = [
    "CapabilitySource",
    "LogitSource",
    "eos_token_id_of",
    "forward_next_token_logits",
    "forward_raw_logits_matrix",
    "identity_of",
    "vocab_size_of",
]
