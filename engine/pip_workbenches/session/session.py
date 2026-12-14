"""Shared research model sessions, cache binding, locking and handle ownership (M5·3).

A :class:`ModelSession` is the single-owner runtime for a cloned research
backend. It pins model/tokenizer/template identity, binds every KV prefix to an
immutable :class:`CacheBindingKey`, fails loudly on stale session/adapter or
mismatched-intervention cache reuse, invalidates affected KV suffixes on consumer
token edits, exposes bounded private tensor handles instead of raw IPC tensors,
and manages adapter/checkpoint/baseline reset and gradient-context lifecycle.

All session work runs under an isolated predict-only L4 capability boundary: no
session or manager ever holds a native desktop actuator handle.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_core.store.evidence import monotonic_ms
from pip_workbenches.agent.isolation import (
    L4_ISOLATION_BADGE,
    L4CapabilityBoundary,
)
from pip_workbenches.session.handles import (
    HandleLifetime,
    TensorHandle,
    TensorHandleStore,
)
from pip_workbenches.session.identity import ResearchDtype, ResearchModelIdentity
from pip_workbenches.session.probes import (
    CapabilityProbeReport,
    CapabilityProbeSuite,
    ResearchCapability,
)
from pip_workbenches.session.reference_backend import (
    ActivationEdit,
    AdapterSpec,
    BoolArray,
    CheckpointManifest,
    FloatArray,
    ForwardResult,
    GradientContext,
    GradientResult,
    KVCacheState,
    LoRAAdapter,
    ReferenceTransformer,
    TokenConstraint,
    canonical_sha256,
)
from pip_workbenches.session.reference_backend import (
    intervention_signature as compute_intervention_signature,
)

SESSION_API_VERSION: Final = "m5.3.model-session.v1"
HEX_SHA256: Final = r"^[0-9a-f]{64}$"
DEFAULT_MAX_CACHED_PREFIXES: Final = 32


class SessionError(RuntimeError):
    """Base error for model-session contract failures."""


class SessionClosedError(SessionError):
    """A session operation was attempted after the session was closed."""


class StaleCacheBindingError(SessionError):
    """A KV prefix cache was reused with stale or mismatched binding fields."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "stale_cache_binding",
        cache_id: str | None = None,
        mismatched_fields: tuple[str, ...] = (),
        expected: CacheBindingKey | None = None,
        actual: CacheBindingKey | None = None,
    ) -> None:
        self.reason = reason
        self.cache_id = cache_id
        self.mismatched_fields = mismatched_fields
        self.expected = expected
        self.actual = actual
        super().__init__(message)

    def to_dict(self) -> dict[str, object]:
        """JSON-safe failure description."""

        return {
            "error_code": "stale_cache_binding",
            "reason": self.reason,
            "cache_id": self.cache_id,
            "mismatched_fields": list(self.mismatched_fields),
            "message": str(self),
        }


class SessionBackendMismatchError(SessionError):
    """A checkpoint or backend cannot be loaded into this session."""


class SessionLockTimeoutError(SessionError):
    """Timed out waiting to acquire a shared session lock."""


class SessionLockCancelledError(SessionError):
    """Waiting for a shared session lock was cancelled."""


class SessionNotFoundError(SessionError):
    """Unknown session id."""


class GradientContextLifecycleError(SessionError):
    """Gradient context opened/closed/used out of order."""


def hash_token_ids(token_ids: Sequence[int]) -> str:
    """Canonical SHA-256 of an ordered input token-ID sequence."""

    return canonical_sha256({"token_ids": [int(token) for token in token_ids]})


class CacheBindingKey(StrictModel):
    """Immutable composite binding for every cached KV prefix/state.

    A cache is valid only when model, checkpoint hash, tokenizer, template,
    input token hash, positions, adapter id/hash, intervention signature, backend
    and dtype all match exactly.
    """

    model_id: str = Field(min_length=1, max_length=200)
    checkpoint_hash: str = Field(pattern=HEX_SHA256)
    tokenizer_id: str = Field(min_length=1, max_length=128)
    template_hash: str = Field(pattern=HEX_SHA256)
    input_token_ids_hash: str = Field(pattern=HEX_SHA256)
    positions: tuple[int, ...] = Field(max_length=1_000_000)
    adapter_id: str | None = Field(default=None, min_length=1, max_length=256)
    adapter_hash: str | None = Field(default=None, pattern=HEX_SHA256)
    intervention_signature: str = Field(min_length=1, max_length=256)
    backend_id: str = Field(min_length=1, max_length=128)
    dtype: ResearchDtype

    @model_validator(mode="after")
    def _binding_is_consistent(self) -> Self:
        if (self.adapter_id is None) != (self.adapter_hash is None):
            raise ValueError("adapter_id and adapter_hash must both be set or both be None")
        if any(pos < 0 for pos in self.positions):
            raise ValueError("cache binding positions must be non-negative")
        if tuple(sorted(set(self.positions))) != self.positions:
            raise ValueError("cache binding positions must be strictly increasing")
        return self

    @property
    def binding_sha256(self) -> str:
        """Canonical digest of the entire binding key."""

        return canonical_sha256(self.model_dump(mode="json"))

    def mismatched_fields(self, other: CacheBindingKey) -> tuple[str, ...]:
        """Names of fields that differ between two binding keys."""

        left = self.model_dump()
        right = other.model_dump()
        return tuple(
            field_name
            for field_name in sorted(left)
            if left[field_name] != right[field_name]
        )

    def descriptor(self) -> dict[str, object]:
        """JSON-safe descriptor."""

        return self.model_dump(mode="json")


class PrefixState(StrictModel):
    """Metadata for one live bound KV prefix/cache state (no raw tensors)."""

    session_id: str = Field(min_length=1, max_length=128)
    cache_id: str = Field(min_length=1, max_length=128)
    binding: CacheBindingKey
    seq_len: int = Field(ge=0)
    token_ids: tuple[int, ...] = Field(default=(), max_length=1_000_000)
    positions: tuple[int, ...] = Field(default=(), max_length=1_000_000)
    kv_digest: str = Field(pattern=HEX_SHA256)
    kv_byte_size: int = Field(ge=0)
    generation: int = Field(ge=0)
    epoch: int = Field(ge=0)

    @model_validator(mode="after")
    def _prefix_lengths_match(self) -> Self:
        if len(self.binding.positions) != self.seq_len:
            raise ValueError("prefix seq_len disagrees with binding positions")
        if len(self.token_ids) != self.seq_len:
            raise ValueError("prefix token_ids length disagrees with seq_len")
        if self.positions != self.binding.positions:
            raise ValueError("prefix positions disagree with binding positions")
        return self

    def descriptor(self) -> dict[str, object]:
        """JSON-safe descriptor."""

        return self.model_dump(mode="json")


class InvalidationResult(StrictModel):
    """Result of consumer token-edit suffix invalidation."""

    session_id: str
    cache_id: str | None = None
    edited_position: int = Field(ge=0)
    surviving_prefix_length: int = Field(ge=0)
    recompute_from_index: int = Field(ge=0)
    generation: int = Field(ge=0)
    epoch: int = Field(ge=0)
    truncated: bool
    dropped: bool
    truncated_cache_ids: tuple[str, ...] = ()
    dropped_cache_ids: tuple[str, ...] = ()
    detail: str = Field(min_length=1, max_length=1_000)


class SessionForwardResult:
    """Forward result whose raw tensors live behind bounded private handles."""

    __slots__ = (
        "adapter_ids",
        "binding",
        "cache_id",
        "cache_seq_len",
        "constrained_logits_handle",
        "constraint_applied",
        "epoch",
        "generation",
        "positions",
        "raw_logits_handle",
        "session_id",
        "tap_handles",
    )

    def __init__(
        self,
        *,
        session_id: str,
        generation: int,
        epoch: int,
        binding: CacheBindingKey | None,
        raw_logits_handle: TensorHandle,
        constrained_logits_handle: TensorHandle,
        tap_handles: Mapping[str, TensorHandle],
        positions: tuple[int, ...],
        constraint_applied: bool,
        cache_id: str | None,
        cache_seq_len: int,
        adapter_ids: tuple[str, ...],
    ) -> None:
        self.session_id = session_id
        self.generation = generation
        self.epoch = epoch
        self.binding = binding
        self.raw_logits_handle = raw_logits_handle
        self.constrained_logits_handle = constrained_logits_handle
        self.tap_handles = dict(tap_handles)
        self.positions = positions
        self.constraint_applied = constraint_applied
        self.cache_id = cache_id
        self.cache_seq_len = cache_seq_len
        self.adapter_ids = adapter_ids

    @property
    def logits_handle(self) -> TensorHandle:
        """Effective (constrained when applied) logits handle."""

        return self.constrained_logits_handle

    def handle_for(self, site: str) -> TensorHandle:
        """Tap handle by named activation site."""

        if site not in self.tap_handles:
            raise KeyError(f"no tap handle for site {site!r}")
        return self.tap_handles[site]

    def descriptor(self) -> dict[str, object]:
        """JSON-safe metadata only; raw tensors never cross this descriptor."""

        return {
            "session_id": self.session_id,
            "generation": self.generation,
            "epoch": self.epoch,
            "binding": self.binding.descriptor() if self.binding is not None else None,
            "raw_logits_handle": self.raw_logits_handle.descriptor(),
            "constrained_logits_handle": self.constrained_logits_handle.descriptor(),
            "tap_handles": {
                site: handle.descriptor() for site, handle in self.tap_handles.items()
            },
            "positions": list(self.positions),
            "constraint_applied": self.constraint_applied,
            "cache_id": self.cache_id,
            "cache_seq_len": self.cache_seq_len,
            "adapter_ids": list(self.adapter_ids),
        }


@dataclass
class _BoundCache:
    cache_id: str
    binding: CacheBindingKey
    cache: KVCacheState | None
    token_ids: tuple[int, ...]
    positions: tuple[int, ...]
    intervention_signature: str
    adapter_id: str | None
    adapter_hash: str | None
    generation_at_bind: int
    stale: bool = False
    stale_reason: str = ""


class FairReentrantLock:
    """Reentrant FIFO-fair lock with timeout and cancellation-safe acquire."""

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.Lock())
        self._owner: int | None = None
        self._depth = 0
        self._waiters: list[int] = []

    @property
    def owner_thread_id(self) -> int | None:
        """Thread id currently owning the lock, if any."""

        with self._condition:
            return self._owner

    @property
    def depth(self) -> int:
        """Reentrant acquisition depth."""

        with self._condition:
            return self._depth

    @property
    def waiter_count(self) -> int:
        """Number of waiters currently queued in FIFO order."""

        with self._condition:
            return len(self._waiters)

    @property
    def is_locked(self) -> bool:
        """Whether the lock is held by any thread."""

        with self._condition:
            return self._owner is not None

    def acquire(
        self,
        *,
        timeout_s: float | None = None,
        cancel_event: threading.Event | None = None,
        label: str = "session lock",
    ) -> bool:
        """Acquire reentrantly, honoring timeout and a cancellation event."""

        if timeout_s is not None and timeout_s < 0:
            raise ValueError("timeout_s must be non-negative")
        ident = threading.get_ident()
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._condition:
            if self._owner == ident:
                self._depth += 1
                return True
            if cancel_event is not None and cancel_event.is_set():
                raise SessionLockCancelledError(f"{label} acquire cancelled before waiting")
            self._waiters.append(ident)
            try:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise SessionLockCancelledError(f"{label} acquire cancelled")
                    now = time.monotonic()
                    if deadline is not None and now >= deadline:
                        raise SessionLockTimeoutError(
                            f"timed out after {timeout_s} s waiting for {label}"
                        )
                    if (
                        self._owner is None
                        and self._waiters
                        and self._waiters[0] == ident
                    ):
                        self._waiters.pop(0)
                        self._owner = ident
                        self._depth = 1
                        return True
                    wait_seconds = 0.05
                    if deadline is not None:
                        remaining = deadline - now
                        if remaining <= 0:
                            continue
                        wait_seconds = min(wait_seconds, remaining)
                    self._condition.wait(timeout=wait_seconds)
            except BaseException:
                with suppress(ValueError):
                    self._waiters.remove(ident)
                self._condition.notify_all()
                raise

    def release(self) -> None:
        """Release one reentrant level."""

        ident = threading.get_ident()
        with self._condition:
            if self._owner != ident:
                raise RuntimeError("cannot release a session lock not owned by this thread")
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
                self._condition.notify_all()

    @contextmanager
    def locked(
        self,
        *,
        timeout_s: float | None = None,
        cancel_event: threading.Event | None = None,
        label: str = "session lock",
    ) -> Iterator[None]:
        """Context-manager acquire/release."""

        self.acquire(timeout_s=timeout_s, cancel_event=cancel_event, label=label)
        try:
            yield
        finally:
            self.release()


def _axes_for_site(site: str) -> tuple[str, ...]:
    if site.endswith(".attn_pattern"):
        return ("batch", "heads", "query", "key")
    return ("batch", "seq", "d_model")


class ModelSession:
    """Single-owner shared research session with bound KV caches and handles."""

    def __init__(
        self,
        *,
        manager: ModelSessionManager,
        session_id: str,
        backend: ReferenceTransformer,
        capability_report: CapabilityProbeReport,
        tensor_store: TensorHandleStore,
        lock: FairReentrantLock,
        clock: Callable[[], int] = monotonic_ms,
        max_cached_prefixes: int = DEFAULT_MAX_CACHED_PREFIXES,
        boundary: L4CapabilityBoundary | None = None,
    ) -> None:
        self._manager = manager
        self._session_id = session_id
        self._backend = backend
        self._capability_report = capability_report
        self._tensor_store = tensor_store
        self._lock = lock
        self._clock = clock
        self._max_cached_prefixes = max_cached_prefixes
        self._boundary = (
            boundary if boundary is not None else L4CapabilityBoundary.zero_live_input()
        )
        self._boundary.assert_no_live_handle()
        self._boundary.require_pure_action("predict_only")
        self._generation = 0
        self._caches: OrderedDict[str, _BoundCache] = OrderedDict()
        self._closed = False
        self._active_gradient_context: SessionGradientContext | None = None

    @property
    def session_id(self) -> str:
        """Stable session identifier."""

        return self._session_id

    @property
    def boundary(self) -> L4CapabilityBoundary:
        """Isolated L4 capability boundary (zero live actuators)."""

        return self._boundary

    @property
    def execution_mode(self) -> Literal["predict_only_isolated"]:
        """Always the isolated predict-only execution mode."""

        return self._boundary.execution_mode

    @property
    def has_live_actuator(self) -> Literal[False]:
        """Always ``False``; sessions never hold a desktop actuator handle."""

        return self._boundary.has_live_actuator

    @property
    def badge(self) -> str:
        """Permanent L4 isolation badge."""

        return L4_ISOLATION_BADGE

    @property
    def backend(self) -> ReferenceTransformer:
        """This session's isolated cloned backend instance."""

        return self._backend

    @property
    def identity(self) -> ResearchModelIdentity:
        """Current exact backend/checkpoint identity."""

        return self._backend.identity

    @property
    def capability_report(self) -> CapabilityProbeReport:
        """Empirical capability report gating operations on this session."""

        return self._capability_report

    @property
    def generation(self) -> int:
        """Monotonic session generation bumped by edits/adapters/resets."""

        return self._generation

    @property
    def epoch(self) -> int:
        """Alias of :attr:`generation` (both advance on every invalidation)."""

        return self._generation

    @property
    def closed(self) -> bool:
        """Whether the session was closed."""

        return self._closed

    @property
    def tensor_store(self) -> TensorHandleStore:
        """Bounded private tensor store owning session handles."""

        return self._tensor_store

    def isolation_descriptor(self) -> dict[str, object]:
        """JSON-safe L4 isolation descriptor for evidence/UI."""

        descriptor: dict[str, object] = {
            str(key): value for key, value in self._boundary.descriptor().items()
        }
        descriptor["session_id"] = self._session_id
        descriptor["badge"] = self.badge
        return descriptor

    def require_pure_action(self, action: str) -> str:
        """Validate a pure L4 action within the isolated capability boundary."""

        return self._boundary.require_pure_action(action)

    def _require_open(self) -> None:
        if self._closed:
            raise SessionClosedError(f"session {self._session_id!r} is closed")

    def _require_no_gradient_context(self, action: str) -> None:
        if self._active_gradient_context is not None and not self._active_gradient_context.closed:
            raise GradientContextLifecycleError(
                f"cannot {action} while a gradient context is active; close it first"
            )

    def require_capability(
        self, capability: ResearchCapability, *, operation: str | None = None
    ) -> None:
        """Raise :class:`UnsupportedOperationError` unless the capability probe passed."""

        self._capability_report.require(capability, operation=operation)

    def _adapter_identity(self) -> tuple[str | None, str | None]:
        active = self._backend.active_adapter_ids
        if not active:
            return None, None
        if len(active) == 1:
            return active[0], self._backend.active_adapter_hash
        return "+".join(active), self._backend.active_adapter_hash

    @staticmethod
    def _as_token_sequence(token_ids: Sequence[int]) -> tuple[int, ...]:
        resolved = tuple(int(token) for token in token_ids)
        if not resolved:
            raise ValueError("token_ids must be non-empty")
        if any(token < 0 for token in resolved):
            raise ValueError("token_ids must be non-negative")
        return resolved

    def _make_binding(
        self,
        token_ids: Sequence[int],
        positions: Sequence[int],
        *,
        intervention_sig: str,
        adapter_id: str | None,
        adapter_hash: str | None,
    ) -> CacheBindingKey:
        identity = self._backend.identity
        return CacheBindingKey(
            model_id=identity.checkpoint_id,
            checkpoint_hash=identity.checkpoint_hash,
            tokenizer_id=identity.tokenizer_id,
            template_hash=identity.chat_template_hash,
            input_token_ids_hash=hash_token_ids(token_ids),
            positions=tuple(int(pos) for pos in positions),
            adapter_id=adapter_id,
            adapter_hash=adapter_hash,
            intervention_signature=intervention_sig,
            backend_id=identity.backend_id,
            dtype=identity.dtype,
        )

    def _bump_generation_locked(self) -> int:
        self._generation += 1
        return self._generation

    def _mark_all_caches_stale_locked(self, reason: str) -> None:
        for record in self._caches.values():
            record.stale = True
            record.stale_reason = reason
            record.cache = None
            record.generation_at_bind = self._generation

    def _store_cache_locked(
        self,
        *,
        cache: KVCacheState,
        binding: CacheBindingKey,
        token_ids: tuple[int, ...],
        positions: tuple[int, ...],
        intervention_sig: str,
        adapter_id: str | None,
        adapter_hash: str | None,
        cache_id: str | None = None,
    ) -> _BoundCache:
        new_id = cache_id if cache_id is not None else f"cache-{uuid.uuid4().hex[:12]}"
        if new_id in self._caches:
            raise SessionError(f"cache id {new_id!r} already exists")
        while len(self._caches) >= self._max_cached_prefixes:
            evicted_id, evicted = self._caches.popitem(last=False)
            evicted.stale = True
            evicted.stale_reason = (
                f"cache {evicted_id!r} was evicted by session cache capacity "
                f"{self._max_cached_prefixes}"
            )
            evicted.cache = None
            self._caches[evicted_id] = evicted
        record = _BoundCache(
            cache_id=new_id,
            binding=binding,
            cache=cache,
            token_ids=token_ids,
            positions=positions,
            intervention_signature=intervention_sig,
            adapter_id=adapter_id,
            adapter_hash=adapter_hash,
            generation_at_bind=self._generation,
        )
        self._caches[new_id] = record
        return record

    def _prefix_state_locked(self, record: _BoundCache) -> PrefixState:
        assert record.cache is not None
        return PrefixState(
            session_id=self._session_id,
            cache_id=record.cache_id,
            binding=record.binding,
            seq_len=record.cache.seq_len,
            token_ids=record.token_ids,
            positions=record.positions,
            kv_digest=record.cache.digest(),
            kv_byte_size=record.cache.byte_size,
            generation=self._generation,
            epoch=self._epoch_locked(),
        )

    def _epoch_locked(self) -> int:
        return self._generation

    def _lookup_live_cache_locked(self, cache_id: str) -> _BoundCache:
        record = self._caches.get(cache_id)
        if record is None:
            raise StaleCacheBindingError(
                f"cache {cache_id!r} is unknown, evicted, or no longer exists",
                reason="cache_not_found",
                cache_id=cache_id,
            )
        if record.stale or record.cache is None:
            raise StaleCacheBindingError(
                f"cache {cache_id!r} is stale: {record.stale_reason or 'invalidated'}",
                reason=record.stale_reason or "stale_cache",
                cache_id=cache_id,
            )
        if record.generation_at_bind != self._generation:
            record.stale = True
            record.stale_reason = "session generation/epoch advanced"
            record.cache = None
            raise StaleCacheBindingError(
                f"cache {cache_id!r} was bound to generation "
                f"{record.generation_at_bind} but session generation is {self._generation}",
                reason="stale_session_generation",
                cache_id=cache_id,
            )
        return record

    def _store_session_result_locked(
        self,
        forward_result: ForwardResult,
        *,
        binding: CacheBindingKey | None,
        cache_id: str | None,
        cache_seq_len: int,
        lifetime_scope: HandleLifetime,
    ) -> SessionForwardResult:
        created: list[str] = []
        try:
            raw_handle = self._tensor_store.put(
                forward_result.raw_logits,
                session_id=self._session_id,
                axes=("batch", "seq", "vocab"),
                lifetime_scope=lifetime_scope,
            )
            created.append(raw_handle.handle_id)
            constrained_handle = self._tensor_store.put(
                forward_result.constrained_logits,
                session_id=self._session_id,
                axes=("batch", "seq", "vocab"),
                lifetime_scope=lifetime_scope,
            )
            created.append(constrained_handle.handle_id)
            tap_handles: dict[str, TensorHandle] = {}
            for site, tensor in forward_result.taps.items():
                handle = self._tensor_store.put(
                    tensor,
                    session_id=self._session_id,
                    axes=_axes_for_site(site),
                    lifetime_scope=lifetime_scope,
                )
                created.append(handle.handle_id)
                tap_handles[site] = handle
        except Exception:
            for handle_id in created:
                self._tensor_store.release(handle_id)
            raise
        return SessionForwardResult(
            session_id=self._session_id,
            generation=self._generation,
            epoch=self._epoch_locked(),
            binding=binding,
            raw_logits_handle=raw_handle,
            constrained_logits_handle=constrained_handle,
            tap_handles=tap_handles,
            positions=forward_result.positions,
            constraint_applied=forward_result.constraint_applied,
            cache_id=cache_id,
            cache_seq_len=cache_seq_len,
            adapter_ids=forward_result.adapter_ids,
        )

    def read_tensor(
        self, handle_or_id: TensorHandle | str, *, copy: bool = False
    ) -> npt.NDArray[np.generic]:
        """Read a session-owned tensor handle (read-only view or ``copy=True``)."""

        handle_id = (
            handle_or_id.handle_id
            if isinstance(handle_or_id, TensorHandle)
            else handle_or_id
        )
        if copy:
            return self._tensor_store.read_copy(handle_id, session_id=self._session_id)
        return self._tensor_store.get(handle_id, session_id=self._session_id)

    def release_handle(self, handle_or_id: TensorHandle | str) -> bool:
        """Release one session-owned handle."""

        handle_id = (
            handle_or_id.handle_id
            if isinstance(handle_or_id, TensorHandle)
            else handle_or_id
        )
        if not self._tensor_store.contains(handle_id, session_id=self._session_id):
            return False
        return self._tensor_store.release(handle_id)

    def release_handles(self) -> int:
        """Release every handle owned by this session."""

        return self._tensor_store.release_session(self._session_id)

    # ------------------------------------------------------------- forward API

    def _require_forward_capabilities(
        self,
        *,
        taps: Sequence[str],
        edits: Sequence[ActivationEdit],
        constraint: TokenConstraint | None,
        cached: bool = False,
    ) -> None:
        self.require_capability(ResearchCapability.RAW_LOGITS, operation="forward")
        if constraint is not None:
            self.require_capability(
                ResearchCapability.CONSTRAINED_LOGITS, operation="constrained_forward"
            )
        if taps:
            self.require_capability(
                ResearchCapability.ACTIVATION_TAP, operation="activation_tap"
            )
        if edits:
            self.require_capability(
                ResearchCapability.ACTIVATION_EDIT, operation="activation_edit"
            )
        if cached:
            self.require_capability(
                ResearchCapability.KV_FORK_EDIT, operation="kv_cache_prefix"
            )

    def forward(
        self,
        token_ids: Sequence[int],
        *,
        positions: Sequence[int] | None = None,
        taps: Sequence[str] = (),
        edits: Sequence[ActivationEdit] = (),
        constraint: TokenConstraint | None = None,
        lifetime_scope: HandleLifetime = HandleLifetime.SESSION,
    ) -> SessionForwardResult:
        """Run an uncached full forward pass returning bounded tensor handles."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_forward_capabilities(
                taps=taps, edits=edits, constraint=constraint, cached=False
            )
            token_tuple = self._as_token_sequence(token_ids)
            result = self._backend.forward(
                token_tuple,
                positions=tuple(positions) if positions is not None else None,
                taps=taps,
                edits=edits,
                constraint=constraint,
            )
            return self._store_session_result_locked(
                result,
                binding=None,
                cache_id=None,
                cache_seq_len=0,
                lifetime_scope=lifetime_scope,
            )

    def prefill(
        self,
        token_ids: Sequence[int],
        *,
        taps: Sequence[str] = (),
        edits: Sequence[ActivationEdit] = (),
        constraint: TokenConstraint | None = None,
        lifetime_scope: HandleLifetime = HandleLifetime.SESSION,
    ) -> SessionForwardResult:
        """Prefill a KV prefix and bind it under a :class:`CacheBindingKey`."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_forward_capabilities(
                taps=taps, edits=edits, constraint=constraint, cached=True
            )
            token_tuple = self._as_token_sequence(token_ids)
            positions = tuple(range(len(token_tuple)))
            sig = compute_intervention_signature(edits)
            adapter_id, adapter_hash = self._adapter_identity()
            forward_result = self._backend.forward(
                token_tuple,
                positions=positions,
                return_cache=True,
                taps=taps,
                edits=edits,
                constraint=constraint,
            )
            assert forward_result.kv_cache is not None
            binding = self._make_binding(
                token_tuple,
                positions,
                intervention_sig=sig,
                adapter_id=adapter_id,
                adapter_hash=adapter_hash,
            )
            record = self._store_cache_locked(
                cache=forward_result.kv_cache,
                binding=binding,
                token_ids=token_tuple,
                positions=positions,
                intervention_sig=sig,
                adapter_id=adapter_id,
                adapter_hash=adapter_hash,
            )
            try:
                return self._store_session_result_locked(
                    forward_result,
                    binding=binding,
                    cache_id=record.cache_id,
                    cache_seq_len=len(positions),
                    lifetime_scope=lifetime_scope,
                )
            except Exception:
                self._caches.pop(record.cache_id, None)
                raise

    def decode_with_cache(
        self,
        cache_id: str,
        new_token_ids: Sequence[int],
        *,
        taps: Sequence[str] = (),
        edits: Sequence[ActivationEdit] = (),
        constraint: TokenConstraint | None = None,
        expected_binding: CacheBindingKey | None = None,
        intervention_signature: str | None = None,
        lifetime_scope: HandleLifetime = HandleLifetime.SESSION,
    ) -> SessionForwardResult:
        """Continue a bound KV prefix and bind the extended child cache.

        Stale-session, stale-adapter, identity or intervention mismatches fail
        loudly with :class:`StaleCacheBindingError`; no silent recomputation or
        baseline overwrite occurs.
        """

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_forward_capabilities(
                taps=taps, edits=edits, constraint=constraint, cached=True
            )
            record = self._lookup_live_cache_locked(cache_id)
            assert record.cache is not None
            current_adapter_id, current_adapter_hash = self._adapter_identity()
            current_binding = self._make_binding(
                record.token_ids,
                record.positions,
                intervention_sig=record.intervention_signature,
                adapter_id=current_adapter_id,
                adapter_hash=current_adapter_hash,
            )
            if current_binding != record.binding:
                mismatched = current_binding.mismatched_fields(record.binding)
                record.stale = True
                record.stale_reason = (
                    "session model/adapter/intervention binding changed "
                    f"({', '.join(mismatched)})"
                )
                record.cache = None
                raise StaleCacheBindingError(
                    f"cache {cache_id!r} binding is stale; mismatched fields: "
                    f"{list(mismatched)}",
                    reason="stale_adapter_or_model_binding",
                    cache_id=cache_id,
                    mismatched_fields=mismatched,
                    expected=record.binding,
                    actual=current_binding,
                )
            if expected_binding is not None and expected_binding != record.binding:
                mismatched = expected_binding.mismatched_fields(record.binding)
                raise StaleCacheBindingError(
                    f"requested cache binding does not match bound cache {cache_id!r}; "
                    f"mismatched fields: {list(mismatched)}",
                    reason="expected_binding_mismatch",
                    cache_id=cache_id,
                    mismatched_fields=mismatched,
                    expected=expected_binding,
                    actual=record.binding,
                )
            if (
                intervention_signature is not None
                and intervention_signature != record.intervention_signature
            ):
                raise StaleCacheBindingError(
                    f"cache {cache_id!r} was built under intervention "
                    f"{record.intervention_signature[:12]} but request declared "
                    f"{intervention_signature[:12]}",
                    reason="intervention_signature_mismatch",
                    cache_id=cache_id,
                    mismatched_fields=("intervention_signature",),
                )
            new_tokens = self._as_token_sequence(new_token_ids)
            next_position = (
                record.positions[-1] + 1 if record.positions else 0
            )
            new_positions = tuple(
                range(next_position, next_position + len(new_tokens))
            )
            forward_result = self._backend.forward(
                new_tokens,
                positions=new_positions,
                kv_cache=record.cache,
                return_cache=True,
                taps=taps,
                edits=edits,
                constraint=constraint,
            )
            assert forward_result.kv_cache is not None
            combined_tokens = record.token_ids + new_tokens
            combined_positions = record.positions + new_positions
            if edits:
                cumulative_sig = canonical_sha256(
                    {
                        "prefix_signature": record.intervention_signature,
                        "suffix_edits": [edit.signature_payload() for edit in edits],
                    }
                )
            else:
                cumulative_sig = record.intervention_signature
            child_binding = self._make_binding(
                combined_tokens,
                combined_positions,
                intervention_sig=cumulative_sig,
                adapter_id=current_adapter_id,
                adapter_hash=current_adapter_hash,
            )
            child_record = self._store_cache_locked(
                cache=forward_result.kv_cache,
                binding=child_binding,
                token_ids=combined_tokens,
                positions=combined_positions,
                intervention_sig=cumulative_sig,
                adapter_id=current_adapter_id,
                adapter_hash=current_adapter_hash,
            )
            try:
                return self._store_session_result_locked(
                    forward_result,
                    binding=child_binding,
                    cache_id=child_record.cache_id,
                    cache_seq_len=len(combined_positions),
                    lifetime_scope=lifetime_scope,
                )
            except Exception:
                self._caches.pop(child_record.cache_id, None)
                raise

    def bound_prefix(self, cache_id: str) -> PrefixState:
        """Metadata and digest of one live bound cache state."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            record = self._lookup_live_cache_locked(cache_id)
            return self._prefix_state_locked(record)

    def fork_cache(self, cache_id: str) -> PrefixState:
        """Fork one bound KV prefix into an independent deep-copied cache."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self.require_capability(ResearchCapability.KV_FORK_EDIT, operation="fork_cache")
            record = self._lookup_live_cache_locked(cache_id)
            assert record.cache is not None
            forked = self._store_cache_locked(
                cache=record.cache.fork(),
                binding=record.binding,
                token_ids=record.token_ids,
                positions=record.positions,
                intervention_sig=record.intervention_signature,
                adapter_id=record.adapter_id,
                adapter_hash=record.adapter_hash,
            )
            return self._prefix_state_locked(forked)

    def snapshot_cache(self, cache_id: str) -> PrefixState:
        """Create an independent snapshot (fork) of one bound KV prefix."""

        return self.fork_cache(cache_id)

    def restore_cache(self, cache_id: str, *, from_cache_id: str) -> PrefixState:
        """Restore a live cache from an independent live snapshot cache."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self.require_capability(ResearchCapability.KV_FORK_EDIT, operation="restore_cache")
            target = self._lookup_live_cache_locked(cache_id)
            snapshot = self._lookup_live_cache_locked(from_cache_id)
            assert snapshot.cache is not None
            target.cache = snapshot.cache.fork()
            target.binding = snapshot.binding
            target.token_ids = snapshot.token_ids
            target.positions = snapshot.positions
            target.intervention_signature = snapshot.intervention_signature
            target.adapter_id = snapshot.adapter_id
            target.adapter_hash = snapshot.adapter_hash
            target.generation_at_bind = self._generation
            return self._prefix_state_locked(target)

    def invalidate_from_position(
        self,
        edit_position: int,
        *,
        cache_id: str | None = None,
    ) -> InvalidationResult:
        """Invalidate KV suffixes ``[edit_position:]`` and bump generation/epoch.

        Cached positions before the edited token remain valid prefixes; affected
        positions at/after the edit are truncated (or the cache is dropped when
        nothing survives). All other caches become stale.
        """

        if edit_position < 0:
            raise ValueError("edit_position must be non-negative")
        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_no_gradient_context("invalidate cache suffixes")
            self.require_capability(ResearchCapability.KV_FORK_EDIT, operation="invalidate_cache")
            if cache_id is not None:
                record = self._lookup_live_cache_locked(cache_id)
                targets = [record]
            else:
                targets = [
                    record
                    for record in self._caches.values()
                    if not record.stale and record.cache is not None
                ]
            self._bump_generation_locked()
            truncated_ids: list[str] = []
            dropped_ids: list[str] = []
            surviving_lengths: list[int] = []
            for target in targets:
                assert target.cache is not None
                keep_len = sum(1 for pos in target.positions if pos < edit_position)
                if keep_len == len(target.positions):
                    # Edit lies beyond this cached prefix; prefix remains valid.
                    target.generation_at_bind = self._generation
                    surviving_lengths.append(keep_len)
                    continue
                truncated_ids.append(target.cache_id)
                if keep_len == 0:
                    target.stale = True
                    target.stale_reason = (
                        f"token edit at position {edit_position} invalidated the entire cache"
                    )
                    target.cache = None
                    target.generation_at_bind = self._generation
                    dropped_ids.append(target.cache_id)
                    surviving_lengths.append(0)
                    continue
                target.cache = target.cache.truncated(keep_len)
                target.token_ids = target.token_ids[:keep_len]
                target.positions = target.positions[:keep_len]
                target.binding = self._make_binding(
                    target.token_ids,
                    target.positions,
                    intervention_sig=target.intervention_signature,
                    adapter_id=target.adapter_id,
                    adapter_hash=target.adapter_hash,
                )
                target.generation_at_bind = self._generation
                surviving_lengths.append(keep_len)
            all_live_ids = set(self._caches)
            targeted_ids = {target.cache_id for target in targets}
            for other_id, other in self._caches.items():
                if other_id in targeted_ids or other.stale:
                    continue
                other.stale = True
                other.stale_reason = (
                    "session generation advanced after token edit invalidation"
                )
                other.cache = None
                other.generation_at_bind = self._generation
            surviving = min(surviving_lengths) if surviving_lengths else 0
            truncated = bool(truncated_ids)
            dropped = bool(dropped_ids) and len(dropped_ids) == len(targets)
            remaining = sorted(all_live_ids - set(dropped_ids))
            detail = (
                f"token edit at position {edit_position} invalidated suffix "
                f"[{edit_position}:]; truncated={truncated_ids}, dropped={dropped_ids}, "
                f"generation={self._generation}, remaining_caches={remaining}"
            )
            return InvalidationResult(
                session_id=self._session_id,
                cache_id=cache_id,
                edited_position=edit_position,
                surviving_prefix_length=surviving,
                recompute_from_index=edit_position,
                generation=self._generation,
                epoch=self._epoch_locked(),
                truncated=truncated,
                dropped=dropped,
                truncated_cache_ids=tuple(truncated_ids),
                dropped_cache_ids=tuple(dropped_ids),
                detail=detail,
            )

    def invalidate_all_caches(self, *, reason: str = "manual invalidation") -> int:
        """Mark every bound cache stale and bump the session generation/epoch."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_no_gradient_context("invalidate all caches")
            self._bump_generation_locked()
            self._mark_all_caches_stale_locked(reason)
            return len(self._caches)

    def recompute_after_token_edit(
        self,
        cache_id: str,
        edit_position: int,
        replacement_token_ids: Sequence[int],
        *,
        taps: Sequence[str] = (),
        edits: Sequence[ActivationEdit] = (),
        constraint: TokenConstraint | None = None,
        lifetime_scope: HandleLifetime = HandleLifetime.SESSION,
    ) -> SessionForwardResult:
        """Truncate the edited cache and recompute the replacement suffix.

        ``replacement_token_ids`` are the tokens from ``edit_position`` onward
        (inclusive). The returned result carries a new child cache bound to the
        exact recomputed input.
        """

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_no_gradient_context("recompute edited suffix")
            self.require_capability(ResearchCapability.KV_FORK_EDIT, operation="suffix_recompute")
            invalidation = self.invalidate_from_position(edit_position, cache_id=cache_id)
            replacement = self._as_token_sequence(replacement_token_ids)
            record = self._caches.get(cache_id)
            if record is not None and not record.stale and record.cache is not None:
                return self.decode_with_cache(
                    cache_id,
                    replacement,
                    taps=taps,
                    edits=edits,
                    constraint=constraint,
                    lifetime_scope=lifetime_scope,
                )
            if invalidation.surviving_prefix_length != 0:  # pragma: no cover - defensive
                raise SessionError("surviving prefix exists but cache record is not live")
            if edit_position != 0:
                raise SessionError(
                    "cannot recompute replacement without a surviving prefix for "
                    f"edit_position={edit_position}"
                )
            return self.prefill(
                replacement,
                taps=taps,
                edits=edits,
                constraint=constraint,
                lifetime_scope=lifetime_scope,
            )

    # ------------------------------------------------------- adapter/checkpoint

    def attach_adapter(
        self,
        spec: AdapterSpec,
        *,
        a: Mapping[str, FloatArray] | None = None,
        b: Mapping[str, FloatArray] | None = None,
        activate: bool = True,
    ) -> LoRAAdapter:
        """Attach a LoRA adapter, invalidating every bound cache and bumping epoch."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_no_gradient_context("attach adapter")
            self.require_capability(
                ResearchCapability.ADAPTER_LOAD_RESET, operation="attach_adapter"
            )
            adapter = self._backend.attach_adapter(
                spec,
                a=a,
                b=b,
                activate=activate,
            )
            self._bump_generation_locked()
            self._mark_all_caches_stale_locked("adapter state changed")
            return adapter

    def set_active_adapters(self, adapter_ids: Sequence[str]) -> None:
        """Select active adapters, invalidating caches and bumping epoch."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_no_gradient_context("change active adapters")
            self.require_capability(
                ResearchCapability.ADAPTER_LOAD_RESET, operation="set_active_adapters"
            )
            self._backend.set_active_adapters(adapter_ids)
            self._bump_generation_locked()
            self._mark_all_caches_stale_locked("adapter state changed")

    def detach_adapter(self, adapter_id: str) -> None:
        """Detach one LoRA adapter and invalidate dependent caches."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_no_gradient_context("detach adapter")
            self.require_capability(
                ResearchCapability.ADAPTER_LOAD_RESET, operation="detach_adapter"
            )
            self._backend.detach_adapter(adapter_id)
            self._bump_generation_locked()
            self._mark_all_caches_stale_locked("adapter state changed")

    def reset_adapters(self) -> None:
        """Remove all adapters and invalidate dependent caches."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_no_gradient_context("reset adapters")
            self.require_capability(
                ResearchCapability.ADAPTER_LOAD_RESET, operation="reset_adapters"
            )
            self._backend.reset_adapters()
            self._bump_generation_locked()
            self._mark_all_caches_stale_locked("adapter state changed")

    def apply_weight_overrides(self, overrides: Mapping[str, FloatArray]) -> None:
        """Apply weight overrides on this session's cloned backend, invalidating caches."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_no_gradient_context("apply weight overrides")
            self.require_capability(ResearchCapability.BASELINE_RESET, operation="weight_override")
            self._backend.apply_weight_overrides(overrides)
            self._bump_generation_locked()
            self._mark_all_caches_stale_locked("weights changed")

    def reset_baseline(self) -> None:
        """Restore construction baseline weights/adapters and invalidate caches."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_no_gradient_context("reset baseline")
            self.require_capability(ResearchCapability.BASELINE_RESET, operation="reset_baseline")
            self._backend.reset_baseline()
            self._bump_generation_locked()
            self._mark_all_caches_stale_locked("baseline reset")
            self._capability_report = self._manager.probe_backend(self._backend)

    def restore_baseline(self) -> None:
        """Alias of :meth:`reset_baseline` for explicit baseline restoration."""

        self.reset_baseline()

    def save_checkpoint(
        self,
        directory: Path | str,
        *,
        extra_metadata: Mapping[str, str] | None = None,
    ) -> CheckpointManifest:
        """Save this session backend's checkpoint with SHA-256 digests."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self.require_capability(
                ResearchCapability.CHECKPOINT_SAVE_LOAD, operation="save_checkpoint"
            )
            return self._backend.save_checkpoint(
                directory,
                extra_metadata=extra_metadata,
            )

    def load_checkpoint(
        self,
        directory: Path | str,
        *,
        expected_weights_sha256: str | None = None,
    ) -> ResearchModelIdentity:
        """Load a verified checkpoint into this session and refresh capability probes."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self._require_no_gradient_context("load checkpoint")
            self.require_capability(
                ResearchCapability.CHECKPOINT_SAVE_LOAD, operation="load_checkpoint"
            )
            loaded = ReferenceTransformer.load_checkpoint(
                directory,
                expected_weights_sha256=expected_weights_sha256,
            )
            if loaded.config.profile_key != self._backend.config.profile_key:
                raise SessionBackendMismatchError(
                    "loaded checkpoint architecture/configuration does not match session"
                )
            self._backend = loaded
            self._bump_generation_locked()
            self._mark_all_caches_stale_locked("checkpoint loaded")
            self._capability_report = self._manager.probe_backend(self._backend)
            return loaded.identity

    def active_prefixes(self) -> tuple[PrefixState, ...]:
        """Metadata for every live bound cache in creation order."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            states: list[PrefixState] = []
            for record in self._caches.values():
                if not record.stale and record.cache is not None:
                    states.append(self._prefix_state_locked(record))
            return tuple(states)

    # -------------------------------------------------------- gradient context

    def gradient_context(
        self,
        *,
        taps: Sequence[str] = (),
        constraint: TokenConstraint | None = None,
    ) -> SessionGradientContext:
        """Open a lifecycle-managed analytical gradient context."""

        with self._lock.locked(label=f"session {self._session_id}"):
            self._require_open()
            self.require_capability(
                ResearchCapability.BACKWARD_GRADIENT, operation="gradient_context"
            )
            if (
                self._active_gradient_context is not None
                and not self._active_gradient_context.closed
            ):
                raise GradientContextLifecycleError(
                    "a gradient context is already active for this session"
                )
            backend_context = self._backend.gradient_context(
                taps=taps, constraint=constraint
            )
            context = SessionGradientContext(
                session=self,
                backend_context=backend_context,
            )
            self._active_gradient_context = context
            return context

    def _close_gradient_context(self, context: SessionGradientContext) -> None:
        if self._active_gradient_context is context:
            self._active_gradient_context = None

    def _close_locked(self) -> None:
        self._closed = True
        if self._active_gradient_context is not None:
            self._active_gradient_context.close()
        self._mark_all_caches_stale_locked("session closed")
        self._tensor_store.release_session(self._session_id)


class SessionGradientContext:
    """Lifecycle wrapper around :class:`GradientContext` bound to one session."""

    def __init__(
        self,
        *,
        session: ModelSession,
        backend_context: GradientContext,
    ) -> None:
        self._session = session
        self._backend_context = backend_context
        self._closed = False
        self._lock_held = False

    @property
    def closed(self) -> bool:
        """Whether this gradient context is closed."""

        return self._closed

    @property
    def session_id(self) -> str:
        """Owning session id."""

        return self._session.session_id

    def __enter__(self) -> SessionGradientContext:
        if self._closed:
            raise GradientContextLifecycleError("gradient context is already closed")
        if not self._lock_held:
            self._session._lock.acquire(label=f"session {self._session.session_id} gradient")
            self._lock_held = True
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the gradient context and release its session lock."""

        if self._closed:
            return
        self._closed = True
        try:
            self._backend_context.close()
        finally:
            self._session._close_gradient_context(self)
            if self._lock_held:
                self._lock_held = False
                self._session._lock.release()

    def _require_open(self) -> None:
        if self._closed:
            raise GradientContextLifecycleError("gradient context is closed")
        if self._session.closed:
            raise SessionClosedError(f"session {self._session.session_id!r} is closed")

    def backward_from_logits(
        self,
        token_ids: Sequence[int],
        upstream_logit_grads: FloatArray,
        *,
        positions: Sequence[int] | None = None,
    ) -> GradientResult:
        """Exact gradients for the linear objective ``<upstream, raw_logits>``."""

        self._require_open()
        return self._backend_context.backward_from_logits(
            token_ids,
            upstream_logit_grads,
            positions=positions,
        )

    def backward_cross_entropy(
        self,
        token_ids: Sequence[int],
        target_ids: Sequence[int],
        *,
        positions: Sequence[int] | None = None,
        position_mask: BoolArray | None = None,
    ) -> GradientResult:
        """Exact cross-entropy gradients averaged over active positions."""

        self._require_open()
        return self._backend_context.backward_cross_entropy(
            token_ids,
            target_ids,
            positions=positions,
            position_mask=position_mask,
        )


class ModelSessionManager:
    """Single owner managing shared isolated model sessions and fair locks."""

    def __init__(
        self,
        *,
        backend: ReferenceTransformer | None = None,
        tensor_store: TensorHandleStore | None = None,
        probe_suite: CapabilityProbeSuite | None = None,
        clock: Callable[[], int] = monotonic_ms,
        max_cached_prefixes: int = DEFAULT_MAX_CACHED_PREFIXES,
    ) -> None:
        self._base_backend = backend
        self._tensor_store = (
            tensor_store if tensor_store is not None else TensorHandleStore()
        )
        self._probe_suite = probe_suite if probe_suite is not None else CapabilityProbeSuite()
        self._clock = clock
        self._max_cached_prefixes = max_cached_prefixes
        self._sessions: dict[str, ModelSession] = {}
        self._locks: dict[str, FairReentrantLock] = {}
        self._probe_cache: dict[str, CapabilityProbeReport] = {}
        self._registry_lock = threading.RLock()
        self._boundary = L4CapabilityBoundary.zero_live_input()
        self._boundary.assert_no_live_handle()

    @property
    def tensor_store(self) -> TensorHandleStore:
        """Shared bounded private tensor-handle store."""

        return self._tensor_store

    @property
    def boundary(self) -> L4CapabilityBoundary:
        """Isolated L4 capability boundary for every managed session."""

        return self._boundary

    def isolation_descriptor(self) -> dict[str, object]:
        """JSON-safe manager isolation descriptor."""

        descriptor: dict[str, object] = {
            str(key): value for key, value in self._boundary.descriptor().items()
        }
        descriptor["session_count"] = len(self._sessions)
        return descriptor

    def _default_backend(self) -> ReferenceTransformer:
        with self._registry_lock:
            if self._base_backend is None:
                self._base_backend = ReferenceTransformer()
            return self._base_backend

    def probe_backend(self, backend: ReferenceTransformer) -> CapabilityProbeReport:
        """Run or reuse a cached empirical capability report for ``backend``."""

        key = backend.capability_profile_key
        with self._registry_lock:
            cached = self._probe_cache.get(key)
            if cached is not None:
                return cached
        report = self._probe_suite.run(backend)
        with self._registry_lock:
            existing = self._probe_cache.get(key)
            if existing is not None:
                return existing
            self._probe_cache[key] = report
            return report

    def _validate_report_matches_backend(
        self, report: CapabilityProbeReport, backend: ReferenceTransformer
    ) -> None:
        identity = backend.identity
        if report.identity is None or not report.identity.matches_checkpoint(identity):
            raise SessionBackendMismatchError(
                "supplied capability report does not match this backend identity"
            )
        if report.identity.evidence_class is not identity.evidence_class:
            raise SessionBackendMismatchError(
                "supplied capability report evidence class disagrees with backend"
            )

    def open_session(
        self,
        *,
        session_id: str | None = None,
        backend: ReferenceTransformer | None = None,
        clone_backend: bool = True,
        capability_report: CapabilityProbeReport | None = None,
        run_probes: bool = True,
        max_cached_prefixes: int | None = None,
    ) -> ModelSession:
        """Open a new isolated session owned by this manager."""

        blueprint = backend if backend is not None else self._default_backend()
        session_backend = blueprint.clone() if clone_backend else blueprint
        if capability_report is None:
            if not run_probes:
                raise ValueError("open_session requires capability_report or run_probes=True")
            capability_report = self.probe_backend(session_backend)
        else:
            self._validate_report_matches_backend(capability_report, session_backend)
        with self._registry_lock:
            new_id = (
                session_id
                if session_id is not None
                else f"sess-{uuid.uuid4().hex[:12]}"
            )
            if not new_id or len(new_id) > 128:
                raise ValueError("session_id must be 1..128 characters")
            if new_id in self._sessions:
                raise SessionError(f"session {new_id!r} already exists")
            lock = FairReentrantLock()
            session = ModelSession(
                manager=self,
                session_id=new_id,
                backend=session_backend,
                capability_report=capability_report,
                tensor_store=self._tensor_store,
                lock=lock,
                clock=self._clock,
                max_cached_prefixes=(
                    max_cached_prefixes
                    if max_cached_prefixes is not None
                    else self._max_cached_prefixes
                ),
                boundary=self._boundary,
            )
            self._sessions[new_id] = session
            self._locks[new_id] = lock
            return session

    def get_session(self, session_id: str) -> ModelSession:
        """Registered session by id."""

        with self._registry_lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise SessionNotFoundError(f"unknown session {session_id!r}")
            return session

    def session_lock(self, session_id: str) -> FairReentrantLock:
        """Fair lock owned by one session (for timeout/cancellation/fairness checks)."""

        with self._registry_lock:
            lock = self._locks.get(session_id)
            if lock is None:
                raise SessionNotFoundError(f"unknown session {session_id!r}")
            return lock

    def list_sessions(self) -> tuple[ModelSession, ...]:
        """All registered sessions in insertion order."""

        with self._registry_lock:
            return tuple(self._sessions.values())

    @contextmanager
    def acquire(
        self,
        session_id: str,
        *,
        timeout_s: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[ModelSession]:
        """Timeout/cancellation-safe acquire of a session's fair reentrant lock."""

        lock = self.session_lock(session_id)
        lock.acquire(
            timeout_s=timeout_s,
            cancel_event=cancel_event,
            label=f"session {session_id}",
        )
        try:
            yield self.get_session(session_id)
        finally:
            lock.release()

    def fork_session(
        self,
        session_id: str,
        *,
        new_session_id: str | None = None,
        include_caches: bool = True,
    ) -> ModelSession:
        """Fork a session's backend/caches into a new isolated shared session."""

        source = self.get_session(session_id)
        source_lock = self.session_lock(session_id)
        with source_lock.locked(label=f"session {session_id}"):
            if source.closed:
                raise SessionClosedError(f"session {session_id!r} is closed")
            forked_backend = source.backend.clone(include_adapters=True)
            report = source.capability_report
            target = self.open_session(
                session_id=new_session_id,
                backend=forked_backend,
                clone_backend=False,
                capability_report=report,
            )
            if include_caches:
                for record in source._caches.values():
                    if record.stale or record.cache is None:
                        continue
                    target._store_cache_locked(
                        cache=record.cache.fork(),
                        binding=record.binding,
                        token_ids=record.token_ids,
                        positions=record.positions,
                        intervention_sig=record.intervention_signature,
                        adapter_id=record.adapter_id,
                        adapter_hash=record.adapter_hash,
                    )
            return target

    def close_session(self, session_id: str) -> None:
        """Close one session, releasing its handles and locks cleanly."""

        with self._registry_lock:
            session = self._sessions.pop(session_id, None)
            lock = self._locks.get(session_id)
        if session is None:
            return
        if lock is not None:
            lock.acquire(label=f"session {session_id} close")
            try:
                session._close_locked()
            finally:
                lock.release()
        else:  # pragma: no cover - defensive
            session._close_locked()
        with self._registry_lock:
            self._locks.pop(session_id, None)

    def close(self) -> None:
        """Close every managed session and release all shared resources."""

        with self._registry_lock:
            ids = list(self._sessions)
        for session_id in ids:
            self.close_session(session_id)
        self._tensor_store.release_all()


__all__ = [
    "DEFAULT_MAX_CACHED_PREFIXES",
    "SESSION_API_VERSION",
    "CacheBindingKey",
    "FairReentrantLock",
    "GradientContextLifecycleError",
    "InvalidationResult",
    "ModelSession",
    "ModelSessionManager",
    "PrefixState",
    "SessionBackendMismatchError",
    "SessionClosedError",
    "SessionError",
    "SessionForwardResult",
    "SessionGradientContext",
    "SessionLockCancelledError",
    "SessionLockTimeoutError",
    "SessionNotFoundError",
    "StaleCacheBindingError",
    "hash_token_ids",
]
