"""ModelSession, cache binding, invalidation, handles, locks and gradient lifecycle."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from pip_workbenches.agent.isolation import L4CapabilityViolation
from pip_workbenches.session.handles import (
    HandleLifetime,
    TensorHandleCapacityError,
    TensorHandleError,
    TensorHandleNotFoundError,
    TensorHandleStore,
)
from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.probes import ResearchCapability, UnsupportedOperationError
from pip_workbenches.session.reference_backend import (
    NO_INTERVENTION_SIGNATURE,
    ActivationEdit,
    AdapterSpec,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    TokenConstraint,
)
from pip_workbenches.session.session import (
    CacheBindingKey,
    GradientContextLifecycleError,
    ModelSessionManager,
    SessionBackendMismatchError,
    SessionClosedError,
    SessionLockCancelledError,
    SessionLockTimeoutError,
    SessionNotFoundError,
    StaleCacheBindingError,
    hash_token_ids,
)


@pytest.fixture()
def manager() -> Iterator[ModelSessionManager]:
    instance = ModelSessionManager()
    try:
        yield instance
    finally:
        instance.close()


def _adapter_spec(
    adapter_id: str = "session-lora",
    *,
    b_init_scale: float = 0.0,
) -> AdapterSpec:
    return AdapterSpec(
        adapter_id=adapter_id,
        rank=2,
        alpha=4.0,
        target_modules=(
            "attn.w_q",
            "attn.w_k",
            "attn.w_v",
            "attn.w_o",
            "mlp.fc1",
            "mlp.fc2",
        ),
        seed=3,
        b_init_scale=b_init_scale,
    )


def test_session_isolation_boundary_holds_no_actuator(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="isolated")
    assert session.has_live_actuator is False
    assert session.execution_mode == "predict_only_isolated"
    assert session.require_pure_action("predict_only") == "predict_only"
    with pytest.raises(L4CapabilityViolation):
        session.require_pure_action("hid_event_post")
    descriptor = session.isolation_descriptor()
    assert descriptor["has_live_actuator"] is False
    assert descriptor["execution_mode"] == "predict_only_isolated"
    assert descriptor["badge"] == "Isolated · Zero Live Desktop Input"
    assert session.badge == "Isolated · Zero Live Desktop Input"
    assert manager.isolation_descriptor()["session_count"] == 1
    assert manager.boundary.has_live_actuator is False


def test_session_forward_returns_bounded_private_tensor_handles(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="handles")
    result = session.forward(
        [1, 2, 3, 4],
        taps=("blocks.0.resid_pre", "blocks.0.attn_pattern", "ln_final"),
    )
    raw = session.read_tensor(result.raw_logits_handle)
    assert raw.shape == (1, 4, session.backend.config.vocab_size)
    raw_handle = result.raw_logits_handle
    assert raw_handle.handle_id
    assert raw_handle.session_id == session.session_id
    assert raw_handle.shape == (1, 4, session.backend.config.vocab_size)
    assert raw_handle.axes == ("batch", "seq", "vocab")
    assert raw_handle.dtype == "float64"
    assert raw_handle.byte_size == raw.nbytes
    assert raw_handle.lifetime_scope is HandleLifetime.SESSION
    assert result.logits_handle.handle_id == result.constrained_logits_handle.handle_id
    assert np.array_equal(raw, session.read_tensor(result.constrained_logits_handle))
    constrained_result = session.forward(
        [1, 2, 3],
        constraint=TokenConstraint.from_ids([0, 1, 2]),
    )
    assert constrained_result.constraint_applied is True
    constrained = session.read_tensor(constrained_result.constrained_logits_handle)
    assert np.all(np.isneginf(constrained[..., 3:]))
    assert np.array_equal(
        constrained[..., :3],
        session.read_tensor(constrained_result.raw_logits_handle)[..., :3],
    )
    pattern_handle = result.handle_for("blocks.0.attn_pattern")
    assert pattern_handle.axes == ("batch", "heads", "query", "key")
    assert result.handle_for("ln_final").axes == ("batch", "seq", "d_model")
    assert result.constraint_applied is False
    assert result.binding is None

    descriptor_text = json.dumps(result.descriptor(), sort_keys=True)
    assert "ndarray" not in descriptor_text
    assert len(descriptor_text) < 4_000
    metadata = raw_handle.descriptor()
    assert "bytes" not in metadata
    assert "data" not in metadata

    with pytest.raises(ValueError):
        raw[0, 0, 0] = 1.0
    copy = session.read_tensor(result.raw_logits_handle, copy=True)
    copy[0, 0, 0] = 1.0
    assert np.array_equal(session.read_tensor(result.raw_logits_handle)[0, 0, 0], raw[0, 0, 0])

    handle_id = raw_handle.handle_id
    assert session.release_handle(raw_handle) is True
    assert session.release_handle(handle_id) is False
    with pytest.raises(TensorHandleNotFoundError):
        session.read_tensor(handle_id)


def test_bounded_handle_store_capacity_lru_and_pinned_eviction() -> None:
    store = TensorHandleStore(max_bytes=2_048, max_handles=3)
    first = store.put(
        np.ones(64, dtype=np.float64),
        session_id="s1",
        axes=("d",),
        lifetime_scope=HandleLifetime.PINNED,
        handle_id="pinned",
    )
    second = store.put(
        np.ones(64, dtype=np.float64),
        session_id="s1",
        axes=("d",),
        handle_id="second",
    )
    assert store.total_bytes == 1_024
    assert store.handle_count == 2
    assert store.get(second).shape == (64,)
    # Accessing second refreshes LRU; third put forces eviction of something.
    third = store.put(
        np.ones(64, dtype=np.float64),
        session_id="s2",
        axes=("d",),
        handle_id="third",
    )
    assert store.total_bytes <= 2_048
    assert store.metadata(third.handle_id).session_id == "s2"
    store.put(
        np.ones(64, dtype=np.float64),
        session_id="s2",
        axes=("d",),
        handle_id="fourth",
    )
    # The pinned handle survives pressure; the LRU non-pinned handle is evicted.
    assert store.contains(first.handle_id)
    assert store.contains(second.handle_id) is False
    assert store.evicted_count >= 1
    big = np.ones(300, dtype=np.float64)
    with pytest.raises(TensorHandleCapacityError):
        store.put(big, session_id="s1", axes=("x",))
    # Fill with pinned handles until no evictable space remains.
    pinned_store = TensorHandleStore(max_bytes=1_024, max_handles=4)
    pinned_store.put(
        np.ones(64, dtype=np.float64),
        session_id="s",
        axes=("d",),
        lifetime_scope=HandleLifetime.PINNED,
    )
    pinned_store.put(
        np.ones(64, dtype=np.float64),
        session_id="s",
        axes=("d",),
        lifetime_scope=HandleLifetime.PINNED,
    )
    with pytest.raises(TensorHandleCapacityError):
        pinned_store.put(
            np.ones(64, dtype=np.float64),
            session_id="s",
            axes=("d",),
            lifetime_scope=HandleLifetime.PINNED,
        )
    with pytest.raises(TensorHandleError):
        pinned_store.put(np.ones(32), session_id="s", axes=("x", "y"))

    with pytest.raises(ValidationError):
        from pip_workbenches.session.handles import TensorHandle

        TensorHandle(
            handle_id="bad",
            session_id="s",
            shape=(2, 2),
            dtype="float64",
            axes=("x", "x"),
            byte_size=32,
        )
    released = store.release_session("s2")
    assert released == 2
    assert store.contains(third.handle_id) is False
    remaining = store.handle_count
    assert store.release_all() == remaining
    assert store.release_all() == 0


def test_cache_binding_key_binds_every_component() -> None:
    key = CacheBindingKey(
        model_id="pip/reference",
        checkpoint_hash="a" * 64,
        tokenizer_id="tok",
        template_hash="b" * 64,
        input_token_ids_hash=hash_token_ids([1, 2, 3]),
        positions=(0, 1, 2),
        adapter_id=None,
        adapter_hash=None,
        intervention_signature=NO_INTERVENTION_SIGNATURE,
        backend_id="reference_transformer_numpy",
        dtype=ResearchDtype.FLOAT64,
    )
    assert set(key.model_dump()) == {
        "model_id",
        "checkpoint_hash",
        "tokenizer_id",
        "template_hash",
        "input_token_ids_hash",
        "positions",
        "adapter_id",
        "adapter_hash",
        "intervention_signature",
        "backend_id",
        "dtype",
    }
    assert len(key.binding_sha256) == 64
    assert key.binding_sha256 == key.binding_sha256
    assert hash_token_ids([1, 2, 3]) == key.input_token_ids_hash
    assert hash_token_ids([1, 2, 4]) != key.input_token_ids_hash
    other = key.model_copy(update={"positions": (0, 1), "input_token_ids_hash": "c" * 64})
    assert set(key.mismatched_fields(other)) == {"positions", "input_token_ids_hash"}
    with pytest.raises(ValidationError):
        CacheBindingKey(
            model_id="m",
            checkpoint_hash="a" * 64,
            tokenizer_id="t",
            template_hash="b" * 64,
            input_token_ids_hash="c" * 64,
            positions=(0,),
            adapter_id="adapter",
            adapter_hash=None,
            intervention_signature="sig",
            backend_id="b",
            dtype=ResearchDtype.FLOAT64,
        )
    with pytest.raises(ValidationError):
        CacheBindingKey(
            model_id="m",
            checkpoint_hash="a" * 64,
            tokenizer_id="t",
            template_hash="b" * 64,
            input_token_ids_hash="c" * 64,
            positions=(1, 1),
            adapter_id=None,
            adapter_hash=None,
            intervention_signature="sig",
            backend_id="b",
            dtype=ResearchDtype.FLOAT64,
        )


def test_prefill_decode_parity_and_binding_identity(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="cache")
    prefill = session.prefill([1, 2, 3], taps=("blocks.0.resid_pre",))
    assert prefill.cache_id is not None
    assert prefill.binding is not None
    assert prefill.binding.positions == (0, 1, 2)
    assert prefill.binding.input_token_ids_hash == hash_token_ids([1, 2, 3])
    assert prefill.binding.intervention_signature == NO_INTERVENTION_SIGNATURE
    assert prefill.binding.adapter_id is None
    prefix = session.bound_prefix(prefill.cache_id)
    assert prefix.seq_len == 3
    assert prefix.positions == (0, 1, 2)
    assert prefix.binding == prefill.binding
    assert prefix.generation == session.generation
    assert prefix.kv_byte_size > 0

    decode = session.decode_with_cache(
        prefill.cache_id,
        [4, 5],
        taps=("ln_final",),
        expected_binding=prefill.binding,
        intervention_signature=NO_INTERVENTION_SIGNATURE,
    )
    assert decode.cache_id is not None and decode.cache_id != prefill.cache_id
    assert decode.binding is not None
    assert decode.binding.positions == (0, 1, 2, 3, 4)
    assert decode.positions == (3, 4)
    assert decode.binding.input_token_ids_hash == hash_token_ids([1, 2, 3, 4, 5])
    full = session.forward([1, 2, 3, 4, 5])
    cached_suffix = session.read_tensor(decode.raw_logits_handle)
    uncached_suffix = session.read_tensor(full.raw_logits_handle)[:, 3:, :]
    assert np.max(np.abs(cached_suffix - uncached_suffix)) < 1e-12
    assert session.bound_prefix(decode.cache_id).seq_len == 5

    # Wrong expected binding and wrong intervention signature fail loudly.
    wrong_binding = prefill.binding.model_copy(update={"positions": (0, 1)})
    with pytest.raises(StaleCacheBindingError) as exc_info:
        session.decode_with_cache(
            prefill.cache_id, [4], expected_binding=wrong_binding
        )
    assert "positions" in exc_info.value.mismatched_fields
    with pytest.raises(StaleCacheBindingError) as exc_info:
        session.decode_with_cache(
            prefill.cache_id, [4], intervention_signature="f" * 64
        )
    assert exc_info.value.reason == "intervention_signature_mismatch"
    # Failed expected-binding check does not stale the live cache; explicit
    # mismatch check still leaves the cache usable.
    again = session.decode_with_cache(prefill.cache_id, [4, 5])
    assert again.binding is not None and again.binding.positions == (0, 1, 2, 3, 4)


def test_stale_generation_adapter_and_weight_caches_fail_loudly(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="stale")
    first = session.prefill([1, 2, 3])
    assert first.cache_id is not None
    session.attach_adapter(_adapter_spec("zero-a", b_init_scale=0.0))
    assert session.generation >= 1
    with pytest.raises(StaleCacheBindingError) as exc_info:
        session.decode_with_cache(first.cache_id, [4])
    assert exc_info.value.cache_id == first.cache_id
    assert exc_info.value.reason == "adapter state changed"
    session.reset_adapters()

    second = session.prefill([1, 2, 3])
    assert second.cache_id is not None
    # Bypassing session mutation still fails through binding comparison.
    direct_spec = _adapter_spec("direct-a", b_init_scale=0.0)
    session.backend.attach_adapter(direct_spec)
    with pytest.raises(StaleCacheBindingError) as exc_info:
        session.decode_with_cache(second.cache_id, [4])
    assert "adapter_id" in exc_info.value.mismatched_fields
    assert "adapter_hash" in exc_info.value.mismatched_fields
    session.backend.reset_adapters()

    third = session.prefill([1, 2, 3])
    assert third.cache_id is not None
    session.invalidate_all_caches(reason="manual audit invalidation")
    with pytest.raises(StaleCacheBindingError) as exc_info:
        session.decode_with_cache(third.cache_id, [4])
    assert exc_info.value.reason == "manual audit invalidation"

    fourth = session.prefill([1, 2, 3])
    assert fourth.cache_id is not None
    original = np.array(session.backend.parameters["blocks.0.attn.w_q"], copy=True)
    original[0, 0] += 0.05
    session.apply_weight_overrides({"blocks.0.attn.w_q": original})
    with pytest.raises(StaleCacheBindingError):
        session.decode_with_cache(fourth.cache_id, [4])
    session.reset_baseline()
    with pytest.raises(StaleCacheBindingError):
        session.decode_with_cache(fourth.cache_id, [4])


def test_prefill_intervention_signature_and_edit_binding(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="intervention")
    baseline = session.prefill([1, 2, 3, 4])
    assert baseline.binding is not None
    assert baseline.binding.intervention_signature == NO_INTERVENTION_SIGNATURE
    steering = np.zeros((1, 1, session.backend.config.d_model), dtype=np.float64)
    steering[0, 0, 1] = 0.2
    edited = session.prefill(
        [1, 2, 3, 4],
        edits=(ActivationEdit.add("blocks.0.attn_out", steering, positions=(2,)),),
    )
    assert edited.binding is not None
    assert edited.binding.intervention_signature != NO_INTERVENTION_SIGNATURE
    assert edited.binding.intervention_signature == (
        edited.binding.intervention_signature
    )
    with pytest.raises(StaleCacheBindingError):
        session.decode_with_cache(
            edited.cache_id,
            [5],
            intervention_signature=baseline.binding.intervention_signature,
        )
    decoded = session.decode_with_cache(
        edited.cache_id,
        [5],
        intervention_signature=edited.binding.intervention_signature,
    )
    assert decoded.binding is not None
    assert decoded.binding.intervention_signature == edited.binding.intervention_signature
    tail_edit = ActivationEdit.add(
        "blocks.0.attn_out", steering, positions=(4,)
    )
    child = session.decode_with_cache(edited.cache_id, [5], edits=(tail_edit,))
    assert child.binding is not None
    assert child.binding.intervention_signature != edited.binding.intervention_signature


def test_consumer_token_edit_invalidates_suffix_and_recomputes_parity(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="edit")
    prefill = session.prefill([1, 2, 3, 4, 5])
    assert prefill.cache_id is not None
    forked = session.fork_cache(prefill.cache_id)
    assert forked.cache_id != prefill.cache_id
    assert forked.kv_digest == session.bound_prefix(prefill.cache_id).kv_digest
    assert forked.seq_len == 5
    snapshot = session.snapshot_cache(prefill.cache_id)
    restored = session.restore_cache(forked.cache_id, from_cache_id=snapshot.cache_id)
    assert restored.binding == snapshot.binding
    assert restored.kv_digest == snapshot.kv_digest

    generation_before = session.generation
    invalidation = session.invalidate_from_position(3, cache_id=prefill.cache_id)
    assert invalidation.edited_position == 3
    assert invalidation.surviving_prefix_length == 3
    assert invalidation.recompute_from_index == 3
    assert invalidation.truncated is True
    assert invalidation.dropped is False
    assert invalidation.generation == session.generation
    assert invalidation.epoch == session.epoch
    assert session.generation == generation_before + 1
    prefix = session.bound_prefix(prefill.cache_id)
    assert prefix.seq_len == 3
    assert prefix.positions == (0, 1, 2)
    assert prefix.token_ids == (1, 2, 3)
    assert prefix.binding.input_token_ids_hash == hash_token_ids([1, 2, 3])
    # A cache forked before the edit is stale under the old generation.
    with pytest.raises(StaleCacheBindingError):
        session.decode_with_cache(forked.cache_id, [4])

    recomputed = session.recompute_after_token_edit(
        prefill.cache_id, 3, [9, 8]
    )
    assert recomputed.binding is not None
    assert recomputed.binding.input_token_ids_hash == hash_token_ids([1, 2, 3, 9, 8])
    assert recomputed.binding.positions == (0, 1, 2, 3, 4)
    uncached = session.forward([1, 2, 3, 9, 8])
    assert np.max(
        np.abs(
            session.read_tensor(recomputed.raw_logits_handle)
            - session.read_tensor(uncached.raw_logits_handle)[:, 3:, :]
        )
    ) < 1e-12

    # Editing position 0 drops the whole cache; recomputation prefills afresh.
    drop_prefill = session.prefill([1, 2, 3])
    assert drop_prefill.cache_id is not None
    replacement = session.recompute_after_token_edit(
        drop_prefill.cache_id, 0, [7, 8]
    )
    assert replacement.binding is not None
    assert replacement.binding.input_token_ids_hash == hash_token_ids([7, 8])
    uncached_replacement = session.forward([7, 8])
    assert np.max(
        np.abs(
            session.read_tensor(replacement.raw_logits_handle)
            - session.read_tensor(uncached_replacement.raw_logits_handle)
        )
    ) < 1e-12
    with pytest.raises(StaleCacheBindingError):
        session.bound_prefix(drop_prefill.cache_id)

    explicit_drop = session.prefill([1, 2, 3])
    assert explicit_drop.cache_id is not None
    dropped = session.invalidate_from_position(0, cache_id=explicit_drop.cache_id)
    assert dropped.dropped is True
    assert dropped.surviving_prefix_length == 0
    assert explicit_drop.cache_id in dropped.dropped_cache_ids
    with pytest.raises(StaleCacheBindingError):
        session.bound_prefix(explicit_drop.cache_id)

    # Multi-cache invalidation truncates affected caches and preserves shorter ones.
    long_cache = session.prefill([1, 2, 3, 4, 5])
    short_cache = session.prefill([1, 2])
    result = session.invalidate_from_position(3)
    assert result.cache_id is None
    assert long_cache.cache_id in result.truncated_cache_ids
    assert session.bound_prefix(long_cache.cache_id).seq_len == 3
    assert short_cache.cache_id not in result.truncated_cache_ids
    assert session.bound_prefix(short_cache.cache_id).seq_len == 2


def test_adapter_checkpoint_and_baseline_operations_in_session(
    manager: ModelSessionManager, tmp_path: Path
) -> None:
    session = manager.open_session(session_id="ops")
    ids = [1, 2, 3, 4]
    baseline = session.read_tensor(session.forward(ids).raw_logits_handle)

    zero = session.attach_adapter(_adapter_spec("zero", b_init_scale=0.0))
    assert zero.is_zero
    assert np.array_equal(
        session.read_tensor(session.forward(ids).raw_logits_handle), baseline
    )
    session.detach_adapter("zero")
    assert session.backend.active_adapter_ids == ()

    nonzero = session.attach_adapter(_adapter_spec("nonzero", b_init_scale=0.1))
    assert not nonzero.is_zero
    adapted = session.read_tensor(session.forward(ids).raw_logits_handle)
    assert np.max(np.abs(adapted - baseline)) > 1e-6
    session.set_active_adapters([])
    assert np.array_equal(
        session.read_tensor(session.forward(ids).raw_logits_handle), baseline
    )
    session.set_active_adapters(["nonzero"])
    session.reset_adapters()
    assert np.array_equal(
        session.read_tensor(session.forward(ids).raw_logits_handle), baseline
    )
    session.attach_adapter(_adapter_spec("again", b_init_scale=0.1))
    session.reset_baseline()
    assert np.array_equal(
        session.read_tensor(session.forward(ids).raw_logits_handle), baseline
    )
    assert session.capability_report.identity == session.identity

    checkpoint_dir = tmp_path / "session-ckpt"
    manifest = session.save_checkpoint(checkpoint_dir, extra_metadata={"who": "test"})
    assert manifest.weights_sha256 == session.backend.base_weights_sha256
    # Mutate the session clone, then load the saved checkpoint back.
    override = np.array(session.backend.parameters["blocks.0.attn.w_q"], copy=True)
    override[0, 0] += 0.2
    session.apply_weight_overrides({"blocks.0.attn.w_q": override})
    assert np.max(
        np.abs(session.read_tensor(session.forward(ids).raw_logits_handle) - baseline)
    ) > 1e-6
    cache = session.prefill([1, 2, 3])
    identity = session.load_checkpoint(checkpoint_dir)
    assert identity.checkpoint_hash == manifest.weights_sha256
    assert np.array_equal(
        session.read_tensor(session.forward(ids).raw_logits_handle), baseline
    )
    with pytest.raises(StaleCacheBindingError):
        session.decode_with_cache(cache.cache_id, [4])

    other = ReferenceTransformer(ReferenceTransformerConfig(d_model=16, n_heads=2))
    other_dir = tmp_path / "other-ckpt"
    other.save_checkpoint(other_dir)
    with pytest.raises(SessionBackendMismatchError):
        session.load_checkpoint(other_dir)


def test_capability_gating_blocks_disabled_operation_in_session() -> None:
    backend = ReferenceTransformer(
        ReferenceTransformerConfig(disabled_capabilities=("activation_edit",))
    )
    manager = ModelSessionManager(backend=backend)
    try:
        session = manager.open_session(session_id="gated")
        assert not session.capability_report.is_enabled(
            ResearchCapability.ACTIVATION_EDIT
        )
        session.forward([1, 2, 3])
        steering = np.ones((1, 1, session.backend.config.d_model))
        with pytest.raises(UnsupportedOperationError) as exc_info:
            session.forward(
                [1, 2, 3],
                edits=(ActivationEdit.add("blocks.0.attn_out", steering),),
            )
        assert exc_info.value.capability == "activation_edit"
        assert "disabled_capabilities" in exc_info.value.reason
    finally:
        manager.close()


def test_tiny_handle_store_failure_releases_partial_handles_and_cache() -> None:
    store = TensorHandleStore(max_bytes=128, max_handles=8)
    manager = ModelSessionManager(tensor_store=store)
    try:
        session = manager.open_session(session_id="tiny-store")
        with pytest.raises(TensorHandleCapacityError):
            session.prefill([1, 2, 3])
        assert session.active_prefixes() == ()
        assert store.handle_count == 0
        with pytest.raises(TensorHandleCapacityError):
            session.forward([1, 2, 3])
        assert store.handle_count == 0
    finally:
        manager.close()


def test_gradient_context_lifecycle_and_mutation_lockout(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="grad-lifecycle")
    ids = [1, 2, 3, 4]
    logits = session.read_tensor(session.forward(ids).raw_logits_handle)
    upstream = np.zeros_like(logits)
    upstream[0, -1, 7] = 1.0
    context = session.gradient_context(taps=("blocks.0.resid_pre",))
    with pytest.raises(GradientContextLifecycleError):
        session.gradient_context()
    with pytest.raises(GradientContextLifecycleError):
        session.attach_adapter(_adapter_spec("blocked"))
    with context as active:
        result = active.backward_from_logits(ids, upstream)
        assert np.isfinite(result.loss)
        assert "blocks.0.resid_pre" in result.activation_gradients
        with pytest.raises(GradientContextLifecycleError):
            session.invalidate_all_caches()
    assert context.closed is True
    assert session._active_gradient_context is None
    with pytest.raises(GradientContextLifecycleError):
        context.backward_from_logits(ids, upstream)
    # Mutations work again after context close.
    session.attach_adapter(_adapter_spec("after-close"))
    session.reset_adapters()

    ce_context = session.gradient_context()
    ce_context.close()
    ce_context.close()
    with pytest.raises(GradientContextLifecycleError):
        ce_context.backward_cross_entropy(ids, [2, 3, 4, 5])


def _wait_for(predicate: object, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():  # type: ignore[operator]
            return
        time.sleep(0.005)
    raise AssertionError("condition was not met before timeout")


def test_fair_reentrant_lock_timeout_cancel_and_fifo_order(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="locks")
    lock = manager.session_lock(session.session_id)
    with manager.acquire(session.session_id):
        # Reentrant acquisition succeeds on the owning thread.
        with manager.acquire(session.session_id):
            assert lock.owner_thread_id == threading.get_ident()
            assert lock.depth == 2
        assert lock.depth == 1

    errors: list[type[BaseException]] = []

    def try_timeout() -> None:
        try:
            with manager.acquire(session.session_id, timeout_s=0.03):
                errors.append(None)  # type: ignore[arg-type]
        except BaseException as exc:
            errors.append(type(exc))

    with manager.acquire(session.session_id):
        worker = threading.Thread(target=try_timeout)
        worker.start()
        worker.join(timeout=2.0)
    assert errors == [SessionLockTimeoutError]

    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(SessionLockCancelledError), manager.acquire(
        session.session_id, cancel_event=cancelled
    ):
        pass

    # FIFO fairness: waiter A queued before B must acquire first.
    order: list[str] = []
    acquired_a = threading.Event()
    release_a = threading.Event()

    def waiter(name: str, hold: bool) -> None:
        with manager.acquire(session.session_id):
            order.append(name)
            if hold:
                acquired_a.set()
                release_a.wait(timeout=2.0)

    lock.acquire()
    thread_a = threading.Thread(target=waiter, args=("A", True))
    thread_a.start()
    _wait_for(lambda: lock.waiter_count == 1)
    thread_b = threading.Thread(target=waiter, args=("B", False))
    thread_b.start()
    _wait_for(lambda: lock.waiter_count == 2)
    lock.release()
    assert acquired_a.wait(timeout=2.0)
    release_a.set()
    thread_a.join(timeout=2.0)
    thread_b.join(timeout=2.0)
    assert order == ["A", "B"]
    assert lock.is_locked is False


def test_session_fork_close_and_manager_registry(
    manager: ModelSessionManager,
) -> None:
    source = manager.open_session(session_id="source")
    source.attach_adapter(_adapter_spec("fork-lora", b_init_scale=0.05))
    prefill = source.prefill([1, 2, 3])
    assert prefill.cache_id is not None
    handle = source.forward([1, 2, 3]).raw_logits_handle

    forked = manager.fork_session("source", new_session_id="forked")
    assert forked.session_id == "forked"
    assert forked.backend.active_adapter_ids == source.backend.active_adapter_ids
    assert forked.backend.base_weights_sha256 == source.backend.base_weights_sha256
    forked_prefixes = forked.active_prefixes()
    assert len(forked_prefixes) == 1
    assert forked_prefixes[0].binding == prefill.binding
    assert forked_prefixes[0].kv_digest == source.bound_prefix(prefill.cache_id).kv_digest
    forked_decode = forked.decode_with_cache(forked_prefixes[0].cache_id, [4])
    assert forked_decode.binding is not None
    assert forked_decode.binding.positions == (0, 1, 2, 3)
    # Mutating fork session does not change source generation or cache.
    source_generation = source.generation
    forked.invalidate_all_caches()
    assert source.generation == source_generation
    assert source.bound_prefix(prefill.cache_id).seq_len == 3

    assert len(manager.list_sessions()) == 2
    assert manager.get_session("source") is source
    manager.close_session("source")
    assert source.closed is True
    assert manager.tensor_store.contains(handle.handle_id) is False
    with pytest.raises(SessionClosedError):
        source.forward([1, 2, 3])
    with pytest.raises(SessionClosedError):
        source.prefill([1, 2])
    with pytest.raises(SessionNotFoundError):
        manager.get_session("source")
    manager.close_session("source")
    manager.close()
    assert forked.closed is True
