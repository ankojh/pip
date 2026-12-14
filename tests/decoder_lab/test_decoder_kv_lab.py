"""KV cache inspection, editing, quantization, sink retention and invalidation tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pip_workbenches.decoder import (
    ATTENTION_SINK_CITATION,
    KV_FEATURE_ORDER,
    KV_TENSOR_AXES,
    KVCacheLab,
    KVCoordinateError,
    KVCoordinates,
    KVEdit,
    KVEditedCache,
    KVLabError,
    KVLabFeature,
    KVQuantizedCache,
    inspect_kv_tensor,
    quantize_kv_cache,
    retain_attention_sinks,
    selective_eviction,
)
from pip_workbenches.session.handles import HandleLifetime
from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.parity import ParityTolerance
from pip_workbenches.session.probes import ResearchCapability, UnsupportedOperationError
from pip_workbenches.session.reference_backend import (
    AdapterSpec,
    ChatMessage,
    KVCacheState,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    encode_chat,
)
from pip_workbenches.session.session import (
    ModelSession,
    ModelSessionManager,
    StaleCacheBindingError,
)

CONFIG = ReferenceTransformerConfig(max_seq_len=512)


def _prompt(text: str = "kv cache lab prompt with enough tokens") -> tuple[int, ...]:
    return encode_chat(
        (ChatMessage(role="user", content=text),), assistant_prefix=""
    ).token_ids


def _release(session: ModelSession, result: object) -> None:
    assert hasattr(result, "raw_logits_handle")
    session.release_handle(result.raw_logits_handle)  # type: ignore[attr-defined]
    session.release_handle(result.constrained_logits_handle)  # type: ignore[attr-defined]
    for handle in result.tap_handles.values():  # type: ignore[attr-defined]
        session.release_handle(handle)


def _prefill(session: ModelSession, tokens: tuple[int, ...]) -> str:
    result = session.prefill(tokens)
    cache_id = result.cache_id
    _release(session, result)
    assert cache_id is not None
    return cache_id


@pytest.fixture()
def manager() -> ModelSessionManager:
    instance = ModelSessionManager(backend=ReferenceTransformer(CONFIG))
    try:
        yield instance
    finally:
        instance.close()


def test_named_tensor_inspection_uses_m5_tensor_handle_store(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="kv-inspect")
    prefix = _prompt()
    cache_id = _prefill(session, prefix[:-1])
    lab = KVCacheLab(session)
    statuses = lab.feature_statuses()
    assert [status.feature for status in statuses] == list(KV_FEATURE_ORDER)
    assert all(status.enabled for status in statuses)
    assert all("kv_fork_edit" in status.reason for status in statuses)

    coordinates = KVCoordinates(
        kind="k", layer=0, kv_head=1, sequence_pos=2, head_dim=3
    )
    before_count = session.tensor_store.handle_count
    inspected = lab.inspect(cache_id, coordinates)
    assert session.tensor_store.handle_count == before_count + 1
    assert inspected.coordinates == coordinates
    assert inspected.axes == KV_TENSOR_AXES
    assert inspected.dtype == "float64"
    assert inspected.shape == (
        1,
        session.backend.config.n_heads,
        len(prefix) - 1,
        session.backend.config.head_dim,
    )
    assert inspected.byte_size == int(np.prod(inspected.shape)) * 8
    assert inspected.handle.axes == KV_TENSOR_AXES
    assert inspected.handle.shape == inspected.shape
    assert inspected.handle.dtype == "float64"
    assert inspected.handle.byte_size == inspected.byte_size
    assert inspected.handle.lifetime_scope is HandleLifetime.STEP
    assert session.tensor_store.contains(inspected.handle.handle_id, session_id=session.session_id)
    stored = session.read_tensor(inspected.handle, copy=True)
    assert stored.shape == inspected.shape
    assert float(stored[0, 1, 2, 3]) == pytest.approx(inspected.value)
    descriptor = inspected.tensor_descriptor
    encoded = json.dumps(descriptor, sort_keys=True)
    assert "ndarray" not in encoded and "raw_tensor" not in encoded
    session.release_handle(inspected.handle)
    assert session.tensor_store.handle_count == before_count

    value_edit = KVCoordinates(
        kind="v", layer=1, kv_head=0, sequence_pos=0, head_dim=0
    )
    assert lab.inspect(cache_id, value_edit).coordinates.kind == "v"

    with pytest.raises(KVCoordinateError):
        lab.inspect(
            cache_id,
            KVCoordinates(
                kind="k", layer=99, kv_head=0, sequence_pos=0, head_dim=0
            ),
        )
    with pytest.raises(KVCoordinateError):
        lab.inspect(
            cache_id,
            KVCoordinates(
                kind="k", layer=0, kv_head=99, sequence_pos=0, head_dim=0
            ),
        )
    with pytest.raises(KVCoordinateError):
        lab.inspect(
            cache_id,
            KVCoordinates(
                kind="k", layer=0, kv_head=0, sequence_pos=0, head_dim=999
            ),
        )
    with pytest.raises(KVCoordinateError):
        lab.inspect(
            cache_id,
            KVCoordinates(
                kind="k", layer=0, kv_head=0, sequence_pos=999, head_dim=0
            ),
        )
    standalone = inspect_kv_tensor(
        session,
        cache_id,
        KVCoordinates(
            kind="k", layer=0, kv_head=0, sequence_pos=0, head_dim=0
        ),
    )
    session.release_handle(standalone.handle)


def test_named_kv_edits_fork_isolated_and_decode_differs(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="kv-edit")
    prefix = _prompt("kv edit prompt")
    suffix = (ord("?"),)
    full = (*prefix, *suffix)
    cache_id = _prefill(session, prefix)
    lab = KVCacheLab(session)
    baseline_digest = session.bound_prefix(cache_id).kv_digest
    edits = (
        KVEdit(
            coordinates=KVCoordinates(
                kind="k", layer=0, kv_head=0, sequence_pos=0, head_dim=0
            ),
            operation="set",
            value=10.0,
        ),
        KVEdit(
            coordinates=KVCoordinates(
                kind="v", layer=0, kv_head=0, sequence_pos=1, head_dim=1
            ),
            operation="add",
            value=2.0,
        ),
        KVEdit(
            coordinates=KVCoordinates(
                kind="k", layer=1, kv_head=1, sequence_pos=2, head_dim=2
            ),
            operation="scale",
            value=0.5,
        ),
        KVEdit(
            coordinates=KVCoordinates(
                kind="v", layer=1, kv_head=1, sequence_pos=2, head_dim=2
            ),
            operation="zero",
        ),
    )
    edited = lab.edit(cache_id, edits)
    assert isinstance(edited, KVEditedCache)
    assert edited.baseline_digest == baseline_digest
    assert edited.edited_digest != baseline_digest
    assert edited.changed_element_count == len(edits)
    assert [record.operation for record in edited.edits] == [
        "set",
        "add",
        "scale",
        "zero",
    ]
    assert edited.edits[0].after == pytest.approx(10.0)
    assert edited.edits[3].after == 0.0
    assert session.bound_prefix(cache_id).kv_digest == baseline_digest

    descriptor = edited.descriptor()
    assert descriptor["baseline_digest"] == baseline_digest
    assert descriptor["edited_digest"] == edited.edited_digest
    assert descriptor["changed_element_count"] == len(edits)
    assert "ndarray" not in json.dumps(descriptor, sort_keys=True)

    baseline_logits = lab.decode_edited(
        KVEditedCache(
            cache_id=cache_id,
            baseline_digest=baseline_digest,
            edited_digest=baseline_digest,
            cache=session._caches[cache_id].cache,  # type: ignore[union-attr]
            edits=(),
            changed_element_count=0,
            feature=KVLabFeature.RAW_KV_EDIT,
        ),
        suffix,
    )
    edited_logits = lab.decode_edited(edited, suffix)
    assert edited_logits.shape == (1, 1, session.backend.config.vocab_size)
    baseline_uncached = session.forward(full)
    try:
        expected = session.read_tensor(baseline_uncached.raw_logits_handle, copy=True)[
            :, -1:, :
        ]
    finally:
        _release(session, baseline_uncached)
    assert np.allclose(baseline_logits, expected, atol=1e-9)
    assert float(np.max(np.abs(edited_logits - expected))) > 0.0

    comparison = lab.compare_cached_vs_uncached(
        cache_id, full, edited_cache=edited
    )
    assert comparison.source == "edited_cache"
    assert comparison.passed is False
    assert comparison.max_abs_error > 0.0
    assert comparison.edited_digest == edited.edited_digest
    assert comparison.baseline_digest == baseline_digest
    assert session.bound_prefix(cache_id).kv_digest == baseline_digest


def test_prefix_reuse_parity_restore_and_stale_cache_binding(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="kv-parity")
    prefix = _prompt("kv prefix parity prompt")
    suffix = (ord("?"), ord("!"))
    full = (*prefix, *suffix)
    cache_id = _prefill(session, prefix)
    lab = KVCacheLab(session)

    reused = lab.reuse_prefix(cache_id, suffix)
    assert reused.cache_id == cache_id
    assert reused.child_cache_id != cache_id
    assert reused.suffix_token_ids == suffix
    assert reused.positions == (len(prefix), len(prefix) + 1)
    assert reused.raw_logits.shape == (1, 2, session.backend.config.vocab_size)
    assert reused.binding_descriptor["prefix_cache_id"] == cache_id
    assert reused.binding_descriptor["prefix_seq_len"] == len(prefix)

    uncached = session.forward(full)
    try:
        expected_suffix = session.read_tensor(uncached.raw_logits_handle, copy=True)[
            :, len(prefix) :, :
        ]
    finally:
        _release(session, uncached)
    assert np.allclose(reused.raw_logits, expected_suffix, atol=1e-9)

    parity = lab.compare_cached_vs_uncached(cache_id, full)
    assert parity.source == "bound_cache"
    assert parity.passed is True
    assert parity.dtype is ResearchDtype.FLOAT64
    assert parity.tolerance.max_abs_error == pytest.approx(1e-9)
    assert parity.max_abs_error <= parity.tolerance.max_abs_error
    assert parity.prefix_len == len(prefix)
    assert parity.compared_positions == (len(prefix), len(prefix) + 1)

    snapshot = lab.snapshot_baseline(cache_id)
    restored = lab.restore_baseline(
        cache_id,
        snapshot_cache_id=snapshot.cache_id,
        expected_snapshot_digest=snapshot.kv_digest,
    )
    assert restored.restored_digest == snapshot.kv_digest
    assert restored.restored_identity_matches is True
    assert restored.binding["input_token_ids_hash"] == snapshot.binding.input_token_ids_hash
    assert lab.compare_cached_vs_uncached(cache_id, full).passed is True


def test_selective_eviction_and_attention_sink_retention(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="kv-evict")
    prefix = _prompt("kv eviction prompt long enough for sinks and windows")
    assert len(prefix) > 12
    cache_id = _prefill(session, prefix)
    lab = KVCacheLab(session)
    sink = lab.retain_sinks(cache_id, sink_tokens=4, recent_window=4)
    assert sink.original_positions == tuple(range(len(prefix)))
    assert sink.retained_positions == tuple(
        range(4)
    ) + tuple(range(len(prefix) - 4, len(prefix)))
    assert sink.removed_token_count == len(prefix) - 8
    assert sink.citation == ATTENTION_SINK_CITATION
    assert "Xiao et al., 2024" in sink.citation
    assert "StreamingLLM" in sink.citation
    descriptor = sink.descriptor()
    assert descriptor["citation"] == ATTENTION_SINK_CITATION
    assert descriptor["implementation_revision"] == "m7.3.attention-sink-retention.v1"
    assert descriptor["retained_positions"] == list(sink.retained_positions)

    evicted = lab.evict(cache_id, evict_positions=(1, 2, 3))
    assert len(evicted.positions) == len(prefix) - 3
    assert 1 not in evicted.positions and 2 not in evicted.positions
    assert evicted.changed_element_count == 3
    assert evicted.feature is KVLabFeature.SELECTIVE_EVICTION

    short_prefix = (1, 2, 3, 4)
    short_cache = session.backend.forward(
        short_prefix, return_cache=True
    ).kv_cache
    assert short_cache is not None
    short_sink = retain_attention_sinks(
        short_cache, sink_tokens=4, recent_window=4
    )
    assert short_sink.retained_positions == (0, 1, 2, 3)
    assert short_sink.removed_token_count == 0
    with pytest.raises(KVLabError):
        retain_attention_sinks(short_cache, sink_tokens=0, recent_window=4)
    with pytest.raises(KVLabError):
        retain_attention_sinks(short_cache, sink_tokens=2, recent_window=0)
    with pytest.raises(KVLabError):
        selective_eviction(short_cache, evict_positions=(0,), keep_positions=(1,))
    with pytest.raises(KVCoordinateError):
        selective_eviction(short_cache, evict_positions=(999,))
    with pytest.raises(KVLabError):
        selective_eviction(short_cache, evict_positions=(0, 1, 2, 3))

    # Cached-vs-uncached decode still runs over a sink-retained cache fork.
    full = (*prefix, ord("?"))
    sink_compare = lab.compare_cached_vs_uncached(
        cache_id, full, edited_cache=sink
    )
    assert sink_compare.source == "edited_cache"
    assert sink_compare.dtype is ResearchDtype.FLOAT64


def test_int8_quantization_readout_and_declared_tolerance(
    manager: ModelSessionManager,
) -> None:
    session = manager.open_session(session_id="kv-quant")
    prefix = _prompt("kv quantization prompt")
    full = (*prefix, ord("?"))
    cache_id = _prefill(session, prefix)
    lab = KVCacheLab(session)
    for granularity in ("per_token", "per_head"):
        quantized = lab.quantize(cache_id, granularity=granularity)
        assert isinstance(quantized, KVQuantizedCache)
        report = quantized.report
        assert report.granularity == granularity
        assert report.quantized_dtype == "int8"
        assert report.original_dtype == "float64"
        assert report.original_byte_size > 0
        assert report.quantized_byte_size == report.original_byte_size // 8
        assert report.scale_byte_size > 0
        assert report.total_quantized_bytes < report.original_byte_size
        assert report.compression_ratio > 1.0
        assert report.max_abs_error > 0.0
        assert report.mean_abs_error > 0.0
        assert report.rmse > 0.0
        assert len(report.per_layer_max_abs_errors) == 2
        assert quantized.cache.positions == tuple(range(len(prefix)))
        assert quantized.cache.byte_size == report.original_byte_size
        assert quantized.cache.digest() != session.bound_prefix(cache_id).kv_digest

        strict = lab.compare_cached_vs_uncached(
            cache_id, full, edited_cache=quantized
        )
        assert strict.source == "edited_cache"
        assert strict.dtype is ResearchDtype.FLOAT64
        assert strict.tolerance.max_abs_error == pytest.approx(1e-9)
        assert strict.max_abs_error > strict.tolerance.max_abs_error
        assert strict.passed is False
        loose_tolerance = ParityTolerance(max_abs_error=10.0, max_rel_error=10.0)
        loose = lab.compare_cached_vs_uncached(
            cache_id, full, edited_cache=quantized, tolerance=loose_tolerance
        )
        assert loose.passed is True
        assert loose.tolerance == loose_tolerance
        assert loose.max_abs_error == pytest.approx(strict.max_abs_error)

    zero_cache = KVCacheState(
        k=(np.zeros((1, 2, 3, 4), dtype=np.float64),),
        v=(np.zeros((1, 2, 3, 4), dtype=np.float64),),
        positions=(0, 1, 2),
        dtype=ResearchDtype.FLOAT64,
    )
    zero_quantized = quantize_kv_cache(zero_cache, granularity="per_token")
    assert zero_quantized.report.max_abs_error == 0.0
    assert zero_quantized.report.rmse == 0.0


def test_unsupported_backend_disables_kv_operations_with_concrete_reason() -> None:
    disabled_backend = ReferenceTransformer(
        ReferenceTransformerConfig(
            max_seq_len=512, disabled_capabilities=("kv_fork_edit",)
        )
    )
    manager = ModelSessionManager(backend=disabled_backend)
    try:
        session = manager.open_session(session_id="kv-disabled")
        lab = KVCacheLab(session)
        statuses = lab.feature_statuses()
        assert len(statuses) == len(KV_FEATURE_ORDER)
        assert all(status.enabled is False for status in statuses)
        for status in statuses:
            assert status.required_capability is ResearchCapability.KV_FORK_EDIT
            assert "not demonstrated" in status.reason
            assert "kv_fork_edit" in status.reason
            assert "disabled_capabilities" in status.reason
        coordinates = KVCoordinates(
            kind="k", layer=0, kv_head=0, sequence_pos=0, head_dim=0
        )
        for operation in (
            lambda: lab.inspect("any", coordinates),
            lambda: lab.edit("any", ()),
            lambda: lab.evict("any", evict_positions=(0,)),
            lambda: lab.quantize("any"),
            lambda: lab.retain_sinks("any"),
            lambda: lab.reuse_prefix("any", (1,)),
            lambda: lab.compare_cached_vs_uncached("any", (1, 2)),
            lambda: lab.snapshot_baseline("any"),
        ):
            with pytest.raises(UnsupportedOperationError) as exc:
                operation()
            assert exc.value.capability == "kv_fork_edit"
            assert "disabled_capabilities" in exc.value.reason
            assert exc.value.to_dict()["capability"] == "kv_fork_edit"
    finally:
        manager.close()


def test_cache_invalidation_after_prompt_adapter_and_model_changes(
    manager: ModelSessionManager, tmp_path: Path
) -> None:
    session = manager.open_session(session_id="kv-stale")
    prompt = _prompt("kv stale invalidation prompt")

    # Prompt edit invalidation: editing position 0 drops the cached prefix.
    cache_id = _prefill(session, prompt)
    invalidation = session.invalidate_from_position(0, cache_id=cache_id)
    assert invalidation.dropped is True
    with pytest.raises(StaleCacheBindingError):
        session.decode_with_cache(cache_id, (1,))
    with pytest.raises(StaleCacheBindingError):
        KVCacheLab(session).inspect(
            cache_id,
            KVCoordinates(
                kind="k", layer=0, kv_head=0, sequence_pos=0, head_dim=0
            ),
        )

    # Adapter change invalidates every bound cache and bumps generation.
    cache_id = _prefill(session, prompt)
    adapter = AdapterSpec(
        adapter_id="kv-stale-adapter",
        rank=2,
        alpha=4.0,
        target_modules=("attn.w_q", "attn.w_k", "attn.w_v", "attn.w_o", "mlp.fc1", "mlp.fc2"),
        seed=3,
        b_init_scale=0.0,
    )
    session.attach_adapter(adapter)
    with pytest.raises(StaleCacheBindingError) as adapter_exc:
        session.decode_with_cache(cache_id, (1,))
    assert adapter_exc.value.to_dict()["error_code"] == "stale_cache_binding"
    with pytest.raises(StaleCacheBindingError):
        KVCacheLab(session).compare_cached_vs_uncached(
            cache_id, (*prompt, ord("?"))
        )

    # Model/weight change invalidates caches loudly.
    cache_id = _prefill(session, prompt)
    parameters = session.backend.parameters
    target_key = "blocks.0.attn.w_q"
    override = np.array(parameters[target_key], copy=True)
    override[0, 0] = override[0, 0] + 0.01
    session.apply_weight_overrides({target_key: override})
    with pytest.raises(StaleCacheBindingError):
        session.decode_with_cache(cache_id, (1,))
    with pytest.raises(StaleCacheBindingError):
        KVCacheLab(session).retain_sinks(cache_id)

    # Checkpoint load also marks bound caches stale.
    session.reset_baseline()
    cache_id = _prefill(session, prompt)
    session.save_checkpoint(tmp_path / "checkpoint")
    session.load_checkpoint(tmp_path / "checkpoint")
    with pytest.raises(StaleCacheBindingError):
        session.decode_with_cache(cache_id, (1,))
    with pytest.raises(StaleCacheBindingError):
        KVCacheLab(session).reuse_prefix(cache_id, (1,))
