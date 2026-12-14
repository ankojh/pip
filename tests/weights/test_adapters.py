"""LoRA adapter lifecycle, mandatory cache invalidation and bake tests."""

from __future__ import annotations

import numpy as np
import pytest
from weights_support import (
    file_digest_map,
    logits_of,
    make_base,
    sample_tokens,
)

from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.parity import compare_arrays, tolerance_for
from pip_workbenches.session.reference_backend import AdapterSpec, LoRAAdapter
from pip_workbenches.session.session import ModelSession, StaleCacheBindingError
from pip_workbenches.weights import (
    LoRAAdapterManager,
    WeightAdapterError,
    WeightCheckpointManager,
    WeightOperation,
    WeightSurgeon,
)


def _session_logits(session: ModelSession, tokens: tuple[int, ...]) -> np.ndarray:
    result = session.forward(tokens)
    try:
        raw = session.read_tensor(result.raw_logits_handle, copy=True)
    finally:
        session.release_handle(result.raw_logits_handle)
        session.release_handle(result.constrained_logits_handle)
    return np.asarray(raw, dtype=np.float64)


def _spec(
    adapter_id: str,
    *,
    seed: int = 1,
    alpha: float = 4.0,
    rank: int = 2,
    b_init_scale: float = 0.1,
) -> AdapterSpec:
    return AdapterSpec(
        adapter_id=adapter_id,
        rank=rank,
        alpha=alpha,
        target_modules=("attn.w_q", "mlp.fc1"),
        seed=seed,
        b_init_scale=b_init_scale,
    )


def test_attach_scale_stack_hot_swap_detach_reset_invalidate_caches(
    manager: WeightCheckpointManager,
) -> None:
    _backend, base = make_base(manager)
    base_before = file_digest_map(base.root)
    base_sha = base.weights_sha256
    adapter = LoRAAdapterManager(base, manager=manager)
    try:
        assert adapter.active_adapter_ids == ()
        baseline = _session_logits(adapter.session, sample_tokens())

        # Attach invalidates a previously live prefix cache.
        first_cache = adapter.session.prefill([1, 2, 3])
        assert first_cache.cache_id is not None
        attach_report = adapter.attach(spec=_spec("a1"), multiplier=1.5)
        assert attach_report.action == "attach"
        assert attach_report.effective_scale == pytest.approx(3.0)
        assert attach_report.alpha_over_rank == pytest.approx(2.0)
        assert attach_report.multiplier == 1.5
        assert attach_report.caches_invalidated is True
        assert attach_report.prefixes_invalidated == 1
        assert attach_report.generation_after > attach_report.generation_before
        assert adapter.active_adapter_ids == ("a1",)
        with pytest.raises(StaleCacheBindingError):
            adapter.session.decode_with_cache(first_cache.cache_id, [4])

        adapted_after_attach = _session_logits(adapter.session, sample_tokens())
        assert np.max(np.abs(adapted_after_attach - baseline)) > 1e-6

        # Scale (alpha/r via alpha change and explicit multiplier) invalidates.
        scale_cache = adapter.session.prefill([1, 2, 3, 4])
        assert scale_cache.cache_id is not None
        scaled = adapter.scale("a1", alpha=2.0, multiplier=1.0)
        assert scaled.action == "scale"
        assert scaled.alpha == 2.0
        assert scaled.alpha_over_rank == pytest.approx(1.0)
        assert scaled.effective_scale == pytest.approx(1.0)
        assert scaled.caches_invalidated is True
        assert scaled.prefixes_invalidated == 1
        with pytest.raises(StaleCacheBindingError):
            adapter.session.decode_with_cache(scale_cache.cache_id, [5])
        scaled_logits = _session_logits(adapter.session, sample_tokens())
        assert not np.array_equal(scaled_logits, adapted_after_attach)

        # Attach a second adapter inactive, then stack active order.
        second = adapter.attach(spec=_spec("a2", seed=9), activate=False)
        assert second.action == "attach"
        assert "a2" not in adapter.active_adapter_ids
        stack_cache = adapter.session.prefill([1, 2, 3])
        assert stack_cache.cache_id is not None
        stack_report = adapter.stack(("a2", "a1"))
        assert stack_report.action == "stack"
        assert stack_report.active_adapter_ids == ("a2", "a1")
        assert stack_report.caches_invalidated is True
        with pytest.raises(StaleCacheBindingError):
            adapter.session.decode_with_cache(stack_cache.cache_id, [4])

        # Hot-swap a1 in place preserves the stack order and invalidates caches.
        swap_cache = adapter.session.prefill([1, 2, 3])
        assert swap_cache.cache_id is not None
        old_digest = adapter.session.backend.adapter("a1").digest()
        swapped = adapter.hot_swap(spec=_spec("a1", seed=77, b_init_scale=0.2))
        assert swapped.action == "hot_swap"
        assert swapped.active_adapter_ids == ("a2", "a1")
        assert swapped.digest is not None and swapped.digest != old_digest
        assert swapped.caches_invalidated is True
        with pytest.raises(StaleCacheBindingError):
            adapter.session.decode_with_cache(swap_cache.cache_id, [4])

        # Detach invalidates caches and leaves the other adapter active.
        detach_cache = adapter.session.prefill([1, 2, 3])
        assert detach_cache.cache_id is not None
        detached = adapter.detach("a2")
        assert detached.action == "detach"
        assert detached.active_adapter_ids == ("a1",)
        assert detached.caches_invalidated is True
        with pytest.raises(StaleCacheBindingError):
            adapter.session.decode_with_cache(detach_cache.cache_id, [4])

        # Reset invalidates caches and restores baseline forward behaviour.
        reset_cache = adapter.session.prefill([1, 2, 3])
        assert reset_cache.cache_id is not None
        reset = adapter.reset()
        assert reset.action == "reset"
        assert reset.active_adapter_ids == ()
        assert reset.caches_invalidated is True
        with pytest.raises(StaleCacheBindingError):
            adapter.session.decode_with_cache(reset_cache.cache_id, [4])
        restored = _session_logits(adapter.session, sample_tokens())
        assert np.array_equal(restored, baseline)

        assert adapter.session.backend.base_weights_sha256 == base_sha
        assert file_digest_map(base.root) == base_before
        assert manager.verify_base(base_sha).passed

        adapter.attach(spec=_spec("a3"))
        with pytest.raises(WeightAdapterError, match="already attached"):
            adapter.attach(spec=_spec("a3"))
        with pytest.raises(WeightAdapterError, match="not attached"):
            adapter.detach("missing")
        with pytest.raises(WeightAdapterError, match="requires multiplier"):
            adapter.scale("a3")
        with pytest.raises(WeightAdapterError, match="positive"):
            adapter.scale("a3", alpha=-1.0)
        adapter.reset()
        with pytest.raises(WeightAdapterError, match="no adapter"):
            adapter.bake()
    finally:
        adapter.close()


def test_adapter_bake_matches_adapted_logits_and_records_scaling(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
) -> None:
    backend, base = make_base(manager)
    base_before = file_digest_map(base.root)
    base_sha = base.weights_sha256
    tokens = sample_tokens()
    baseline_logits = logits_of(backend, tokens)
    adapter = LoRAAdapterManager(base, manager=manager)
    try:
        report = adapter.attach(spec=_spec("bake-a1", seed=3), multiplier=1.25)
        assert report.effective_scale == pytest.approx(2.5)
        adapter.attach(spec=_spec("bake-a2", seed=5), activate=False)
        stack = adapter.stack(("bake-a1", "bake-a2"))
        assert stack.active_adapter_ids == ("bake-a1", "bake-a2")

        diff = adapter.baseline_diff(tokens)
        assert diff.base_weights_unchanged is True
        assert diff.active_adapter_ids == ("bake-a1", "bake-a2")
        assert diff.parameter_delta_l2 > 0.0
        assert diff.parameter_delta_max_abs > 0.0
        assert diff.changed_parameter_fraction > 0.0
        assert diff.logits_max_abs_diff > 1e-6
        assert diff.generation == adapter.session.generation

        adapted_logits = _session_logits(adapter.session, tokens)
        baked = adapter.bake(artifact_id="baked-stack")
        assert baked.manifest.operation is WeightOperation.LORA_BAKE
        assert baked.manifest.artifact_kind.value == "weights"
        assert baked.manifest.base_lineage.base_weights_sha256 == base_sha
        assert [item.adapter_id for item in baked.manifest.adapter_scaling] == [
            "bake-a1",
            "bake-a2",
        ]
        first_scaling = baked.manifest.adapter_scaling[0]
        assert first_scaling.rank == 2
        assert first_scaling.alpha == 4.0
        assert first_scaling.alpha_over_rank == pytest.approx(2.0)
        assert first_scaling.multiplier == pytest.approx(1.25)
        assert first_scaling.effective_scale == pytest.approx(2.5)
        assert len(first_scaling.digest) == 64
        assert baked.manifest.operation_parameters["adapter_ids"] == [
            "bake-a1",
            "bake-a2",
        ]
        assert baked.manifest.resource_usage.planned_peak_bytes is not None
        assert baked.manifest.resource_usage.measured_peak_bytes is not None
        assert baked.manifest.resource_usage.planned_disk_bytes is not None
        assert baked.manifest.resource_usage.measured_disk_bytes is not None

        baked_logits = logits_of(baked.load_backend(), tokens)
        comparison = compare_arrays(
            baked_logits,
            adapted_logits,
            tolerance_for(ResearchDtype.FLOAT64),
        )
        assert comparison.passed is True
        assert comparison.max_abs_error < 1e-9

        # Baking did not mutate the base or the live adapted session.
        assert file_digest_map(base.root) == base_before
        assert manager.verify_base(base_sha).passed
        assert adapter.session.backend.base_weights_sha256 == base_sha
        assert np.allclose(_session_logits(adapter.session, tokens), adapted_logits)

        # Resetting restores exact baseline parity in the diff view.
        adapter.reset()
        reset_diff = adapter.baseline_diff(tokens)
        assert reset_diff.base_weights_unchanged is True
        assert reset_diff.active_adapter_ids == ()
        assert reset_diff.parameter_delta_l2 == 0.0
        assert reset_diff.parameter_delta_max_abs == 0.0
        assert reset_diff.changed_parameter_fraction == 0.0
        assert reset_diff.logits_max_abs_diff < 1e-12
        assert np.allclose(_session_logits(adapter.session, tokens), baseline_logits)
        assert file_digest_map(base.root) == base_before

        # Editing a baked clone still keeps the base immutable.
        edited_bake = surgeon.zero_slice(
            baked,
            tensor_name="blocks.0.attn.w_q",
            axis=0,
            start=0,
            stop=1,
        )
        assert edited_bake.manifest.base_lineage.base_weights_sha256 == base_sha
        assert edited_bake.manifest.adapter_scaling == baked.manifest.adapter_scaling
        assert file_digest_map(base.root) == base_before
    finally:
        adapter.close()


def test_attach_accepts_explicit_lora_adapter_matrices(
    manager: WeightCheckpointManager,
) -> None:
    backend, base = make_base(manager)
    weight = backend.parameters["blocks.0.attn.w_q"]
    spec = _spec("manual-zero", rank=2, alpha=4.0, b_init_scale=0.0)
    a = {
        "blocks.0.attn.w_q": np.ones((weight.shape[0], 2), dtype=np.float64),
        "blocks.0.mlp.fc1": np.ones((8, 2), dtype=np.float64),
    }
    b = {
        "blocks.0.attn.w_q": np.zeros((2, weight.shape[1]), dtype=np.float64),
        "blocks.0.mlp.fc1": np.zeros((2, 8), dtype=np.float64),
    }
    manual = LoRAAdapter(spec=spec, a=a, b=b)
    adapter = LoRAAdapterManager(base, manager=manager)
    try:
        report = adapter.attach(manual, multiplier=3.0)
        assert report.effective_scale == pytest.approx(6.0)
        diff = adapter.baseline_diff(sample_tokens())
        assert diff.logits_max_abs_diff == 0.0
        assert diff.parameter_delta_l2 == 0.0
        assert adapter.active_adapter_ids == ("manual-zero",)
    finally:
        adapter.close()
