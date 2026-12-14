"""Weight inspection, surgical edits, causal shifts and topology sandbox tests."""

from __future__ import annotations

import numpy as np
import pytest
from weights_support import (
    file_digest_map,
    logits_of,
    make_base,
    sample_tokens,
    token_column_edit_vectors,
)

from pip_workbenches.session.reference_backend import ReferenceTransformer
from pip_workbenches.weights import (
    TopologyEditForbiddenError,
    WeightCheckpointManager,
    WeightOperation,
    WeightSurgeon,
    WeightSurgeryError,
    diff_artifacts,
    diff_backends,
    inspect_artifact,
    inspect_backend,
    measure_forward_effect,
    tensor_delta,
    verify_forward_parity,
)


def test_inspect_reports_shapes_norms_histograms_and_exact_diffs(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
) -> None:
    backend, base = make_base(manager)
    report = inspect_artifact(base, include_histograms=True, histogram_bins=12)
    assert report.artifact_id == base.artifact_id
    assert report.weights_sha256 == base.weights_sha256
    assert report.base_weights_sha256 == base.weights_sha256
    assert report.total_parameters == sum(
        int(value.size) for value in backend.parameters.values()
    )
    assert report.total_bytes == sum(
        int(value.nbytes) for value in backend.parameters.values()
    )
    assert len(report.tensors) == len(backend.parameters)
    assert len(report.histograms) == len(backend.parameters)

    target = backend.parameters["blocks.0.attn.w_q"]
    stats = report.tensor("blocks.0.attn.w_q")
    expected_l2 = float(np.linalg.norm(np.asarray(target, dtype=np.float64)))
    expected_spectral = float(
        np.linalg.svd(np.asarray(target, dtype=np.float64), compute_uv=False)[0]
    )
    assert stats.shape == tuple(target.shape)
    assert stats.dtype == "float64"
    assert stats.sha256 == report.tensor("blocks.0.attn.w_q").sha256
    assert stats.l2_norm == pytest.approx(expected_l2, rel=1e-12)
    assert stats.frobenius_norm == pytest.approx(expected_l2, rel=1e-12)
    assert stats.spectral_norm == pytest.approx(expected_spectral, rel=1e-12)
    assert stats.max_abs == pytest.approx(float(np.max(np.abs(target))))
    assert stats.byte_size == int(target.nbytes)
    vector_stats = report.tensor("ln_final.weight")
    assert vector_stats.spectral_norm is None

    histogram = report.histogram("blocks.0.attn.w_q")
    assert histogram.bins == 12
    assert len(histogram.bin_edges) == 13
    assert sum(histogram.counts) == histogram.total_count == int(target.size)
    assert histogram.counts == tuple(int(item) for item in histogram.counts)

    backend_report = inspect_backend(backend, include_histograms=False)
    assert backend_report.weights_sha256 == report.weights_sha256
    assert backend_report.histograms == ()

    u, v = token_column_edit_vectors(backend, ord("C"), scale=0.1)
    edited = surgeon.rank1_edit(
        base,
        tensor_name="lm_head.weight",
        u=u,
        v=v,
        alpha=1.0,
        artifact_id="diff-edit",
    )
    diff = diff_artifacts(base, edited)
    assert diff.weights_identical is False
    assert diff.identical is False
    assert diff.changed_tensors == ("lm_head.weight",)
    lm_diff = diff.tensor("lm_head.weight")
    assert lm_diff.exact_equal is False
    assert lm_diff.shape_match is True
    assert lm_diff.max_abs_diff == pytest.approx(float(np.max(np.abs(u[:, None] * v[None, :]))))
    assert lm_diff.changed_elements is not None and lm_diff.changed_elements > 0
    for item in diff.tensors:
        if item.name != "lm_head.weight":
            assert item.exact_equal is True
            assert item.max_abs_diff == 0.0
    self_diff = diff_backends(backend, backend)
    assert self_diff.identical is True
    assert self_diff.weights_identical is True
    delta = tensor_delta(backend, edited.load_backend(), "lm_head.weight")
    assert np.allclose(delta, u[:, None] * v[None, :], atol=1e-12, rtol=0.0)

    other = ReferenceTransformer(
        backend.config.model_copy(update={"d_model": 16, "d_mlp": 16})
    )
    with pytest.raises(TopologyEditForbiddenError):
        tensor_delta(backend, other, "blocks.0.attn.w_q")
    with pytest.raises(KeyError):
        tensor_delta(backend, edited.load_backend(), "missing-tensor")


def test_rank1_edit_exact_delta_causal_shift_and_immutable_base(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
) -> None:
    backend, base = make_base(manager)
    base_before = file_digest_map(base.root)
    tokens = sample_tokens()
    baseline_logits = logits_of(backend, tokens)

    u, v = token_column_edit_vectors(backend, ord("C"), scale=0.1)
    edited = surgeon.rank1_edit(
        base,
        tensor_name="lm_head.weight",
        u=u,
        v=v,
        alpha=1.0,
        artifact_id="rank1-causal",
    )
    assert edited.manifest.operation is WeightOperation.RANK1_EDIT
    assert edited.manifest.operation_parameters["tensor"] == "lm_head.weight"
    assert edited.manifest.operation_parameters["rank"] == 1
    assert edited.manifest.operation_parameters["alpha"] == 1.0
    assert edited.manifest.base_lineage.base_weights_sha256 == base.weights_sha256
    assert edited.manifest.resource_usage.planned_peak_bytes is not None
    assert edited.manifest.resource_usage.measured_peak_bytes is not None
    assert edited.manifest.resource_usage.planned_disk_bytes is not None
    assert edited.manifest.resource_usage.measured_disk_bytes is not None

    before_params = backend.parameters
    after_params = edited.load_backend().parameters
    expected_delta = u[:, None] * v[None, :]
    actual_delta = after_params["lm_head.weight"] - before_params["lm_head.weight"]
    assert np.allclose(actual_delta, expected_delta, atol=1e-12, rtol=0.0)
    for name in before_params:
        if name != "lm_head.weight":
            assert np.array_equal(before_params[name], after_params[name])

    effect = measure_forward_effect(
        backend,
        edited.load_backend(),
        tokens,
        target_tensor="lm_head.weight",
    )
    assert effect.causal_effect_observed is True
    assert effect.non_target_tensors_unchanged is True
    assert effect.logits_max_abs_diff > 1e-6
    assert effect.target_token_changed is True or effect.positions_changed >= 1
    assert effect.weights_sha_before == base.weights_sha256
    assert effect.weights_sha_after == edited.weights_sha256
    assert file_digest_map(base.root) == base_before
    assert manager.verify_base(base.weights_sha256).passed

    # No-op baseline parity still holds before and after the edit.
    parity = verify_forward_parity(baseline_logits, backend, tokens)
    assert parity.passed is True

    with pytest.raises(WeightSurgeryError, match="rank-1"):
        surgeon.rank1_edit(
            base,
            tensor_name="lm_head.weight",
            u=np.ones(2),
            v=np.ones(3),
        )
    with pytest.raises(WeightSurgeryError, match="unknown parameter tensor"):
        surgeon.rank1_edit(
            base,
            tensor_name="does.not.exist",
            u=np.ones(2),
            v=np.ones(2),
        )


def test_low_rank_edit_svd_truncation_slice_scale_and_zero(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
) -> None:
    backend, base = make_base(manager)
    base_before = file_digest_map(base.root)

    # Low-rank factor edit (rank 2).
    weight = np.asarray(backend.parameters["blocks.0.attn.w_q"], dtype=np.float64)
    rows, cols = weight.shape
    left = np.zeros((rows, 2), dtype=np.float64)
    right = np.zeros((cols, 2), dtype=np.float64)
    left[0, 0] = 0.25
    left[1, 1] = -0.5
    right[2, 0] = 1.0
    right[3, 1] = 1.0
    low_rank = surgeon.low_rank_edit(
        base,
        tensor_name="blocks.0.attn.w_q",
        left=left,
        right=right,
        alpha=0.5,
    )
    assert low_rank.manifest.operation is WeightOperation.LOW_RANK_EDIT
    assert low_rank.manifest.operation_parameters["rank"] == 2
    low_rank_params = low_rank.load_backend().parameters
    expected_delta = 0.5 * (left @ right.T)
    assert np.allclose(
        low_rank_params["blocks.0.attn.w_q"] - weight, expected_delta, atol=1e-12
    )
    for name, value in backend.parameters.items():
        if name != "blocks.0.attn.w_q":
            assert np.array_equal(low_rank_params[name], value)

    # SVD truncation to rank 1 makes the matrix rank 1 and preserves top energy.
    truncated = surgeon.low_rank_svd_truncate(
        low_rank,
        tensor_name="blocks.0.attn.w_q",
        rank=1,
    )
    assert truncated.manifest.operation is WeightOperation.LOW_RANK_SVD_TRUNCATION
    assert truncated.manifest.operation_parameters["rank"] == 1
    retained = float(truncated.manifest.operation_parameters["retained_energy_fraction"])
    assert 0.0 < retained <= 1.0
    truncated_matrix = truncated.load_backend().parameters["blocks.0.attn.w_q"]
    singular_values = np.linalg.svd(truncated_matrix, compute_uv=False)
    assert singular_values[1] == pytest.approx(0.0, abs=1e-12)

    # Target slice scale and zero touch only the requested slice.
    scaled = surgeon.scale_slice(
        base,
        tensor_name="blocks.0.attn.w_q",
        axis=0,
        start=0,
        stop=2,
        factor=0.5,
    )
    assert scaled.manifest.operation is WeightOperation.SLICE_SCALE
    scaled_matrix = scaled.load_backend().parameters["blocks.0.attn.w_q"]
    assert np.allclose(scaled_matrix[:2, :], weight[:2, :] * 0.5, atol=1e-12)
    assert np.array_equal(scaled_matrix[2:, :], weight[2:, :])

    zeroed = surgeon.zero_slice(
        base,
        tensor_name="blocks.0.attn.w_q",
        axis=1,
        start=1,
        stop=3,
    )
    assert zeroed.manifest.operation is WeightOperation.SLICE_ZERO
    zeroed_matrix = zeroed.load_backend().parameters["blocks.0.attn.w_q"]
    assert np.all(zeroed_matrix[:, 1:3] == 0.0)
    assert np.array_equal(zeroed_matrix[:, :1], weight[:, :1])

    # An SVD edit on lm_head has a causal forward effect on only that tensor.
    effect = measure_forward_effect(
        backend,
        surgeon.low_rank_svd_truncate(base, tensor_name="lm_head.weight", rank=1).load_backend(),
        sample_tokens(),
        target_tensor="lm_head.weight",
    )
    assert effect.causal_effect_observed is True

    assert file_digest_map(base.root) == base_before
    assert manager.verify_base(base.weights_sha256).passed

    with pytest.raises(WeightSurgeryError, match="rank must be"):
        surgeon.low_rank_svd_truncate(base, tensor_name="lm_head.weight", rank=0)
    with pytest.raises(WeightSurgeryError, match="rank must be"):
        surgeon.low_rank_svd_truncate(base, tensor_name="lm_head.weight", rank=999)
    with pytest.raises(WeightSurgeryError, match="2-D"):
        surgeon.low_rank_svd_truncate(base, tensor_name="ln_final.weight", rank=1)
    with pytest.raises(WeightSurgeryError, match="out of range"):
        surgeon.scale_slice(
            base,
            tensor_name="blocks.0.attn.w_q",
            axis=0,
            start=4,
            stop=99,
            factor=0.5,
        )


def test_topology_mutating_edits_are_rejected_with_m7_4_pointer(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
) -> None:
    backend, base = make_base(manager)
    weights = backend.parameters
    clones_before = list(manager.clones_root.iterdir())

    with pytest.raises(TopologyEditForbiddenError) as exc_info:
        surgeon.apply_weight_overrides(base, {"blocks.99.attn.w_q": np.zeros((8, 8))})
    assert "M7·4" in str(exc_info.value)
    assert "architecture sandbox" in str(exc_info.value)

    with pytest.raises(TopologyEditForbiddenError) as exc_info:
        surgeon.apply_weight_overrides(base, {"blocks.0.attn.w_q": np.zeros((16, 8))})
    assert "M7·4" in str(exc_info.value)
    assert exc_info.value.details["expected_shape"] == (8, 8)
    assert exc_info.value.details["actual_shape"] == (16, 8)

    # Manager guard rejects extra/missing keys or wrong shapes at commit time.
    extra = {key: np.array(value, copy=True) for key, value in weights.items()}
    extra["added.layer"] = np.zeros(1)
    with pytest.raises(TopologyEditForbiddenError, match="M7·4"):
        manager.clone_from_weights(
            base,
            extra,
            operation=WeightOperation.CUSTOM_EDIT,
        )
    missing = {key: np.array(value, copy=True) for key, value in weights.items()}
    missing.pop("lm_head.weight")
    with pytest.raises(TopologyEditForbiddenError, match="M7·4"):
        manager.clone_from_weights(
            base,
            missing,
            operation=WeightOperation.CUSTOM_EDIT,
        )
    wrong_shape = {key: np.array(value, copy=True) for key, value in weights.items()}
    wrong_shape["lm_head.weight"] = np.zeros((8, 16))
    with pytest.raises(TopologyEditForbiddenError, match="architecture sandbox"):
        manager.clone_from_weights(
            base,
            wrong_shape,
            operation=WeightOperation.CUSTOM_EDIT,
        )
    assert list(manager.clones_root.iterdir()) == clones_before
    assert manager.verify_base(base.weights_sha256).passed
