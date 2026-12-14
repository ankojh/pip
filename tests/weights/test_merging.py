"""Deterministic model merging, task arithmetic, compatibility and cleanup tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from weights_support import (
    file_digest_map,
    logits_of,
    make_base,
    sample_tokens,
    tiny_config,
)

from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.preflight import (
    ResearchPreflightError,
    default_research_envelope,
)
from pip_workbenches.session.reference_backend import ReferenceTransformer
from pip_workbenches.weights import (
    MERGE_ALGORITHM_REVISIONS,
    CheckpointArtifact,
    MergeAlgorithm,
    MergeCancelledError,
    MergeCompatibilityError,
    ModelMerger,
    WeightCheckpointManager,
    WeightOperation,
    WeightSurgeon,
    dare_drop_and_rescale,
    dare_merge_array,
    linear_interpolate_arrays,
    slerp_arrays,
    task_vector_merge_array,
    ties_merge_array,
    validate_merge_compatibility,
)


def _two_edited_clones(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
    base: CheckpointArtifact,
) -> tuple[CheckpointArtifact, CheckpointArtifact]:
    first = surgeon.scale_slice(
        base,
        tensor_name="lm_head.weight",
        axis=1,
        start=1,
        stop=3,
        factor=0.5,
        artifact_id="merge-a",
    )
    second = surgeon.scale_slice(
        base,
        tensor_name="lm_head.weight",
        axis=1,
        start=2,
        stop=4,
        factor=0.5,
        artifact_id="merge-b",
    )
    return first, second


def test_linear_and_slerp_endpoints_and_edge_cases(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
) -> None:
    backend, base = make_base(manager)
    first, second = _two_edited_clones(manager, surgeon, base)
    merger = ModelMerger(manager)

    for alpha in (0.0, 1.0):
        linear = merger.linear_interpolate(first, second, alpha)
        expected = first if alpha == 0.0 else second
        assert linear.weights_sha256 == expected.weights_sha256
        assert linear.manifest.operation is WeightOperation.LINEAR_MERGE
        assert linear.manifest.operation_parameters["alpha"] == alpha
        assert (
            linear.manifest.operation_parameters["algorithm_revision"]
            == MERGE_ALGORITHM_REVISIONS[MergeAlgorithm.LINEAR]
        )
        slerp = merger.slerp_interpolate(first, second, alpha)
        assert slerp.weights_sha256 == expected.weights_sha256
        assert slerp.manifest.operation is WeightOperation.SLERP_MERGE
        assert (
            slerp.manifest.operation_parameters["algorithm_revision"]
            == MERGE_ALGORITHM_REVISIONS[MergeAlgorithm.SLERP]
        )
        assert slerp.manifest.resource_usage.planned_peak_bytes is not None
        assert slerp.manifest.resource_usage.measured_peak_bytes is not None
        assert slerp.manifest.resource_usage.planned_disk_bytes is not None
        assert slerp.manifest.resource_usage.measured_disk_bytes is not None

    midpoint = merger.linear_interpolate(first, second, 0.5)
    first_params = first.load_backend().parameters
    second_params = second.load_backend().parameters
    midpoint_params = midpoint.load_backend().parameters
    for name in first_params:
        expected_half = 0.5 * first_params[name] + 0.5 * second_params[name]
        assert np.allclose(midpoint_params[name], expected_half, atol=1e-12, rtol=0.0)

    # Pure array endpoint/edge fixtures.
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([[0.0, 1.0], [-1.0, 0.0]])
    assert np.array_equal(linear_interpolate_arrays(a, b, 0.0), a)
    assert np.array_equal(linear_interpolate_arrays(a, b, 1.0), b)
    assert np.allclose(linear_interpolate_arrays(a, b, 0.25), 0.75 * a + 0.25 * b)
    half = slerp_arrays(a, b, 0.5)
    assert np.allclose(half, np.array([[2**-0.5, 2**-0.5], [-2**-0.5, 2**-0.5]]))
    assert np.array_equal(slerp_arrays(a, b, 0.0), a)
    assert np.array_equal(slerp_arrays(a, b, 1.0), b)
    collinear = slerp_arrays(a, 2.0 * a, 0.5)
    assert np.all(np.isfinite(collinear))
    assert np.allclose(collinear, 1.5 * a)
    antipodal = slerp_arrays(a, -a, 0.5)
    assert np.all(np.isfinite(antipodal))
    assert np.allclose(antipodal, np.zeros_like(a))
    zero_vector = slerp_arrays(np.zeros((2, 2)), b, 0.5)
    assert np.all(np.isfinite(zero_vector))

    for bad_alpha in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(MergeCompatibilityError):
            merger.linear_interpolate(first, second, bad_alpha)
        with pytest.raises(MergeCompatibilityError):
            merger.slerp_interpolate(first, second, bad_alpha)
    # Base weights remain byte-identical after all merges.
    assert manager.verify_base(base.weights_sha256).passed
    assert logits_of(backend, sample_tokens()).shape[0] == 1


def test_ties_hand_computed_trim_sign_disagreement_fixture(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
) -> None:
    # Four-element hand fixture with a magnitude trim and sign disagreement.
    base = np.zeros(4, dtype=np.float64)
    delta_one = np.array([3.0, 0.4, -0.2, 0.1])
    delta_two = np.array([2.0, -0.5, 0.3, 0.05])
    # density 0.5 keeps two largest magnitudes in each delta:
    # d1 keeps index 0 (+3.0) and index 1 (+0.4)
    # d2 keeps index 0 (+2.0) and index 1 (-0.5)
    # sign sum = [+5.0, -0.1, 0, 0] -> elected [+, -, 0, 0]
    # index 0 both agree positive -> (3+2)/2 = 2.5
    # index 1 only d2 agrees negative -> -0.5 / 1 = -0.5
    # indices 2,3 trimmed to zero -> 0
    merged = ties_merge_array(base, [delta_one, delta_two], density=0.5)
    assert np.array_equal(merged, np.array([2.5, -0.5, 0.0, 0.0]))
    scaled = ties_merge_array(
        np.ones(4), [delta_one, delta_two], density=0.5, lambda_scale=0.5
    )
    assert np.allclose(scaled, np.array([2.25, 0.75, 1.0, 1.0]))
    full = ties_merge_array(base, [delta_one, delta_two], density=1.0)
    assert np.allclose(full, np.array([2.5, -0.5, 0.3, 0.075]))

    backend, base_artifact = make_base(manager)
    first, second = _two_edited_clones(manager, surgeon, base_artifact)
    merger = ModelMerger(manager)
    merged_artifact = merger.ties_merge(
        base_artifact,
        [first, second],
        density=0.5,
        lambda_scale=1.0,
        artifact_id="ties-merged",
    )
    assert merged_artifact.manifest.operation is WeightOperation.TIES_MERGE
    assert merged_artifact.manifest.artifact_kind.value == "merged_checkpoint"
    assert merged_artifact.manifest.operation_parameters["density"] == 0.5
    assert (
        merged_artifact.manifest.operation_parameters["algorithm_revision"]
        == MERGE_ALGORITHM_REVISIONS[MergeAlgorithm.TIES]
    )
    assert "seed" not in merged_artifact.manifest.operation_parameters
    assert len(merged_artifact.manifest.base_lineage.parent_chain) == 3
    assert manager.verify_base(base_artifact.weights_sha256).passed

    with pytest.raises(MergeCompatibilityError):
        merger.ties_merge(base_artifact, [first, second], density=0.0)
    with pytest.raises(MergeCompatibilityError):
        merger.ties_merge(base_artifact, [first, second], density=1.5)
    with pytest.raises(MergeCompatibilityError):
        merger.ties_merge(base_artifact, [])
    with pytest.raises(MergeCompatibilityError):
        ties_merge_array(base, [delta_one], density=0.5, lambda_scale=float("nan"))
    assert logits_of(backend, sample_tokens()).shape[0] == 1


def test_dare_seeded_drop_rescale_fixture_and_end_to_end(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
) -> None:
    delta = np.arange(1.0, 6.0)
    drop_rate = 0.4
    seed = 12345
    rng = np.random.default_rng(seed)
    expected_draws = np.random.default_rng(seed).random(delta.shape)
    expected_mask = expected_draws >= drop_rate
    expected = np.where(expected_mask, delta / (1.0 - drop_rate), 0.0)
    transformed, dropped = dare_drop_and_rescale(
        delta, drop_rate=drop_rate, rng=rng
    )
    assert np.array_equal(transformed, expected)
    assert dropped == int(np.sum(~expected_mask))
    assert np.any(transformed == 0.0)
    assert np.any(transformed != 0.0)
    unchanged, dropped_zero = dare_drop_and_rescale(
        delta, drop_rate=0.0, rng=np.random.default_rng(0)
    )
    assert np.array_equal(unchanged, delta)
    assert dropped_zero == 0
    with pytest.raises(MergeCompatibilityError):
        dare_drop_and_rescale(delta, drop_rate=1.0, rng=rng)

    base_vector = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    repeated_a = dare_merge_array(
        base_vector, [delta, delta], drop_rate=0.5, seed=7, lambda_scale=0.5
    )
    repeated_b = dare_merge_array(
        base_vector, [delta, delta], drop_rate=0.5, seed=7, lambda_scale=0.5
    )
    different = dare_merge_array(
        base_vector, [delta, delta], drop_rate=0.5, seed=8, lambda_scale=0.5
    )
    assert np.array_equal(repeated_a, repeated_b)
    assert not np.array_equal(repeated_a, different)

    _, base_artifact = make_base(manager)
    first, second = _two_edited_clones(manager, surgeon, base_artifact)
    merger = ModelMerger(manager)
    first_merge = merger.dare_merge(
        base_artifact, [first, second], drop_rate=0.5, seed=7
    )
    second_merge = merger.dare_merge(
        base_artifact, [first, second], drop_rate=0.5, seed=7
    )
    other_seed = merger.dare_merge(
        base_artifact, [first, second], drop_rate=0.5, seed=8
    )
    assert first_merge.weights_sha256 == second_merge.weights_sha256
    assert first_merge.weights_sha256 != other_seed.weights_sha256
    assert first_merge.manifest.seed == 7
    assert first_merge.manifest.operation is WeightOperation.DARE_MERGE
    assert first_merge.manifest.operation_parameters["drop_rate"] == 0.5
    assert first_merge.manifest.operation_parameters["rescale_factor"] == 2.0
    assert first_merge.manifest.operation_parameters["seed"] == 7
    assert (
        first_merge.manifest.operation_parameters["algorithm_revision"]
        == MERGE_ALGORITHM_REVISIONS[MergeAlgorithm.DARE]
    )
    assert manager.verify_base(base_artifact.weights_sha256).passed
    with pytest.raises(MergeCompatibilityError):
        merger.dare_merge(base_artifact, [first, second], drop_rate=0.5, seed=-1)
    with pytest.raises(MergeCompatibilityError):
        merger.dare_merge(base_artifact, [first, second], drop_rate=1.0, seed=1)


def test_task_vector_add_subtract_and_arithmetic_formula(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
) -> None:
    base_vector = np.array([1.0, 2.0, 3.0])
    delta_one = np.array([0.5, -1.0, 2.0])
    delta_two = np.array([2.0, 0.0, -1.0])
    merged = task_vector_merge_array(
        base_vector, [delta_one, delta_two], lambdas=[1.0, -0.5]
    )
    assert np.allclose(merged, base_vector + 1.0 * delta_one - 0.5 * delta_two)
    with pytest.raises(MergeCompatibilityError):
        task_vector_merge_array(base_vector, [delta_one], lambdas=[1.0, 2.0])

    _, base_artifact = make_base(manager)
    first, second = _two_edited_clones(manager, surgeon, base_artifact)
    merger = ModelMerger(manager)
    added = merger.task_vector_add(
        base_artifact, [first, second], [1.0, -0.5], artifact_id="task-add"
    )
    assert added.manifest.operation is WeightOperation.TASK_VECTOR_ADD
    assert added.manifest.operation_parameters["lambdas"] == [1.0, -0.5]
    base_params = base_artifact.load_backend().parameters
    first_params = first.load_backend().parameters
    second_params = second.load_backend().parameters
    added_params = added.load_backend().parameters
    for name in base_params:
        expected = (
            base_params[name]
            + 1.0 * (first_params[name] - base_params[name])
            - 0.5 * (second_params[name] - base_params[name])
        )
        assert np.allclose(added_params[name], expected, atol=1e-12, rtol=0.0)

    subtracted = merger.task_vector_subtract(
        base_artifact, first, lambda_scale=1.0, artifact_id="task-sub"
    )
    assert subtracted.manifest.operation is WeightOperation.TASK_VECTOR_SUBTRACT
    assert subtracted.manifest.operation_parameters["lambdas"] == [-1.0]
    subtracted_params = subtracted.load_backend().parameters
    for name in base_params:
        expected = base_params[name] - (first_params[name] - base_params[name])
        assert np.allclose(subtracted_params[name], expected, atol=1e-12, rtol=0.0)

    with pytest.raises(MergeCompatibilityError):
        merger.task_vector_add(base_artifact, [first], [1.0, 2.0])
    with pytest.raises(MergeCompatibilityError):
        merger.task_vector_add(base_artifact, [first], float("nan"))
    assert manager.verify_base(base_artifact.weights_sha256).passed


def test_merge_compatibility_validation_rejects_incompatible_inputs(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
) -> None:
    _, base = make_base(manager)
    first, second = _two_edited_clones(manager, surgeon, base)
    summary = validate_merge_compatibility((base, first, second))
    assert summary.base_weights_sha256 == base.weights_sha256
    assert summary.input_artifact_ids == (base.artifact_id, first.artifact_id, second.artifact_id)
    assert summary.tensor_count == len(base.manifest.tensors)
    assert summary.total_parameters > 0
    assert summary.algorithm_revisions[MergeAlgorithm.TIES.value] == (
        MERGE_ALGORITHM_REVISIONS[MergeAlgorithm.TIES]
    )

    # Different base lineage (different seed => different immutable base hash).
    _, other_base = make_base(manager, config=tiny_config(seed=42))
    merger = ModelMerger(manager)
    with pytest.raises(MergeCompatibilityError, match="common base lineage"):
        merger.linear_interpolate(base, other_base, 0.5)
    with pytest.raises(MergeCompatibilityError, match="common base lineage"):
        merger.ties_merge(other_base, [first], density=0.5)

    # Different architecture topology (different tensor keys/shapes).
    _, wider_base = make_base(
        manager, config=tiny_config(d_model=16, d_mlp=16)
    )
    with pytest.raises(MergeCompatibilityError):
        merger.linear_interpolate(base, wider_base, 0.5)

    # Tokenizer mismatch, dtype precision mismatch and incompatible tensor layout.
    tokenizer_fake = CheckpointArtifact(
        artifact_id="tokenizer-fake",
        root=base.root,
        manifest=base.manifest.model_copy(update={"tokenizer_id": "different-tokenizer"}),
        is_base=True,
    )
    with pytest.raises(MergeCompatibilityError, match="tokenizers"):
        validate_merge_compatibility((base, tokenizer_fake))
    dtype_fake = CheckpointArtifact(
        artifact_id="dtype-fake",
        root=base.root,
        manifest=base.manifest.model_copy(
            update={
                "dtype": ResearchDtype.FLOAT32,
                "architecture": base.manifest.architecture.model_copy(
                    update={"dtype": ResearchDtype.FLOAT32}
                ),
            }
        ),
        is_base=True,
    )
    with pytest.raises(MergeCompatibilityError):
        validate_merge_compatibility((base, dtype_fake))
    layout_fake = CheckpointArtifact(
        artifact_id="layout-fake",
        root=base.root,
        manifest=base.manifest.model_copy(
            update={"tensors": base.manifest.tensors[:1]}
        ),
        is_base=True,
    )
    with pytest.raises(MergeCompatibilityError):
        validate_merge_compatibility((base, layout_fake))
    template_fake = CheckpointArtifact(
        artifact_id="template-fake",
        root=base.root,
        manifest=base.manifest.model_copy(
            update={"chat_template_hash": "a" * 64}
        ),
        is_base=True,
    )
    with pytest.raises(MergeCompatibilityError, match="chat templates"):
        validate_merge_compatibility((base, template_fake))


def test_merge_preflight_quota_and_cooperative_cancellation_cleanup(
    weights_root: Path,
) -> None:
    config = tiny_config()
    backend = ReferenceTransformer(config)
    parameter_bytes = sum(int(value.nbytes) for value in backend.parameters.values())
    generous = WeightCheckpointManager(weights_root / "generous")
    _, base = make_base(generous, config=config)
    surgeon = WeightSurgeon(generous)
    first, second = _two_edited_clones(generous, surgeon, base)
    base_digests = file_digest_map(base.root)

    # Disk quota fits one copy but not the 3 copies a 2-input merge needs.
    tight_envelope = default_research_envelope().model_copy(
        update={"disk_quota_bytes": parameter_bytes + 1_024}
    )
    tight_manager = WeightCheckpointManager(weights_root / "tight", envelope=tight_envelope)
    tight_merger = ModelMerger(tight_manager)
    with pytest.raises(ResearchPreflightError) as exc_info:
        tight_merger.linear_interpolate(first, second, 0.5)
    assert exc_info.value.stage == "disk"
    assert list(tight_manager.clones_root.iterdir()) == []

    # Cooperative cancellation cleans staging output and never commits a clone.
    merger = ModelMerger(generous)
    clones_before = {item.artifact_id for item in generous.list_clones()}
    calls = {"count": 0}

    def cancel_early() -> bool:
        calls["count"] += 1
        return calls["count"] >= 2

    with pytest.raises(MergeCancelledError):
        merger.linear_interpolate(first, second, 0.5, cancel_check=cancel_early)
    assert {item.artifact_id for item in generous.list_clones()} == clones_before
    assert all(not path.name.startswith(".") for path in generous.clones_root.iterdir())
    assert file_digest_map(base.root) == base_digests
    assert generous.verify_base(base.weights_sha256).passed

    # Cancel only at the final pre-commit check after staging files were written.
    late_calls = {"count": 0}

    def cancel_late() -> bool:
        late_calls["count"] += 1
        return late_calls["count"] >= 6

    with pytest.raises(MergeCancelledError):
        merger.linear_interpolate(
            first, second, 0.5, artifact_id="never-committed", cancel_check=cancel_late
        )
    assert late_calls["count"] >= 6
    assert {item.artifact_id for item in generous.list_clones()} == clones_before
    assert all(not path.name.startswith(".") for path in generous.clones_root.iterdir())
    assert not (generous.clones_root / "never-committed").exists()
    assert file_digest_map(base.root) == base_digests
    assert generous.verify_base(base.weights_sha256).passed
