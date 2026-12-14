"""Deterministic model merging and task arithmetic on cloned checkpoints (M7·2).

Supported algorithms with pinned revisions and randomness:

* linear interpolation (endpoints exact: alpha=0 -> A, alpha=1 -> B);
* SLERP (finite collinear/antipodal fallback, exact endpoints);
* TIES-Merging (Yadav et al., 2023: per-tensor trim, dominant-sign election,
  disjoint mean over agreeing trimmed task vectors);
* DARE (Yu et al., 2024: seeded Bernoulli drop at rate p and 1/(1-p) rescale);
* task-vector add/subtract (Ilharco et al., 2023:
  ``theta = theta_base + sum_i lambda_i * (theta_i - theta_base)``).

Every merge validates common base lineage, architecture/tensor layout,
tokenizer/template, dtype precision and scaling *before* any allocation, plans
memory + temporaries + disk through M5·3 ``ResearchResourcePreflight``, measures
peak memory with M5·3 ``measure_peak_memory``, and writes a new atomically staged
clone artifact with lineage; the immutable base is hash-verified before/after.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import Any, Final

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.session.artifacts import ArtifactKind
from pip_workbenches.session.reference_backend import (
    FloatArray,
    ReferenceTransformer,
)
from pip_workbenches.weights.checkpoint_manager import (
    CheckpointArtifact,
    WeightCheckpointManager,
)
from pip_workbenches.weights.errors import (
    MergeCancelledError,
    MergeCompatibilityError,
    WeightOperationCancelledError,
)
from pip_workbenches.weights.manifest import (
    AdapterScalingRecord,
    WeightOperation,
)


class MergeAlgorithm(StrEnum):
    """Merge algorithms owned by M7·2."""

    LINEAR = "linear"
    SLERP = "slerp"
    TIES = "ties"
    DARE = "dare"
    TASK_VECTOR = "task_vector"


MERGE_ALGORITHM_REVISIONS: Final[dict[MergeAlgorithm, str]] = {
    MergeAlgorithm.LINEAR: "linear-interpolation-v1",
    MergeAlgorithm.SLERP: "tensor-slerp-v1",
    MergeAlgorithm.TIES: "yadav2023-ties-per-tensor-v1",
    MergeAlgorithm.DARE: "yu2024-dare-bernoulli-rescale-v1",
    MergeAlgorithm.TASK_VECTOR: "ilharco2023-task-vector-v1",
}


class MergeCompatibilitySummary(StrictModel):
    """Validated common contract shared by every input of one merge."""

    base_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_checkpoint_id: str
    base_checkpoint_revision: str
    tokenizer_id: str
    chat_template_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    dtype: str
    tensor_count: int = Field(ge=1)
    total_parameters: int = Field(ge=1)
    input_artifact_ids: tuple[str, ...] = Field(min_length=1, max_length=64)
    algorithm_revisions: dict[str, str] = Field(default_factory=dict)


def _validate_scaling_inputs(artifact: CheckpointArtifact) -> None:
    for record in artifact.manifest.adapter_scaling:
        if not math.isfinite(record.effective_scale) or not math.isfinite(
            record.multiplier
        ):
            raise MergeCompatibilityError(
                "merge input carries non-finite adapter scaling",
                artifact_id=artifact.artifact_id,
                adapter_id=record.adapter_id,
            )


def validate_merge_compatibility(
    artifacts: Sequence[CheckpointArtifact],
) -> MergeCompatibilitySummary:
    """Validate common base lineage, tensors, tokenizer/architecture, dtype/scaling."""

    if not artifacts:
        raise MergeCompatibilityError("merge requires at least one input artifact")
    primary = artifacts[0]
    manifest = primary.manifest
    config = manifest.architecture
    base_lineage = manifest.base_lineage
    topology = {
        "vocab_size": config.vocab_size,
        "d_model": config.d_model,
        "n_layers": config.n_layers,
        "n_heads": config.n_heads,
        "d_mlp": config.d_mlp,
        "max_seq_len": config.max_seq_len,
        "dtype": config.dtype.value,
        "mlp_activation": config.mlp_activation.value,
        "tie_embeddings": config.tie_embeddings,
        "layer_norm_eps": config.layer_norm_eps,
        "disabled_capabilities": list(config.disabled_capabilities),
    }
    tensor_layout = tuple(
        (tensor.name, tensor.shape, tensor.dtype) for tensor in manifest.tensors
    )
    for artifact in artifacts:
        other = artifact.manifest
        if (
            other.base_lineage.base_weights_sha256 != base_lineage.base_weights_sha256
            or other.base_lineage.base_checkpoint_id != base_lineage.base_checkpoint_id
            or other.base_lineage.base_checkpoint_revision
            != base_lineage.base_checkpoint_revision
            or other.base_lineage.root_artifact_id != base_lineage.root_artifact_id
        ):
            raise MergeCompatibilityError(
                "merge inputs do not share one common base lineage",
                artifact_id=artifact.artifact_id,
                base_weights_sha256=other.base_lineage.base_weights_sha256,
                expected_base_weights_sha256=base_lineage.base_weights_sha256,
            )
        if other.tokenizer_id != manifest.tokenizer_id:
            raise MergeCompatibilityError(
                "merge inputs use different tokenizers",
                artifact_id=artifact.artifact_id,
                expected_tokenizer_id=manifest.tokenizer_id,
                actual_tokenizer_id=other.tokenizer_id,
            )
        if other.chat_template_hash != manifest.chat_template_hash:
            raise MergeCompatibilityError(
                "merge inputs use different chat templates",
                artifact_id=artifact.artifact_id,
                expected_chat_template_hash=manifest.chat_template_hash,
                actual_chat_template_hash=other.chat_template_hash,
            )
        other_config = other.architecture
        other_topology = {
            "vocab_size": other_config.vocab_size,
            "d_model": other_config.d_model,
            "n_layers": other_config.n_layers,
            "n_heads": other_config.n_heads,
            "d_mlp": other_config.d_mlp,
            "max_seq_len": other_config.max_seq_len,
            "dtype": other_config.dtype.value,
            "mlp_activation": other_config.mlp_activation.value,
            "tie_embeddings": other_config.tie_embeddings,
            "layer_norm_eps": other_config.layer_norm_eps,
            "disabled_capabilities": list(other_config.disabled_capabilities),
        }
        if other_topology != topology:
            raise MergeCompatibilityError(
                "merge inputs have incompatible architecture topology",
                artifact_id=artifact.artifact_id,
            )
        if other.dtype is not manifest.dtype or other_config.dtype is not config.dtype:
            raise MergeCompatibilityError(
                "merge inputs differ in numeric precision dtype",
                artifact_id=artifact.artifact_id,
                expected_dtype=manifest.dtype.value,
                actual_dtype=other.dtype.value,
            )
        if other.dtype.value not in {"float64", "float32"}:
            raise MergeCompatibilityError(
                "merge precision is unsupported by the NumPy reference backend",
                artifact_id=artifact.artifact_id,
                dtype=other.dtype.value,
            )
        other_layout = tuple(
            (tensor.name, tensor.shape, tensor.dtype) for tensor in other.tensors
        )
        if other_layout != tensor_layout:
            raise MergeCompatibilityError(
                "merge inputs have incompatible tensor keys/shapes/dtypes",
                artifact_id=artifact.artifact_id,
            )
        _validate_scaling_inputs(artifact)
    _validate_scaling_inputs(primary)
    return MergeCompatibilitySummary(
        base_weights_sha256=base_lineage.base_weights_sha256,
        base_checkpoint_id=base_lineage.base_checkpoint_id,
        base_checkpoint_revision=base_lineage.base_checkpoint_revision,
        tokenizer_id=manifest.tokenizer_id,
        chat_template_hash=manifest.chat_template_hash,
        dtype=manifest.dtype.value,
        tensor_count=len(manifest.tensors),
        total_parameters=sum(tensor.num_elements for tensor in manifest.tensors),
        input_artifact_ids=tuple(artifact.artifact_id for artifact in artifacts),
        algorithm_revisions={
            algorithm.value: revision
            for algorithm, revision in MERGE_ALGORITHM_REVISIONS.items()
        },
    )


def _require_finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise MergeCompatibilityError(f"{name} must be finite", parameter=name)
    return value


def _validate_alpha(alpha: float) -> float:
    value = _require_finite("alpha", float(alpha))
    if value < 0.0 or value > 1.0:
        raise MergeCompatibilityError(
            "interpolation alpha must be within [0, 1]", parameter="alpha", value=value
        )
    return value


def linear_interpolate_arrays(
    first: npt.NDArray[Any], second: npt.NDArray[Any], alpha: float
) -> npt.NDArray[np.generic]:
    """Deterministic elementwise linear interpolation; endpoints return copies."""

    value = _validate_alpha(alpha)
    if first.shape != second.shape:
        raise MergeCompatibilityError("interpolation tensors must have identical shapes")
    if value == 0.0:
        return np.array(first, copy=True)
    if value == 1.0:
        return np.array(second, copy=True)
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    return (1.0 - value) * left + value * right


def slerp_arrays(
    first: npt.NDArray[Any], second: npt.NDArray[Any], alpha: float
) -> npt.NDArray[np.generic]:
    """Tensor-wise spherical linear interpolation with explicit edge handling.

    Endpoints are exact copies. Zero-norm, collinear (``cos ≈ +1``) and antipodal
    (``cos ≈ -1``) inputs fall back deterministically to linear interpolation
    because the great-circle direction is undefined or degenerate; finite output
    is guaranteed.
    """

    value = _validate_alpha(alpha)
    if first.shape != second.shape:
        raise MergeCompatibilityError("SLERP tensors must have identical shapes")
    if value == 0.0:
        return np.array(first, copy=True)
    if value == 1.0:
        return np.array(second, copy=True)
    left = np.asarray(first, dtype=np.float64).reshape(-1)
    right = np.asarray(second, dtype=np.float64).reshape(-1)
    norm_left = float(np.linalg.norm(left))
    norm_right = float(np.linalg.norm(right))
    if norm_left <= 1e-15 or norm_right <= 1e-15:
        return (
            (1.0 - value) * left + value * right
        ).reshape(first.shape)
    cosine = float(np.dot(left, right) / (norm_left * norm_right))
    cosine = max(-1.0, min(1.0, cosine))
    if cosine >= 1.0 - 1e-12 or cosine <= -1.0 + 1e-12:
        return ((1.0 - value) * left + value * right).reshape(first.shape)
    theta = math.acos(cosine)
    sin_theta = math.sin(theta)
    if abs(sin_theta) <= 1e-12:  # pragma: no cover - guarded by cosine bounds
        return ((1.0 - value) * left + value * right).reshape(first.shape)
    weight_left = math.sin((1.0 - value) * theta) / sin_theta
    weight_right = math.sin(value * theta) / sin_theta
    return (weight_left * left + weight_right * right).reshape(first.shape)


def _validate_density(density: float) -> float:
    value = _require_finite("density", float(density))
    if value <= 0.0 or value > 1.0:
        raise MergeCompatibilityError(
            "TIES density must be within (0, 1]", parameter="density", value=value
        )
    return value


def ties_merge_array(
    base: npt.NDArray[Any],
    task_vectors: Sequence[npt.NDArray[Any]],
    *,
    density: float,
    lambda_scale: float = 1.0,
) -> npt.NDArray[np.float64]:
    """Hand-checkable TIES merge over one tensor's task-vector deltas.

    For each task vector, keep the top ``floor(density * numel)`` entries by
    magnitude (stable index tie-break), then per element elect the sign of the
    summed trimmed deltas, keep only trimmed entries matching that sign, and
    average the agreeing entries (zero where none agree). Returns
    ``base + lambda_scale * merged_delta`` in float64.
    """

    resolved_density = _validate_density(density)
    resolved_lambda = _require_finite("lambda_scale", float(lambda_scale))
    if not task_vectors:
        return np.array(base, dtype=np.float64, copy=True)
    shape = base.shape
    for delta in task_vectors:
        if delta.shape != shape:
            raise MergeCompatibilityError("TIES task vectors must match the base shape")
    base_f = np.asarray(base, dtype=np.float64)
    trimmed: list[npt.NDArray[np.float64]] = []
    for delta in task_vectors:
        delta_f = np.asarray(delta, dtype=np.float64)
        flat = delta_f.reshape(-1)
        keep_count = math.floor(resolved_density * flat.size)
        if keep_count <= 0:
            trimmed.append(np.zeros(shape, dtype=np.float64))
            continue
        if keep_count >= flat.size:
            trimmed.append(delta_f.copy())
            continue
        order = np.argsort(-np.abs(flat), kind="stable")
        values = np.zeros(flat.size, dtype=np.float64)
        selected = order[:keep_count]
        values[selected] = flat[selected]
        trimmed.append(values.reshape(shape))
    summed = np.zeros(shape, dtype=np.float64)
    for item in trimmed:
        summed = summed + item
    elected_sign = np.sign(summed)
    agreeing_sum = np.zeros(shape, dtype=np.float64)
    agreeing_count = np.zeros(shape, dtype=np.int64)
    for item in trimmed:
        agrees = (np.sign(item) == elected_sign) & (elected_sign != 0.0)
        agreeing_sum = agreeing_sum + np.where(agrees, item, 0.0)
        agreeing_count = agreeing_count + agrees.astype(np.int64)
    merged_delta = np.zeros(shape, dtype=np.float64)
    nonzero = agreeing_count > 0
    np.divide(
        agreeing_sum,
        agreeing_count,
        out=merged_delta,
        where=nonzero,
    )
    return base_f + resolved_lambda * merged_delta


def dare_drop_and_rescale(
    delta: npt.NDArray[Any],
    *,
    drop_rate: float,
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.float64], int]:
    """Drop entries with seeded Bernoulli(``drop_rate``), rescale by 1/(1-p)."""

    rate = _require_finite("drop_rate", float(drop_rate))
    if rate < 0.0 or rate >= 1.0:
        raise MergeCompatibilityError(
            "DARE drop_rate must be within [0, 1)", parameter="drop_rate", value=rate
        )
    delta_f = np.asarray(delta, dtype=np.float64)
    if rate == 0.0:
        return delta_f.copy(), 0
    draws = rng.random(delta_f.shape)
    keep = draws >= rate
    rescaled = np.where(keep, delta_f / (1.0 - rate), 0.0)
    dropped = int(np.sum(~keep))
    return rescaled, dropped


def dare_merge_array(
    base: npt.NDArray[Any],
    task_vectors: Sequence[npt.NDArray[Any]],
    *,
    drop_rate: float,
    seed: int,
    lambda_scale: float = 1.0,
) -> npt.NDArray[np.float64]:
    """Single-tensor DARE: mean of seeded dropped/rescaled task vectors."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise MergeCompatibilityError("DARE seed must be a non-negative integer")
    resolved_lambda = _require_finite("lambda_scale", float(lambda_scale))
    shape = base.shape
    if not task_vectors:
        return np.array(base, dtype=np.float64, copy=True)
    rng = np.random.default_rng(seed)
    accumulated = np.zeros(shape, dtype=np.float64)
    for delta in task_vectors:
        if delta.shape != shape:
            raise MergeCompatibilityError("DARE task vectors must match the base shape")
        rescaled, _dropped = dare_drop_and_rescale(
            delta, drop_rate=drop_rate, rng=rng
        )
        accumulated = accumulated + rescaled
    merged_delta = accumulated / float(len(task_vectors))
    return np.asarray(base, dtype=np.float64) + resolved_lambda * merged_delta


def task_vector_merge_array(
    base: npt.NDArray[Any],
    task_vectors: Sequence[npt.NDArray[Any]],
    *,
    lambdas: Sequence[float],
) -> npt.NDArray[np.float64]:
    """Task arithmetic ``theta_base + sum_i lambda_i * tau_i``."""

    if len(lambdas) != len(task_vectors):
        raise MergeCompatibilityError(
            "task-vector lambdas must match the number of task vectors"
        )
    base_f = np.asarray(base, dtype=np.float64)
    accumulated = np.zeros(base.shape, dtype=np.float64)
    for weight, delta in zip(lambdas, task_vectors, strict=True):
        resolved = _require_finite("lambda", float(weight))
        if delta.shape != base.shape:
            raise MergeCompatibilityError("task vectors must match base shape")
        accumulated = accumulated + resolved * np.asarray(delta, dtype=np.float64)
    return base_f + accumulated


def _combined_adapter_scaling(
    parents: Sequence[CheckpointArtifact],
) -> tuple[AdapterScalingRecord, ...]:
    by_id: dict[str, AdapterScalingRecord] = {}
    conflicts: set[str] = set()
    for parent in parents:
        for record in parent.manifest.adapter_scaling:
            existing = by_id.get(record.adapter_id)
            if existing is None:
                by_id[record.adapter_id] = record
            elif existing != record:
                conflicts.add(record.adapter_id)
    return tuple(
        by_id[key] for key in sorted(by_id) if key not in conflicts
    )


class ModelMerger:
    """Deterministic, preflight-guarded merging into cloned checkpoints."""

    def __init__(self, manager: WeightCheckpointManager) -> None:
        self._manager = manager

    @property
    def manager(self) -> WeightCheckpointManager:
        """Checkpoint manager owning preflight and clone storage."""

        return self._manager

    # ------------------------------------------------------------- public APIs

    def linear_interpolate(
        self,
        first: CheckpointArtifact,
        second: CheckpointArtifact,
        alpha: float,
        *,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """Linear interpolation ``(1-alpha)*A + alpha*B`` with exact endpoints."""

        value = _validate_alpha(alpha)
        validate_merge_compatibility((first, second))
        parameters: dict[str, Any] = {
            "algorithm_revision": MERGE_ALGORITHM_REVISIONS[MergeAlgorithm.LINEAR],
            "alpha": value,
            "input_artifact_ids": [first.artifact_id, second.artifact_id],
        }

        def _compute(backends: Sequence[ReferenceTransformer]) -> dict[str, FloatArray]:
            left_backend, right_backend = backends
            left = left_backend.parameters
            right = right_backend.parameters
            dtype = left_backend.config.np_dtype
            result: dict[str, FloatArray] = {}
            for name in sorted(left):
                if value == 0.0:
                    result[name] = np.array(left[name], copy=True)
                elif value == 1.0:
                    result[name] = np.array(right[name], copy=True)
                else:
                    blended = linear_interpolate_arrays(left[name], right[name], value)
                    result[name] = np.asarray(blended, dtype=dtype)
            return result

        return self._execute(
            parents=(first, second),
            operation=WeightOperation.LINEAR_MERGE,
            operation_parameters=parameters,
            seed=None,
            compute=_compute,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )

    def slerp_interpolate(
        self,
        first: CheckpointArtifact,
        second: CheckpointArtifact,
        alpha: float,
        *,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """Spherical linear interpolation with exact endpoints and edge fallback."""

        value = _validate_alpha(alpha)
        validate_merge_compatibility((first, second))
        parameters: dict[str, Any] = {
            "algorithm_revision": MERGE_ALGORITHM_REVISIONS[MergeAlgorithm.SLERP],
            "alpha": value,
            "input_artifact_ids": [first.artifact_id, second.artifact_id],
            "edge_case_policy": "zero_norm_collinear_antipodal_fallback_to_linear",
        }

        def _compute(backends: Sequence[ReferenceTransformer]) -> dict[str, FloatArray]:
            left_backend, right_backend = backends
            left = left_backend.parameters
            right = right_backend.parameters
            dtype = left_backend.config.np_dtype
            result: dict[str, FloatArray] = {}
            for name in sorted(left):
                if value == 0.0:
                    result[name] = np.array(left[name], copy=True)
                elif value == 1.0:
                    result[name] = np.array(right[name], copy=True)
                else:
                    blended = slerp_arrays(left[name], right[name], value)
                    result[name] = np.asarray(blended, dtype=dtype)
            return result

        return self._execute(
            parents=(first, second),
            operation=WeightOperation.SLERP_MERGE,
            operation_parameters=parameters,
            seed=None,
            compute=_compute,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )

    def ties_merge(
        self,
        base: CheckpointArtifact,
        models: Sequence[CheckpointArtifact],
        *,
        density: float = 0.2,
        lambda_scale: float = 1.0,
        seed: int | None = None,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """TIES merge of compatible fine-tuned checkpoints against a common base."""

        resolved_density = _validate_density(density)
        resolved_lambda = _require_finite("lambda_scale", float(lambda_scale))
        if not models:
            raise MergeCompatibilityError("TIES merge requires at least one model")
        parents = (base, *models)
        validate_merge_compatibility(parents)
        parameters: dict[str, Any] = {
            "algorithm_revision": MERGE_ALGORITHM_REVISIONS[MergeAlgorithm.TIES],
            "density": resolved_density,
            "lambda_scale": resolved_lambda,
            "trim_scope": "per_tensor_stable_magnitude",
            "input_artifact_ids": [item.artifact_id for item in parents],
        }

        def _compute(backends: Sequence[ReferenceTransformer]) -> dict[str, FloatArray]:
            base_backend = backends[0]
            model_backends = backends[1:]
            base_params = base_backend.parameters
            model_params = [backend.parameters for backend in model_backends]
            dtype = base_backend.config.np_dtype
            result: dict[str, FloatArray] = {}
            for name in sorted(base_params):
                if cancel_check is not None and cancel_check():
                    raise MergeCancelledError("TIES merge cancelled during tensor loop")
                base_array = np.asarray(base_params[name], dtype=np.float64)
                deltas = [
                    np.asarray(params[name], dtype=np.float64) - base_array
                    for params in model_params
                ]
                merged = ties_merge_array(
                    base_array,
                    deltas,
                    density=resolved_density,
                    lambda_scale=resolved_lambda,
                )
                result[name] = np.asarray(merged, dtype=dtype)
            return result

        return self._execute(
            parents=parents,
            operation=WeightOperation.TIES_MERGE,
            operation_parameters=parameters,
            seed=seed,
            compute=_compute,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )

    def dare_merge(
        self,
        base: CheckpointArtifact,
        models: Sequence[CheckpointArtifact],
        *,
        drop_rate: float = 0.5,
        seed: int = 0,
        lambda_scale: float = 1.0,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """DARE merge with seeded Bernoulli drop and 1/(1-p) rescale."""

        rate = _require_finite("drop_rate", float(drop_rate))
        if rate < 0.0 or rate >= 1.0:
            raise MergeCompatibilityError(
                "DARE drop_rate must be within [0, 1)", parameter="drop_rate", value=rate
            )
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise MergeCompatibilityError("DARE seed must be a non-negative integer")
        resolved_lambda = _require_finite("lambda_scale", float(lambda_scale))
        if not models:
            raise MergeCompatibilityError("DARE merge requires at least one model")
        parents = (base, *models)
        validate_merge_compatibility(parents)
        parameters: dict[str, Any] = {
            "algorithm_revision": MERGE_ALGORITHM_REVISIONS[MergeAlgorithm.DARE],
            "drop_rate": rate,
            "rescale_factor": 1.0 / (1.0 - rate) if rate < 1.0 else None,
            "lambda_scale": resolved_lambda,
            "seed": seed,
            "rng_order": "model_then_sorted_tensor",
            "reduction": "mean_over_models",
            "input_artifact_ids": [item.artifact_id for item in parents],
        }

        def _compute(backends: Sequence[ReferenceTransformer]) -> dict[str, FloatArray]:
            base_backend = backends[0]
            model_backends = backends[1:]
            base_params = base_backend.parameters
            model_params = [backend.parameters for backend in model_backends]
            dtype = base_backend.config.np_dtype
            rng = np.random.default_rng(seed)
            accumulated = {
                name: np.zeros(
                    tuple(int(dim) for dim in base_params[name].shape),
                    dtype=np.float64,
                )
                for name in sorted(base_params)
            }
            for params in model_params:
                for name in sorted(base_params):
                    if cancel_check is not None and cancel_check():
                        raise MergeCancelledError("DARE merge cancelled during tensor loop")
                    base_array = np.asarray(base_params[name], dtype=np.float64)
                    delta = np.asarray(params[name], dtype=np.float64) - base_array
                    rescaled, _dropped = dare_drop_and_rescale(
                        delta, drop_rate=rate, rng=rng
                    )
                    accumulated[name] = accumulated[name] + rescaled
            count = float(len(model_params))
            result: dict[str, FloatArray] = {}
            for name in sorted(base_params):
                merged_delta = accumulated[name] / count
                merged = (
                    np.asarray(base_params[name], dtype=np.float64)
                    + resolved_lambda * merged_delta
                )
                result[name] = np.asarray(merged, dtype=dtype)
            return result

        return self._execute(
            parents=parents,
            operation=WeightOperation.DARE_MERGE,
            operation_parameters=parameters,
            seed=seed,
            compute=_compute,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )

    def task_vector_add(
        self,
        base: CheckpointArtifact,
        models: Sequence[CheckpointArtifact],
        lambdas: Sequence[float] | float,
        *,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
        operation: WeightOperation = WeightOperation.TASK_VECTOR_ADD,
    ) -> CheckpointArtifact:
        """Task arithmetic ``theta_base + sum_i lambda_i (theta_i - theta_base)``."""

        if not models:
            raise MergeCompatibilityError("task-vector merge requires at least one model")
        if isinstance(lambdas, bool):
            raise MergeCompatibilityError(
                "task-vector lambda must be numeric, not boolean"
            )
        if isinstance(lambdas, (int, float)):
            resolved_lambdas = [float(lambdas)] * len(models)
        else:
            resolved_lambdas = [float(item) for item in lambdas]
            if len(resolved_lambdas) != len(models):
                raise MergeCompatibilityError(
                    "task-vector lambdas must match the number of models"
                )
        for value in resolved_lambdas:
            _require_finite("lambda", value)
        parents = (base, *models)
        validate_merge_compatibility(parents)
        revision = MERGE_ALGORITHM_REVISIONS[MergeAlgorithm.TASK_VECTOR]
        parameters: dict[str, Any] = {
            "algorithm_revision": revision,
            "lambdas": resolved_lambdas,
            "input_artifact_ids": [item.artifact_id for item in parents],
        }
        if operation is WeightOperation.TASK_VECTOR_SUBTRACT:
            parameters["operation_form"] = "base + (-lambda) * (model - base)"

        def _compute(backends: Sequence[ReferenceTransformer]) -> dict[str, FloatArray]:
            base_backend = backends[0]
            model_backends = backends[1:]
            base_params = base_backend.parameters
            model_params = [backend.parameters for backend in model_backends]
            dtype = base_backend.config.np_dtype
            result: dict[str, FloatArray] = {}
            for name in sorted(base_params):
                if cancel_check is not None and cancel_check():
                    raise MergeCancelledError(
                        "task-vector merge cancelled during tensor loop"
                    )
                base_array = np.asarray(base_params[name], dtype=np.float64)
                deltas = [
                    np.asarray(params[name], dtype=np.float64) - base_array
                    for params in model_params
                ]
                merged = task_vector_merge_array(
                    base_array, deltas, lambdas=resolved_lambdas
                )
                result[name] = np.asarray(merged, dtype=dtype)
            return result

        return self._execute(
            parents=parents,
            operation=operation,
            operation_parameters=parameters,
            seed=None,
            compute=_compute,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )

    def task_vector_subtract(
        self,
        base: CheckpointArtifact,
        model: CheckpointArtifact,
        *,
        lambda_scale: float = 1.0,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """Subtract a task vector: ``theta_base - lambda * (theta_model - theta_base)``."""

        resolved = _require_finite("lambda_scale", float(lambda_scale))
        return self.task_vector_add(
            base,
            (model,),
            (-resolved,),
            artifact_id=artifact_id,
            cancel_check=cancel_check,
            operation=WeightOperation.TASK_VECTOR_SUBTRACT,
        )

    # --------------------------------------------------------------- internals

    def _execute(
        self,
        *,
        parents: Sequence[CheckpointArtifact],
        operation: WeightOperation,
        operation_parameters: Mapping[str, Any],
        seed: int | None,
        compute: Callable[[Sequence[ReferenceTransformer]], dict[str, FloatArray]],
        artifact_id: str | None,
        cancel_check: Callable[[], bool] | None,
    ) -> CheckpointArtifact:
        plan = self._manager.plan_operation(list(parents), output_copies=1)

        def _measured_compute() -> dict[str, FloatArray]:
            if cancel_check is not None and cancel_check():
                raise MergeCancelledError("merge cancelled before loading inputs")
            backends = [parent.load_backend() for parent in parents]
            if cancel_check is not None and cancel_check():
                raise MergeCancelledError("merge cancelled before tensor computation")
            return compute(backends)

        try:
            measured = self._manager.run_measured(
                plan, _measured_compute, cancel_check=cancel_check
            )
            return self._manager.clone_from_weights(
                tuple(parents),
                measured.result,
                operation=operation,
                operation_parameters=operation_parameters,
                seed=seed,
                artifact_kind=ArtifactKind.MERGED_CHECKPOINT,
                adapter_scaling=_combined_adapter_scaling(parents),
                resource_usage=measured.resource_usage,
                artifact_id=artifact_id,
                cancel_check=cancel_check,
            )
        except MergeCancelledError:
            raise
        except WeightOperationCancelledError as exc:
            raise MergeCancelledError(str(exc)) from exc


__all__ = [
    "MERGE_ALGORITHM_REVISIONS",
    "MergeAlgorithm",
    "MergeCompatibilitySummary",
    "ModelMerger",
    "dare_drop_and_rescale",
    "dare_merge_array",
    "linear_interpolate_arrays",
    "slerp_arrays",
    "task_vector_merge_array",
    "ties_merge_array",
    "validate_merge_compatibility",
]
