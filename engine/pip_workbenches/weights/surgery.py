"""Cloned-copy surgical weight edits and forward-shift verification (M7·2).

Every edit loads a verified backend copy, validates the architecture/tensor
layout (shape-changing or topology-mutating edits raise
:class:`TopologyEditForbiddenError` pointing to M7·4), applies the edit only to
the copy and commits a new atomically staged clone via the checkpoint manager.
The immutable base checkpoint is verified before and after each edit.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.session.artifacts import ArtifactKind
from pip_workbenches.session.parity import (
    ArrayComparison,
    ParityTolerance,
    compare_arrays,
    tolerance_for,
)
from pip_workbenches.session.reference_backend import (
    FloatArray,
    ReferenceTransformer,
)
from pip_workbenches.weights.checkpoint_manager import (
    CheckpointArtifact,
    WeightCheckpointManager,
)
from pip_workbenches.weights.errors import (
    TopologyEditForbiddenError,
    WeightSurgeryError,
)
from pip_workbenches.weights.manifest import WeightOperation

_TOPOLOGY_FORBIDDEN_MESSAGE = (
    "Shape-changing or topology-mutating weight edits are rejected by the M7·2 "
    "weight sandbox; run them on re-initialized scratch models in the M7·4 "
    "architecture sandbox (network_extensions)."
)


class ForwardEffectReport(StrictModel):
    """Measured logits shift caused by a targeted weight edit."""

    tensor_name: str | None = None
    weights_sha_before: str = Field(pattern=r"^[0-9a-f]{64}$")
    weights_sha_after: str = Field(pattern=r"^[0-9a-f]{64}$")
    logits_max_abs_diff: float = Field(ge=0.0)
    logits_mean_abs_diff: float = Field(ge=0.0)
    positions_changed: int = Field(ge=0)
    positions_total: int = Field(ge=1)
    target_token_before: int = Field(ge=0)
    target_token_after: int = Field(ge=0)
    target_token_changed: bool
    non_target_tensors_unchanged: bool
    changed_within_tolerance: bool
    causal_effect_observed: bool
    detail: str = Field(min_length=1, max_length=1_000)


class ForwardParityReport(StrictModel):
    """Declared-tolerance forward-pass parity report between two backends/logits."""

    passed: bool
    dtype: str
    tolerance: ParityTolerance
    max_abs_error: float = Field(ge=0.0)
    max_rel_error: float = Field(ge=0.0)
    element_count: int = Field(ge=0)
    reference_weights_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    candidate_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    detail: str = Field(min_length=1, max_length=1_000)


def verify_forward_parity(
    reference: ReferenceTransformer | npt.NDArray[Any],
    candidate: ReferenceTransformer,
    token_ids: Sequence[int],
    *,
    tolerance: ParityTolerance | None = None,
) -> ForwardParityReport:
    """Compare candidate logits against a reference backend or expected logits."""

    resolved_tolerance = (
        tolerance if tolerance is not None else tolerance_for(candidate.config.dtype)
    )
    tokens = tuple(int(token) for token in token_ids)
    if not tokens:
        raise ValueError("token_ids must be non-empty")
    if isinstance(reference, ReferenceTransformer):
        expected = reference.forward(tokens).raw_logits
        reference_hash: str | None = reference.base_weights_sha256
    else:
        expected = np.asarray(reference)
        reference_hash = None
    actual = candidate.forward(tokens).raw_logits
    comparison: ArrayComparison = compare_arrays(actual, expected, resolved_tolerance)
    return ForwardParityReport(
        passed=comparison.passed,
        dtype=str(candidate.config.dtype.value),
        tolerance=resolved_tolerance,
        max_abs_error=comparison.max_abs_error,
        max_rel_error=comparison.max_rel_error,
        element_count=comparison.element_count,
        reference_weights_sha256=reference_hash,
        candidate_weights_sha256=candidate.base_weights_sha256,
        detail=(
            f"forward parity passed={comparison.passed} max_abs={comparison.max_abs_error:.3e} "
            f"max_rel={comparison.max_rel_error:.3e} elements={comparison.element_count}"
        ),
    )


def measure_forward_effect(
    baseline: ReferenceTransformer,
    edited: ReferenceTransformer,
    token_ids: Sequence[int],
    *,
    target_tensor: str | None = None,
) -> ForwardEffectReport:
    """Measure whether a targeted edit causally shifts forward logits."""

    tokens = tuple(int(token) for token in token_ids)
    if not tokens:
        raise ValueError("token_ids must be non-empty")
    tolerance = tolerance_for(edited.config.dtype)
    baseline_logits = baseline.forward(tokens).raw_logits
    edited_logits = edited.forward(tokens).raw_logits
    comparison = compare_arrays(edited_logits, baseline_logits, tolerance)
    abs_diff = np.abs(
        np.asarray(edited_logits, dtype=np.float64)
        - np.asarray(baseline_logits, dtype=np.float64)
    )
    threshold = tolerance.max_abs_error + tolerance.max_rel_error * np.abs(
        np.asarray(baseline_logits, dtype=np.float64)
    )
    position_changed = np.any(abs_diff > threshold, axis=(0, 2))
    before_token = int(np.argmax(baseline_logits[0, -1, :]))
    after_token = int(np.argmax(edited_logits[0, -1, :]))
    non_target_unchanged = True
    target_changed = False
    if target_tensor is not None:
        baseline_params = baseline.parameters
        edited_params = edited.parameters
        for name in sorted(set(baseline_params) | set(edited_params)):
            if name not in baseline_params or name not in edited_params:
                non_target_unchanged = False
                if name == target_tensor:
                    target_changed = True
                continue
            left = baseline_params[name]
            right = edited_params[name]
            equal = bool(
                left.shape == right.shape
                and str(left.dtype) == str(right.dtype)
                and np.array_equal(left, right)
            )
            if name == target_tensor:
                target_changed = not equal
            elif not equal:
                non_target_unchanged = False
    changed_within_tolerance = comparison.passed
    causal = (
        not comparison.passed
        and (target_tensor is None or (non_target_unchanged and target_changed))
    )
    detail = (
        f"max_abs_diff={comparison.max_abs_error:.3e} "
        f"positions_changed={int(np.sum(position_changed))}/{len(tokens)} "
        f"target_token={before_token}->{after_token} "
        f"non_target_unchanged={non_target_unchanged}"
    )
    return ForwardEffectReport(
        tensor_name=target_tensor,
        weights_sha_before=baseline.base_weights_sha256,
        weights_sha_after=edited.base_weights_sha256,
        logits_max_abs_diff=comparison.max_abs_error,
        logits_mean_abs_diff=float(np.mean(abs_diff)),
        positions_changed=int(np.sum(position_changed)),
        positions_total=len(tokens),
        target_token_before=before_token,
        target_token_after=after_token,
        target_token_changed=before_token != after_token,
        non_target_tensors_unchanged=non_target_unchanged,
        changed_within_tolerance=changed_within_tolerance,
        causal_effect_observed=causal,
        detail=detail,
    )


class WeightSurgeon:
    """Apply low-rank, slice and custom edits on cloned checkpoints only."""

    def __init__(self, manager: WeightCheckpointManager) -> None:
        self._manager = manager

    @property
    def manager(self) -> WeightCheckpointManager:
        """Checkpoint manager owning base/clone storage and preflight."""

        return self._manager

    # --------------------------------------------------------------- edit APIs

    def low_rank_svd_truncate(
        self,
        source: CheckpointArtifact,
        *,
        tensor_name: str,
        rank: int,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """Truncate one 2-D tensor to its top-``rank`` SVD reconstruction."""

        backend = self._prepare_source(source)
        params = backend.parameters
        if tensor_name not in params:
            raise WeightSurgeryError(
                f"unknown parameter tensor {tensor_name!r}", tensor=tensor_name
            )
        matrix = np.asarray(params[tensor_name])
        if matrix.ndim != 2:
            raise WeightSurgeryError(
                f"SVD truncation needs a 2-D tensor; {tensor_name!r} has shape {matrix.shape}",
                tensor=tensor_name,
            )
        max_rank = min(int(matrix.shape[0]), int(matrix.shape[1]))
        if rank < 1 or rank > max_rank:
            raise WeightSurgeryError(
                f"rank must be within 1..{max_rank}, got {rank}",
                tensor=tensor_name,
                rank=rank,
            )

        def _compute_with_meta() -> tuple[dict[str, FloatArray], float]:
            if cancel_check is not None and cancel_check():
                raise _cancelled()
            working = {name: np.array(value, copy=True) for name, value in params.items()}
            source_matrix = np.asarray(working[tensor_name], dtype=np.float64)
            u_matrix, singular_values, vt_matrix = np.linalg.svd(
                source_matrix, full_matrices=False
            )
            truncated = (
                u_matrix[:, :rank] * singular_values[:rank]
            ) @ vt_matrix[:rank, :]
            working[tensor_name] = np.asarray(
                truncated, dtype=backend.config.np_dtype
            )
            total_energy = float(np.sum(singular_values**2))
            retained = float(np.sum(singular_values[:rank] ** 2))
            retained_fraction = (
                1.0 if total_energy == 0.0 else retained / total_energy
            )
            return working, retained_fraction

        plan = self._manager.plan_operation([source], output_copies=1)
        measured = self._manager.run_measured(
            plan, _compute_with_meta, cancel_check=cancel_check
        )
        weights, retained_fraction = measured.result
        return self._manager.clone_from_weights(
            source,
            weights,
            operation=WeightOperation.LOW_RANK_SVD_TRUNCATION,
            operation_parameters={
                "tensor": tensor_name,
                "rank": rank,
                "min_rank": max_rank,
                "retained_energy_fraction": retained_fraction,
                "algorithm_revision": "numpy-svd-truncate-v1",
            },
            seed=None,
            artifact_kind=ArtifactKind.WEIGHTS,
            adapter_scaling=source.manifest.adapter_scaling,
            resource_usage=measured.resource_usage,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )

    def low_rank_edit(
        self,
        source: CheckpointArtifact,
        *,
        tensor_name: str,
        left: npt.NDArray[Any] | Sequence[Any],
        right: npt.NDArray[Any] | Sequence[Any],
        alpha: float = 1.0,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """Add ``alpha * left @ right.T`` (or outer product for 1-D vectors)."""

        backend = self._prepare_source(source)
        params = backend.parameters
        if tensor_name not in params:
            raise WeightSurgeryError(
                f"unknown parameter tensor {tensor_name!r}", tensor=tensor_name
            )
        target = np.asarray(params[tensor_name])
        if target.ndim != 2:
            raise WeightSurgeryError(
                f"low-rank edit needs a 2-D tensor; {tensor_name!r} has shape {target.shape}",
                tensor=tensor_name,
            )
        if not math.isfinite(alpha):
            raise WeightSurgeryError("alpha must be finite", alpha=alpha)
        left_array = np.asarray(left, dtype=np.float64)
        right_array = np.asarray(right, dtype=np.float64)
        if not np.all(np.isfinite(left_array)) or not np.all(np.isfinite(right_array)):
            raise WeightSurgeryError("low-rank edit vectors must be finite")
        rows, cols = int(target.shape[0]), int(target.shape[1])
        if left_array.ndim == 1 and right_array.ndim == 1:
            if left_array.shape != (rows,) or right_array.shape != (cols,):
                raise WeightSurgeryError(
                    "rank-1 vectors must match tensor row/column dimensions",
                    tensor=tensor_name,
                    expected=(rows, cols),
                    left_shape=tuple(int(dim) for dim in left_array.shape),
                    right_shape=tuple(int(dim) for dim in right_array.shape),
                )
            delta = alpha * np.outer(left_array, right_array)
            rank = 1
        elif left_array.ndim == 2 and right_array.ndim == 2:
            if left_array.shape[0] != rows or right_array.shape[0] != cols:
                raise WeightSurgeryError(
                    "low-rank factors must match tensor row/column dimensions",
                    tensor=tensor_name,
                    expected=(rows, cols),
                    left_shape=tuple(int(dim) for dim in left_array.shape),
                    right_shape=tuple(int(dim) for dim in right_array.shape),
                )
            if left_array.shape[1] != right_array.shape[1]:
                raise WeightSurgeryError(
                    "low-rank factors must share the same rank",
                    left_shape=tuple(int(dim) for dim in left_array.shape),
                    right_shape=tuple(int(dim) for dim in right_array.shape),
                )
            rank = int(left_array.shape[1])
            delta = alpha * (left_array @ right_array.T)
        else:
            raise WeightSurgeryError(
                "low-rank edit expects both factors 1-D (rank-1) or both 2-D"
            )
        operation = (
            WeightOperation.RANK1_EDIT
            if rank == 1 and left_array.ndim == 1
            else WeightOperation.LOW_RANK_EDIT
        )

        def _compute() -> dict[str, FloatArray]:
            if cancel_check is not None and cancel_check():
                raise _cancelled()
            working = {name: np.array(value, copy=True) for name, value in params.items()}
            updated = np.asarray(working[tensor_name], dtype=np.float64) + delta
            working[tensor_name] = np.asarray(
                updated, dtype=backend.config.np_dtype
            )
            return working

        plan = self._manager.plan_operation([source], output_copies=1)
        measured = self._manager.run_measured(plan, _compute, cancel_check=cancel_check)
        parameters: dict[str, Any] = {
            "tensor": tensor_name,
            "alpha": alpha,
            "rank": rank,
            "left_norm": float(np.linalg.norm(left_array.reshape(-1))),
            "right_norm": float(np.linalg.norm(right_array.reshape(-1))),
            "algorithm_revision": "low-rank-outer-v1",
        }
        return self._manager.clone_from_weights(
            source,
            measured.result,
            operation=operation,
            operation_parameters=parameters,
            seed=None,
            artifact_kind=ArtifactKind.WEIGHTS,
            adapter_scaling=source.manifest.adapter_scaling,
            resource_usage=measured.resource_usage,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )

    def rank1_edit(
        self,
        source: CheckpointArtifact,
        *,
        tensor_name: str,
        u: npt.NDArray[Any] | Sequence[Any],
        v: npt.NDArray[Any] | Sequence[Any],
        alpha: float = 1.0,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """Apply the rank-1 surgical edit ``ΔW = alpha * u v^T``."""

        u_array = np.asarray(u, dtype=np.float64)
        v_array = np.asarray(v, dtype=np.float64)
        if u_array.ndim != 1 or v_array.ndim != 1:
            raise WeightSurgeryError("rank1_edit requires 1-D vectors u and v")
        return self.low_rank_edit(
            source,
            tensor_name=tensor_name,
            left=u_array,
            right=v_array,
            alpha=alpha,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )

    def scale_slice(
        self,
        source: CheckpointArtifact,
        *,
        tensor_name: str,
        axis: int,
        start: int,
        stop: int,
        factor: float,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """Multiply a targeted contiguous slice along one axis by ``factor``."""

        return self._slice_edit(
            source,
            tensor_name=tensor_name,
            axis=axis,
            start=start,
            stop=stop,
            factor=factor,
            zero=False,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )

    def zero_slice(
        self,
        source: CheckpointArtifact,
        *,
        tensor_name: str,
        axis: int,
        start: int,
        stop: int,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """Zero a targeted contiguous slice along one axis."""

        return self._slice_edit(
            source,
            tensor_name=tensor_name,
            axis=axis,
            start=start,
            stop=stop,
            factor=0.0,
            zero=True,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )

    def apply_weight_overrides(
        self,
        source: CheckpointArtifact,
        overrides: Mapping[str, npt.NDArray[Any] | Sequence[Any]],
        *,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """Replace specified tensors on a clone; reject any shape/key change."""

        backend = self._prepare_source(source)
        params = backend.parameters
        for name, raw in overrides.items():
            if name not in params:
                raise TopologyEditForbiddenError(
                    f"{_TOPOLOGY_FORBIDDEN_MESSAGE} Unknown tensor key {name!r}.",
                    tensor=name,
                )
            candidate = np.asarray(raw)
            if tuple(int(dim) for dim in candidate.shape) != tuple(
                int(dim) for dim in params[name].shape
            ):
                raise TopologyEditForbiddenError(
                    f"{_TOPOLOGY_FORBIDDEN_MESSAGE} Tensor {name!r} shape "
                    f"{candidate.shape} != {params[name].shape}.",
                    tensor=name,
                    expected_shape=tuple(int(dim) for dim in params[name].shape),
                    actual_shape=tuple(int(dim) for dim in candidate.shape),
                )
            if not bool(np.all(np.isfinite(candidate))):
                raise WeightSurgeryError(
                    f"override for tensor {name!r} contains non-finite values",
                    tensor=name,
                )

        def _compute() -> dict[str, FloatArray]:
            if cancel_check is not None and cancel_check():
                raise _cancelled()
            working = {name: np.array(value, copy=True) for name, value in params.items()}
            for name, raw in overrides.items():
                working[name] = np.asarray(raw, dtype=backend.config.np_dtype)
            return working

        plan = self._manager.plan_operation([source], output_copies=1)
        measured = self._manager.run_measured(plan, _compute, cancel_check=cancel_check)
        return self._manager.clone_from_weights(
            source,
            measured.result,
            operation=WeightOperation.CUSTOM_EDIT,
            operation_parameters={
                "tensors": sorted(overrides),
                "algorithm_revision": "override-v1",
            },
            seed=None,
            artifact_kind=ArtifactKind.WEIGHTS,
            adapter_scaling=source.manifest.adapter_scaling,
            resource_usage=measured.resource_usage,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )

    # --------------------------------------------------------------- internals

    def _prepare_source(self, source: CheckpointArtifact) -> ReferenceTransformer:
        self._manager.verify_all_bases()
        source.verify_on_disk()
        return source.load_backend()

    def _slice_edit(
        self,
        source: CheckpointArtifact,
        *,
        tensor_name: str,
        axis: int,
        start: int,
        stop: int,
        factor: float,
        zero: bool,
        artifact_id: str | None,
        cancel_check: Callable[[], bool] | None,
    ) -> CheckpointArtifact:
        backend = self._prepare_source(source)
        params = backend.parameters
        if tensor_name not in params:
            raise WeightSurgeryError(
                f"unknown parameter tensor {tensor_name!r}", tensor=tensor_name
            )
        target = np.asarray(params[tensor_name])
        if target.ndim == 0:
            raise WeightSurgeryError("slice edit requires a tensor with at least one axis")
        normalized_axis = axis + target.ndim if axis < 0 else axis
        if normalized_axis < 0 or normalized_axis >= target.ndim:
            raise WeightSurgeryError(
                f"axis {axis} is out of range for tensor {tensor_name!r}",
                tensor=tensor_name,
            )
        extent = int(target.shape[normalized_axis])
        if start < 0 or stop <= start or stop > extent:
            raise WeightSurgeryError(
                f"slice [{start}:{stop}] is out of range for axis of extent {extent}",
                tensor=tensor_name,
            )
        if not math.isfinite(factor):
            raise WeightSurgeryError("slice scale factor must be finite", factor=factor)
        operation = (
            WeightOperation.SLICE_ZERO if zero else WeightOperation.SLICE_SCALE
        )
        recorded_factor = 0.0 if zero else factor

        def _compute() -> dict[str, FloatArray]:
            if cancel_check is not None and cancel_check():
                raise _cancelled()
            working = {name: np.array(value, copy=True) for name, value in params.items()}
            updated = np.array(working[tensor_name], dtype=np.float64, copy=True)
            indexer: list[slice] = [slice(None)] * updated.ndim
            indexer[normalized_axis] = slice(start, stop)
            updated[tuple(indexer)] = updated[tuple(indexer)] * factor
            working[tensor_name] = np.asarray(
                updated, dtype=backend.config.np_dtype
            )
            return working

        plan = self._manager.plan_operation([source], output_copies=1)
        measured = self._manager.run_measured(plan, _compute, cancel_check=cancel_check)
        return self._manager.clone_from_weights(
            source,
            measured.result,
            operation=operation,
            operation_parameters={
                "tensor": tensor_name,
                "axis": normalized_axis,
                "start": start,
                "stop": stop,
                "factor": recorded_factor,
                "algorithm_revision": "slice-scale-v1",
            },
            seed=None,
            artifact_kind=ArtifactKind.WEIGHTS,
            adapter_scaling=source.manifest.adapter_scaling,
            resource_usage=measured.resource_usage,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )


def _cancelled() -> Exception:
    from pip_workbenches.weights.errors import WeightOperationCancelledError

    return WeightOperationCancelledError("weight operation cancelled during compute")


__all__ = [
    "ForwardEffectReport",
    "ForwardParityReport",
    "WeightSurgeon",
    "measure_forward_effect",
    "verify_forward_parity",
]
