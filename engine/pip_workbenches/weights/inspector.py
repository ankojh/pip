"""Read-only weight inspection: tensor norms, histograms and exact diffs (M7·2).

Inspection never mutates a checkpoint: it loads a verified independent backend
copy (or uses caller-supplied read-only parameters) and reports tensor shapes,
Frobenius/L2/spectral norms, deterministic weight histograms and exact per-tensor
diffs between two checkpoints.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    weights_digest,
)
from pip_workbenches.weights.checkpoint_manager import CheckpointArtifact
from pip_workbenches.weights.errors import TopologyEditForbiddenError
from pip_workbenches.weights.manifest import tensor_sha256

WEIGHT_INSPECTION_SCHEMA_VERSION: Final = "m7.2.weight_inspection.v1"
WEIGHT_DIFF_SCHEMA_VERSION: Final = "m7.2.weight_diff.v1"


class TensorStats(StrictModel):
    """Deterministic numeric summary of one parameter tensor."""

    name: str = Field(min_length=1, max_length=256)
    shape: tuple[int, ...] = Field(min_length=1, max_length=8)
    dtype: str = Field(min_length=1, max_length=32)
    num_elements: int = Field(ge=1)
    byte_size: int = Field(ge=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    l2_norm: float = Field(ge=0.0)
    frobenius_norm: float = Field(ge=0.0)
    spectral_norm: float | None = Field(default=None, ge=0.0)
    max_abs: float = Field(ge=0.0)
    min_value: float
    max_value: float
    mean: float
    std: float = Field(ge=0.0)


class TensorHistogram(StrictModel):
    """Compact deterministic histogram for one parameter tensor's values."""

    name: str = Field(min_length=1, max_length=256)
    bins: int = Field(ge=1, le=1_024)
    bin_edges: tuple[float, ...] = Field(min_length=2, max_length=1_025)
    counts: tuple[int, ...] = Field(min_length=1, max_length=1_024)
    total_count: int = Field(ge=1)
    min_value: float
    max_value: float


class WeightInspectionReport(StrictModel):
    """Read-only inspection report for one checkpoint artifact."""

    schema_version: Literal["m7.2.weight_inspection.v1"] = WEIGHT_INSPECTION_SCHEMA_VERSION
    artifact_id: str
    weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dtype: ResearchDtype
    total_parameters: int = Field(ge=1)
    total_bytes: int = Field(ge=1)
    tensors: tuple[TensorStats, ...] = Field(min_length=1, max_length=4_096)
    histograms: tuple[TensorHistogram, ...] = Field(default_factory=tuple, max_length=4_096)

    def tensor(self, name: str) -> TensorStats:
        """One tensor's stats by name."""

        for item in self.tensors:
            if item.name == name:
                return item
        raise KeyError(f"no tensor {name!r} in inspection report")

    def histogram(self, name: str) -> TensorHistogram:
        """One tensor's histogram by name."""

        for item in self.histograms:
            if item.name == name:
                return item
        raise KeyError(f"no histogram for tensor {name!r}")


class TensorDiff(StrictModel):
    """Exact and numeric diff for one tensor across two checkpoints."""

    name: str
    present_in_before: bool
    present_in_after: bool
    shape_match: bool
    dtype_match: bool
    exact_equal: bool
    before_shape: tuple[int, ...] | None = None
    after_shape: tuple[int, ...] | None = None
    max_abs_diff: float | None = Field(default=None, ge=0.0)
    max_rel_diff: float | None = Field(default=None, ge=0.0)
    l2_difference: float | None = Field(default=None, ge=0.0)
    relative_l2_difference: float | None = Field(default=None, ge=0.0)
    changed_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    changed_elements: int | None = Field(default=None, ge=0)


class CheckpointDiff(StrictModel):
    """Complete exact/numeric diff between two checkpoints."""

    schema_version: Literal["m7.2.weight_diff.v1"] = WEIGHT_DIFF_SCHEMA_VERSION
    before_artifact_id: str
    after_artifact_id: str
    before_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    after_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    weights_identical: bool
    identical: bool
    changed_tensors: tuple[str, ...] = Field(default_factory=tuple)
    tensors: tuple[TensorDiff, ...] = Field(min_length=1, max_length=4_096)
    max_abs_diff: float = Field(ge=0.0)
    l2_difference: float = Field(ge=0.0)

    def tensor(self, name: str) -> TensorDiff:
        """One tensor diff by name."""

        for item in self.tensors:
            if item.name == name:
                return item
        raise KeyError(f"no tensor diff for {name!r}")


def _tensor_stats(name: str, array: npt.NDArray[np.generic]) -> TensorStats:
    contiguous = np.ascontiguousarray(array)
    values = contiguous.astype(np.float64, copy=False)
    l2 = float(np.linalg.norm(values.reshape(-1)))
    spectral: float | None = None
    if contiguous.ndim == 2:
        singular_values = np.linalg.svd(values, compute_uv=False)
        spectral = float(singular_values[0]) if singular_values.size else 0.0
    return TensorStats(
        name=name,
        shape=tuple(int(dim) for dim in contiguous.shape),
        dtype=str(contiguous.dtype),
        num_elements=int(contiguous.size),
        byte_size=int(contiguous.nbytes),
        sha256=tensor_sha256(name, contiguous),
        l2_norm=l2,
        frobenius_norm=l2,
        spectral_norm=spectral,
        max_abs=float(np.max(np.abs(values))),
        min_value=float(np.min(values)),
        max_value=float(np.max(values)),
        mean=float(np.mean(values)),
        std=float(np.std(values)),
    )


def _tensor_histogram(
    name: str, array: npt.NDArray[np.generic], bins: int
) -> TensorHistogram:
    values = np.asarray(array, dtype=np.float64).reshape(-1)
    counts, edges = np.histogram(values, bins=bins)
    return TensorHistogram(
        name=name,
        bins=bins,
        bin_edges=tuple(float(edge) for edge in edges),
        counts=tuple(int(count) for count in counts),
        total_count=int(values.size),
        min_value=float(np.min(values)),
        max_value=float(np.max(values)),
    )


def inspect_parameters(
    parameters: Mapping[str, npt.NDArray[np.generic]],
    *,
    artifact_id: str = "ephemeral",
    weights_sha256: str | None = None,
    base_weights_sha256: str | None = None,
    dtype: ResearchDtype | None = None,
    include_histograms: bool = True,
    histogram_bins: int = 16,
) -> WeightInspectionReport:
    """Inspect an explicit parameter mapping without mutating it."""

    if not parameters:
        raise ValueError("inspect_parameters requires at least one tensor")
    if histogram_bins < 1 or histogram_bins > 1_024:
        raise ValueError("histogram_bins must be within 1..1024")
    names = sorted(parameters)
    stats = tuple(_tensor_stats(name, parameters[name]) for name in names)
    histograms = (
        tuple(_tensor_histogram(name, parameters[name], histogram_bins) for name in names)
        if include_histograms
        else ()
    )
    digest = weights_sha256 or weights_digest(parameters)
    resolved_dtype = dtype
    if resolved_dtype is None:
        resolved_dtype = (
            ResearchDtype.FLOAT32
            if str(parameters[names[0]].dtype) == "float32"
            else ResearchDtype.FLOAT64
        )
    total_parameters = sum(item.num_elements for item in stats)
    total_bytes = sum(item.byte_size for item in stats)
    return WeightInspectionReport(
        artifact_id=artifact_id,
        weights_sha256=digest,
        base_weights_sha256=base_weights_sha256 or digest,
        dtype=resolved_dtype,
        total_parameters=total_parameters,
        total_bytes=total_bytes,
        tensors=stats,
        histograms=histograms,
    )


def inspect_backend(
    backend: ReferenceTransformer,
    *,
    artifact_id: str = "ephemeral",
    base_weights_sha256: str | None = None,
    include_histograms: bool = True,
    histogram_bins: int = 16,
) -> WeightInspectionReport:
    """Inspect a live reference backend's current parameters read-only."""

    parameters = backend.parameters
    return inspect_parameters(
        parameters,
        artifact_id=artifact_id,
        weights_sha256=weights_digest(parameters),
        base_weights_sha256=base_weights_sha256 or backend.baseline_weights_sha256,
        dtype=backend.config.dtype,
        include_histograms=include_histograms,
        histogram_bins=histogram_bins,
    )


def inspect_artifact(
    artifact: CheckpointArtifact,
    *,
    include_histograms: bool = True,
    histogram_bins: int = 16,
) -> WeightInspectionReport:
    """Inspect a verified base or clone artifact without mutating it."""

    backend = artifact.load_backend()
    return inspect_parameters(
        backend.parameters,
        artifact_id=artifact.artifact_id,
        weights_sha256=artifact.weights_sha256,
        base_weights_sha256=artifact.base_weights_sha256,
        dtype=artifact.manifest.dtype,
        include_histograms=include_histograms,
        histogram_bins=histogram_bins,
    )


def _tensor_diff_entry(
    name: str,
    before: npt.NDArray[np.generic] | None,
    after: npt.NDArray[np.generic] | None,
) -> TensorDiff:
    if before is None or after is None:
        return TensorDiff(
            name=name,
            present_in_before=before is not None,
            present_in_after=after is not None,
            shape_match=False,
            dtype_match=False,
            exact_equal=False,
            before_shape=(
                tuple(int(dim) for dim in before.shape) if before is not None else None
            ),
            after_shape=(
                tuple(int(dim) for dim in after.shape) if after is not None else None
            ),
        )
    before_shape = tuple(int(dim) for dim in before.shape)
    after_shape = tuple(int(dim) for dim in after.shape)
    shape_match = before_shape == after_shape
    dtype_match = str(before.dtype) == str(after.dtype)
    exact_equal = bool(
        shape_match and dtype_match and np.array_equal(before, after)
    )
    if not shape_match:
        return TensorDiff(
            name=name,
            present_in_before=True,
            present_in_after=True,
            shape_match=False,
            dtype_match=dtype_match,
            exact_equal=False,
            before_shape=before_shape,
            after_shape=after_shape,
        )
    left = np.asarray(before, dtype=np.float64)
    right = np.asarray(after, dtype=np.float64)
    delta = right - left
    abs_delta = np.abs(delta)
    max_abs = float(np.max(abs_delta))
    denominator = np.maximum(
        np.maximum(np.abs(left), np.abs(right)),
        1e-12,
    )
    max_rel = float(np.max(abs_delta / denominator))
    l2_difference = float(np.linalg.norm(delta.reshape(-1)))
    left_norm = float(np.linalg.norm(left.reshape(-1)))
    relative_l2 = l2_difference / max(left_norm, 1e-12)
    changed_mask = abs_delta > 1e-12
    changed_elements = int(np.sum(changed_mask))
    changed_fraction = changed_elements / int(delta.size)
    return TensorDiff(
        name=name,
        present_in_before=True,
        present_in_after=True,
        shape_match=True,
        dtype_match=dtype_match,
        exact_equal=exact_equal,
        before_shape=before_shape,
        after_shape=after_shape,
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        l2_difference=l2_difference,
        relative_l2_difference=relative_l2,
        changed_fraction=changed_fraction,
        changed_elements=changed_elements,
    )


def diff_parameters(
    before: Mapping[str, npt.NDArray[np.generic]],
    after: Mapping[str, npt.NDArray[np.generic]],
    *,
    before_artifact_id: str = "before",
    after_artifact_id: str = "after",
    before_weights_sha256: str | None = None,
    after_weights_sha256: str | None = None,
) -> CheckpointDiff:
    """Exact and numeric tensor diff between two parameter mappings."""

    names = sorted(set(before) | set(after))
    if not names:
        raise ValueError("diff_parameters requires at least one tensor")
    tensors = tuple(
        _tensor_diff_entry(name, before.get(name), after.get(name)) for name in names
    )
    changed = tuple(
        item.name for item in tensors if not item.exact_equal
    )
    before_sha = before_weights_sha256 or weights_digest(before)
    after_sha = after_weights_sha256 or weights_digest(after)
    max_abs = max(
        (item.max_abs_diff or 0.0 for item in tensors),
        default=0.0,
    )
    if any(item.max_abs_diff is None for item in tensors):
        max_abs = float("inf")
    l2_total = math.sqrt(
        sum((item.l2_difference or 0.0) ** 2 for item in tensors)
    )
    if any(item.l2_difference is None for item in tensors):
        l2_total = float("inf")
    weights_identical = before_sha == after_sha
    return CheckpointDiff(
        before_artifact_id=before_artifact_id,
        after_artifact_id=after_artifact_id,
        before_weights_sha256=before_sha,
        after_weights_sha256=after_sha,
        weights_identical=weights_identical,
        identical=all(item.exact_equal for item in tensors) and weights_identical,
        changed_tensors=changed,
        tensors=tensors,
        max_abs_diff=max_abs,
        l2_difference=l2_total,
    )


def diff_backends(
    before: ReferenceTransformer,
    after: ReferenceTransformer,
    *,
    before_artifact_id: str = "before",
    after_artifact_id: str = "after",
) -> CheckpointDiff:
    """Exact/numeric diff between two reference backends."""

    return diff_parameters(
        before.parameters,
        after.parameters,
        before_artifact_id=before_artifact_id,
        after_artifact_id=after_artifact_id,
        before_weights_sha256=before.base_weights_sha256,
        after_weights_sha256=after.base_weights_sha256,
    )


def diff_artifacts(
    before: CheckpointArtifact,
    after: CheckpointArtifact,
) -> CheckpointDiff:
    """Exact/numeric diff between two verified checkpoint artifacts."""

    before_backend = before.load_backend()
    after_backend = after.load_backend()
    return diff_backends(
        before_backend,
        after_backend,
        before_artifact_id=before.artifact_id,
        after_artifact_id=after.artifact_id,
    )


def tensor_delta(
    before: ReferenceTransformer,
    after: ReferenceTransformer,
    tensor_name: str,
) -> npt.NDArray[np.float64]:
    """Exact ``after - before`` array for one tensor (shape-preserving only)."""

    before_params = before.parameters
    after_params = after.parameters
    if tensor_name not in before_params or tensor_name not in after_params:
        raise KeyError(f"tensor {tensor_name!r} is missing from one backend")
    left = before_params[tensor_name]
    right = after_params[tensor_name]
    if left.shape != right.shape:
        raise TopologyEditForbiddenError(
            "tensor delta requires matching shapes; topology edits belong to M7·4",
            tensor=tensor_name,
            before_shape=tuple(int(dim) for dim in left.shape),
            after_shape=tuple(int(dim) for dim in right.shape),
        )
    return np.asarray(right, dtype=np.float64) - np.asarray(left, dtype=np.float64)


__all__ = [
    "WEIGHT_DIFF_SCHEMA_VERSION",
    "WEIGHT_INSPECTION_SCHEMA_VERSION",
    "CheckpointDiff",
    "TensorDiff",
    "TensorHistogram",
    "TensorStats",
    "WeightInspectionReport",
    "diff_artifacts",
    "diff_backends",
    "diff_parameters",
    "inspect_artifact",
    "inspect_backend",
    "inspect_parameters",
    "tensor_delta",
]
