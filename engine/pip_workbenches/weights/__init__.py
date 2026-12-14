"""Cloned weight surgery, LoRA adapter lifecycle and model merging (M7·2, L4).

Public producer contracts consumed by M8 Training Lab and M9 RSI Studio:

* :class:`WeightArtifactManifest` — versioned manifest with ``schema_version``,
  canonical ``artifact_hash``, ``base_lineage`` (base checkpoint hash + parent
  chain), per-tensor metadata, tokenizer/template identity, dtype,
  ``adapter_scaling``, ``operation``, ``seed`` and planned/measured
  ``resource_usage``; converts cleanly to M5·3 :class:`ResearchArtifactContract`;
* :class:`WeightCheckpointManager` / :class:`CheckpointArtifact` — read-only
  content-hashed base checkpoints, isolated cloned artifacts with atomic
  discard, and M5·3 preflight/peak measurement helpers;
* :class:`WeightSurgeon` — low-rank SVD truncation, low-rank/rank-1 edits,
  targeted slice scaling/zeroing and topology-edit rejection (M7·4 owns
  shape-changing architecture sandbox experiments);
* :class:`LoRAAdapterManager` — hot-swap, stack, scale, detach, baseline diff
  and bake over M5·3 :class:`ModelSession` with mandatory cache invalidation;
* :class:`ModelMerger` — deterministic linear, SLERP, TIES, DARE and task-vector
  add/subtract merges with compatibility validation, preflight budgets, peak
  measurement and cooperative cancellation cleanup;
* :class:`WeightsSurgeryLesson` — executable ``weights`` family lesson
  registered through the M5·4 :func:`register_lesson` public API;
* :func:`promote_weight_artifact` — delegates promotion exclusively to M5·3
  :class:`AtomicProfilePointerService`; there is no second promotion path.

Everything is predict-only and safe to import on any host: no module captures a
screen, grants a permission or holds a desktop actuator.
"""

from __future__ import annotations

from pip_workbenches.weights.adapters import (
    AdapterBaselineDiff,
    AdapterStateReport,
    LoRAAdapterManager,
)
from pip_workbenches.weights.checkpoint_manager import (
    BaseIntegrityReport,
    CheckpointArtifact,
    DiscardReport,
    MeasuredWeightOperation,
    WeightCheckpointManager,
    WeightOperationPlan,
    promote_weight_artifact,
)
from pip_workbenches.weights.errors import (
    BaseCheckpointImmutableError,
    MergeCancelledError,
    MergeCompatibilityError,
    TopologyEditForbiddenError,
    WeightAdapterError,
    WeightArtifactError,
    WeightArtifactNotFoundError,
    WeightCheckpointIntegrityError,
    WeightOperationCancelledError,
    WeightSurgeryError,
)
from pip_workbenches.weights.inspector import (
    WEIGHT_DIFF_SCHEMA_VERSION,
    WEIGHT_INSPECTION_SCHEMA_VERSION,
    CheckpointDiff,
    TensorDiff,
    TensorHistogram,
    TensorStats,
    WeightInspectionReport,
    diff_artifacts,
    diff_backends,
    diff_parameters,
    inspect_artifact,
    inspect_backend,
    inspect_parameters,
    tensor_delta,
)
from pip_workbenches.weights.lesson import (
    REFERENCE_WEIGHTS_CONFIG,
    REFERENCE_WEIGHTS_DECISION_RULE,
    WEIGHTS_LESSON_ADAPTER_ID,
    WEIGHTS_LESSON_ADAPTER_IDS,
    WEIGHTS_LESSON_ID,
    WEIGHTS_SAFE_ADAPTER_IDS,
    WeightsSurgeryLesson,
    build_weights_lesson,
    export_weights_lesson_bundle,
    register_weights_lesson,
)
from pip_workbenches.weights.manifest import (
    HEX_SHA256,
    WEIGHT_ARTIFACT_MANIFEST_FILENAME,
    WEIGHT_ARTIFACT_SCHEMA_VERSION,
    AdapterScalingRecord,
    BaseLineage,
    LineageEntry,
    ResourceUsage,
    TensorMetadata,
    WeightArtifactManifest,
    WeightOperation,
    load_weight_manifest,
    serialize_weight_manifest,
    tensor_sha256,
    weights_digest_from_tensor_hashes,
    write_weight_manifest,
)
from pip_workbenches.weights.merging import (
    MERGE_ALGORITHM_REVISIONS,
    MergeAlgorithm,
    MergeCompatibilitySummary,
    ModelMerger,
    dare_drop_and_rescale,
    dare_merge_array,
    linear_interpolate_arrays,
    slerp_arrays,
    task_vector_merge_array,
    ties_merge_array,
    validate_merge_compatibility,
)
from pip_workbenches.weights.surgery import (
    ForwardEffectReport,
    ForwardParityReport,
    WeightSurgeon,
    measure_forward_effect,
    verify_forward_parity,
)

__all__ = [
    "HEX_SHA256",
    "MERGE_ALGORITHM_REVISIONS",
    "REFERENCE_WEIGHTS_CONFIG",
    "REFERENCE_WEIGHTS_DECISION_RULE",
    "WEIGHTS_LESSON_ADAPTER_ID",
    "WEIGHTS_LESSON_ADAPTER_IDS",
    "WEIGHTS_LESSON_ID",
    "WEIGHTS_SAFE_ADAPTER_IDS",
    "WEIGHT_ARTIFACT_MANIFEST_FILENAME",
    "WEIGHT_ARTIFACT_SCHEMA_VERSION",
    "WEIGHT_DIFF_SCHEMA_VERSION",
    "WEIGHT_INSPECTION_SCHEMA_VERSION",
    "AdapterBaselineDiff",
    "AdapterScalingRecord",
    "AdapterStateReport",
    "BaseCheckpointImmutableError",
    "BaseIntegrityReport",
    "BaseLineage",
    "CheckpointArtifact",
    "CheckpointDiff",
    "DiscardReport",
    "ForwardEffectReport",
    "ForwardParityReport",
    "LineageEntry",
    "LoRAAdapterManager",
    "MeasuredWeightOperation",
    "MergeAlgorithm",
    "MergeCancelledError",
    "MergeCompatibilityError",
    "MergeCompatibilitySummary",
    "ModelMerger",
    "ResourceUsage",
    "TensorDiff",
    "TensorHistogram",
    "TensorMetadata",
    "TensorStats",
    "TopologyEditForbiddenError",
    "WeightAdapterError",
    "WeightArtifactError",
    "WeightArtifactManifest",
    "WeightArtifactNotFoundError",
    "WeightCheckpointIntegrityError",
    "WeightCheckpointManager",
    "WeightInspectionReport",
    "WeightOperation",
    "WeightOperationCancelledError",
    "WeightOperationPlan",
    "WeightSurgeon",
    "WeightSurgeryError",
    "WeightsSurgeryLesson",
    "build_weights_lesson",
    "dare_drop_and_rescale",
    "dare_merge_array",
    "diff_artifacts",
    "diff_backends",
    "diff_parameters",
    "export_weights_lesson_bundle",
    "inspect_artifact",
    "inspect_backend",
    "inspect_parameters",
    "linear_interpolate_arrays",
    "load_weight_manifest",
    "measure_forward_effect",
    "promote_weight_artifact",
    "register_weights_lesson",
    "serialize_weight_manifest",
    "slerp_arrays",
    "task_vector_merge_array",
    "tensor_delta",
    "tensor_sha256",
    "ties_merge_array",
    "validate_merge_compatibility",
    "verify_forward_parity",
    "weights_digest_from_tensor_hashes",
    "write_weight_manifest",
]
