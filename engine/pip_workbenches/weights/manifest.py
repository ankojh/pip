"""Versioned weight-artifact manifest consumed by M8 Training Lab and M9 RSI (M7·2).

One :class:`WeightArtifactManifest` pins the exact schema version, self-verifying
artifact hash, base lineage (immutable base checkpoint hash + parent chain),
per-tensor keys/shapes/dtypes/hashes, tokenizer and chat-template identity,
dtype, adapter scaling, operation/seed and planned-versus-measured resource use.
It converts cleanly into the shared M5·3 :class:`ResearchArtifactContract`; that
contract, not a private copy, is what the single M5·3
:class:`AtomicProfilePointerService` verifies during promotion.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_core.store import canonical_json
from pip_workbenches.session.artifacts import (
    ArtifactKind,
    ResearchArtifactContract,
    build_artifact_contract,
)
from pip_workbenches.session.identity import (
    EvidenceClass,
    ResearchDtype,
    ResearchModelIdentity,
)
from pip_workbenches.session.reference_backend import (
    MLPActivation,
    ReferenceTransformerConfig,
    canonical_sha256,
)

WEIGHT_ARTIFACT_SCHEMA_VERSION: Final = "m7.2.weight_artifact.v1"
WEIGHT_ARTIFACT_MANIFEST_FILENAME: Final = "artifact_manifest.json"
HEX_SHA256: Final = r"^[0-9a-f]{64}$"
_OPAQUE_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,199}$"
_SUPPORTED_MANIFEST_KINDS: Final = frozenset(
    {ArtifactKind.WEIGHTS, ArtifactKind.LORA_ADAPTER, ArtifactKind.MERGED_CHECKPOINT}
)


class WeightOperation(StrEnum):
    """Pinned operation vocabulary recorded in every weight artifact manifest."""

    BASE_IMPORT = "base_import"
    LOW_RANK_SVD_TRUNCATION = "low_rank_svd_truncation"
    LOW_RANK_EDIT = "low_rank_edit"
    RANK1_EDIT = "rank1_edit"
    SLICE_SCALE = "slice_scale"
    SLICE_ZERO = "slice_zero"
    CUSTOM_EDIT = "custom_edit"
    LORA_BAKE = "lora_bake"
    LINEAR_MERGE = "linear_merge"
    SLERP_MERGE = "slerp_merge"
    TIES_MERGE = "ties_merge"
    DARE_MERGE = "dare_merge"
    TASK_VECTOR_ADD = "task_vector_add"
    TASK_VECTOR_SUBTRACT = "task_vector_subtract"


def tensor_sha256(name: str, array: npt.NDArray[Any]) -> str:
    """Canonical per-tensor SHA-256 shared with M5·3 checkpoint manifests."""

    contiguous = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    hasher.update(name.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(str(contiguous.dtype).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(str(tuple(int(dim) for dim in contiguous.shape)).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(contiguous.tobytes())
    return hasher.hexdigest()


def weights_digest_from_tensor_hashes(tensors: Sequence[TensorMetadata]) -> str:
    """Recompute the M5·3 canonical weights digest from tensor metadata only."""

    hasher = hashlib.sha256()
    for tensor in sorted(tensors, key=lambda item: item.name):
        hasher.update(tensor.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(tensor.sha256.encode("ascii"))
        hasher.update(b"\n")
    return hasher.hexdigest()


class TensorMetadata(StrictModel):
    """Exact metadata and content digest for one parameter tensor."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_tuple_fields(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("shape"), list):
            result = dict(data)
            result["shape"] = tuple(result["shape"])
            return result
        return data

    name: str = Field(min_length=1, max_length=256)
    shape: tuple[int, ...] = Field(min_length=1, max_length=8)
    dtype: str = Field(min_length=1, max_length=32)
    sha256: str = Field(pattern=HEX_SHA256)
    num_elements: int = Field(ge=1)
    byte_size: int = Field(ge=1)

    @model_validator(mode="after")
    def _metadata_is_consistent(self) -> Self:
        expected = math.prod(self.shape)
        if any(dim < 1 for dim in self.shape):
            raise ValueError("tensor metadata shapes must use positive dimensions")
        if self.num_elements != expected:
            raise ValueError(
                f"tensor {self.name!r} num_elements={self.num_elements} != shape product {expected}"
            )
        try:
            dtype = np.dtype(self.dtype)
        except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
            raise ValueError(f"invalid tensor dtype {self.dtype!r}") from exc
        if self.byte_size != self.num_elements * int(dtype.itemsize):
            raise ValueError(
                f"tensor {self.name!r} byte_size={self.byte_size} disagrees with dtype/numel"
            )
        return self


class AdapterScalingRecord(StrictModel):
    """One LoRA adapter's scaling metadata recorded on a baked/cloned artifact."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_target_modules(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("target_modules"), list):
            result = dict(data)
            result["target_modules"] = tuple(result["target_modules"])
            return result
        return data

    adapter_id: str = Field(min_length=1, max_length=128)
    rank: int = Field(ge=1, le=256)
    alpha: float = Field(gt=0.0)
    alpha_over_rank: float = Field(gt=0.0)
    multiplier: float
    effective_scale: float
    digest: str = Field(pattern=HEX_SHA256)
    target_modules: tuple[str, ...] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def _scaling_is_finite_and_consistent(self) -> Self:
        if not math.isfinite(self.alpha) or not math.isfinite(self.multiplier):
            raise ValueError("adapter scaling values must be finite")
        if not math.isclose(self.alpha_over_rank, self.alpha / self.rank, rel_tol=1e-12):
            raise ValueError("adapter alpha_over_rank must equal alpha / rank")
        expected = self.alpha_over_rank * self.multiplier
        if not math.isclose(self.effective_scale, expected, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("adapter effective_scale must equal alpha/r * multiplier")
        if len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("adapter target_modules must not contain duplicates")
        return self


class ResourceUsage(StrictModel):
    """Planned versus measured peak memory and disk footprint for one artifact."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_limitations(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("limitations"), list):
            result = dict(data)
            result["limitations"] = tuple(result["limitations"])
            return result
        return data

    planned_peak_bytes: int | None = Field(default=None, ge=0)
    measured_peak_bytes: int | None = Field(default=None, ge=0)
    planned_disk_bytes: int | None = Field(default=None, ge=0)
    measured_disk_bytes: int | None = Field(default=None, ge=0)
    planned_weights_bytes: int | None = Field(default=None, ge=0)
    planned_temporaries_bytes: int | None = Field(default=None, ge=0)
    disk_quota_bytes: int | None = Field(default=None, ge=0)
    within_plan: bool | None = None
    within_stop_reserve: bool | None = None
    disk_within_quota: bool | None = None
    preflight_profile_id: str | None = Field(default=None, max_length=64)
    hardware: str | None = Field(default=None, max_length=400)
    limitations: tuple[str, ...] = Field(default_factory=tuple, max_length=32)

    @model_validator(mode="after")
    def _limitations_unique(self) -> Self:
        if len(set(self.limitations)) != len(self.limitations):
            raise ValueError("resource usage limitations must be unique")
        return self

    @classmethod
    def unmeasured(cls, detail: str) -> ResourceUsage:
        """Explicit descriptor when a caller did not run preflight/measurement."""

        return cls(limitations=(detail,))


class LineageEntry(StrictModel):
    """One immutable ancestor in a weight artifact's parent chain."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_enums(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if isinstance(result.get("operation"), str) and not isinstance(
            result["operation"], WeightOperation
        ):
            result["operation"] = WeightOperation(result["operation"])
        if isinstance(result.get("artifact_kind"), str) and not isinstance(
            result["artifact_kind"], ArtifactKind
        ):
            result["artifact_kind"] = ArtifactKind(result["artifact_kind"])
        return result

    artifact_id: str = Field(min_length=1, max_length=200)
    artifact_hash: str = Field(pattern=HEX_SHA256)
    operation: WeightOperation
    weights_sha256: str = Field(pattern=HEX_SHA256)
    artifact_kind: ArtifactKind


class BaseLineage(StrictModel):
    """Immutable base checkpoint identity plus the full ancestor parent chain."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_parent_chain(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("parent_chain"), list):
            result = dict(data)
            result["parent_chain"] = tuple(result["parent_chain"])
            return result
        return data

    base_checkpoint_id: str = Field(min_length=1, max_length=200)
    base_checkpoint_revision: str = Field(min_length=1, max_length=128)
    base_weights_sha256: str = Field(pattern=HEX_SHA256)
    root_artifact_id: str = Field(min_length=1, max_length=200)
    parent_chain: tuple[LineageEntry, ...] = Field(default_factory=tuple, max_length=512)

    @model_validator(mode="after")
    def _chain_is_unique(self) -> Self:
        ids = [entry.artifact_id for entry in self.parent_chain]
        if len(set(ids)) != len(ids):
            raise ValueError("base lineage parent_chain must contain unique artifact ids")
        hashes = [entry.artifact_hash for entry in self.parent_chain]
        if len(set(hashes)) != len(hashes):
            raise ValueError("base lineage parent_chain must contain unique artifact hashes")
        return self

    @property
    def parent_ids(self) -> tuple[str, ...]:
        """Direct/ancestor artifact ids for M5·3 artifact-contract conversion."""

        return tuple(entry.artifact_id for entry in self.parent_chain)

    @property
    def parent_content_hashes(self) -> tuple[str, ...]:
        """Ancestor manifest hashes for M5·3 artifact-contract conversion."""

        return tuple(entry.artifact_hash for entry in self.parent_chain)


class WeightArtifactManifest(StrictModel):
    """Self-verifying versioned manifest for one cloned base/adapter/merge artifact."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_json_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if isinstance(result.get("artifact_kind"), str) and not isinstance(
            result["artifact_kind"], ArtifactKind
        ):
            result["artifact_kind"] = ArtifactKind(result["artifact_kind"])
        if isinstance(result.get("operation"), str) and not isinstance(
            result["operation"], WeightOperation
        ):
            result["operation"] = WeightOperation(result["operation"])
        if isinstance(result.get("dtype"), str) and not isinstance(
            result["dtype"], ResearchDtype
        ):
            result["dtype"] = ResearchDtype(result["dtype"])
        for key in ("tensors", "adapter_scaling"):
            if isinstance(result.get(key), list):
                result[key] = tuple(result[key])
        architecture = result.get("architecture")
        if isinstance(architecture, dict):
            normalized = dict(architecture)
            if isinstance(normalized.get("dtype"), str) and not isinstance(
                normalized.get("dtype"), ResearchDtype
            ):
                normalized["dtype"] = ResearchDtype(str(normalized["dtype"]))
            if isinstance(normalized.get("mlp_activation"), str) and not isinstance(
                normalized.get("mlp_activation"), MLPActivation
            ):
                normalized["mlp_activation"] = MLPActivation(
                    str(normalized["mlp_activation"])
                )
            if isinstance(normalized.get("disabled_capabilities"), list):
                normalized["disabled_capabilities"] = tuple(
                    normalized["disabled_capabilities"]
                )
            result["architecture"] = normalized
        identity = result.get("model_identity")
        if isinstance(identity, dict):
            normalized_identity = dict(identity)
            if isinstance(normalized_identity.get("dtype"), str) and not isinstance(
                normalized_identity.get("dtype"), ResearchDtype
            ):
                normalized_identity["dtype"] = ResearchDtype(
                    str(normalized_identity["dtype"])
                )
            if isinstance(
                normalized_identity.get("evidence_class"), str
            ) and not isinstance(
                normalized_identity.get("evidence_class"), EvidenceClass
            ):
                normalized_identity["evidence_class"] = EvidenceClass(
                    str(normalized_identity["evidence_class"])
                )
            result["model_identity"] = normalized_identity
        return result

    schema_version: Literal["m7.2.weight_artifact.v1"] = WEIGHT_ARTIFACT_SCHEMA_VERSION
    artifact_id: str = Field(pattern=_OPAQUE_ID)
    artifact_kind: ArtifactKind
    produced_by: str = Field(default="pip_workbenches.weights", min_length=1, max_length=200)
    created_at_ms: int = Field(ge=0)
    operation: WeightOperation
    operation_parameters: dict[str, JsonValue] = Field(default_factory=dict)
    seed: int | None = Field(default=None, ge=0)
    artifact_hash: str = Field(pattern=HEX_SHA256)
    weights_sha256: str = Field(pattern=HEX_SHA256)
    base_lineage: BaseLineage
    tensors: tuple[TensorMetadata, ...] = Field(min_length=1, max_length=4_096)
    tokenizer_id: str = Field(min_length=1, max_length=128)
    chat_template_hash: str = Field(pattern=HEX_SHA256)
    dtype: ResearchDtype
    adapter_scaling: tuple[AdapterScalingRecord, ...] = Field(default_factory=tuple, max_length=64)
    resource_usage: ResourceUsage
    architecture: ReferenceTransformerConfig
    model_identity: ResearchModelIdentity

    @model_validator(mode="after")
    def _manifest_is_consistent(self) -> Self:
        if self.schema_version != WEIGHT_ARTIFACT_SCHEMA_VERSION:
            raise ValueError("unsupported weight artifact schema_version")
        if self.artifact_kind not in _SUPPORTED_MANIFEST_KINDS:
            raise ValueError(
                "weight artifact_kind must be weights, lora_adapter or merged_checkpoint"
            )
        if len(self.operation_parameters) > 64:
            raise ValueError("operation_parameters is limited to 64 keys")
        canonical_json(self.operation_parameters)
        names = [tensor.name for tensor in self.tensors]
        if len(set(names)) != len(names):
            raise ValueError("manifest tensor names must be unique")
        if list(names) != sorted(names):
            raise ValueError("manifest tensors must be sorted by name")
        expected_weights = weights_digest_from_tensor_hashes(self.tensors)
        if self.weights_sha256 != expected_weights:
            raise ValueError(
                "manifest weights_sha256 does not match its per-tensor hashes"
            )
        expected_dtype = self.architecture.dtype.numpy_dtype_name
        for tensor in self.tensors:
            if tensor.dtype != expected_dtype:
                raise ValueError(
                    f"tensor {tensor.name!r} dtype {tensor.dtype!r} != architecture dtype"
                )
        if self.dtype is not self.architecture.dtype:
            raise ValueError("manifest dtype disagrees with architecture dtype")
        identity = self.model_identity
        if identity.checkpoint_hash != self.weights_sha256:
            raise ValueError("model_identity checkpoint_hash disagrees with weights_sha256")
        if identity.checkpoint_id != self.architecture.checkpoint_id:
            raise ValueError("model_identity checkpoint_id disagrees with architecture")
        if identity.checkpoint_revision != self.architecture.checkpoint_revision:
            raise ValueError("model_identity checkpoint_revision disagrees with architecture")
        if identity.tokenizer_id != self.tokenizer_id:
            raise ValueError("model_identity tokenizer_id disagrees with manifest")
        if identity.chat_template_hash != self.chat_template_hash:
            raise ValueError("model_identity chat_template_hash disagrees with manifest")
        if identity.dtype is not self.dtype:
            raise ValueError("model_identity dtype disagrees with manifest")
        if self.operation is WeightOperation.DARE_MERGE and self.seed is None:
            raise ValueError("dare_merge artifacts must pin a non-negative seed")
        if len({record.adapter_id for record in self.adapter_scaling}) != len(
            self.adapter_scaling
        ):
            raise ValueError("adapter_scaling records must use unique adapter ids")
        body = self.model_dump(mode="json", exclude={"artifact_hash"})
        expected_hash = canonical_sha256(body)
        if self.artifact_hash != expected_hash:
            raise ValueError(
                "weight artifact_hash does not match its canonical manifest payload"
            )
        return self

    @classmethod
    def create(
        cls,
        *,
        artifact_id: str,
        artifact_kind: ArtifactKind,
        created_at_ms: int,
        operation: WeightOperation,
        operation_parameters: Mapping[str, JsonValue] | None,
        seed: int | None,
        weights: Mapping[str, npt.NDArray[Any]],
        architecture: ReferenceTransformerConfig,
        base_lineage: BaseLineage,
        tokenizer_id: str,
        chat_template_hash: str,
        adapter_scaling: Sequence[AdapterScalingRecord],
        resource_usage: ResourceUsage,
        model_identity: ResearchModelIdentity,
        produced_by: str = "pip_workbenches.weights",
    ) -> WeightArtifactManifest:
        """Build a manifest with canonical tensors, weights digest and artifact hash."""

        tensors: list[TensorMetadata] = []
        for name in sorted(weights):
            array = np.ascontiguousarray(weights[name])
            tensors.append(
                TensorMetadata(
                    name=name,
                    shape=tuple(int(dim) for dim in array.shape),
                    dtype=str(array.dtype),
                    sha256=tensor_sha256(name, array),
                    num_elements=int(array.size),
                    byte_size=int(array.nbytes),
                )
            )
        tensor_tuple = tuple(tensors)
        weights_sha = weights_digest_from_tensor_hashes(tensor_tuple)
        params: dict[str, Any] = {
            "schema_version": WEIGHT_ARTIFACT_SCHEMA_VERSION,
            "artifact_id": artifact_id,
            "artifact_kind": artifact_kind,
            "produced_by": produced_by,
            "created_at_ms": created_at_ms,
            "operation": operation,
            "operation_parameters": dict(operation_parameters or {}),
            "seed": seed,
            "weights_sha256": weights_sha,
            "base_lineage": base_lineage,
            "tensors": tensor_tuple,
            "tokenizer_id": tokenizer_id,
            "chat_template_hash": chat_template_hash,
            "dtype": architecture.dtype,
            "adapter_scaling": tuple(adapter_scaling),
            "resource_usage": resource_usage,
            "architecture": architecture,
            "model_identity": model_identity,
        }
        draft = cls.model_construct(
            **params,
            artifact_hash="0" * 64,
        )
        digest = canonical_sha256(
            draft.model_dump(mode="json", exclude={"artifact_hash"})
        )
        return cls(**params, artifact_hash=digest)

    def to_artifact_contract(
        self,
        root: Path | str,
        *,
        created_at_ms: int | None = None,
        evidence_class: EvidenceClass | None = None,
        evaluation_hashes: Sequence[str] = (),
        metadata: Mapping[str, str] | None = None,
        produced_by: str | None = None,
        relative_paths: Sequence[str] | None = None,
    ) -> ResearchArtifactContract:
        """Convert this manifest into the shared M5·3 on-disk artifact contract."""

        base = Path(root)
        paths = (
            tuple(sorted(relative_paths))
            if relative_paths is not None
            else (
                WEIGHT_ARTIFACT_MANIFEST_FILENAME,
                "manifest.json",
                "weights.npz",
            )
        )
        merged_metadata: dict[str, str] = {
            "weight_manifest_schema_version": self.schema_version,
            "weight_artifact_hash": self.artifact_hash,
            "weights_sha256": self.weights_sha256,
            "base_weights_sha256": self.base_lineage.base_weights_sha256,
            "operation": self.operation.value,
            "dtype": self.dtype.value,
            "tokenizer_id": self.tokenizer_id,
            "chat_template_hash": self.chat_template_hash,
            "seed": "" if self.seed is None else str(self.seed),
            "base_lineage_depth": str(len(self.base_lineage.parent_chain)),
        }
        if self.adapter_scaling:
            merged_metadata["adapter_ids"] = ",".join(
                record.adapter_id for record in self.adapter_scaling
            )[:2_000]
        if metadata:
            for key, value in metadata.items():
                if len(merged_metadata) >= 128:
                    raise ValueError("artifact contract metadata exceeds 128 entries")
                merged_metadata[str(key)] = str(value)[:2_000]
        return build_artifact_contract(
            base,
            paths,
            artifact_id=self.artifact_id,
            kind=self.artifact_kind,
            created_at_ms=self.created_at_ms if created_at_ms is None else created_at_ms,
            evidence_class=(
                evidence_class
                if evidence_class is not None
                else self.model_identity.evidence_class
            ),
            parent_ids=self.base_lineage.parent_ids,
            parent_content_hashes=self.base_lineage.parent_content_hashes,
            model_identity=self.model_identity,
            evaluation_hashes=tuple(evaluation_hashes),
            metadata=merged_metadata,
            produced_by=produced_by if produced_by is not None else self.produced_by,
        )


def serialize_weight_manifest(manifest: WeightArtifactManifest) -> str:
    """Canonical deterministic JSON text for ``artifact_manifest.json``."""

    return json.dumps(manifest.model_dump(mode="json"), sort_keys=True, indent=2) + "\n"


def write_weight_manifest(root: Path | str, manifest: WeightArtifactManifest) -> Path:
    """Write ``artifact_manifest.json`` under ``root`` using canonical JSON."""

    destination = Path(root) / WEIGHT_ARTIFACT_MANIFEST_FILENAME
    destination.write_text(serialize_weight_manifest(manifest), encoding="utf-8")
    return destination


def load_weight_manifest(root: Path | str) -> WeightArtifactManifest:
    """Load and verify ``artifact_manifest.json`` under ``root``."""

    path = Path(root) / WEIGHT_ARTIFACT_MANIFEST_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"missing {WEIGHT_ARTIFACT_MANIFEST_FILENAME} under {root}")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("artifact manifest JSON root must be an object")
    return WeightArtifactManifest.model_validate(loaded)


__all__ = [
    "HEX_SHA256",
    "WEIGHT_ARTIFACT_MANIFEST_FILENAME",
    "WEIGHT_ARTIFACT_SCHEMA_VERSION",
    "AdapterScalingRecord",
    "BaseLineage",
    "LineageEntry",
    "ResourceUsage",
    "TensorMetadata",
    "WeightArtifactManifest",
    "WeightOperation",
    "load_weight_manifest",
    "serialize_weight_manifest",
    "tensor_sha256",
    "weights_digest_from_tensor_hashes",
    "write_weight_manifest",
]
