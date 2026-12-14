"""Immutable base checkpoint manager and cloned disposable weight artifacts (M7·2).

Base weights are content-hashed by :func:`weights_digest`, written under
``bases/<sha256>/`` and made strictly read-only (files ``0o444``, directory
``0o555``). Every edit, adapter bake or merge writes a new cloned artifact under
``clones/<artifact_id>/`` through a staging directory and an atomic directory
rename; partial staging output is removed on cancellation/error. SHA-256 base
integrity is verified before and after every operation.

Promotion never mutates a live profile from this module: the only promotion path
delegates to M5·3 :class:`AtomicProfilePointerService`.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import stat
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Generic, TypeVar

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_core.store.evidence import monotonic_ms
from pip_workbenches.session.artifacts import (
    ArtifactKind,
    ExternalPolicySnapshot,
    M9ReleaseGateProof,
    ResearchArtifactContract,
    file_sha256,
)
from pip_workbenches.session.identity import EvidenceClass
from pip_workbenches.session.parity import ArrayComparison, compare_arrays, tolerance_for
from pip_workbenches.session.pointer_service import (
    AtomicProfilePointerService,
    ProfilePointer,
    PromotionReceipt,
)
from pip_workbenches.session.preflight import (
    PeakMemoryMeasurement,
    ResearchPreflightError,
    ResearchResourceEnvelope,
    ResearchResourcePlan,
    ResearchResourcePreflight,
    ResearchResourceRequest,
    TrainingMode,
    assert_measured_peak,
    default_research_envelope,
    measure_peak_memory,
)
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    weights_digest,
)
from pip_workbenches.weights.errors import (
    BaseCheckpointImmutableError,
    MergeCompatibilityError,
    TopologyEditForbiddenError,
    WeightArtifactError,
    WeightArtifactNotFoundError,
    WeightCheckpointIntegrityError,
    WeightOperationCancelledError,
    WeightSurgeryError,
)
from pip_workbenches.weights.manifest import (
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
)

_OPAQUE_ID_PATTERN: Final = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,199}$")
_TOPOLOGY_FORBIDDEN_DETAIL: Final = (
    "Shape-changing or topology-mutating weight edits are rejected by the M7·2 "
    "weight sandbox; run architecture/topology experiments on re-initialized "
    "scratch models in the M7·4 architecture sandbox (network_extensions)."
)

T = TypeVar("T")


class WeightOperationPlan(StrictModel):
    """Preflight budget for one weight operation, backed by M5·3 preflight."""

    api_version: str = "m7.2.weight_operation_plan.v1"
    research_plan: ResearchResourcePlan
    input_artifact_count: int = Field(ge=0)
    output_copies: int = Field(ge=1)
    disk_required_bytes: int = Field(ge=0)
    disk_quota_bytes: int = Field(ge=0)
    weights_bytes: int = Field(ge=0)
    temporaries_bytes: int = Field(ge=0)

    @property
    def committed_peak_bytes(self) -> int:
        """Planned research memory peak (weights + activations + temporaries)."""

        return self.research_plan.committed_bytes


@dataclass(frozen=True)
class MeasuredWeightOperation(Generic[T]):
    """Result, M5·3 measurement and manifest resource usage for one operation."""

    result: T
    plan: WeightOperationPlan
    measurement: PeakMemoryMeasurement[T]
    resource_usage: ResourceUsage


@dataclass(frozen=True)
class CheckpointArtifact:
    """Handle to a read-only base checkpoint or a cloned disposable artifact."""

    artifact_id: str
    root: Path
    manifest: WeightArtifactManifest
    is_base: bool

    @property
    def weights_sha256(self) -> str:
        """SHA-256 digest of the current parameter arrays."""

        return self.manifest.weights_sha256

    @property
    def base_weights_sha256(self) -> str:
        """SHA-256 digest of the immutable root base weights."""

        return self.manifest.base_lineage.base_weights_sha256

    @property
    def base_lineage(self) -> BaseLineage:
        """Pinned base checkpoint hash and ancestor parent chain."""

        return self.manifest.base_lineage

    def _load_and_verify(self) -> ReferenceTransformer:
        if self.is_base:
            _assert_read_only(self.root)
        manifest_path = self.root / "artifact_manifest.json"
        if not manifest_path.is_file():
            raise WeightCheckpointIntegrityError(
                f"artifact {self.artifact_id!r} is missing artifact_manifest.json",
                artifact_id=self.artifact_id,
            )
        try:
            loaded_manifest = load_weight_manifest(self.root)
        except Exception as exc:
            raise WeightCheckpointIntegrityError(
                f"artifact {self.artifact_id!r} manifest is invalid: {exc}",
                artifact_id=self.artifact_id,
            ) from exc
        if loaded_manifest.artifact_id != self.artifact_id:
            raise WeightCheckpointIntegrityError(
                "artifact directory id disagrees with its manifest artifact_id",
                artifact_id=self.artifact_id,
                manifest_artifact_id=loaded_manifest.artifact_id,
            )
        if loaded_manifest.weights_sha256 != self.manifest.weights_sha256:
            raise WeightCheckpointIntegrityError(
                "artifact manifest changed on disk since it was loaded",
                artifact_id=self.artifact_id,
            )
        try:
            backend = ReferenceTransformer.load_checkpoint(
                self.root,
                expected_weights_sha256=loaded_manifest.weights_sha256,
            )
        except Exception as exc:
            raise WeightCheckpointIntegrityError(
                f"artifact {self.artifact_id!r} checkpoint verification failed: {exc}",
                artifact_id=self.artifact_id,
            ) from exc
        if backend.config != loaded_manifest.architecture:
            raise WeightCheckpointIntegrityError(
                "artifact architecture disagrees with saved checkpoint manifest",
                artifact_id=self.artifact_id,
            )
        params = backend.parameters
        expected_names = {tensor.name for tensor in loaded_manifest.tensors}
        if set(params) != expected_names:
            raise WeightCheckpointIntegrityError(
                "artifact tensor names disagree with saved parameters",
                artifact_id=self.artifact_id,
            )
        for tensor in loaded_manifest.tensors:
            array = params[tensor.name]
            if tuple(int(dim) for dim in array.shape) != tensor.shape:
                raise WeightCheckpointIntegrityError(
                    f"tensor {tensor.name!r} shape disagrees with manifest",
                    artifact_id=self.artifact_id,
                )
            if str(array.dtype) != tensor.dtype:
                raise WeightCheckpointIntegrityError(
                    f"tensor {tensor.name!r} dtype disagrees with manifest",
                    artifact_id=self.artifact_id,
                )
            if tensor_sha256(tensor.name, array) != tensor.sha256:
                raise WeightCheckpointIntegrityError(
                    f"tensor {tensor.name!r} hash disagrees with manifest",
                    artifact_id=self.artifact_id,
                )
        return backend

    def verify_on_disk(self) -> None:
        """Verify manifest hash, checkpoint file hash, and every tensor digest."""

        self._load_and_verify()

    def load_backend(self) -> ReferenceTransformer:
        """Load a verified independent backend copy of this artifact's weights."""

        return self._load_and_verify()

    def to_artifact_contract(
        self,
        *,
        created_at_ms: int | None = None,
        evidence_class: EvidenceClass | None = None,
        evaluation_hashes: Sequence[str] = (),
        metadata: Mapping[str, str] | None = None,
        produced_by: str | None = None,
        relative_paths: Sequence[str] | None = None,
    ) -> ResearchArtifactContract:
        """Convert to the shared M5·3 on-disk :class:`ResearchArtifactContract`."""

        return self.manifest.to_artifact_contract(
            self.root,
            created_at_ms=created_at_ms,
            evidence_class=evidence_class,
            evaluation_hashes=evaluation_hashes,
            metadata=metadata,
            produced_by=produced_by,
            relative_paths=relative_paths,
        )

    def promote(
        self,
        *,
        service: AtomicProfilePointerService,
        profile_name: str,
        expected_old_pointer: ProfilePointer | None,
        policy: ExternalPolicySnapshot,
        gate_proof: M9ReleaseGateProof,
        evaluation_artifacts: Sequence[tuple[ResearchArtifactContract, Path | str]] = (),
        policy_path: Path | str | None = None,
        created_at_ms: int | None = None,
        evidence_class: EvidenceClass | None = None,
        metadata: Mapping[str, str] | None = None,
        failure_injector: Callable[[str], None] | None = None,
    ) -> PromotionReceipt:
        """Delegate promotion exclusively to M5·3 :class:`AtomicProfilePointerService`."""

        return promote_weight_artifact(
            service=service,
            artifact=self,
            profile_name=profile_name,
            expected_old_pointer=expected_old_pointer,
            policy=policy,
            gate_proof=gate_proof,
            evaluation_artifacts=evaluation_artifacts,
            policy_path=policy_path,
            created_at_ms=created_at_ms,
            evidence_class=evidence_class,
            metadata=metadata,
            failure_injector=failure_injector,
        )


class BaseIntegrityReport(StrictModel):
    """Proof that one immutable base checkpoint still matches its exact hashes."""

    base_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifact_id: str
    artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    weights_file_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    permissions_read_only: bool
    parent_chain_empty: bool
    passed: bool
    detail: str = Field(min_length=1, max_length=1_000)


class DiscardReport(StrictModel):
    """One-click clone discard record, optionally proving restored forward parity."""

    artifact_id: str
    base_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    removed_bytes: int = Field(ge=0)
    removed_file_count: int = Field(ge=0)
    base_intact: bool
    parity_checked: bool
    parity_passed: bool | None = None
    parity_max_abs_error: float | None = Field(default=None, ge=0.0)
    parity_max_rel_error: float | None = Field(default=None, ge=0.0)
    detail: str = Field(min_length=1, max_length=1_000)


def _assert_read_only(root: Path) -> None:
    if not root.is_dir():
        raise BaseCheckpointImmutableError(
            f"base checkpoint directory {str(root)!r} is missing",
            path=str(root),
        )
    if stat.S_IMODE(root.stat().st_mode) & 0o222:
        raise BaseCheckpointImmutableError(
            f"base checkpoint directory {str(root)!r} is writable",
            path=str(root),
        )
    for path in sorted(root.rglob("*")):
        if stat.S_IMODE(path.stat().st_mode) & 0o222:
            raise BaseCheckpointImmutableError(
                f"base checkpoint path {str(path)!r} is writable",
                path=str(path),
            )


def _chmod_read_only(root: Path) -> None:
    for path in sorted(root.rglob("*"), reverse=True):
        os.chmod(path, 0o555 if path.is_dir() else 0o444)
    os.chmod(root, 0o555)


def _file_size(path: Path) -> int:
    return path.stat().st_size


def _directory_usage(root: Path) -> tuple[int, int]:
    total = 0
    count = 0
    for path in sorted(root.rglob("*")):
        if path.is_file():
            total += path.stat().st_size
            count += 1
    return total, count


def _research_request_for_artifact(
    *,
    manifest: WeightArtifactManifest,
    envelope: ResearchResourceEnvelope,
) -> ResearchResourceRequest:
    config = manifest.architecture
    parameters = sum(tensor.num_elements for tensor in manifest.tensors)
    return ResearchResourceRequest(
        envelope=envelope,
        model_parameters=parameters,
        layers=config.n_layers,
        kv_heads=config.n_heads,
        head_dim=config.head_dim,
        hidden_size=config.d_model,
        vocab_size=config.vocab_size,
        context_len=config.max_seq_len,
        num_images=0,
        num_candidates=1,
        concurrency=1,
        dtype=config.dtype,
        training_mode=TrainingMode.INFERENCE,
    )


def _validate_layout(
    *,
    expected: Sequence[TensorMetadata],
    candidate: Mapping[str, npt.NDArray[Any]],
) -> None:
    expected_by_name = {tensor.name: tensor for tensor in expected}
    candidate_names = set(candidate)
    missing = sorted(set(expected_by_name) - candidate_names)
    extra = sorted(candidate_names - set(expected_by_name))
    if missing or extra:
        raise TopologyEditForbiddenError(
            f"{_TOPOLOGY_FORBIDDEN_DETAIL} Missing keys: {missing!r}; extra keys: {extra!r}",
            missing_keys=tuple(missing),
            extra_keys=tuple(extra),
        )
    for name, tensor in expected_by_name.items():
        value = np.asarray(candidate[name])
        shape = tuple(int(dim) for dim in value.shape)
        if shape != tensor.shape:
            raise TopologyEditForbiddenError(
                f"{_TOPOLOGY_FORBIDDEN_DETAIL} Tensor {name!r} shape {shape} != {tensor.shape}",
                tensor=name,
                expected_shape=tensor.shape,
                actual_shape=shape,
            )
        if str(value.dtype) != tensor.dtype:
            raise TopologyEditForbiddenError(
                f"{_TOPOLOGY_FORBIDDEN_DETAIL} Tensor {name!r} dtype "
                f"{value.dtype} != {tensor.dtype}",
                tensor=name,
                expected_dtype=tensor.dtype,
                actual_dtype=str(value.dtype),
            )
        if not bool(np.all(np.isfinite(value))):
            raise WeightSurgeryError(
                f"tensor {name!r} contains non-finite values after weight operation",
                tensor=name,
            )


class WeightCheckpointManager:
    """Content-hashed immutable base checkpoints plus clone artifact lifecycle."""

    def __init__(
        self,
        root: Path | str,
        *,
        clock_ms: Callable[[], int] = monotonic_ms,
        envelope: ResearchResourceEnvelope | None = None,
    ) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._bases = self._root / "bases"
        self._clones = self._root / "clones"
        self._bases.mkdir(parents=True, exist_ok=True)
        self._clones.mkdir(parents=True, exist_ok=True)
        self._clock_ms = clock_ms
        self._envelope = envelope if envelope is not None else default_research_envelope()
        self._lock = threading.RLock()

    @property
    def root(self) -> Path:
        """Private local storage root for bases and clones."""

        return self._root

    @property
    def bases_root(self) -> Path:
        """Directory holding read-only content-addressed base checkpoints."""

        return self._bases

    @property
    def clones_root(self) -> Path:
        """Directory holding disposable cloned artifacts."""

        return self._clones

    @property
    def envelope(self) -> ResearchResourceEnvelope:
        """Declared memory/disk envelope used for every preflight plan."""

        return self._envelope

    # -------------------------------------------------------------- base store

    def register_base(self, backend: ReferenceTransformer) -> CheckpointArtifact:
        """Persist a backend's base weights as an immutable read-only checkpoint."""

        if backend.active_adapter_ids:
            raise WeightArtifactError(
                "base registration requires unadapted base weights; detach adapters first"
            )
        params = backend.parameters
        base_sha = weights_digest(params)
        target = self._bases / base_sha
        with self._lock:
            if target.exists():
                report = self.verify_base(base_sha)
                artifact = self._artifact_from_root(target, is_base=True)
                if report.base_sha256 != base_sha:  # pragma: no cover - defensive
                    raise BaseCheckpointImmutableError("base hash mismatch")
                return artifact
            artifact_id = f"base-{base_sha[:16]}"
            config = backend.config
            parameter_count = sum(int(value.size) for value in params.values())
            request = ResearchResourceRequest(
                envelope=self._envelope,
                model_parameters=parameter_count,
                layers=config.n_layers,
                kv_heads=config.n_heads,
                head_dim=config.head_dim,
                hidden_size=config.d_model,
                vocab_size=config.vocab_size,
                context_len=config.max_seq_len,
                dtype=config.dtype,
                training_mode=TrainingMode.INFERENCE,
            )
            research_plan = ResearchResourcePreflight(request).preflight()
            disk_required = research_plan.disk_footprint_bytes
            if disk_required > research_plan.disk_quota_bytes:
                raise ResearchPreflightError(
                    "base checkpoint disk footprint exceeds the research disk quota",
                    stage="disk",
                    required_bytes=disk_required,
                    available_bytes=research_plan.disk_quota_bytes,
                    largest_consumer="disk_footprint",
                    stop_path_reserve_bytes=research_plan.stop_path_reserve_bytes,
                    guidance="Raise the explicit disk quota or use a smaller checkpoint.",
                )
            staging = self._bases / f".staging-base-{uuid.uuid4().hex}"
            staging.mkdir(parents=True)
            try:
                def _save() -> None:
                    backend.save_checkpoint(
                        staging,
                        extra_metadata={
                            "artifact_id": artifact_id,
                            "operation": WeightOperation.BASE_IMPORT.value,
                            "base_weights_sha256": base_sha,
                        },
                    )

                measurement = measure_peak_memory(_save, plan=research_plan)
                assert_measured_peak(research_plan, measurement.actual_peak_bytes)
                payload_bytes = _file_size(staging / "weights.npz") + _file_size(
                    staging / "manifest.json"
                )
                usage = ResourceUsage(
                    planned_peak_bytes=research_plan.committed_bytes,
                    measured_peak_bytes=measurement.actual_peak_bytes,
                    planned_disk_bytes=disk_required,
                    planned_weights_bytes=research_plan.weights_bytes,
                    planned_temporaries_bytes=research_plan.temporaries_bytes,
                    disk_quota_bytes=research_plan.disk_quota_bytes,
                    within_plan=measurement.actual_peak_bytes
                    <= research_plan.committed_bytes,
                    within_stop_reserve=measurement.actual_peak_bytes
                    <= research_plan.peak_ceiling_bytes,
                    disk_within_quota=disk_required <= research_plan.disk_quota_bytes,
                    preflight_profile_id=research_plan.profile_id,
                    hardware=measurement.hardware,
                    limitations=measurement.limitations,
                )
                lineage = BaseLineage(
                    base_checkpoint_id=config.checkpoint_id,
                    base_checkpoint_revision=config.checkpoint_revision,
                    base_weights_sha256=base_sha,
                    root_artifact_id=artifact_id,
                    parent_chain=(),
                )

                def _build(resource_usage: ResourceUsage) -> WeightArtifactManifest:
                    return WeightArtifactManifest.create(
                        artifact_id=artifact_id,
                        artifact_kind=ArtifactKind.WEIGHTS,
                        created_at_ms=self._clock_ms(),
                        operation=WeightOperation.BASE_IMPORT,
                        operation_parameters={"source": "reference_transformer"},
                        seed=config.seed,
                        weights=params,
                        architecture=config,
                        base_lineage=lineage,
                        tokenizer_id=backend.identity.tokenizer_id,
                        chat_template_hash=backend.identity.chat_template_hash,
                        adapter_scaling=(),
                        resource_usage=resource_usage,
                        model_identity=backend.identity,
                    )

                manifest = self._finalize_manifest(
                    root=staging,
                    payload_bytes=payload_bytes,
                    base_usage=usage,
                    builder=_build,
                )
                if manifest.weights_sha256 != base_sha:  # pragma: no cover - defensive
                    raise BaseCheckpointImmutableError("registered base digest mismatch")
                _chmod_read_only(staging)
                if target.exists():
                    shutil.rmtree(staging, ignore_errors=True)
                    self.verify_base(base_sha)
                    return self._artifact_from_root(target, is_base=True)
                staging.rename(target)
                staging = target
            finally:
                if staging.exists() and staging != target:
                    _force_remove(staging)
            self.verify_base(base_sha)
            return self._artifact_from_root(target, is_base=True)

    def register_base_directory(
        self,
        directory: Path | str,
        *,
        expected_weights_sha256: str | None = None,
    ) -> CheckpointArtifact:
        """Verify an existing M5·3 checkpoint directory and store it read-only."""

        backend = ReferenceTransformer.load_checkpoint(
            directory, expected_weights_sha256=expected_weights_sha256
        )
        return self.register_base(backend)

    def base(self, base_sha256: str) -> CheckpointArtifact:
        """Return the verified immutable base artifact for a weights digest."""

        self.verify_base(base_sha256)
        return self._artifact_from_root(self._bases / base_sha256, is_base=True)

    def list_bases(self) -> tuple[CheckpointArtifact, ...]:
        """Every registered read-only base artifact in deterministic order."""

        results: list[CheckpointArtifact] = []
        if not self._bases.is_dir():
            return ()
        for path in sorted(self._bases.iterdir()):
            if not path.is_dir() or path.name.startswith("."):
                continue
            results.append(self._artifact_from_root(path, is_base=True))
        return tuple(results)

    def verify_base(self, base_sha256: str) -> BaseIntegrityReport:
        """Fail closed unless the base checkpoint is read-only and hash-identical."""

        root = self._bases / base_sha256
        if not base_sha256 or "/" in base_sha256 or "\\" in base_sha256:
            raise WeightArtifactNotFoundError("invalid base digest")
        if not root.is_dir():
            raise WeightArtifactNotFoundError(
                f"base checkpoint {base_sha256!r} is not registered",
                base_sha256=base_sha256,
            )
        try:
            _assert_read_only(root)
            manifest = load_weight_manifest(root)
            if manifest.operation is not WeightOperation.BASE_IMPORT:
                raise BaseCheckpointImmutableError(
                    "base checkpoint manifest operation is not base_import"
                )
            if manifest.artifact_kind is not ArtifactKind.WEIGHTS:
                raise BaseCheckpointImmutableError("base checkpoint kind is not weights")
            if manifest.weights_sha256 != base_sha256:
                raise BaseCheckpointImmutableError(
                    "base checkpoint weights digest disagrees with its directory"
                )
            if manifest.base_lineage.base_weights_sha256 != base_sha256:
                raise BaseCheckpointImmutableError(
                    "base checkpoint lineage base hash disagrees with directory"
                )
            if manifest.base_lineage.parent_chain:
                raise BaseCheckpointImmutableError(
                    "base checkpoint lineage parent_chain must be empty"
                )
            artifact = CheckpointArtifact(
                artifact_id=manifest.artifact_id,
                root=root,
                manifest=manifest,
                is_base=True,
            )
            backend = artifact._load_and_verify()
            weights_file_sha = file_sha256(root / "weights.npz")
            if weights_digest(backend.parameters) != base_sha256:
                raise BaseCheckpointImmutableError(
                    "base checkpoint arrays do not match the content-addressed digest"
                )
            return BaseIntegrityReport(
                base_sha256=base_sha256,
                artifact_id=manifest.artifact_id,
                artifact_hash=manifest.artifact_hash,
                weights_file_sha256=weights_file_sha,
                weights_sha256=manifest.weights_sha256,
                permissions_read_only=True,
                parent_chain_empty=True,
                passed=True,
                detail=(
                    f"base {manifest.artifact_id} read-only chmod verified; "
                    f"weights.npz sha256={weights_file_sha[:16]}… "
                    f"weights_sha256={base_sha256[:16]}…"
                ),
            )
        except BaseCheckpointImmutableError:
            raise
        except WeightArtifactError as exc:
            raise BaseCheckpointImmutableError(
                f"base checkpoint {base_sha256!r} failed integrity verification: {exc}",
                base_sha256=base_sha256,
            ) from exc
        except Exception as exc:
            raise BaseCheckpointImmutableError(
                f"base checkpoint {base_sha256!r} failed integrity verification: {exc}",
                base_sha256=base_sha256,
            ) from exc

    def verify_all_bases(self) -> tuple[BaseIntegrityReport, ...]:
        """Verify every registered immutable base before/after an operation."""

        reports: list[BaseIntegrityReport] = []
        if not self._bases.is_dir():
            return ()
        for path in sorted(self._bases.iterdir()):
            if not path.is_dir() or path.name.startswith("."):
                continue
            reports.append(self.verify_base(path.name))
        return tuple(reports)

    def load_base_backend(self, base_sha256: str) -> ReferenceTransformer:
        """Load a verified independent backend copy of an immutable base."""

        self.verify_base(base_sha256)
        artifact = self._artifact_from_root(self._bases / base_sha256, is_base=True)
        return artifact.load_backend()

    # -------------------------------------------------------------- preflight

    def plan_operation(
        self,
        input_artifacts: Sequence[CheckpointArtifact],
        *,
        output_copies: int = 1,
    ) -> WeightOperationPlan:
        """Estimate memory + temporaries + disk via M5·3 preflight before allocating."""

        if not input_artifacts:
            raise ValueError("plan_operation requires at least one input artifact")
        if output_copies < 1:
            raise ValueError("output_copies must be at least 1")
        primary = input_artifacts[0].manifest
        request = _research_request_for_artifact(
            manifest=primary, envelope=self._envelope
        )
        research_plan = ResearchResourcePreflight(request).preflight()
        disk_required = research_plan.disk_footprint_bytes * (
            len(input_artifacts) + output_copies
        )
        if disk_required > research_plan.disk_quota_bytes:
            raise ResearchPreflightError(
                f"weight operation needs {disk_required} disk bytes for "
                f"{len(input_artifacts)} inputs + {output_copies} output copies "
                f"but quota is {research_plan.disk_quota_bytes}",
                stage="disk",
                required_bytes=disk_required,
                available_bytes=research_plan.disk_quota_bytes,
                largest_consumer="disk_footprint",
                stop_path_reserve_bytes=research_plan.stop_path_reserve_bytes,
                guidance=(
                    "Discard unused clones, lower precision, or raise the explicit "
                    "research disk quota before running weight surgery/merging."
                ),
            )
        return WeightOperationPlan(
            research_plan=research_plan,
            input_artifact_count=len(input_artifacts),
            output_copies=output_copies,
            disk_required_bytes=disk_required,
            disk_quota_bytes=research_plan.disk_quota_bytes,
            weights_bytes=research_plan.weights_bytes,
            temporaries_bytes=research_plan.temporaries_bytes,
        )

    def run_measured(
        self,
        plan: WeightOperationPlan,
        fn: Callable[[], T],
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> MeasuredWeightOperation[T]:
        """Run one allocation/compute step under M5·3 peak measurement and limits."""

        if cancel_check is not None and cancel_check():
            raise WeightOperationCancelledError("weight operation cancelled before allocation")
        measurement = measure_peak_memory(fn, plan=plan.research_plan)
        assert_measured_peak(plan.research_plan, measurement.actual_peak_bytes)
        usage = ResourceUsage(
            planned_peak_bytes=plan.research_plan.committed_bytes,
            measured_peak_bytes=measurement.actual_peak_bytes,
            planned_disk_bytes=plan.disk_required_bytes,
            planned_weights_bytes=plan.weights_bytes,
            planned_temporaries_bytes=plan.temporaries_bytes,
            disk_quota_bytes=plan.disk_quota_bytes,
            within_plan=measurement.actual_peak_bytes <= plan.research_plan.committed_bytes,
            within_stop_reserve=measurement.actual_peak_bytes
            <= plan.research_plan.peak_ceiling_bytes,
            disk_within_quota=plan.disk_required_bytes <= plan.disk_quota_bytes,
            preflight_profile_id=plan.research_plan.profile_id,
            hardware=measurement.hardware,
            limitations=measurement.limitations,
        )
        return MeasuredWeightOperation(
            result=measurement.result,
            plan=plan,
            measurement=measurement,
            resource_usage=usage,
        )

    # ------------------------------------------------------------------ clones

    def clone_from_weights(
        self,
        parents: CheckpointArtifact | Sequence[CheckpointArtifact],
        weights: Mapping[str, npt.NDArray[Any]],
        *,
        operation: WeightOperation,
        operation_parameters: Mapping[str, Any] | None = None,
        seed: int | None = None,
        artifact_kind: ArtifactKind = ArtifactKind.WEIGHTS,
        adapter_scaling: Sequence[AdapterScalingRecord] = (),
        resource_usage: ResourceUsage | None = None,
        artifact_id: str | None = None,
        produced_by: str = "pip_workbenches.weights",
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """Atomically commit weights into a new isolated clone artifact."""

        parent_tuple = (
            (parents,) if isinstance(parents, CheckpointArtifact) else tuple(parents)
        )
        if not parent_tuple:
            raise WeightArtifactError("clone_from_weights requires at least one parent")
        if cancel_check is not None and cancel_check():
            raise WeightOperationCancelledError("weight operation cancelled before staging")
        primary = parent_tuple[0]
        config = primary.manifest.architecture
        for parent in parent_tuple[1:]:
            if (
                parent.base_weights_sha256 != primary.base_weights_sha256
                or parent.manifest.base_lineage.base_checkpoint_id
                != primary.manifest.base_lineage.base_checkpoint_id
                or parent.manifest.base_lineage.base_checkpoint_revision
                != primary.manifest.base_lineage.base_checkpoint_revision
            ):
                raise MergeCompatibilityError(
                    "clone parents do not share one common immutable base lineage"
                )
            if parent.manifest.architecture != config:
                raise TopologyEditForbiddenError(
                    f"{_TOPOLOGY_FORBIDDEN_DETAIL} Parent architectures disagree."
                )
            primary_layout = [
                (tensor.name, tensor.shape, tensor.dtype)
                for tensor in primary.manifest.tensors
            ]
            other_layout = [
                (tensor.name, tensor.shape, tensor.dtype)
                for tensor in parent.manifest.tensors
            ]
            if other_layout != primary_layout:
                raise TopologyEditForbiddenError(
                    f"{_TOPOLOGY_FORBIDDEN_DETAIL} Parent tensor layouts disagree."
                )
        resolved_id = artifact_id or (
            f"clone-{operation.value}-{uuid.uuid4().hex[:12]}"
        )
        if not _OPAQUE_ID_PATTERN.fullmatch(resolved_id):
            raise WeightArtifactError(
                f"invalid artifact_id {resolved_id!r}; expected opaque id without path separators"
            )
        target = self._clones / resolved_id
        if target.exists():
            raise WeightArtifactError(f"clone artifact {resolved_id!r} already exists")
        casted: dict[str, npt.NDArray[Any]] = {}
        for name, value in weights.items():
            array = np.asarray(value)
            if array.dtype != config.np_dtype:
                try:
                    array = array.astype(config.np_dtype, copy=False)
                except (TypeError, ValueError) as exc:
                    raise WeightSurgeryError(
                        f"tensor {name!r} cannot be cast to {config.dtype.value}"
                    ) from exc
            casted[name] = np.ascontiguousarray(array)
        _validate_layout(expected=primary.manifest.tensors, candidate=casted)
        self.verify_all_bases()
        backend = ReferenceTransformer(config)
        backend.apply_weight_overrides(casted)
        new_weights_sha = weights_digest(backend.parameters)
        if cancel_check is not None and cancel_check():
            raise WeightOperationCancelledError("weight operation cancelled before staging")
        parent_chain: list[LineageEntry] = []
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()

        def _append(entry: LineageEntry) -> None:
            if entry.artifact_id in seen_ids or entry.artifact_hash in seen_hashes:
                return
            parent_chain.append(entry)
            seen_ids.add(entry.artifact_id)
            seen_hashes.add(entry.artifact_hash)

        for parent in parent_tuple:
            for entry in parent.manifest.base_lineage.parent_chain:
                _append(entry)
            _append(
                LineageEntry(
                    artifact_id=parent.artifact_id,
                    artifact_hash=parent.manifest.artifact_hash,
                    operation=parent.manifest.operation,
                    weights_sha256=parent.manifest.weights_sha256,
                    artifact_kind=parent.manifest.artifact_kind,
                )
            )
        base_lineage = BaseLineage(
            base_checkpoint_id=primary.manifest.base_lineage.base_checkpoint_id,
            base_checkpoint_revision=primary.manifest.base_lineage.base_checkpoint_revision,
            base_weights_sha256=primary.manifest.base_lineage.base_weights_sha256,
            root_artifact_id=primary.manifest.base_lineage.root_artifact_id,
            parent_chain=tuple(parent_chain),
        )
        identity = backend.identity
        if identity.checkpoint_hash != new_weights_sha:  # pragma: no cover - defensive
            raise WeightCheckpointIntegrityError("computed weights digest disagrees with identity")
        usage = (
            resource_usage
            if resource_usage is not None
            else ResourceUsage.unmeasured(
                "caller did not run M5·3 preflight/peak measurement for this clone"
            )
        )
        staging = self._clones / f".staging-{resolved_id}-{uuid.uuid4().hex[:8]}"
        staging.mkdir(parents=True)
        renamed = False
        try:
            metadata = {
                "artifact_id": resolved_id,
                "operation": operation.value,
                "base_weights_sha256": base_lineage.base_weights_sha256,
                "parent_count": str(len(parent_tuple)),
                "lineage_depth": str(len(parent_chain)),
            }
            if adapter_scaling:
                metadata["adapter_ids"] = ",".join(
                    record.adapter_id for record in adapter_scaling
                )[:2_000]
            backend.save_checkpoint(staging, extra_metadata=metadata)
            payload_bytes = _file_size(staging / "weights.npz") + _file_size(
                staging / "manifest.json"
            )
            converted_parameters = dict(operation_parameters or {})
            normalized_parameters: dict[str, Any] = {}
            for key, value in converted_parameters.items():
                normalized_parameters[str(key)] = _json_safe(value)
            created_at_ms = int(self._clock_ms())

            def _build(resource: ResourceUsage) -> WeightArtifactManifest:
                return WeightArtifactManifest.create(
                    artifact_id=resolved_id,
                    artifact_kind=artifact_kind,
                    created_at_ms=created_at_ms,
                    operation=operation,
                    operation_parameters=normalized_parameters,
                    seed=seed,
                    weights=casted,
                    architecture=config,
                    base_lineage=base_lineage,
                    tokenizer_id=identity.tokenizer_id,
                    chat_template_hash=identity.chat_template_hash,
                    adapter_scaling=tuple(adapter_scaling),
                    resource_usage=resource,
                    model_identity=identity,
                    produced_by=produced_by,
                )

            manifest = self._finalize_manifest(
                root=staging,
                payload_bytes=payload_bytes,
                base_usage=usage,
                builder=_build,
            )
            if cancel_check is not None and cancel_check():
                raise WeightOperationCancelledError(
                    "weight operation cancelled before atomic clone commit"
                )
            if target.exists():
                raise WeightArtifactError(f"clone artifact {resolved_id!r} already exists")
            staging.rename(target)
            renamed = True
            artifact = CheckpointArtifact(
                artifact_id=resolved_id,
                root=target,
                manifest=manifest,
                is_base=False,
            )
            artifact.verify_on_disk()
            self.verify_all_bases()
            return artifact
        except Exception:
            if renamed and target.exists():
                _force_remove(target)
            raise
        finally:
            if staging.exists():
                _force_remove(staging)

    def get(self, artifact_id: str) -> CheckpointArtifact:
        """Resolve a clone or base artifact by artifact id."""

        if not _OPAQUE_ID_PATTERN.fullmatch(artifact_id):
            raise WeightArtifactNotFoundError(f"invalid artifact id {artifact_id!r}")
        clone_path = self._clones / artifact_id
        if clone_path.is_dir():
            manifest = load_weight_manifest(clone_path)
            return CheckpointArtifact(
                artifact_id=manifest.artifact_id,
                root=clone_path,
                manifest=manifest,
                is_base=False,
            )
        for path in sorted(self._bases.iterdir()):
            if not path.is_dir() or path.name.startswith("."):
                continue
            manifest = load_weight_manifest(path)
            if manifest.artifact_id == artifact_id:
                return CheckpointArtifact(
                    artifact_id=artifact_id,
                    root=path,
                    manifest=manifest,
                    is_base=True,
                )
        raise WeightArtifactNotFoundError(f"no weight artifact {artifact_id!r}")

    def list_clones(self) -> tuple[CheckpointArtifact, ...]:
        """Every committed clone artifact sorted by artifact id."""

        results: list[CheckpointArtifact] = []
        if not self._clones.is_dir():
            return ()
        for path in sorted(self._clones.iterdir()):
            if not path.is_dir() or path.name.startswith("."):
                continue
            manifest = load_weight_manifest(path)
            results.append(
                CheckpointArtifact(
                    artifact_id=manifest.artifact_id,
                    root=path,
                    manifest=manifest,
                    is_base=False,
                )
            )
        return tuple(sorted(results, key=lambda item: item.artifact_id))

    def discard_clone(
        self,
        artifact_id: str,
        *,
        parity_token_ids: Sequence[int] | None = None,
        expected_logits: npt.NDArray[Any] | None = None,
    ) -> DiscardReport:
        """Atomically discard one clone and optionally prove restored base parity."""

        if not _OPAQUE_ID_PATTERN.fullmatch(artifact_id):
            raise WeightArtifactError(f"invalid artifact id {artifact_id!r}")
        if (parity_token_ids is None) != (expected_logits is None):
            raise ValueError(
                "provide both parity_token_ids and expected_logits to check restoration"
            )
        target = self._clones / artifact_id
        if not target.is_dir():
            raise WeightArtifactNotFoundError(
                f"clone artifact {artifact_id!r} does not exist", artifact_id=artifact_id
            )
        self.verify_all_bases()
        manifest = load_weight_manifest(target)
        if manifest.artifact_id != artifact_id:
            raise WeightCheckpointIntegrityError(
                "clone directory id disagrees with its manifest", artifact_id=artifact_id
            )
        removed_bytes, removed_count = _directory_usage(target)
        tombstone = self._clones / f".discard-{artifact_id}-{uuid.uuid4().hex[:8]}"
        target.rename(tombstone)
        try:
            _force_remove(tombstone)
        except Exception as exc:  # pragma: no cover - defensive cleanup
            raise WeightArtifactError(
                f"failed to clean discarded clone {artifact_id!r}: {exc}",
                artifact_id=artifact_id,
            ) from exc
        self.verify_all_bases()
        base_sha = manifest.base_lineage.base_weights_sha256
        parity_checked = parity_token_ids is not None and expected_logits is not None
        parity_passed: bool | None = None
        max_abs: float | None = None
        max_rel: float | None = None
        detail = (
            f"discarded clone {artifact_id} ({removed_count} files, {removed_bytes} bytes); "
            "immutable base hashes verified before/after"
        )
        if parity_checked:
            assert parity_token_ids is not None and expected_logits is not None
            base_backend = self.load_base_backend(base_sha)
            actual = base_backend.forward(tuple(int(t) for t in parity_token_ids)).raw_logits
            comparison: ArrayComparison = compare_arrays(
                actual,
                np.asarray(expected_logits),
                tolerance_for(base_backend.config.dtype),
            )
            parity_passed = comparison.passed
            max_abs = comparison.max_abs_error
            max_rel = comparison.max_rel_error
            detail += (
                f"; restored base forward parity passed={comparison.passed} "
                f"max_abs={comparison.max_abs_error:.3e} max_rel={comparison.max_rel_error:.3e}"
            )
        return DiscardReport(
            artifact_id=artifact_id,
            base_sha256=base_sha,
            removed_bytes=removed_bytes,
            removed_file_count=removed_count,
            base_intact=True,
            parity_checked=parity_checked,
            parity_passed=parity_passed,
            parity_max_abs_error=max_abs,
            parity_max_rel_error=max_rel,
            detail=detail,
        )

    def reset_clone(
        self,
        artifact_id: str,
        *,
        parity_token_ids: Sequence[int] | None = None,
        expected_logits: npt.NDArray[Any] | None = None,
    ) -> DiscardReport:
        """Alias of :meth:`discard_clone` for one-click discard/reset."""

        return self.discard_clone(
            artifact_id,
            parity_token_ids=parity_token_ids,
            expected_logits=expected_logits,
        )

    def discard_all_clones(self) -> tuple[DiscardReport, ...]:
        """Discard every committed clone; immutable bases are untouched."""

        reports: list[DiscardReport] = []
        for artifact in self.list_clones():
            reports.append(self.discard_clone(artifact.artifact_id))
        return tuple(reports)

    # --------------------------------------------------------------- internals

    def _artifact_from_root(self, root: Path, *, is_base: bool) -> CheckpointArtifact:
        try:
            manifest = load_weight_manifest(root)
        except Exception as exc:
            raise WeightCheckpointIntegrityError(
                f"cannot load artifact manifest under {str(root)!r}: {exc}"
            ) from exc
        return CheckpointArtifact(
            artifact_id=manifest.artifact_id,
            root=root,
            manifest=manifest,
            is_base=is_base,
        )

    def _finalize_manifest(
        self,
        *,
        root: Path,
        payload_bytes: int,
        base_usage: ResourceUsage,
        builder: Callable[[ResourceUsage], WeightArtifactManifest],
    ) -> WeightArtifactManifest:
        guessed = payload_bytes
        manifest: WeightArtifactManifest | None = None
        text = ""
        for _ in range(8):
            usage = base_usage.model_copy(update={"measured_disk_bytes": guessed})
            manifest = builder(usage)
            text = serialize_weight_manifest(manifest)
            total = payload_bytes + len(text.encode("utf-8"))
            if total == guessed:
                break
            guessed = total
        else:  # pragma: no cover - defensive convergence guard
            raise WeightArtifactError("could not stabilize manifest disk accounting")
        assert manifest is not None
        (root / "artifact_manifest.json").write_text(text, encoding="utf-8")
        return manifest


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _force_remove(root: Path) -> None:
    def _make_writable(path: Path) -> None:
        with contextlib.suppress(OSError):
            os.chmod(path, 0o700 if path.is_dir() else 0o600)

    if not root.exists():
        return
    for path in sorted(root.rglob("*"), reverse=True):
        _make_writable(path)
    _make_writable(root)
    shutil.rmtree(root, ignore_errors=True)


def promote_weight_artifact(
    *,
    service: AtomicProfilePointerService,
    artifact: CheckpointArtifact,
    profile_name: str,
    expected_old_pointer: ProfilePointer | None,
    policy: ExternalPolicySnapshot,
    gate_proof: M9ReleaseGateProof,
    evaluation_artifacts: Sequence[tuple[ResearchArtifactContract, Path | str]] = (),
    policy_path: Path | str | None = None,
    created_at_ms: int | None = None,
    evidence_class: EvidenceClass | None = None,
    metadata: Mapping[str, str] | None = None,
    failure_injector: Callable[[str], None] | None = None,
) -> PromotionReceipt:
    """Delegate promotion exclusively to the M5·3 atomic profile-pointer service.

    This module never writes a profile pointer file, ledger entry or live
    operator profile. It converts the weight artifact manifest into the shared
    M5·3 :class:`ResearchArtifactContract` and calls
    :meth:`AtomicProfilePointerService.promote`, which re-verifies policy, gate
    proof, on-disk artifact hashes and evaluation artifacts before any swap.
    """

    if not isinstance(service, AtomicProfilePointerService):
        raise TypeError(
            "promotion must delegate exclusively to M5·3 AtomicProfilePointerService"
        )
    artifact_root = artifact.root
    evaluation_hashes = tuple(
        contract.content_sha256 for contract, _root in evaluation_artifacts
    )
    contract = artifact.to_artifact_contract(
        created_at_ms=created_at_ms,
        evidence_class=evidence_class,
        evaluation_hashes=evaluation_hashes,
        metadata=metadata,
    )
    return service.promote(
        profile_name=profile_name,
        expected_old_pointer=expected_old_pointer,
        artifact=contract,
        artifact_root=artifact_root,
        policy=policy,
        gate_proof=gate_proof,
        evaluation_artifacts=evaluation_artifacts,
        policy_path=policy_path,
        failure_injector=failure_injector,
    )


__all__ = [
    "BaseIntegrityReport",
    "CheckpointArtifact",
    "DiscardReport",
    "MeasuredWeightOperation",
    "WeightCheckpointManager",
    "WeightOperationPlan",
    "promote_weight_artifact",
]
