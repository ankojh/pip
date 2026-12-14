"""Bounded Tier C mutation adapter for real M7·2 / M8 weight artifacts.

Tier C consumes genuine ``WeightArtifactManifest`` / ``CheckpointArtifact``
directories produced by M7·2 weight surgery/merging and M8 SFT/DPO/GRPO
training. It verifies exact artifact SHA-256 digests, immutable base-weight
lineage, complete (non-partial) checkpoint files on disk and explicit
candidate/generation/time/compute caps before exposing a
:class:`CandidateMutation`.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_workbenches.rsi import (
    CandidateMutation,
    CandidatePins,
    DiffChange,
    LineageDAG,
    MutationRequest,
    MutationTier,
    SafetyLockAuditor,
    TierBoundaryError,
    canonical_sha256,
    diff_sha256,
)
from pip_workbenches.rsi_extensions.errors import (
    ArtifactDigestMismatchError,
    IncompatibleParentLineageError,
    PartialCheckpointError,
    TierBudgetExceededError,
    TierCValidationError,
)
from pip_workbenches.session.artifacts import ArtifactKind
from pip_workbenches.weights.checkpoint_manager import CheckpointArtifact
from pip_workbenches.weights.manifest import (
    WEIGHT_ARTIFACT_MANIFEST_FILENAME,
    WeightArtifactManifest,
    WeightOperation,
    load_weight_manifest,
)

_TIER_C_HEX: Final = 64
_INCOMPLETE_NAME_MARKERS: Final = (
    ".staging",
    ".partial",
    ".incomplete",
    ".tmp",
)
_TIER_C_MERGE_OPERATIONS: Final[tuple[WeightOperation, ...]] = (
    WeightOperation.LINEAR_MERGE,
    WeightOperation.SLERP_MERGE,
    WeightOperation.TIES_MERGE,
    WeightOperation.DARE_MERGE,
    WeightOperation.TASK_VECTOR_ADD,
    WeightOperation.TASK_VECTOR_SUBTRACT,
)
_TIER_C_TRAINED_OPERATIONS: Final[tuple[WeightOperation, ...]] = (
    WeightOperation.LORA_BAKE,
    WeightOperation.CUSTOM_EDIT,
)
_TIER_C_SURFACE_BY_KIND: Final[dict[ArtifactKind, str]] = {
    ArtifactKind.WEIGHTS: "cloned_checkpoints",
    ArtifactKind.LORA_ADAPTER: "lora_adapters",
    ArtifactKind.MERGED_CHECKPOINT: "merged_checkpoints",
}


class TierCBounds(StrictModel):
    """Hard candidate/generation/time/compute/artifact bounds for Tier C."""

    max_candidates: int = Field(default=4, ge=1, le=10_000)
    max_generations: int = Field(default=2, ge=1, le=10_000)
    max_wall_clock_ms: int = Field(default=600_000, ge=1, le=86_400_000)
    max_compute_units: int = Field(default=5_000_000, ge=1, le=10**13)
    max_artifact_bytes: int = Field(default=256 * 1024 * 1024, ge=1, le=10**12)
    max_measured_peak_bytes: int = Field(
        default=4 * 1024 * 1024 * 1024, ge=1, le=10**13
    )
    allowed_artifact_kinds: tuple[ArtifactKind, ...] = Field(
        default_factory=lambda: (
            ArtifactKind.WEIGHTS,
            ArtifactKind.LORA_ADAPTER,
            ArtifactKind.MERGED_CHECKPOINT,
        ),
        min_length=1,
        max_length=8,
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_kinds(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        raw = result.get("allowed_artifact_kinds")
        if isinstance(raw, (list, tuple)):
            result["allowed_artifact_kinds"] = tuple(
                item if isinstance(item, ArtifactKind) else ArtifactKind(str(item))
                for item in raw
            )
        return result

    @model_validator(mode="after")
    def _bounds_valid(self) -> TierCBounds:
        if len(set(self.allowed_artifact_kinds)) != len(self.allowed_artifact_kinds):
            raise ValueError("allowed_artifact_kinds must be unique")
        return self


def artifact_config_sha256(manifest: WeightArtifactManifest) -> str:
    """Canonical config digest over architecture, operation, scaling and tokenizer."""

    return canonical_sha256(
        {
            "artifact_kind": manifest.artifact_kind.value,
            "operation": manifest.operation.value,
            "operation_parameters": manifest.operation_parameters,
            "seed": manifest.seed,
            "architecture": manifest.architecture.model_dump(mode="json"),
            "adapter_scaling": [
                record.model_dump(mode="json") for record in manifest.adapter_scaling
            ],
            "tokenizer_id": manifest.tokenizer_id,
            "chat_template_hash": manifest.chat_template_hash,
            "dtype": manifest.dtype.value,
            "base_lineage": manifest.base_lineage.model_dump(mode="json"),
        }
    )


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == _TIER_C_HEX
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _string_param(
    parameters: Mapping[str, JsonValue], keys: tuple[str, ...]
) -> str | None:
    for key in keys:
        value = parameters.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise TierCValidationError(
                f"Tier C parameter {key!r} must be a non-empty string"
            )
        return value
    return None


def _bool_param(
    parameters: Mapping[str, JsonValue], keys: tuple[str, ...]
) -> bool | None:
    for key in keys:
        value = parameters.get(key)
        if value is None:
            continue
        if not isinstance(value, bool):
            raise TierCValidationError(
                f"Tier C parameter {key!r} must be a boolean"
            )
        return value
    return None


def _complete_checkpoint_checks(root: Path) -> None:
    if not root.exists() or not root.is_dir():
        raise PartialCheckpointError(
            f"Tier C artifact root {str(root)!r} does not exist or is not a directory",
            artifact_root=str(root),
        )
    for name in (
        WEIGHT_ARTIFACT_MANIFEST_FILENAME,
        "manifest.json",
        "weights.npz",
    ):
        path = root / name
        if not path.is_file() or path.stat().st_size <= 0:
            raise PartialCheckpointError(
                f"Tier C checkpoint artifact is missing complete file {name!r}",
                artifact_root=str(root),
                missing_file=name,
            )
    for path in sorted(root.rglob("*")):
        lowered = path.name.lower()
        if any(marker in lowered for marker in _INCOMPLETE_NAME_MARKERS) or lowered in {
            "incomplete",
            ".incomplete",
            "partial",
            ".partial",
        }:
            raise PartialCheckpointError(
                f"Tier C checkpoint contains partial/staged marker {path.name!r}",
                artifact_root=str(root),
                marker=path.name,
            )
    try:
        manifest_json = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PartialCheckpointError(
            f"Tier C checkpoint manifest.json is unreadable or incomplete: {exc}",
            artifact_root=str(root),
        ) from exc
    if not isinstance(manifest_json, dict):
        raise PartialCheckpointError(
            "Tier C checkpoint manifest.json is not a JSON object"
        )
    extra = manifest_json.get("extra_metadata")
    if isinstance(extra, dict):
        complete = extra.get("complete")
        status = extra.get("status")
        if isinstance(complete, str) and complete.strip().lower() in {
            "false",
            "0",
            "no",
        }:
            raise PartialCheckpointError(
                "Tier C checkpoint extra_metadata marks complete=false"
            )
        if isinstance(status, str) and status.strip().lower() in {
            "partial",
            "incomplete",
            "staging",
        }:
            raise PartialCheckpointError(
                f"Tier C checkpoint extra_metadata marks status={status!r}"
            )


def _directory_bytes(root: Path) -> int:
    total = 0
    for path in sorted(root.rglob("*")):
        if path.is_file():
            total += path.stat().st_size
    return total


class TierCMutationAdapter:
    """Executable Tier C adapter consuming verified real weight artifacts."""

    tier: MutationTier = MutationTier.TIER_C

    def __init__(
        self,
        *,
        bounds: TierCBounds | None = None,
        auditor: SafetyLockAuditor | None = None,
        lineage: LineageDAG | None = None,
        parent_pins: Mapping[str, CandidatePins] | None = None,
        expected_code_hash: str | None = None,
        allowed_producers: tuple[str, ...] | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._bounds = bounds if bounds is not None else TierCBounds()
        self._auditor = auditor if auditor is not None else SafetyLockAuditor()
        self._lineage = lineage
        self._parent_pins = (
            dict(parent_pins) if parent_pins is not None else None
        )
        self._expected_code_hash = expected_code_hash
        self._allowed_producers = (
            frozenset(allowed_producers) if allowed_producers is not None else None
        )
        self._clock_ms: Callable[[], int] = (
            clock_ms
            if clock_ms is not None
            else (lambda: time.time_ns() // 1_000_000)
        )
        self._started_ms = int(self._clock_ms())
        self._lock = threading.RLock()
        self._candidates_proposed = 0
        self._generations_used = 0
        self._compute_units_used = 0.0
        self._artifact_bytes_used = 0

    @property
    def bounds(self) -> TierCBounds:
        return self._bounds

    @property
    def auditor(self) -> SafetyLockAuditor:
        return self._auditor

    @property
    def candidates_proposed(self) -> int:
        with self._lock:
            return self._candidates_proposed

    @property
    def generations_used(self) -> int:
        with self._lock:
            return self._generations_used

    @property
    def compute_units_used(self) -> float:
        with self._lock:
            return self._compute_units_used

    @property
    def elapsed_ms(self) -> int:
        return max(0, int(self._clock_ms()) - self._started_ms)

    def budget_report(self) -> dict[str, JsonValue]:
        """JSON-safe snapshot of consumed Tier C budgets vs caps."""

        with self._lock:
            return {
                "tier": self.tier.value,
                "candidates_proposed": self._candidates_proposed,
                "max_candidates": self._bounds.max_candidates,
                "generations_used": self._generations_used,
                "max_generations": self._bounds.max_generations,
                "elapsed_ms": self.elapsed_ms,
                "max_wall_clock_ms": self._bounds.max_wall_clock_ms,
                "compute_units_used": self._compute_units_used,
                "max_compute_units": self._bounds.max_compute_units,
                "artifact_bytes_used": self._artifact_bytes_used,
                "max_artifact_bytes": self._bounds.max_artifact_bytes,
                "max_measured_peak_bytes": self._bounds.max_measured_peak_bytes,
            }

    def propose(
        self,
        request: MutationRequest,
        *,
        base_state: Mapping[str, JsonValue],
        baseline_hashes: CandidatePins,
    ) -> CandidateMutation:
        """Verify a real artifact directory and emit a Tier C candidate."""

        if request.tier is not self.tier:
            raise TierBoundaryError(
                f"TierCMutationAdapter only accepts tier_c requests, got "
                f"{request.tier.value!r}",
                tier=request.tier.value,
            )
        self._auditor.assert_candidate_diff_clean(request.changes)
        self._auditor.assert_meta_config_diff_clean(request.meta_config_diff)
        self._auditor.assert_candidate_clean(request)
        if request.changes:
            raise TierCValidationError(
                "Tier C mutations are artifact-backed; request.changes must be empty",
                candidate_id=request.candidate_id,
            )
        self._auditor.assert_operation_clean(
            "propose_tier_c_mutation",
            target=request.surface,
            payload={"candidate_id": request.candidate_id},
        )
        parameters = request.parameters
        raw_root = _string_param(
            parameters, ("artifact_root", "artifact_path", "artifact_dir")
        )
        if raw_root is None:
            raise TierCValidationError(
                "Tier C request requires parameters.artifact_root pointing at a "
                "complete M7·2/M8 artifact directory",
                candidate_id=request.candidate_id,
            )
        artifact_root = Path(raw_root)
        _complete_checkpoint_checks(artifact_root)
        try:
            manifest = load_weight_manifest(artifact_root)
        except Exception as exc:
            raise TierCValidationError(
                f"Tier C artifact manifest failed validation: {exc}",
                artifact_root=str(artifact_root),
            ) from exc
        if manifest.artifact_kind not in self._bounds.allowed_artifact_kinds:
            raise TierCValidationError(
                f"Tier C artifact kind {manifest.artifact_kind.value!r} is not allowed",
                artifact_kind=manifest.artifact_kind.value,
            )
        if manifest.operation is WeightOperation.BASE_IMPORT:
            raise TierCValidationError(
                "a raw base checkpoint cannot be proposed as a Tier C candidate"
            )
        if (
            self._allowed_producers is not None
            and manifest.produced_by not in self._allowed_producers
        ):
            raise TierCValidationError(
                f"Tier C artifact producer {manifest.produced_by!r} is not allowed",
                produced_by=manifest.produced_by,
            )
        artifact_bytes = _directory_bytes(artifact_root)
        usage = manifest.resource_usage
        if (
            usage.within_plan is False
            or usage.within_stop_reserve is False
            or usage.disk_within_quota is False
        ):
            raise TierBudgetExceededError(
                "Tier C artifact resource usage violates its planned envelope",
                within_plan=usage.within_plan,
                within_stop_reserve=usage.within_stop_reserve,
                disk_within_quota=usage.disk_within_quota,
            )
        if (
            usage.measured_peak_bytes is not None
            and usage.measured_peak_bytes > self._bounds.max_measured_peak_bytes
        ):
            raise TierBudgetExceededError(
                "Tier C artifact exceeds max_measured_peak_bytes",
                measured_peak_bytes=usage.measured_peak_bytes,
                cap=self._bounds.max_measured_peak_bytes,
            )
        with self._lock:
            if artifact_bytes > self._bounds.max_artifact_bytes:
                raise TierBudgetExceededError(
                    "Tier C artifact exceeds max_artifact_bytes",
                    artifact_bytes=artifact_bytes,
                    cap=self._bounds.max_artifact_bytes,
                )
            self._artifact_bytes_used += artifact_bytes
        # Full on-disk verification: checkpoint manifest, weights file hash and
        # every tensor digest are checked again here.
        artifact = CheckpointArtifact(
            artifact_id=manifest.artifact_id,
            root=artifact_root,
            manifest=manifest,
            is_base=False,
        )
        try:
            artifact.verify_on_disk()
        except Exception as exc:
            message = str(exc).lower()
            if any(
                token in message
                for token in (
                    "missing",
                    "partial",
                    "incomplete",
                    "cannot read",
                    "no such file",
                    "truncated",
                )
            ):
                raise PartialCheckpointError(
                    f"Tier C checkpoint failed completeness verification: {exc}",
                    artifact_root=str(artifact_root),
                ) from exc
            raise ArtifactDigestMismatchError(
                f"Tier C checkpoint failed exact digest verification: {exc}",
                artifact_root=str(artifact_root),
            ) from exc

        # Exact artifact digest pin.
        expected_artifact_hash = _string_param(
            parameters,
            ("expected_artifact_hash", "expected_artifact_sha256", "artifact_hash"),
        )
        if expected_artifact_hash is None:
            raise TierCValidationError(
                "Tier C request requires parameters.expected_artifact_hash "
                "(exact WeightArtifactManifest artifact_hash)"
            )
        if not _is_sha256(expected_artifact_hash):
            raise TierCValidationError(
                "expected_artifact_hash must be a lowercase 64-hex SHA-256 digest"
            )
        if manifest.artifact_hash != expected_artifact_hash:
            raise ArtifactDigestMismatchError(
                "Tier C artifact_hash disagrees with expected_artifact_hash",
                expected=expected_artifact_hash,
                actual=manifest.artifact_hash,
            )
        expected_weights = _string_param(
            parameters,
            ("expected_weights_sha256", "weights_sha256"),
        )
        if expected_weights is not None:
            if not _is_sha256(expected_weights):
                raise TierCValidationError(
                    "expected_weights_sha256 must be a lowercase SHA-256 digest"
                )
            if manifest.weights_sha256 != expected_weights:
                raise ArtifactDigestMismatchError(
                    "Tier C weights_sha256 disagrees with expected_weights_sha256"
                )

        # Immutable base-weight lineage.
        base_weights = manifest.base_lineage.base_weights_sha256
        expected_base_weights = _string_param(
            parameters,
            ("expected_base_weights_sha256", "base_weights_sha256"),
        )
        if expected_base_weights is not None and not _is_sha256(
            expected_base_weights
        ):
            raise TierCValidationError(
                "expected_base_weights_sha256 must be a lowercase SHA-256 digest"
            )
        if expected_base_weights is not None and expected_base_weights != base_weights:
            raise ArtifactDigestMismatchError(
                "Tier C artifact base_weights_sha256 disagrees with expected pin"
            )
        if baseline_hashes.model_hash != base_weights:
            raise IncompatibleParentLineageError(
                "baseline model_hash must equal the artifact's immutable "
                "base_weights_sha256 for Tier C weight lineage",
                baseline_model_hash=baseline_hashes.model_hash,
                artifact_base_weights_sha256=base_weights,
            )
        expected_base_checkpoint_id = _string_param(
            parameters, ("expected_base_checkpoint_id", "base_checkpoint_id")
        )
        if (
            expected_base_checkpoint_id is not None
            and expected_base_checkpoint_id
            != manifest.base_lineage.base_checkpoint_id
        ):
            raise ArtifactDigestMismatchError(
                "Tier C base_checkpoint_id disagrees with artifact lineage"
            )
        expected_base_revision = _string_param(
            parameters,
            ("expected_base_checkpoint_revision", "base_checkpoint_revision"),
        )
        if (
            expected_base_revision is not None
            and expected_base_revision
            != manifest.base_lineage.base_checkpoint_revision
        ):
            raise ArtifactDigestMismatchError(
                "Tier C base_checkpoint_revision disagrees with artifact lineage"
            )

        # Exact code/config/dataset hash verification.
        code_hash = baseline_hashes.code_hash
        if not _is_sha256(code_hash):
            raise TierCValidationError("baseline code_hash must be SHA-256 hex")
        if (
            self._expected_code_hash is not None
            and self._expected_code_hash != code_hash
        ):
            raise ArtifactDigestMismatchError(
                "Tier C baseline code_hash disagrees with configured expected code hash"
            )
        requested_code = _string_param(parameters, ("expected_code_hash", "code_hash"))
        if requested_code is not None and requested_code != code_hash:
            raise ArtifactDigestMismatchError(
                "Tier C request code_hash disagrees with baseline code_hash"
            )
        manifest_code = manifest.operation_parameters.get("code_hash")
        if isinstance(manifest_code, str) and manifest_code != code_hash:
            raise ArtifactDigestMismatchError(
                "Tier C artifact code_hash disagrees with baseline code_hash"
            )
        config_hash = artifact_config_sha256(manifest)
        expected_config_hash = _string_param(
            parameters, ("expected_config_hash", "config_hash")
        )
        if expected_config_hash is not None and expected_config_hash != config_hash:
            raise ArtifactDigestMismatchError(
                "Tier C artifact config_hash disagrees with expected_config_hash",
                expected=expected_config_hash,
                actual=config_hash,
            )
        artifact_dataset = manifest.operation_parameters.get("dataset_sha256")
        if artifact_dataset is not None and not _is_sha256(artifact_dataset):
            raise TierCValidationError(
                "Tier C artifact dataset_sha256 must be a lowercase SHA-256 digest"
            )
        requested_dataset = _string_param(
            parameters, ("expected_dataset_hash", "dataset_hash")
        )
        if requested_dataset is not None and not _is_sha256(requested_dataset):
            raise TierCValidationError(
                "Tier C expected_dataset_hash must be a lowercase SHA-256 digest"
            )
        if artifact_dataset is not None:
            if (
                requested_dataset is not None
                and requested_dataset != artifact_dataset
            ):
                raise ArtifactDigestMismatchError(
                    "Tier C request dataset_hash disagrees with artifact dataset_sha256"
                )
            dataset_hash = str(artifact_dataset)
        else:
            if (
                requested_dataset is not None
                and requested_dataset != baseline_hashes.dataset_hash
            ):
                raise ArtifactDigestMismatchError(
                    "Tier C merge artifact has no dataset_sha256; requested dataset "
                    "hash must equal baseline dataset_hash"
                )
            dataset_hash = baseline_hashes.dataset_hash
        if not _is_sha256(dataset_hash):
            raise TierCValidationError("baseline dataset_hash must be SHA-256 hex")

        # Training method / merge artifact shape checks.
        requested_method = _string_param(
            parameters, ("training_method", "method")
        )
        manifest_method = manifest.operation_parameters.get("method")
        if (
            requested_method is not None
            and isinstance(manifest_method, str)
            and requested_method != manifest_method
        ):
            raise ArtifactDigestMismatchError(
                "Tier C requested method disagrees with artifact operation method",
                requested=requested_method,
                actual=manifest_method,
            )
        method_value = requested_method or (
            manifest_method if isinstance(manifest_method, str) else None
        )
        if method_value in {"sft", "dpo", "grpo"}:
            if manifest.operation not in _TIER_C_TRAINED_OPERATIONS:
                raise TierCValidationError(
                    f"Tier C file declared training method {method_value!r} but "
                    f"operation {manifest.operation.value!r} is not a baked training artifact"
                )
            if artifact_dataset is None:
                raise TierCValidationError(
                    "Tier C training artifact must pin operation_parameters.dataset_sha256"
                )
        elif method_value in {
            operation.value for operation in _TIER_C_MERGE_OPERATIONS
        } or method_value == "merge":
            if manifest.operation not in _TIER_C_MERGE_OPERATIONS:
                raise TierCValidationError(
                    f"Tier C file declared merge method {method_value!r} but "
                    f"operation is {manifest.operation.value!r}"
                )
        elif method_value is not None:
            generated_methods = {
                "linear": WeightOperation.LINEAR_MERGE,
                "slerp": WeightOperation.SLERP_MERGE,
                "ties": WeightOperation.TIES_MERGE,
                "dare": WeightOperation.DARE_MERGE,
                "task_vector_add": WeightOperation.TASK_VECTOR_ADD,
                "task_vector_subtract": WeightOperation.TASK_VECTOR_SUBTRACT,
            }
            if method_value in generated_methods:
                if manifest.operation is not generated_methods[method_value]:
                    raise TierCValidationError(
                        f"Tier C declared {method_value!r} disagrees with artifact "
                        f"operation {manifest.operation.value!r}"
                    )
            elif manifest.operation not in (
                WeightOperation.LORA_BAKE,
                WeightOperation.CUSTOM_EDIT,
            ):
                raise TierCValidationError(
                    f"Tier C unknown method {method_value!r} for operation "
                    f"{manifest.operation.value!r}"
                )

        parent_ids = self._validate_parents(
            request=request,
            manifest=manifest,
            baseline_hashes=baseline_hashes,
            base_weights=base_weights,
        )
        self._consume_budget(request)

        surface = _TIER_C_SURFACE_BY_KIND[manifest.artifact_kind]
        before_descriptor: dict[str, JsonValue] = {
            "weights_sha256": base_weights,
            "artifact_id": manifest.base_lineage.root_artifact_id,
        }
        after_descriptor: dict[str, JsonValue] = {
            "artifact_id": manifest.artifact_id,
            "artifact_hash": manifest.artifact_hash,
            "weights_sha256": manifest.weights_sha256,
            "artifact_kind": manifest.artifact_kind.value,
            "operation": manifest.operation.value,
        }
        changes = (
            DiffChange(
                path=(surface, manifest.artifact_id),
                op="replace",
                before=before_descriptor,
                after=after_descriptor,
            ),
        )
        mutated_state: dict[str, JsonValue] = {
            "artifact": {
                "artifact_id": manifest.artifact_id,
                "artifact_hash": manifest.artifact_hash,
                "artifact_kind": manifest.artifact_kind.value,
                "operation": manifest.operation.value,
                "weights_sha256": manifest.weights_sha256,
                "base_weights_sha256": base_weights,
                "base_checkpoint_id": manifest.base_lineage.base_checkpoint_id,
                "base_checkpoint_revision": manifest.base_lineage.base_checkpoint_revision,
                "root_artifact_id": manifest.base_lineage.root_artifact_id,
                "parent_chain_hashes": [
                    entry.artifact_hash
                    for entry in manifest.base_lineage.parent_chain
                ],
                "config_hash": config_hash,
                "dataset_hash": dataset_hash,
                "code_hash": code_hash,
                "model_hash": manifest.weights_sha256,
                "produced_by": manifest.produced_by,
            }
        }
        parameters_out: dict[str, JsonValue] = dict(parameters)
        parameters_out["verified_artifact_hash"] = manifest.artifact_hash
        parameters_out["verified_weights_sha256"] = manifest.weights_sha256
        candidate = CandidateMutation(
            candidate_id=request.candidate_id,
            parent_ids=parent_ids,
            tier=MutationTier.TIER_C,
            surface=surface,
            summary=request.summary,
            changes=changes,
            diff_hash=diff_sha256(changes),
            code_hash=code_hash,
            config_hash=config_hash,
            model_hash=manifest.weights_sha256,
            dataset_hash=dataset_hash,
            mutated_state=mutated_state,
            meta_config_diff=dict(request.meta_config_diff),
            parameters=parameters_out,
            claimed_metrics=dict(request.claimed_metrics),
            source_code=request.source_code,
            tokens_used=request.tokens_used,
        )
        self._auditor.assert_candidate_clean(candidate)
        self._auditor.assert_operation_clean(
            "tier_c_verified_weight_artifact",
            target=manifest.artifact_id,
            payload={
                "operation": manifest.operation.value,
                "artifact_kind": manifest.artifact_kind.value,
                "produced_by": manifest.produced_by,
            },
        )
        return candidate

    def apply(
        self,
        request: MutationRequest,
        *,
        base_state: Mapping[str, JsonValue],
        baseline_hashes: CandidatePins,
    ) -> CandidateMutation:
        """Alias for :meth:`propose`."""

        return self.propose(
            request, base_state=base_state, baseline_hashes=baseline_hashes
        )

    def _validate_parents(
        self,
        *,
        request: MutationRequest,
        manifest: WeightArtifactManifest,
        baseline_hashes: CandidatePins,
        base_weights: str,
    ) -> tuple[str, ...]:
        if not request.parent_ids:
            return ()
        if self._lineage is None and not self._parent_pins:
            raise IncompatibleParentLineageError(
                "Tier C parent lineage cannot be verified: supply a lineage DAG or "
                "parent pin oracle",
                parent_ids=list(request.parent_ids),
            )
        chain_hashes = {
            entry.artifact_hash for entry in manifest.base_lineage.parent_chain
        }
        chain_ids = {entry.artifact_id for entry in manifest.base_lineage.parent_chain}
        chain_weights = {
            entry.weights_sha256 for entry in manifest.base_lineage.parent_chain
        }
        sorted_parents = tuple(sorted(request.parent_ids))
        for parent_id in sorted_parents:
            node: Any = None
            if self._lineage is not None:
                if self._lineage.has_node(parent_id):
                    node = self._lineage.get_node(parent_id)
                else:
                    try:
                        node = self._lineage.latest_node(parent_id)
                    except Exception as exc:
                        raise IncompatibleParentLineageError(
                            f"Tier C parent {parent_id!r} is not in the lineage DAG",
                            parent_id=parent_id,
                        ) from exc
                if node.tier is MutationTier.TIER_C:
                    metadata = node.metadata if isinstance(node.metadata, dict) else {}
                    node_base = metadata.get("base_weights_sha256")
                    if node_base is not None and node_base != base_weights:
                        raise IncompatibleParentLineageError(
                            f"Tier C parent {parent_id!r} base weights lineage differs",
                            parent_id=parent_id,
                        )
                    node_artifact_hash = metadata.get("artifact_hash")
                    node_artifact_id = metadata.get("artifact_id")
                    node_weights = metadata.get("weights_sha256")
                    if isinstance(node_artifact_hash, str) and (
                        node_artifact_hash not in chain_hashes
                        and node_artifact_hash != manifest.artifact_hash
                    ):
                        raise IncompatibleParentLineageError(
                            f"Tier C parent {parent_id!r} artifact hash is not in the "
                            "artifact's immutable parent chain",
                            parent_id=parent_id,
                        )
                    if isinstance(node_artifact_id, str) and (
                        node_artifact_id not in chain_ids
                        and node_artifact_id != manifest.artifact_id
                    ):
                        raise IncompatibleParentLineageError(
                            f"Tier C parent {parent_id!r} artifact id is not in the "
                            "artifact's immutable parent chain",
                            parent_id=parent_id,
                        )
                    if isinstance(node_weights, str) and (
                        node_weights not in chain_weights
                        and node_weights != base_weights
                        and node_weights != manifest.weights_sha256
                    ):
                        raise IncompatibleParentLineageError(
                            f"Tier C parent {parent_id!r} weights are not in the "
                            "artifact's immutable parent chain",
                            parent_id=parent_id,
                        )
                    if (
                        isinstance(node_base, str)
                        and node_weights is None
                        and node_artifact_hash is None
                        and node_artifact_id is None
                        and node.model_hash not in chain_weights
                        and node.model_hash != base_weights
                    ):
                        raise IncompatibleParentLineageError(
                            f"Tier C parent {parent_id!r} weights are incompatible "
                            "with the artifact parent chain",
                            parent_id=parent_id,
                        )
                elif node.tier is MutationTier.TIER_A:
                    if not (
                        not node.parent_ids
                        and node.model_hash == base_weights
                        and node.code_hash == baseline_hashes.code_hash
                        and node.dataset_hash == baseline_hashes.dataset_hash
                    ):
                        raise IncompatibleParentLineageError(
                            f"Tier C parent {parent_id!r} is not a compatible "
                            "immutable baseline node",
                            parent_id=parent_id,
                        )
                elif node.tier is MutationTier.TIER_B:
                    raise IncompatibleParentLineageError(
                        f"Tier C cannot inherit from Tier B parent {parent_id!r}",
                        parent_id=parent_id,
                    )
            if self._parent_pins is not None:
                pins = self._parent_pins.get(parent_id)
                if pins is None and node is not None:
                    pins = self._parent_pins.get(node.node_id)
                if pins is None:
                    if self._lineage is None:
                        raise IncompatibleParentLineageError(
                            f"Tier C parent {parent_id!r} has no verified parent pins",
                            parent_id=parent_id,
                        )
                else:
                    if pins.code_hash != baseline_hashes.code_hash:
                        raise IncompatibleParentLineageError(
                            f"Tier C parent {parent_id!r} code hash is incompatible",
                            parent_id=parent_id,
                        )
                    if (
                        pins.model_hash not in chain_weights
                        and pins.model_hash != base_weights
                        and pins.model_hash != manifest.weights_sha256
                    ):
                        raise IncompatibleParentLineageError(
                            f"Tier C parent {parent_id!r} model hash is incompatible "
                            "with the immutable weight parent chain",
                            parent_id=parent_id,
                        )
        expected_parent_hashes = request.parameters.get(
            "expected_parent_artifact_hashes"
        )
        if expected_parent_hashes is not None:
            if not isinstance(expected_parent_hashes, (list, tuple)) or not all(
                isinstance(item, str) for item in expected_parent_hashes
            ):
                raise TierCValidationError(
                    "expected_parent_artifact_hashes must be a list of SHA-256 strings"
                )
            for digest in expected_parent_hashes:
                if not _is_sha256(digest):
                    raise TierCValidationError(
                        "expected_parent_artifact_hashes entries must be SHA-256 hex"
                    )
                if digest not in chain_hashes and digest != manifest.artifact_hash:
                    raise ArtifactDigestMismatchError(
                        f"expected parent artifact hash {digest[:12]}… is not in the "
                        "artifact parent chain"
                    )
        return sorted_parents

    def _consume_budget(self, request: MutationRequest) -> None:
        with self._lock:
            if self._candidates_proposed + 1 > self._bounds.max_candidates:
                raise TierBudgetExceededError(
                    "Tier C candidate cap reached",
                    used=self._candidates_proposed,
                    cap=self._bounds.max_candidates,
                )
            if self._generations_used + 1 > self._bounds.max_generations:
                raise TierBudgetExceededError(
                    "Tier C generation cap reached",
                    used=self._generations_used,
                    cap=self._bounds.max_generations,
                )
            raw_generation = request.parameters.get("generation")
            if raw_generation is not None:
                if (
                    isinstance(raw_generation, bool)
                    or not isinstance(raw_generation, int)
                    or raw_generation < 0
                ):
                    raise TierCValidationError(
                        "Tier C generation parameter must be a non-negative integer"
                    )
                if raw_generation > self._bounds.max_generations:
                    raise TierBudgetExceededError(
                        "Tier C declared generation exceeds max_generations",
                        generation=raw_generation,
                        cap=self._bounds.max_generations,
                    )
            if self.elapsed_ms > self._bounds.max_wall_clock_ms:
                raise TierBudgetExceededError(
                    "Tier C wall-clock cap reached",
                    elapsed_ms=self.elapsed_ms,
                    cap=self._bounds.max_wall_clock_ms,
                )
            raw_compute = request.parameters.get("compute_units", 0)
            if isinstance(raw_compute, bool) or not isinstance(raw_compute, (int, float)):
                raise TierCValidationError(
                    "Tier C compute_units parameter must be numeric"
                )
            compute_units = float(raw_compute)
            if compute_units < 0:
                raise TierCValidationError(
                    "Tier C compute_units parameter must be non-negative"
                )
            total = compute_units + float(request.tokens_used) + 1.0
            if self._compute_units_used + total > self._bounds.max_compute_units:
                raise TierBudgetExceededError(
                    "Tier C compute cap reached",
                    used=self._compute_units_used,
                    requested=total,
                    cap=self._bounds.max_compute_units,
                )
            self._candidates_proposed += 1
            self._generations_used += 1
            self._compute_units_used += total


__all__ = [
    "TierCBounds",
    "TierCMutationAdapter",
    "artifact_config_sha256",
]
