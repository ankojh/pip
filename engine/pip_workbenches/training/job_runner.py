"""Cancellable, resumable, budget-guarded Training Lab job runner (M8·1).

Every job is preflighted through M5·3 :class:`ResearchResourcePreflight` with a
training :class:`TrainingMode` (covering weights, optimizer states, gradients,
activations, KV cache, reference/rollout copies, temporaries, disk and OS/Stop
reserves). Execution is wrapped in M5·3 :func:`measure_peak_memory` and remains
inside the caller's explicit step, wall-clock, peak-memory and disk caps.
Cooperative pause/stop and terminal states write atomic checkpoints recording
trainable parameters, loss definition, sequence/mask axes, optimizer state, RNG
state, sampler cursor, code/config hash and resumability limits.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal, Protocol, cast, runtime_checkable

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_core.store import canonical_json
from pip_workbenches.session.identity import ResearchDtype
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
from pip_workbenches.training.contracts import TrainingMethodKind
from pip_workbenches.training.errors import (
    TrainingBudgetExceededError,
    TrainingCheckpointError,
    TrainingResumeError,
)
from pip_workbenches.training.telemetry import (
    TrainingTelemetryLog,
    TrainingTelemetryPoint,
)
from pip_workbenches.weights.manifest import tensor_sha256

TRAINING_CHECKPOINT_SCHEMA_VERSION: Final = "m8.1.training_checkpoint.v1"
TENSOR_STATE_FILENAME: Final = "state.npz"
_OPAQUE_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,199}$"
HEX_SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"


class TrainingJobStatus(StrEnum):
    """Terminal state of one runner invocation."""

    COMPLETED = "completed"
    PAUSED = "paused"
    STOPPED = "stopped"
    BUDGET_EXHAUSTED = "budget_exhausted"


class TrainingBudgets(StrictModel):
    """Hard user-visible caps enforced before and during a training job."""

    max_steps: int = Field(ge=1)
    max_wall_seconds: float = Field(gt=0.0)
    max_peak_memory_bytes: int = Field(ge=1)
    max_disk_bytes: int = Field(ge=1)


class TrainingJobSpec(StrictModel):
    """Declared workload shape used for preflight, guardrails and checkpoints."""

    schema_version: Literal["m8.1.training_job_spec.v1"] = (
        "m8.1.training_job_spec.v1"
    )
    job_id: str = Field(pattern=_OPAQUE_ID)
    method_id: str = Field(pattern=_OPAQUE_ID)
    kind: TrainingMethodKind
    dataset_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    code_config_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    base_weights_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    loss_definition: str = Field(min_length=1, max_length=300)
    sequence_axes: tuple[str, ...] = Field(min_length=1, max_length=16)
    mask_axes: tuple[str, ...] = Field(min_length=1, max_length=16)
    resumability_limits: tuple[str, ...] = Field(min_length=1, max_length=32)
    total_steps: int = Field(ge=1, le=1_000_000)
    model_parameters: int = Field(ge=1, le=10**13)
    layers: int = Field(ge=1, le=512)
    kv_heads: int = Field(ge=1, le=256)
    head_dim: int = Field(ge=8, le=1_024)
    hidden_size: int = Field(ge=8, le=65_536)
    vocab_size: int = Field(ge=1, le=2_000_000)
    context_len: int = Field(ge=1, le=4_000_000)
    dtype: ResearchDtype
    training_mode: TrainingMode
    trainable_parameter_count: int | None = Field(default=None, ge=0)
    lora_rank: int = Field(default=0, ge=0, le=512)
    lora_target_projections: int = Field(default=0, ge=0, le=256)
    lora_parameter_count: int | None = Field(default=None, ge=0)
    num_candidates: int = Field(default=1, ge=1, le=64)
    concurrency: int = Field(default=1, ge=1, le=32)
    dataset_disk_bytes: int = Field(default=0, ge=0)

    def build_resource_request(
        self, envelope: ResearchResourceEnvelope
    ) -> ResearchResourceRequest:
        """Build the exact M5·3 preflight request for this job."""

        return ResearchResourceRequest(
            envelope=envelope,
            model_parameters=self.model_parameters,
            layers=self.layers,
            kv_heads=self.kv_heads,
            head_dim=self.head_dim,
            hidden_size=self.hidden_size,
            vocab_size=self.vocab_size,
            context_len=self.context_len,
            num_images=0,
            num_candidates=self.num_candidates,
            concurrency=self.concurrency,
            dtype=self.dtype,
            training_mode=self.training_mode,
            trainable_parameter_count=self.trainable_parameter_count,
            lora_rank=self.lora_rank,
            lora_target_projections=self.lora_target_projections,
            lora_parameter_count=self.lora_parameter_count,
        )


class TrainingPreflightReport(StrictModel):
    """Upfront M5·3 resource plan plus caller-budget validation result."""

    job_id: str
    plan: ResearchResourcePlan
    budgets: TrainingBudgets
    dataset_disk_bytes: int = Field(ge=0)
    total_disk_required_bytes: int = Field(ge=0)
    peak_memory_within_budget: bool
    disk_within_budget: bool


class TrainingStepReport(StrictModel):
    """Metrics reported by one real training step."""

    loss: float
    grad_norm: float = Field(ge=0.0)
    kl_divergence: float = Field(default=0.0, ge=0.0)
    learning_rate: float = Field(ge=0.0)
    tokens: int = Field(default=0, ge=0)
    memory_bytes: int | None = Field(default=None, ge=0)


class TrainingControl:
    """Thread-safe cooperative pause/stop flags handed to the job runner."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pause_requested = False
        self._stop_requested = False

    def request_pause(self) -> None:
        """Ask the runner to checkpoint and pause after the current step."""

        with self._lock:
            self._pause_requested = True

    def request_stop(self) -> None:
        """Ask the runner to checkpoint and stop after the current step."""

        with self._lock:
            self._stop_requested = True

    def clear_pause(self) -> None:
        """Clear a pause request (resuming uses a fresh run call)."""

        with self._lock:
            self._pause_requested = False

    @property
    def pause_requested(self) -> bool:
        """Whether a pause was requested."""

        with self._lock:
            return self._pause_requested

    @property
    def stop_requested(self) -> bool:
        """Whether a stop/cancel was requested."""

        with self._lock:
            return self._stop_requested

    def poll_action(self) -> str | None:
        """Cooperative action to take at the next checkpoint boundary."""

        with self._lock:
            if self._stop_requested:
                return "stop"
            if self._pause_requested:
                return "pause"
            return None


@runtime_checkable
class TrainingJob(Protocol):
    """Checkpointable job interface driven by :class:`TrainingJobRunner`."""

    def checkpoint_metadata(self) -> Mapping[str, Any]: ...

    def capture_tensors(self) -> Mapping[str, npt.NDArray[Any]]: ...

    def restore_checkpoint(
        self,
        metadata: Mapping[str, Any],
        tensors: Mapping[str, npt.NDArray[Any]],
    ) -> None: ...

    def run_step(self, step: int, control: TrainingControl) -> TrainingStepReport: ...


class TensorRecord(StrictModel):
    """Content-hashed metadata for one checkpoint tensor."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_shape(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("shape"), list):
            result = dict(data)
            result["shape"] = tuple(result["shape"])
            return result
        return data

    name: str = Field(min_length=1, max_length=256)
    shape: tuple[int, ...] = Field(min_length=1, max_length=8)
    dtype: str = Field(min_length=1, max_length=32)
    sha256: str = Field(pattern=HEX_SHA256_PATTERN)


class TrainingCheckpoint(StrictModel):
    """Atomic, self-verifying training checkpoint record."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for field in (
            "sequence_axes",
            "mask_axes",
            "resumability_limits",
            "trainable_parameter_names",
            "trainable_parameters",
            "tensors",
        ):
            value = result.get(field)
            if isinstance(value, list):
                result[field] = tuple(value)
        return result

    schema_version: Literal["m8.1.training_checkpoint.v1"] = (
        TRAINING_CHECKPOINT_SCHEMA_VERSION
    )
    job_id: str = Field(pattern=_OPAQUE_ID)
    method_id: str = Field(pattern=_OPAQUE_ID)
    dataset_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    base_weights_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    code_config_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    step: int = Field(ge=0)
    loss_definition: str = Field(min_length=1, max_length=300)
    sequence_axes: tuple[str, ...] = Field(min_length=1, max_length=16)
    mask_axes: tuple[str, ...] = Field(min_length=1, max_length=16)
    optimizer_state: dict[str, JsonValue]
    rng_state: dict[str, JsonValue]
    sampler_cursor: dict[str, JsonValue]
    resumability_limits: tuple[str, ...] = Field(min_length=1, max_length=32)
    trainable_parameter_names: tuple[str, ...] = Field(min_length=1, max_length=4_096)
    trainable_parameters: tuple[TensorRecord, ...] = Field(min_length=1, max_length=4_096)
    tensors: tuple[TensorRecord, ...] = Field(min_length=1, max_length=8_192)
    job_state: dict[str, JsonValue] = Field(default_factory=dict)
    tensors_filename: str = TENSOR_STATE_FILENAME
    tensors_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    manifest_sha256: str = Field(pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="after")
    def _checkpoint_matches_digest_and_tensors(self) -> TrainingCheckpoint:
        expected = hashlib.sha256(
            canonical_json(
                self.model_dump(mode="json", exclude={"manifest_sha256"})
            )
        ).hexdigest()
        if self.manifest_sha256 != expected:
            raise ValueError("training checkpoint manifest_sha256 does not match body")
        tensor_names = {record.name for record in self.tensors}
        if len(tensor_names) != len(self.tensors):
            raise ValueError("checkpoint tensor names must be unique")
        missing = set(self.trainable_parameter_names) - tensor_names
        if missing:
            raise ValueError(
                f"trainable parameter names missing from captured tensors: {sorted(missing)}"
            )
        trainable_names = {record.name for record in self.trainable_parameters}
        if trainable_names != set(self.trainable_parameter_names):
            raise ValueError(
                "trainable_parameters records must exactly match trainable_parameter_names"
            )
        return self


@dataclass(frozen=True)
class TrainingCheckpointRef:
    """Handle to one verified on-disk training checkpoint."""

    root: Path
    checkpoint: TrainingCheckpoint

    @property
    def step(self) -> int:
        """Number of completed steps recorded in the checkpoint."""

        return self.checkpoint.step


@dataclass(frozen=True)
class TrainingJobOutcome:
    """Result of one runner invocation (completed, paused, stopped or capped)."""

    job_id: str
    method_id: str
    status: TrainingJobStatus
    steps_completed: int
    telemetry: tuple[TrainingTelemetryPoint, ...]
    checkpoint: TrainingCheckpointRef | None
    preflight: TrainingPreflightReport
    measured_peak_bytes: int
    hardware: str
    limitations: tuple[str, ...]
    wall_seconds: float
    budget_stage: str | None = None
    detail: str = ""


def _current_memory_bytes() -> int:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        rss = int(usage.ru_maxrss)
        if os.name != "nt" and rss < 10_000_000:
            return rss * 1024
        return rss
    except (ImportError, OSError, ValueError):
        return 0


def _dir_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    total = 0
    for path in root.rglob("*"):
        if path.is_file():
            total += path.stat().st_size
    return total


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def _metadata_mapping(value: Any, *, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TrainingCheckpointError(
            f"checkpoint metadata field {field_name!r} must be a mapping"
        )
    return {str(key): item for key, item in value.items()}


def _metadata_string_tuple(value: Any, *, field_name: str) -> tuple[str, ...]:
    if isinstance(value, tuple):
        items = value
    elif isinstance(value, list):
        items = tuple(value)
    else:
        raise TrainingCheckpointError(
            f"checkpoint metadata field {field_name!r} must be a list/tuple of strings"
        )
    if not all(isinstance(item, str) for item in items):
        raise TrainingCheckpointError(
            f"checkpoint metadata field {field_name!r} must contain only strings"
        )
    if not items:
        raise TrainingCheckpointError(
            f"checkpoint metadata field {field_name!r} must not be empty"
        )
    return tuple(str(item) for item in items)


class TrainingJobRunner:
    """Preflighted, budgeted, cancellable and resumable training job runner."""

    def __init__(
        self,
        root: Path | str,
        *,
        envelope: ResearchResourceEnvelope | None = None,
        wall_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._checkpoints_root = self._root / "checkpoints"
        self._checkpoints_root.mkdir(parents=True, exist_ok=True)
        self._envelope = (
            envelope if envelope is not None else default_research_envelope()
        )
        self._wall_clock = wall_clock
        self._lock = threading.RLock()

    @property
    def root(self) -> Path:
        """Private local storage root for training checkpoints."""

        return self._root

    @property
    def checkpoints_root(self) -> Path:
        """Directory holding checkpoint directories."""

        return self._checkpoints_root

    @property
    def envelope(self) -> ResearchResourceEnvelope:
        """Declared M5·3 resource envelope."""

        return self._envelope

    # -------------------------------------------------------------- preflight

    def prepare(
        self, spec: TrainingJobSpec, budgets: TrainingBudgets
    ) -> TrainingPreflightReport:
        """Validate budgets upfront against M5·3 preflight before allocation."""

        request = spec.build_resource_request(self._envelope)
        plan = ResearchResourcePreflight(request).preflight()
        if plan.committed_bytes > budgets.max_peak_memory_bytes:
            raise TrainingBudgetExceededError(
                f"preflight plan commits {plan.committed_bytes} peak bytes but "
                f"max_peak_memory_bytes is {budgets.max_peak_memory_bytes}",
                stage="max_peak_memory_bytes",
                required_bytes=plan.committed_bytes,
                available_bytes=budgets.max_peak_memory_bytes,
            )
        total_disk = plan.disk_footprint_bytes + spec.dataset_disk_bytes
        if total_disk > budgets.max_disk_bytes:
            raise TrainingBudgetExceededError(
                f"preflight disk footprint {total_disk} bytes exceeds "
                f"max_disk_bytes {budgets.max_disk_bytes}",
                stage="max_disk_bytes",
                required_bytes=total_disk,
                available_bytes=budgets.max_disk_bytes,
            )
        return TrainingPreflightReport(
            job_id=spec.job_id,
            plan=plan,
            budgets=budgets,
            dataset_disk_bytes=spec.dataset_disk_bytes,
            total_disk_required_bytes=total_disk,
            peak_memory_within_budget=True,
            disk_within_budget=True,
        )

    # ------------------------------------------------------------ checkpoints

    def _capture_checkpoint(
        self,
        *,
        spec: TrainingJobSpec,
        job: TrainingJob,
        completed_steps: int,
        budgets: TrainingBudgets,
    ) -> tuple[TrainingCheckpoint, dict[str, npt.NDArray[Any]]]:
        metadata = _metadata_mapping(
            job.checkpoint_metadata(), field_name="checkpoint_metadata"
        )
        loss_definition = metadata.get("loss_definition")
        if not isinstance(loss_definition, str) or not loss_definition:
            raise TrainingCheckpointError(
                "checkpoint metadata must include non-empty loss_definition"
            )
        sequence_axes = _metadata_string_tuple(
            metadata.get("sequence_axes"), field_name="sequence_axes"
        )
        mask_axes = _metadata_string_tuple(
            metadata.get("mask_axes"), field_name="mask_axes"
        )
        optimizer_state = _metadata_mapping(
            metadata.get("optimizer_state"), field_name="optimizer_state"
        )
        rng_state = _metadata_mapping(
            metadata.get("rng_state"), field_name="rng_state"
        )
        sampler_cursor = _metadata_mapping(
            metadata.get("sampler_cursor"), field_name="sampler_cursor"
        )
        resumability_limits = _metadata_string_tuple(
            metadata.get("resumability_limits"), field_name="resumability_limits"
        )
        trainable_names = _metadata_string_tuple(
            metadata.get("trainable_parameter_names"),
            field_name="trainable_parameter_names",
        )
        extra_metadata = {
            key: _json_safe(value)
            for key, value in metadata.items()
            if key
            not in {
                "loss_definition",
                "sequence_axes",
                "mask_axes",
                "optimizer_state",
                "rng_state",
                "sampler_cursor",
                "resumability_limits",
                "trainable_parameter_names",
            }
        }
        captured = {
            str(name): np.ascontiguousarray(np.asarray(value))
            for name, value in job.capture_tensors().items()
        }
        if not captured:
            raise TrainingCheckpointError(
                "job capture_tensors returned no tensors to checkpoint"
            )
        tensor_records = tuple(
            TensorRecord(
                name=name,
                shape=tuple(int(dim) for dim in captured[name].shape),
                dtype=str(captured[name].dtype),
                sha256=tensor_sha256(name, captured[name]),
            )
            for name in sorted(captured)
        )
        missing = set(trainable_names) - set(captured)
        if missing:
            raise TrainingCheckpointError(
                "trainable parameters missing from captured tensors: "
                f"{sorted(missing)}"
            )
        trainable_records = tuple(
            record for record in tensor_records if record.name in set(trainable_names)
        )
        with self._lock:
            staging = (
                self._checkpoints_root
                / f".staging-{spec.job_id}-{uuid.uuid4().hex[:8]}"
            )
            staging.mkdir(mode=0o700, parents=True)
            try:
                npz_path = staging / TENSOR_STATE_FILENAME
                np.savez(npz_path, **cast(dict[str, Any], captured))
                os.chmod(npz_path, 0o600)
                tensors_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
                body: dict[str, Any] = {
                    "schema_version": TRAINING_CHECKPOINT_SCHEMA_VERSION,
                    "job_id": spec.job_id,
                    "method_id": spec.method_id,
                    "dataset_sha256": spec.dataset_sha256,
                    "base_weights_sha256": spec.base_weights_sha256,
                    "code_config_hash": spec.code_config_hash,
                    "step": completed_steps,
                    "loss_definition": loss_definition,
                    "sequence_axes": sequence_axes,
                    "mask_axes": mask_axes,
                    "optimizer_state": _json_safe(optimizer_state),
                    "rng_state": _json_safe(rng_state),
                    "sampler_cursor": _json_safe(sampler_cursor),
                    "resumability_limits": resumability_limits,
                    "trainable_parameter_names": trainable_names,
                    "trainable_parameters": trainable_records,
                    "tensors": tensor_records,
                    "job_state": extra_metadata,
                    "tensors_filename": TENSOR_STATE_FILENAME,
                    "tensors_sha256": tensors_sha,
                }
                manifest_sha = hashlib.sha256(
                    canonical_json(
                        {
                            **body,
                            "trainable_parameters": [
                                record.model_dump(mode="json")
                                for record in trainable_records
                            ],
                            "tensors": [
                                record.model_dump(mode="json")
                                for record in tensor_records
                            ],
                        }
                    )
                ).hexdigest()
                body["trainable_parameters"] = trainable_records
                body["tensors"] = tensor_records
                checkpoint = TrainingCheckpoint(
                    **body, manifest_sha256=manifest_sha
                )
                manifest_path = staging / "checkpoint.json"
                manifest_path.write_text(
                    json.dumps(checkpoint.model_dump(mode="json"), sort_keys=True, indent=2)
                    + "\n",
                    encoding="utf-8",
                )
                os.chmod(manifest_path, 0o600)
                os.chmod(staging, 0o700)
                staged_bytes = _dir_bytes(staging)
                if staged_bytes > budgets.max_disk_bytes:
                    raise TrainingBudgetExceededError(
                        f"checkpoint staging uses {staged_bytes} bytes but "
                        f"max_disk_bytes is {budgets.max_disk_bytes}",
                        stage="max_disk_bytes",
                        required_bytes=staged_bytes,
                        available_bytes=budgets.max_disk_bytes,
                    )
                existing_bytes = _dir_bytes(self._checkpoints_root)
                if existing_bytes + staged_bytes > budgets.max_disk_bytes:
                    raise TrainingBudgetExceededError(
                        f"checkpoints would use {existing_bytes + staged_bytes} bytes "
                        f"but max_disk_bytes is {budgets.max_disk_bytes}",
                        stage="max_disk_bytes",
                        required_bytes=existing_bytes + staged_bytes,
                        available_bytes=budgets.max_disk_bytes,
                    )
                job_root = self._checkpoints_root / spec.job_id
                job_root.mkdir(parents=True, exist_ok=True)
                target = job_root / (
                    f"step-{completed_steps:06d}-{checkpoint.manifest_sha256[:12]}"
                )
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                staging.rename(target)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise
        return checkpoint, captured

    def save_checkpoint(
        self,
        *,
        spec: TrainingJobSpec,
        job: TrainingJob,
        completed_steps: int,
        budgets: TrainingBudgets,
    ) -> TrainingCheckpointRef:
        """Explicitly save one atomic checkpoint for ``job``."""

        checkpoint, _tensors = self._capture_checkpoint(
            spec=spec,
            job=job,
            completed_steps=completed_steps,
            budgets=budgets,
        )
        target = self._checkpoints_root / spec.job_id / (
            f"step-{completed_steps:06d}-{checkpoint.manifest_sha256[:12]}"
        )
        return TrainingCheckpointRef(root=target, checkpoint=checkpoint)

    def load_checkpoint(self, root: Path | str) -> TrainingCheckpointRef:
        """Load and verify a checkpoint directory, failing closed on tamper."""

        base = Path(root)
        manifest_path = base / "checkpoint.json"
        if not manifest_path.is_file():
            raise TrainingCheckpointError(
                f"checkpoint {str(base)!r} is missing checkpoint.json"
            )
        try:
            checkpoint = TrainingCheckpoint.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise TrainingCheckpointError(
                f"checkpoint manifest under {str(base)!r} is invalid: {exc}"
            ) from exc
        npz_path = base / checkpoint.tensors_filename
        if not npz_path.is_file():
            raise TrainingCheckpointError(
                f"checkpoint tensor file {checkpoint.tensors_filename!r} is missing"
            )
        raw = npz_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != checkpoint.tensors_sha256:
            raise TrainingCheckpointError("checkpoint tensor file SHA-256 mismatch")
        try:
            loaded = np.load(npz_path, allow_pickle=False)
            arrays = {
                key: np.asarray(loaded[key])
                for key in sorted(loaded.files)
            }
        except Exception as exc:
            raise TrainingCheckpointError(
                f"cannot load checkpoint tensors: {exc}"
            ) from exc
        expected_names = {record.name for record in checkpoint.tensors}
        if set(arrays) != expected_names:
            raise TrainingCheckpointError(
                "checkpoint tensor keys disagree with manifest tensor records"
            )
        for record in checkpoint.tensors:
            array = arrays[record.name]
            if tuple(int(dim) for dim in array.shape) != record.shape:
                raise TrainingCheckpointError(
                    f"checkpoint tensor {record.name!r} shape mismatch"
                )
            if str(array.dtype) != record.dtype:
                raise TrainingCheckpointError(
                    f"checkpoint tensor {record.name!r} dtype mismatch"
                )
            if tensor_sha256(record.name, array) != record.sha256:
                raise TrainingCheckpointError(
                    f"checkpoint tensor {record.name!r} digest mismatch"
                )
        return TrainingCheckpointRef(root=base, checkpoint=checkpoint)

    def load_checkpoint_tensors(
        self, ref: TrainingCheckpointRef
    ) -> dict[str, npt.NDArray[Any]]:
        """Load verified tensor arrays for a checkpoint reference."""

        loaded = np.load(ref.root / ref.checkpoint.tensors_filename, allow_pickle=False)
        return {
            key: np.asarray(loaded[key]) for key in sorted(loaded.files)
        }

    # ---------------------------------------------------------------- execute

    def run(
        self,
        spec: TrainingJobSpec,
        budgets: TrainingBudgets,
        job: TrainingJob,
        *,
        control: TrainingControl | None = None,
        resume_from: Path | str | None = None,
        checkpoint_every_steps: int = 0,
    ) -> TrainingJobOutcome:
        """Run a bounded job, measuring peak memory and honoring pause/stop."""

        if checkpoint_every_steps < 0:
            raise ValueError("checkpoint_every_steps must be non-negative")
        preflight = self.prepare(spec, budgets)
        telemetry = TrainingTelemetryLog()
        active_control = control if control is not None else TrainingControl()
        start_step = 0
        if resume_from is not None:
            ref = self.load_checkpoint(resume_from)
            ckpt = ref.checkpoint
            if ckpt.job_id != spec.job_id:
                raise TrainingResumeError(
                    f"checkpoint job_id {ckpt.job_id!r} != {spec.job_id!r}"
                )
            if ckpt.method_id != spec.method_id:
                raise TrainingResumeError("checkpoint method_id disagrees with job spec")
            if ckpt.dataset_sha256 != spec.dataset_sha256:
                raise TrainingResumeError(
                    "checkpoint dataset content hash disagrees with current dataset"
                )
            if ckpt.code_config_hash != spec.code_config_hash:
                raise TrainingResumeError(
                    "checkpoint code/config hash disagrees with current job"
                )
            if ckpt.base_weights_sha256 != spec.base_weights_sha256:
                raise TrainingResumeError(
                    "checkpoint base weights hash disagrees with current base"
                )
            if ckpt.loss_definition != spec.loss_definition:
                raise TrainingResumeError(
                    "checkpoint loss definition disagrees with current job"
                )
            if ckpt.step >= spec.total_steps:
                raise TrainingResumeError(
                    "checkpoint already reached or exceeded total_steps"
                )
            tensors = self.load_checkpoint_tensors(ref)
            job.restore_checkpoint(
                ckpt.model_dump(mode="json"),
                tensors,
            )
            start_step = ckpt.step
        start_clock = self._wall_clock()

        def _execute() -> tuple[
            TrainingJobStatus,
            int,
            TrainingCheckpointRef | None,
            str | None,
            str,
        ]:
            status = TrainingJobStatus.COMPLETED
            budget_stage: str | None = None
            detail = ""
            step_index = start_step
            checkpoint_ref: TrainingCheckpointRef | None = None
            while step_index < spec.total_steps:
                control_action = active_control.poll_action()
                if control_action == "stop":
                    status = TrainingJobStatus.STOPPED
                    detail = "cooperative stop requested"
                    break
                if control_action == "pause":
                    status = TrainingJobStatus.PAUSED
                    detail = "cooperative pause requested"
                    break
                if step_index >= budgets.max_steps:
                    status = TrainingJobStatus.BUDGET_EXHAUSTED
                    budget_stage = "max_steps"
                    detail = (
                        f"reached max_steps cap {budgets.max_steps} before "
                        f"total_steps {spec.total_steps}"
                    )
                    break
                elapsed_before = self._wall_clock() - start_clock
                if elapsed_before >= budgets.max_wall_seconds:
                    status = TrainingJobStatus.BUDGET_EXHAUSTED
                    budget_stage = "max_wall_seconds"
                    detail = (
                        f"elapsed {elapsed_before:.6f}s reached max_wall_seconds cap "
                        f"{budgets.max_wall_seconds}"
                    )
                    break
                step_start = self._wall_clock()
                report = job.run_step(step_index, active_control)
                step_end = self._wall_clock()
                step_elapsed = max(step_end - step_start, 0.0)
                tokens_per_sec = (
                    float(report.tokens) / step_elapsed
                    if report.tokens > 0 and step_elapsed > 0.0
                    else 0.0
                )
                completed = step_index + 1
                memory_bytes = (
                    report.memory_bytes
                    if report.memory_bytes is not None
                    else _current_memory_bytes()
                )
                telemetry.record(
                    TrainingTelemetryPoint(
                        step=completed,
                        loss=float(report.loss),
                        grad_norm=float(report.grad_norm),
                        kl_divergence=float(report.kl_divergence),
                        learning_rate=float(report.learning_rate),
                        memory_bytes=int(memory_bytes),
                        tokens_per_sec=float(tokens_per_sec),
                        tokens=int(report.tokens),
                        wall_seconds=float(max(0.0, self._wall_clock() - start_clock)),
                    )
                )
                step_index = completed
                if (
                    checkpoint_every_steps > 0
                    and step_index % checkpoint_every_steps == 0
                    and step_index < spec.total_steps
                ):
                    checkpoint_ref = self.save_checkpoint(
                        spec=spec,
                        job=job,
                        completed_steps=step_index,
                        budgets=budgets,
                    )
                post_action = active_control.poll_action()
                if post_action == "stop":
                    status = TrainingJobStatus.STOPPED
                    detail = "cooperative stop requested after step"
                    break
                if post_action == "pause":
                    status = TrainingJobStatus.PAUSED
                    detail = "cooperative pause requested after step"
                    break
                elapsed_after = self._wall_clock() - start_clock
                if elapsed_after > budgets.max_wall_seconds:
                    status = TrainingJobStatus.BUDGET_EXHAUSTED
                    budget_stage = "max_wall_seconds"
                    detail = (
                        f"elapsed {elapsed_after:.6f}s exceeded max_wall_seconds cap "
                        f"{budgets.max_wall_seconds}"
                    )
                    break
            checkpoint_ref = self.save_checkpoint(
                spec=spec,
                job=job,
                completed_steps=step_index,
                budgets=budgets,
            )
            if status is TrainingJobStatus.COMPLETED and not detail:
                detail = f"completed {step_index} step(s)"
            return status, step_index, checkpoint_ref, budget_stage, detail

        try:
            measurement: PeakMemoryMeasurement[
                tuple[
                    TrainingJobStatus,
                    int,
                    TrainingCheckpointRef | None,
                    str | None,
                    str,
                ]
            ] = measure_peak_memory(_execute, plan=preflight.plan)
        except ResearchPreflightError:
            raise
        assert_measured_peak(preflight.plan, measurement.actual_peak_bytes)
        if measurement.actual_peak_bytes > budgets.max_peak_memory_bytes:
            raise TrainingBudgetExceededError(
                f"measured peak {measurement.actual_peak_bytes} bytes exceeds "
                f"max_peak_memory_bytes {budgets.max_peak_memory_bytes}",
                stage="max_peak_memory_bytes",
                required_bytes=measurement.actual_peak_bytes,
                available_bytes=budgets.max_peak_memory_bytes,
            )
        status, completed_steps, checkpoint_ref, budget_stage, detail = (
            measurement.result
        )
        wall_seconds = max(0.0, self._wall_clock() - start_clock)
        return TrainingJobOutcome(
            job_id=spec.job_id,
            method_id=spec.method_id,
            status=status,
            steps_completed=completed_steps,
            telemetry=telemetry.points,
            checkpoint=checkpoint_ref,
            preflight=preflight,
            measured_peak_bytes=measurement.actual_peak_bytes,
            hardware=measurement.hardware,
            limitations=measurement.limitations,
            wall_seconds=wall_seconds,
            budget_stage=budget_stage,
            detail=detail,
        )


__all__ = [
    "TENSOR_STATE_FILENAME",
    "TRAINING_CHECKPOINT_SCHEMA_VERSION",
    "TensorRecord",
    "TrainingBudgets",
    "TrainingCheckpoint",
    "TrainingCheckpointRef",
    "TrainingControl",
    "TrainingJob",
    "TrainingJobOutcome",
    "TrainingJobRunner",
    "TrainingJobSpec",
    "TrainingJobStatus",
    "TrainingPreflightReport",
    "TrainingStepReport",
]
