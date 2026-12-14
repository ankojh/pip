"""Real bounded DPO trainer on cloned weights/LoRA over M8·1 job runner (M8·2).

The trainer performs genuine analytical reverse-mode gradient updates on:

* cloned full weights (``full_clone``) of an immutable M7·2 base artifact, or
* real LoRA A/B adapter matrices whose base weights remain byte-identical.

It always holds the frozen reference model fixed (or consumes a validated
reference log-prob cache bound to
``(reference_checkpoint_hash, tokenizer_id, dataset_sha256)``), runs through
M8·1 :class:`TrainingJobRunner` (hard step/wall/memory/disk caps, atomic
checkpoints with optimizer/RNG/sampler state, cooperative pause/cancel/resume,
real peak memory via :func:`measure_peak_memory`), and never auto-promotes:
it emits an M7·2 :class:`CheckpointArtifact` plus M5·3
:class:`ResearchArtifactContract`.  Held-out validation and promotion/rollback
delegate to M8·1 :class:`TrainingPromotionService` and M5·3
:class:`AtomicProfilePointerService`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_core.store import canonical_json
from pip_workbenches.session.artifacts import ArtifactKind, ResearchArtifactContract
from pip_workbenches.session.identity import EvidenceClass
from pip_workbenches.session.preflight import TrainingMode
from pip_workbenches.session.reference_backend import (
    AdapterSpec,
    LoRAAdapter,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    create_lora_adapter,
)
from pip_workbenches.training.contracts import (
    DPOBatch,
    DPOReferenceContract,
    TrainingMethodKind,
)
from pip_workbenches.training.datasets import PreferenceDataset, SFTDataset
from pip_workbenches.training.errors import (
    BaseWeightMutationError,
    TrainingError,
    TrainingResumeError,
)
from pip_workbenches.training.firewall import SplitFirewall
from pip_workbenches.training.job_runner import (
    TrainingBudgets,
    TrainingControl,
    TrainingJob,
    TrainingJobOutcome,
    TrainingJobRunner,
    TrainingJobSpec,
    TrainingJobStatus,
    TrainingStepReport,
)
from pip_workbenches.training.methods.dpo.constants import (
    DPO_BETA_IS_MEASURED_KL,
    DPO_BETA_NOTICE,
    DPO_KL_ABSENT_REASON,
    DPO_LOGPROB_AXES,
    DPO_LOGPROB_UNITS,
    DPO_LOSS_DEFINITION,
    DPO_MASK_AXES,
    DPO_METHOD_ID,
    DPO_OBJECTIVE_NAME,
    DPO_RESUMABILITY_LIMITS,
    DPO_SEQUENCE_AXES,
    KL_ESTIMATOR_NONE,
    DPOKLReport,
    DPOReferenceError,
)
from pip_workbenches.training.methods.dpo.objective import (
    DPOObjectiveResult,
    compute_dpo_gradient,
    compute_dpo_kl_estimate,
    compute_reference_logprob_cache,
)
from pip_workbenches.training.methods.dpo.pairs import (
    CollatedDPOBatch,
    ReferenceLogProbCache,
    TokenizedPreferencePair,
    build_dpo_batch,
    collate_dpo_batch,
    require_preference_dataset,
    tokenize_preference_dataset,
    validate_reference_contract,
)
from pip_workbenches.training.methods.dpo.pairs import (
    build_reference_contract as make_reference_contract,
)
from pip_workbenches.training.promotion import (
    HeldOutValidationOutcome,
    run_held_out_validation,
)
from pip_workbenches.training.sft import QuantizedBackwardGate
from pip_workbenches.training.telemetry import TrainingTelemetryPoint
from pip_workbenches.weights.checkpoint_manager import (
    CheckpointArtifact,
    WeightCheckpointManager,
)
from pip_workbenches.weights.manifest import (
    AdapterScalingRecord,
    ResourceUsage,
    WeightOperation,
)

_OPAQUE_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,199}$"


class DPOMode(StrEnum):
    """DPO update target mode."""

    LORA = "lora"
    FULL_CLONE = "full_clone"
    QLORA = "qlora"


class DPOConfig(StrictModel):
    """Declared DPO optimizer, masking, LoRA and KL reporting configuration."""

    beta: float = Field(default=0.1, gt=0.0, le=100.0)
    learning_rate: float = Field(default=0.1, ge=0.0, le=10.0)
    weight_decay: float = Field(default=0.0, ge=0.0, le=10.0)
    optimizer: Literal["adamw", "sgd"] = "adamw"
    beta1: float = Field(default=0.9, ge=0.0, lt=1.0)
    beta2: float = Field(default=0.999, ge=0.0, lt=1.0)
    eps: float = Field(default=1e-8, gt=0.0, le=1e-1)
    momentum: float = Field(default=0.0, ge=0.0, lt=1.0)
    grad_clip_norm: float | None = Field(default=None, gt=0.0)
    mode: DPOMode = DPOMode.LORA
    lora_rank: int = Field(default=2, ge=1, le=256)
    lora_alpha: float = Field(default=4.0, gt=0.0, le=1_024.0)
    lora_target_modules: tuple[str, ...] = (
        "attn.w_q",
        "attn.w_k",
        "attn.w_v",
        "attn.w_o",
        "mlp.fc1",
        "mlp.fc2",
    )
    lora_seed: int = Field(default=0, ge=0)
    b_init_scale: float = Field(default=0.0, ge=0.0, le=10.0)
    batch_size: int = Field(default=1, ge=1, le=4_096)
    seed: int = Field(default=0, ge=0)
    lr_schedule: Literal["constant"] = "constant"
    loss_definition: Literal["dpo_sigmoid_pairwise_logratio"] = DPO_LOSS_DEFINITION
    kl_estimator: Literal[
        "none", "schulman_k1_nats", "schulman_k3_nats"
    ] = KL_ESTIMATOR_NONE

    @model_validator(mode="after")
    def _valid_target_modules(self) -> DPOConfig:
        if not self.lora_target_modules:
            raise ValueError("lora_target_modules must not be empty")
        if len(set(self.lora_target_modules)) != len(self.lora_target_modules):
            raise ValueError("lora_target_modules must not contain duplicates")
        return self

    @property
    def beta_is_measured_kl(self) -> bool:
        """beta is a preference temperature, never a measured KL value."""

        return DPO_BETA_IS_MEASURED_KL

    def config_hash(
        self,
        *,
        architecture: ReferenceTransformerConfig,
        base_weights_sha256: str,
        dataset_sha256: str,
        reference_contract_sha256: str,
    ) -> str:
        """Canonical code/config hash pinned in checkpoints and job specs."""

        payload = {
            "dpo_config": self.model_dump(mode="json"),
            "architecture": architecture.model_dump(mode="json"),
            "base_weights_sha256": base_weights_sha256,
            "dataset_sha256": dataset_sha256,
            "reference_contract_sha256": reference_contract_sha256,
            "objective": DPO_OBJECTIVE_NAME,
            "loss_definition": DPO_LOSS_DEFINITION,
            "sequence_axes": list(DPO_SEQUENCE_AXES),
            "mask_axes": list(DPO_MASK_AXES),
            "logprob_axes": list(DPO_LOGPROB_AXES),
            "logprob_units": DPO_LOGPROB_UNITS,
        }
        return hashlib.sha256(canonical_json(payload)).hexdigest()


def _json_safe_rng(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe_rng(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_rng(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class _DPOTrainingJob(TrainingJob):
    """Checkpointable real DPO job with frozen reference log-probabilities."""

    def __init__(
        self,
        *,
        base_artifact: CheckpointArtifact,
        config: ReferenceTransformerConfig,
        dpo_config: DPOConfig,
        batch: CollatedDPOBatch,
        reference_contract: DPOReferenceContract,
        reference_logprobs: Mapping[str, tuple[float, float]],
        reference_cache_sha256: str,
        job_id: str,
        method_id: str,
        dataset_sha256: str,
    ) -> None:
        self._base_artifact = base_artifact
        self._config = config
        self._dpo_config = dpo_config
        self._batch = batch
        self._reference_contract = reference_contract
        self._reference_logprobs = dict(reference_logprobs)
        self._reference_cache_sha256 = reference_cache_sha256
        self._job_id = job_id
        self._method_id = method_id
        self._dataset_sha256 = dataset_sha256
        self._base_sha = base_artifact.weights_sha256
        self._backend = base_artifact.load_backend()
        self._mode = dpo_config.mode
        self._reference_backend: ReferenceTransformer | None = None
        if self._mode is DPOMode.QLORA:
            QuantizedBackwardGate().require_supported()
        if dpo_config.kl_estimator != KL_ESTIMATOR_NONE:
            reference_backend = base_artifact.load_backend()
            if reference_backend.active_adapter_ids:
                raise DPOReferenceError("frozen reference backend must have no adapters")
            if reference_backend.base_weights_sha256 != self._base_sha:
                raise DPOReferenceError("frozen reference backend hash mismatch")
            self._reference_backend = reference_backend
        self._adapter_id = f"dpo-lora-{job_id}"[:120]
        self._adapter_spec: AdapterSpec | None = None
        self._params: dict[str, npt.NDArray[np.float64]] = {}
        self._opt_m: dict[str, npt.NDArray[np.float64]] = {}
        self._opt_v: dict[str, npt.NDArray[np.float64]] = {}
        self._opt_step = 0
        self._rng = np.random.default_rng([dpo_config.seed, 1])
        self._epoch = 0
        self._cursor = 0
        self._order = self._new_order()
        self._dtype = config.np_dtype
        if self._mode is DPOMode.LORA:
            spec = AdapterSpec(
                adapter_id=self._adapter_id,
                rank=dpo_config.lora_rank,
                alpha=dpo_config.lora_alpha,
                target_modules=dpo_config.lora_target_modules,
                seed=dpo_config.lora_seed,
                b_init_scale=dpo_config.b_init_scale,
                dtype=config.dtype,
            )
            self._adapter_spec = spec
            adapter = create_lora_adapter(spec, config)
            self._backend.attach_adapter(
                spec,
                a={key: np.array(value, copy=True) for key, value in adapter.a.items()},
                b={key: np.array(value, copy=True) for key, value in adapter.b.items()},
                activate=True,
            )
            for key in sorted(adapter.a):
                self._params[f"{key}.A"] = np.asarray(adapter.a[key], dtype=np.float64)
                self._params[f"{key}.B"] = np.asarray(adapter.b[key], dtype=np.float64)
        else:
            base_params = self._backend.parameters
            for key in sorted(base_params):
                self._params[key] = np.asarray(base_params[key], dtype=np.float64).copy()
        self._init_optimizer_state()
        self._kl_reports: list[DPOKLReport] = []
        self._accuracy_history: list[float] = []
        self._last_objective: DPOObjectiveResult | None = None

    def _new_order(self) -> list[int]:
        count = self._batch.batch_size
        return [int(value) for value in self._rng.permutation(count)]

    def _init_optimizer_state(self) -> None:
        self._opt_m = {key: np.zeros_like(value) for key, value in self._params.items()}
        self._opt_v = {key: np.zeros_like(value) for key, value in self._params.items()}

    @property
    def backend(self) -> ReferenceTransformer:
        """Working backend used for real forward/backward updates."""

        return self._backend

    @property
    def base_weights_sha256(self) -> str:
        """Pinned hash of the immutable base artifact."""

        return self._base_sha

    @property
    def adapter_id(self) -> str:
        """LoRA adapter id when running in LoRA mode."""

        return self._adapter_id

    @property
    def trainable_parameter_names(self) -> tuple[str, ...]:
        """Sorted parameter names updated by the optimizer."""

        return tuple(sorted(self._params))

    @property
    def trainable_parameter_count(self) -> int:
        """Number of scalar trainable parameters."""

        return sum(int(value.size) for value in self._params.values())

    @property
    def last_objective(self) -> DPOObjectiveResult | None:
        """Most recent exact objective result for diagnostics."""

        return self._last_objective

    @property
    def kl_reports(self) -> tuple[DPOKLReport, ...]:
        """Per-step honest KL reports (measured or explicit absent reason)."""

        return tuple(self._kl_reports)

    @property
    def accuracy_history(self) -> tuple[float, ...]:
        """Per-step preference margin accuracy."""

        return tuple(self._accuracy_history)

    @property
    def reference_weights_unchanged(self) -> bool:
        """Whether the frozen reference backend still matches its pinned hash."""

        if self._reference_backend is None:
            return True
        return (
            self._reference_backend.base_weights_sha256
            == self._reference_contract.base_weights_sha256
            and not self._reference_backend.active_adapter_ids
        )

    def _assert_immutability(self) -> None:
        if (
            self._mode is DPOMode.LORA
            and self._backend.base_weights_sha256 != self._base_sha
        ):
            raise BaseWeightMutationError(
                "DPO LoRA update mutated base weights on the working backend"
            )
        if not self.reference_weights_unchanged:
            raise BaseWeightMutationError(
                "frozen DPO reference weights changed during optimization"
            )

    def _write_back(self) -> None:
        if self._mode is DPOMode.LORA:
            assert self._adapter_spec is not None
            module_keys = sorted({key.rsplit(".", 1)[0] for key in self._params})
            self._backend.detach_adapter(self._adapter_id)
            self._backend.attach_adapter(
                self._adapter_spec,
                a={
                    module_key: np.asarray(
                        self._params[f"{module_key}.A"], dtype=self._dtype
                    )
                    for module_key in module_keys
                },
                b={
                    module_key: np.asarray(
                        self._params[f"{module_key}.B"], dtype=self._dtype
                    )
                    for module_key in module_keys
                },
                activate=True,
            )
        else:
            self._backend.apply_weight_overrides(
                {
                    key: np.asarray(value, dtype=self._dtype)
                    for key, value in self._params.items()
                }
            )
        self._assert_immutability()

    def _select_indices(self) -> list[int]:
        if self._cursor >= len(self._order):
            self._epoch += 1
            self._cursor = 0
            self._order = self._new_order()
        batch_size = min(self._dpo_config.batch_size, self._batch.batch_size)
        indices: list[int] = []
        for _ in range(batch_size):
            if self._cursor >= len(self._order):
                self._epoch += 1
                self._cursor = 0
                self._order = self._new_order()
            indices.append(self._order[self._cursor])
            self._cursor += 1
        return indices

    def _slice_batch(self, indices: Sequence[int]) -> CollatedDPOBatch:
        index_array = np.asarray(list(indices), dtype=np.int64)
        return CollatedDPOBatch(
            batch_id=f"{self._batch.batch_id}-{len(indices)}",
            pair_ids=tuple(self._batch.pair_ids[int(index)] for index in indices),
            chosen_input_ids=np.ascontiguousarray(
                self._batch.chosen_input_ids[index_array]
            ),
            chosen_target_ids=np.ascontiguousarray(
                self._batch.chosen_target_ids[index_array]
            ),
            chosen_loss_mask=np.ascontiguousarray(
                self._batch.chosen_loss_mask[index_array]
            ),
            rejected_input_ids=np.ascontiguousarray(
                self._batch.rejected_input_ids[index_array]
            ),
            rejected_target_ids=np.ascontiguousarray(
                self._batch.rejected_target_ids[index_array]
            ),
            rejected_loss_mask=np.ascontiguousarray(
                self._batch.rejected_loss_mask[index_array]
            ),
            chosen_lengths=tuple(self._batch.chosen_lengths[int(index)] for index in indices),
            rejected_lengths=tuple(
                self._batch.rejected_lengths[int(index)] for index in indices
            ),
            chosen_active_tokens=int(
                np.sum(self._batch.chosen_loss_mask[index_array])
            ),
            rejected_active_tokens=int(
                np.sum(self._batch.rejected_loss_mask[index_array])
            ),
        )

    def _reference_vectors(
        self, batch: CollatedDPOBatch
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        chosen: list[float] = []
        rejected: list[float] = []
        for pair_id in batch.pair_ids:
            if pair_id not in self._reference_logprobs:
                raise DPOReferenceError(
                    f"frozen reference log-prob cache is missing pair {pair_id!r}"
                )
            chosen_lp, rejected_lp = self._reference_logprobs[pair_id]
            chosen.append(float(chosen_lp))
            rejected.append(float(rejected_lp))
        return (
            np.asarray(chosen, dtype=np.float64),
            np.asarray(rejected, dtype=np.float64),
        )

    def run_step(self, step: int, control: TrainingControl) -> TrainingStepReport:
        del step
        indices = self._select_indices()
        batch = self._slice_batch(indices)
        reference_chosen, reference_rejected = self._reference_vectors(batch)
        objective, gradient = compute_dpo_gradient(
            self._backend,
            batch,
            reference_chosen,
            reference_rejected,
            beta=self._dpo_config.beta,
        )
        if self._mode is DPOMode.LORA:
            raw_grads = gradient.lora_gradients.get(self._adapter_id)
            if raw_grads is None:
                raise TrainingError(
                    "M5·3 gradient result omitted attached DPO LoRA adapter gradients"
                )
            grads = {
                key: np.asarray(value, dtype=np.float64)
                for key, value in raw_grads.items()
            }
        else:
            grads = {
                key: np.asarray(value, dtype=np.float64)
                for key, value in gradient.parameter_gradients.items()
            }
        for name in self._params:
            if name not in grads:
                raise TrainingError(
                    f"gradient result missing trainable parameter {name!r}"
                )
            if grads[name].shape != self._params[name].shape:
                raise TrainingError(
                    f"gradient shape mismatch for trainable parameter {name!r}"
                )
        grad_norm = math.sqrt(
            sum(float(np.sum(grads[name] ** 2)) for name in self._params)
        )
        if not math.isfinite(grad_norm):
            raise TrainingError("DPO gradient norm is non-finite")
        clip = self._dpo_config.grad_clip_norm
        if clip is not None and grad_norm > clip and grad_norm > 0.0:
            scale = clip / grad_norm
            grads = {name: value * scale for name, value in grads.items()}
        self._apply_update(grads)
        self._write_back()
        self._last_objective = objective
        self._accuracy_history.append(objective.accuracy)
        if self._dpo_config.kl_estimator == KL_ESTIMATOR_NONE:
            kl_report = DPOKLReport.absent(DPO_KL_ABSENT_REASON)
            step_kl = 0.0
        else:
            assert self._reference_backend is not None
            kl_report = compute_dpo_kl_estimate(
                self._backend,
                self._reference_backend,
                batch,
                estimator=self._dpo_config.kl_estimator,
            )
            measured_value = (
                float(kl_report.value_nats)
                if kl_report.value_nats is not None
                else 0.0
            )
            # TrainingStepReport/telemetry only accept non-negative values; the
            # authoritative DPOKLReport keeps the exact signed k1 estimate.
            step_kl = measured_value if measured_value >= 0.0 else 0.0
        self._kl_reports.append(kl_report)
        return TrainingStepReport(
            loss=float(objective.mean_loss),
            grad_norm=float(grad_norm),
            kl_divergence=float(step_kl),
            learning_rate=float(self._dpo_config.learning_rate),
            tokens=batch.active_token_count,
        )

    def _apply_update(self, grads: Mapping[str, npt.NDArray[np.float64]]) -> None:
        cfg = self._dpo_config
        lr = float(cfg.learning_rate)
        if cfg.optimizer == "adamw":
            self._opt_step += 1
            bias1 = 1.0 - cfg.beta1**self._opt_step
            bias2 = 1.0 - cfg.beta2**self._opt_step
            for name in self._params:
                grad = grads[name]
                m = cfg.beta1 * self._opt_m[name] + (1.0 - cfg.beta1) * grad
                v = cfg.beta2 * self._opt_v[name] + (1.0 - cfg.beta2) * (grad * grad)
                self._opt_m[name] = m
                self._opt_v[name] = v
                m_hat = m / bias1
                v_hat = v / bias2
                param = self._params[name]
                decay = cfg.weight_decay * param
                self._params[name] = param - lr * (
                    m_hat / (np.sqrt(v_hat) + cfg.eps) + decay
                )
        else:
            self._opt_step += 1
            for name in self._params:
                grad = grads[name]
                if cfg.momentum > 0.0:
                    buf = cfg.momentum * self._opt_m[name] + grad
                    self._opt_m[name] = buf
                    update = buf
                else:
                    update = grad
                param = self._params[name]
                self._params[name] = param - lr * (
                    update + cfg.weight_decay * param
                )

    # ------------------------------------------------------------ checkpoint

    def checkpoint_metadata(self) -> Mapping[str, Any]:
        return {
            "loss_definition": DPO_LOSS_DEFINITION,
            "sequence_axes": list(DPO_SEQUENCE_AXES),
            "mask_axes": list(DPO_MASK_AXES),
            "optimizer_state": {
                "name": self._dpo_config.optimizer,
                "learning_rate": float(self._dpo_config.learning_rate),
                "weight_decay": float(self._dpo_config.weight_decay),
                "beta1": float(self._dpo_config.beta1),
                "beta2": float(self._dpo_config.beta2),
                "eps": float(self._dpo_config.eps),
                "momentum": float(self._dpo_config.momentum),
                "step_count": int(self._opt_step),
                "dpo_beta": float(self._dpo_config.beta),
                "dpo_objective": DPO_OBJECTIVE_NAME,
                "dpo_logprob_axes": list(DPO_LOGPROB_AXES),
                "dpo_logprob_units": DPO_LOGPROB_UNITS,
                "reference_checkpoint_id": self._reference_contract.reference_checkpoint_id,
                "reference_checkpoint_revision": (
                    self._reference_contract.reference_checkpoint_revision
                ),
                "reference_checkpoint_hash": self._reference_contract.base_weights_sha256,
                "reference_contract_sha256": hashlib.sha256(
                    canonical_json(self._reference_contract.model_dump(mode="json"))
                ).hexdigest(),
                "reference_logprob_cache_sha256": self._reference_cache_sha256,
                "dataset_sha256": self._dataset_sha256,
                "beta_is_measured_kl": False,
            },
            "rng_state": _json_safe_rng(self._rng.bit_generator.state),
            "sampler_cursor": {
                "epoch": int(self._epoch),
                "cursor": int(self._cursor),
                "order": [int(value) for value in self._order],
            },
            "resumability_limits": list(DPO_RESUMABILITY_LIMITS),
            "trainable_parameter_names": [
                f"param.{name}" for name in sorted(self._params)
            ],
            "dpo_mode": self._mode.value,
            "adapter_id": self._adapter_id,
            "job_id": self._job_id,
            "method_id": self._method_id,
            "beta_is_measured_kl": False,
            "kl_estimator": self._dpo_config.kl_estimator,
            "kl_measurement": (
                self._kl_reports[-1].model_dump(mode="json")
                if self._kl_reports
                else DPOKLReport.absent(DPO_KL_ABSENT_REASON).model_dump(mode="json")
            ),
        }

    def capture_tensors(self) -> Mapping[str, npt.NDArray[Any]]:
        tensors: dict[str, npt.NDArray[Any]] = {}
        for name in sorted(self._params):
            tensors[f"param.{name}"] = np.ascontiguousarray(
                self._params[name].astype(self._dtype, copy=False)
            )
        if self._dpo_config.optimizer == "adamw":
            for name in sorted(self._params):
                tensors[f"opt.m.{name}"] = np.ascontiguousarray(self._opt_m[name])
                tensors[f"opt.v.{name}"] = np.ascontiguousarray(self._opt_v[name])
        elif self._dpo_config.momentum > 0.0:
            for name in sorted(self._params):
                tensors[f"opt.momentum.{name}"] = np.ascontiguousarray(
                    self._opt_m[name]
                )
        return tensors

    def restore_checkpoint(
        self,
        metadata: Mapping[str, Any],
        tensors: Mapping[str, npt.NDArray[Any]],
    ) -> None:
        if metadata.get("loss_definition") != DPO_LOSS_DEFINITION:
            raise TrainingResumeError("checkpoint loss definition mismatch")
        if tuple(metadata.get("sequence_axes", ())) != DPO_SEQUENCE_AXES:
            raise TrainingResumeError("checkpoint sequence axes mismatch")
        if tuple(metadata.get("mask_axes", ())) != DPO_MASK_AXES:
            raise TrainingResumeError("checkpoint mask axes mismatch")
        optimizer_state = metadata.get("optimizer_state")
        if not isinstance(optimizer_state, Mapping):
            raise TrainingResumeError("checkpoint optimizer_state is missing")
        if optimizer_state.get("name") != self._dpo_config.optimizer:
            raise TrainingResumeError("checkpoint optimizer name mismatch")
        if optimizer_state.get("dpo_objective") != DPO_OBJECTIVE_NAME:
            raise TrainingResumeError("checkpoint DPO objective mismatch")
        try:
            checkpoint_beta = float(optimizer_state["dpo_beta"])
        except (KeyError, TypeError, ValueError) as exc:
            raise TrainingResumeError("checkpoint DPO beta is missing") from exc
        if abs(checkpoint_beta - float(self._dpo_config.beta)) > 1e-12:
            raise TrainingResumeError("checkpoint DPO beta mismatch")
        if (
            optimizer_state.get("reference_checkpoint_hash")
            != self._reference_contract.base_weights_sha256
        ):
            raise TrainingResumeError("checkpoint frozen reference hash mismatch")
        if optimizer_state.get("dataset_sha256") != self._dataset_sha256:
            raise TrainingResumeError("checkpoint dataset SHA-256 mismatch")
        if (
            optimizer_state.get("reference_logprob_cache_sha256")
            != self._reference_cache_sha256
        ):
            raise TrainingResumeError("checkpoint reference cache binding mismatch")
        restored_params: dict[str, npt.NDArray[np.float64]] = {}
        for name in sorted(self._params):
            key = f"param.{name}"
            if key not in tensors:
                raise TrainingResumeError(
                    f"checkpoint is missing trainable tensor {key!r}"
                )
            array = np.asarray(tensors[key], dtype=np.float64)
            if array.shape != self._params[name].shape:
                raise TrainingResumeError(
                    f"checkpoint tensor {key!r} shape mismatch"
                )
            restored_params[name] = array
        restored_m = {key: np.zeros_like(value) for key, value in restored_params.items()}
        restored_v = {key: np.zeros_like(value) for key, value in restored_params.items()}
        if self._dpo_config.optimizer == "adamw":
            for name in restored_params:
                for prefix, target in (("opt.m.", restored_m), ("opt.v.", restored_v)):
                    key = f"{prefix}{name}"
                    if key not in tensors:
                        raise TrainingResumeError(
                            f"checkpoint is missing optimizer tensor {key!r}"
                        )
                    array = np.asarray(tensors[key], dtype=np.float64)
                    if array.shape != restored_params[name].shape:
                        raise TrainingResumeError(
                            f"checkpoint optimizer tensor {key!r} shape mismatch"
                        )
                    target[name] = array
        elif self._dpo_config.momentum > 0.0:
            for name in restored_params:
                key = f"opt.momentum.{name}"
                if key not in tensors:
                    raise TrainingResumeError(
                        f"checkpoint is missing optimizer tensor {key!r}"
                    )
                array = np.asarray(tensors[key], dtype=np.float64)
                if array.shape != restored_params[name].shape:
                    raise TrainingResumeError(
                        f"checkpoint optimizer tensor {key!r} shape mismatch"
                    )
                restored_m[name] = array
        rng_state = metadata.get("rng_state")
        if not isinstance(rng_state, Mapping):
            raise TrainingResumeError("checkpoint rng_state is missing")
        try:
            self._rng.bit_generator.state = dict(rng_state)
        except Exception as exc:
            raise TrainingResumeError(f"checkpoint rng_state invalid: {exc}") from exc
        sampler = metadata.get("sampler_cursor")
        if not isinstance(sampler, Mapping):
            raise TrainingResumeError("checkpoint sampler_cursor is missing")
        try:
            epoch = int(sampler["epoch"])
            cursor = int(sampler["cursor"])
            order_raw = sampler["order"]
            if not isinstance(order_raw, list):
                raise ValueError("sampler order must be a list")
            order = [int(value) for value in order_raw]
        except Exception as exc:
            raise TrainingResumeError(f"checkpoint sampler_cursor invalid: {exc}") from exc
        if sorted(order) != list(range(self._batch.batch_size)):
            raise TrainingResumeError(
                "checkpoint sampler order is not a permutation of the dataset"
            )
        if cursor < 0 or cursor > len(order):
            raise TrainingResumeError("checkpoint sampler cursor is out of range")
        self._params = restored_params
        self._opt_m = restored_m
        self._opt_v = restored_v
        self._opt_step = int(optimizer_state.get("step_count", 0))
        self._epoch = epoch
        self._cursor = cursor
        self._order = order
        self._write_back()


class DPOTrainingSummary(StrictModel):
    """Immutable summary of one bounded DPO fit invocation."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for field in (
            "telemetry",
            "trainable_parameter_names",
            "sequence_axes",
            "mask_axes",
            "logprob_axes",
        ):
            value = result.get(field)
            if isinstance(value, list):
                result[field] = tuple(value)
        return result

    job_id: str
    method_id: str = DPO_METHOD_ID
    mode: DPOMode
    status: TrainingJobStatus
    steps_completed: int = Field(ge=0)
    total_steps: int = Field(ge=1)
    initial_loss: float | None
    final_loss: float | None
    loss_decreased: bool
    preference_accuracy_initial: float | None = None
    preference_accuracy_final: float | None = None
    telemetry: tuple[TrainingTelemetryPoint, ...]
    base_weights_sha256: str
    final_weights_sha256: str
    reference_weights_sha256: str
    reference_checkpoint_id: str
    reference_checkpoint_revision: str
    reference_tokenizer_id: str
    reference_logprob_cache_sha256: str
    reference_weights_unchanged: bool
    base_weights_unchanged: bool
    artifact_id: str | None
    artifact_kind: ArtifactKind | None
    artifact_contract_sha256: str | None
    trainable_parameter_names: tuple[str, ...]
    trainable_parameter_count: int = Field(ge=0)
    measured_peak_bytes: int = Field(ge=0)
    planned_peak_bytes: int = Field(ge=0)
    planned_disk_bytes: int = Field(ge=0)
    budget_stage: str | None
    optimizer: str
    learning_rate: float
    beta: float
    dataset_sha256: str
    loss_definition: str
    sequence_axes: tuple[str, ...]
    mask_axes: tuple[str, ...]
    logprob_axes: tuple[str, ...]
    logprob_units: str
    beta_is_measured_kl: Literal[False] = False
    beta_notice: str = DPO_BETA_NOTICE
    kl_measurement: DPOKLReport
    optimizer_state: dict[str, JsonValue] = Field(default_factory=dict)
    rng_state: dict[str, JsonValue] = Field(default_factory=dict)
    sampler_cursor: dict[str, JsonValue] = Field(default_factory=dict)
    final_checkpoint_sha256: str | None
    detail: str


@dataclass(frozen=True)
class DPOTrainingOutcome:
    """Full result returned by :meth:`DPOTrainer.fit`."""

    summary: DPOTrainingSummary
    telemetry: tuple[TrainingTelemetryPoint, ...]
    artifact: CheckpointArtifact | None
    artifact_contract: ResearchArtifactContract | None
    job_outcome: TrainingJobOutcome
    reference_contract: DPOReferenceContract
    reference_cache: ReferenceLogProbCache
    kl_measurements: tuple[DPOKLReport, ...]


class DPOTrainer:
    """Real DPO trainer on cloned M7·2 artifacts and M8·1 job runner."""

    def __init__(
        self,
        *,
        manager: WeightCheckpointManager,
        base_artifact: CheckpointArtifact,
        config: DPOConfig | None = None,
        runner: TrainingJobRunner | None = None,
    ) -> None:
        if not base_artifact.is_base:
            raise TrainingError(
                "DPO training requires an immutable read-only M7·2 base artifact"
            )
        manager.verify_base(base_artifact.weights_sha256)
        self._manager = manager
        self._base_artifact = base_artifact
        self._config = config if config is not None else DPOConfig()
        if self._config.mode is DPOMode.QLORA:
            QuantizedBackwardGate().require_supported()
        self._architecture = base_artifact.manifest.architecture
        for module in self._config.lora_target_modules:
            LoRAAdapter._module_shape(module, self._architecture)
        self._runner = (
            runner
            if runner is not None
            else TrainingJobRunner(
                manager.root / "dpo_training",
                envelope=manager.envelope,
            )
        )

    @property
    def manager(self) -> WeightCheckpointManager:
        """Weight checkpoint manager owning immutable base/clones."""

        return self._manager

    @property
    def base_artifact(self) -> CheckpointArtifact:
        """Read-only M7·2 base artifact this trainer never mutates."""

        return self._base_artifact

    @property
    def config(self) -> DPOConfig:
        """Declared DPO config."""

        return self._config

    @property
    def runner(self) -> TrainingJobRunner:
        """Resumable job runner with resource guardrails."""

        return self._runner

    def build_reference_contract(
        self,
        dataset: PreferenceDataset,
        *,
        contract_id: str | None = None,
    ) -> DPOReferenceContract:
        """Build the frozen-reference contract pinned to the immutable base."""

        identity = self._base_artifact.manifest.model_identity
        resolved_id = contract_id or (
            f"dpo-ref-{dataset.dataset_id}-v{dataset.version}"
        )[:100]
        return make_reference_contract(
            contract_id=resolved_id,
            dataset=dataset,
            base_weights_sha256=self._base_artifact.weights_sha256,
            reference_checkpoint_id=identity.checkpoint_id,
            reference_checkpoint_revision=identity.checkpoint_revision,
            beta=self._config.beta,
        )

    def tokenize_dataset(
        self, dataset: PreferenceDataset
    ) -> tuple[TokenizedPreferencePair, ...]:
        """Validate/tokenize the preference dataset without truncation."""

        return tokenize_preference_dataset(
            dataset,
            max_seq_len=self._architecture.max_seq_len,
        )

    def build_dpo_batch(
        self,
        dataset: PreferenceDataset,
        reference_contract: DPOReferenceContract,
        *,
        batch_id: str = "dpo-batch",
    ) -> DPOBatch:
        """Build the validated M8·1 DPOBatch contract for this dataset."""

        return build_dpo_batch(
            dataset,
            batch_id=batch_id,
            reference_contract=reference_contract,
            max_seq_len=self._architecture.max_seq_len,
        )

    def build_job_spec(
        self,
        dataset: PreferenceDataset,
        reference_contract: DPOReferenceContract,
        *,
        job_id: str = "dpo-job",
        total_steps: int = 1,
    ) -> TrainingJobSpec:
        """Build the declared workload shape for preflight and checkpoints."""

        dataset = require_preference_dataset(dataset)
        if total_steps < 1:
            raise TrainingError("total_steps must be at least 1")
        if self._config.mode is DPOMode.QLORA:
            QuantizedBackwardGate().require_supported()
        validate_reference_contract(
            reference_contract,
            dataset=dataset,
            base_weights_sha256=self._base_artifact.weights_sha256,
            reference_checkpoint_id=(
                self._base_artifact.manifest.model_identity.checkpoint_id
            ),
            reference_checkpoint_revision=(
                self._base_artifact.manifest.model_identity.checkpoint_revision
            ),
            beta=self._config.beta,
        )
        tokenized = self.tokenize_dataset(dataset)
        max_full_len = max(
            max(
                int(item.chosen.full_token_ids.shape[0]),
                int(item.rejected.full_token_ids.shape[0]),
            )
            for item in tokenized
        )
        model_parameters = sum(
            tensor.num_elements for tensor in self._base_artifact.manifest.tensors
        )
        if self._config.mode is DPOMode.LORA:
            spec = AdapterSpec(
                adapter_id=f"dpo-lora-{job_id}"[:120],
                rank=self._config.lora_rank,
                alpha=self._config.lora_alpha,
                target_modules=self._config.lora_target_modules,
                seed=self._config.lora_seed,
                b_init_scale=self._config.b_init_scale,
                dtype=self._architecture.dtype,
            )
            adapter = create_lora_adapter(spec, self._architecture)
            trainable_count = adapter.trainable_parameter_count
            lora_rank = self._config.lora_rank
            lora_targets = (
                len(self._config.lora_target_modules) * self._architecture.n_layers
            )
            lora_param_count: int | None = trainable_count
        else:
            trainable_count = model_parameters
            lora_rank = 0
            lora_targets = 0
            lora_param_count = None
        reference_contract_sha256 = hashlib.sha256(
            canonical_json(reference_contract.model_dump(mode="json"))
        ).hexdigest()
        dataset_payload_bytes = len(
            canonical_json(dataset.model_dump(mode="json"))
        )
        return TrainingJobSpec(
            job_id=job_id,
            method_id=DPO_METHOD_ID,
            kind=TrainingMethodKind.DPO,
            dataset_sha256=dataset.dataset_sha256,
            code_config_hash=self._config.config_hash(
                architecture=self._architecture,
                base_weights_sha256=self._base_artifact.weights_sha256,
                dataset_sha256=dataset.dataset_sha256,
                reference_contract_sha256=reference_contract_sha256,
            ),
            base_weights_sha256=self._base_artifact.weights_sha256,
            loss_definition=DPO_LOSS_DEFINITION,
            sequence_axes=DPO_SEQUENCE_AXES,
            mask_axes=DPO_MASK_AXES,
            resumability_limits=DPO_RESUMABILITY_LIMITS,
            total_steps=total_steps,
            model_parameters=model_parameters,
            layers=self._architecture.n_layers,
            kv_heads=self._architecture.n_heads,
            head_dim=self._architecture.head_dim,
            hidden_size=self._architecture.d_model,
            vocab_size=self._architecture.vocab_size,
            context_len=max_full_len,
            dtype=self._architecture.dtype,
            training_mode=TrainingMode.DPO_TRAINING,
            trainable_parameter_count=trainable_count,
            lora_rank=lora_rank,
            lora_target_projections=lora_targets,
            lora_parameter_count=lora_param_count,
            num_candidates=1,
            concurrency=1,
            dataset_disk_bytes=dataset_payload_bytes,
        )

    def _resource_usage(self, outcome: TrainingJobOutcome) -> ResourceUsage:
        plan = outcome.preflight.plan
        return ResourceUsage(
            planned_peak_bytes=plan.committed_bytes,
            measured_peak_bytes=outcome.measured_peak_bytes,
            planned_disk_bytes=plan.disk_footprint_bytes,
            planned_weights_bytes=plan.weights_bytes,
            planned_temporaries_bytes=plan.temporaries_bytes,
            disk_quota_bytes=plan.disk_quota_bytes,
            within_plan=outcome.measured_peak_bytes <= plan.committed_bytes,
            within_stop_reserve=outcome.measured_peak_bytes <= plan.peak_ceiling_bytes,
            disk_within_quota=outcome.preflight.disk_within_budget,
            preflight_profile_id=plan.profile_id,
            hardware=outcome.hardware,
            limitations=outcome.limitations,
        )

    def _export_artifact(
        self,
        *,
        job: _DPOTrainingJob,
        job_id: str,
        dataset: PreferenceDataset,
        reference_contract: DPOReferenceContract,
        reference_cache: ReferenceLogProbCache,
        kl_measurement: DPOKLReport,
        outcome: TrainingJobOutcome,
    ) -> tuple[CheckpointArtifact, ResearchArtifactContract]:
        resource_usage = self._resource_usage(outcome)
        reference_contract_sha = hashlib.sha256(
            canonical_json(reference_contract.model_dump(mode="json"))
        ).hexdigest()
        base_parameters: dict[str, Any] = {
            "method": DPO_METHOD_ID,
            "mode": self._config.mode.value,
            "job_id": job_id,
            "dataset_sha256": dataset.dataset_sha256,
            "loss_definition": DPO_LOSS_DEFINITION,
            "optimizer": self._config.optimizer,
            "learning_rate": float(self._config.learning_rate),
            "beta": float(self._config.beta),
            "beta_is_measured_kl": False,
            "steps_completed": outcome.steps_completed,
            "reference_checkpoint_id": reference_contract.reference_checkpoint_id,
            "reference_checkpoint_revision": reference_contract.reference_checkpoint_revision,
            "reference_checkpoint_hash": reference_contract.base_weights_sha256,
            "reference_contract_sha256": reference_contract_sha,
            "reference_logprob_cache_sha256": reference_cache.cache_sha256,
            "reference_frozen": True,
            "reference_updated_by_optimizer": False,
            "kl_measured": kl_measurement.measured,
            "kl_estimator": kl_measurement.estimator or KL_ESTIMATOR_NONE,
            "kl_units": kl_measurement.units or "absent",
            "kl_absent_reason": kl_measurement.absent_reason or "",
            "trainable_parameter_count": int(job.trainable_parameter_count),
            "measured_peak_bytes": int(outcome.measured_peak_bytes),
        }
        artifact_id = f"dpo-{self._config.mode.value}-{job_id}"[:180]
        if self._config.mode is DPOMode.LORA:
            adapter = job.backend.adapter(job.adapter_id)
            merged = job.backend.merge_adapter(job.adapter_id)
            scaling = AdapterScalingRecord(
                adapter_id=adapter.spec.adapter_id,
                rank=adapter.spec.rank,
                alpha=adapter.spec.alpha,
                alpha_over_rank=adapter.scale,
                multiplier=1.0,
                effective_scale=adapter.scale,
                digest=adapter.digest(),
                target_modules=adapter.spec.target_modules,
            )
            artifact = self._manager.clone_from_weights(
                self._base_artifact,
                merged.parameters,
                operation=WeightOperation.LORA_BAKE,
                operation_parameters={
                    **base_parameters,
                    "adapter_digest": adapter.digest(),
                },
                seed=self._config.seed,
                artifact_kind=ArtifactKind.LORA_ADAPTER,
                adapter_scaling=(scaling,),
                resource_usage=resource_usage,
                artifact_id=artifact_id,
                produced_by="pip_workbenches.training.methods.dpo",
            )
        else:
            artifact = self._manager.clone_from_weights(
                self._base_artifact,
                job.backend.parameters,
                operation=WeightOperation.CUSTOM_EDIT,
                operation_parameters=base_parameters,
                seed=self._config.seed,
                artifact_kind=ArtifactKind.WEIGHTS,
                resource_usage=resource_usage,
                artifact_id=artifact_id,
                produced_by="pip_workbenches.training.methods.dpo",
            )
        metadata: dict[str, str] = {
            "training_method": DPO_METHOD_ID,
            "dpo_mode": self._config.mode.value,
            "job_id": job_id,
            "dataset_sha256": dataset.dataset_sha256,
            "loss_definition": DPO_LOSS_DEFINITION,
            "beta": str(float(self._config.beta)),
            "beta_is_measured_kl": "false",
            "base_weights_sha256": self._base_artifact.weights_sha256,
            "reference_checkpoint_id": reference_contract.reference_checkpoint_id,
            "reference_checkpoint_revision": reference_contract.reference_checkpoint_revision,
            "reference_checkpoint_hash": reference_contract.base_weights_sha256,
            "reference_tokenizer_id": reference_cache.tokenizer_id,
            "reference_frozen": "true",
            "reference_updated_by_optimizer": "false",
            "reference_logprob_cache_sha256": reference_cache.cache_sha256,
            "logprob_axes": ",".join(DPO_LOGPROB_AXES),
            "logprob_units": DPO_LOGPROB_UNITS,
            "kl_measured": "true" if kl_measurement.measured else "false",
            "kl_estimator": kl_measurement.estimator or "",
            "kl_units": kl_measurement.units or "",
            "kl_absent_reason": kl_measurement.absent_reason or "",
            "auto_promotion": "false",
            "promotion_requires_held_out_validation": "true",
            "promotion_requires_m9_release_gate": "true",
            "grants_live_promotion": "false",
            "trainable_parameter_count": str(int(job.trainable_parameter_count)),
            "steps_completed": str(int(outcome.steps_completed)),
            "measured_peak_bytes": str(int(outcome.measured_peak_bytes)),
        }
        contract = artifact.to_artifact_contract(
            created_at_ms=artifact.manifest.created_at_ms,
            metadata=metadata,
            produced_by="pip_workbenches.training.methods.dpo",
        )
        return artifact, contract

    def _aggregate_kl(self, reports: Sequence[DPOKLReport]) -> DPOKLReport:
        if self._config.kl_estimator == KL_ESTIMATOR_NONE:
            return DPOKLReport.absent(DPO_KL_ABSENT_REASON)
        measured = [
            report
            for report in reports
            if report.measured and report.value_nats is not None
        ]
        if not measured:
            return DPOKLReport.absent(
                "KL divergence was not measured because no training step completed"
            )
        mean_value = float(
            sum(float(report.value_nats or 0.0) for report in measured)
            / len(measured)
        )
        return DPOKLReport.measured_value(
            estimator=self._config.kl_estimator,
            value_nats=mean_value,
            units="nats",
        )

    def fit(
        self,
        dataset: PreferenceDataset,
        *,
        job_id: str = "dpo-job",
        total_steps: int = 1,
        budgets: TrainingBudgets,
        reference_logprob_cache: ReferenceLogProbCache | None = None,
        reference_contract: DPOReferenceContract | None = None,
        resume_from: Path | str | None = None,
        control: TrainingControl | None = None,
        checkpoint_every_steps: int = 0,
    ) -> DPOTrainingOutcome:
        """Run bounded DPO/LoRA training with frozen reference and checkpoints."""

        if self._config.mode is DPOMode.QLORA:
            QuantizedBackwardGate().require_supported()
        dataset = require_preference_dataset(dataset)
        base_before = self._base_artifact.weights_sha256
        self._manager.verify_base(base_before)
        identity = self._base_artifact.manifest.model_identity
        if reference_contract is None:
            contract = self.build_reference_contract(dataset)
        else:
            contract = validate_reference_contract(
                reference_contract,
                dataset=dataset,
                base_weights_sha256=base_before,
                reference_checkpoint_id=identity.checkpoint_id,
                reference_checkpoint_revision=identity.checkpoint_revision,
                beta=self._config.beta,
            )
        batch = build_dpo_batch(
            dataset,
            batch_id=f"{job_id}-batch",
            reference_contract=contract,
            max_seq_len=self._architecture.max_seq_len,
        )
        collated = collate_dpo_batch(batch)
        if reference_logprob_cache is None:
            reference_backend = self._base_artifact.load_backend()
            if reference_backend.active_adapter_ids:
                raise DPOReferenceError("frozen reference backend must have no adapters")
            cache = compute_reference_logprob_cache(
                reference_backend,
                collated,
                reference_contract=contract,
                dataset_sha256=dataset.dataset_sha256,
                created_at_ms=0,
            )
            if reference_backend.base_weights_sha256 != base_before:
                raise BaseWeightMutationError(
                    "frozen reference weights changed while computing log-prob cache"
                )
            del reference_backend
        else:
            if not isinstance(reference_logprob_cache, ReferenceLogProbCache):
                raise DPOReferenceError(
                    "reference_logprob_cache must be a validated ReferenceLogProbCache"
                )
            cache = reference_logprob_cache
            cache.validate_binding(
                reference_checkpoint_hash=contract.base_weights_sha256,
                tokenizer_id=identity.tokenizer_id,
                dataset_sha256=dataset.dataset_sha256,
            )
            cache.validate_pair_ids(collated.pair_ids)
        # Supervised token counts must match the cache's recorded mask coverage.
        cache_entries = {entry.pair_id: entry for entry in cache.entries}
        for index, pair_id in enumerate(collated.pair_ids):
            entry = cache_entries[pair_id]
            if entry.chosen_supervised_tokens != int(
                np.sum(collated.chosen_loss_mask[index])
            ) or entry.rejected_supervised_tokens != int(
                np.sum(collated.rejected_loss_mask[index])
            ):
                raise DPOReferenceError(
                    f"reference log-prob cache mask coverage disagrees for pair {pair_id!r}"
                )
        spec = self.build_job_spec(
            dataset,
            contract,
            job_id=job_id,
            total_steps=total_steps,
        )
        job = _DPOTrainingJob(
            base_artifact=self._base_artifact,
            config=self._architecture,
            dpo_config=self._config,
            batch=collated,
            reference_contract=contract,
            reference_logprobs=cache.logprobs_by_pair_id(),
            reference_cache_sha256=cache.cache_sha256,
            job_id=job_id,
            method_id=DPO_METHOD_ID,
            dataset_sha256=dataset.dataset_sha256,
        )
        outcome = self._runner.run(
            spec,
            budgets,
            job,
            control=control,
            resume_from=resume_from,
            checkpoint_every_steps=checkpoint_every_steps,
        )
        base_report = self._manager.verify_base(base_before)
        base_unchanged = base_report.passed and job.base_weights_sha256 == base_before
        if not base_unchanged:
            raise BaseWeightMutationError(
                "immutable base checkpoint changed during DPO training"
            )
        if self._config.mode is DPOMode.LORA:
            if job.backend.base_weights_sha256 != base_before:
                raise BaseWeightMutationError(
                    "DPO LoRA training mutated working backend base weights"
                )
            final_sha = base_before
        else:
            final_sha = job.backend.base_weights_sha256
        reference_weights_unchanged = job.reference_weights_unchanged
        if not reference_weights_unchanged:
            raise BaseWeightMutationError(
                "frozen DPO reference weights changed during training"
            )
        kl_measurement = self._aggregate_kl(job.kl_reports)
        artifact: CheckpointArtifact | None = None
        contract_artifact: ResearchArtifactContract | None = None
        if outcome.status is TrainingJobStatus.COMPLETED:
            artifact, contract_artifact = self._export_artifact(
                job=job,
                job_id=job_id,
                dataset=dataset,
                reference_contract=contract,
                reference_cache=cache,
                kl_measurement=kl_measurement,
                outcome=outcome,
            )
        losses = [point.loss for point in outcome.telemetry]
        initial_loss = losses[0] if losses else None
        final_loss = losses[-1] if losses else None
        loss_decreased = bool(
            initial_loss is not None
            and final_loss is not None
            and final_loss < initial_loss
        )
        accuracy = job.accuracy_history
        accuracy_initial = accuracy[0] if accuracy else None
        accuracy_final = accuracy[-1] if accuracy else None
        final_weights_sha256 = artifact.weights_sha256 if artifact is not None else (
            base_before if self._config.mode is DPOMode.LORA else final_sha
        )
        checkpoint = outcome.checkpoint
        optimizer_state: dict[str, JsonValue] = (
            dict(checkpoint.checkpoint.optimizer_state)
            if checkpoint is not None
            else {}
        )
        rng_state: dict[str, JsonValue] = (
            dict(checkpoint.checkpoint.rng_state) if checkpoint is not None else {}
        )
        sampler_cursor: dict[str, JsonValue] = (
            dict(checkpoint.checkpoint.sampler_cursor) if checkpoint is not None else {}
        )
        summary = DPOTrainingSummary(
            job_id=job_id,
            method_id=DPO_METHOD_ID,
            mode=self._config.mode,
            status=outcome.status,
            steps_completed=outcome.steps_completed,
            total_steps=total_steps,
            initial_loss=initial_loss,
            final_loss=final_loss,
            loss_decreased=loss_decreased,
            preference_accuracy_initial=accuracy_initial,
            preference_accuracy_final=accuracy_final,
            telemetry=outcome.telemetry,
            base_weights_sha256=base_before,
            final_weights_sha256=final_weights_sha256,
            reference_weights_sha256=contract.base_weights_sha256,
            reference_checkpoint_id=contract.reference_checkpoint_id,
            reference_checkpoint_revision=contract.reference_checkpoint_revision,
            reference_tokenizer_id=cache.tokenizer_id,
            reference_logprob_cache_sha256=cache.cache_sha256,
            reference_weights_unchanged=reference_weights_unchanged,
            base_weights_unchanged=True,
            artifact_id=artifact.artifact_id if artifact is not None else None,
            artifact_kind=(
                artifact.manifest.artifact_kind if artifact is not None else None
            ),
            artifact_contract_sha256=(
                contract_artifact.content_sha256
                if contract_artifact is not None
                else None
            ),
            trainable_parameter_names=job.trainable_parameter_names,
            trainable_parameter_count=job.trainable_parameter_count,
            measured_peak_bytes=outcome.measured_peak_bytes,
            planned_peak_bytes=outcome.preflight.plan.committed_bytes,
            planned_disk_bytes=outcome.preflight.total_disk_required_bytes,
            budget_stage=outcome.budget_stage,
            optimizer=self._config.optimizer,
            learning_rate=float(self._config.learning_rate),
            beta=float(self._config.beta),
            dataset_sha256=dataset.dataset_sha256,
            loss_definition=DPO_LOSS_DEFINITION,
            sequence_axes=DPO_SEQUENCE_AXES,
            mask_axes=DPO_MASK_AXES,
            logprob_axes=DPO_LOGPROB_AXES,
            logprob_units=DPO_LOGPROB_UNITS,
            beta_is_measured_kl=DPO_BETA_IS_MEASURED_KL,
            beta_notice=DPO_BETA_NOTICE,
            kl_measurement=kl_measurement,
            optimizer_state=optimizer_state,
            rng_state=rng_state,
            sampler_cursor=sampler_cursor,
            final_checkpoint_sha256=(
                checkpoint.checkpoint.manifest_sha256
                if checkpoint is not None
                else None
            ),
            detail=outcome.detail,
        )
        return DPOTrainingOutcome(
            summary=summary,
            telemetry=outcome.telemetry,
            artifact=artifact,
            artifact_contract=contract_artifact,
            job_outcome=outcome,
            reference_contract=contract,
            reference_cache=cache,
            kl_measurements=job.kl_reports,
        )


def run_dpo_held_out_validation(
    *,
    artifact: CheckpointArtifact,
    base_artifact: CheckpointArtifact,
    evaluation_root: Path | str,
    validation_dataset: SFTDataset | None = None,
    created_at_ms: int = 0,
    evidence_class: EvidenceClass = EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER,
    firewall: SplitFirewall | None = None,
) -> HeldOutValidationOutcome:
    """Run mandatory non-frozen held-out validation via M8·1 promotion service.

    Delegates to :func:`pip_workbenches.training.promotion.run_held_out_validation`
    on the M0·2 ``sandbox_validation`` split (never ``frozen_release``).  The
    resulting report never grants live promotion; optional promotion still
    requires an external policy, an M9 release-gate proof and delegation to
    M5·3 :class:`AtomicProfilePointerService` through M8·1
    :class:`TrainingPromotionService`.
    """

    return run_held_out_validation(
        artifact=artifact,
        base_artifact=base_artifact,
        validation_dataset=validation_dataset,
        evaluation_root=evaluation_root,
        created_at_ms=created_at_ms,
        evidence_class=evidence_class,
        firewall=firewall,
    )


__all__ = [
    "DPO_BETA_IS_MEASURED_KL",
    "DPO_BETA_NOTICE",
    "DPOConfig",
    "DPOMode",
    "DPOTrainer",
    "DPOTrainingOutcome",
    "DPOTrainingSummary",
    "run_dpo_held_out_validation",
]
