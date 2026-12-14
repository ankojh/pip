"""Real bounded GRPO trainer on the M5·3 reference transformer (M8·3).

Uses the M8·1 :class:`TrainingJobRunner` for preflight resource plans, hard
step/wall/memory/disk caps, atomic checkpoints and cancellation. Every step:

1. selects the next prompt from the persistent sampler cursor and samples one
   verifiable-reward rollout group from the working policy (old policy);
2. verifies all completions through the firewall-checked reward bridge and
   computes group-relative advantages (degenerate groups skip updates safely);
3. computes exact analytical gradients through M5·3 :class:`GradientContext`
   from the pinned clipped GRPO loss (plus optional k3 reference KL), and
   applies a real AdamW/SGD update to cloned weights or LoRA adapters;
4. verifies the immutable base and frozen reference SHA-256 digests and never
   mutates either.

Quantized backward remains disabled unless a compatible runtime probe says
otherwise (the M8·1 gate fails closed).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_core.store import canonical_json
from pip_workbenches.session.artifacts import ArtifactKind, ResearchArtifactContract
from pip_workbenches.session.preflight import TrainingMode
from pip_workbenches.session.reference_backend import (
    AdapterSpec,
    LoRAAdapter,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    TokenConstraint,
    create_lora_adapter,
)
from pip_workbenches.training.contracts import (
    GRPORolloutContract,
    TrainingMethodKind,
    TrainingMethodSpec,
    register_training_method,
    shared_training_method_registry,
)
from pip_workbenches.training.datasets import GRPODataset, VerifiableRewardPrompt
from pip_workbenches.training.errors import (
    BaseWeightMutationError,
    TrainingBudgetExceededError,
    TrainingCancelledError,
    TrainingContractError,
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
from pip_workbenches.training.methods.grpo.objective import (
    GRPO_LOSS_DEFINITION,
    GRPO_MASK_AXES,
    GRPO_SEQUENCE_AXES,
    GRPO_TOKEN_AXIS,
    GRPO_VARIANT_ID,
    DegenerateGroupPolicy,
    GRPOLossResult,
    KLEstimator,
    compute_grpo_loss_from_logprobs,
    masked_policy_probabilities,
    token_logprob_from_logits,
)
from pip_workbenches.training.methods.grpo.rollouts import (
    DEFAULT_STOP_TOKEN_IDS,
    GRPOPromptGroup,
    GRPORolloutDetail,
    RolloutCancelledError,
    sample_rollout_group,
)
from pip_workbenches.training.methods.grpo.verifier_bridge import (
    VerifierRegistry,
    assert_no_live_desktop_handles,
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

GRPO_RESUMABILITY_LIMITS: Final = (
    "Resume requires identical dataset canonical SHA-256, base weights SHA-256, "
    "pinned GRPO variant/loss definition, optimizer/learning-rate config and "
    "model architecture.",
    "Checkpoints capture trainable parameter tensors, optimizer moments/step, "
    "NumPy PCG64 RNG state and the prompt sampler cursor/order.",
    "In-flight rollout groups are not captured; cancellation during sampling, "
    "verification or gradient computation restores the pre-step RNG/cursor and "
    "never applies or exports a partial update.",
    "Checkpoints are atomic between completed steps; partial weight artifacts are "
    "never exported until a run completes normally.",
    "Reward verifier calls are not replayed from checkpoints; deterministic "
    "synthetic verifiers are invoked only for future rollouts.",
)
_OPAQUE_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,199}$"
_DEFAULT_LORA_TARGETS: Final = (
    "attn.w_q",
    "attn.w_k",
    "attn.w_v",
    "attn.w_o",
    "mlp.fc1",
    "mlp.fc2",
)


class GRPOTrainingMode(StrEnum):
    """GRPO update target mode."""

    LORA = "lora"
    FULL_CLONE = "full_clone"
    QLORA = "qlora"


class GRPOTrainerConfig(StrictModel):
    """Pinned GRPO variant, sampling, objective, optimizer and hard token caps."""

    algorithm_variant: Literal["deepseekmath_grpo_group_relative_clip_v1"] = (
        "deepseekmath_grpo_group_relative_clip_v1"
    )
    loss_definition: Literal["grpo_group_relative_clipped_surrogate_v1"] = (
        "grpo_group_relative_clipped_surrogate_v1"
    )
    group_size: int = Field(default=4, ge=2, le=64)
    max_new_tokens: int = Field(default=8, ge=1, le=512)
    temperature: float = Field(default=1.0, gt=0.0, le=10.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    allowed_token_ids: tuple[int, ...] = Field(default_factory=tuple, max_length=512)
    stop_token_ids: tuple[int, ...] = Field(
        default_factory=lambda: tuple(DEFAULT_STOP_TOKEN_IDS), max_length=32
    )
    seed: int = Field(default=0, ge=0)
    advantage_normalization: Literal["group_mean_std", "none"] = "group_mean_std"
    degenerate_group_policy: DegenerateGroupPolicy = DegenerateGroupPolicy.SKIP_UPDATE
    advantage_eps: float = Field(default=1e-8, gt=0.0, le=1e-1)
    advantage_zero_tolerance: float = Field(default=1e-12, ge=0.0, le=1e-1)
    clip_epsilon: float = Field(default=0.2, gt=0.0, lt=1.0)
    kl_coef: float = Field(default=0.0, ge=0.0, le=100.0)
    kl_estimator: KLEstimator = KLEstimator.SCHULMAN_K3_NATS
    learning_rate: float = Field(ge=0.0, le=10.0)
    weight_decay: float = Field(default=0.0, ge=0.0, le=10.0)
    optimizer: Literal["adamw", "sgd"] = "adamw"
    beta1: float = Field(default=0.9, ge=0.0, lt=1.0)
    beta2: float = Field(default=0.999, ge=0.0, lt=1.0)
    eps: float = Field(default=1e-8, gt=0.0, le=1e-1)
    momentum: float = Field(default=0.0, ge=0.0, lt=1.0)
    grad_clip_norm: float | None = Field(default=None, gt=0.0)
    mode: GRPOTrainingMode = GRPOTrainingMode.LORA
    lora_rank: int = Field(default=2, ge=1, le=256)
    lora_alpha: float = Field(default=4.0, gt=0.0, le=1_024.0)
    lora_target_modules: tuple[str, ...] = _DEFAULT_LORA_TARGETS
    lora_seed: int = Field(default=0, ge=0)
    b_init_scale: float = Field(default=0.0, ge=0.0, le=10.0)
    max_rollout_tokens_per_job: int = Field(default=4_096, ge=1, le=10_000_000)
    sampling_timeout_ms: int | None = Field(default=None, ge=1, le=86_400_000)

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for field in (
            "allowed_token_ids",
            "stop_token_ids",
            "lora_target_modules",
        ):
            value = result.get(field)
            if isinstance(value, list):
                result[field] = tuple(value)
        return result

    @model_validator(mode="after")
    def _validate_config(self) -> GRPOTrainerConfig:
        if not self.lora_target_modules:
            raise ValueError("lora_target_modules must not be empty")
        if len(set(self.lora_target_modules)) != len(self.lora_target_modules):
            raise ValueError("lora_target_modules must not contain duplicates")
        if len(set(self.allowed_token_ids)) != len(self.allowed_token_ids):
            raise ValueError("allowed_token_ids must not contain duplicates")
        if any(token < 0 for token in self.allowed_token_ids):
            raise ValueError("allowed_token_ids must be non-negative")
        if len(set(self.stop_token_ids)) != len(self.stop_token_ids):
            raise ValueError("stop_token_ids must not contain duplicates")
        if any(token < 0 for token in self.stop_token_ids):
            raise ValueError("stop_token_ids must be non-negative")
        if self.kl_coef > 0.0 and self.kl_estimator is KLEstimator.NONE:
            raise ValueError("kl_coef > 0 requires an explicit KL estimator")
        return self

    def config_hash(
        self,
        *,
        architecture: ReferenceTransformerConfig,
        base_weights_sha256: str,
        dataset_sha256: str,
    ) -> str:
        """Canonical code/config hash pinned in job specs and checkpoints."""

        payload = {
            "grpo_config": self.model_dump(mode="json"),
            "architecture": architecture.model_dump(mode="json"),
            "base_weights_sha256": base_weights_sha256,
            "dataset_sha256": dataset_sha256,
            "variant_id": GRPO_VARIANT_ID,
            "loss_definition": GRPO_LOSS_DEFINITION,
            "sequence_axes": list(GRPO_SEQUENCE_AXES),
            "mask_axes": list(GRPO_MASK_AXES),
            "token_axis": GRPO_TOKEN_AXIS,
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


@dataclass(frozen=True)
class _ActiveForward:
    detail_index: int
    input_ids: npt.NDArray[np.int64]
    targets: tuple[int, ...]
    positions: tuple[int, ...]
    logits: npt.NDArray[np.float64]
    current_probs: tuple[npt.NDArray[np.float64], ...]
    current_logprobs: tuple[float, ...]
    reference_logprobs: tuple[float, ...]


@dataclass(frozen=True)
class _StepSnapshot:
    rng_state: dict[str, Any]
    epoch: int
    cursor: int
    order: list[int]


class _GRPOTrainingJob(TrainingJob):
    """Checkpointable real GRPO job over one cloned/adapted backend."""

    def __init__(
        self,
        *,
        base_artifact: CheckpointArtifact,
        config: ReferenceTransformerConfig,
        grpo_config: GRPOTrainerConfig,
        prompts: Sequence[VerifiableRewardPrompt],
        verifiers: VerifierRegistry,
        job_id: str,
        method_id: str,
    ) -> None:
        self._base_artifact = base_artifact
        self._config = config
        self._grpo_config = grpo_config
        self._prompts = tuple(prompts)
        self._verifiers = verifiers
        self._job_id = job_id
        self._method_id = method_id
        self._base_sha = base_artifact.weights_sha256
        self._backend = base_artifact.load_backend()
        self._reference_backend = base_artifact.load_backend()
        if self._reference_backend.base_weights_sha256 != self._base_sha:
            raise BaseWeightMutationError(
                "frozen reference backend does not match immutable base SHA-256"
            )
        self._mode = grpo_config.mode
        if self._mode is GRPOTrainingMode.QLORA:
            QuantizedBackwardGate().require_supported()
        self._adapter_id = f"grpo-lora-{job_id}"[:120]
        self._adapter_spec: AdapterSpec | None = None
        self._params: dict[str, npt.NDArray[np.float64]] = {}
        self._opt_m: dict[str, npt.NDArray[np.float64]] = {}
        self._opt_v: dict[str, npt.NDArray[np.float64]] = {}
        self._opt_step = 0
        self._rng = np.random.default_rng([grpo_config.seed, 1])
        self._epoch = 0
        self._cursor = 0
        self._order = self._new_order()
        self._dtype = config.np_dtype
        if self._mode is GRPOTrainingMode.LORA:
            spec = AdapterSpec(
                adapter_id=self._adapter_id,
                rank=grpo_config.lora_rank,
                alpha=grpo_config.lora_alpha,
                target_modules=grpo_config.lora_target_modules,
                seed=grpo_config.lora_seed,
                b_init_scale=grpo_config.b_init_scale,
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
        self._rollout_tokens_used = 0
        self._groups_processed = 0
        self._degenerate_groups = 0
        self._skipped_updates = 0
        self._total_rollouts = 0
        self._completed_rollouts = 0
        self._failed_rollouts = 0
        self._timeout_rollouts = 0
        self._empty_rollouts = 0
        self._total_reward_sum = 0.0
        self._total_active_tokens = 0
        self._groups: list[GRPOStepRecord] = []
        self._cancelled_at_step: int | None = None
        self._budget_exhausted_at_step: int | None = None

    def _new_order(self) -> list[int]:
        count = len(self._prompts)
        return [int(value) for value in self._rng.permutation(count)]

    def _init_optimizer_state(self) -> None:
        self._opt_m = {key: np.zeros_like(value) for key, value in self._params.items()}
        self._opt_v = {key: np.zeros_like(value) for key, value in self._params.items()}

    @property
    def backend(self) -> ReferenceTransformer:
        """Working backend used for rollout sampling and real gradient updates."""

        return self._backend

    @property
    def reference_backend(self) -> ReferenceTransformer:
        """Frozen reference backend loaded from the immutable base artifact."""

        return self._reference_backend

    @property
    def base_weights_sha256(self) -> str:
        """Pinned hash of the immutable base artifact."""

        return self._base_sha

    @property
    def reference_weights_sha256(self) -> str:
        """Hash of the frozen reference backend weights (must stay base SHA)."""

        return self._reference_backend.base_weights_sha256

    @property
    def trainable_parameter_names(self) -> tuple[str, ...]:
        """Sorted parameter names updated by the optimizer."""

        return tuple(sorted(self._params))

    @property
    def groups(self) -> tuple[GRPOStepRecord, ...]:
        """Step records observed in this runner invocation."""

        return tuple(self._groups)

    @property
    def trainable_parameter_count(self) -> int:
        """Number of scalar trainable parameters."""

        return sum(int(value.size) for value in self._params.values())

    def _write_back(self) -> None:
        if self._mode is GRPOTrainingMode.LORA:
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
            if self._backend.base_weights_sha256 != self._base_sha:
                raise BaseWeightMutationError(
                    "GRPO LoRA update mutated base weights on the working backend"
                )
        else:
            self._backend.apply_weight_overrides(
                {
                    key: np.asarray(value, dtype=self._dtype)
                    for key, value in self._params.items()
                }
            )

    def _snapshot(self) -> _StepSnapshot:
        return _StepSnapshot(
            rng_state=_json_safe_rng(self._rng.bit_generator.state),
            epoch=self._epoch,
            cursor=self._cursor,
            order=list(self._order),
        )

    def _restore_snapshot(self, snapshot: _StepSnapshot) -> None:
        self._rng.bit_generator.state = dict(snapshot.rng_state)
        self._epoch = snapshot.epoch
        self._cursor = snapshot.cursor
        self._order = list(snapshot.order)

    def _select_prompt(self) -> VerifiableRewardPrompt:
        if self._cursor >= len(self._order):
            self._epoch += 1
            self._cursor = 0
            self._order = self._new_order()
        if not self._order:
            raise TrainingContractError("GRPO prompt sampler has no prompts")
        prompt_index = self._order[self._cursor]
        self._cursor += 1
        return self._prompts[prompt_index]

    def _contract_for(
        self, *, prompt: VerifiableRewardPrompt, step: int
    ) -> GRPORolloutContract:
        contract_id = f"grpo-{self._job_id}-step{step}"[:100]
        return GRPORolloutContract(
            contract_id=contract_id,
            prompt_id=prompt.prompt_id,
            group_size=self._grpo_config.group_size,
            max_new_tokens=self._grpo_config.max_new_tokens,
            temperature=float(self._grpo_config.temperature),
            top_p=float(self._grpo_config.top_p),
            seed=int(self._grpo_config.seed),
            reference_kl_beta=float(self._grpo_config.kl_coef),
            reward_verifier_id=prompt.verifier_id,
            reward_verifier_config=dict(prompt.verifier_config),
            advantage_normalization=self._grpo_config.advantage_normalization,
            sequence_axis="group,sequence",
            token_axis="vocab",
        )

    def _prepare_active_forward(
        self,
        *,
        detail: GRPORolloutDetail,
        prompt_token_ids: tuple[int, ...],
        allowed_token_ids: tuple[int, ...] | None,
        include_reference: bool,
    ) -> _ActiveForward:
        completion_ids = list(detail.completion_token_ids)
        sequence = [*prompt_token_ids, *completion_ids]
        input_ids = np.asarray(sequence[:-1], dtype=np.int64)
        prompt_len = len(prompt_token_ids)
        positions = tuple(prompt_len - 1 + offset for offset in range(len(completion_ids)))
        targets = tuple(completion_ids)
        logits = np.asarray(
            self._backend.forward(input_ids).raw_logits, dtype=np.float64
        )
        current_probs: list[npt.NDArray[np.float64]] = []
        current_logprobs: list[float] = []
        for target, position in zip(targets, positions, strict=True):
            row = logits[0, position, :]
            current_probs.append(masked_policy_probabilities(row, allowed_token_ids))
            current_logprobs.append(
                token_logprob_from_logits(
                    row, target, allowed_token_ids=allowed_token_ids
                )
            )
        reference_logprobs: tuple[float, ...] = ()
        if include_reference:
            reference_logits = np.asarray(
                self._reference_backend.forward(input_ids).raw_logits,
                dtype=np.float64,
            )
            reference_logprobs = tuple(
                token_logprob_from_logits(
                    reference_logits[0, position, :],
                    target,
                    allowed_token_ids=allowed_token_ids,
                )
                for target, position in zip(targets, positions, strict=True)
            )
        return _ActiveForward(
            detail_index=detail.index,
            input_ids=input_ids,
            targets=targets,
            positions=positions,
            logits=logits,
            current_probs=tuple(current_probs),
            current_logprobs=tuple(current_logprobs),
            reference_logprobs=reference_logprobs,
        )

    def _compute_rollout_loss_and_grads(
        self,
        *,
        group: GRPOPromptGroup,
        active_details: Sequence[GRPORolloutDetail],
    ) -> tuple[GRPOLossResult, dict[str, npt.NDArray[np.float64]], float]:
        cfg = self._grpo_config
        allowed = cfg.allowed_token_ids if cfg.allowed_token_ids else None
        include_reference = cfg.kl_coef > 0.0
        forwards: list[_ActiveForward] = []
        for detail in active_details:
            forwards.append(
                self._prepare_active_forward(
                    detail=detail,
                    prompt_token_ids=group.prompt_token_ids,
                    allowed_token_ids=allowed,
                    include_reference=include_reference,
                )
            )
        width = max(len(detail.completion_token_ids) for detail in active_details)
        group_size = len(group.details)
        old_rows: list[list[float]] = []
        current_rows: list[list[float]] = []
        reference_rows: list[list[float]] = []
        mask_rows: list[list[bool]] = []
        forward_by_index = {item.detail_index: item for item in forwards}
        for detail in group.details:
            old_values = [0.0] * width
            current_values = [0.0] * width
            reference_values = [0.0] * width
            mask_values = [False] * width
            forward_item = forward_by_index.get(detail.index)
            if forward_item is not None:
                count = len(detail.completion_token_ids)
                old_values[:count] = list(detail.token_logprobs_old)
                current_values[:count] = list(forward_item.current_logprobs)
                if include_reference:
                    reference_values[:count] = list(forward_item.reference_logprobs)
                mask_values[:count] = [True] * count
            old_rows.append(old_values)
            current_rows.append(current_values)
            reference_rows.append(reference_values)
            mask_rows.append(mask_values)
        if len(old_rows) != group_size or len(mask_rows) != group_size:
            raise TrainingError("GRPO loss row count disagrees with rollout group size")
        loss_result = compute_grpo_loss_from_logprobs(
            advantages=group.advantage_result.advantages,
            old_logprobs=old_rows,
            current_logprobs=current_rows,
            token_masks=mask_rows,
            reference_logprobs=reference_rows if include_reference else None,
            clip_epsilon=float(cfg.clip_epsilon),
            kl_coef=float(cfg.kl_coef),
            kl_estimator=cfg.kl_estimator,
        )
        grads_acc: dict[str, npt.NDArray[np.float64]] = {
            name: np.zeros_like(value, dtype=np.float64)
            for name, value in self._params.items()
        }
        constraint = (
            TokenConstraint.from_ids(cfg.allowed_token_ids)
            if cfg.allowed_token_ids
            else None
        )
        for forward_item in forwards:
            coefficients = loss_result.dloss_dlogprob[forward_item.detail_index]
            if not any(value != 0.0 for value in coefficients):
                continue
            upstream = np.zeros(forward_item.logits.shape, dtype=np.float64)
            for offset, coefficient in enumerate(coefficients):
                if coefficient == 0.0:
                    continue
                position = forward_item.positions[offset]
                target = forward_item.targets[offset]
                probs = forward_item.current_probs[offset]
                upstream[0, position, :] = coefficient * (-probs)
                upstream[0, position, target] += coefficient
            with self._backend.gradient_context(constraint=constraint) as context:
                gradient = context.backward_from_logits(
                    forward_item.input_ids, upstream
                )
            if self._mode is GRPOTrainingMode.LORA:
                raw = gradient.lora_gradients.get(self._adapter_id)
                if raw is None:
                    raise TrainingError(
                        "M5·3 gradient result omitted the attached GRPO LoRA gradients"
                    )
                parameter_grads: Mapping[str, npt.NDArray[Any]] = raw
            else:
                parameter_grads = gradient.parameter_gradients
            for name in self._params:
                if name not in parameter_grads:
                    raise TrainingError(
                        f"gradient result missing trainable parameter {name!r}"
                    )
                grads_acc[name] = grads_acc[name] + np.asarray(
                    parameter_grads[name], dtype=np.float64
                )
        for name, value in grads_acc.items():
            if not np.all(np.isfinite(value)):
                raise TrainingError(
                    f"GRPO gradient for parameter {name!r} contains non-finite values"
                )
        grad_norm = math.sqrt(
            sum(float(np.sum(value * value)) for value in grads_acc.values())
        )
        if not math.isfinite(grad_norm):
            raise TrainingError("GRPO gradient norm is non-finite")
        clip = cfg.grad_clip_norm
        if clip is not None and grad_norm > clip and grad_norm > 0.0:
            scale = clip / grad_norm
            grads_acc = {
                name: value * scale for name, value in grads_acc.items()
            }
        return loss_result, grads_acc, grad_norm

    def _apply_update(self, grads: Mapping[str, npt.NDArray[np.float64]]) -> None:
        cfg = self._grpo_config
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

    def _record_group_counters(self, group: GRPOPromptGroup) -> None:
        self._rollout_tokens_used += group.rollout_tokens_used
        self._groups_processed += 1
        if group.advantage_result.degenerate:
            self._degenerate_groups += 1
        self._total_rollouts += group.total_attempted
        self._completed_rollouts += group.completed_count
        self._failed_rollouts += group.failed_count
        self._timeout_rollouts += group.timeout_count
        self._empty_rollouts += group.empty_count
        self._total_reward_sum += sum(detail.reward for detail in group.details)

    def run_step(self, step: int, control: TrainingControl) -> TrainingStepReport:
        cfg = self._grpo_config
        snapshot = self._snapshot()
        try:
            prompt = self._select_prompt()
            contract = self._contract_for(prompt=prompt, step=step)
            remaining_budget = (
                cfg.max_rollout_tokens_per_job - self._rollout_tokens_used
            )
            group = sample_rollout_group(
                backend=self._backend,
                contract=contract,
                prompt_text=prompt.prompt,
                prompt_id=prompt.prompt_id,
                verifiers=self._verifiers,
                rng=self._rng,
                allowed_token_ids=cfg.allowed_token_ids or None,
                stop_token_ids=cfg.stop_token_ids,
                degenerate_policy=cfg.degenerate_group_policy,
                advantage_eps=cfg.advantage_eps,
                advantage_zero_tolerance=cfg.advantage_zero_tolerance,
                sampling_timeout_ms=cfg.sampling_timeout_ms,
                remaining_token_budget=remaining_budget,
                abort_check=lambda: control.poll_action() is not None,
            )
        except RolloutCancelledError as exc:
            self._restore_snapshot(snapshot)
            self._cancelled_at_step = step
            raise TrainingCancelledError(
                "GRPO training cancelled during rollout sampling; no partial update applied"
            ) from exc
        except TrainingBudgetExceededError as exc:
            self._restore_snapshot(snapshot)
            if exc.stage == "max_rollout_tokens_per_job":
                self._budget_exhausted_at_step = step
                if exc.actual is not None:
                    self._rollout_tokens_used += max(0, int(exc.actual))
            raise
        except Exception:
            self._restore_snapshot(snapshot)
            raise
        if control.poll_action() is not None:
            self._restore_snapshot(snapshot)
            self._cancelled_at_step = step
            raise TrainingCancelledError(
                "GRPO training cancelled before gradient update; no partial update applied"
            )

        active_details = [detail for detail in group.details if detail.trainable]
        update_skipped = bool(
            group.advantage_result.update_skipped or not active_details
        )
        loss_value = 0.0
        grad_norm = 0.0
        kl_value = 0.0
        active_tokens = 0
        clipped_tokens = 0
        skipped_reason: str | None = None
        if update_skipped:
            skipped_reason = (
                group.advantage_result.degenerate_reason or "no_trainable_tokens"
            )
            self._skipped_updates += 1
        else:
            loss_result, grads, grad_norm = self._compute_rollout_loss_and_grads(
                group=group, active_details=active_details
            )
            loss_value = float(loss_result.total_loss)
            kl_value = float(loss_result.kl_divergence_nats)
            active_tokens = int(loss_result.active_tokens)
            clipped_tokens = int(loss_result.clipped_tokens)
            self._total_active_tokens += active_tokens
            if grad_norm == 0.0:
                skipped_reason = "zero_gradient"
                self._skipped_updates += 1
            else:
                self._apply_update(grads)
                self._write_back()
                if (
                    self._mode is GRPOTrainingMode.LORA
                    and self._backend.base_weights_sha256 != self._base_sha
                ):
                    raise BaseWeightMutationError(
                        "GRPO LoRA update mutated immutable base weights"
                    )
        if self._reference_backend.base_weights_sha256 != self._base_sha:
            raise BaseWeightMutationError(
                "frozen GRPO reference weights changed during training"
            )
        self._record_group_counters(group)
        self._groups.append(
            GRPOStepRecord(
                step=step,
                prompt_id=group.prompt_id,
                group=group,
                loss=loss_value,
                grad_norm=grad_norm,
                kl_divergence_nats=kl_value,
                active_tokens=active_tokens,
                clipped_tokens=clipped_tokens,
                update_skipped=update_skipped or skipped_reason == "zero_gradient",
                skipped_reason=skipped_reason,
                rollout_tokens_used=group.rollout_tokens_used,
            )
        )
        return TrainingStepReport(
            loss=float(loss_value),
            grad_norm=float(grad_norm),
            kl_divergence=float(max(kl_value, 0.0)),
            learning_rate=float(cfg.learning_rate),
            tokens=active_tokens,
        )

    # ------------------------------------------------------------ checkpoint

    def checkpoint_metadata(self) -> Mapping[str, Any]:
        return {
            "loss_definition": GRPO_LOSS_DEFINITION,
            "sequence_axes": list(GRPO_SEQUENCE_AXES),
            "mask_axes": list(GRPO_MASK_AXES),
            "optimizer_state": {
                "name": self._grpo_config.optimizer,
                "learning_rate": float(self._grpo_config.learning_rate),
                "weight_decay": float(self._grpo_config.weight_decay),
                "beta1": float(self._grpo_config.beta1),
                "beta2": float(self._grpo_config.beta2),
                "eps": float(self._grpo_config.eps),
                "momentum": float(self._grpo_config.momentum),
                "step_count": int(self._opt_step),
            },
            "rng_state": _json_safe_rng(self._rng.bit_generator.state),
            "sampler_cursor": {
                "epoch": int(self._epoch),
                "cursor": int(self._cursor),
                "order": [int(value) for value in self._order],
            },
            "resumability_limits": list(GRPO_RESUMABILITY_LIMITS),
            "trainable_parameter_names": [
                f"param.{name}" for name in sorted(self._params)
            ],
            "grpo_mode": self._mode.value,
            "adapter_id": self._adapter_id,
            "job_id": self._job_id,
            "method_id": self._method_id,
            "grpo_state": {
                "variant_id": GRPO_VARIANT_ID,
                "rollout_tokens_used": int(self._rollout_tokens_used),
                "groups_processed": int(self._groups_processed),
                "degenerate_groups": int(self._degenerate_groups),
                "skipped_updates": int(self._skipped_updates),
                "total_rollouts": int(self._total_rollouts),
                "completed_rollouts": int(self._completed_rollouts),
                "failed_rollouts": int(self._failed_rollouts),
                "timeout_rollouts": int(self._timeout_rollouts),
                "empty_rollouts": int(self._empty_rollouts),
                "total_reward_sum": float(self._total_reward_sum),
                "total_active_tokens": int(self._total_active_tokens),
            },
        }

    def capture_tensors(self) -> Mapping[str, npt.NDArray[Any]]:
        tensors: dict[str, npt.NDArray[Any]] = {}
        for name in sorted(self._params):
            tensors[f"param.{name}"] = np.ascontiguousarray(
                self._params[name].astype(self._dtype, copy=False)
            )
        if self._grpo_config.optimizer == "adamw":
            for name in sorted(self._params):
                tensors[f"opt.m.{name}"] = np.ascontiguousarray(self._opt_m[name])
                tensors[f"opt.v.{name}"] = np.ascontiguousarray(self._opt_v[name])
        elif self._grpo_config.momentum > 0.0:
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
        if metadata.get("loss_definition") != GRPO_LOSS_DEFINITION:
            raise TrainingResumeError("checkpoint loss definition mismatch")
        if tuple(metadata.get("sequence_axes", ())) != GRPO_SEQUENCE_AXES:
            raise TrainingResumeError("checkpoint sequence axes mismatch")
        if tuple(metadata.get("mask_axes", ())) != GRPO_MASK_AXES:
            raise TrainingResumeError("checkpoint mask axes mismatch")
        job_state = metadata.get("job_state")
        job_state_map = job_state if isinstance(job_state, Mapping) else {}
        if job_state_map.get("grpo_mode") != self._mode.value:
            raise TrainingResumeError("checkpoint GRPO mode mismatch")
        optimizer_state = metadata.get("optimizer_state")
        if not isinstance(optimizer_state, Mapping):
            raise TrainingResumeError("checkpoint optimizer_state is missing")
        if optimizer_state.get("name") != self._grpo_config.optimizer:
            raise TrainingResumeError("checkpoint optimizer name mismatch")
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
        if self._grpo_config.optimizer == "adamw":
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
        elif self._grpo_config.momentum > 0.0:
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
        if sorted(order) != list(range(len(self._prompts))):
            raise TrainingResumeError(
                "checkpoint sampler order is not a permutation of the dataset prompts"
            )
        if cursor < 0 or cursor > len(order):
            raise TrainingResumeError("checkpoint sampler cursor is out of range")
        grpo_state = job_state_map.get("grpo_state")
        if isinstance(grpo_state, Mapping):
            self._rollout_tokens_used = int(grpo_state.get("rollout_tokens_used", 0))
            self._groups_processed = int(grpo_state.get("groups_processed", 0))
            self._degenerate_groups = int(grpo_state.get("degenerate_groups", 0))
            self._skipped_updates = int(grpo_state.get("skipped_updates", 0))
            self._total_rollouts = int(grpo_state.get("total_rollouts", 0))
            self._completed_rollouts = int(grpo_state.get("completed_rollouts", 0))
            self._failed_rollouts = int(grpo_state.get("failed_rollouts", 0))
            self._timeout_rollouts = int(grpo_state.get("timeout_rollouts", 0))
            self._empty_rollouts = int(grpo_state.get("empty_rollouts", 0))
            self._total_reward_sum = float(grpo_state.get("total_reward_sum", 0.0))
            self._total_active_tokens = int(grpo_state.get("total_active_tokens", 0))
        self._params = restored_params
        self._opt_m = restored_m
        self._opt_v = restored_v
        self._opt_step = int(optimizer_state.get("step_count", 0))
        self._epoch = epoch
        self._cursor = cursor
        self._order = order
        self._write_back()


class GRPOStepRecord(StrictModel):
    """One completed GRPO step with full group/rollout provenance and costs."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return data

    step: int = Field(ge=0)
    prompt_id: str
    group: GRPOPromptGroup
    loss: float
    grad_norm: float = Field(ge=0.0)
    kl_divergence_nats: float = Field(ge=0.0)
    active_tokens: int = Field(ge=0)
    clipped_tokens: int = Field(ge=0)
    update_skipped: bool
    skipped_reason: str | None = None
    rollout_tokens_used: int = Field(ge=0)


class GRPOTrainingSummary(StrictModel):
    """Immutable summary of one GRPO fit invocation."""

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
        ):
            value = result.get(field)
            if isinstance(value, list):
                result[field] = tuple(value)
        return result

    job_id: str
    method_id: str = "grpo"
    variant_id: str = GRPO_VARIANT_ID
    mode: GRPOTrainingMode
    status: TrainingJobStatus
    steps_completed: int = Field(ge=0)
    total_steps: int = Field(ge=1)
    initial_loss: float | None
    final_loss: float | None
    telemetry: tuple[TrainingTelemetryPoint, ...]
    base_weights_sha256: str
    reference_weights_sha256: str
    reference_weights_unchanged: bool
    final_weights_sha256: str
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
    dataset_sha256: str
    loss_definition: str = GRPO_LOSS_DEFINITION
    sequence_axes: tuple[str, ...] = GRPO_SEQUENCE_AXES
    mask_axes: tuple[str, ...] = GRPO_MASK_AXES
    token_axis: str = GRPO_TOKEN_AXIS
    clip_epsilon: float
    kl_coef: float
    kl_estimator: KLEstimator
    kl_applied: bool
    kl_estimator_absent_reason: str | None
    degenerate_group_policy: DegenerateGroupPolicy
    group_size: int = Field(ge=2)
    max_new_tokens: int = Field(ge=1)
    total_groups: int = Field(ge=0)
    degenerate_groups: int = Field(ge=0)
    skipped_updates: int = Field(ge=0)
    total_rollouts: int = Field(ge=0)
    completed_rollouts: int = Field(ge=0)
    failed_rollouts: int = Field(ge=0)
    timeout_rollouts: int = Field(ge=0)
    empty_rollouts: int = Field(ge=0)
    total_rollout_tokens: int = Field(ge=0)
    total_active_tokens: int = Field(ge=0)
    max_rollout_tokens_per_job: int = Field(ge=1)
    mean_rollout_reward: float
    final_checkpoint_sha256: str | None
    detail: str


@dataclass(frozen=True)
class GRPOTrainingOutcome:
    """Full result returned by :meth:`GRPOTrainer.fit`."""

    summary: GRPOTrainingSummary
    telemetry: tuple[TrainingTelemetryPoint, ...]
    artifact: CheckpointArtifact | None
    artifact_contract: ResearchArtifactContract | None
    job_outcome: TrainingJobOutcome
    groups: tuple[GRPOStepRecord, ...]


class GRPOTrainer:
    """Real bounded GRPO trainer on cloned M7·2 artifacts and M5·3 gradients."""

    def __init__(
        self,
        *,
        manager: WeightCheckpointManager,
        base_artifact: CheckpointArtifact,
        verifiers: VerifierRegistry,
        config: GRPOTrainerConfig | None = None,
        runner: TrainingJobRunner | None = None,
        firewall: SplitFirewall | None = None,
    ) -> None:
        if not base_artifact.is_base:
            raise TrainingError(
                "GRPO training requires an immutable read-only M7·2 base artifact"
            )
        manager.verify_base(base_artifact.weights_sha256)
        if not isinstance(verifiers, VerifierRegistry):
            raise TrainingContractError(
                "GRPO trainer requires a VerifierRegistry of allowed reward verifiers"
            )
        self._manager = manager
        self._base_artifact = base_artifact
        self._verifiers = verifiers
        self._config = (
            config if config is not None else GRPOTrainerConfig(learning_rate=1e-2)
        )
        if self._config.mode is GRPOTrainingMode.QLORA:
            QuantizedBackwardGate().require_supported()
        self._architecture = base_artifact.manifest.architecture
        for module in self._config.lora_target_modules:
            LoRAAdapter._module_shape(module, self._architecture)
        self._firewall = firewall
        self._runner = (
            runner
            if runner is not None
            else TrainingJobRunner(
                manager.root / "training",
                envelope=manager.envelope,
            )
        )

    @property
    def manager(self) -> WeightCheckpointManager:
        """Weight checkpoint manager owning immutable base/clones."""

        return self._manager

    @property
    def base_artifact(self) -> CheckpointArtifact:
        """Immutable M7·2 base artifact this trainer reads but never mutates."""

        return self._base_artifact

    @property
    def config(self) -> GRPOTrainerConfig:
        """Declared pinned GRPO config."""

        return self._config

    @property
    def runner(self) -> TrainingJobRunner:
        """Resumable job runner with resource guardrails."""

        return self._runner

    def _validate_dataset(self, dataset: GRPODataset) -> None:
        if not isinstance(dataset, GRPODataset):
            raise TrainingContractError("GRPO training requires a GRPODataset")
        firewall = self._firewall if self._firewall is not None else SplitFirewall()
        dataset.validate_firewall(firewall)
        for prompt in dataset.prompts:
            assert_no_live_desktop_handles(
                prompt.verifier_config, field_name=f"prompt[{prompt.prompt_id}]"
            )
            if prompt.verifier_id not in self._verifiers.verifier_ids:
                raise TrainingContractError(
                    f"prompt {prompt.prompt_id!r} requires unregistered verifier "
                    f"{prompt.verifier_id!r}; available: {list(self._verifiers.verifier_ids)!r}"
                )

    def build_job_spec(
        self,
        dataset: GRPODataset,
        *,
        job_id: str = "grpo-job",
        total_steps: int = 1,
    ) -> TrainingJobSpec:
        """Build the declared workload shape for preflight and checkpoints."""

        if total_steps < 1:
            raise TrainingError("total_steps must be at least 1")
        model_parameters = sum(
            tensor.num_elements for tensor in self._base_artifact.manifest.tensors
        )
        max_prompt_tokens = 0
        from pip_workbenches.training.methods.grpo.rollouts import (
            encode_rollout_prompt,
        )

        for prompt in dataset.prompts:
            encoded = encode_rollout_prompt(prompt.prompt)
            if (
                len(encoded) + self._config.max_new_tokens
                > self._architecture.max_seq_len
            ):
                raise TrainingContractError(
                    f"prompt {prompt.prompt_id!r} ({len(encoded)} tokens) plus "
                    f"max_new_tokens ({self._config.max_new_tokens}) exceeds model "
                    f"max_seq_len {self._architecture.max_seq_len}; silent "
                    "truncation is forbidden"
                )
            max_prompt_tokens = max(max_prompt_tokens, len(encoded))
        context_len = max_prompt_tokens + self._config.max_new_tokens
        if self._config.mode is GRPOTrainingMode.LORA:
            spec = AdapterSpec(
                adapter_id=f"grpo-lora-{job_id}"[:120],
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
        dataset_payload_bytes = len(
            canonical_json(dataset.model_dump(mode="json"))
        )
        return TrainingJobSpec(
            job_id=job_id,
            method_id="grpo",
            kind=TrainingMethodKind.GRPO,
            dataset_sha256=dataset.dataset_sha256,
            code_config_hash=self._config.config_hash(
                architecture=self._architecture,
                base_weights_sha256=self._base_artifact.weights_sha256,
                dataset_sha256=dataset.dataset_sha256,
            ),
            base_weights_sha256=self._base_artifact.weights_sha256,
            loss_definition=GRPO_LOSS_DEFINITION,
            sequence_axes=GRPO_SEQUENCE_AXES,
            mask_axes=GRPO_MASK_AXES,
            resumability_limits=GRPO_RESUMABILITY_LIMITS,
            total_steps=total_steps,
            model_parameters=model_parameters,
            layers=self._architecture.n_layers,
            kv_heads=self._architecture.n_heads,
            head_dim=self._architecture.head_dim,
            hidden_size=self._architecture.d_model,
            vocab_size=self._architecture.vocab_size,
            context_len=context_len,
            dtype=self._architecture.dtype,
            training_mode=TrainingMode.GRPO_TRAINING,
            trainable_parameter_count=trainable_count,
            lora_rank=lora_rank,
            lora_target_projections=lora_targets,
            lora_parameter_count=lora_param_count,
            num_candidates=min(self._config.group_size, 64),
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
        job: _GRPOTrainingJob,
        job_id: str,
        dataset: GRPODataset,
        outcome: TrainingJobOutcome,
    ) -> tuple[CheckpointArtifact, ResearchArtifactContract]:
        resource_usage = self._resource_usage(outcome)
        artifact_id = f"grpo-{self._config.mode.value}-{job_id}"[:180]
        base_metadata = {
            "method": "grpo",
            "variant_id": GRPO_VARIANT_ID,
            "job_id": job_id,
            "dataset_sha256": dataset.dataset_sha256,
            "loss_definition": GRPO_LOSS_DEFINITION,
            "optimizer": self._config.optimizer,
            "learning_rate": str(float(self._config.learning_rate)),
            "clip_epsilon": str(float(self._config.clip_epsilon)),
            "kl_coef": str(float(self._config.kl_coef)),
            "kl_estimator": self._config.kl_estimator.value,
            "steps_completed": str(outcome.steps_completed),
        }
        if self._config.mode is GRPOTrainingMode.LORA:
            adapter = job.backend.adapter(job._adapter_id)
            merged = job.backend.merge_adapter(job._adapter_id)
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
            base_metadata["adapter_digest"] = adapter.digest()
            artifact = self._manager.clone_from_weights(
                self._base_artifact,
                merged.parameters,
                operation=WeightOperation.LORA_BAKE,
                operation_parameters=base_metadata,
                seed=self._config.seed,
                artifact_kind=ArtifactKind.LORA_ADAPTER,
                adapter_scaling=(scaling,),
                resource_usage=resource_usage,
                artifact_id=artifact_id,
                produced_by="pip_workbenches.training.methods.grpo",
            )
        else:
            artifact = self._manager.clone_from_weights(
                self._base_artifact,
                job.backend.parameters,
                operation=WeightOperation.CUSTOM_EDIT,
                operation_parameters=base_metadata,
                seed=self._config.seed,
                artifact_kind=ArtifactKind.WEIGHTS,
                resource_usage=resource_usage,
                artifact_id=artifact_id,
                produced_by="pip_workbenches.training.methods.grpo",
            )
        contract = artifact.to_artifact_contract(
            created_at_ms=artifact.manifest.created_at_ms,
            metadata={
                "training_method": "grpo",
                "grpo_mode": self._config.mode.value,
                "variant_id": GRPO_VARIANT_ID,
                "job_id": job_id,
                "dataset_sha256": dataset.dataset_sha256,
                "loss_definition": GRPO_LOSS_DEFINITION,
                "base_weights_sha256": self._base_artifact.weights_sha256,
            },
            produced_by="pip_workbenches.training.methods.grpo",
        )
        return artifact, contract

    def fit(
        self,
        dataset: GRPODataset,
        *,
        job_id: str = "grpo-job",
        total_steps: int = 1,
        budgets: TrainingBudgets,
        resume_from: Path | str | None = None,
        control: TrainingControl | None = None,
        checkpoint_every_steps: int = 0,
    ) -> GRPOTrainingOutcome:
        """Run bounded GRPO training with rollouts, caps, telemetry and checkpoints."""

        if self._config.mode is GRPOTrainingMode.QLORA:
            QuantizedBackwardGate().require_supported()
        self._validate_dataset(dataset)
        base_before = self._base_artifact.weights_sha256
        self._manager.verify_base(base_before)
        spec = self.build_job_spec(
            dataset=dataset, job_id=job_id, total_steps=total_steps
        )
        job = _GRPOTrainingJob(
            base_artifact=self._base_artifact,
            config=self._architecture,
            grpo_config=self._config,
            prompts=dataset.prompts,
            verifiers=self._verifiers,
            job_id=job_id,
            method_id="grpo",
        )
        try:
            outcome = self._runner.run(
                spec,
                budgets,
                job,
                control=control,
                resume_from=resume_from,
                checkpoint_every_steps=checkpoint_every_steps,
            )
        except TrainingBudgetExceededError as exc:
            if exc.stage != "max_rollout_tokens_per_job":
                raise
            exhausted_step = job._budget_exhausted_at_step or 0
            preflight = self._runner.prepare(spec, budgets)
            checkpoint_ref = None
            try:
                checkpoint_ref = self._runner.save_checkpoint(
                    spec=spec,
                    job=job,
                    completed_steps=exhausted_step,
                    budgets=budgets,
                )
            except TrainingError:
                checkpoint_ref = None
            outcome = TrainingJobOutcome(
                job_id=spec.job_id,
                method_id=spec.method_id,
                status=TrainingJobStatus.BUDGET_EXHAUSTED,
                steps_completed=exhausted_step,
                telemetry=(),
                checkpoint=checkpoint_ref,
                preflight=preflight,
                measured_peak_bytes=0,
                hardware="unmeasured (terminated by rollout token cap)",
                limitations=(
                    "rollout token cap terminated the job before starting the "
                    "next rollout; no partial group update or artifact was published",
                ),
                wall_seconds=0.0,
                budget_stage="max_rollout_tokens_per_job",
                detail=str(exc),
            )
        except TrainingCancelledError:
            if control is None or not (
                control.stop_requested or control.pause_requested
            ):
                raise
            cancelled_step = (
                job._cancelled_at_step
                if job._cancelled_at_step is not None
                else 0
            )
            status = (
                TrainingJobStatus.STOPPED
                if control.stop_requested
                else TrainingJobStatus.PAUSED
            )
            preflight = self._runner.prepare(spec, budgets)
            checkpoint_ref = None
            try:
                checkpoint_ref = self._runner.save_checkpoint(
                    spec=spec,
                    job=job,
                    completed_steps=cancelled_step,
                    budgets=budgets,
                )
            except TrainingError:
                checkpoint_ref = None
            outcome = TrainingJobOutcome(
                job_id=spec.job_id,
                method_id=spec.method_id,
                status=status,
                steps_completed=cancelled_step,
                telemetry=(),
                checkpoint=checkpoint_ref,
                preflight=preflight,
                measured_peak_bytes=0,
                hardware="unmeasured (cancelled before runner completion)",
                limitations=(
                    "cancelled during GRPO rollout sampling or before update; "
                    "no partial update or artifact was published",
                ),
                wall_seconds=0.0,
                budget_stage=None,
                detail=(
                    "cooperative cancellation during GRPO rollout sampling; "
                    "pre-step RNG/cursor restored and atomic checkpoint saved"
                ),
            )
        base_report = self._manager.verify_base(base_before)
        reference_after = job.reference_weights_sha256
        reference_unchanged = reference_after == base_before
        base_unchanged = (
            base_report.passed
            and job.base_weights_sha256 == base_before
            and reference_unchanged
        )
        if not base_unchanged:
            raise BaseWeightMutationError(
                "immutable base or frozen GRPO reference weights changed during training"
            )
        if self._config.mode is GRPOTrainingMode.LORA:
            if job.backend.base_weights_sha256 != base_before:
                raise BaseWeightMutationError(
                    "GRPO LoRA training mutated working backend base weights"
                )
            final_sha = base_before
        else:
            final_sha = job.backend.base_weights_sha256
        artifact: CheckpointArtifact | None = None
        contract: ResearchArtifactContract | None = None
        if outcome.status is TrainingJobStatus.COMPLETED:
            artifact, contract = self._export_artifact(
                job=job,
                job_id=job_id,
                dataset=dataset,
                outcome=outcome,
            )
        losses = [point.loss for point in outcome.telemetry]
        initial_loss = losses[0] if losses else None
        final_loss = losses[-1] if losses else None
        artifact_sha = (
            artifact.weights_sha256
            if artifact is not None
            else (base_before if self._config.mode is GRPOTrainingMode.LORA else final_sha)
        )
        mean_reward = (
            job._total_reward_sum / job._total_rollouts
            if job._total_rollouts > 0
            else 0.0
        )
        summary = GRPOTrainingSummary(
            job_id=job_id,
            method_id="grpo",
            variant_id=GRPO_VARIANT_ID,
            mode=self._config.mode,
            status=outcome.status,
            steps_completed=outcome.steps_completed,
            total_steps=total_steps,
            initial_loss=initial_loss,
            final_loss=final_loss,
            telemetry=outcome.telemetry,
            base_weights_sha256=base_before,
            reference_weights_sha256=reference_after,
            reference_weights_unchanged=reference_unchanged,
            final_weights_sha256=artifact_sha,
            base_weights_unchanged=True,
            artifact_id=artifact.artifact_id if artifact is not None else None,
            artifact_kind=(
                artifact.manifest.artifact_kind if artifact is not None else None
            ),
            artifact_contract_sha256=(
                contract.content_sha256 if contract is not None else None
            ),
            trainable_parameter_names=job.trainable_parameter_names,
            trainable_parameter_count=job.trainable_parameter_count,
            measured_peak_bytes=outcome.measured_peak_bytes,
            planned_peak_bytes=outcome.preflight.plan.committed_bytes,
            planned_disk_bytes=outcome.preflight.total_disk_required_bytes,
            budget_stage=outcome.budget_stage,
            optimizer=self._config.optimizer,
            learning_rate=float(self._config.learning_rate),
            dataset_sha256=dataset.dataset_sha256,
            loss_definition=GRPO_LOSS_DEFINITION,
            sequence_axes=GRPO_SEQUENCE_AXES,
            mask_axes=GRPO_MASK_AXES,
            token_axis=GRPO_TOKEN_AXIS,
            clip_epsilon=float(self._config.clip_epsilon),
            kl_coef=float(self._config.kl_coef),
            kl_estimator=self._config.kl_estimator,
            kl_applied=self._config.kl_coef > 0.0,
            kl_estimator_absent_reason=(
                None
                if self._config.kl_coef > 0.0
                else (
                    "kl_coef=0: frozen-reference KL penalty is absent, so no KL "
                    "estimator is applied and kl_divergence is reported as 0 nats"
                )
            ),
            degenerate_group_policy=self._config.degenerate_group_policy,
            group_size=self._config.group_size,
            max_new_tokens=self._config.max_new_tokens,
            total_groups=job._groups_processed,
            degenerate_groups=job._degenerate_groups,
            skipped_updates=job._skipped_updates,
            total_rollouts=job._total_rollouts,
            completed_rollouts=job._completed_rollouts,
            failed_rollouts=job._failed_rollouts,
            timeout_rollouts=job._timeout_rollouts,
            empty_rollouts=job._empty_rollouts,
            total_rollout_tokens=job._rollout_tokens_used,
            total_active_tokens=job._total_active_tokens,
            max_rollout_tokens_per_job=self._config.max_rollout_tokens_per_job,
            mean_rollout_reward=float(mean_reward),
            final_checkpoint_sha256=(
                outcome.checkpoint.checkpoint.manifest_sha256
                if outcome.checkpoint is not None
                else None
            ),
            detail=outcome.detail,
        )
        return GRPOTrainingOutcome(
            summary=summary,
            telemetry=outcome.telemetry,
            artifact=artifact,
            artifact_contract=contract,
            job_outcome=outcome,
            groups=job.groups,
        )


# ------------------------------------------------------------ plugin seam


@dataclass(frozen=True)
class GRPOMethodRequest:
    """Request object consumed by the registered built-in GRPO method plugin."""

    trainer: GRPOTrainer
    dataset: GRPODataset
    budgets: TrainingBudgets
    job_id: str = "grpo-job"
    total_steps: int = 1
    resume_from: Path | str | None = None
    control: TrainingControl | None = None
    checkpoint_every_steps: int = 0


class GRPOTrainingMethod:
    """Built-in GRPO plugin registered through the public M8·1 registry."""

    def __init__(self) -> None:
        self._spec = TrainingMethodSpec(
            method_id="grpo",
            kind=TrainingMethodKind.GRPO,
            version="1.0",
            title="GRPO verifiable-reward training (LoRA or cloned full-weight)",
            description=(
                "Pinned DeepSeekMath-style GRPO with group-relative advantages, "
                "PPO-clipped importance ratios, optional k3 reference KL, isolated "
                "verifiable-reward rollouts, analytical gradients, hard caps and "
                "immutable base/reference weights."
            ),
            implementation_owner="M8·3",
            implemented=True,
            contract_only=False,
            supports_lora=True,
            supports_full_weight=True,
            requires_reference_model=True,
            requires_reward_verifier=True,
            limits=(
                "QLoRA/quantized backward stays disabled without a verified "
                "quantized-backward runtime/device probe",
                "synthetic isolated verifiable-reward worlds only; zero live desktop "
                "handles in reward endpoints",
                "proxy/editable reward shortcuts are not authoritative; independent "
                "world evaluation rejects reward-hacked candidates",
                "NumPy reference transformer evidence only; not a pretrained model",
            ),
        )

    @property
    def spec(self) -> TrainingMethodSpec:
        """Versioned method declaration."""

        return self._spec

    def run(self, request: Any = None) -> GRPOTrainingOutcome:
        """Execute a :class:`GRPOMethodRequest`."""

        if not isinstance(request, GRPOMethodRequest):
            raise TrainingContractError(
                "grpo method plugin requires a GRPOMethodRequest"
            )
        return request.trainer.fit(
            request.dataset,
            job_id=request.job_id,
            total_steps=request.total_steps,
            budgets=request.budgets,
            resume_from=request.resume_from,
            control=request.control,
            checkpoint_every_steps=request.checkpoint_every_steps,
        )


def build_grpo_training_method() -> GRPOTrainingMethod:
    """Construct a fresh built-in GRPO method plugin."""

    return GRPOTrainingMethod()


def register_grpo_method() -> GRPOTrainingMethod:
    """Register built-in GRPO method once (idempotent helper)."""

    shared = shared_training_method_registry()
    if "grpo" in shared:
        plugin = shared.get("grpo")
        if isinstance(plugin, GRPOTrainingMethod):
            return plugin
        raise TrainingContractError(
            "a different plugin is already registered under method id 'grpo'"
        )
    plugin = build_grpo_training_method()
    registered = register_training_method(plugin)
    return registered if isinstance(registered, GRPOTrainingMethod) else plugin


__all__ = [
    "GRPO_LOSS_DEFINITION",
    "GRPO_MASK_AXES",
    "GRPO_RESUMABILITY_LIMITS",
    "GRPO_SEQUENCE_AXES",
    "GRPO_TOKEN_AXIS",
    "GRPO_VARIANT_ID",
    "GRPOMethodRequest",
    "GRPOStepRecord",
    "GRPOTrainer",
    "GRPOTrainerConfig",
    "GRPOTrainingMethod",
    "GRPOTrainingMode",
    "GRPOTrainingOutcome",
    "GRPOTrainingSummary",
    "build_grpo_training_method",
    "register_grpo_method",
]
