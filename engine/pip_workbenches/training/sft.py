"""Real SFT / LoRA trainer on the M5·3 reference transformer (M8·1).

The trainer performs genuine analytical reverse-mode gradient updates through
M5·3 :class:`GradientContext` with a real AdamW/SGD optimizer. Supported modes:

* ``lora`` — updates real LoRA A/B matrices; base weights remain byte-identical.
* ``full_clone`` — updates a cloned M7·2 checkpoint backend; immutable base
  checkpoint files remain byte-identical.
* ``qlora`` — always fails closed with
  :class:`QuantizedBackwardUnsupportedError` because no verified quantized
  backward runtime/device probe exists (inference quantization is insufficient).

Supervised loss is masked cross-entropy over response tokens only; prompt,
assistant-prefix and padding positions have ``mask == 0`` and contribute no loss
or gradient.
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
    BYTE_TOKENIZER,
    AdapterSpec,
    ByteTokenizer,
    ChatMessage,
    GradientResult,
    LoRAAdapter,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    create_lora_adapter,
    encode_chat,
)
from pip_workbenches.training.contracts import (
    TrainingMethodKind,
    TrainingMethodSpec,
    register_training_method,
    shared_training_method_registry,
)
from pip_workbenches.training.datasets import SFTDataset, SFTExample
from pip_workbenches.training.errors import (
    BaseWeightMutationError,
    QuantizedBackwardUnsupportedError,
    TrainingContractError,
    TrainingError,
    TrainingResumeError,
)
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
from pip_workbenches.training.telemetry import TrainingTelemetryPoint
from pip_workbenches.weights.checkpoint_manager import CheckpointArtifact, WeightCheckpointManager
from pip_workbenches.weights.manifest import (
    AdapterScalingRecord,
    ResourceUsage,
    WeightOperation,
)

SFT_LOSS_DEFINITION: Final = "masked_cross_entropy_response_tokens_only"
SFT_SEQUENCE_AXES: Final = ("batch", "sequence")
SFT_MASK_AXES: Final = ("batch", "sequence")
SFT_RESUMABILITY_LIMITS: Final = (
    "Resume requires identical dataset canonical SHA-256, base weights SHA-256, "
    "loss definition, optimizer/learning-rate config and model architecture.",
    "Checkpoint tensors and optimizer moments are exact for the declared NumPy "
    "dtype; cross-dtype or cross-runtime resume is not claimed.",
    "RNG state is resumable only for NumPy PCG64 via bit_generator.state JSON.",
    "Sampler cursor resumes the recorded epoch/cursor/order; dataset mutation or "
    "reordering is rejected by the dataset content hash.",
    "PAUSED/STOPPED/BUDGET_EXHAUSTED runs keep the last atomic checkpoint; partial "
    "weight artifacts are not exported until a run completes.",
)
_OPAQUE_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,199}$"


class SFTMode(StrEnum):
    """SFT target mode."""

    LORA = "lora"
    FULL_CLONE = "full_clone"
    QLORA = "qlora"


@dataclass(frozen=True)
class QuantizedBackwardProbe:
    """Honest result of a local quantized-backward runtime/device probe."""

    runtime: str
    device: str
    supports_quantized_backward: bool
    reason: str


class QuantizedBackwardGate:
    """Fail-closed gate for QLoRA / quantized backward training."""

    def probe(self) -> QuantizedBackwardProbe:
        """Probe the actual local runtime; NumPy has no quantized backward kernel."""

        return QuantizedBackwardProbe(
            runtime="reference_numpy",
            device="cpu",
            supports_quantized_backward=False,
            reason=(
                "no verified quantized backward runtime/device is available for the "
                "NumPy reference transformer; inference-only quantization is "
                "insufficient and QLoRA kernels are not implemented on this host"
            ),
        )

    def require_supported(self) -> QuantizedBackwardProbe:
        """Return the probe only when quantized backward is truly supported."""

        probe = self.probe()
        if not probe.supports_quantized_backward:
            raise QuantizedBackwardUnsupportedError(probe.reason)
        raise QuantizedBackwardUnsupportedError(
            "runtime probe reported quantized backward support but no quantized "
            "training path is implemented for the reference transformer"
        )


class SFTConfig(StrictModel):
    """Declared SFT optimizer, masking and LoRA configuration."""

    learning_rate: float = Field(ge=0.0, le=10.0)
    weight_decay: float = Field(default=0.0, ge=0.0, le=10.0)
    optimizer: Literal["adamw", "sgd"] = "adamw"
    beta1: float = Field(default=0.9, ge=0.0, lt=1.0)
    beta2: float = Field(default=0.999, ge=0.0, lt=1.0)
    eps: float = Field(default=1e-8, gt=0.0, le=1e-1)
    momentum: float = Field(default=0.0, ge=0.0, lt=1.0)
    grad_clip_norm: float | None = Field(default=None, gt=0.0)
    mode: SFTMode = SFTMode.LORA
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
    loss_definition: Literal["masked_cross_entropy_response_tokens_only"] = (
        SFT_LOSS_DEFINITION
    )

    @model_validator(mode="after")
    def _valid_target_modules(self) -> SFTConfig:
        if not self.lora_target_modules:
            raise ValueError("lora_target_modules must not be empty")
        if len(set(self.lora_target_modules)) != len(self.lora_target_modules):
            raise ValueError("lora_target_modules must not contain duplicates")
        return self

    def config_hash(
        self,
        *,
        architecture: ReferenceTransformerConfig,
        base_weights_sha256: str,
        dataset_sha256: str,
    ) -> str:
        """Canonical code/config hash pinned in checkpoints and job specs."""

        payload = {
            "sft_config": self.model_dump(mode="json"),
            "architecture": architecture.model_dump(mode="json"),
            "base_weights_sha256": base_weights_sha256,
            "dataset_sha256": dataset_sha256,
            "loss_definition": SFT_LOSS_DEFINITION,
            "sequence_axes": list(SFT_SEQUENCE_AXES),
            "mask_axes": list(SFT_MASK_AXES),
        }
        return hashlib.sha256(canonical_json(payload)).hexdigest()


@dataclass(frozen=True)
class TokenizedSFTExample:
    """Exact next-token inputs/targets plus response-only supervision mask."""

    example_id: str
    input_ids: npt.NDArray[np.int64]
    target_ids: npt.NDArray[np.int64]
    loss_mask: npt.NDArray[np.bool_]
    prompt_token_count: int
    supervised_token_count: int


@dataclass(frozen=True)
class MaskedSFTBatch:
    """A padded batch with explicit response-only loss mask."""

    example_ids: tuple[str, ...]
    input_ids: npt.NDArray[np.int64]
    target_ids: npt.NDArray[np.int64]
    loss_mask: npt.NDArray[np.bool_]
    active_token_count: int


def tokenize_sft_example(
    example: SFTExample,
    *,
    max_seq_len: int,
    tokenizer: ByteTokenizer = BYTE_TOKENIZER,
) -> TokenizedSFTExample:
    """Tokenize one SFT example with ``mask == 1`` only on response tokens."""

    messages: list[ChatMessage] = []
    if example.system_prompt:
        messages.append(ChatMessage(role="system", content=example.system_prompt))
    messages.append(ChatMessage(role="user", content=example.prompt))
    prompt_encoding = encode_chat(tuple(messages), tokenizer=tokenizer)
    response_ids = list(tokenizer.encode(example.response))
    full_ids = [
        *list(prompt_encoding.token_ids),
        int(tokenizer.assistant_token_id),
        *response_ids,
        int(tokenizer.end_token_id),
    ]
    if len(full_ids) > max_seq_len:
        raise TrainingError(
            f"SFT example {example.example_id!r} has {len(full_ids)} tokens which "
            f"exceeds max_seq_len {max_seq_len}; silent truncation is forbidden"
        )
    input_ids = np.asarray(full_ids[:-1], dtype=np.int64)
    target_ids = np.asarray(full_ids[1:], dtype=np.int64)
    mask = np.zeros(len(input_ids), dtype=np.bool_)
    # The assistant marker is part of the prompt; supervision begins at the
    # position predicting the first response token and includes the END token.
    supervised_start = len(prompt_encoding.token_ids)
    mask[supervised_start:] = True
    supervised_count = int(np.sum(mask))
    if supervised_count != len(response_ids) + 1:
        raise TrainingError("supervised response token mask did not align exactly")
    return TokenizedSFTExample(
        example_id=example.example_id,
        input_ids=input_ids,
        target_ids=target_ids,
        loss_mask=mask,
        prompt_token_count=len(prompt_encoding.token_ids),
        supervised_token_count=supervised_count,
    )


def collate_sft_examples(
    examples: Sequence[TokenizedSFTExample],
) -> MaskedSFTBatch:
    """Right-pad variable-length examples with pad mask ``False``."""

    if not examples:
        raise TrainingError("cannot collate an empty SFT batch")
    max_len = max(int(example.input_ids.shape[0]) for example in examples)
    batch_size = len(examples)
    input_ids = np.zeros((batch_size, max_len), dtype=np.int64)
    target_ids = np.zeros((batch_size, max_len), dtype=np.int64)
    loss_mask = np.zeros((batch_size, max_len), dtype=np.bool_)
    for row, example in enumerate(examples):
        length = int(example.input_ids.shape[0])
        input_ids[row, :length] = example.input_ids
        target_ids[row, :length] = example.target_ids
        loss_mask[row, :length] = example.loss_mask
    active = int(np.sum(loss_mask))
    if active == 0:
        raise TrainingError("SFT batch mask selects zero supervised positions")
    return MaskedSFTBatch(
        example_ids=tuple(example.example_id for example in examples),
        input_ids=input_ids,
        target_ids=target_ids,
        loss_mask=loss_mask,
        active_token_count=active,
    )


def compute_masked_cross_entropy_loss(
    backend: ReferenceTransformer,
    batch: MaskedSFTBatch,
) -> float:
    """Independent forward-only masked cross-entropy loss for verification."""

    logits = np.asarray(backend.forward(batch.input_ids).raw_logits, dtype=np.float64)
    max_logits = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - max_logits
    exp_logits = np.exp(shifted)
    log_z = max_logits[:, :, 0] + np.log(np.sum(exp_logits, axis=-1))
    gathered = np.take_along_axis(
        logits, batch.target_ids[:, :, None], axis=-1
    )[:, :, 0]
    per_position = (log_z - gathered) * batch.loss_mask
    return float(np.sum(per_position) / int(np.sum(batch.loss_mask)))


def compute_masked_cross_entropy_gradient(
    backend: ReferenceTransformer,
    batch: MaskedSFTBatch,
) -> GradientResult:
    """Analytical masked cross-entropy gradient through M5·3 GradientContext."""

    with backend.gradient_context() as context:
        return context.backward_cross_entropy(
            batch.input_ids,
            batch.target_ids,
            position_mask=batch.loss_mask,
        )


def mask_sensitivity_probe(
    backend: ReferenceTransformer,
    batch: MaskedSFTBatch,
    *,
    perturbed_target_ids: npt.NDArray[np.int64],
) -> float:
    """Loss difference when unsupervised/padded target ids are perturbed.

    A correct response-only mask makes this exactly zero because masked
    positions never contribute to loss or gradients.
    """

    original = compute_masked_cross_entropy_loss(backend, batch)
    probe_batch = MaskedSFTBatch(
        example_ids=batch.example_ids,
        input_ids=batch.input_ids,
        target_ids=perturbed_target_ids,
        loss_mask=batch.loss_mask,
        active_token_count=batch.active_token_count,
    )
    perturbed = compute_masked_cross_entropy_loss(backend, probe_batch)
    return abs(original - perturbed)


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


class _SFTTrainingJob(TrainingJob):
    """Checkpointable real SFT job state over one cloned/adapted backend."""

    def __init__(
        self,
        *,
        base_artifact: CheckpointArtifact,
        config: ReferenceTransformerConfig,
        sft_config: SFTConfig,
        tokenized: Sequence[TokenizedSFTExample],
        job_id: str,
        method_id: str,
    ) -> None:
        self._base_artifact = base_artifact
        self._config = config
        self._sft_config = sft_config
        self._tokenized = tuple(tokenized)
        self._job_id = job_id
        self._method_id = method_id
        self._base_sha = base_artifact.weights_sha256
        self._backend = base_artifact.load_backend()
        self._mode = sft_config.mode
        if self._mode is SFTMode.QLORA:
            QuantizedBackwardGate().require_supported()
        self._adapter_id = f"sft-lora-{job_id}"[:120]
        self._adapter_spec: AdapterSpec | None = None
        self._params: dict[str, npt.NDArray[np.float64]] = {}
        self._opt_m: dict[str, npt.NDArray[np.float64]] = {}
        self._opt_v: dict[str, npt.NDArray[np.float64]] = {}
        self._opt_step = 0
        self._rng = np.random.default_rng([sft_config.seed, 0])
        self._epoch = 0
        self._cursor = 0
        self._order = self._new_order()
        self._dtype = config.np_dtype
        if self._mode is SFTMode.LORA:
            spec = AdapterSpec(
                adapter_id=self._adapter_id,
                rank=sft_config.lora_rank,
                alpha=sft_config.lora_alpha,
                target_modules=sft_config.lora_target_modules,
                seed=sft_config.lora_seed,
                b_init_scale=sft_config.b_init_scale,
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

    def _new_order(self) -> list[int]:
        count = len(self._tokenized)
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
    def trainable_parameter_names(self) -> tuple[str, ...]:
        """Sorted parameter names updated by the optimizer."""

        return tuple(sorted(self._params))

    def _write_back(self) -> None:
        if self._mode is SFTMode.LORA:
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
                    "LoRA update mutated base weights on the working backend"
                )
        else:
            self._backend.apply_weight_overrides(
                {
                    key: np.asarray(value, dtype=self._dtype)
                    for key, value in self._params.items()
                }
            )

    def run_step(self, step: int, control: TrainingControl) -> TrainingStepReport:
        if self._cursor >= len(self._order):
            self._epoch += 1
            self._cursor = 0
            self._order = self._new_order()
        batch_size = min(self._sft_config.batch_size, len(self._tokenized))
        indices: list[int] = []
        for _ in range(batch_size):
            if self._cursor >= len(self._order):
                self._epoch += 1
                self._cursor = 0
                self._order = self._new_order()
            indices.append(self._order[self._cursor])
            self._cursor += 1
        batch = collate_sft_examples([self._tokenized[index] for index in indices])
        gradient = compute_masked_cross_entropy_gradient(self._backend, batch)
        if self._mode is SFTMode.LORA:
            raw_grads = gradient.lora_gradients.get(self._adapter_id)
            if raw_grads is None:
                raise TrainingError(
                    "M5·3 gradient result omitted the attached LoRA adapter gradients"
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
        grad_norm = math.sqrt(
            sum(float(np.sum(grads[name] ** 2)) for name in self._params)
        )
        clip = self._sft_config.grad_clip_norm
        if clip is not None and grad_norm > clip and grad_norm > 0.0:
            scale = clip / grad_norm
            grads = {name: value * scale for name, value in grads.items()}
        self._apply_update(grads)
        self._write_back()
        return TrainingStepReport(
            loss=float(gradient.loss),
            grad_norm=float(grad_norm),
            kl_divergence=0.0,
            learning_rate=float(self._sft_config.learning_rate),
            tokens=batch.active_token_count,
        )

    def _apply_update(self, grads: Mapping[str, npt.NDArray[np.float64]]) -> None:
        cfg = self._sft_config
        lr = float(cfg.learning_rate)
        if cfg.optimizer == "adamw":
            self._opt_step += 1
            bias1 = 1.0 - cfg.beta1**self._opt_step
            bias2 = 1.0 - cfg.beta2**self._opt_step
            for name in self._params:
                grad = grads[name]
                m = self._opt_m[name]
                v = self._opt_v[name]
                m = cfg.beta1 * m + (1.0 - cfg.beta1) * grad
                v = cfg.beta2 * v + (1.0 - cfg.beta2) * (grad * grad)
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
            "loss_definition": SFT_LOSS_DEFINITION,
            "sequence_axes": list(SFT_SEQUENCE_AXES),
            "mask_axes": list(SFT_MASK_AXES),
            "optimizer_state": {
                "name": self._sft_config.optimizer,
                "learning_rate": float(self._sft_config.learning_rate),
                "weight_decay": float(self._sft_config.weight_decay),
                "beta1": float(self._sft_config.beta1),
                "beta2": float(self._sft_config.beta2),
                "eps": float(self._sft_config.eps),
                "momentum": float(self._sft_config.momentum),
                "step_count": int(self._opt_step),
            },
            "rng_state": _json_safe_rng(self._rng.bit_generator.state),
            "sampler_cursor": {
                "epoch": int(self._epoch),
                "cursor": int(self._cursor),
                "order": [int(value) for value in self._order],
            },
            "resumability_limits": list(SFT_RESUMABILITY_LIMITS),
            "trainable_parameter_names": [
                f"param.{name}" for name in sorted(self._params)
            ],
            "sft_mode": self._mode.value,
            "adapter_id": self._adapter_id,
            "job_id": self._job_id,
            "method_id": self._method_id,
        }

    def capture_tensors(self) -> Mapping[str, npt.NDArray[Any]]:
        tensors: dict[str, npt.NDArray[Any]] = {}
        for name in sorted(self._params):
            tensors[f"param.{name}"] = np.ascontiguousarray(
                self._params[name].astype(self._dtype, copy=False)
            )
        if self._sft_config.optimizer == "adamw":
            for name in sorted(self._params):
                tensors[f"opt.m.{name}"] = np.ascontiguousarray(self._opt_m[name])
                tensors[f"opt.v.{name}"] = np.ascontiguousarray(self._opt_v[name])
        elif self._sft_config.momentum > 0.0:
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
        if metadata.get("loss_definition") != SFT_LOSS_DEFINITION:
            raise TrainingResumeError("checkpoint loss definition mismatch")
        if tuple(metadata.get("sequence_axes", ())) != SFT_SEQUENCE_AXES:
            raise TrainingResumeError("checkpoint sequence axes mismatch")
        if tuple(metadata.get("mask_axes", ())) != SFT_MASK_AXES:
            raise TrainingResumeError("checkpoint mask axes mismatch")
        optimizer_state = metadata.get("optimizer_state")
        if not isinstance(optimizer_state, Mapping):
            raise TrainingResumeError("checkpoint optimizer_state is missing")
        if optimizer_state.get("name") != self._sft_config.optimizer:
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
        if self._sft_config.optimizer == "adamw":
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
        elif self._sft_config.momentum > 0.0:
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
        if sorted(order) != list(range(len(self._tokenized))):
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


class SFTTrainingSummary(StrictModel):
    """Immutable summary of one SFT fit invocation."""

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
    method_id: str
    mode: SFTMode
    status: TrainingJobStatus
    steps_completed: int = Field(ge=0)
    total_steps: int = Field(ge=1)
    initial_loss: float | None
    final_loss: float | None
    loss_decreased: bool
    telemetry: tuple[TrainingTelemetryPoint, ...]
    base_weights_sha256: str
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
    loss_definition: str
    sequence_axes: tuple[str, ...]
    mask_axes: tuple[str, ...]
    final_checkpoint_sha256: str | None
    detail: str


@dataclass(frozen=True)
class SFTTrainingOutcome:
    """Full result returned by :meth:`SFTTrainer.fit`."""

    summary: SFTTrainingSummary
    telemetry: tuple[TrainingTelemetryPoint, ...]
    artifact: CheckpointArtifact | None
    artifact_contract: ResearchArtifactContract | None
    job_outcome: TrainingJobOutcome


class SFTTrainer:
    """Real SFT/LoRA trainer on cloned M7·2 artifacts and M5·3 gradients."""

    def __init__(
        self,
        *,
        manager: WeightCheckpointManager,
        base_artifact: CheckpointArtifact,
        config: SFTConfig | None = None,
        runner: TrainingJobRunner | None = None,
    ) -> None:
        if not base_artifact.is_base:
            raise TrainingError(
                "SFT training requires an immutable read-only M7·2 base artifact"
            )
        manager.verify_base(base_artifact.weights_sha256)
        self._manager = manager
        self._base_artifact = base_artifact
        self._config = config if config is not None else SFTConfig(learning_rate=1e-3)
        if self._config.mode is SFTMode.QLORA:
            QuantizedBackwardGate().require_supported()
        self._architecture = base_artifact.manifest.architecture
        for module in self._config.lora_target_modules:
            LoRAAdapter._module_shape(module, self._architecture)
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
    def config(self) -> SFTConfig:
        """Declared SFT config."""

        return self._config

    @property
    def runner(self) -> TrainingJobRunner:
        """Resumable job runner with resource guardrails."""

        return self._runner

    def tokenize_dataset(
        self, dataset: SFTDataset
    ) -> tuple[TokenizedSFTExample, ...]:
        """Tokenize every example with exact response-only masks."""

        return tuple(
            tokenize_sft_example(
                example,
                max_seq_len=self._architecture.max_seq_len,
            )
            for example in dataset.examples
        )

    def build_job_spec(
        self,
        dataset: SFTDataset,
        *,
        job_id: str = "sft-job",
        total_steps: int = 1,
    ) -> TrainingJobSpec:
        """Build the declared workload shape for preflight and checkpoints."""

        if self._config.mode is SFTMode.QLORA:
            QuantizedBackwardGate().require_supported()
        tokenized = self.tokenize_dataset(dataset)
        model_parameters = sum(
            tensor.num_elements for tensor in self._base_artifact.manifest.tensors
        )
        if total_steps < 1:
            raise TrainingError("total_steps must be at least 1")
        max_len = max(int(item.input_ids.shape[0]) for item in tokenized)
        if self._config.mode is SFTMode.LORA:
            spec = AdapterSpec(
                adapter_id=f"sft-lora-{job_id}"[:120],
                rank=self._config.lora_rank,
                alpha=self._config.lora_alpha,
                target_modules=self._config.lora_target_modules,
                seed=self._config.lora_seed,
                b_init_scale=self._config.b_init_scale,
                dtype=self._architecture.dtype,
            )
            adapter = create_lora_adapter(spec, self._architecture)
            trainable_count = adapter.trainable_parameter_count
            training_mode = TrainingMode.LORA_TRAINING
            lora_rank = self._config.lora_rank
            lora_targets = len(self._config.lora_target_modules) * self._architecture.n_layers
            lora_param_count = trainable_count
        else:
            trainable_count = model_parameters
            training_mode = TrainingMode.FULL_TRAINING
            lora_rank = 0
            lora_targets = 0
            lora_param_count = None
        dataset_payload_bytes = len(
            canonical_json(dataset.model_dump(mode="json"))
        )
        return TrainingJobSpec(
            job_id=job_id,
            method_id="sft",
            kind=TrainingMethodKind.SFT,
            dataset_sha256=dataset.dataset_sha256,
            code_config_hash=self._config.config_hash(
                architecture=self._architecture,
                base_weights_sha256=self._base_artifact.weights_sha256,
                dataset_sha256=dataset.dataset_sha256,
            ),
            base_weights_sha256=self._base_artifact.weights_sha256,
            loss_definition=SFT_LOSS_DEFINITION,
            sequence_axes=SFT_SEQUENCE_AXES,
            mask_axes=SFT_MASK_AXES,
            resumability_limits=SFT_RESUMABILITY_LIMITS,
            total_steps=total_steps,
            model_parameters=model_parameters,
            layers=self._architecture.n_layers,
            kv_heads=self._architecture.n_heads,
            head_dim=self._architecture.head_dim,
            hidden_size=self._architecture.d_model,
            vocab_size=self._architecture.vocab_size,
            context_len=max_len,
            dtype=self._architecture.dtype,
            training_mode=training_mode,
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
        job: _SFTTrainingJob,
        job_id: str,
        dataset: SFTDataset,
        outcome: TrainingJobOutcome,
    ) -> tuple[CheckpointArtifact, ResearchArtifactContract]:
        resource_usage = self._resource_usage(outcome)
        artifact_id = f"sft-{self._config.mode.value}-{job_id}"[:180]
        if self._config.mode is SFTMode.LORA:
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
            artifact = self._manager.clone_from_weights(
                self._base_artifact,
                merged.parameters,
                operation=WeightOperation.LORA_BAKE,
                operation_parameters={
                    "method": "sft",
                    "mode": self._config.mode.value,
                    "job_id": job_id,
                    "dataset_sha256": dataset.dataset_sha256,
                    "loss_definition": SFT_LOSS_DEFINITION,
                    "optimizer": self._config.optimizer,
                    "learning_rate": float(self._config.learning_rate),
                    "steps_completed": outcome.steps_completed,
                    "adapter_digest": adapter.digest(),
                },
                seed=self._config.seed,
                artifact_kind=ArtifactKind.LORA_ADAPTER,
                adapter_scaling=(scaling,),
                resource_usage=resource_usage,
                artifact_id=artifact_id,
                produced_by="pip_workbenches.training.sft",
            )
        else:
            artifact = self._manager.clone_from_weights(
                self._base_artifact,
                job.backend.parameters,
                operation=WeightOperation.CUSTOM_EDIT,
                operation_parameters={
                    "method": "sft",
                    "mode": self._config.mode.value,
                    "job_id": job_id,
                    "dataset_sha256": dataset.dataset_sha256,
                    "loss_definition": SFT_LOSS_DEFINITION,
                    "optimizer": self._config.optimizer,
                    "learning_rate": float(self._config.learning_rate),
                    "steps_completed": outcome.steps_completed,
                },
                seed=self._config.seed,
                artifact_kind=ArtifactKind.WEIGHTS,
                resource_usage=resource_usage,
                artifact_id=artifact_id,
                produced_by="pip_workbenches.training.sft",
            )
        contract = artifact.to_artifact_contract(
            created_at_ms=artifact.manifest.created_at_ms,
            metadata={
                "training_method": "sft",
                "sft_mode": self._config.mode.value,
                "job_id": job_id,
                "dataset_sha256": dataset.dataset_sha256,
                "loss_definition": SFT_LOSS_DEFINITION,
                "base_weights_sha256": self._base_artifact.weights_sha256,
            },
            produced_by="pip_workbenches.training.sft",
        )
        return artifact, contract

    def fit(
        self,
        dataset: SFTDataset,
        *,
        job_id: str = "sft-job",
        total_steps: int = 1,
        budgets: TrainingBudgets,
        resume_from: Path | str | None = None,
        control: TrainingControl | None = None,
        checkpoint_every_steps: int = 0,
    ) -> SFTTrainingOutcome:
        """Run bounded SFT/LoRA training with masks, telemetry and checkpoints."""

        if self._config.mode is SFTMode.QLORA:
            QuantizedBackwardGate().require_supported()
        dataset.validate_firewall()
        base_before = self._base_artifact.weights_sha256
        self._manager.verify_base(base_before)
        tokenized = self.tokenize_dataset(dataset)
        spec = self.build_job_spec(
            dataset=dataset, job_id=job_id, total_steps=total_steps
        )
        job = _SFTTrainingJob(
            base_artifact=self._base_artifact,
            config=self._architecture,
            sft_config=self._config,
            tokenized=tokenized,
            job_id=job_id,
            method_id="sft",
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
        base_unchanged = (
            base_report.passed and job.base_weights_sha256 == base_before
        )
        if not base_unchanged:
            raise BaseWeightMutationError(
                "immutable base checkpoint changed during SFT training"
            )
        if self._config.mode is SFTMode.LORA:
            if job.backend.base_weights_sha256 != base_before:
                raise BaseWeightMutationError(
                    "LoRA training mutated working backend base weights"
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
        loss_decreased = bool(
            initial_loss is not None
            and final_loss is not None
            and final_loss < initial_loss
        )
        artifact_sha = artifact.weights_sha256 if artifact is not None else (
            base_before if self._config.mode is SFTMode.LORA else final_sha
        )
        summary = SFTTrainingSummary(
            job_id=job_id,
            method_id="sft",
            mode=self._config.mode,
            status=outcome.status,
            steps_completed=outcome.steps_completed,
            total_steps=total_steps,
            initial_loss=initial_loss,
            final_loss=final_loss,
            loss_decreased=loss_decreased,
            telemetry=outcome.telemetry,
            base_weights_sha256=base_before,
            final_weights_sha256=artifact_sha,
            base_weights_unchanged=True,
            artifact_id=artifact.artifact_id if artifact is not None else None,
            artifact_kind=artifact.manifest.artifact_kind if artifact is not None else None,
            artifact_contract_sha256=(
                contract.content_sha256 if contract is not None else None
            ),
            trainable_parameter_names=job.trainable_parameter_names,
            trainable_parameter_count=sum(
                int(value.size) for value in job._params.values()
            ),
            measured_peak_bytes=outcome.measured_peak_bytes,
            planned_peak_bytes=outcome.preflight.plan.committed_bytes,
            planned_disk_bytes=outcome.preflight.total_disk_required_bytes,
            budget_stage=outcome.budget_stage,
            optimizer=self._config.optimizer,
            learning_rate=float(self._config.learning_rate),
            dataset_sha256=dataset.dataset_sha256,
            loss_definition=SFT_LOSS_DEFINITION,
            sequence_axes=SFT_SEQUENCE_AXES,
            mask_axes=SFT_MASK_AXES,
            final_checkpoint_sha256=(
                outcome.checkpoint.checkpoint.manifest_sha256
                if outcome.checkpoint is not None
                else None
            ),
            detail=outcome.detail,
        )
        return SFTTrainingOutcome(
            summary=summary,
            telemetry=outcome.telemetry,
            artifact=artifact,
            artifact_contract=contract,
            job_outcome=outcome,
        )


# ------------------------------------------------------------ plugin seam


@dataclass(frozen=True)
class SFTMethodRequest:
    """Request object consumed by the registered built-in SFT method plugin."""

    trainer: SFTTrainer
    dataset: SFTDataset
    budgets: TrainingBudgets
    job_id: str = "sft-job"
    total_steps: int = 1
    resume_from: Path | str | None = None
    control: TrainingControl | None = None
    checkpoint_every_steps: int = 0


class SFTTrainingMethod:
    """Built-in SFT plugin registered through the public M8·1 registry."""

    def __init__(self) -> None:
        self._spec = TrainingMethodSpec(
            method_id="sft",
            kind=TrainingMethodKind.SFT,
            version="1.0",
            title="Supervised fine-tuning (LoRA or cloned full-weight)",
            description=(
                "Masked response-only cross-entropy SFT on M5·3 reference "
                "transformer gradients with real AdamW/SGD optimizer, budget "
                "guardrails, checkpoints and immutable base weights."
            ),
            implementation_owner="M8·1",
            implemented=True,
            contract_only=False,
            supports_lora=True,
            supports_full_weight=True,
            requires_reference_model=False,
            requires_reward_verifier=False,
            limits=(
                "QLoRA/quantized backward is disabled without a verified compatible "
                "quantized-backward runtime/device probe",
                "NumPy reference transformer evidence only; not a pretrained model",
                "No silent sequence truncation; examples exceeding max_seq_len fail",
            ),
        )

    @property
    def spec(self) -> TrainingMethodSpec:
        """Versioned method declaration."""

        return self._spec

    def run(self, request: Any = None) -> SFTTrainingOutcome:
        """Execute an :class:`SFTMethodRequest`."""

        if not isinstance(request, SFTMethodRequest):
            raise TrainingContractError(
                "sft method plugin requires an SFTMethodRequest"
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


def build_sft_training_method() -> SFTTrainingMethod:
    """Construct a fresh built-in SFT method plugin."""

    return SFTTrainingMethod()


def register_sft_method() -> SFTTrainingMethod:
    """Register built-in SFT method once (idempotent helper)."""

    shared = shared_training_method_registry()
    if "sft" in shared:
        plugin = shared.get("sft")
        if isinstance(plugin, SFTTrainingMethod):
            return plugin
        raise TrainingContractError(
            "a different plugin is already registered under method id 'sft'"
        )
    plugin = build_sft_training_method()
    registered = register_training_method(plugin)
    return registered if isinstance(registered, SFTTrainingMethod) else plugin


__all__ = [
    "SFT_LOSS_DEFINITION",
    "SFT_MASK_AXES",
    "SFT_RESUMABILITY_LIMITS",
    "SFT_SEQUENCE_AXES",
    "MaskedSFTBatch",
    "QuantizedBackwardGate",
    "QuantizedBackwardProbe",
    "SFTConfig",
    "SFTMethodRequest",
    "SFTMode",
    "SFTTrainer",
    "SFTTrainingMethod",
    "SFTTrainingOutcome",
    "SFTTrainingSummary",
    "TokenizedSFTExample",
    "build_sft_training_method",
    "collate_sft_examples",
    "compute_masked_cross_entropy_gradient",
    "compute_masked_cross_entropy_loss",
    "mask_sensitivity_probe",
    "register_sft_method",
    "tokenize_sft_example",
]
