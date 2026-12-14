"""Registered ``dpo`` Training Lab method plugin (M8·2).

Registers cleanly through the M8·1 public seam
:func:`pip_workbenches.training.contracts.register_training_method` without
editing any M8·1 file.  The plugin exposes an honest spec requiring a frozen
reference model and never claims native/real-model evidence from the NumPy
reference transformer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pip_workbenches.training.contracts import (
    DPOReferenceContract,
    TrainingMethodKind,
    TrainingMethodSpec,
    register_training_method,
    shared_training_method_registry,
)
from pip_workbenches.training.datasets import PreferenceDataset
from pip_workbenches.training.errors import TrainingContractError
from pip_workbenches.training.job_runner import TrainingBudgets, TrainingControl
from pip_workbenches.training.methods.dpo.constants import (
    DPO_BETA_NOTICE,
    DPO_LOSS_DEFINITION,
    DPO_METHOD_ID,
    DPO_OBJECTIVE_NAME,
)
from pip_workbenches.training.methods.dpo.pairs import ReferenceLogProbCache
from pip_workbenches.training.methods.dpo.trainer import (
    DPOTrainer,
    DPOTrainingOutcome,
)


@dataclass(frozen=True)
class DPOMethodRequest:
    """Request object consumed by the registered built-in DPO method plugin."""

    trainer: DPOTrainer
    dataset: PreferenceDataset
    budgets: TrainingBudgets
    job_id: str = "dpo-job"
    total_steps: int = 1
    reference_logprob_cache: ReferenceLogProbCache | None = None
    reference_contract: DPOReferenceContract | None = None
    resume_from: Path | str | None = None
    control: TrainingControl | None = None
    checkpoint_every_steps: int = 0


class DPOTrainingMethod:
    """Built-in DPO plugin registered through the public M8·1 registry."""

    def __init__(self) -> None:
        self._spec = TrainingMethodSpec(
            method_id=DPO_METHOD_ID,
            kind=TrainingMethodKind.DPO,
            version="1.0",
            title="Direct Preference Optimization (LoRA or cloned full-weight)",
            description=(
                "Exact Rafailov et al. (2023) sigmoid pairwise DPO objective over "
                "prompt-masked/response-supervised preference pairs, with frozen "
                "reference identity or validated reference log-prob cache, real "
                "analytical reverse-mode updates on cloned weights/LoRA, budget "
                "guardrails, atomic checkpoints and no auto-promotion."
            ),
            implementation_owner="M8·2",
            implemented=True,
            contract_only=False,
            supports_lora=True,
            supports_full_weight=True,
            requires_reference_model=True,
            requires_reward_verifier=False,
            limits=(
                "beta scales the reference-relative preference objective and is "
                "not a measured KL divergence; KL is reported only when explicitly "
                "computed with estimator name and nats units",
                "frozen reference weights are never optimized and reference "
                "log-prob caches are bound to (reference_checkpoint_hash, "
                "tokenizer_id, dataset_sha256)",
                "QLoRA/quantized backward is disabled without a verified compatible "
                "quantized-backward runtime/device probe",
                "NumPy reference transformer evidence only; not a pretrained model",
                "No silent sequence truncation; examples exceeding max_seq_len fail",
                "No training result auto-promotes; held-out validation and external "
                "policy/M9 gate through M5.3 AtomicProfilePointerService are required",
            ),
        )

    @property
    def spec(self) -> TrainingMethodSpec:
        """Versioned method declaration."""

        return self._spec

    def run(self, request: Any = None) -> DPOTrainingOutcome:
        """Execute a :class:`DPOMethodRequest`."""

        if not isinstance(request, DPOMethodRequest):
            raise TrainingContractError(
                "dpo method plugin requires a DPOMethodRequest"
            )
        return request.trainer.fit(
            request.dataset,
            job_id=request.job_id,
            total_steps=request.total_steps,
            budgets=request.budgets,
            reference_logprob_cache=request.reference_logprob_cache,
            reference_contract=request.reference_contract,
            resume_from=request.resume_from,
            control=request.control,
            checkpoint_every_steps=request.checkpoint_every_steps,
        )


def build_dpo_training_method() -> DPOTrainingMethod:
    """Construct a fresh built-in DPO method plugin."""

    return DPOTrainingMethod()


def register_dpo_method() -> DPOTrainingMethod:
    """Register the built-in DPO method once through M8·1's public API."""

    shared = shared_training_method_registry()
    if DPO_METHOD_ID in shared:
        plugin = shared.get(DPO_METHOD_ID)
        if isinstance(plugin, DPOTrainingMethod):
            return plugin
        raise TrainingContractError(
            "a different plugin is already registered under method id 'dpo'"
        )
    plugin = build_dpo_training_method()
    registered = register_training_method(plugin)
    return registered if isinstance(registered, DPOTrainingMethod) else plugin


__all__ = [
    "DPO_BETA_NOTICE",
    "DPO_LOSS_DEFINITION",
    "DPO_OBJECTIVE_NAME",
    "DPOMethodRequest",
    "DPOTrainingMethod",
    "build_dpo_training_method",
    "register_dpo_method",
]
