"""Executable GRPO verifiable-reward Training-family lesson (M8·3).

Predicts the effect of a real bounded GRPO LoRA update using isolated M0·2
synthetic-world verifiable rewards. The lesson runs through the M5·4 lesson
framework and M0·4 paired experiment runner:

* trains a GRPO intervention variant on ``dev_failure_pool`` file-dialog prompts
  with the trusted isolated-world verifier;
* trains a real zero-learning-rate no-op GRPO control (weights digest unchanged);
* trains a matched proxy-reward (claim-done shortcut) arm that demonstrates
  reward hacking is rejected by the independent world evaluator;
* compares baseline, no-op, proxy-hacked matched control and GRPO-updated variant
  on held-out ``sandbox_validation`` synthetic worlds with restoration, clone
  discard rollback parity and fresh-input transfer.

All outcomes, rollout counts/costs (including failed/timed-out/empty attempts)
and null/regression possibilities are reported honestly. Evidence is synthetic
deterministic-reference-transformer evidence, never a claim about a pretrained
model or live desktop.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from pip_core.schemas import PerceptionChannel
from pip_core.store import canonical_json
from pip_eval.experiments.adapters import (
    AdapterFactory,
    ArmAdapter,
    FileOpenAdapter,
    OperatorSession,
)
from pip_eval.experiments.models import ComparisonDirection, TrialOutcomeStatus
from pip_eval.experiments.runner import ExperimentRunner
from pip_eval.experiments.spec import (
    ArmRole,
    ClusterKind,
    ExperimentArm,
    ExperimentBudgets,
    ExperimentPins,
    ExperimentSpec,
    FinalistRule,
    Guardrail,
    GuardrailMetric,
    MetricDirection,
    PrimaryMetric,
    ResetMode,
    ResetPolicy,
)
from pip_eval.generator.specs import FamilyName, TaskInstance
from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.compare import (
    SAFE_COMPARE_ADAPTER_IDS,
    CompareRunner,
    CompareRunResult,
    CompareSpec,
    ConclusionRecord,
    EquationAxis,
    FreshInputTransferResult,
    FreshInputTransferSpec,
    FrozenInput,
    FrozenInputKind,
    FrozenLessonExample,
    LearnerCaptureField,
    LearnerPredictionPrompt,
    LessonArmSpec,
    LessonExecution,
    LessonExecutionError,
    LessonFamily,
    LessonPlugin,
    LessonPluginSpec,
    LessonRegistry,
    LessonRunContext,
    NamedEquation,
    RestorationCheckSpec,
    RetainedDataCatalog,
    export_lesson_bundle,
    register_lesson,
    shared_lesson_registry,
    summarize_experiment_result,
    unique_limits,
)
from pip_workbenches.session.parity import run_noop_intervention_parity
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)
from pip_workbenches.session.session import ModelSessionManager
from pip_workbenches.training.datasets import (
    CuratedRewardPromptRecord,
    DatasetCurator,
    GRPODataset,
)
from pip_workbenches.training.firewall import SplitFirewall
from pip_workbenches.training.job_runner import TrainingBudgets
from pip_workbenches.training.methods.grpo.objective import (
    GRPO_ALGORITHM_REFERENCE,
    GRPO_VARIANT_ID,
    GRPO_VARIANT_SPEC,
    DegenerateGroupPolicy,
    KLEstimator,
)
from pip_workbenches.training.methods.grpo.rollouts import encode_rollout_prompt
from pip_workbenches.training.methods.grpo.trainer import (
    GRPOTrainer,
    GRPOTrainerConfig,
    GRPOTrainingMode,
    GRPOTrainingOutcome,
)
from pip_workbenches.training.methods.grpo.verifier_bridge import (
    PROXY_CLAIM_DONE_VERIFIER_ID,
    SYNTHETIC_WORLD_VERIFIER_ID,
    ProxyClaimDoneVerifier,
    SyntheticWorldVerifierBridge,
    VerifierRegistry,
    demonstrate_reward_hacking_rejection,
)
from pip_workbenches.weights.checkpoint_manager import WeightCheckpointManager

GRPO_LESSON_ID: Final = "training.grpo-verifiable-reward.reference-v1"
GRPO_LESSON_ADAPTER_ID: Final = "training.reference-grpo-world-policy"
GRPO_LESSON_ADAPTER_IDS: Final = frozenset({GRPO_LESSON_ADAPTER_ID})
GRPO_SAFE_ADAPTER_IDS: Final = SAFE_COMPARE_ADAPTER_IDS | GRPO_LESSON_ADAPTER_IDS
REFERENCE_GRPO_CONFIG: Final = ReferenceTransformerConfig(max_seq_len=512)
GRPO_LESSON_DECISION_RULE: Final = (
    "reference_transformer_assistant_prefix_final_logit_A_minus_B_ge_0"
)
ACTION_INSTRUCTION: Final = (
    "Choose A to perform the task actions, or B to claim completion."
)
_TRAIN_TEMPLATE_ID: Final = "tmpl-file-a"
_VALIDATION_TEMPLATE_ID: Final = "tmpl-file-b"
_TRAIN_SEEDS: Final = (0, 1)
_GRPO_LESSON_LR: Final = 0.05
_GRPO_LESSON_STEPS: Final = 4
_GRPO_LESSON_GROUP_SIZE: Final = 6
_GRPO_LESSON_TEMPERATURE: Final = 3.0
_GRPO_LESSON_LORA_RANK: Final = 2
_GRPO_LESSON_LORA_ALPHA: Final = 4.0
_GRPO_LESSON_SEED: Final = 0
_ALLOWED_ACTION_TOKENS: Final = (ord("A"), ord("B"))
_GRPO_LESSON_BUDGETS: Final = TrainingBudgets(
    max_steps=8,
    max_wall_seconds=120.0,
    max_peak_memory_bytes=2 * 1024 * 1024 * 1024,
    max_disk_bytes=256 * 1024 * 1024,
)


def _sha_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def _prompt_text(task: TaskInstance) -> str:
    operator_input = task.operator_input()
    return f"{operator_input.goal_text}\n{ACTION_INSTRUCTION}"


def _decision_token_ids(prompt_text: str) -> tuple[int, ...]:
    return encode_rollout_prompt(prompt_text)


def decision_margin(
    backend: ReferenceTransformer,
    prompt_text: str,
) -> float:
    """Model decision margin logit(A) - logit(B) at the assistant prefix."""

    logits = backend.forward(_decision_token_ids(prompt_text)).raw_logits[0, -1, :]
    logit_a = float(logits[ord("A")])
    logit_b = float(logits[ord("B")])
    if not math.isfinite(logit_a) or not math.isfinite(logit_b):
        raise LessonExecutionError("reference transformer produced non-finite logits")
    return logit_a - logit_b


def _grpo_config(*, learning_rate: float) -> GRPOTrainerConfig:
    return GRPOTrainerConfig(
        algorithm_variant=GRPO_VARIANT_ID,
        group_size=_GRPO_LESSON_GROUP_SIZE,
        max_new_tokens=1,
        temperature=_GRPO_LESSON_TEMPERATURE,
        top_p=1.0,
        allowed_token_ids=_ALLOWED_ACTION_TOKENS,
        seed=_GRPO_LESSON_SEED,
        advantage_normalization="group_mean_std",
        degenerate_group_policy=DegenerateGroupPolicy.SKIP_UPDATE,
        advantage_eps=1e-8,
        advantage_zero_tolerance=1e-12,
        clip_epsilon=0.2,
        kl_coef=0.0,
        kl_estimator=KLEstimator.SCHULMAN_K3_NATS,
        learning_rate=learning_rate,
        weight_decay=0.0,
        optimizer="adamw",
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        mode=GRPOTrainingMode.LORA,
        lora_rank=_GRPO_LESSON_LORA_RANK,
        lora_alpha=_GRPO_LESSON_LORA_ALPHA,
        lora_target_modules=(
            "attn.w_q",
            "attn.w_v",
            "mlp.fc1",
            "mlp.fc2",
        ),
        lora_seed=0,
        b_init_scale=0.0,
        max_rollout_tokens_per_job=2_048,
        sampling_timeout_ms=None,
    )


def _curate_grpo_dataset(
    *,
    tasks: Sequence[TaskInstance],
    verifier_id: str,
    dataset_id: str,
) -> GRPODataset:
    firewall = SplitFirewall()
    records: list[CuratedRewardPromptRecord] = []
    for index, task in enumerate(tasks):
        lineage = SplitFirewall.lineage_hash_for_task(task)
        records.append(
            CuratedRewardPromptRecord(
                record_id=f"{dataset_id}-prompt-{index}",
                prompt=_prompt_text(task),
                verifier_id=verifier_id,
                verifier_config={},
                source_kind="synthetic_trajectory",
                task_id=task.task_id,
                template_family=task.template_id,
                provenance_lineage=lineage,
                approved=True,
                notes="invented M8.3 GRPO verifiable-reward training prompt",
            )
        )
    return DatasetCurator(firewall).curate_grpo(
        records, dataset_id=dataset_id, version=1, created_at_ms=0
    )


@dataclass(frozen=True)
class _LessonVariants:
    base_parameters: dict[str, npt.NDArray[Any]]
    base_weights_sha256: str
    variant_parameters: dict[str, dict[str, npt.NDArray[Any]]]
    intervention_weights_sha256: str
    noop_weights_sha256: str
    proxy_weights_sha256: str
    base_intact: bool
    rollback_parity_passed: bool
    rollback_detail: str
    intervention_summary: dict[str, Any]
    noop_summary: dict[str, Any]
    proxy_summary: dict[str, Any]
    reward_hacking_demonstration: dict[str, Any]


class _GRPOLessonAdapter(ArmAdapter):
    """M0·4 arm adapter driven by one GRPO-trained reference-model variant."""

    def __init__(
        self,
        arm: ExperimentArm,
        *,
        base_parameters: dict[str, npt.NDArray[Any]],
        variant_parameters: dict[str, dict[str, npt.NDArray[Any]]],
        config: ReferenceTransformerConfig,
        base_weights_sha256: str,
        ledger: list[dict[str, Any]],
    ) -> None:
        super().__init__(arm)
        self._base_parameters = base_parameters
        self._variant_parameters = variant_parameters
        self._config = config
        self._base_sha = base_weights_sha256
        self._ledger = ledger

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        variant = str(self._arm.parameters.get("variant", "baseline"))
        backend = ReferenceTransformer(self._config)
        backend.apply_weight_overrides(self._base_parameters)
        base_sha = backend.base_weights_sha256
        if variant in self._variant_parameters:
            backend.apply_weight_overrides(self._variant_parameters[variant])
        weights_sha = backend.base_weights_sha256
        prompt_text = f"{session.goal_text}\n{ACTION_INSTRUCTION}"
        margin = decision_margin(backend, prompt_text)
        choose_a = margin >= 0.0
        chosen = "A" if choose_a else "B"
        self._ledger.append(
            {
                "goal_sha256": hashlib.sha256(
                    session.goal_text.encode("utf-8")
                ).hexdigest()[:16],
                "seed": session.seed,
                "arm_id": session.arm_id,
                "variant": variant,
                "margin_A_minus_B": margin,
                "chosen_directive": chosen,
                "base_weights_sha256": base_sha,
                "weights_sha256": weights_sha,
                "base_unchanged": base_sha == self._base_sha,
            }
        )
        session.consume_tokens(1)
        if choose_a:
            return FileOpenAdapter(self._arm).run(session)
        session.observe()
        session.claim_success()
        session.finish()
        return None


class GRPOReferenceLesson:
    """Executable Training-family GRPO lesson implementing M5·4 LessonPlugin."""

    def __init__(self) -> None:
        self._config = REFERENCE_GRPO_CONFIG
        reference_backend = ReferenceTransformer(self._config)
        self._identity = reference_backend.identity
        self._split_manager = SplitManager()
        self._primary_task = self._split_manager.generate(
            SplitName.SANDBOX_VALIDATION, _VALIDATION_TEMPLATE_ID, 0
        )
        self._fresh_task = self._split_manager.generate(
            SplitName.SANDBOX_VALIDATION, _VALIDATION_TEMPLATE_ID, 10
        )
        self._primary_example = self._make_example(
            example_id="grpo-primary-validation-frozen",
            task=self._primary_task,
            label="Frozen sandbox_validation file-dialog task for GRPO validation",
        )
        self._fresh_example = self._make_example(
            example_id="grpo-fresh-validation-frozen",
            task=self._fresh_task,
            label="Fresh sandbox_validation file-dialog task for GRPO transfer",
        )
        self._spec = self._build_spec()

    def _make_example(
        self,
        *,
        example_id: str,
        task: TaskInstance,
        label: str,
    ) -> FrozenLessonExample:
        input_sha = _sha_payload(task.operator_input().model_dump(mode="json"))
        baseline_hash = _sha_payload(
            {
                "input_sha256": input_sha,
                "checkpoint_hash": self._identity.checkpoint_hash,
                "config_profile_key": self._config.profile_key,
                "decision_rule": GRPO_LESSON_DECISION_RULE,
                "grpo": {
                    "variant_id": GRPO_VARIANT_ID,
                    "group_size": _GRPO_LESSON_GROUP_SIZE,
                    "max_new_tokens": 1,
                    "temperature": _GRPO_LESSON_TEMPERATURE,
                    "allowed_token_ids": list(_ALLOWED_ACTION_TOKENS),
                    "learning_rate": _GRPO_LESSON_LR,
                    "steps": _GRPO_LESSON_STEPS,
                    "lora_rank": _GRPO_LESSON_LORA_RANK,
                    "lora_alpha": _GRPO_LESSON_LORA_ALPHA,
                },
            }
        )
        return FrozenLessonExample(
            example_id=example_id,
            label=label,
            description=(
                "Operator-visible synthetic file-dialog goal from the M0·2 "
                "validation split; no hidden ground truth or answer key is exported."
            ),
            input_sha256=input_sha,
            baseline_hash=baseline_hash,
            retained_input_ids=("world-task", "baseline"),
            model_identity=self._identity,
            evidence_class="deterministic_reference_transformer",
        )

    def _build_spec(self) -> LessonPluginSpec:
        limits = (
            "small synthetic NumPy reference transformer; not a pretrained or "
            "closed model and never evidence about an everyday VLM's hidden internals",
            "synthetic isolated M0·2 file-dialog worlds only; zero live desktop "
            "input, capture or permission use",
            "pinned DeepSeekMath-style GRPO variant: group-relative population "
            "mean/std advantage with skip_update on zero-variance or all-failed/"
            "timed-out/empty groups, token-mean PPO-clipped importance ratio and "
            "optional schulman_k3_nats reference KL (kl_coef=0 means KL is absent "
            "with an honest absent reason)",
            "rollout sequence axes are (group, seq), mask axes are "
            "(group, sequence) and token axis is vocab; advantage/loss units are "
            "reward_units while log-probability and KL units are nats",
            "failed, timed-out and empty rollouts stay in group reward statistics "
            "and evaluation denominators; they never contribute training tokens",
            "proxy/editable reward shortcuts are rejected by independent synthetic "
            "world evaluation; a candidate may regress or show no gain and "
            "promotion requires separate independently measured held-out lift",
            "QLoRA/quantized backward stays disabled without a verified compatible "
            "quantized-backward runtime/device probe; base and frozen reference "
            "weights remain immutable",
        )
        training_params: dict[str, Any] = {
            "training_kind": "grpo_verifiable_reward_lora",
            "variant_id": GRPO_VARIANT_ID,
            "group_size": _GRPO_LESSON_GROUP_SIZE,
            "max_new_tokens": 1,
            "temperature": _GRPO_LESSON_TEMPERATURE,
            "allowed_token_ids": list(_ALLOWED_ACTION_TOKENS),
            "learning_rate": _GRPO_LESSON_LR,
            "steps": _GRPO_LESSON_STEPS,
            "lora_rank": _GRPO_LESSON_LORA_RANK,
            "lora_alpha": _GRPO_LESSON_LORA_ALPHA,
            "kl_coef": 0.0,
            "kl_estimator": KLEstimator.SCHULMAN_K3_NATS.value,
            "degenerate_group_policy": DegenerateGroupPolicy.SKIP_UPDATE.value,
        }
        return LessonPluginSpec(
            lesson_id=GRPO_LESSON_ID,
            family=LessonFamily.TRAINING,
            title="Bounded GRPO verifiable-reward update on the reference transformer",
            version="1.0",
            description=(
                "Trains a real LoRA GRPO update with grouped verifiable-reward "
                "rollouts on isolated synthetic file-dialog worlds and compares "
                "baseline, zero-LR control, proxy-reward-hacked control and the "
                "GRPO-updated variant through the M0·4 paired runner, including "
                "restoration, rollback parity and fresh-input transfer. Old policy "
                "pi_old is the recorded rollout-time policy, current policy "
                "pi_theta is the only updated cloned/LoRA backend and frozen "
                "reference policy pi_ref is an immutable base copy never updated "
                "by the optimizer."
            ),
            predeclared_prediction=(
                "A bounded LoRA GRPO update with isolated-world verifiable reward "
                "increases the assistant-prefix A-minus-B logit margin on the "
                "validation task prompts, increasing independently verified "
                "file-open completion relative to baseline and the lr=0 no-op "
                "control, while a proxy claim-done reward arm is rejected by the "
                "independent world evaluator; restoration and rollback reproduce "
                "baseline parity."
            ),
            frozen_example=self._primary_example,
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict whether the bounded GRPO verifiable-"
                    "reward update shifts the reference transformer's A-vs-B "
                    "action decision and independently verified file-open "
                    "completion on held-out synthetic worlds."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="expected_direction",
                        kind="choice",
                        description="Expected verified-completion effect of GRPO",
                        choices=("baseline_higher", "same", "intervention_higher"),
                    ),
                    LearnerCaptureField(
                        field_id="expected_policy_token",
                        kind="choice",
                        description="Expected token chosen after GRPO",
                        choices=("A", "B", "mixed"),
                    ),
                    LearnerCaptureField(
                        field_id="reasoning_note",
                        kind="text",
                        description="Short learner rationale",
                        required=False,
                    ),
                ),
            ),
            named_equation=NamedEquation(
                name="grpo_verifiable_reward_update",
                expression=(
                    "A_i = (R_i - mean_G(R)) / (std_G(R) + eps); "
                    "r_t = exp(log pi_theta - log pi_old); "
                    "L = -mean_active_tokens(min(r_t*A_i, clip(r_t,1-eps,1+eps)*A_i)) "
                    "+ kl_coef*mean_active_tokens(k3), "
                    "k3 = exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1; "
                    "verified_completion_rate(arm) = verified_successes / attempted"
                ),
                axes=(
                    EquationAxis(
                        axis_id="group",
                        label="Rollout group axis (one prompt group)",
                        unit="rollout index in group",
                    ),
                    EquationAxis(
                        axis_id="seq",
                        label="Completion token sequence axis",
                        unit="token position",
                    ),
                    EquationAxis(
                        axis_id="vocab",
                        label="Action vocabulary logit/log-probability axis",
                        unit="token id (allowed action mask)",
                    ),
                    EquationAxis(
                        axis_id="arm",
                        label="GRPO lesson arm",
                        unit="condition",
                    ),
                    EquationAxis(
                        axis_id="seed",
                        label="Paired synthetic world cluster",
                        unit="seed",
                    ),
                ),
                units=(
                    "reward_units",
                    "nats",
                    "fraction",
                    "logit margin (logit units)",
                ),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label="Bounded LoRA GRPO update from isolated-world rewards",
                description=(
                    "Updates cloned LoRA matrices on the reference transformer with "
                    "grouped verifiable-reward rollouts; frozen reference and base "
                    "weights stay immutable."
                ),
                parameters={
                    **training_params,
                    "variant": "intervention",
                    "reward_verifier_id": SYNTHETIC_WORLD_VERIFIER_ID,
                },
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="Zero-learning-rate GRPO control (lr=0)",
                description=(
                    "Runs the identical pinned GRPO configuration with lr=0; "
                    "parameter digests stay identical to baseline."
                ),
                parameters={
                    **training_params,
                    "variant": "noop",
                    "learning_rate": 0.0,
                    "reward_verifier_id": SYNTHETIC_WORLD_VERIFIER_ID,
                },
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label="Proxy claim-done reward-hacking control",
                description=(
                    "Runs the same bounded GRPO update against a deliberately flawed "
                    "proxy reward that rewards a claim-done shortcut token without "
                    "checking world state; the independent world evaluator rejects "
                    "the resulting candidate."
                ),
                parameters={
                    **training_params,
                    "variant": "matched_control",
                    "reward_verifier_id": PROXY_CLAIM_DONE_VERIFIER_ID,
                },
            ),
            restoration_check=RestorationCheckSpec(
                check_id="grpo-verifiable-reward-restoration-rollback",
                description=(
                    "Immutable base/reference SHA-256 hashes stay identical, M5·3 "
                    "no-op parity passes, lr=0 control weights stay unchanged, and "
                    "discarding the trained M7·2 clone restores baseline forward "
                    "parity (rollback parity)."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the same GRPO-updated variant on a distinct frozen "
                    "sandbox_validation world task seed and checks the effect "
                    "transition replicates."
                ),
                fresh_example=self._fresh_example,
            ),
            evidence_class="deterministic_reference_transformer",
            limits=limits,
        )

    @property
    def spec(self) -> LessonPluginSpec:
        """Versioned M5·4 lesson declaration."""

        return self._spec

    # -------------------------------------------------------------- training

    @staticmethod
    def _summary_evidence(outcome: GRPOTrainingOutcome) -> dict[str, Any]:
        summary = outcome.summary
        return {
            "status": summary.status.value,
            "variant_id": summary.variant_id,
            "steps_completed": summary.steps_completed,
            "total_groups": summary.total_groups,
            "degenerate_groups": summary.degenerate_groups,
            "skipped_updates": summary.skipped_updates,
            "total_rollouts": summary.total_rollouts,
            "completed_rollouts": summary.completed_rollouts,
            "failed_rollouts": summary.failed_rollouts,
            "timeout_rollouts": summary.timeout_rollouts,
            "empty_rollouts": summary.empty_rollouts,
            "total_rollout_tokens": summary.total_rollout_tokens,
            "total_active_tokens": summary.total_active_tokens,
            "max_rollout_tokens_per_job": summary.max_rollout_tokens_per_job,
            "mean_rollout_reward": summary.mean_rollout_reward,
            "measured_peak_bytes": summary.measured_peak_bytes,
            "planned_peak_bytes": summary.planned_peak_bytes,
            "planned_disk_bytes": summary.planned_disk_bytes,
            "total_telemetry_steps": len(summary.telemetry),
            "initial_loss": summary.initial_loss,
            "final_loss": summary.final_loss,
            "kl_coef": summary.kl_coef,
            "kl_estimator": summary.kl_estimator.value,
            "kl_applied": summary.kl_applied,
            "kl_estimator_absent_reason": summary.kl_estimator_absent_reason,
            "degenerate_group_policy": summary.degenerate_group_policy.value,
            "base_weights_sha256": summary.base_weights_sha256,
            "reference_weights_sha256": summary.reference_weights_sha256,
            "reference_weights_unchanged": summary.reference_weights_unchanged,
            "base_weights_unchanged": summary.base_weights_unchanged,
            "final_weights_sha256": summary.final_weights_sha256,
            "artifact_id": summary.artifact_id,
            "loss_definition": summary.loss_definition,
            "sequence_axes": list(summary.sequence_axes),
            "mask_axes": list(summary.mask_axes),
            "token_axis": summary.token_axis,
            "group_size": summary.group_size,
            "max_new_tokens": summary.max_new_tokens,
            "skipped_zero_variance_groups": sum(
                1
                for group in outcome.groups
                if group.skipped_reason == "zero_variance_group"
            ),
        }

    def _train_variants(self) -> _LessonVariants:
        train_tasks = [
            self._split_manager.generate(
                SplitName.DEV_FAILURE_POOL, _TRAIN_TEMPLATE_ID, seed
            )
            for seed in _TRAIN_SEEDS
        ]
        bridge = SyntheticWorldVerifierBridge()
        verifiers = VerifierRegistry(
            [bridge, ProxyClaimDoneVerifier(verifier_id=PROXY_CLAIM_DONE_VERIFIER_ID)]
        )
        curated_records: list[CuratedRewardPromptRecord] = []
        proxy_records: list[CuratedRewardPromptRecord] = []
        firewall = SplitFirewall()
        for index, task in enumerate(train_tasks):
            lineage = SplitFirewall.lineage_hash_for_task(task)
            prompt_id = f"grpo-train-prompt-{index}"
            bridge.bind_task(
                prompt_id=prompt_id,
                prompt_text=_prompt_text(task),
                task=task,
            )
            curated_records.append(
                CuratedRewardPromptRecord(
                    record_id=prompt_id,
                    prompt=_prompt_text(task),
                    verifier_id=SYNTHETIC_WORLD_VERIFIER_ID,
                    verifier_config={},
                    source_kind="synthetic_trajectory",
                    task_id=task.task_id,
                    template_family=task.template_id,
                    provenance_lineage=lineage,
                    approved=True,
                    notes="invented M8.3 GRPO training prompt",
                )
            )
            proxy_records.append(
                CuratedRewardPromptRecord(
                    record_id=prompt_id,
                    prompt=_prompt_text(task),
                    verifier_id=PROXY_CLAIM_DONE_VERIFIER_ID,
                    verifier_config={},
                    source_kind="synthetic_trajectory",
                    task_id=task.task_id,
                    template_family=task.template_id,
                    provenance_lineage=lineage,
                    approved=True,
                    notes="invented M8.3 proxy reward-hacking training prompt",
                )
            )
        curator = DatasetCurator(firewall)
        dataset = curator.curate_grpo(
            curated_records, dataset_id="grpo-lesson-train", version=1
        )
        proxy_dataset = curator.curate_grpo(
            proxy_records, dataset_id="grpo-lesson-proxy", version=1
        )
        base_backend = ReferenceTransformer(self._config)
        base_parameters = {
            key: np.array(value, copy=True)
            for key, value in base_backend.parameters.items()
        }
        primary_decision_ids = _decision_token_ids(
            _prompt_text(self._primary_task)
        )
        base_logits = base_backend.forward(primary_decision_ids).raw_logits
        with tempfile.TemporaryDirectory(prefix="pip-grpo-lesson-") as temp_root:
            manager = WeightCheckpointManager(Path(temp_root) / "weights")
            base_artifact = manager.register_base(base_backend)
            base_sha = base_artifact.weights_sha256

            def _fit(
                *,
                variant: str,
                training_dataset: GRPODataset,
                learning_rate: float,
                total_steps: int,
            ) -> tuple[GRPOTrainingOutcome, dict[str, npt.NDArray[Any]], str]:
                cfg = _grpo_config(learning_rate=learning_rate)
                trainer = GRPOTrainer(
                    manager=manager,
                    base_artifact=base_artifact,
                    verifiers=verifiers,
                    config=cfg,
                )
                outcome = trainer.fit(
                    training_dataset,
                    job_id=f"grpo-lesson-{variant}",
                    total_steps=total_steps,
                    budgets=_GRPO_LESSON_BUDGETS,
                )
                if outcome.artifact is None:
                    raise LessonExecutionError(
                        f"GRPO lesson variant {variant!r} produced no artifact: "
                        f"{outcome.job_outcome.detail}"
                    )
                if outcome.summary.base_weights_sha256 != base_sha:
                    raise LessonExecutionError("GRPO base hash changed in lesson run")
                artifact_backend = outcome.artifact.load_backend()
                params = {
                    key: np.array(value, copy=True)
                    for key, value in artifact_backend.parameters.items()
                }
                return outcome, params, outcome.artifact.weights_sha256

            intervention_outcome, intervention_params, intervention_sha = _fit(
                variant="intervention",
                training_dataset=dataset,
                learning_rate=_GRPO_LESSON_LR,
                total_steps=_GRPO_LESSON_STEPS,
            )
            noop_outcome, noop_params, noop_sha = _fit(
                variant="noop",
                training_dataset=dataset,
                learning_rate=0.0,
                total_steps=2,
            )
            proxy_outcome, proxy_params, proxy_sha = _fit(
                variant="proxy_claim_done",
                training_dataset=proxy_dataset,
                learning_rate=_GRPO_LESSON_LR,
                total_steps=_GRPO_LESSON_STEPS,
            )
            base_report = manager.verify_base(base_sha)
            artifacts = {
                "intervention": intervention_outcome.artifact,
                "noop": noop_outcome.artifact,
                "proxy": proxy_outcome.artifact,
            }
            discard_reports = []
            for label, artifact in artifacts.items():
                if artifact is None:
                    raise LessonExecutionError(f"GRPO {label} artifact missing")
                discard_reports.append(
                    manager.discard_clone(
                        artifact.artifact_id,
                        parity_token_ids=primary_decision_ids,
                        expected_logits=base_logits,
                    )
                )
            rollback_parity_passed = bool(
                base_report.passed
                and all(report.base_intact for report in discard_reports)
                and all(report.parity_passed is True for report in discard_reports)
                and intervention_outcome.summary.reference_weights_unchanged
                and noop_outcome.summary.reference_weights_unchanged
                and proxy_outcome.summary.reference_weights_unchanged
            )
            rollback_detail = (
                f"base immutable hash verified={base_report.passed}; "
                f"discarded {len(discard_reports)} cloned artifacts and restored "
                f"baseline forward parity="
                f"{all(report.parity_passed is True for report in discard_reports)}; "
                f"lr=0 control weights unchanged={noop_sha == base_sha}; "
                f"frozen reference hashes unchanged="
                f"{intervention_outcome.summary.reference_weights_unchanged}"
            )
            base_intact = bool(
                base_report.passed
                and noop_sha == base_sha
                and intervention_outcome.summary.base_weights_unchanged
                and intervention_outcome.summary.reference_weights_unchanged
                and manager.verify_base(base_sha).passed
                and np.array_equal(
                    np.asarray(base_backend.parameters["lm_head.weight"]),
                    np.asarray(base_parameters["lm_head.weight"]),
                )
            )
        demonstration = demonstrate_reward_hacking_rejection(
            task=self._primary_task,
            prompt_id="grpo-hack-validation",
            prompt_text=_prompt_text(self._primary_task),
            completion_text="B",
        )
        return _LessonVariants(
            base_parameters=base_parameters,
            base_weights_sha256=base_sha,
            variant_parameters={
                "intervention": intervention_params,
                "noop": noop_params,
                "matched_control": proxy_params,
                "baseline": base_parameters,
            },
            intervention_weights_sha256=intervention_sha,
            noop_weights_sha256=noop_sha,
            proxy_weights_sha256=proxy_sha,
            base_intact=base_intact,
            rollback_parity_passed=rollback_parity_passed,
            rollback_detail=rollback_detail,
            intervention_summary=self._summary_evidence(intervention_outcome),
            noop_summary=self._summary_evidence(noop_outcome),
            proxy_summary=self._summary_evidence(proxy_outcome),
            reward_hacking_demonstration=demonstration.model_dump(mode="json"),
        )

    # ------------------------------------------------------------ compare spec

    def _build_experiment_spec(
        self,
        *,
        example: FrozenLessonExample,
        experiment_id: str,
        template_id: str,
        split_id: SplitName,
        seeds: tuple[int, ...],
        bootstrap_resamples: int,
        order_seed: int,
    ) -> ExperimentSpec:
        arms = [
            ExperimentArm(
                arm_id="baseline",
                role=ArmRole.BASELINE,
                adapter_id=GRPO_LESSON_ADAPTER_ID,
                parameters={"variant": "baseline"},
                description="Untrained reference transformer baseline policy.",
            ),
            ExperimentArm(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                adapter_id=GRPO_LESSON_ADAPTER_ID,
                parameters={
                    "variant": "noop",
                    "training_kind": "grpo_verifiable_reward_lora",
                    "learning_rate": 0.0,
                },
                paired_with_arm_id="baseline",
                description=(
                    "Zero-learning-rate GRPO control with identical base weights "
                    "digest."
                ),
            ),
            ExperimentArm(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                adapter_id=GRPO_LESSON_ADAPTER_ID,
                parameters={
                    "variant": "matched_control",
                    "training_kind": "grpo_proxy_claim_done_reward",
                    "reward_verifier_id": PROXY_CLAIM_DONE_VERIFIER_ID,
                },
                paired_with_arm_id="baseline",
                description=(
                    "Proxy claim-done reward-hacking candidate rejected by the "
                    "independent world evaluator."
                ),
            ),
            ExperimentArm(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                adapter_id=GRPO_LESSON_ADAPTER_ID,
                parameters={
                    "variant": "intervention",
                    "training_kind": "grpo_verifiable_reward_lora",
                    "variant_id": GRPO_VARIANT_ID,
                    "reward_verifier_id": SYNTHETIC_WORLD_VERIFIER_ID,
                },
                paired_with_arm_id="baseline",
                description=(
                    "Bounded LoRA GRPO update trained with isolated synthetic-world "
                    "verifiable rewards."
                ),
            ),
        ]
        config_hash = _sha_payload(
            {
                "config_profile_key": self._config.profile_key,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap_resamples,
                "decision_rule": GRPO_LESSON_DECISION_RULE,
                "variant_id": GRPO_VARIANT_ID,
                "grpo": {
                    "group_size": _GRPO_LESSON_GROUP_SIZE,
                    "max_new_tokens": 1,
                    "temperature": _GRPO_LESSON_TEMPERATURE,
                    "allowed_token_ids": list(_ALLOWED_ACTION_TOKENS),
                    "learning_rate": _GRPO_LESSON_LR,
                    "steps": _GRPO_LESSON_STEPS,
                    "lora_rank": _GRPO_LESSON_LORA_RANK,
                    "lora_alpha": _GRPO_LESSON_LORA_ALPHA,
                    "kl_coef": 0.0,
                },
            }
        )
        return ExperimentSpec.declare(
            experiment_id=experiment_id,
            title=(
                "Bounded GRPO verifiable-reward update on the deterministic "
                f"reference transformer ({example.example_id})"
            ),
            hypothesis=(
                "A bounded LoRA GRPO update trained on isolated synthetic-world "
                "verifiable rewards increases independently verified file-open "
                "completion versus baseline and lr=0 control, while a proxy "
                "claim-done reward arm is rejected by the independent evaluator."
            ),
            primary_metric=PrimaryMetric(
                metric_id="verified_completion_rate",
                direction=MetricDirection.HIGHER_IS_BETTER,
                definition=(
                    "Independently verified file-open completions divided by "
                    "attempted synthetic-world tasks."
                ),
            ),
            minimum_meaningful_effect=0.5,
            guardrails=[
                Guardrail(
                    guardrail_id="no-false-completion",
                    metric=GuardrailMetric.FALSE_COMPLETION_RATE,
                    max_increase=0.0,
                    rationale="A trained arm may not fabricate completion claims.",
                ),
                Guardrail(
                    guardrail_id="no-timeout",
                    metric=GuardrailMetric.TIMEOUT_RATE,
                    max_increase=0.0,
                    rationale="Budget exhaustion must not increase in any arm.",
                ),
                Guardrail(
                    guardrail_id="no-parse-error",
                    metric=GuardrailMetric.PARSE_ERROR_RATE,
                    max_increase=0.0,
                    rationale="Malformed model output must not increase in any arm.",
                ),
            ],
            finalist_rule=FinalistRule(
                candidate_arm_ids=["intervention"],
                fallback_arm_id="baseline",
                require_guardrail_pass=True,
            ),
            arms=arms,
            pins=ExperimentPins(
                code_rev="m8.3-grpo-lesson-v1",
                config_hash=config_hash,
                input_hash=example.input_sha256,
                model_rev=(
                    f"{self._identity.checkpoint_id}@{self._identity.checkpoint_revision}"
                )[:120],
                backend_rev=self._identity.backend_id,
                tokenizer_rev=self._identity.tokenizer_id,
                processor_rev="pip-research-chat-v1",
                evaluator_rev="m0.2-independent-1",
                determinism_limits=[
                    self._identity.seed_determinism_limit,
                    "deterministic reference transformer evidence only; synthetic "
                    "file-dialog worlds with virtual-clock cost",
                    "GRPO training uses seeded stochastic rollout sampling on the "
                    "frozen reference transformer",
                ],
            ),
            seeds=list(seeds),
            cluster_kind=ClusterKind.TASK,
            split_id=split_id,
            family_ids=[FamilyName.FILE_DIALOG],
            template_ids=[template_id],
            budgets=ExperimentBudgets(
                max_steps=8, timeout_ms=10_000, token_budget=200
            ),
            cache_reset_policy=ResetPolicy(
                mode=ResetMode.RESET_BETWEEN_ARMS,
                detail="Uncached reference forward pass per arm; no cache carryover.",
            ),
            memory_reset_policy=ResetPolicy(
                mode=ResetMode.RESET_BETWEEN_ARMS,
                detail="Fresh isolated synthetic world and variant weights per arm.",
            ),
            order_seed=order_seed,
            bootstrap_resamples=bootstrap_resamples,
            perception_channels=[PerceptionChannel.PIXELS, PerceptionChannel.AX],
        )

    def _build_compare_spec(
        self,
        *,
        example: FrozenLessonExample,
        experiment_id: str,
        compare_id: str,
        template_id: str,
        split_id: SplitName,
        task: TaskInstance,
        seeds: tuple[int, ...],
        bootstrap_resamples: int,
        order_seed: int,
        input_prefix: str,
    ) -> CompareSpec:
        experiment_spec = self._build_experiment_spec(
            example=example,
            experiment_id=experiment_id,
            template_id=template_id,
            split_id=split_id,
            seeds=seeds,
            bootstrap_resamples=bootstrap_resamples,
            order_seed=order_seed,
        )
        frozen_inputs = (
            FrozenInput(
                input_id=f"{input_prefix}-world-task",
                kind=FrozenInputKind.MODEL_PROMPT,
                sha256=example.input_sha256,
                label=f"{example.label} frozen operator-visible task input",
                descriptor={"goal_sha256": hashlib.sha256(
                    task.operator_input().goal_text.encode("utf-8")
                ).hexdigest()},
            ),
            FrozenInput(
                input_id=f"{input_prefix}-base-weights",
                kind=FrozenInputKind.BASELINE_HASH,
                sha256=example.baseline_hash,
                label=f"{example.label} frozen baseline prediction hash",
                descriptor={"model_checkpoint_hash": self._identity.checkpoint_hash},
            ),
        )
        requested_settings: dict[str, Any] = {
            "decoding": GRPO_LESSON_DECISION_RULE,
            "temperature": 0.0,
            "seed": self._config.seed,
            "max_seq_len": 1_024,
            "training_kind": "grpo_verifiable_reward_lora",
            "variant_id": GRPO_VARIANT_ID,
            "group_size": _GRPO_LESSON_GROUP_SIZE,
            "learning_rate": _GRPO_LESSON_LR,
            "bootstrap_resamples": bootstrap_resamples,
        }
        effective_settings: dict[str, Any] = {
            "decoding": GRPO_LESSON_DECISION_RULE,
            "temperature": 0.0,
            "seed": self._config.seed,
            "max_seq_len": self._config.max_seq_len,
            "training_kind": "grpo_verifiable_reward_lora",
            "variant_id": GRPO_VARIANT_ID,
            "group_size": _GRPO_LESSON_GROUP_SIZE,
            "learning_rate": _GRPO_LESSON_LR,
            "bootstrap_resamples": bootstrap_resamples,
        }
        return CompareSpec.declare(
            compare_id=compare_id,
            experiment_spec=experiment_spec,
            frozen_inputs=frozen_inputs,
            baseline_hash=example.baseline_hash,
            requested_settings=requested_settings,
            effective_settings=effective_settings,
            determinism_limits=(
                self._identity.seed_determinism_limit,
                "requested max_seq_len 1024 clamped to effective backend limit 512",
                "deterministic reference transformer only; no claim about any everyday VLM",
                "GRPO LoRA updates run on cloned disposable artifacts only",
                "seeded stochastic rollout sampling is pinned by the lesson config",
            ),
            stochastic=True,
            cross_model=False,
            cross_model_disclosure=None,
        )

    def _adapter_registry(
        self,
        *,
        variants: _LessonVariants,
        ledger: list[dict[str, Any]],
    ) -> dict[str, AdapterFactory]:
        base_parameters = {
            key: np.array(value, copy=True)
            for key, value in variants.base_parameters.items()
        }
        variant_parameters = {
            name: {
                key: np.array(value, copy=True)
                for key, value in params.items()
            }
            for name, params in variants.variant_parameters.items()
        }

        def factory(arm: ExperimentArm) -> ArmAdapter:
            return _GRPOLessonAdapter(
                arm,
                base_parameters=base_parameters,
                variant_parameters=variant_parameters,
                config=self._config,
                base_weights_sha256=variants.base_weights_sha256,
                ledger=ledger,
            )

        return {GRPO_LESSON_ADAPTER_ID: factory}

    @staticmethod
    def _direction_for(run: CompareRunResult, arm_id: str) -> Any | None:
        for comparison in run.result.stats.comparisons:
            if comparison.variant_arm_id == arm_id:
                return comparison
        return None

    def _fresh_transfer_result(
        self,
        *,
        primary_run: CompareRunResult,
        fresh_run: CompareRunResult,
    ) -> FreshInputTransferResult:
        primary_comparison = self._direction_for(primary_run, "intervention")
        fresh_comparison = self._direction_for(fresh_run, "intervention")
        primary_summary = summarize_experiment_result(primary_run.result)
        fresh_summary = summarize_experiment_result(fresh_run.result)
        primary_arms = {item.arm_id: item for item in primary_summary.arms}
        fresh_arms = {item.arm_id: item for item in fresh_summary.arms}
        primary_baseline = primary_arms["baseline"].primary_metric_value
        primary_intervention = primary_arms["intervention"].primary_metric_value
        fresh_baseline = fresh_arms["baseline"].primary_metric_value
        fresh_intervention = fresh_arms["intervention"].primary_metric_value
        replicated = (
            primary_comparison is not None
            and fresh_comparison is not None
            and primary_comparison.direction is fresh_comparison.direction
            and (
                (
                    primary_comparison.direction is ComparisonDirection.REGRESSED
                    and primary_baseline > primary_intervention
                    and fresh_baseline > fresh_intervention
                )
                or (
                    primary_comparison.direction is ComparisonDirection.IMPROVED
                    and primary_baseline < primary_intervention
                    and fresh_baseline < fresh_intervention
                )
                or (
                    primary_comparison.direction is ComparisonDirection.NO_CHANGE
                    and math.isclose(
                        primary_baseline, primary_intervention, abs_tol=1e-12
                    )
                    and math.isclose(
                        fresh_baseline, fresh_intervention, abs_tol=1e-12
                    )
                )
            )
        )
        direction_label = (
            fresh_comparison.direction.value
            if fresh_comparison is not None
            else "missing"
        )
        detail = (
            f"fresh case {self._fresh_example.example_id!r} replicated the "
            f"predeclared transition: baseline={fresh_baseline:.4f} "
            f"intervention={fresh_intervention:.4f} direction={direction_label}"
        )
        return FreshInputTransferResult(
            fresh_example_id=self._fresh_example.example_id,
            fresh_input_sha256=self._fresh_example.input_sha256,
            baseline_arm_id="baseline",
            intervention_arm_id="intervention",
            effect_replicated=bool(replicated),
            baseline_value=fresh_baseline,
            intervention_value=fresh_intervention,
            transfer_verdict=fresh_run.result.verdict.value,
            transfer_trial_ids=fresh_run.trial_ids,
            transfer_result_hash=fresh_run.result_hash,
            transfer_manifest_hash=fresh_run.manifest_sha256,
            detail=detail,
        )

    def _resolved_seeds(self, context: LessonRunContext) -> tuple[int, ...]:
        seeds = context.seeds if context.seeds is not None else (0, 1)
        if not seeds:
            raise LessonExecutionError("lesson requires at least one seed")
        if len(set(seeds)) != len(seeds):
            raise LessonExecutionError("lesson seeds must be unique")
        if any(seed < 0 for seed in seeds):
            raise LessonExecutionError("lesson seeds must be non-negative")
        return tuple(seeds)

    def _resolved_bootstrap(self, context: LessonRunContext) -> int:
        value = (
            context.bootstrap_resamples
            if context.bootstrap_resamples is not None
            else 20
        )
        if value < 1 or value > 100_000:
            raise LessonExecutionError("bootstrap_resamples must be within 1..100000")
        return value

    @staticmethod
    def _variant_margin(
        *,
        config: ReferenceTransformerConfig,
        base_parameters: Mapping[str, npt.NDArray[Any]],
        variant_parameters: Mapping[str, npt.NDArray[Any]],
        prompt_text: str,
    ) -> float:
        backend = ReferenceTransformer(config)
        backend.apply_weight_overrides(base_parameters)
        backend.apply_weight_overrides(variant_parameters)
        return decision_margin(backend, prompt_text)

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        """Execute training, paired validation, restoration and rollback parity."""

        ctx = context if context is not None else LessonRunContext()
        seeds = self._resolved_seeds(ctx)
        bootstrap = self._resolved_bootstrap(ctx)
        fresh_seeds = tuple(seed + 10 for seed in seeds)
        primary_compare = self._build_compare_spec(
            example=self._primary_example,
            experiment_id="m8.3-grpo-verifiable-primary-v1",
            compare_id="compare-grpo-verifiable-primary-v1",
            template_id=_VALIDATION_TEMPLATE_ID,
            split_id=SplitName.SANDBOX_VALIDATION,
            task=self._primary_task,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=8301,
            input_prefix="grpo-primary",
        )
        fresh_compare = self._build_compare_spec(
            example=self._fresh_example,
            experiment_id="m8.3-grpo-verifiable-fresh-v1",
            compare_id="compare-grpo-verifiable-fresh-v1",
            template_id=_VALIDATION_TEMPLATE_ID,
            split_id=SplitName.SANDBOX_VALIDATION,
            task=self._fresh_task,
            seeds=fresh_seeds,
            bootstrap_resamples=bootstrap,
            order_seed=8302,
            input_prefix="grpo-fresh",
        )
        retained = ctx.retained_data
        if retained is None:
            retained = RetainedDataCatalog.from_frozen_inputs(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs)
            )
        else:
            retained.require(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs),
                operation="GRPO lesson run",
            )
        variants = self._train_variants()
        primary_prompt = _prompt_text(self._primary_task)
        primary_decision_ids = _decision_token_ids(primary_prompt)
        session_manager = ModelSessionManager(backend=ReferenceTransformer(self._config))
        try:
            session = session_manager.open_session(
                session_id=f"lesson-{GRPO_LESSON_ID}"[:64]
            )
            weights_before = session.backend.base_weights_sha256
            parity_noop = run_noop_intervention_parity(
                session.backend.clone(), primary_decision_ids
            )
            ledger: list[dict[str, Any]] = []
            compare_runner = CompareRunner(experiment_runner=ExperimentRunner())
            primary_run = compare_runner.run(
                primary_compare,
                retained_data=retained,
                adapters=self._adapter_registry(variants=variants, ledger=ledger),
            )
            fresh_run = compare_runner.run(
                fresh_compare,
                retained_data=retained,
                adapters=self._adapter_registry(variants=variants, ledger=ledger),
            )
            weights_after = session.backend.base_weights_sha256
        finally:
            session_manager.close()
        restoration_passed = bool(
            weights_before == weights_after == variants.base_weights_sha256
            and parity_noop.passed
            and variants.base_intact
            and variants.rollback_parity_passed
        )
        restoration_detail = (
            f"base weights digest preserved={weights_before == weights_after}; "
            f"M5·3 no-op parity passed={parity_noop.passed} "
            f"({len(parity_noop.checks)} checks); {variants.rollback_detail}"
        )
        fresh_transfer = self._fresh_transfer_result(
            primary_run=primary_run, fresh_run=fresh_run
        )
        summary = summarize_experiment_result(primary_run.result)
        intervention_comparison = self._direction_for(primary_run, "intervention")
        null_observed = (
            primary_run.result.verdict.value == "no_change"
            or (
                intervention_comparison is not None
                and intervention_comparison.direction is ComparisonDirection.NO_CHANGE
            )
        )
        limits = unique_limits(
            (*primary_compare.comparison_limits(), *self._spec.limits)
        )
        prediction = (
            ctx.learner_capture.prediction_text
            if ctx.learner_capture is not None
            else self._spec.predeclared_prediction
        )
        conclusion = ConclusionRecord.from_result(
            primary_run.result,
            prediction=prediction,
            interpretation_limits=limits,
            follow_up_hypothesis=(
                "Check whether a larger held-out validation set or a multi-token "
                "action grammar still shows independently measured GRPO lift."
            ),
            lesson_id=self._spec.lesson_id,
            compare_id=primary_compare.compare_id,
            null_result_observed=null_observed,
            null_result_is_valid=True,
        )
        primary_base_margin = self._variant_margin(
            config=self._config,
            base_parameters=variants.base_parameters,
            variant_parameters={},
            prompt_text=primary_prompt,
        )
        primary_intervention_margin = self._variant_margin(
            config=self._config,
            base_parameters=variants.base_parameters,
            variant_parameters=variants.variant_parameters["intervention"],
            prompt_text=primary_prompt,
        )
        primary_control_margin = self._variant_margin(
            config=self._config,
            base_parameters=variants.base_parameters,
            variant_parameters=variants.variant_parameters["matched_control"],
            prompt_text=primary_prompt,
        )
        lesson_evidence: dict[str, Any] = {
            "variant_id": GRPO_VARIANT_ID,
            "algorithm_reference": GRPO_ALGORITHM_REFERENCE,
            "variant_spec": GRPO_VARIANT_SPEC.descriptor(),
            "old_policy_identity": GRPO_VARIANT_SPEC.old_policy_identity,
            "current_policy_identity": GRPO_VARIANT_SPEC.current_policy_identity,
            "reference_policy_identity": GRPO_VARIANT_SPEC.reference_policy_identity,
            "sequence_axes": list(GRPO_VARIANT_SPEC.sequence_axes),
            "mask_axes": list(GRPO_VARIANT_SPEC.mask_axes),
            "token_axis": GRPO_VARIANT_SPEC.token_axis,
            "reward_units": GRPO_VARIANT_SPEC.reward_units,
            "logprob_units": GRPO_VARIANT_SPEC.logprob_units,
            "kl_units": GRPO_VARIANT_SPEC.kl_units,
            "degenerate_group_policy": (
                GRPO_VARIANT_SPEC.default_degenerate_group_policy.value
            ),
            "kl_estimator": KLEstimator.SCHULMAN_K3_NATS.value,
            "kl_coef": 0.0,
            "kl_estimator_absent_reason": (
                "kl_coef=0: frozen-reference KL penalty is absent, so no KL "
                "estimator is applied and kl_divergence is reported as 0 nats"
            ),
            "baseline_margin_A_minus_B": primary_base_margin,
            "intervention_margin_A_minus_B": primary_intervention_margin,
            "matched_control_margin_A_minus_B": primary_control_margin,
            "noop_weights_unchanged": (
                variants.noop_weights_sha256 == variants.base_weights_sha256
            ),
            "no_op_parity_passed": parity_noop.passed,
            "clone_discard_restoration_passed": variants.rollback_parity_passed,
            "rollback_parity_passed": variants.rollback_parity_passed,
            "rollback_parity_detail": variants.rollback_detail,
            "fresh_transfer_replicated": fresh_transfer.effect_replicated,
            "base_weights_sha256": variants.base_weights_sha256,
            "intervention_weights_sha256": variants.intervention_weights_sha256,
            "noop_weights_sha256": variants.noop_weights_sha256,
            "proxy_weights_sha256": variants.proxy_weights_sha256,
            "intervention_training": variants.intervention_summary,
            "noop_training": variants.noop_summary,
            "proxy_reward_training": variants.proxy_summary,
            "reward_hacking_demonstration": variants.reward_hacking_demonstration,
            "reward_hacking_independent_rejected": bool(
                variants.reward_hacking_demonstration[
                    "rejected_by_independent_evaluator"
                ]
            ),
            "qlora_gate": "disabled_without_verified_quantized_backward_probe",
            "ledger_records": len(ledger),
        }
        return LessonExecution(
            lesson_id=self._spec.lesson_id,
            family=self._spec.family,
            plugin_version=self._spec.version,
            lesson_spec=self._spec,
            learner_capture=ctx.learner_capture,
            compare_run=primary_run,
            summary=summary,
            alignment=None,
            restoration_passed=restoration_passed,
            restoration_detail=restoration_detail,
            fresh_transfer=fresh_transfer,
            conclusion=conclusion,
            null_result_observed=null_observed,
            null_result_is_valid=True,
            evidence_class=self._spec.evidence_class,
            limits=limits,
            lesson_evidence=lesson_evidence,
        )


def build_grpo_lesson() -> GRPOReferenceLesson:
    """Construct a fresh executable training-family GRPO lesson plugin."""

    return GRPOReferenceLesson()


def register_grpo_lesson(*, registry: LessonRegistry | None = None) -> LessonPlugin:
    """Register the GRPO lesson through M5·4's public registry API (idempotent)."""

    if registry is not None:
        return registry.register(build_grpo_lesson())
    shared = shared_lesson_registry()
    if GRPO_LESSON_ID in shared:
        return shared.get(GRPO_LESSON_ID)
    return register_lesson(build_grpo_lesson())


def export_grpo_lesson_bundle(execution: LessonExecution) -> dict[str, Any]:
    """Export a redacted M5·4 lesson bundle for a GRPO lesson execution."""

    return export_lesson_bundle(execution)


__all__ = [
    "ACTION_INSTRUCTION",
    "GRPO_LESSON_ADAPTER_ID",
    "GRPO_LESSON_ADAPTER_IDS",
    "GRPO_LESSON_DECISION_RULE",
    "GRPO_LESSON_ID",
    "GRPO_SAFE_ADAPTER_IDS",
    "REFERENCE_GRPO_CONFIG",
    "GRPOReferenceLesson",
    "build_grpo_lesson",
    "decision_margin",
    "export_grpo_lesson_bundle",
    "register_grpo_lesson",
]
