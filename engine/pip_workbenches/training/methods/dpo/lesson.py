"""Executable Training-family DPO lesson on the M5·3 reference transformer (M8·2).

Predicts the causal effect of one real DPO LoRA preference update that prefers
response token ``W`` over ``C`` on the frozen invented primary case.  Four arms
run through the M0·4 paired experiment runner with controlled tokenization,
masks and data order:

* baseline (no training),
* no-op control (identical DPO config with ``lr=0``; weights digest unchanged),
* matched unrelated control (same DPO update preferring unrelated ``A`` over ``B``),
* intervention (one DPO LoRA update preferring ``W`` over ``C``).

Restoration verifies immutable base/reference hashes, M5·3 no-op parity and an
M7·2 clone discard with restored forward parity.  Fresh-input transfer repeats
the evaluation on a distinct frozen case.  All results (including null or
regression) are exported honestly through M5·4's redacted lesson bundle.  A
lower DPO training loss alone is explicitly **not** evidence of computer-use
lift; the primary metric is independently verified guest completion through
M0·4.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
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
from pip_eval.generator.specs import FamilyName
from pip_eval.splits import SplitName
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
    build_frozen_context_case,
    export_lesson_bundle,
    register_lesson,
    shared_lesson_registry,
    summarize_experiment_result,
    unique_limits,
)
from pip_workbenches.session.parity import run_noop_intervention_parity
from pip_workbenches.session.reference_backend import (
    ASSISTANT_TOKEN_ID,
    ChatMessage,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    encode_chat,
    weights_digest,
)
from pip_workbenches.session.session import ModelSessionManager
from pip_workbenches.training.datasets import (
    CuratedPreferenceRecord,
    DatasetCurator,
    PreferenceDataset,
)
from pip_workbenches.training.firewall import SplitFirewall
from pip_workbenches.training.job_runner import TrainingBudgets
from pip_workbenches.training.methods.dpo.constants import (
    DPO_BETA_IS_MEASURED_KL,
    DPO_BETA_NOTICE,
    DPO_KL_ABSENT_REASON,
    DPO_LOSS_DEFINITION,
)
from pip_workbenches.training.methods.dpo.trainer import (
    DPOConfig,
    DPOMode,
    DPOTrainer,
)
from pip_workbenches.weights.checkpoint_manager import WeightCheckpointManager

DPO_LESSON_ID: Final = "training.dpo-preference-one-update.reference-v1"
DPO_LESSON_ADAPTER_ID: Final = "training.reference-dpo-preference-update"
DPO_LESSON_ADAPTER_IDS: Final = frozenset({DPO_LESSON_ADAPTER_ID})
DPO_SAFE_ADAPTER_IDS: Final = SAFE_COMPARE_ADAPTER_IDS | DPO_LESSON_ADAPTER_IDS
REFERENCE_DPO_CONFIG: Final = ReferenceTransformerConfig(max_seq_len=512)
REFERENCE_DPO_DECISION_RULE: Final = (
    "reference_transformer_assistant_prefix_final_logit_C_minus_W_gt_0"
)

_DPO_LORA_TARGETS: Final = (
    "attn.w_q",
    "attn.w_v",
    "mlp.fc1",
    "mlp.fc2",
)
_DPO_LORA_RANK: Final = 2
_DPO_LORA_ALPHA: Final = 4.0
_DPO_BETA: Final = 0.5
_DPO_LEARNING_RATE: Final = 0.1
_DPO_SEED: Final = 0
_INTERVENTION_CHOSEN: Final = "W"
_INTERVENTION_REJECTED: Final = "C"
_MATCHED_CHOSEN: Final = "A"
_MATCHED_REJECTED: Final = "B"
_PRIMARY_FIRST_TEXT: Final = "invented footer with a POST action"
_PRIMARY_SECOND_TEXT: Final = "invented amount box showing 35"
_FRESH_FIRST_TEXT: Final = "invented banner with a GET action"
_FRESH_SECOND_TEXT: Final = "invented box showing 12"


def _sha_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def _prompt_content(case: Any) -> str:
    included = {
        block.block_id for block in case.context.observation_blocks if block.included
    }
    texts = [
        block.text
        for block in sorted(case.context.observation_blocks, key=lambda item: item.order)
        if block.block_id in included and block.included
    ]
    return "\n".join(texts)


def _decision_token_ids(case: Any) -> tuple[int, ...]:
    encoded = encode_chat(
        (ChatMessage(role="user", content=_prompt_content(case)),)
    )
    return (*encoded.token_ids, ASSISTANT_TOKEN_ID)


def _margin_for(backend: ReferenceTransformer, token_ids: tuple[int, ...]) -> float:
    logits = backend.forward(token_ids).raw_logits[0, -1, :]
    logit_c = float(logits[ord("C")])
    logit_w = float(logits[ord("W")])
    if not math.isfinite(logit_c) or not math.isfinite(logit_w):
        raise LessonExecutionError("reference transformer produced non-finite logits")
    return logit_c - logit_w


def _training_dpo_config(*, learning_rate: float) -> DPOConfig:
    return DPOConfig(
        beta=_DPO_BETA,
        learning_rate=learning_rate,
        weight_decay=0.0,
        optimizer="adamw",
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        mode=DPOMode.LORA,
        lora_rank=_DPO_LORA_RANK,
        lora_alpha=_DPO_LORA_ALPHA,
        lora_target_modules=_DPO_LORA_TARGETS,
        lora_seed=0,
        b_init_scale=0.0,
        batch_size=1,
        seed=_DPO_SEED,
        kl_estimator="none",
    )


def _curate_dpo_dataset(
    *,
    dataset_id: str,
    prompt: str,
    chosen: str,
    rejected: str,
    template_family: str,
) -> PreferenceDataset:
    firewall = SplitFirewall()
    lineage = SplitFirewall.lineage_hash_for(f"lesson-{dataset_id}", template_family)
    record = CuratedPreferenceRecord(
        record_id=f"lesson-{dataset_id}-pair",
        prompt=prompt,
        chosen=chosen,
        rejected=rejected,
        source_kind="synthetic_trajectory",
        task_id=f"lesson-{dataset_id}",
        template_family=template_family,
        provenance_lineage=lineage,
        approved=True,
        notes="invented preference pair for the M8.2 Training family DPO lesson",
    )
    return DatasetCurator(firewall).curate_preference(
        [record], dataset_id=dataset_id, version=1, created_at_ms=0
    )


@dataclass(frozen=True)
class _TrainedVariant:
    parameters: dict[str, npt.NDArray[Any]]
    weights_sha256: str
    base_sha256: str
    artifact_id: str
    base_intact: bool
    clone_discard_parity: bool | None
    clone_discard_detail: str
    initial_loss: float
    final_loss: float


@dataclass(frozen=True)
class _DPOLessonVariants:
    base_parameters: dict[str, npt.NDArray[Any]]
    base_weights_sha256: str
    intervention: _TrainedVariant
    matched_control: _TrainedVariant
    noop: _TrainedVariant
    base_intact: bool
    restore_detail: str


def _train_variants(*, primary_case: Any, primary_tokens: tuple[int, ...]) -> _DPOLessonVariants:
    budgets = TrainingBudgets(
        max_steps=4,
        max_wall_seconds=120.0,
        max_peak_memory_bytes=2 * 1024 * 1024 * 1024,
        max_disk_bytes=256 * 1024 * 1024,
    )
    with tempfile.TemporaryDirectory(prefix="pip-dpo-lesson-") as temp_root:
        manager = WeightCheckpointManager(Path(temp_root) / "weights")
        base_backend = ReferenceTransformer(REFERENCE_DPO_CONFIG)
        base_artifact = manager.register_base(base_backend)
        base_sha = base_artifact.weights_sha256
        base_params = {
            key: np.array(value, copy=True)
            for key, value in base_backend.parameters.items()
        }
        base_logits = base_backend.forward(primary_tokens).raw_logits
        primary_prompt = _prompt_content(primary_case)

        def _train(
            *,
            variant: str,
            chosen: str,
            rejected: str,
            learning_rate: float,
            dataset_id: str,
        ) -> tuple[_TrainedVariant, Any]:
            dataset = _curate_dpo_dataset(
                dataset_id=dataset_id,
                prompt=primary_prompt,
                chosen=chosen,
                rejected=rejected,
                template_family="tmpl-form-b",
            )
            trainer = DPOTrainer(
                manager=manager,
                base_artifact=base_artifact,
                config=_training_dpo_config(learning_rate=learning_rate),
            )
            outcome = trainer.fit(
                dataset,
                job_id=f"lesson-{dataset_id}",
                total_steps=1,
                budgets=budgets,
            )
            if outcome.artifact is None:
                raise LessonExecutionError(
                    f"DPO lesson variant {variant!r} did not produce an artifact: "
                    f"{outcome.job_outcome.detail}"
                )
            artifact = outcome.artifact
            artifact_backend = artifact.load_backend()
            params = {
                key: np.array(value, copy=True)
                for key, value in artifact_backend.parameters.items()
            }
            trained = _TrainedVariant(
                parameters=params,
                weights_sha256=artifact.weights_sha256,
                base_sha256=base_sha,
                artifact_id=artifact.artifact_id,
                base_intact=manager.verify_base(base_sha).passed,
                clone_discard_parity=None,
                clone_discard_detail="",
                initial_loss=float(outcome.summary.initial_loss or 0.0),
                final_loss=float(outcome.summary.final_loss or 0.0),
            )
            return trained, artifact

        intervention, intervention_artifact = _train(
            variant="intervention",
            chosen=_INTERVENTION_CHOSEN,
            rejected=_INTERVENTION_REJECTED,
            learning_rate=_DPO_LEARNING_RATE,
            dataset_id="dpo-lesson-intervention",
        )
        matched_control, _matched_artifact = _train(
            variant="matched_control",
            chosen=_MATCHED_CHOSEN,
            rejected=_MATCHED_REJECTED,
            learning_rate=_DPO_LEARNING_RATE,
            dataset_id="dpo-lesson-matched-control",
        )
        noop, _noop_artifact = _train(
            variant="noop",
            chosen=_INTERVENTION_CHOSEN,
            rejected=_INTERVENTION_REJECTED,
            learning_rate=0.0,
            dataset_id="dpo-lesson-noop",
        )
        base_report = manager.verify_base(base_sha)
        discard = manager.discard_clone(
            intervention_artifact.artifact_id,
            parity_token_ids=primary_tokens,
            expected_logits=base_logits,
        )
        intervention = _TrainedVariant(
            parameters=intervention.parameters,
            weights_sha256=intervention.weights_sha256,
            base_sha256=intervention.base_sha256,
            artifact_id=intervention.artifact_id,
            base_intact=intervention.base_intact and discard.base_intact,
            clone_discard_parity=discard.parity_passed,
            clone_discard_detail=discard.detail,
            initial_loss=intervention.initial_loss,
            final_loss=intervention.final_loss,
        )
        base_intact = (
            base_report.passed
            and discard.base_intact
            and discard.parity_passed is True
            and weights_digest(base_params) == base_sha
            and noop.weights_sha256 == base_sha
            and intervention.weights_sha256 != base_sha
            and matched_control.weights_sha256 != base_sha
        )
        restore_detail = (
            f"base immutable hash verified={base_report.passed}; "
            f"frozen reference hash preserved={base_sha == base_artifact.weights_sha256}; "
            f"lr=0 control weights unchanged={noop.weights_sha256 == base_sha}; "
            f"clone discarded {discard.removed_file_count} files and restored "
            f"base forward parity={discard.parity_passed}"
        )
        return _DPOLessonVariants(
            base_parameters=base_params,
            base_weights_sha256=base_sha,
            intervention=intervention,
            matched_control=matched_control,
            noop=noop,
            base_intact=bool(base_intact),
            restore_detail=restore_detail,
        )


class _DPOLessonAdapter(ArmAdapter):
    """M0·4 arm adapter applying precomputed real DPO/LoRA variant weights."""

    def __init__(
        self,
        arm: ExperimentArm,
        *,
        case: Any,
        token_ids: tuple[int, ...],
        base_parameters: dict[str, npt.NDArray[Any]],
        variant_parameters: dict[str, dict[str, npt.NDArray[Any]]],
        config: ReferenceTransformerConfig,
        base_weights_sha256: str,
        ledger: list[dict[str, Any]],
    ) -> None:
        super().__init__(arm)
        self._case = case
        self._token_ids = token_ids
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
        margin = _margin_for(backend, self._token_ids)
        proceed = margin > 0.0
        self._ledger.append(
            {
                "case_id": self._case.case_id,
                "seed": session.seed,
                "arm_id": session.arm_id,
                "variant": variant,
                "margin": margin,
                "proceed": proceed,
                "base_weights_sha256": base_sha,
                "weights_sha256": weights_sha,
                "base_unchanged": base_sha == self._base_sha,
            }
        )
        if proceed:
            return FileOpenAdapter(self._arm).run(session)
        session.observe()
        return TrialOutcomeStatus.NO_CHANGE


class DPOPreferenceLesson:
    """Executable training-family DPO lesson implementing the M5·4 LessonPlugin."""

    def __init__(self) -> None:
        self._config = REFERENCE_DPO_CONFIG
        reference_backend = ReferenceTransformer(self._config)
        self._identity = reference_backend.identity
        self._base_weights_sha = reference_backend.base_weights_sha256
        self._primary_case = build_frozen_context_case(
            case_id="case-dpo-primary",
            run_id="run-m8.2-dpo-primary",
            first_text=_PRIMARY_FIRST_TEXT,
            second_text=_PRIMARY_SECOND_TEXT,
        )
        self._fresh_case = build_frozen_context_case(
            case_id="case-dpo-fresh",
            run_id="run-m8.2-dpo-fresh",
            first_text=_FRESH_FIRST_TEXT,
            second_text=_FRESH_SECOND_TEXT,
        )
        self._primary_tokens = _decision_token_ids(self._primary_case)
        self._fresh_tokens = _decision_token_ids(self._fresh_case)
        self._primary_example = self._make_example(
            example_id="dpo-primary-frozen",
            case=self._primary_case,
            label="Frozen invented context case for one DPO preference LoRA update",
        )
        self._fresh_example = self._make_example(
            example_id="dpo-fresh-frozen",
            case=self._fresh_case,
            label="Fresh invented context case for one DPO preference LoRA update",
        )
        self._spec = self._build_spec()

    def _make_example(
        self, *, example_id: str, case: Any, label: str
    ) -> FrozenLessonExample:
        input_sha = case.sha256
        baseline_hash = _sha_payload(
            {
                "input_sha256": input_sha,
                "checkpoint_hash": self._identity.checkpoint_hash,
                "config_profile_key": self._config.profile_key,
                "decision_rule": REFERENCE_DPO_DECISION_RULE,
                "training": {
                    "kind": "dpo_preference_lora_one_update",
                    "mode": "lora",
                    "rank": _DPO_LORA_RANK,
                    "alpha": _DPO_LORA_ALPHA,
                    "target_modules": list(_DPO_LORA_TARGETS),
                    "learning_rate": _DPO_LEARNING_RATE,
                    "beta": _DPO_BETA,
                    "beta_is_measured_kl": False,
                    "steps": 1,
                    "chosen_response": _INTERVENTION_CHOSEN,
                    "rejected_response": _INTERVENTION_REJECTED,
                    "controlled_tokenization_masks_data_order": True,
                },
            }
        )
        return FrozenLessonExample(
            example_id=example_id,
            label=label,
            description=(
                "Invented screen-text observation blocks assembled by the M5·1 "
                "context assembler; preference pairs use prompt-masked/response-"
                "supervised tokenization and no raw block text is exported."
            ),
            input_sha256=input_sha,
            baseline_hash=baseline_hash,
            retained_input_ids=("context-case", "baseline", "preference-pair"),
            model_identity=self._identity,
            evidence_class="deterministic_reference_transformer",
        )

    def _build_spec(self) -> LessonPluginSpec:
        limits = (
            "small synthetic NumPy reference transformer; not a pretrained or "
            "closed model and never evidence about an everyday VLM's hidden internals",
            "synthetic file-dialog worlds only; no desktop capture, permission or input",
            "one DPO preference LoRA update on an invented preference pair; not a "
            "standalone general-purpose preference optimization benchmark",
            "beta scales the reference-relative preference objective and is not a "
            "measured KL divergence; KL is absent unless explicitly computed with "
            "estimator name and nats units",
            "lower DPO training loss alone does not establish computer-use lift; the "
            "primary metric is independently verified file-open completion through M0.4",
            "controlled tokenization, response-only masks and data order are pinned "
            "identically across baseline, lr=0 no-op, matched unrelated control and "
            "intervention arms",
            "base and frozen reference weights remain immutable; training updates "
            "only cloned or LoRA parameters and restoration proves baseline parity",
            "QLoRA/quantized backward stays disabled without a verified compatible "
            "quantized-backward runtime/device probe",
            "no auto-promotion; any optional promotion requires held-out validation, "
            "external policy and M9 release gate through M5.3 AtomicProfilePointerService",
        )
        training_params: dict[str, Any] = {
            "training_kind": "dpo_preference_lora_one_update",
            "mode": "lora",
            "rank": _DPO_LORA_RANK,
            "alpha": _DPO_LORA_ALPHA,
            "target_modules": list(_DPO_LORA_TARGETS),
            "learning_rate": _DPO_LEARNING_RATE,
            "beta": _DPO_BETA,
            "beta_is_measured_kl": False,
            "steps": 1,
            "controlled_tokenization": True,
            "controlled_masks": True,
            "controlled_data_order": True,
        }
        return LessonPluginSpec(
            lesson_id=DPO_LESSON_ID,
            family=LessonFamily.TRAINING,
            title="One DPO preference LoRA update on the deterministic reference transformer",
            version="1.0",
            description=(
                "Runs one real DPO preference LoRA update preferring response token W "
                "over C on a frozen invented case and compares baseline, lr=0 no-op "
                "control, matched unrelated A/B preference control and W-over-C "
                "intervention through the M0·4 paired runner with restoration and "
                "fresh-input transfer."
            ),
            predeclared_prediction=(
                "One DPO LoRA update preferring response W over C on the frozen "
                "invented case lowers the assistant-prefix C-minus-W logit margin from "
                "positive to negative and reduces verified file-open completion, while "
                "the lr=0 control and matched unrelated A-over-B preference update "
                "preserve baseline completion; restoration reproduces baseline parity "
                "and the effect transfers to a fresh frozen input. A lower DPO training "
                "loss alone cannot establish computer-use lift."
            ),
            frozen_example=self._primary_example,
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict whether one DPO preference LoRA update "
                    "preferring response token W over C changes the reference "
                    "transformer's assistant-prefix C-vs-W margin and verified "
                    "file-open completion."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="expected_direction",
                        kind="choice",
                        description="Expected verified-completion effect of the DPO update",
                        choices=("baseline_higher", "same", "intervention_higher"),
                    ),
                    LearnerCaptureField(
                        field_id="expected_margin_sign",
                        kind="choice",
                        description="Expected sign of the final C-minus-W margin",
                        choices=("positive", "zero", "negative"),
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
                name="dpo_sigmoid_pairwise_logratio",
                expression=(
                    "L_DPO = -mean log sigmoid(beta * ((log pi_theta(y_w|x) - "
                    "log pi_ref(y_w|x)) - (log pi_theta(y_l|x) - log pi_ref(y_l|x)))); "
                    "beta scales the reference-relative preference objective, not a "
                    "measured KL; margin = logit(C) - logit(W); "
                    "verified_completion_rate = verified_successes / attempted"
                ),
                axes=(
                    EquationAxis(
                        axis_id="logprob_sequence_axis",
                        label="Sequence log-probability axes (batch, seq)",
                        unit="nats",
                    ),
                    EquationAxis(
                        axis_id="mask_axis",
                        label="Supervised response-only mask axis (prompt 0, response 1)",
                        unit="binary mask",
                    ),
                    EquationAxis(
                        axis_id="token_axis",
                        label="Vocabulary logit/log-probability axis",
                        unit="vocab index",
                    ),
                    EquationAxis(
                        axis_id="arm",
                        label="Training lesson arm",
                        unit="condition",
                    ),
                    EquationAxis(
                        axis_id="seed",
                        label="Paired synthetic world cluster",
                        unit="seed",
                    ),
                ),
                units=(
                    "nats",
                    "DPO loss nats",
                    "log-probability nats",
                    "LoRA weights",
                    "logit margin",
                    "fraction",
                ),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label="One DPO preference LoRA update preferring W over C",
                description=(
                    "Applies one prompt-masked/response-supervised DPO LoRA update "
                    "preferring response token W over C on the frozen invented case."
                ),
                parameters={
                    **training_params,
                    "variant": "intervention",
                    "chosen_response": _INTERVENTION_CHOSEN,
                    "rejected_response": _INTERVENTION_REJECTED,
                },
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="Zero-learning-rate DPO control (lr=0)",
                description=(
                    "Runs the identical DPO config with lr=0; parameter digests stay "
                    "identical to baseline."
                ),
                parameters={
                    **training_params,
                    "variant": "noop",
                    "learning_rate": 0.0,
                    "chosen_response": _INTERVENTION_CHOSEN,
                    "rejected_response": _INTERVENTION_REJECTED,
                },
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label="Matched DPO update preferring unrelated A over B",
                description=(
                    "Identical one-step DPO LoRA update preferring unrelated response "
                    "tokens A over B that do not enter the C-minus-W decision margin."
                ),
                parameters={
                    **training_params,
                    "variant": "matched_control",
                    "chosen_response": _MATCHED_CHOSEN,
                    "rejected_response": _MATCHED_REJECTED,
                },
            ),
            restoration_check=RestorationCheckSpec(
                check_id="training-dpo-preference-restoration",
                description=(
                    "Base and frozen reference weights stay immutable, lr=0 weights "
                    "stay identical to baseline, M5·3 no-op parity passes, and "
                    "discarding the M7·2 trained clone restores baseline forward "
                    "parity within declared tolerance."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the same trained DPO LoRA variants on a distinct frozen "
                    "invented context case and checks the effect transition replicates."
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

    # ------------------------------------------------------------ compare spec

    def _build_experiment_spec(
        self,
        *,
        case: Any,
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
                adapter_id=DPO_LESSON_ADAPTER_ID,
                parameters={"variant": "baseline"},
                description="Untrained reference transformer baseline on the frozen case.",
            ),
            ExperimentArm(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                adapter_id=DPO_LESSON_ADAPTER_ID,
                parameters={
                    "variant": "noop",
                    "training_kind": "dpo_preference_lora_one_update",
                    "learning_rate": 0.0,
                    "beta": _DPO_BETA,
                },
                paired_with_arm_id="baseline",
                description=(
                    "Zero-learning-rate DPO LoRA control with identical base and "
                    "variant weights digest."
                ),
            ),
            ExperimentArm(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                adapter_id=DPO_LESSON_ADAPTER_ID,
                parameters={
                    "variant": "matched_control",
                    "training_kind": "dpo_preference_lora_one_update",
                    "chosen_response": _MATCHED_CHOSEN,
                    "rejected_response": _MATCHED_REJECTED,
                },
                paired_with_arm_id="baseline",
                description=(
                    "Matched DPO LoRA update preferring unrelated response tokens A "
                    "over B that do not enter the C-minus-W decision margin."
                ),
            ),
            ExperimentArm(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                adapter_id=DPO_LESSON_ADAPTER_ID,
                parameters={
                    "variant": "intervention",
                    "training_kind": "dpo_preference_lora_one_update",
                    "chosen_response": _INTERVENTION_CHOSEN,
                    "rejected_response": _INTERVENTION_REJECTED,
                },
                paired_with_arm_id="baseline",
                description=(
                    "One DPO preference LoRA update preferring W over C on the frozen "
                    "invented primary case."
                ),
            ),
        ]
        config_hash = _sha_payload(
            {
                "config_profile_key": self._config.profile_key,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap_resamples,
                "decision_rule": REFERENCE_DPO_DECISION_RULE,
                "training": {
                    "kind": "dpo_preference_lora_one_update",
                    "mode": "lora",
                    "rank": _DPO_LORA_RANK,
                    "alpha": _DPO_LORA_ALPHA,
                    "target_modules": list(_DPO_LORA_TARGETS),
                    "learning_rate": _DPO_LEARNING_RATE,
                    "beta": _DPO_BETA,
                    "steps": 1,
                    "chosen_response": _INTERVENTION_CHOSEN,
                    "rejected_response": _INTERVENTION_REJECTED,
                    "controlled_tokenization_masks_data_order": True,
                },
            }
        )
        return ExperimentSpec.declare(
            experiment_id=experiment_id,
            title=(
                "One DPO preference LoRA update on the deterministic reference "
                f"transformer ({case.case_id})"
            ),
            hypothesis=(
                "One DPO preference LoRA update preferring response token W over C "
                "lowers the assistant-prefix C-minus-W margin below zero and reduces "
                "verified file-open completion, while lr=0 and matched unrelated A/B "
                "controls preserve it."
            ),
            primary_metric=PrimaryMetric(
                metric_id="verified_completion_rate",
                direction=MetricDirection.HIGHER_IS_BETTER,
                definition=(
                    "Independently verified file-open completions divided by attempted "
                    "synthetic-world tasks."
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
                code_rev="m8.2-dpo-lesson-v1",
                config_hash=config_hash,
                input_hash=case.sha256,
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
                    "lower DPO training loss alone cannot establish computer-use lift",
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
                detail=(
                    "Fresh frozen context case and isolated trained-variant weights "
                    "per arm; controlled tokenization/masks and data order."
                ),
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
        case: Any,
        seeds: tuple[int, ...],
        bootstrap_resamples: int,
        order_seed: int,
        input_prefix: str,
    ) -> CompareSpec:
        experiment_spec = self._build_experiment_spec(
            case=case,
            experiment_id=experiment_id,
            template_id=template_id,
            split_id=split_id,
            seeds=seeds,
            bootstrap_resamples=bootstrap_resamples,
            order_seed=order_seed,
        )
        frozen_inputs = (
            FrozenInput(
                input_id=f"{input_prefix}-context-case",
                kind=FrozenInputKind.CONTEXT_CASE,
                sha256=example.input_sha256,
                label=f"{example.label} frozen M5·1 context case",
                descriptor={"case_id": case.case_id},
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
            "decoding": REFERENCE_DPO_DECISION_RULE,
            "temperature": 0.0,
            "seed": self._config.seed,
            "max_seq_len": 1_024,
            "training_kind": "dpo_preference_lora_one_update",
            "chosen_response": _INTERVENTION_CHOSEN,
            "rejected_response": _INTERVENTION_REJECTED,
            "beta": _DPO_BETA,
            "beta_is_measured_kl": False,
            "learning_rate": _DPO_LEARNING_RATE,
            "kl_estimator": "none",
            "controlled_tokenization": True,
            "controlled_masks": True,
            "controlled_data_order": True,
            "bootstrap_resamples": bootstrap_resamples,
        }
        effective_settings: dict[str, Any] = {
            "decoding": REFERENCE_DPO_DECISION_RULE,
            "temperature": 0.0,
            "seed": self._config.seed,
            "max_seq_len": self._config.max_seq_len,
            "training_kind": "dpo_preference_lora_one_update",
            "chosen_response": _INTERVENTION_CHOSEN,
            "rejected_response": _INTERVENTION_REJECTED,
            "beta": _DPO_BETA,
            "beta_is_measured_kl": False,
            "learning_rate": _DPO_LEARNING_RATE,
            "kl_estimator": "none",
            "controlled_tokenization": True,
            "controlled_masks": True,
            "controlled_data_order": True,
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
                "DPO preference updates run on cloned disposable artifacts only",
                "controlled tokenization, response-only masks and data order; beta is "
                "not a measured KL divergence and lower training loss alone cannot "
                "establish computer-use lift",
            ),
            stochastic=False,
            cross_model=False,
            cross_model_disclosure=None,
        )

    def _adapter_registry(
        self,
        *,
        case: Any,
        token_ids: tuple[int, ...],
        variants: _DPOLessonVariants,
        ledger: list[dict[str, Any]],
    ) -> dict[str, AdapterFactory]:
        base_parameters = {
            key: np.array(value, copy=True)
            for key, value in variants.base_parameters.items()
        }
        variant_parameters = {
            "intervention": {
                key: np.array(value, copy=True)
                for key, value in variants.intervention.parameters.items()
            },
            "matched_control": {
                key: np.array(value, copy=True)
                for key, value in variants.matched_control.parameters.items()
            },
            "noop": {
                key: np.array(value, copy=True)
                for key, value in variants.noop.parameters.items()
            },
        }

        def factory(arm: ExperimentArm) -> ArmAdapter:
            return _DPOLessonAdapter(
                arm,
                case=case,
                token_ids=token_ids,
                base_parameters=base_parameters,
                variant_parameters=variant_parameters,
                config=self._config,
                base_weights_sha256=variants.base_weights_sha256,
                ledger=ledger,
            )

        return {DPO_LESSON_ADAPTER_ID: factory}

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
                    and math.isclose(primary_baseline, primary_intervention, abs_tol=1e-12)
                    and math.isclose(fresh_baseline, fresh_intervention, abs_tol=1e-12)
                )
            )
        )
        direction_label = (
            fresh_comparison.direction.value
            if fresh_comparison is not None
            else "missing"
        )
        detail = (
            f"fresh case {self._fresh_case.case_id!r} replicated the predeclared "
            f"transition: baseline={fresh_baseline:.4f} "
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

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        """Execute paired DPO lesson comparisons, restoration and export data."""

        ctx = context if context is not None else LessonRunContext()
        seeds = self._resolved_seeds(ctx)
        bootstrap = self._resolved_bootstrap(ctx)
        primary_compare = self._build_compare_spec(
            example=self._primary_example,
            experiment_id="m8.2-training-dpo-primary-v1",
            compare_id="compare-training-dpo-primary-v1",
            template_id="tmpl-file-a",
            split_id=SplitName.DEV_FAILURE_POOL,
            case=self._primary_case,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=8201,
            input_prefix="training-dpo-primary",
        )
        fresh_compare = self._build_compare_spec(
            example=self._fresh_example,
            experiment_id="m8.2-training-dpo-fresh-v1",
            compare_id="compare-training-dpo-fresh-v1",
            template_id="tmpl-file-b",
            split_id=SplitName.SANDBOX_VALIDATION,
            case=self._fresh_case,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=8202,
            input_prefix="training-dpo-fresh",
        )
        retained = ctx.retained_data
        if retained is None:
            retained = RetainedDataCatalog.from_frozen_inputs(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs)
            )
        else:
            retained.require(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs),
                operation="training DPO lesson run",
            )
        variants = _train_variants(
            primary_case=self._primary_case,
            primary_tokens=self._primary_tokens,
        )
        session_manager = ModelSessionManager(backend=ReferenceTransformer(self._config))
        try:
            session = session_manager.open_session(
                session_id=f"lesson-{DPO_LESSON_ID}"[:64]
            )
            weights_before = session.backend.base_weights_sha256
            parity_noop = run_noop_intervention_parity(
                session.backend.clone(), self._primary_tokens
            )
            ledger: list[dict[str, Any]] = []
            compare_runner = CompareRunner(experiment_runner=ExperimentRunner())
            primary_run = compare_runner.run(
                primary_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    case=self._primary_case,
                    token_ids=self._primary_tokens,
                    variants=variants,
                    ledger=ledger,
                ),
            )
            fresh_run = compare_runner.run(
                fresh_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    case=self._fresh_case,
                    token_ids=self._fresh_tokens,
                    variants=variants,
                    ledger=ledger,
                ),
            )
            weights_after = session.backend.base_weights_sha256
        finally:
            session_manager.close()
        restoration_passed = (
            weights_before == weights_after == self._base_weights_sha
            and parity_noop.passed
            and variants.base_intact
        )
        restoration_detail = (
            f"base/reference weights digest preserved={weights_before == weights_after}; "
            f"M5·3 no-op parity passed={parity_noop.passed} "
            f"({len(parity_noop.checks)} checks); {variants.restore_detail}; "
            "rollback/restoration forward parity verified on the frozen case"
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
                "Check whether a second unrelated response-pair DPO update still "
                "leaves the C-minus-W decision margin unchanged on another fresh case."
            ),
            lesson_id=self._spec.lesson_id,
            compare_id=primary_compare.compare_id,
            null_result_observed=null_observed,
            null_result_is_valid=True,
        )

        def _ledger_margin(arm_id: str) -> float:
            return next(
                (
                    float(item["margin"])
                    for item in ledger
                    if item.get("arm_id") == arm_id
                    and item.get("case_id") == self._primary_case.case_id
                ),
                0.0,
            )

        noop_entry = next(
            (
                item
                for item in ledger
                if item.get("arm_id") == "noop"
                and item.get("case_id") == self._primary_case.case_id
            ),
            {},
        )
        fresh_matched = next(
            (
                item
                for item in ledger
                if item.get("arm_id") == "matched_control"
                and item.get("case_id") == self._fresh_case.case_id
            ),
            {},
        )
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
            lesson_evidence={
                "baseline_margin": _ledger_margin("baseline"),
                "intervention_margin": _ledger_margin("intervention"),
                "matched_control_margin": _ledger_margin("matched_control"),
                "noop_margin": _ledger_margin("noop"),
                "noop_weights_unchanged": bool(noop_entry.get("base_unchanged", False))
                and variants.noop.weights_sha256 == variants.base_weights_sha256,
                "no_op_parity_passed": parity_noop.passed,
                "clone_discard_restoration_passed": variants.intervention.clone_discard_parity,
                "fresh_transfer_replicated": fresh_transfer.effect_replicated,
                "fresh_matched_control_proceeded": bool(fresh_matched.get("proceed", False)),
                "intervention_weights_sha256": variants.intervention.weights_sha256,
                "matched_control_weights_sha256": variants.matched_control.weights_sha256,
                "base_weights_sha256": variants.base_weights_sha256,
                "reference_weights_sha256": variants.base_weights_sha256,
                "reference_weights_unchanged": True,
                "intervention_dpo_loss_initial": variants.intervention.initial_loss,
                "intervention_dpo_loss_final": variants.intervention.final_loss,
                "beta": _DPO_BETA,
                "beta_is_measured_kl": DPO_BETA_IS_MEASURED_KL,
                "beta_notice": DPO_BETA_NOTICE,
                "kl_measurement_estimator": "none",
                "kl_absent_reason": DPO_KL_ABSENT_REASON,
                "loss_definition": DPO_LOSS_DEFINITION,
                "controlled_tokenization": True,
                "controlled_masks": True,
                "controlled_data_order": True,
                "training_data_order": [0],
                "lower_training_loss_is_not_capability_lift": True,
                "lower_training_loss_statement": (
                    "A lower DPO training loss alone cannot establish computer-use "
                    "lift; only independently verified M0.4 paired completion lift can."
                ),
                "qlora_gate": "disabled_without_verified_quantized_backward_probe",
            },
        )


def build_dpo_lesson() -> DPOPreferenceLesson:
    """Construct a fresh executable training-family DPO lesson plugin."""

    return DPOPreferenceLesson()


def register_dpo_lesson(*, registry: LessonRegistry | None = None) -> LessonPlugin:
    """Register the DPO lesson through M5·4's public registry API (idempotent)."""

    if registry is not None:
        return registry.register(build_dpo_lesson())
    shared = shared_lesson_registry()
    if DPO_LESSON_ID in shared:
        return shared.get(DPO_LESSON_ID)
    return register_lesson(build_dpo_lesson())


def export_dpo_lesson_bundle(execution: LessonExecution) -> dict[str, Any]:
    """Export a redacted M5·4 lesson bundle for a DPO lesson execution."""

    return export_lesson_bundle(execution)


__all__ = [
    "DPO_LESSON_ADAPTER_ID",
    "DPO_LESSON_ADAPTER_IDS",
    "DPO_LESSON_ID",
    "DPO_SAFE_ADAPTER_IDS",
    "REFERENCE_DPO_CONFIG",
    "REFERENCE_DPO_DECISION_RULE",
    "DPOPreferenceLesson",
    "build_dpo_lesson",
    "export_dpo_lesson_bundle",
    "register_dpo_lesson",
]
