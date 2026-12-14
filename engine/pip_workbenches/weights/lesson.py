"""Executable Weights-family lesson on the M5·3 reference transformer (M7·2).

Predicts the causal effect of a rank-1 surgical edit on ``lm_head.weight``
(reducing the token-``C`` column to 10% of its value), then compares four arms
through the M0·4 paired experiment runner:

* baseline (no edit),
* no-op control (explicit no-op clone, identical weights hash),
* targeted rank-1 surgical edit,
* matched unrelated control (the same rank-1 column edit on an unrelated
  token column whose logit does not enter the ``C``-vs-``W`` decision margin).

The primary run uses one frozen invented context case; fresh-input transfer
uses a distinct frozen case. Restoration proves immutable base hashes plus M5·3
no-op parity and an M7·2 cloned-checkpoint discard with restored forward parity.

Limits state explicitly that interpolation endpoint assumptions (alpha=0 -> A,
alpha=1 -> B) belong to linear/SLERP merging only and are not assumed for TIES,
DARE or task-vector algorithms.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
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
    ChatMessage,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    encode_chat,
)
from pip_workbenches.session.session import ModelSessionManager
from pip_workbenches.weights.checkpoint_manager import WeightCheckpointManager
from pip_workbenches.weights.merging import MERGE_ALGORITHM_REVISIONS
from pip_workbenches.weights.surgery import WeightSurgeon, measure_forward_effect

WEIGHTS_LESSON_ID: Final = "weights.rank1-column-edit.reference-v1"
WEIGHTS_LESSON_ADAPTER_ID: Final = "weights.reference-rank1-surgery"
WEIGHTS_LESSON_ADAPTER_IDS: Final = frozenset({WEIGHTS_LESSON_ADAPTER_ID})
WEIGHTS_SAFE_ADAPTER_IDS: Final = SAFE_COMPARE_ADAPTER_IDS | WEIGHTS_LESSON_ADAPTER_IDS
REFERENCE_WEIGHTS_CONFIG: Final = ReferenceTransformerConfig(max_seq_len=512)
REFERENCE_WEIGHTS_DECISION_RULE: Final = (
    "reference_transformer_final_position_logit_C_minus_W_gt_0"
)

_DECISION_TOKEN_C: Final = ord("C")
_DECISION_TOKEN_W: Final = ord("W")
_CONTROL_TOKEN_A: Final = ord("A")
_EDIT_COLUMN_SCALE: Final = 0.1
_TARGET_TENSOR: Final = "lm_head.weight"


def _sha_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def _prompt_token_ids(case: Any) -> tuple[int, ...]:
    included = {
        block.block_id for block in case.context.observation_blocks if block.included
    }
    texts = [
        block.text
        for block in sorted(case.context.observation_blocks, key=lambda item: item.order)
        if block.block_id in included and block.included
    ]
    return encode_chat(
        (ChatMessage(role="user", content="\n".join(texts)),)
    ).token_ids


class _WeightsLessonAdapter(ArmAdapter):
    """M0·4 arm adapter executing a predeclared cloned weight surgery effect."""

    def __init__(
        self,
        arm: ExperimentArm,
        *,
        case: Any,
        token_ids: tuple[int, ...],
        base_parameters: dict[str, npt.NDArray[Any]],
        edited_parameters: dict[str, dict[str, npt.NDArray[Any]]],
        config: ReferenceTransformerConfig,
        base_weights_sha256: str,
        ledger: list[dict[str, Any]],
    ) -> None:
        super().__init__(arm)
        self._case = case
        self._token_ids = token_ids
        self._base_parameters = base_parameters
        self._edited_parameters = edited_parameters
        self._config = config
        self._base_sha = base_weights_sha256
        self._ledger = ledger

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        edit_kind = str(self._arm.parameters.get("edit_kind", "none"))
        backend = ReferenceTransformer(self._config)
        backend.apply_weight_overrides(self._base_parameters)
        base_sha = backend.base_weights_sha256
        if edit_kind in self._edited_parameters:
            backend.apply_weight_overrides(self._edited_parameters[edit_kind])
        weights_sha = backend.base_weights_sha256
        logits = backend.forward(self._token_ids).raw_logits[0, -1, :]
        logit_c = float(logits[_DECISION_TOKEN_C])
        logit_w = float(logits[_DECISION_TOKEN_W])
        if not math.isfinite(logit_c) or not math.isfinite(logit_w):
            raise LessonExecutionError("reference transformer produced non-finite logits")
        margin = logit_c - logit_w
        proceed = margin > 0.0
        self._ledger.append(
            {
                "case_id": self._case.case_id,
                "seed": session.seed,
                "arm_id": session.arm_id,
                "edit_kind": edit_kind,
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


class WeightsSurgeryLesson:
    """Executable weights-family lesson implementing the M5·4 LessonPlugin protocol."""

    def __init__(self) -> None:
        self._config = REFERENCE_WEIGHTS_CONFIG
        reference_backend = ReferenceTransformer(self._config)
        self._identity = reference_backend.identity
        self._base_parameters = {
            key: np.array(value, copy=True)
            for key, value in reference_backend.parameters.items()
        }
        self._base_weights_sha = reference_backend.base_weights_sha256
        self._edited_parameters = self._build_edited_parameters()
        self._primary_case = build_frozen_context_case(
            case_id="case-weights-primary",
            run_id="run-m7.2-weights-primary",
            first_text="invented footer with a POST action",
            second_text="invented amount box showing 35",
        )
        self._fresh_case = build_frozen_context_case(
            case_id="case-weights-fresh",
            run_id="run-m7.2-weights-fresh",
            first_text="invented banner with a POST action",
            second_text="invented box showing 12",
        )
        self._primary_tokens = _prompt_token_ids(self._primary_case)
        self._fresh_tokens = _prompt_token_ids(self._fresh_case)
        self._primary_example = self._make_example(
            example_id="weights-primary-frozen",
            case=self._primary_case,
            label="Frozen invented context case for weights surgery",
        )
        self._fresh_example = self._make_example(
            example_id="weights-fresh-frozen",
            case=self._fresh_case,
            label="Fresh invented context case for weights surgery",
        )
        self._spec = self._build_spec()

    def _rank1_column_edit(
        self, column_token: int, *, scale: float
    ) -> dict[str, npt.NDArray[Any]]:
        weight = np.asarray(self._base_parameters[_TARGET_TENSOR], dtype=np.float64)
        column = weight[:, column_token]
        one_hot = np.zeros(weight.shape[1], dtype=np.float64)
        one_hot[column_token] = 1.0
        delta = (scale - 1.0) * np.outer(column, one_hot)
        edited = np.asarray(
            weight + delta, dtype=self._config.np_dtype
        )
        return {_TARGET_TENSOR: edited}

    def _build_edited_parameters(self) -> dict[str, dict[str, npt.NDArray[Any]]]:
        return {
            "rank1_lm_head_C_scale_0.1": self._rank1_column_edit(
                _DECISION_TOKEN_C, scale=_EDIT_COLUMN_SCALE
            ),
            "rank1_lm_head_A_scale_0.1": self._rank1_column_edit(
                _CONTROL_TOKEN_A, scale=_EDIT_COLUMN_SCALE
            ),
        }

    def _make_example(
        self, *, example_id: str, case: Any, label: str
    ) -> FrozenLessonExample:
        input_sha = case.sha256
        baseline_hash = _sha_payload(
            {
                "input_sha256": input_sha,
                "checkpoint_hash": self._identity.checkpoint_hash,
                "config_profile_key": self._config.profile_key,
                "decision_rule": REFERENCE_WEIGHTS_DECISION_RULE,
                "edit": {
                    "tensor": _TARGET_TENSOR,
                    "rank": 1,
                    "column_token": ord("C"),
                    "scale": _EDIT_COLUMN_SCALE,
                },
            }
        )
        return FrozenLessonExample(
            example_id=example_id,
            label=label,
            description=(
                "Invented screen-text observation blocks assembled by the M5·1 "
                "context assembler; no raw block text is exported."
            ),
            input_sha256=input_sha,
            baseline_hash=baseline_hash,
            retained_input_ids=("context-case", "baseline"),
            model_identity=self._identity,
            evidence_class="deterministic_reference_transformer",
        )

    def _build_spec(self) -> LessonPluginSpec:
        limits = (
            "small synthetic NumPy reference transformer; not a pretrained or "
            "closed model and never evidence about an everyday VLM's hidden internals",
            "synthetic file-dialog worlds only; no desktop capture, permission or input",
            "weights remain immutable base bytes; all edits occur on cloned checkpoints",
            "interpolation endpoint assumptions (alpha=0 -> A, alpha=1 -> B) apply only "
            "to linear and SLERP merges and are NOT assumed for TIES, DARE or "
            "task-vector algorithms",
        )
        return LessonPluginSpec(
            lesson_id=WEIGHTS_LESSON_ID,
            family=LessonFamily.WEIGHTS,
            title="Rank-1 surgical weight edit on the deterministic reference transformer",
            version="1.0",
            description=(
                "Applies a rank-1 surgical edit scaling one lm_head.weight token column "
                "on cloned weights and compares baseline, no-op, targeted surgical edit "
                "and matched unrelated column edit through the M0·4 paired runner."
            ),
            predeclared_prediction=(
                "Reducing the token-C column of lm_head.weight to 10% of its value "
                "lowers the final-position C-minus-W logit margin from positive to "
                "negative and stops verified file-open completion, while no-op and the "
                "matched unrelated token-A column edit preserve baseline completion; "
                "restoration reproduces baseline parity and the effect transfers to a "
                "fresh frozen input."
            ),
            frozen_example=self._primary_example,
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict whether scaling the lm_head.weight token-C "
                    "column by 0.1 changes the reference transformer's final C-vs-W "
                    "margin and verified file-open completion."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="expected_direction",
                        kind="choice",
                        description="Expected verified-completion effect of the rank-1 edit",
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
                name="rank1_surgical_weight_edit",
                expression=(
                    "delta_W = alpha * u * v^T on lm_head.weight; "
                    "margin = logit(final_pos, 'C') - logit(final_pos, 'W'); "
                    "verified_completion_rate(arm) = verified_successes / attempted"
                ),
                axes=(
                    EquationAxis(
                        axis_id="tensor_axis",
                        label="lm_head.weight output-vocabulary column selector",
                        unit="token column index",
                    ),
                    EquationAxis(
                        axis_id="arm",
                        label="Weight surgery arm",
                        unit="condition",
                    ),
                    EquationAxis(
                        axis_id="seed",
                        label="Paired synthetic world cluster",
                        unit="seed",
                    ),
                    EquationAxis(
                        axis_id="metric",
                        label="Primary metric value",
                        unit="verified completion fraction",
                    ),
                ),
                units=("weight units", "logit margin (logit units)", "steps", "fraction"),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label="Rank-1 edit scaling lm_head.weight token-C column to 10%",
                description="Reduces the token-C lm_head column with a rank-1 delta.",
                parameters={
                    "edit_kind": "rank1_lm_head_C_scale_0.1",
                    "tensor": _TARGET_TENSOR,
                    "column_token": _DECISION_TOKEN_C,
                    "scale": _EDIT_COLUMN_SCALE,
                },
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="No-op control (identical base weights)",
                description="Applies no weight edit; weights digest stays baseline.",
                parameters={"edit_kind": "noop"},
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label="Matched unrelated rank-1 edit on token-A lm_head column",
                description=(
                    "Same rank-1 column edit on an unrelated token column that does not "
                    "enter the C-minus-W decision margin."
                ),
                parameters={
                    "edit_kind": "rank1_lm_head_A_scale_0.1",
                    "tensor": _TARGET_TENSOR,
                    "column_token": _CONTROL_TOKEN_A,
                    "scale": _EDIT_COLUMN_SCALE,
                },
            ),
            restoration_check=RestorationCheckSpec(
                check_id="weights-rank1-restoration",
                description=(
                    "Discarding the cloned intervention artifact reproduces baseline "
                    "forward logits within declared tolerance; immutable base hashes and "
                    "M5·3 no-op parity stay intact."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the same rank-1 column edit on a distinct frozen invented "
                    "context case and checks the effect transition replicates."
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

    # ------------------------------------------------------------ experiment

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
        common_adapter = WEIGHTS_LESSON_ADAPTER_ID
        arms = [
            ExperimentArm(
                arm_id="baseline",
                role=ArmRole.BASELINE,
                adapter_id=common_adapter,
                parameters={"edit_kind": "none"},
                description="Unedited reference transformer baseline on the frozen case.",
            ),
            ExperimentArm(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                adapter_id=common_adapter,
                parameters={"edit_kind": "noop"},
                paired_with_arm_id="baseline",
                description="No-op control with an identical base weights digest.",
            ),
            ExperimentArm(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                adapter_id=common_adapter,
                parameters={
                    "edit_kind": "rank1_lm_head_A_scale_0.1",
                    "tensor": _TARGET_TENSOR,
                    "column_token": _CONTROL_TOKEN_A,
                    "scale": _EDIT_COLUMN_SCALE,
                },
                paired_with_arm_id="baseline",
                description=(
                    "Matched unrelated rank-1 edit on token column A that does not "
                    "enter the C-minus-W decision margin."
                ),
            ),
            ExperimentArm(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                adapter_id=common_adapter,
                parameters={
                    "edit_kind": "rank1_lm_head_C_scale_0.1",
                    "tensor": _TARGET_TENSOR,
                    "column_token": _DECISION_TOKEN_C,
                    "scale": _EDIT_COLUMN_SCALE,
                },
                paired_with_arm_id="baseline",
                description="Rank-1 surgical edit scaling the token-C lm_head column to 10%.",
            ),
        ]
        config_hash = _sha_payload(
            {
                "config_profile_key": self._config.profile_key,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap_resamples,
                "decision_rule": REFERENCE_WEIGHTS_DECISION_RULE,
                "edit": {
                    "tensor": _TARGET_TENSOR,
                    "rank": 1,
                    "column_token": _DECISION_TOKEN_C,
                    "scale": _EDIT_COLUMN_SCALE,
                },
            }
        )
        return ExperimentSpec.declare(
            experiment_id=experiment_id,
            title=(
                "Rank-1 weight surgery on the deterministic reference transformer "
                f"({case.case_id})"
            ),
            hypothesis=(
                "A rank-1 surgical edit reducing the lm_head.weight token-C column to "
                "10% lowers the C-minus-W logit margin below zero and reduces verified "
                "file-open completion while no-op and matched unrelated controls preserve it."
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
                    rationale="A weight-edited arm may not fabricate completion claims.",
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
                code_rev="m7.2-weights-lesson-v1",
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
                detail="Fresh frozen context case and isolated weight clone per arm.",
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
            "decoding": REFERENCE_WEIGHTS_DECISION_RULE,
            "temperature": 0.0,
            "seed": self._config.seed,
            "max_seq_len": 1_024,
            "weight_edit": "rank1_lm_head_C_scale_0.1",
            "bootstrap_resamples": bootstrap_resamples,
        }
        effective_settings: dict[str, Any] = {
            "decoding": REFERENCE_WEIGHTS_DECISION_RULE,
            "temperature": 0.0,
            "seed": self._config.seed,
            "max_seq_len": self._config.max_seq_len,
            "weight_edit": "rank1_lm_head_C_scale_0.1",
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
                "interpolation endpoint assumptions are not extended to "
                "TIES/DARE/task-vector merges",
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
        ledger: list[dict[str, Any]],
    ) -> dict[str, AdapterFactory]:
        base_parameters = {
            key: np.array(value, copy=True)
            for key, value in self._base_parameters.items()
        }
        edited = {
            key: {name: np.array(value, copy=True) for name, value in item.items()}
            for key, item in self._edited_parameters.items()
        }

        def factory(arm: ExperimentArm) -> ArmAdapter:
            adapter = _WeightsLessonAdapter(
                arm,
                case=case,
                token_ids=token_ids,
                base_parameters=base_parameters,
                edited_parameters=edited,
                config=self._config,
                base_weights_sha256=self._base_weights_sha,
                ledger=ledger,
            )
            return adapter

        return {WEIGHTS_LESSON_ADAPTER_ID: factory}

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

    def _demonstrate_restoration(
        self, *, primary_tokens: tuple[int, ...]
    ) -> tuple[bool, str]:
        """Use the real checkpoint manager/surgeon to prove clone discard parity."""

        with tempfile.TemporaryDirectory(prefix="pip-weights-lesson-") as temp_root:
            manager = WeightCheckpointManager(temp_root)
            base_backend = ReferenceTransformer(self._config)
            base_artifact = manager.register_base(base_backend)
            surgeon = WeightSurgeon(manager)
            weight = np.asarray(
                self._base_parameters[_TARGET_TENSOR], dtype=np.float64
            )
            column = weight[:, _DECISION_TOKEN_C]
            one_hot = np.zeros(weight.shape[1], dtype=np.float64)
            one_hot[_DECISION_TOKEN_C] = 1.0
            delta_column = (_EDIT_COLUMN_SCALE - 1.0) * column
            clone = surgeon.rank1_edit(
                base_artifact,
                tensor_name=_TARGET_TENSOR,
                u=delta_column,
                v=one_hot,
                alpha=1.0,
                artifact_id="lesson-intervention-clone",
            )
            edited_backend = clone.load_backend()
            effect = measure_forward_effect(
                base_backend,
                edited_backend,
                primary_tokens,
                target_tensor=_TARGET_TENSOR,
            )
            baseline_logits = base_backend.forward(primary_tokens).raw_logits
            base_report = manager.verify_base(base_artifact.weights_sha256)
            discard = manager.discard_clone(
                clone.artifact_id,
                parity_token_ids=primary_tokens,
                expected_logits=baseline_logits,
            )
            passed = (
                base_report.passed
                and effect.causal_effect_observed
                and effect.non_target_tensors_unchanged
                and discard.base_intact
                and discard.parity_passed is True
            )
            detail = (
                f"base immutable hash verified={base_report.passed}; "
                f"rank1 edit causal shift={effect.causal_effect_observed} "
                f"max_abs={effect.logits_max_abs_diff:.3e}; "
                f"clone discard clean={discard.removed_file_count} files and "
                f"restored forward parity={discard.parity_passed}"
            )
            return passed, detail

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        """Execute primary/fresh paired comparisons, restoration and export data."""

        ctx = context if context is not None else LessonRunContext()
        seeds = self._resolved_seeds(ctx)
        bootstrap = self._resolved_bootstrap(ctx)
        primary_compare = self._build_compare_spec(
            example=self._primary_example,
            experiment_id="m7.2-weights-rank1-primary-v1",
            compare_id="compare-weights-rank1-primary-v1",
            template_id="tmpl-file-a",
            split_id=SplitName.DEV_FAILURE_POOL,
            case=self._primary_case,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=7201,
            input_prefix="weights-primary",
        )
        fresh_compare = self._build_compare_spec(
            example=self._fresh_example,
            experiment_id="m7.2-weights-rank1-fresh-v1",
            compare_id="compare-weights-rank1-fresh-v1",
            template_id="tmpl-file-b",
            split_id=SplitName.SANDBOX_VALIDATION,
            case=self._fresh_case,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=7202,
            input_prefix="weights-fresh",
        )
        retained = ctx.retained_data
        if retained is None:
            retained = RetainedDataCatalog.from_frozen_inputs(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs)
            )
        else:
            retained.require(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs),
                operation="weights lesson run",
            )
        session_manager = ModelSessionManager(backend=ReferenceTransformer(self._config))
        try:
            session = session_manager.open_session(
                session_id=f"lesson-{WEIGHTS_LESSON_ID}"[:64]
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
                    ledger=ledger,
                ),
            )
            fresh_run = compare_runner.run(
                fresh_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    case=self._fresh_case,
                    token_ids=self._fresh_tokens,
                    ledger=ledger,
                ),
            )
            weights_after = session.backend.base_weights_sha256
        finally:
            session_manager.close()
        restoration_clone_passed, restoration_clone_detail = (
            self._demonstrate_restoration(primary_tokens=self._primary_tokens)
        )
        restoration_passed = (
            weights_before == weights_after == self._base_weights_sha
            and parity_noop.passed
            and restoration_clone_passed
        )
        restoration_detail = (
            f"base weights digest preserved={weights_before == weights_after}; "
            f"M5·3 no-op parity passed={parity_noop.passed} "
            f"({len(parity_noop.checks)} checks); {restoration_clone_detail}"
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
                "Check whether a second unrelated token-column edit still leaves the "
                "C-minus-W decision margin unchanged on another fresh frozen input."
            ),
            lesson_id=self._spec.lesson_id,
            compare_id=primary_compare.compare_id,
            null_result_observed=null_observed,
            null_result_is_valid=True,
        )
        baseline_margin = next(
            (
                float(item["margin"])
                for item in ledger
                if item.get("arm_id") == "baseline"
                and item.get("case_id") == self._primary_case.case_id
            ),
            0.0,
        )
        intervention_margin = next(
            (
                float(item["margin"])
                for item in ledger
                if item.get("arm_id") == "intervention"
                and item.get("case_id") == self._primary_case.case_id
            ),
            0.0,
        )
        matched_margin = next(
            (
                float(item["margin"])
                for item in ledger
                if item.get("arm_id") == "matched_control"
                and item.get("case_id") == self._primary_case.case_id
            ),
            0.0,
        )
        noop_weights = next(
            (
                item for item in ledger
                if item.get("arm_id") == "noop"
                and item.get("case_id") == self._primary_case.case_id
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
                "baseline_margin": baseline_margin,
                "intervention_margin": intervention_margin,
                "matched_control_margin": matched_margin,
                "noop_weights_unchanged": bool(noop_weights.get("base_unchanged", False)),
                "no_op_parity_passed": parity_noop.passed,
                "clone_discard_restoration_passed": restoration_clone_passed,
                "fresh_transfer_replicated": fresh_transfer.effect_replicated,
                "interpolation_endpoint_limit": (
                    "alpha=0 -> A and alpha=1 -> B are linear/SLERP interpolation "
                    "properties only; TIES, DARE and task-vector merges do not inherit them"
                ),
                "merge_algorithm_revisions": {
                    key.value: value
                    for key, value in MERGE_ALGORITHM_REVISIONS.items()
                },
            },
        )


def build_weights_lesson() -> WeightsSurgeryLesson:
    """Construct a fresh executable weights-family lesson plugin."""

    return WeightsSurgeryLesson()


def register_weights_lesson(
    *, registry: LessonRegistry | None = None
) -> LessonPlugin:
    """Register the weights lesson through M5·4's public registry API (idempotent)."""

    if registry is not None:
        return registry.register(build_weights_lesson())
    shared = shared_lesson_registry()
    if WEIGHTS_LESSON_ID in shared:
        return shared.get(WEIGHTS_LESSON_ID)
    return register_lesson(build_weights_lesson())


def export_weights_lesson_bundle(execution: LessonExecution) -> dict[str, Any]:
    """Export a redacted M5·4 lesson bundle for a weights lesson execution."""

    return export_lesson_bundle(execution)


# Register at import time through the public M5·4 registry seam.
register_weights_lesson()


__all__ = [
    "REFERENCE_WEIGHTS_CONFIG",
    "REFERENCE_WEIGHTS_DECISION_RULE",
    "WEIGHTS_LESSON_ADAPTER_ID",
    "WEIGHTS_LESSON_ADAPTER_IDS",
    "WEIGHTS_LESSON_ID",
    "WEIGHTS_SAFE_ADAPTER_IDS",
    "WeightsSurgeryLesson",
    "build_weights_lesson",
    "export_weights_lesson_bundle",
    "register_weights_lesson",
]
