"""Executable LLM internals lesson: targeted answer-margin ablation (M7·1).

Registers an M5·4 :class:`LessonPlugin` in family ``llm_internals`` without
editing M5·4. On a frozen prompt, at the named answer-token position, it
predicts the effect on ``logit[target] - logit[foil]`` of a targeted zero
ablation, compares unchanged baseline, no-op control, matched unrelated ablation
and clean restoration on the M5·3 deterministic reference transformer through
the M0·4 paired experiment runner, exports every arm outcome (including valid
null results), repeats the effect on a fresh unseen prompt, and states explicit
causal-interpretation limits.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Final

from pip_core.schemas import PerceptionChannel
from pip_eval.experiments.adapters import (
    AdapterFactory,
    ArmAdapter,
    FileOpenAdapter,
    OperatorSession,
)
from pip_eval.experiments.models import (
    ComparisonDirection,
    TrialOutcomeStatus,
)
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
    LessonPluginSpec,
    LessonRegistrationError,
    LessonRunContext,
    NamedEquation,
    RestorationCheckSpec,
    RetainedDataCatalog,
    summarize_experiment_result,
    unique_limits,
)
from pip_workbenches.compare.redaction import COMPARE_REDACTION_POLICY, redact_payload
from pip_workbenches.compare.registry import register_lesson, shared_lesson_registry
from pip_workbenches.llm_internals.surgery import ActivationSurgeon
from pip_workbenches.session.parity import run_noop_intervention_parity
from pip_workbenches.session.reference_backend import (
    ActivationEdit,
    ChatMessage,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    encode_chat,
)
from pip_workbenches.session.session import ModelSession, ModelSessionManager

LLM_INTERNALS_LESSON_ID: Final = "llm_internals.mlp-ablation-margin.reference-v1"
NO_EFFECT_LLM_INTERNALS_LESSON_ID: Final = (
    "llm_internals.mlp-ablation-margin.no-effect-v1"
)
LLM_INTERNALS_ADAPTER_ID: Final = "llm_internals.answer-margin-gate"
LLM_INTERNALS_DECISION_RULE: Final = (
    "reference_transformer_answer_token_margin_target_minus_foil_gt_0"
)
DEFAULT_LESSON_SEEDS: Final = (0, 1)
DEFAULT_BOOTSTRAP_RESAMPLES: Final = 50

_TARGET_TOKEN_ID: Final = ord("A")
_FOIL_TOKEN_ID: Final = ord("B")

_PRIMARY_PROMPT = "Name the next letter: A or B?"
_FRESH_PROMPT = "Pick one letter, A or B."


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha_payload(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class _FrozenPromptCase:
    case_id: str
    label: str
    text: str
    token_ids: tuple[int, ...]
    target_token_id: int
    foil_token_id: int
    answer_position: int
    input_sha256: str
    baseline_margin: float
    baseline_decision: bool
    baseline_hash: str


def _prompt_case(config: ReferenceTransformerConfig, case_id: str, text: str) -> _FrozenPromptCase:
    backend = ReferenceTransformer(config)
    encoded = encode_chat((ChatMessage(role="user", content=text),))
    token_ids = tuple(int(token) for token in encoded.token_ids)
    answer_position = len(token_ids) - 1
    forward = backend.forward(token_ids)
    logits = forward.raw_logits[0, answer_position]
    margin = float(logits[_TARGET_TOKEN_ID] - logits[_FOIL_TOKEN_ID])
    input_sha = _sha_payload(
        {
            "token_ids": list(token_ids),
            "target_token_id": _TARGET_TOKEN_ID,
            "foil_token_id": _FOIL_TOKEN_ID,
            "answer_position": answer_position,
            "chat_template_hash": encoded.chat_template_hash,
            "tokenizer_id": encoded.tokenizer_id,
        }
    )
    baseline_hash = _sha_payload(
        {
            "input_sha256": input_sha,
            "baseline_margin": margin,
            "baseline_decision": margin > 0.0,
            "checkpoint_hash": backend.identity.checkpoint_hash,
            "config_profile_key": config.profile_key,
            "decision_rule": LLM_INTERNALS_DECISION_RULE,
        }
    )
    return _FrozenPromptCase(
        case_id=case_id,
        label=f"Frozen prompt {case_id}",
        text=text,
        token_ids=token_ids,
        target_token_id=_TARGET_TOKEN_ID,
        foil_token_id=_FOIL_TOKEN_ID,
        answer_position=answer_position,
        input_sha256=input_sha,
        baseline_margin=margin,
        baseline_decision=margin > 0.0,
        baseline_hash=baseline_hash,
    )


class _LLMInternalsArmAdapter(ArmAdapter):
    """M0·4 arm adapter computing the reference answer margin then gating a task."""

    def __init__(
        self,
        arm: ExperimentArm,
        *,
        lesson: LLMInternalsLesson,
        case: _FrozenPromptCase,
        session: ModelSession,
        surgeon: ActivationSurgeon,
        ledger: list[dict[str, Any]],
    ) -> None:
        super().__init__(arm)
        self._lesson = lesson
        self._case = case
        self._session = session
        self._surgeon = surgeon
        self._ledger = ledger

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        margin, decision = self._lesson._measure_arm_margin(
            case=self._case,
            arm=self._arm,
            session=self._session,
            surgeon=self._surgeon,
            seed=session.seed,
            ledger=self._ledger,
        )
        _ = margin
        if decision:
            return FileOpenAdapter(self._arm).run(session)
        session.observe()
        return TrialOutcomeStatus.NO_CHANGE


class LLMInternalsLesson:
    """Executable M5·4 lesson plugin for answer-position ablation on M5·3."""

    def __init__(self, *, active: bool = True) -> None:
        self._active = active
        self._config = ReferenceTransformerConfig()
        self._reference_identity = ReferenceTransformer(self._config).identity
        self._ablation_kind = "mlp_block_zero" if active else "mlp_neuron_zero"
        if active:
            self._target_layer = 0
            self._matched_layer = 1
            self._target_neurons: tuple[int, ...] = ()
            self._matched_neurons: tuple[int, ...] = ()
            lesson_id = LLM_INTERNALS_LESSON_ID
            title = "Targeted layer-0 MLP output ablation flips the reference answer margin"
            predeclared = (
                "At the frozen answer-token position, zero-ablating the layer-0 MLP "
                "output flips logit[A] - logit[B] from positive to negative while the "
                "no-op edit and a matched unrelated layer-1 MLP output ablation preserve "
                "the positive decision; clean restoration reproduces the baseline."
            )
        else:
            self._target_layer = 1
            self._matched_layer = 1
            self._target_neurons = (38,)
            self._matched_neurons = (19,)
            lesson_id = NO_EFFECT_LLM_INTERNALS_LESSON_ID
            title = (
                "Null-result lesson: tiny MLP neuron ablation leaves the answer margin "
                "sign unchanged"
            )
            predeclared = (
                "At the frozen answer-token position, zero-ablating a tiny-contribution "
                "layer-1 MLP neuron changes the target-minus-foil margin by only a small "
                "amount and does not change its positive sign, so the predeclared "
                "decision-flip hypothesis yields a valid null result."
            )
        self._primary_case = _prompt_case(self._config, "llm-internals-primary-v1", _PRIMARY_PROMPT)
        self._fresh_case = _prompt_case(self._config, "llm-internals-fresh-v1", _FRESH_PROMPT)
        self._primary_example = self._make_example(self._primary_case)
        self._fresh_example = self._make_example(self._fresh_case)
        self._spec = self._build_spec(
            lesson_id=lesson_id,
            title=title,
            predeclared_prediction=predeclared,
            active=active,
        )

    def _make_example(self, case: _FrozenPromptCase) -> FrozenLessonExample:
        return FrozenLessonExample(
            example_id=f"{case.case_id}-frozen",
            label=case.label,
            description=(
                "Invented frozen user prompt rendered with the M5·3 research chat "
                "template; raw prompt text is not exported in manifests."
            ),
            input_sha256=case.input_sha256,
            baseline_hash=case.baseline_hash,
            retained_input_ids=("prompt", "baseline"),
            model_identity=self._reference_identity,
            evidence_class="deterministic_reference_transformer",
        )

    def _arm_parameters(self, arm_key: str) -> dict[str, Any]:
        layer = self._target_layer if arm_key == "intervention" else self._matched_layer
        neurons: list[int] = []
        if self._ablation_kind == "mlp_neuron_zero":
            neurons = (
                list(self._target_neurons)
                if arm_key == "intervention"
                else list(self._matched_neurons)
            )
        return {
            "arm_key": arm_key,
            "ablation_kind": (
                "noop_edit" if arm_key in {"baseline", "noop"} else self._ablation_kind
            ),
            "layer": layer,
            "neurons": neurons,
            "mode": "zero",
            "position_rule": "last_prompt_token",
        }

    def _build_spec(
        self,
        *,
        lesson_id: str,
        title: str,
        predeclared_prediction: str,
        active: bool,
    ) -> LessonPluginSpec:
        if active:
            intervention_label = (
                "Zero-ablate the layer-0 MLP output at the answer-token position"
            )
            matched_label = (
                "Zero-ablate the matched unrelated layer-1 MLP output at the "
                "answer-token position"
            )
            intervention_description = (
                "Zeroes blocks.0.mlp_out at the frozen answer-token position in isolation."
            )
            matched_description = (
                "Zeroes blocks.1.mlp_out at the same answer-token position as a matched "
                "same-shape unrelated-layer control."
            )
            expected_reading = (
                "targeted layer-0 MLP output zero ablation flips the answer margin sign "
                "from positive to negative while no-op and matched layer-1 controls keep "
                "the positive decision; restoration reproduces baseline"
            )
        else:
            intervention_label = (
                "Zero-ablate layer-1 MLP neuron 38 at the answer-token position"
            )
            matched_label = (
                "Zero-ablate matched unrelated layer-1 MLP neuron 19 at the "
                "answer-token position"
            )
            intervention_description = (
                "Zeroes the contribution of neuron 38 of blocks.1.mlp at the answer position."
            )
            matched_description = (
                "Zeroes the contribution of same-shape neuron 19 of blocks.1.mlp at the "
                "same answer position as a matched unrelated-neuron control."
            )
            expected_reading = (
                "tiny neuron ablation leaves the positive answer margin sign unchanged; "
                "no_change is a valid null result for the predeclared flip hypothesis"
            )
        self._expected_reading = expected_reading
        return LessonPluginSpec(
            lesson_id=lesson_id,
            family=LessonFamily.LLM_INTERNALS,
            title=title,
            version="1.0",
            description=(
                "Frozen answer-position margin lesson on the M5·3 deterministic reference "
                "transformer: predicts and measures the effect of targeted zero ablation "
                "on logit[A] - logit[B], compares baseline/no-op/matched-unrelated controls "
                "and clean restoration through the M0·4 paired experiment runner, and "
                "checks fresh-input transfer."
            ),
            predeclared_prediction=predeclared_prediction,
            frozen_example=self._primary_example,
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict how the targeted ablation at the frozen "
                    "answer-token position changes logit[A] - logit[B] and whether the "
                    "positive target-over-foil decision flips."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="expected_margin_direction",
                        kind="choice",
                        description="Expected direction of the target-minus-foil margin change",
                        choices=("margin_decreases", "unchanged", "margin_increases"),
                    ),
                    LearnerCaptureField(
                        field_id="expected_decision_flip",
                        kind="boolean",
                        description=(
                            "Whether the targeted ablation flips the positive target "
                            "decision"
                        ),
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
                name="answer_token_target_minus_foil_margin",
                expression=(
                    "margin(position, target, foil) = logit[position, target] - "
                    "logit[position, foil]; effect(arm) = margin(arm) - margin(baseline)"
                ),
                axes=(
                    EquationAxis(
                        axis_id="position",
                        label="Named answer-token position (last prompt token)",
                        unit="token index",
                    ),
                    EquationAxis(
                        axis_id="token",
                        label="Target/foil vocabulary token id",
                        unit="vocab id",
                    ),
                    EquationAxis(
                        axis_id="layer",
                        label="Ablated transformer block",
                        unit="layer index",
                    ),
                    EquationAxis(
                        axis_id="arm",
                        label="Lesson arm condition",
                        unit="condition",
                    ),
                ),
                units=(
                    "logit units (dimensionless unnormalized logits)",
                    "token index",
                    "vocab id",
                    "layer index",
                ),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label=intervention_label,
                description=intervention_description,
                parameters=self._arm_parameters("intervention"),
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="No-op control (identity edit at the target site)",
                description=(
                    "Applies an M5·3 ActivationEdit.noop at the target site so the logit "
                    "margin and decision must be identical to baseline."
                ),
                parameters=self._arm_parameters("noop"),
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label=matched_label,
                description=matched_description,
                parameters=self._arm_parameters("matched_control"),
            ),
            restoration_check=RestorationCheckSpec(
                check_id="llm-internals-answer-margin-restoration",
                description=(
                    "Clean restored forward passes reproduce the exact baseline margin and "
                    "decision; M5·3 no-op/restoration parity and weight digest stay identical "
                    "and isolated activation-surgery reset parity passes within tolerance."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the same answer-position intervention rule on a distinct frozen "
                    "prompt and checks that the baseline-to-intervention transition replicates."
                ),
                fresh_example=self._fresh_example,
            ),
            evidence_class="deterministic_reference_transformer",
            limits=(
                "causal interpretation limit: a single-position zero ablation on one small "
                "deterministic NumPy reference transformer measures checkpoint sensitivity of "
                "the target-minus-foil logit margin, not a general causal mechanism, "
                "generalization claim, or evidence about pretrained or closed models",
                "the synthetic file-dialog world only maps the predeclared margin-sign "
                "decision to a verifiable completion gate; a lesson outcome does not prove "
                "the model reasons about the file task",
                "frozen prompt, target/foil bytes, answer position and layers are fixed before "
                "running; fresh-input transfer uses one additional unseen frozen prompt",
                "local reference-transformer inspection never reveals a closed or everyday "
                "VLM's hidden internals; no desktop capture, permission or input is used",
                "small cluster count and deterministic single-checkpoint evidence only; null "
                "results are preserved as valid findings",
            ),
        )

    @property
    def spec(self) -> LessonPluginSpec:
        return self._spec

    @property
    def primary_case(self) -> _FrozenPromptCase:
        return self._primary_case

    @property
    def fresh_case(self) -> _FrozenPromptCase:
        return self._fresh_case

    # ------------------------------------------------------------- M0·4 specs

    def _experiment_arms(self) -> list[ExperimentArm]:
        arms: list[ExperimentArm] = []
        for arm_id, role, description in (
            (
                "baseline",
                ArmRole.BASELINE,
                "Clean unfrozen-input forward pass at the answer position; no activation edit.",
            ),
            (
                "noop",
                ArmRole.NO_OP_CONTROL,
                "Identity no-op activation edit at the target site; must match baseline.",
            ),
            (
                "matched_control",
                ArmRole.MATCHED_CONTROL,
                self._spec.matched_unrelated_control_arm.description,
            ),
            (
                "intervention",
                ArmRole.VARIANT,
                self._spec.intervention_arm.description,
            ),
        ):
            parameters = self._arm_parameters(arm_id)
            arms.append(
                ExperimentArm(
                    arm_id=arm_id,
                    role=role,
                    adapter_id=LLM_INTERNALS_ADAPTER_ID,
                    parameters=parameters,
                    paired_with_arm_id=None if arm_id == "baseline" else "baseline",
                    description=description,
                )
            )
        return arms

    def _build_experiment_spec(
        self,
        *,
        case: _FrozenPromptCase,
        example: FrozenLessonExample,
        experiment_id: str,
        template_id: str,
        split_id: SplitName,
        seeds: tuple[int, ...],
        bootstrap_resamples: int,
        order_seed: int,
    ) -> ExperimentSpec:
        config_hash = _sha_payload(
            {
                "lesson_id": self._spec.lesson_id,
                "config_profile_key": self._config.profile_key,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap_resamples,
                "decision_rule": LLM_INTERNALS_DECISION_RULE,
                "ablation_kind": self._ablation_kind,
                "target_layer": self._target_layer,
                "matched_layer": self._matched_layer,
                "target_neurons": list(self._target_neurons),
                "matched_neurons": list(self._matched_neurons),
                "target_token_id": case.target_token_id,
                "foil_token_id": case.foil_token_id,
                "answer_position": case.answer_position,
            }
        )
        return ExperimentSpec.declare(
            experiment_id=experiment_id,
            title=f"{self._spec.title} ({case.case_id})",
            hypothesis=(
                "At the frozen answer-token position, the targeted zero ablation changes "
                "the reference transformer's target-minus-foil margin and predeclared "
                "positive-decision outcome relative to baseline while no-op and matched "
                "unrelated controls preserve it."
            ),
            primary_metric=PrimaryMetric(
                metric_id="verified_completion_rate",
                direction=MetricDirection.HIGHER_IS_BETTER,
                definition=(
                    "Independently verified synthetic file-open completions divided by "
                    "attempted tasks; the arm completes the synthetic task only when the "
                    "reference transformer's answer-position margin is positive."
                ),
            ),
            minimum_meaningful_effect=0.5,
            guardrails=[
                Guardrail(
                    guardrail_id="no-false-completion",
                    metric=GuardrailMetric.FALSE_COMPLETION_RATE,
                    max_increase=0.0,
                    rationale="A zero-ablation arm may not fabricate completion claims.",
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
                    rationale="Malformed output must not increase in any arm.",
                ),
            ],
            finalist_rule=FinalistRule(
                candidate_arm_ids=["intervention"],
                fallback_arm_id="baseline",
                require_guardrail_pass=True,
            ),
            arms=self._experiment_arms(),
            pins=ExperimentPins(
                code_rev="m7.1-llm-internals-lesson-v1",
                config_hash=config_hash,
                input_hash=example.input_sha256,
                model_rev=(
                    f"{self._reference_identity.checkpoint_id}@"
                    f"{self._reference_identity.checkpoint_revision}"
                )[:120],
                backend_rev=self._reference_identity.backend_id,
                tokenizer_rev=self._reference_identity.tokenizer_id,
                processor_rev="pip-research-chat-v1",
                evaluator_rev="m0.2-independent-1",
                determinism_limits=[
                    self._reference_identity.seed_determinism_limit,
                    "deterministic reference transformer evidence only; synthetic "
                    "file-dialog world maps the margin-sign decision to a verifiable gate",
                    "local reference-transformer inspection does not reveal any closed or "
                    "everyday model's hidden internals",
                ],
            ),
            seeds=list(seeds),
            cluster_kind=ClusterKind.TASK,
            split_id=split_id,
            family_ids=[FamilyName.FILE_DIALOG],
            template_ids=[template_id],
            budgets=ExperimentBudgets(max_steps=8, timeout_ms=10_000, token_budget=200),
            cache_reset_policy=ResetPolicy(
                mode=ResetMode.RESET_BETWEEN_ARMS,
                detail="Uncached full reference forward per arm; no KV cache carryover.",
            ),
            memory_reset_policy=ResetPolicy(
                mode=ResetMode.RESET_BETWEEN_ARMS,
                detail="Per-forward activation edits only; no persistent intervention state.",
            ),
            order_seed=order_seed,
            bootstrap_resamples=bootstrap_resamples,
            perception_channels=[PerceptionChannel.PIXELS, PerceptionChannel.AX],
        )

    def _build_compare_spec(
        self,
        *,
        case: _FrozenPromptCase,
        example: FrozenLessonExample,
        experiment_id: str,
        compare_id: str,
        template_id: str,
        split_id: SplitName,
        seeds: tuple[int, ...],
        bootstrap_resamples: int,
        order_seed: int,
        input_prefix: str,
    ) -> CompareSpec:
        experiment_spec = self._build_experiment_spec(
            case=case,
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
                input_id=f"{input_prefix}-prompt",
                kind=FrozenInputKind.MODEL_PROMPT,
                sha256=example.input_sha256,
                label=f"{example.label} frozen prompt token hash",
                descriptor={
                    "case_id": case.case_id,
                    "token_count": len(case.token_ids),
                    "answer_position": case.answer_position,
                    "target_token_id": case.target_token_id,
                    "foil_token_id": case.foil_token_id,
                },
            ),
            FrozenInput(
                input_id=f"{input_prefix}-baseline",
                kind=FrozenInputKind.BASELINE_HASH,
                sha256=example.baseline_hash,
                label=f"{example.label} frozen baseline margin hash",
                descriptor={
                    "model_checkpoint_hash": self._reference_identity.checkpoint_hash,
                },
            ),
        )
        requested_settings: dict[str, Any] = {
            "decoding": LLM_INTERNALS_DECISION_RULE,
            "temperature": 0.0,
            "seed": self._config.seed,
            "max_seq_len": 1024,
            "bootstrap_resamples": bootstrap_resamples,
            "ablation_kind": self._ablation_kind,
        }
        effective_settings: dict[str, Any] = {
            "decoding": LLM_INTERNALS_DECISION_RULE,
            "temperature": 0.0,
            "seed": self._config.seed,
            "max_seq_len": self._config.max_seq_len,
            "bootstrap_resamples": bootstrap_resamples,
            "ablation_kind": self._ablation_kind,
        }
        return CompareSpec.declare(
            compare_id=compare_id,
            experiment_spec=experiment_spec,
            frozen_inputs=frozen_inputs,
            baseline_hash=example.baseline_hash,
            requested_settings=requested_settings,
            effective_settings=effective_settings,
            determinism_limits=(
                self._reference_identity.seed_determinism_limit,
                f"requested max_seq_len 1024 clamped to effective backend limit "
                f"{self._config.max_seq_len}",
                "deterministic reference transformer only; never evidence about a "
                "pretrained, everyday or closed model's hidden internals",
            ),
            stochastic=False,
            cross_model=False,
            cross_model_disclosure=None,
        )

    def _adapter_registry(
        self,
        *,
        case: _FrozenPromptCase,
        session: ModelSession,
        surgeon: ActivationSurgeon,
        ledger: list[dict[str, Any]],
    ) -> dict[str, AdapterFactory]:
        def factory(arm: ExperimentArm) -> ArmAdapter:
            return _LLMInternalsArmAdapter(
                arm,
                lesson=self,
                case=case,
                session=session,
                surgeon=surgeon,
                ledger=ledger,
            )

        return {LLM_INTERNALS_ADAPTER_ID: factory}

    # -------------------------------------------------------------- execution

    def _arm_edits(
        self,
        arm_key: str,
        case: _FrozenPromptCase,
        surgeon: ActivationSurgeon,
    ) -> tuple[ActivationEdit, ...]:
        target_site = f"blocks.{self._target_layer}.mlp_out"
        if arm_key in ("baseline",):
            return ()
        if arm_key == "noop":
            return (ActivationEdit.noop(target_site),)
        if arm_key not in ("matched_control", "intervention"):
            raise LessonExecutionError(f"unknown lesson arm key {arm_key!r}")
        layer = self._target_layer if arm_key == "intervention" else self._matched_layer
        if self._ablation_kind == "mlp_block_zero":
            return (
                ActivationEdit.zero(
                    f"blocks.{layer}.mlp_out", positions=(case.answer_position,)
                ),
            )
        neurons = (
            self._target_neurons
            if arm_key == "intervention"
            else self._matched_neurons
        )
        plan = surgeon.build(
            "neuron_ablation",
            case.token_ids,
            {
                "token_ids": case.token_ids,
                "layer": layer,
                "neurons": list(neurons),
                "mode": "zero",
                "positions": (case.answer_position,),
            },
        )
        return plan.edits

    def _clean_margin(
        self, case: _FrozenPromptCase, session: ModelSession
    ) -> tuple[float, bool]:
        result = session.forward(case.token_ids)
        try:
            logits = session.read_tensor(result.raw_logits_handle, copy=True)
        finally:
            session.release_handle(result.raw_logits_handle)
            session.release_handle(result.constrained_logits_handle)
            for handle in result.tap_handles.values():
                session.release_handle(handle)
        margin = float(
            logits[0, case.answer_position, case.target_token_id]
            - logits[0, case.answer_position, case.foil_token_id]
        )
        return margin, margin > 0.0

    def _measure_arm_margin(
        self,
        *,
        case: _FrozenPromptCase,
        arm: ExperimentArm,
        session: ModelSession,
        surgeon: ActivationSurgeon,
        seed: int,
        ledger: list[dict[str, Any]],
    ) -> tuple[float, bool]:
        arm_key = str(arm.parameters.get("arm_key", "baseline"))
        edits = self._arm_edits(arm_key, case, surgeon)
        result = session.forward(case.token_ids, edits=edits)
        try:
            logits = session.read_tensor(result.raw_logits_handle, copy=True)
        finally:
            session.release_handle(result.raw_logits_handle)
            session.release_handle(result.constrained_logits_handle)
            for handle in result.tap_handles.values():
                session.release_handle(handle)
        margin = float(
            logits[0, case.answer_position, case.target_token_id]
            - logits[0, case.answer_position, case.foil_token_id]
        )
        decision = margin > 0.0
        ledger.append(
            {
                "case_id": case.case_id,
                "arm_id": arm.arm_id,
                "arm_key": arm_key,
                "seed": int(seed),
                "margin": margin,
                "margin_positive": decision,
                "prompt_sha256": case.input_sha256,
                "edit_count": len(edits),
            }
        )
        return margin, decision

    def _arm_margin_from_ledger(
        self, ledger: Sequence[Mapping[str, Any]], case_id: str, arm_key: str
    ) -> float:
        values = [
            float(item["margin"])
            for item in ledger
            if item.get("case_id") == case_id and item.get("arm_key") == arm_key
        ]
        if not values:
            raise LessonExecutionError(
                f"lesson ledger has no margin for case={case_id!r} arm={arm_key!r}"
            )
        return sum(values) / len(values)

    def _direction_for(self, run: CompareRunResult, variant_arm_id: str) -> Any | None:
        for comparison in run.result.stats.comparisons:
            if comparison.variant_arm_id == variant_arm_id:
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
                    and abs(primary_baseline - primary_intervention) <= 1e-12
                    and abs(fresh_baseline - fresh_intervention) <= 1e-12
                )
            )
        )
        direction_label = (
            fresh_comparison.direction.value
            if fresh_comparison is not None
            else "missing"
        )
        detail = (
            f"fresh prompt {self._fresh_case.case_id!r} replicated the predeclared "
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

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        ctx = context if context is not None else LessonRunContext()
        seeds = self._resolved_seeds(ctx)
        bootstrap = self._resolved_bootstrap(ctx)
        primary_compare = self._build_compare_spec(
            case=self._primary_case,
            example=self._primary_example,
            experiment_id="llm-internals-primary-margin-v1",
            compare_id="compare-llm-internals-primary-v1",
            template_id="tmpl-file-a",
            split_id=SplitName.DEV_FAILURE_POOL,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=7101,
            input_prefix="llm-internals-primary",
        )
        fresh_compare = self._build_compare_spec(
            case=self._fresh_case,
            example=self._fresh_example,
            experiment_id="llm-internals-fresh-margin-v1",
            compare_id="compare-llm-internals-fresh-v1",
            template_id="tmpl-file-b",
            split_id=SplitName.SANDBOX_VALIDATION,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=7102,
            input_prefix="llm-internals-fresh",
        )
        retained = ctx.retained_data
        if retained is None:
            retained = RetainedDataCatalog.from_frozen_inputs(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs)
            )
        else:
            retained.require(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs),
                operation="lesson run",
            )
        manager = ModelSessionManager(backend=ReferenceTransformer(self._config))
        try:
            session = manager.open_session(
                session_id=f"lesson-{self._spec.lesson_id}"[:64],
            )
            if session.identity.checkpoint_hash != self._reference_identity.checkpoint_hash:
                raise LessonExecutionError(
                    "opened session identity does not match the pinned reference example"
                )
            surgeon = ActivationSurgeon(session)
            ledger: list[dict[str, Any]] = []
            baseline_before, baseline_decision_before = self._clean_margin(
                self._primary_case, session
            )
            weights_before = session.backend.base_weights_sha256
            compare_runner = CompareRunner(experiment_runner=ExperimentRunner())
            primary_run = compare_runner.run(
                primary_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    case=self._primary_case,
                    session=session,
                    surgeon=surgeon,
                    ledger=ledger,
                ),
            )
            fresh_run = compare_runner.run(
                fresh_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    case=self._fresh_case,
                    session=session,
                    surgeon=surgeon,
                    ledger=ledger,
                ),
            )
            baseline_after, baseline_decision_after = self._clean_margin(
                self._primary_case, session
            )
            weights_after = session.backend.base_weights_sha256
            noop_parity = run_noop_intervention_parity(
                session.backend.clone(), self._primary_case.token_ids
            )
            surgery_reset = surgeon.verify_reset_parity(self._primary_case.token_ids)
        finally:
            manager.close()
        restoration_passed = (
            baseline_before == baseline_after
            and baseline_decision_before == baseline_decision_after
            and weights_before == weights_after
            and noop_parity.passed
            and surgery_reset.passed
        )
        restoration_detail = (
            f"clean margin reproduced={baseline_before == baseline_after}; "
            f"decision reproduced={baseline_decision_before == baseline_decision_after}; "
            f"weights digest preserved={weights_before == weights_after}; "
            f"M5·3 no-op parity passed={noop_parity.passed} "
            f"({len(noop_parity.checks)} checks); "
            f"surgery reset parity passed={surgery_reset.passed} "
            f"(max_abs={surgery_reset.max_abs_error:.3e})"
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
            (
                *primary_compare.comparison_limits(),
                *self._spec.limits,
            )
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
                "Repeat the matched ablation across additional frozen prompts and layers "
                "and compare neuron-level versus block-level attribution before drawing "
                "any broader causal claim."
            ),
            lesson_id=self._spec.lesson_id,
            compare_id=primary_compare.compare_id,
            null_result_observed=null_observed,
            null_result_is_valid=True,
        )
        primary_noop = self._arm_margin_from_ledger(
            ledger, self._primary_case.case_id, "noop"
        )
        primary_matched = self._arm_margin_from_ledger(
            ledger, self._primary_case.case_id, "matched_control"
        )
        primary_intervention = self._arm_margin_from_ledger(
            ledger, self._primary_case.case_id, "intervention"
        )
        fresh_baseline = self._arm_margin_from_ledger(
            ledger, self._fresh_case.case_id, "baseline"
        )
        fresh_intervention = self._arm_margin_from_ledger(
            ledger, self._fresh_case.case_id, "intervention"
        )
        fresh_matched = self._arm_margin_from_ledger(
            ledger, self._fresh_case.case_id, "matched_control"
        )
        fresh_noop = self._arm_margin_from_ledger(
            ledger, self._fresh_case.case_id, "noop"
        )
        lesson_evidence: dict[str, Any] = {
            "lesson_id": self._spec.lesson_id,
            "ablation_kind": self._ablation_kind,
            "target_layer": self._target_layer,
            "matched_layer": self._matched_layer,
            "target_neurons": list(self._target_neurons),
            "matched_neurons": list(self._matched_neurons),
            "primary_answer_position": self._primary_case.answer_position,
            "fresh_answer_position": self._fresh_case.answer_position,
            "baseline_margin": baseline_before,
            "noop_margin": primary_noop,
            "matched_control_margin": primary_matched,
            "intervention_margin": primary_intervention,
            "noop_margin_delta": primary_noop - baseline_before,
            "matched_control_margin_delta": primary_matched - baseline_before,
            "targeted_margin_delta": primary_intervention - baseline_before,
            "fresh_baseline_margin": fresh_baseline,
            "fresh_noop_margin": fresh_noop,
            "fresh_matched_control_margin": fresh_matched,
            "fresh_intervention_margin": fresh_intervention,
            "fresh_targeted_margin_delta": fresh_intervention - fresh_baseline,
            "no_op_parity_passed": bool(noop_parity.passed),
            "surgery_restoration_passed": bool(surgery_reset.passed),
            "fresh_transfer_replicated": bool(fresh_transfer.effect_replicated),
            "null_result_observed": bool(null_observed),
            "null_result_is_valid": True,
            "expected_reading": self._expected_reading,
            "all_outcomes_exported": (
                "all arm outcomes including preserved timeouts/errors/no-change and null "
                "results are exported through the M0·4 CompareRunResult manifest"
            ),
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

    def _resolved_seeds(self, context: LessonRunContext) -> tuple[int, ...]:
        seeds = context.seeds if context.seeds is not None else DEFAULT_LESSON_SEEDS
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
            else DEFAULT_BOOTSTRAP_RESAMPLES
        )
        if value < 1 or value > 100_000:
            raise LessonExecutionError("bootstrap_resamples must be within 1..100000")
        return value


def build_llm_internals_lesson() -> LLMInternalsLesson:
    """Active M7·1 executable lesson plugin."""

    return LLMInternalsLesson(active=True)


def build_no_effect_llm_internals_lesson() -> LLMInternalsLesson:
    """Null-result M7·1 lesson variant (tiny neuron ablation, unchanged decision)."""

    return LLMInternalsLesson(active=False)


def register_llm_internals_lesson(
    plugin: Any | None = None,
) -> Any:
    """Register one M7·1 lesson plugin via the public M5·4 ``register_lesson`` API."""

    target = plugin if plugin is not None else build_llm_internals_lesson()
    return register_lesson(target)


def register_llm_internals_lessons() -> tuple[LessonPluginSpec, ...]:
    """Idempotently register both M7·1 lesson variants in the shared registry."""

    registry = shared_lesson_registry()
    specs: list[LessonPluginSpec] = []
    for plugin in (
        build_llm_internals_lesson(),
        build_no_effect_llm_internals_lesson(),
    ):
        if plugin.spec.lesson_id in registry:
            specs.append(registry.get_spec(plugin.spec.lesson_id))
        else:
            specs.append(registry.register(plugin).spec)
    return tuple(specs)


def export_llm_internals_lesson_outcomes(execution: LessonExecution) -> dict[str, Any]:
    """Redacted reproducible export of every arm outcome, including null results."""

    compare_manifest = (
        execution.compare_run.export_manifest()
        if execution.compare_run is not None
        else None
    )
    payload: dict[str, Any] = {
        "lesson_id": execution.lesson_id,
        "family": execution.family.value,
        "plugin_version": execution.plugin_version,
        "evidence_class": execution.evidence_class,
        "null_result_observed": execution.null_result_observed,
        "null_result_is_valid": execution.null_result_is_valid,
        "limits": list(execution.limits),
        "lesson_evidence": dict(execution.lesson_evidence),
        "restoration_passed": execution.restoration_passed,
        "restoration_detail": execution.restoration_detail,
        "fresh_transfer": execution.fresh_transfer.model_dump(mode="json"),
        "conclusion": json.loads(execution.conclusion.to_json()),
        "compare_manifest": compare_manifest,
    }
    redacted, count = redact_payload(payload)
    exported = dict(redacted) if isinstance(redacted, Mapping) else {}
    exported["redaction"] = {
        "policy": COMPARE_REDACTION_POLICY,
        "redacted_field_count": count,
        "includes_raw_secrets": False,
        "reproducible": True,
    }
    return exported


# Import-time registration through the public M5·4 API (never editing M5·4 files).
with suppress(LessonRegistrationError):
    register_lesson(build_llm_internals_lesson())


__all__ = [
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_LESSON_SEEDS",
    "LLM_INTERNALS_ADAPTER_ID",
    "LLM_INTERNALS_DECISION_RULE",
    "LLM_INTERNALS_LESSON_ID",
    "NO_EFFECT_LLM_INTERNALS_LESSON_ID",
    "LLMInternalsLesson",
    "build_llm_internals_lesson",
    "build_no_effect_llm_internals_lesson",
    "export_llm_internals_lesson_outcomes",
    "register_llm_internals_lesson",
    "register_llm_internals_lessons",
]
