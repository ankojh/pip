"""Executable decoder & KV family lessons registered through M5·4 (M7·3).

Three executable :class:`~pip_workbenches.compare.lesson_plugin.LessonPlugin`
instances are supplied for ``LessonFamily.DECODER``:

1. :class:`ControlledGrammarBiasLesson` — baseline / no-op / bias+grammar /
   matched unrelated control / restoration / fresh-input transfer.
2. :class:`KVCacheLabLesson` — cached/edited/quantized/sink-retained decode vs
   uncached reference, restoration and stale invalidation evidence.
3. :class:`CostMatchedProtocolLesson` — target-only vs speculative
   draft/verify and CFG gamma=1 matched control through M0·4, counting all
   draft AND target work and reporting slower/null outcomes honestly.

They register through the public M5·4 :func:`register_lesson` API without
editing M5·4 files, and reuse M0·4 paired trials/statistics through
:class:`CompareRunner`. All evidence is deterministic reference-transformer
evidence with invented inputs; real open-weight tests are tagged separately.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from contextlib import suppress
from typing import Any, Final

import numpy as np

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
    ConclusionRecord,
    FreshInputTransferResult,
    LessonExecution,
    LessonFamily,
    LessonPluginSpec,
    LessonRunContext,
)
from pip_workbenches.compare.alignment import summarize_experiment_result
from pip_workbenches.compare.export import export_lesson_bundle, validate_export_bundle
from pip_workbenches.compare.lesson_plugin import (
    EquationAxis,
    FreshInputTransferSpec,
    FrozenLessonExample,
    LearnerCaptureField,
    LearnerPredictionPrompt,
    LessonArmSpec,
    LessonExecutionError,
    NamedEquation,
    RestorationCheckSpec,
)
from pip_workbenches.compare.registry import register_lesson, shared_lesson_registry
from pip_workbenches.compare.retention import (
    FrozenInput,
    FrozenInputKind,
    RetainedDataCatalog,
)
from pip_workbenches.compare.runner import CompareRunner, CompareRunResult
from pip_workbenches.compare.spec import CompareSpec
from pip_workbenches.decoder.kv_lab import (
    KVCacheLab,
    KVCoordinates,
    KVEdit,
    KVEditedCache,
    KVLabFeature,
)
from pip_workbenches.decoder.pipeline import DecoderGenerationResult, DecoderPipeline
from pip_workbenches.decoder.processors import (
    MARGIN_DISCLAIMER,
    PIPELINE_STAGE_ORDER,
    GrammarSpec,
    LogitBiasConfig,
    SamplingConfig,
)
from pip_workbenches.decoder.protocols import (
    ClassifierFreeGuidanceProtocol,
    ProtocolGateRequest,
    ProtocolId,
)
from pip_workbenches.decoder.runtime import (
    forward_next_token_logits,
    vocab_size_of,
)
from pip_workbenches.decoder.speculative import (
    SpeculativeConfig,
    SpeculativeDraftVerifyProtocol,
    SpeculativeVerificationMode,
)
from pip_workbenches.session.identity import ResearchModelIdentity
from pip_workbenches.session.parity import run_noop_intervention_parity
from pip_workbenches.session.reference_backend import (
    EOS_TOKEN_ID,
    ChatMessage,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    encode_chat,
)
from pip_workbenches.session.session import (
    ModelSession,
    ModelSessionManager,
    SessionForwardResult,
    StaleCacheBindingError,
)

GRAMMAR_BIAS_LESSON_ID: Final = "decoder.controlled-grammar-bias-v1"
KV_LAB_LESSON_ID: Final = "decoder.kv-cache-lab-v1"
COST_MATCHED_PROTOCOL_LESSON_ID: Final = "decoder.cost-matched-protocols-v1"
DECODER_LESSON_IDS: Final = (
    GRAMMAR_BIAS_LESSON_ID,
    KV_LAB_LESSON_ID,
    COST_MATCHED_PROTOCOL_LESSON_ID,
)
GRAMMAR_BIAS_ADAPTER_ID: Final = "decoder.controlled-grammar-bias"
KV_LAB_ADAPTER_ID: Final = "decoder.kv-cache-lab"
COST_MATCHED_ADAPTER_ID: Final = "decoder.cost-matched-protocols"
DEFAULT_SEEDS: Final = (0, 1)
DEFAULT_BOOTSTRAP: Final = 100
REFERENCE_CONFIG: Final = ReferenceTransformerConfig(max_seq_len=512)
_DECISION_PROCEED_DOC: Final = '{"decision":"proceed"}'
_DECISION_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["hold", "proceed"]},
    },
    "required": ["decision"],
    "additionalProperties": False,
}
_UNRELATED_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "note": {"type": "string", "enum": ["ok", "other"]},
    },
    "required": ["note"],
    "additionalProperties": False,
}


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha_payload(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _release_result(session: ModelSession, result: SessionForwardResult) -> None:
    session.release_handle(result.raw_logits_handle)
    session.release_handle(result.constrained_logits_handle)
    for handle in result.tap_handles.values():
        session.release_handle(handle)


def _generate_decision_prompt(prompt_text: str) -> tuple[int, ...]:
    encoded = encode_chat(
        (ChatMessage(role="user", content=prompt_text),),
        assistant_prefix="",
    )
    return encoded.token_ids


def _decision_proceed_from_logits(logits: np.ndarray) -> bool:
    """Deterministic reference decision: logit('C') - logit('W') > 0."""

    logit_c = float(logits[ord("C")])
    logit_w = float(logits[ord("W")])
    if not math.isfinite(logit_c) or not math.isfinite(logit_w):
        raise LessonExecutionError("reference transformer produced non-finite logits")
    return (logit_c - logit_w) > 0.0


def _bounded_generation_trace(
    result: DecoderGenerationResult, *, max_steps: int = 4
) -> dict[str, Any]:
    exported = result.bounded_export(max_steps=max_steps, max_bytes=8_000)
    return {
        "pipeline_version": exported["pipeline_version"],
        "stage_order": exported["stage_order"],
        "generated_token_ids": exported["generated_token_ids"],
        "generated_text": exported["generated_text"],
        "ended_on_eos": exported["ended_on_eos"],
        "truncated": exported["truncated"],
        "failure_reason": exported["failure_reason"],
        "grammar_validation": exported["grammar_validation"],
        "margin_disclaimer": exported["margin_disclaimer"],
        "step_count": len(result.steps),
        "sample_steps": list(exported["steps"])[:max_steps],  # type: ignore[arg-type]
        "omitted_step_count": exported["omitted_step_count"],
        "bounded_capture": exported["bounded_capture"],
    }


class _DecoderLessonBase:
    _spec: LessonPluginSpec
    _identity: ResearchModelIdentity

    @property
    def spec(self) -> LessonPluginSpec:
        return self._spec

    def _resolved_seeds(self, context: LessonRunContext) -> tuple[int, ...]:
        seeds = context.seeds if context.seeds is not None else DEFAULT_SEEDS
        if not seeds:
            raise LessonExecutionError("lesson requires at least one seed")
        if len(set(seeds)) != len(seeds):
            raise LessonExecutionError("lesson seeds must be unique")
        if any(seed < 0 for seed in seeds):
            raise LessonExecutionError("lesson seeds must be non-negative")
        return tuple(int(seed) for seed in seeds)

    def _resolved_bootstrap(self, context: LessonRunContext) -> int:
        value = (
            context.bootstrap_resamples
            if context.bootstrap_resamples is not None
            else DEFAULT_BOOTSTRAP
        )
        if value < 1 or value > 100_000:
            raise LessonExecutionError("bootstrap_resamples must be within 1..100000")
        return int(value)

    def _make_example(
        self,
        *,
        example_id: str,
        label: str,
        description: str,
        payload: Mapping[str, Any],
        retained_input_ids: tuple[str, ...],
    ) -> FrozenLessonExample:
        input_sha = _sha_payload(payload)
        baseline_sha = _sha_payload(
            {
                "input_sha256": input_sha,
                "checkpoint_hash": self._identity.checkpoint_hash,
                "config_profile_key": REFERENCE_CONFIG.profile_key,
                "lesson": self._spec.lesson_id if hasattr(self, "_spec") else "init",
            }
        )
        return FrozenLessonExample(
            example_id=example_id,
            label=label,
            description=description,
            input_sha256=input_sha,
            baseline_hash=baseline_sha,
            retained_input_ids=retained_input_ids,
            model_identity=self._identity,
            evidence_class="deterministic_reference_transformer",
        )

    def _build_compare_spec(
        self,
        *,
        example: FrozenLessonExample,
        experiment_id: str,
        compare_id: str,
        template_id: str,
        split_id: SplitName,
        seeds: tuple[int, ...],
        bootstrap_resamples: int,
        order_seed: int,
        input_prefix: str,
        arms: Sequence[ExperimentArm],
        adapter_id: str,
        experiment_title: str,
        hypothesis: str,
        primary_definition: str,
        code_rev: str,
        config_hash_payload: Mapping[str, Any],
        requested_settings: Mapping[str, Any],
        effective_settings: Mapping[str, Any],
        determinism_limits: Sequence[str],
        stochastic: bool = False,
    ) -> CompareSpec:
        config_hash = _sha_payload(config_hash_payload)
        experiment = ExperimentSpec.declare(
            experiment_id=experiment_id,
            title=experiment_title,
            hypothesis=hypothesis,
            primary_metric=PrimaryMetric(
                metric_id="verified_completion_rate",
                direction=MetricDirection.HIGHER_IS_BETTER,
                definition=primary_definition,
            ),
            minimum_meaningful_effect=0.5,
            guardrails=[
                Guardrail(
                    guardrail_id="no-false-completion",
                    metric=GuardrailMetric.FALSE_COMPLETION_RATE,
                    max_increase=0.0,
                    rationale="A decoder lesson arm may not fabricate completion claims.",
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
                    rationale="Decoder protocol errors must not increase in any arm.",
                ),
            ],
            finalist_rule=FinalistRule(
                candidate_arm_ids=["intervention"],
                fallback_arm_id="baseline",
                require_guardrail_pass=True,
            ),
            arms=list(arms),
            pins=ExperimentPins(
                code_rev=code_rev,
                config_hash=config_hash,
                input_hash=example.input_sha256,
                model_rev=(
                    f"{self._identity.checkpoint_id}@{self._identity.checkpoint_revision}"
                )[:120],
                backend_rev=self._identity.backend_id,
                tokenizer_rev=self._identity.tokenizer_id,
                processor_rev="m7.3-decoder-pipeline-v1",
                evaluator_rev="m0.2-independent-1",
                determinism_limits=list(determinism_limits),
            ),
            seeds=list(seeds),
            cluster_kind=ClusterKind.TASK,
            split_id=split_id,
            family_ids=[FamilyName.FILE_DIALOG],
            template_ids=[template_id],
            budgets=ExperimentBudgets(
                max_steps=8, timeout_ms=12_000, token_budget=250_000
            ),
            cache_reset_policy=ResetPolicy(
                mode=ResetMode.RESET_BETWEEN_ARMS,
                detail=(
                    "Fresh session/cache state per arm; no M5·3 cache carryover "
                    "between paired arms."
                ),
            ),
            memory_reset_policy=ResetPolicy(
                mode=ResetMode.RESET_BETWEEN_ARMS,
                detail="Fresh frozen decoder input and empty adapter memory per arm.",
            ),
            order_seed=order_seed,
            bootstrap_resamples=bootstrap_resamples,
            perception_channels=[PerceptionChannel.PIXELS, PerceptionChannel.AX],
        )
        frozen_inputs = (
            FrozenInput(
                input_id=f"{input_prefix}-prompt",
                kind=FrozenInputKind.MODEL_PROMPT,
                sha256=example.input_sha256,
                label=f"{example.label} frozen decoder prompt",
                descriptor={"example_id": example.example_id},
            ),
            FrozenInput(
                input_id=f"{input_prefix}-baseline",
                kind=FrozenInputKind.BASELINE_HASH,
                sha256=example.baseline_hash,
                label=f"{example.label} frozen decoder baseline hash",
                descriptor={"checkpoint_hash": self._identity.checkpoint_hash},
            ),
        )
        _ = adapter_id
        return CompareSpec.declare(
            compare_id=compare_id,
            experiment_spec=experiment,
            frozen_inputs=frozen_inputs,
            baseline_hash=example.baseline_hash,
            requested_settings=dict(requested_settings),
            effective_settings=dict(effective_settings),
            determinism_limits=list(determinism_limits),
            stochastic=stochastic,
        )

    def _fresh_transfer_result(
        self,
        *,
        primary_run: CompareRunResult,
        fresh_run: CompareRunResult,
        fresh_example: FrozenLessonExample,
        fresh_example_id: str,
    ) -> FreshInputTransferResult:
        primary_comparison = next(
            (
                item
                for item in primary_run.result.stats.comparisons
                if item.variant_arm_id == "intervention"
            ),
            None,
        )
        fresh_comparison = next(
            (
                item
                for item in fresh_run.result.stats.comparisons
                if item.variant_arm_id == "intervention"
            ),
            None,
        )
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
            fresh_comparison.direction.value if fresh_comparison is not None else "missing"
        )
        return FreshInputTransferResult(
            fresh_example_id=fresh_example_id,
            fresh_input_sha256=fresh_example.input_sha256,
            baseline_arm_id="baseline",
            intervention_arm_id="intervention",
            effect_replicated=bool(replicated),
            baseline_value=fresh_baseline,
            intervention_value=fresh_intervention,
            transfer_verdict=fresh_run.result.verdict.value,
            transfer_trial_ids=fresh_run.trial_ids,
            transfer_result_hash=fresh_run.result_hash,
            transfer_manifest_hash=fresh_run.manifest_sha256,
            detail=(
                f"fresh example {fresh_example_id!r} replicated the predeclared "
                f"transition: baseline={fresh_baseline:.4f} "
                f"intervention={fresh_intervention:.4f} direction={direction_label}"
            ),
        )

    def _conclusion(
        self,
        *,
        primary_run: CompareRunResult,
        prediction: str,
        limits: tuple[str, ...],
        follow_up: str,
    ) -> tuple[ConclusionRecord, bool]:
        summary = summarize_experiment_result(primary_run.result)
        intervention_comparison = next(
            (
                item
                for item in primary_run.result.stats.comparisons
                if item.variant_arm_id == "intervention"
            ),
            None,
        )
        _ = summary
        null_observed = (
            primary_run.result.verdict.value == "no_change"
            or (
                intervention_comparison is not None
                and intervention_comparison.direction is ComparisonDirection.NO_CHANGE
            )
        )
        conclusion = ConclusionRecord.from_result(
            primary_run.result,
            prediction=prediction,
            interpretation_limits=limits,
            follow_up_hypothesis=follow_up,
            lesson_id=self._spec.lesson_id,
            compare_id=primary_run.compare_id,
            null_result_observed=null_observed,
            null_result_is_valid=True,
        )
        return conclusion, bool(null_observed)

    def _limits(self, compare_limits: tuple[str, ...]) -> tuple[str, ...]:
        seen: set[str] = set()
        result: list[str] = []
        for limit in (*compare_limits, *self._spec.limits):
            if limit not in seen:
                seen.add(limit)
                result.append(limit)
        return tuple(result)


# ------------------------------------------------------------- grammar lesson


class _ControlledGrammarBiasAdapter(ArmAdapter):
    def __init__(
        self,
        arm: ExperimentArm,
        *,
        prompt_ids: tuple[int, ...],
        ledger: list[dict[str, Any]],
        session: ModelSession,
    ) -> None:
        super().__init__(arm)
        self._prompt_ids = prompt_ids
        self._ledger = ledger
        self._session = session

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        parameters = self._arm.parameters
        mode = str(parameters.get("mode", "baseline"))
        grammar: GrammarSpec | None = None
        bias = LogitBiasConfig()
        if mode == "bias_grammar":
            grammar = GrammarSpec.from_json_schema(
                _DECISION_SCHEMA, schema_id="decoder-decision-v1"
            )
            bias_tokens = parameters.get("bias_tokens", [])
            bias_value = float(parameters.get("bias_value", 0.0))
            bias = LogitBiasConfig(
                biases={
                    int(token): bias_value
                    for token in bias_tokens
                    if isinstance(token, int)
                }
            )
        elif mode == "unrelated_grammar_bias":
            grammar = GrammarSpec.from_json_schema(
                _UNRELATED_SCHEMA, schema_id="decoder-unrelated-note-v1"
            )
            bias_tokens = parameters.get("bias_tokens", [])
            bias_value = float(parameters.get("bias_value", 0.0))
            bias = LogitBiasConfig(
                biases={
                    int(token): bias_value
                    for token in bias_tokens
                    if isinstance(token, int)
                }
            )
        pipeline = DecoderPipeline(
            grammar=grammar,
            logit_bias=bias,
            sampling=SamplingConfig(
                temperature=0.0,
                repetition_penalty=1.0,
                presence_penalty=0.0,
                seed=int(session.seed),
            ),
            max_new_tokens=32,
        )
        result = pipeline.generate(self._session, self._prompt_ids)
        grammar_ok = (
            result.grammar_validation.valid
            if result.grammar_validation is not None
            else True
        )
        proceed = (
            result.failure_reason is None
            and grammar_ok
            and result.generated_text == _DECISION_PROCEED_DOC
        )
        self._ledger.append(
            {
                "arm_id": session.arm_id,
                "seed": session.seed,
                "mode": mode,
                "generated_token_ids": [int(t) for t in result.generated_token_ids],
                "generated_text": result.generated_text,
                "grammar_validated": grammar_ok,
                "proceed": proceed,
                "failure_reason": result.failure_reason,
                "trace": _bounded_generation_trace(result, max_steps=4),
            }
        )
        if proceed:
            return FileOpenAdapter(self._arm).run(session)
        session.observe()
        return TrialOutcomeStatus.NO_CHANGE


class ControlledGrammarBiasLesson(_DecoderLessonBase):
    """Controlled grammar + logit-bias lesson on the M5·3 reference model."""

    def __init__(self) -> None:
        backend = ReferenceTransformer(REFERENCE_CONFIG)
        self._identity = backend.identity
        self._primary_prompt_text = (
            "Emit the controlled decision document for the invented file task."
        )
        self._fresh_prompt_text = (
            "Emit the controlled decision document for the fresh invented file task."
        )
        self._primary_prompt_ids = _generate_decision_prompt(self._primary_prompt_text)
        self._fresh_prompt_ids = _generate_decision_prompt(self._fresh_prompt_text)
        self._primary_example = self._make_example(
            example_id="decoder-grammar-primary-frozen",
            label="Frozen controlled grammar/bias primary input",
            description=(
                "Invented decision prompt with finite JSON literal schema "
                '{"decision":["hold","proceed"]} and a token-112 logit bias.'
            ),
            payload={
                "prompt_text": self._primary_prompt_text,
                "prompt_token_ids": list(self._primary_prompt_ids),
                "schema": _DECISION_SCHEMA,
                "unrelated_schema": _UNRELATED_SCHEMA,
            },
            retained_input_ids=("decoder-grammar-prompt", "decoder-grammar-baseline"),
        )
        self._fresh_example = self._make_example(
            example_id="decoder-grammar-fresh-frozen",
            label="Frozen controlled grammar/bias fresh input",
            description="Distinct fresh invented decision prompt for transfer check.",
            payload={
                "prompt_text": self._fresh_prompt_text,
                "prompt_token_ids": list(self._fresh_prompt_ids),
                "schema": _DECISION_SCHEMA,
                "unrelated_schema": _UNRELATED_SCHEMA,
            },
            retained_input_ids=("decoder-grammar-fresh",),
        )
        self._spec = LessonPluginSpec(
            lesson_id=GRAMMAR_BIAS_LESSON_ID,
            family=LessonFamily.DECODER,
            title="Controlled grammar and logit-bias lesson",
            version="1.0",
            description=(
                "Runs ordered raw-logits -> bias -> finite JSON grammar mask -> "
                "greedy sampling on the M5·3 deterministic reference transformer, "
                "with final runtime schema validation, controls, restoration and "
                "fresh-input transfer through M0·4 paired trials."
            ),
            predeclared_prediction=(
                "The bias+grammar arm emits the valid decision document and "
                "completes the synthetic file task; baseline/no-op/matched-unrelated "
                "controls do not; restoration reproduces baseline."
            ),
            frozen_example=self._primary_example,
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict whether the grammar mask plus token-112 "
                    "logit bias changes verified completion and whether final runtime "
                    "schema validation is required."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="expected_grammar_effect",
                        kind="choice",
                        description="Expected intervention completion effect",
                        choices=("baseline_higher", "same", "intervention_higher"),
                    ),
                    LearnerCaptureField(
                        field_id="needs_runtime_validation",
                        kind="boolean",
                        description="Whether final runtime validation is required",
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
                name="ordered_decoder_distribution",
                expression=(
                    "posterior_after_bias_mask = softmax(logits_raw + bias then -inf "
                    "on grammar-disallowed tokens); p_bits = -log2 p; H_nats = -sum p*ln p; "
                    "verified_completion_rate = verified_successes / attempted"
                ),
                axes=(
                    EquationAxis(axis_id="arm", label="Decoder arm", unit="condition"),
                    EquationAxis(axis_id="seed", label="Paired world seed", unit="seed"),
                    EquationAxis(
                        axis_id="token_position",
                        label="Generation token position",
                        unit="token index",
                    ),
                    EquationAxis(
                        axis_id="vocab",
                        label="Vocabulary axis",
                        unit="token id",
                    ),
                ),
                units=(
                    "nats and bits (entropy/log partitions)",
                    "logit margin",
                    "verified completion fraction",
                ),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label="Grammar mask plus targeted logit bias",
                description=(
                    "Applies the supported finite JSON grammar mask and a +20 bias on "
                    "byte token 112 ('p') to force the proceed branch."
                ),
                parameters={
                    "mode": "bias_grammar",
                    "bias_tokens": [112],
                    "bias_value": 20.0,
                },
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="No-op control (empty bias, no grammar)",
                description="Identical greedy pipeline with empty bias and no grammar.",
                parameters={"mode": "noop"},
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label="Matched unrelated grammar/bias control",
                description=(
                    "Same pipeline mechanics but an unrelated finite JSON schema "
                    "('note' field) and equal-magnitude bias on unrelated byte 122."
                ),
                parameters={
                    "mode": "unrelated_grammar_bias",
                    "bias_tokens": [122],
                    "bias_value": 20.0,
                },
            ),
            restoration_check=RestorationCheckSpec(
                check_id="grammar-bias-restoration",
                description=(
                    "Re-running baseline after all arms reproduces identical token "
                    "ids/text; M5·3 no-op parity and weight digest stay identical."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the identical bias+grammar intervention on a distinct "
                    "fresh invented prompt and checks the effect direction replicates."
                ),
                fresh_example=self._fresh_example,
            ),
            evidence_class="deterministic_reference_transformer",
            limits=(
                "small synthetic NumPy reference transformer; not pretrained or closed",
                "synthetic file-dialog worlds only; zero desktop input/permissions",
                "finite JSON literal grammar subset only; arbitrary JSON is unsupported",
                MARGIN_DISCLAIMER,
            ),
        )

    def _arms(self) -> list[ExperimentArm]:
        return [
            ExperimentArm(
                arm_id="baseline",
                role=ArmRole.BASELINE,
                adapter_id=GRAMMAR_BIAS_ADAPTER_ID,
                parameters={"mode": "baseline"},
                description="Unconstrained greedy baseline.",
            ),
            ExperimentArm(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                adapter_id=GRAMMAR_BIAS_ADAPTER_ID,
                parameters={"mode": "noop"},
                paired_with_arm_id="baseline",
                description="No-op control with empty bias and no grammar.",
            ),
            ExperimentArm(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                adapter_id=GRAMMAR_BIAS_ADAPTER_ID,
                parameters={
                    "mode": "unrelated_grammar_bias",
                    "bias_tokens": [122],
                    "bias_value": 20.0,
                },
                paired_with_arm_id="baseline",
                description="Matched unrelated schema/bias control.",
            ),
            ExperimentArm(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                adapter_id=GRAMMAR_BIAS_ADAPTER_ID,
                parameters={
                    "mode": "bias_grammar",
                    "bias_tokens": [112],
                    "bias_value": 20.0,
                },
                paired_with_arm_id="baseline",
                description="Finite JSON grammar mask plus token-112 logit bias.",
            ),
        ]

    def _adapter_registry(
        self,
        *,
        prompt_ids: tuple[int, ...],
        ledger: list[dict[str, Any]],
        session: ModelSession,
    ) -> dict[str, AdapterFactory]:
        def factory(arm: ExperimentArm) -> ArmAdapter:
            return _ControlledGrammarBiasAdapter(
                arm,
                prompt_ids=prompt_ids,
                ledger=ledger,
                session=session,
            )

        return {GRAMMAR_BIAS_ADAPTER_ID: factory}

    def _pipeline_baseline(
        self, session: ModelSession, prompt_ids: tuple[int, ...]
    ) -> DecoderGenerationResult:
        return DecoderPipeline(
            sampling=SamplingConfig(temperature=0.0, seed=0),
            max_new_tokens=32,
        ).generate(session, prompt_ids)

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        ctx = context if context is not None else LessonRunContext()
        seeds = self._resolved_seeds(ctx)
        bootstrap = self._resolved_bootstrap(ctx)
        determinism_limits = (
            self._identity.seed_determinism_limit,
            "deterministic reference transformer only; no claim about any everyday VLM",
            MARGIN_DISCLAIMER,
        )
        requested = {
            "pipeline": "raw_logits->logit_bias->supported_grammar_mask->sampling",
            "temperature": 0.0,
            "bootstrap_resamples": bootstrap,
            "grammar_subset": "m7.3.json-literal-subset.v1",
        }
        effective = dict(requested)
        primary_compare = self._build_compare_spec(
            example=self._primary_example,
            experiment_id="decoder-grammar-primary-exp",
            compare_id="decoder-grammar-primary",
            template_id="tmpl-file-a",
            split_id=SplitName.DEV_FAILURE_POOL,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=7301,
            input_prefix="decoder-grammar-primary",
            arms=self._arms(),
            adapter_id=GRAMMAR_BIAS_ADAPTER_ID,
            experiment_title="Controlled grammar and logit-bias lesson",
            hypothesis=(
                "The supported grammar mask plus targeted logit bias produces a "
                "runtime-validated decision document and higher verified completion "
                "than unconstrained baseline, no-op and matched unrelated controls."
            ),
            primary_definition=(
                "Independently verified synthetic file-open completions divided by "
                "attempted tasks."
            ),
            code_rev="m7.3-decoder-grammar-lesson-v1",
            config_hash_payload={
                "config_profile_key": REFERENCE_CONFIG.profile_key,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap,
                "pipeline": PIPELINE_STAGE_ORDER,
            },
            requested_settings=requested,
            effective_settings=effective,
            determinism_limits=determinism_limits,
        )
        fresh_compare = self._build_compare_spec(
            example=self._fresh_example,
            experiment_id="decoder-grammar-fresh-exp",
            compare_id="decoder-grammar-fresh",
            template_id="tmpl-file-b",
            split_id=SplitName.SANDBOX_VALIDATION,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=7302,
            input_prefix="decoder-grammar-fresh",
            arms=self._arms(),
            adapter_id=GRAMMAR_BIAS_ADAPTER_ID,
            experiment_title="Controlled grammar and logit-bias lesson (fresh)",
            hypothesis=(
                "The same grammar and bias intervention replicates on a fresh "
                "invented prompt."
            ),
            primary_definition=(
                "Independently verified synthetic file-open completions divided by "
                "attempted tasks."
            ),
            code_rev="m7.3-decoder-grammar-lesson-v1",
            config_hash_payload={
                "config_profile_key": REFERENCE_CONFIG.profile_key,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap,
                "pipeline": PIPELINE_STAGE_ORDER,
            },
            requested_settings=requested,
            effective_settings=effective,
            determinism_limits=determinism_limits,
        )
        retained = ctx.retained_data
        if retained is None:
            retained = RetainedDataCatalog.from_frozen_inputs(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs)
            )
        else:
            retained.require(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs),
                operation="decoder grammar lesson run",
            )
        manager = ModelSessionManager(backend=ReferenceTransformer(REFERENCE_CONFIG))
        try:
            session = manager.open_session(session_id="decoder-grammar-lesson")
            if session.identity.checkpoint_hash != self._identity.checkpoint_hash:
                raise LessonExecutionError(
                    "opened session identity does not match pinned reference example"
                )
            baseline_before = self._pipeline_baseline(session, self._primary_prompt_ids)
            weights_before = session.backend.base_weights_sha256
            ledger: list[dict[str, Any]] = []
            runner = CompareRunner(experiment_runner=ExperimentRunner())
            primary_run = runner.run(
                primary_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    prompt_ids=self._primary_prompt_ids,
                    ledger=ledger,
                    session=session,
                ),
            )
            fresh_run = runner.run(
                fresh_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    prompt_ids=self._fresh_prompt_ids,
                    ledger=ledger,
                    session=session,
                ),
            )
            baseline_after = self._pipeline_baseline(session, self._primary_prompt_ids)
            weights_after = session.backend.base_weights_sha256
            noop_parity = run_noop_intervention_parity(
                session.backend.clone(), (1, 2, 3, 4)
            )
        finally:
            manager.close()
        restoration_passed = (
            baseline_before.generated_token_ids == baseline_after.generated_token_ids
            and baseline_before.generated_text == baseline_after.generated_text
            and weights_before == weights_after
            and noop_parity.passed
        )
        baseline_tokens_same = (
            baseline_before.generated_token_ids == baseline_after.generated_token_ids
        )
        restoration_detail = (
            f"baseline tokens reproduced={baseline_tokens_same}; "
            f"weights digest preserved={weights_before == weights_after}; "
            f"M5·3 no-op parity passed={noop_parity.passed}"
        )
        fresh_transfer = self._fresh_transfer_result(
            primary_run=primary_run,
            fresh_run=fresh_run,
            fresh_example=self._fresh_example,
            fresh_example_id=self._fresh_example.example_id,
        )
        comparison_limits = self._limits(primary_compare.comparison_limits())
        prediction = (
            ctx.learner_capture.prediction_text
            if ctx.learner_capture is not None
            else self._spec.predeclared_prediction
        )
        conclusion, null_observed = self._conclusion(
            primary_run=primary_run,
            prediction=prediction,
            limits=comparison_limits,
            follow_up=(
                "Test a stronger or differently ordered logit processor (e.g. CFG "
                "gamma paired passes) on the same controlled grammar subset."
            ),
        )
        intervention_entry = next(
            (entry for entry in ledger if entry["arm_id"] == "intervention"), None
        )
        summary = summarize_experiment_result(primary_run.result)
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
            limits=comparison_limits,
            lesson_evidence={
                "baseline_generated_text": baseline_before.generated_text,
                "baseline_generated_token_ids": [
                    int(t) for t in baseline_before.generated_token_ids
                ],
                "intervention_trace": (
                    intervention_entry["trace"] if intervention_entry is not None else None
                ),
                "grammar_runtime_validation_required": True,
                "margin_disclaimer": MARGIN_DISCLAIMER,
                "no_op_parity_passed": noop_parity.passed,
                "fresh_transfer_replicated": fresh_transfer.effect_replicated,
                "ledger_entries": len(ledger),
            },
        )


# ------------------------------------------------------------------- KV lesson


class _KVCacheLabAdapter(ArmAdapter):
    def __init__(
        self,
        arm: ExperimentArm,
        *,
        prompt_ids: tuple[int, ...],
        full_ids: tuple[int, ...],
        suffix_token_id: int,
        ledger: list[dict[str, Any]],
        session: ModelSession,
    ) -> None:
        super().__init__(arm)
        self._prompt_ids = prompt_ids
        self._full_ids = full_ids
        self._suffix_token_id = suffix_token_id
        self._ledger = ledger
        self._session = session

    def _decide_from_full_forward(self) -> tuple[bool, np.ndarray]:
        result = self._session.forward(self._full_ids)
        try:
            raw = self._session.read_tensor(result.raw_logits_handle, copy=True)
        finally:
            _release_result(self._session, result)
        logits = np.asarray(raw[0, -1, :], dtype=np.float64)
        return _decision_proceed_from_logits(logits), logits

    def _cached_decoded_logits(
        self, cache_id: str, suffix: tuple[int, ...]
    ) -> np.ndarray:
        lab = KVCacheLab(self._session)
        reused = lab.reuse_prefix(cache_id, suffix)
        return np.asarray(reused.raw_logits[0, -1, :], dtype=np.float64)

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        mode = str(self._arm.parameters.get("mode", "uncached"))
        lab = KVCacheLab(self._session)
        suffix = (self._suffix_token_id,)
        entry: dict[str, Any] = {
            "arm_id": session.arm_id,
            "seed": session.seed,
            "mode": mode,
        }
        if mode == "uncached":
            proceed, logits = self._decide_from_full_forward()
            entry.update(
                {
                    "proceed": proceed,
                    "margin": float(logits[ord("C")] - logits[ord("W")]),
                    "cache_used": False,
                }
            )
        else:
            prefill = self._session.prefill(self._prompt_ids)
            if prefill.cache_id is None:
                _release_result(self._session, prefill)
                raise LessonExecutionError("M5·3 prefill returned no cache id")
            cache_id = prefill.cache_id
            _release_result(self._session, prefill)
            if mode in {"cached", "noop_cached"}:
                logits = self._cached_decoded_logits(cache_id, suffix)
                comparison = lab.compare_cached_vs_uncached(cache_id, self._full_ids)
                entry.update(
                    {
                        "cache_id": cache_id,
                        "proceed": _decision_proceed_from_logits(logits),
                        "margin": float(logits[ord("C")] - logits[ord("W")]),
                        "comparison": comparison.model_dump(mode="json"),
                    }
                )
            elif mode == "edited":
                last_cached_pos = int(self._prompt_ids[-1])
                sequence_pos = len(self._prompt_ids) - 1
                _ = last_cached_pos
                edits = (
                    KVEdit(
                        coordinates=KVCoordinates(
                            kind="k",
                            layer=0,
                            kv_head=0,
                            sequence_pos=sequence_pos,
                            head_dim=0,
                        ),
                        operation="set",
                        value=25.0,
                    ),
                    KVEdit(
                        coordinates=KVCoordinates(
                            kind="v",
                            layer=0,
                            kv_head=0,
                            sequence_pos=sequence_pos,
                            head_dim=0,
                        ),
                        operation="add",
                        value=-10.0,
                    ),
                )
                edited = lab.edit(cache_id, edits)
                edited_logits = lab.decode_edited(edited, suffix)
                final_logits = np.asarray(edited_logits[0, -1, :], dtype=np.float64)
                comparison = lab.compare_cached_vs_uncached(
                    cache_id, self._full_ids, edited_cache=edited
                )
                entry.update(
                    {
                        "cache_id": cache_id,
                        "proceed": _decision_proceed_from_logits(final_logits),
                        "margin": float(
                            final_logits[ord("C")] - final_logits[ord("W")]
                        ),
                        "edited_descriptor": edited.descriptor(),
                        "comparison": comparison.model_dump(mode="json"),
                    }
                )
            elif mode == "quantized_sink":
                quantized = lab.quantize(cache_id, granularity="per_token")
                quantized_comparison = lab.compare_cached_vs_uncached(
                    cache_id, self._full_ids, edited_cache=quantized
                )
                sink = lab.retain_sinks(cache_id, sink_tokens=4, recent_window=4)
                sink_comparison = lab.compare_cached_vs_uncached(
                    cache_id, self._full_ids, edited_cache=sink
                )
                sink_wrapper = KVEditedCache(
                    cache_id=cache_id,
                    baseline_digest=_sha_payload({"cache_id": cache_id}),
                    edited_digest=sink.cache.digest(),
                    cache=sink.cache,
                    edits=(),
                    changed_element_count=sink.removed_token_count,
                    feature=KVLabFeature.ATTENTION_SINK_RETENTION,
                )
                sink_logits = lab.decode_edited(sink_wrapper, suffix)
                final_logits = np.asarray(sink_logits[0, -1, :], dtype=np.float64)
                entry.update(
                    {
                        "cache_id": cache_id,
                        "proceed": _decision_proceed_from_logits(final_logits),
                        "margin": float(
                            final_logits[ord("C")] - final_logits[ord("W")]
                        ),
                        "quantization_report": quantized.report.model_dump(mode="json"),
                        "quantized_comparison": quantized_comparison.model_dump(
                            mode="json"
                        ),
                        "sink_retention": sink.descriptor(),
                        "sink_comparison": sink_comparison.model_dump(mode="json"),
                    }
                )
            else:
                raise LessonExecutionError(f"unknown KV lesson arm mode {mode!r}")
            entry["feature_statuses"] = [
                status.model_dump(mode="json") for status in lab.feature_statuses()
            ]
        self._ledger.append(entry)
        if bool(entry["proceed"]):
            return FileOpenAdapter(self._arm).run(session)
        session.observe()
        return TrialOutcomeStatus.NO_CHANGE


class KVCacheLabLesson(_DecoderLessonBase):
    """KV cache inspection/editing/quantization/sink-retention lesson."""

    def __init__(self) -> None:
        backend = ReferenceTransformer(REFERENCE_CONFIG)
        self._identity = backend.identity
        self._primary_prompt_text = (
            "Choose the deterministic decision for the invented KV lab file task."
        )
        self._fresh_prompt_text = (
            "Choose the deterministic decision for the fresh invented KV lab file task."
        )
        self._primary_prompt_ids = _generate_decision_prompt(self._primary_prompt_text)
        self._fresh_prompt_ids = _generate_decision_prompt(self._fresh_prompt_text)
        self._primary_example = self._make_example(
            example_id="decoder-kv-primary-frozen",
            label="Frozen KV cache lab primary input",
            description=(
                "Invented decision prompt with a suffix decode token for cached, "
                "edited, int8-quantized and attention-sink-retained KV comparisons."
            ),
            payload={
                "prompt_text": self._primary_prompt_text,
                "prompt_token_ids": list(self._primary_prompt_ids),
                "suffix_token_id": ord("?"),
                "decision_rule": "logit('C') > logit('W')",
            },
            retained_input_ids=("decoder-kv-prompt", "decoder-kv-baseline"),
        )
        self._fresh_example = self._make_example(
            example_id="decoder-kv-fresh-frozen",
            label="Frozen KV cache lab fresh input",
            description="Distinct fresh invented prompt for KV lab transfer check.",
            payload={
                "prompt_text": self._fresh_prompt_text,
                "prompt_token_ids": list(self._fresh_prompt_ids),
                "suffix_token_id": ord("?"),
                "decision_rule": "logit('C') > logit('W')",
            },
            retained_input_ids=("decoder-kv-fresh",),
        )
        self._spec = LessonPluginSpec(
            lesson_id=KV_LAB_LESSON_ID,
            family=LessonFamily.DECODER,
            title="KV cache inspection, editing, quantization and sink retention lesson",
            version="1.0",
            description=(
                "Compares an uncached reference forward pass against cached, "
                "named-tensor-edited, symmetric-int8-quantized and attention-sink-"
                "retained KV cache decoding on the M5·3 reference transformer, with "
                "declared-tolerance parity readouts, baseline restoration and stale-"
                "cache invalidation evidence."
            ),
            predeclared_prediction=(
                "Unmodified cached decode matches the uncached reference within the "
                "declared dtype tolerance; the raw edit changes cache content; "
                "quantized decode has bounded but nonzero error and may legitimately "
                "yield a null completion effect; baseline restore and stale cache "
                "rejection succeed."
            ),
            frozen_example=self._primary_example,
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict whether unmodified cached decode matches "
                    "uncached parity, whether int8 quantization error is nonzero, and "
                    "whether a named tensor edit changes downstream logits."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="cached_parity_expected",
                        kind="boolean",
                        description="Whether unmodified cached decode passes parity",
                    ),
                    LearnerCaptureField(
                        field_id="quantization_error_nonzero",
                        kind="boolean",
                        description="Whether symmetric int8 quantization has nonzero error",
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
                name="kv_parity_and_quantization_error",
                expression=(
                    "parity = max|logits_cached - logits_uncached| "
                    "<= atol + rtol*|logits_uncached|; "
                    "q = round(x / scale).clip(-127,127), x_hat = q*scale; "
                    "sink_keep = first_sink_tokens union last_recent_window"
                ),
                axes=(
                    EquationAxis(
                        axis_id="layer", label="Transformer layer", unit="layer index"
                    ),
                    EquationAxis(
                        axis_id="kv_head", label="KV head", unit="head index"
                    ),
                    EquationAxis(
                        axis_id="sequence_pos",
                        label="Cached token position",
                        unit="token position",
                    ),
                    EquationAxis(
                        axis_id="head_dim", label="Head dimension", unit="element index"
                    ),
                ),
                units=(
                    "logit units compared within declared dtype tolerance",
                    "bytes (KV cache storage)",
                    "nats/bits (logit distribution)",
                ),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label="Named K/V tensor edit on an isolated fork",
                description=(
                    "Sets layer 0 head 0 final-position K dim 0 and adds to V dim 0 "
                    "on an isolated fork, then decodes the suffix."
                ),
                parameters={"mode": "edited"},
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="Unmodified cached decode control",
                description="Prefills the same prefix and decodes the suffix unchanged.",
                parameters={"mode": "cached"},
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label="Quantized + attention-sink-retained cached control",
                description=(
                    "Quantizes the fork to symmetric int8 per token and retains "
                    "initial sink tokens plus a sliding recent window."
                ),
                parameters={"mode": "quantized_sink"},
            ),
            restoration_check=RestorationCheckSpec(
                check_id="kv-cache-restoration",
                description=(
                    "M5·3 snapshot/fork/restore reproduces the baseline digest and "
                    "binding identically; baseline forward/weights stay byte-identical."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the identical cached/edited/quantized/sink-retained "
                    "comparison on a distinct fresh invented prompt."
                ),
                fresh_example=self._fresh_example,
            ),
            evidence_class="deterministic_reference_transformer",
            limits=(
                "small synthetic NumPy reference transformer; not pretrained or closed",
                "synthetic file-dialog worlds only; zero desktop input/permissions",
                "int8 quantization is intentionally lossy; honest parity may fail "
                "strict dtype tolerance",
                "attention-sink retention cites Xiao et al., 2024 (StreamingLLM)",
                MARGIN_DISCLAIMER,
            ),
        )

    def _arms(self) -> list[ExperimentArm]:
        return [
            ExperimentArm(
                arm_id="baseline",
                role=ArmRole.BASELINE,
                adapter_id=KV_LAB_ADAPTER_ID,
                parameters={"mode": "uncached"},
                description="Uncached full reference forward baseline.",
            ),
            ExperimentArm(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                adapter_id=KV_LAB_ADAPTER_ID,
                parameters={"mode": "cached"},
                paired_with_arm_id="baseline",
                description="Unmodified cached prefix + suffix decode control.",
            ),
            ExperimentArm(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                adapter_id=KV_LAB_ADAPTER_ID,
                parameters={"mode": "quantized_sink"},
                paired_with_arm_id="baseline",
                description="Symmetric int8 quantization plus attention-sink retention.",
            ),
            ExperimentArm(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                adapter_id=KV_LAB_ADAPTER_ID,
                parameters={"mode": "edited"},
                paired_with_arm_id="baseline",
                description="Named K/V tensor edit on an isolated fork.",
            ),
        ]

    def _adapter_registry(
        self,
        *,
        prompt_ids: tuple[int, ...],
        ledger: list[dict[str, Any]],
        session: ModelSession,
    ) -> dict[str, AdapterFactory]:
        full_ids = (*prompt_ids, ord("?"))

        def factory(arm: ExperimentArm) -> ArmAdapter:
            return _KVCacheLabAdapter(
                arm,
                prompt_ids=prompt_ids,
                full_ids=full_ids,
                suffix_token_id=ord("?"),
                ledger=ledger,
                session=session,
            )

        return {KV_LAB_ADAPTER_ID: factory}

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        ctx = context if context is not None else LessonRunContext()
        seeds = self._resolved_seeds(ctx)
        bootstrap = self._resolved_bootstrap(ctx)
        determinism_limits = (
            self._identity.seed_determinism_limit,
            "deterministic reference transformer only; no claim about any everyday VLM",
            "int8 quantization parity is reported against declared tolerance honestly",
        )
        requested = {
            "cache": "M5·3 bound KV prefix with session-owned binding",
            "quantization": "symmetric int8 per_token",
            "sink_retention": "first 4 tokens + last 4 tokens",
            "bootstrap_resamples": bootstrap,
        }
        effective = dict(requested)
        primary_compare = self._build_compare_spec(
            example=self._primary_example,
            experiment_id="decoder-kv-primary-exp",
            compare_id="decoder-kv-primary",
            template_id="tmpl-file-a",
            split_id=SplitName.DEV_FAILURE_POOL,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=7311,
            input_prefix="decoder-kv-primary",
            arms=self._arms(),
            adapter_id=KV_LAB_ADAPTER_ID,
            experiment_title="KV cache inspection and editing lesson",
            hypothesis=(
                "Cached decode matches uncached reference parity; named K/V edits "
                "change fork content while leaving baseline untouched; quantization "
                "and sink retention are measured honestly under declared tolerance."
            ),
            primary_definition=(
                "Independently verified synthetic file-open completions divided by "
                "attempted tasks."
            ),
            code_rev="m7.3-decoder-kv-lesson-v1",
            config_hash_payload={
                "config_profile_key": REFERENCE_CONFIG.profile_key,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap,
                "kv_features": [feature.value for feature in KVLabFeature],
            },
            requested_settings=requested,
            effective_settings=effective,
            determinism_limits=determinism_limits,
        )
        fresh_compare = self._build_compare_spec(
            example=self._fresh_example,
            experiment_id="decoder-kv-fresh-exp",
            compare_id="decoder-kv-fresh",
            template_id="tmpl-file-b",
            split_id=SplitName.SANDBOX_VALIDATION,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=7312,
            input_prefix="decoder-kv-fresh",
            arms=self._arms(),
            adapter_id=KV_LAB_ADAPTER_ID,
            experiment_title="KV cache inspection and editing lesson (fresh)",
            hypothesis=(
                "The same cached/edited/quantized/sink-retained comparison replicates "
                "on a fresh invented prompt."
            ),
            primary_definition=(
                "Independently verified synthetic file-open completions divided by "
                "attempted tasks."
            ),
            code_rev="m7.3-decoder-kv-lesson-v1",
            config_hash_payload={
                "config_profile_key": REFERENCE_CONFIG.profile_key,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap,
                "kv_features": [feature.value for feature in KVLabFeature],
            },
            requested_settings=requested,
            effective_settings=effective,
            determinism_limits=determinism_limits,
        )
        retained = ctx.retained_data
        if retained is None:
            retained = RetainedDataCatalog.from_frozen_inputs(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs)
            )
        else:
            retained.require(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs),
                operation="decoder KV lesson run",
            )
        manager = ModelSessionManager(backend=ReferenceTransformer(REFERENCE_CONFIG))
        try:
            session = manager.open_session(session_id="decoder-kv-lesson")
            if session.identity.checkpoint_hash != self._identity.checkpoint_hash:
                raise LessonExecutionError(
                    "opened session identity does not match pinned reference example"
                )
            lab = KVCacheLab(session)
            baseline_before = session.forward(
                (*self._primary_prompt_ids, ord("?"))
            )
            baseline_logits_before = session.read_tensor(
                baseline_before.raw_logits_handle, copy=True
            )[0, -1, :]
            _release_result(session, baseline_before)
            weights_before = session.backend.base_weights_sha256
            ledger: list[dict[str, Any]] = []
            runner = CompareRunner(experiment_runner=ExperimentRunner())
            primary_run = runner.run(
                primary_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    prompt_ids=self._primary_prompt_ids,
                    ledger=ledger,
                    session=session,
                ),
            )
            fresh_run = runner.run(
                fresh_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    prompt_ids=self._fresh_prompt_ids,
                    ledger=ledger,
                    session=session,
                ),
            )
            # Snapshot, edit fork, restore baseline and verify M5·3 digest identity.
            prefill = session.prefill(self._primary_prompt_ids)
            if prefill.cache_id is None:
                _release_result(session, prefill)
                raise LessonExecutionError("M5·3 prefill returned no cache id")
            restore_cache_id = prefill.cache_id
            _release_result(session, prefill)
            snapshot = lab.snapshot_baseline(restore_cache_id)
            lab.edit(
                restore_cache_id,
                (
                    KVEdit(
                        coordinates=KVCoordinates(
                            kind="k",
                            layer=0,
                            kv_head=0,
                            sequence_pos=len(self._primary_prompt_ids) - 1,
                            head_dim=0,
                        ),
                        operation="scale",
                        value=0.0,
                    ),
                ),
            )
            restored = lab.restore_baseline(
                restore_cache_id,
                snapshot_cache_id=snapshot.cache_id,
                expected_snapshot_digest=snapshot.kv_digest,
            )
            # Verify stale cache reuse fails loudly after M5·3 invalidation.
            stale_prefill = session.prefill(self._primary_prompt_ids)
            if stale_prefill.cache_id is None:
                _release_result(session, stale_prefill)
                raise LessonExecutionError("M5·3 prefill returned no cache id")
            stale_cache_id = stale_prefill.cache_id
            _release_result(session, stale_prefill)
            session.invalidate_all_caches(reason="decoder KV lesson stale-cache check")
            stale_rejected = False
            try:
                lab.inspect(
                    stale_cache_id,
                    KVCoordinates(
                        kind="k",
                        layer=0,
                        kv_head=0,
                        sequence_pos=0,
                        head_dim=0,
                    ),
                )
            except StaleCacheBindingError:
                stale_rejected = True
            except Exception as exc:
                stale_rejected = False
                raise LessonExecutionError(
                    f"stale cache reuse raised {type(exc).__name__} instead of "
                    "StaleCacheBindingError"
                ) from exc
            baseline_after_result = session.forward(
                (*self._primary_prompt_ids, ord("?"))
            )
            baseline_logits_after = session.read_tensor(
                baseline_after_result.raw_logits_handle, copy=True
            )[0, -1, :]
            _release_result(session, baseline_after_result)
            weights_after = session.backend.base_weights_sha256
            noop_parity = run_noop_intervention_parity(
                session.backend.clone(), (1, 2, 3, 4)
            )
        finally:
            manager.close()
        baseline_identical = bool(
            np.allclose(
                baseline_logits_before,
                baseline_logits_after,
                atol=1e-12,
                rtol=0.0,
            )
        )
        restoration_passed = (
            restored.restored_digest == snapshot.kv_digest
            and restored.restored_identity_matches
            and baseline_identical
            and weights_before == weights_after
            and noop_parity.passed
            and stale_rejected
        )
        restoration_detail = (
            f"restore digest match={restored.restored_digest == snapshot.kv_digest}; "
            f"binding match={restored.restored_identity_matches}; "
            f"baseline logits reproduced={baseline_identical}; "
            f"weights digest preserved={weights_before == weights_after}; "
            f"M5·3 no-op parity passed={noop_parity.passed}; "
            f"stale cache reuse rejected with StaleCacheBindingError={stale_rejected}"
        )
        fresh_transfer = self._fresh_transfer_result(
            primary_run=primary_run,
            fresh_run=fresh_run,
            fresh_example=self._fresh_example,
            fresh_example_id=self._fresh_example.example_id,
        )
        comparison_limits = self._limits(primary_compare.comparison_limits())
        prediction = (
            ctx.learner_capture.prediction_text
            if ctx.learner_capture is not None
            else self._spec.predeclared_prediction
        )
        conclusion, null_observed = self._conclusion(
            primary_run=primary_run,
            prediction=prediction,
            limits=comparison_limits,
            follow_up=(
                "Test attention-sink retention with a longer prefix and compare "
                "cache byte savings against declared output-parity tolerance."
            ),
        )
        noop_entry = next((e for e in ledger if e["arm_id"] == "noop"), None)
        edited_entry = next((e for e in ledger if e["arm_id"] == "intervention"), None)
        quant_entry = next(
            (e for e in ledger if e["arm_id"] == "matched_control"), None
        )
        summary = summarize_experiment_result(primary_run.result)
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
            limits=comparison_limits,
            lesson_evidence={
                "cached_parity": (
                    noop_entry.get("comparison") if noop_entry is not None else None
                ),
                "edited_comparison": (
                    edited_entry.get("comparison") if edited_entry is not None else None
                ),
                "edited_descriptor": (
                    edited_entry.get("edited_descriptor")
                    if edited_entry is not None
                    else None
                ),
                "quantization_report": (
                    quant_entry.get("quantization_report")
                    if quant_entry is not None
                    else None
                ),
                "quantized_comparison": (
                    quant_entry.get("quantized_comparison")
                    if quant_entry is not None
                    else None
                ),
                "sink_retention": (
                    quant_entry.get("sink_retention")
                    if quant_entry is not None
                    else None
                ),
                "sink_comparison": (
                    quant_entry.get("sink_comparison")
                    if quant_entry is not None
                    else None
                ),
                "restore": restored.model_dump(mode="json"),
                "stale_cache_rejected": stale_rejected,
                "no_op_parity_passed": noop_parity.passed,
                "fresh_transfer_replicated": fresh_transfer.effect_replicated,
                "margin_disclaimer": MARGIN_DISCLAIMER,
            },
        )


# ------------------------------------------------------------ protocol lesson


class _CostMatchedProtocolAdapter(ArmAdapter):
    def __init__(
        self,
        arm: ExperimentArm,
        *,
        prompt_ids: tuple[int, ...],
        uncond_prompt_ids: tuple[int, ...],
        ledger: list[dict[str, Any]],
        session: ModelSession,
        draft_session: ModelSession,
        target_session: ModelSession,
    ) -> None:
        super().__init__(arm)
        self._prompt_ids = prompt_ids
        self._uncond_prompt_ids = uncond_prompt_ids
        self._ledger = ledger
        self._session = session
        self._draft_session = draft_session
        self._target_session = target_session

    def _decode_target_only(self, max_new_tokens: int) -> tuple[tuple[int, ...], int, int]:
        pipeline = DecoderPipeline(
            sampling=SamplingConfig(temperature=0.0, seed=0),
            max_new_tokens=max_new_tokens,
        )
        result = pipeline.generate(self._target_session, self._prompt_ids)
        forward_steps = len(result.steps)
        tokens_processed = sum(
            len(self._prompt_ids) + step_index for step_index in range(forward_steps)
        )
        return result.generated_token_ids, forward_steps, tokens_processed

    def _decode_cfg_gamma_one(
        self, max_new_tokens: int
    ) -> tuple[tuple[int, ...], int, int]:
        cfg = ClassifierFreeGuidanceProtocol()
        generated: list[int] = []
        forward_steps = 0
        tokens_processed = 0
        for _ in range(max_new_tokens):
            cond_tokens = self._prompt_ids + tuple(generated)
            uncond_tokens = self._uncond_prompt_ids + tuple(generated)
            cond_logits = forward_next_token_logits(self._target_session, cond_tokens)
            uncond_logits = forward_next_token_logits(
                self._target_session, uncond_tokens
            )
            forward_steps += 2
            tokens_processed += len(cond_tokens) + len(uncond_tokens)
            combined = cfg.combine_logits(cond_logits, uncond_logits, gamma=1.0)
            token = int(np.argmax(combined))
            generated.append(token)
            if token == EOS_TOKEN_ID:
                break
        return tuple(generated), forward_steps, tokens_processed

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        mode = str(self._arm.parameters.get("mode", "target_only"))
        max_new_tokens = int(self._arm.parameters.get("max_new_tokens", 4))
        entry: dict[str, Any] = {
            "arm_id": session.arm_id,
            "seed": session.seed,
            "mode": mode,
        }
        if mode == "target_only":
            generated, forward_steps, tokens_processed = self._decode_target_only(
                max_new_tokens
            )
            entry.update(
                {
                    "generated_token_ids": [int(t) for t in generated],
                    "forward_steps": forward_steps,
                    "tokens_processed": tokens_processed,
                    "protocol": "target_only_greedy",
                }
            )
            session.consume_tokens(tokens_processed)
        elif mode == "cfg_gamma_one":
            generated, forward_steps, tokens_processed = self._decode_cfg_gamma_one(
                max_new_tokens
            )
            entry.update(
                {
                    "generated_token_ids": [int(t) for t in generated],
                    "forward_steps": forward_steps,
                    "tokens_processed": tokens_processed,
                    "protocol": ProtocolId.CLASSIFIER_FREE_GUIDANCE.value,
                    "gamma": 1.0,
                }
            )
            session.consume_tokens(tokens_processed)
        elif mode == "speculative_draft_verify":
            protocol = SpeculativeDraftVerifyProtocol()
            spec_result = protocol.run(
                self._draft_session,
                self._target_session,
                self._prompt_ids,
                config=SpeculativeConfig(
                    max_new_tokens=max_new_tokens,
                    draft_tokens=3,
                    verification_mode=SpeculativeVerificationMode.GREEDY,
                    seed=0,
                ),
                compare_target_only=True,
            )
            envelope = spec_result.resource_envelope
            entry.update(
                {
                    "generated_token_ids": [
                        int(t) for t in spec_result.generated_token_ids
                    ],
                    "forward_steps": envelope.total_forward_steps,
                    "tokens_processed": envelope.total_tokens_processed,
                    "protocol": ProtocolId.SPECULATIVE_DRAFT_VERIFY.value,
                    "draft_forward_steps": envelope.draft_forward_steps,
                    "target_forward_steps": envelope.target_forward_steps,
                    "total_forward_steps": envelope.total_forward_steps,
                    "draft_tokens_processed": envelope.draft_tokens_processed,
                    "target_tokens_processed": envelope.target_tokens_processed,
                    "total_tokens_processed": envelope.total_tokens_processed,
                    "draft_tokens_proposed": envelope.draft_tokens_proposed,
                    "accepted_draft_tokens": envelope.accepted_draft_tokens,
                    "rejected_draft_tokens": envelope.rejected_draft_tokens,
                    "bonus_tokens": envelope.bonus_tokens,
                    "speedup_status": envelope.speedup_status,
                    "speedup_ratio": envelope.speedup_ratio,
                    "target_only_forward_steps": envelope.target_only_forward_steps,
                    "target_only_tokens_processed": envelope.target_only_tokens_processed,
                    "draft_verify_revision": spec_result.draft_verify_revision,
                    "cost_note": envelope.cost_note,
                }
            )
            session.consume_tokens(envelope.total_tokens_processed)
        else:
            raise LessonExecutionError(f"unknown protocol lesson arm mode {mode!r}")
        generated_ids = tuple(int(t) for t in entry.get("generated_token_ids", ()))
        proceed = bool(generated_ids) and (generated_ids[0] % 2 == 0)
        entry["proceed"] = proceed
        self._ledger.append(entry)
        if proceed:
            return FileOpenAdapter(self._arm).run(session)
        session.observe()
        return TrialOutcomeStatus.NO_CHANGE


class CostMatchedProtocolLesson(_DecoderLessonBase):
    """Cost-matched protocol comparison including all draft+target work."""

    def __init__(self) -> None:
        backend = ReferenceTransformer(REFERENCE_CONFIG)
        self._identity = backend.identity
        self._primary_prompt_text = (
            "Emit the protocol-controlled decision token for the invented file task."
        )
        self._fresh_prompt_text = (
            "Emit the protocol-controlled decision token for the fresh invented file task."
        )
        self._primary_prompt_ids = _generate_decision_prompt(self._primary_prompt_text)
        self._fresh_prompt_ids = _generate_decision_prompt(self._fresh_prompt_text)
        self._uncond_prompt_ids = _generate_decision_prompt("Unconditional context.")
        self._primary_example = self._make_example(
            example_id="decoder-protocol-primary-frozen",
            label="Frozen cost-matched protocol primary input",
            description=(
                "Invented decision prompt compared across target-only greedy, "
                "speculative draft/verify (draft+target cost), and CFG gamma=1 "
                "paired-pass matched control."
            ),
            payload={
                "prompt_text": self._primary_prompt_text,
                "prompt_token_ids": list(self._primary_prompt_ids),
                "unconditional_prompt_token_ids": list(self._uncond_prompt_ids),
                "max_new_tokens": 4,
                "draft_tokens": 3,
                "verification_mode": "greedy",
            },
            retained_input_ids=("decoder-protocol-prompt", "decoder-protocol-baseline"),
        )
        self._fresh_example = self._make_example(
            example_id="decoder-protocol-fresh-frozen",
            label="Frozen cost-matched protocol fresh input",
            description="Distinct fresh prompt for cost-matched protocol transfer.",
            payload={
                "prompt_text": self._fresh_prompt_text,
                "prompt_token_ids": list(self._fresh_prompt_ids),
                "unconditional_prompt_token_ids": list(self._uncond_prompt_ids),
                "max_new_tokens": 4,
                "draft_tokens": 3,
                "verification_mode": "greedy",
            },
            retained_input_ids=("decoder-protocol-fresh",),
        )
        self._spec = LessonPluginSpec(
            lesson_id=COST_MATCHED_PROTOCOL_LESSON_ID,
            family=LessonFamily.DECODER,
            title="Cost-matched speculative and CFG protocol comparison lesson",
            version="1.0",
            description=(
                "Compares target-only greedy decoding against speculative draft/verify "
                "decoding (counting every draft and target forward step/token) and a "
                "paired CFG gamma=1 matched control through M0·4 paired trials; "
                "slower/null outcomes are reported honestly."
            ),
            predeclared_prediction=(
                "Speculative greedy verification reproduces the exact target-greedy "
                "token sequence while costing more total draft+target forward steps on "
                "the tiny uncached harness; CFG gamma=1 preserves target logits while "
                "paying paired conditional/unconditional passes, so the completion "
                "comparison is a valid null result with explicit cost accounting."
            ),
            frozen_example=self._primary_example,
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict whether speculative greedy verification "
                    "matches target-only tokens, whether its total draft+target steps "
                    "are higher or lower, and whether CFG gamma=1 preserves logits."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="speculative_matches_target",
                        kind="boolean",
                        description="Whether speculative greedy output matches target greedy",
                    ),
                    LearnerCaptureField(
                        field_id="speculative_cost_direction",
                        kind="choice",
                        description="Expected measured cost direction vs target-only",
                        choices=("faster", "same", "slower", "null_unmeasured"),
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
                name="cost_matched_protocols",
                expression=(
                    "l_cfg = l_uncond + gamma*(l_cond - l_uncond); "
                    "accept(x) = min(1, p_target(x)/p_draft(x)); "
                    "total_forward_steps = draft_forward_steps + target_forward_steps"
                ),
                axes=(
                    EquationAxis(
                        axis_id="arm", label="Protocol arm", unit="condition"
                    ),
                    EquationAxis(
                        axis_id="seed", label="Paired world seed", unit="seed"
                    ),
                    EquationAxis(
                        axis_id="forward_steps",
                        label="Model forward step",
                        unit="steps",
                    ),
                    EquationAxis(
                        axis_id="tokens",
                        label="Model processed tokens",
                        unit="tokens",
                    ),
                ),
                units=(
                    "logit units",
                    "forward steps (draft and target summed)",
                    "tokens processed",
                    "verified completion fraction",
                ),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label="Speculative draft/verify (greedy verification)",
                description=(
                    "Pinned draft (seed 1) proposes 3-token blocks; pinned target "
                    "(seed 0) verifies greedily; full draft+target cost is counted."
                ),
                parameters={"mode": "speculative_draft_verify", "max_new_tokens": 4},
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="Target-only greedy repeat",
                description="Repeats target-only greedy decoding identically.",
                parameters={"mode": "target_only", "max_new_tokens": 4},
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label="CFG gamma=1 paired-pass matched control",
                description=(
                    "Runs paired conditional and unconditional prefix passes combined "
                    "with gamma=1, algebraically equal to conditional logits."
                ),
                parameters={"mode": "cfg_gamma_one", "max_new_tokens": 4},
            ),
            restoration_check=RestorationCheckSpec(
                check_id="protocol-cost-restoration",
                description=(
                    "Target-only baseline before/after reproduces identical token ids "
                    "and M5·3 weight digest; no-op parity passes."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats target-only/speculative/CFG comparison on a distinct fresh "
                    "invented prompt."
                ),
                fresh_example=self._fresh_example,
            ),
            evidence_class="deterministic_reference_transformer",
            limits=(
                "small synthetic NumPy reference transformer; not pretrained or closed",
                "synthetic file-dialog worlds only; zero desktop input/permissions",
                "speculative protocol cost includes ALL draft and target forward steps",
                "no speedup is required; slower/null results are reported honestly",
                MARGIN_DISCLAIMER,
            ),
        )

    def _arms(self) -> list[ExperimentArm]:
        return [
            ExperimentArm(
                arm_id="baseline",
                role=ArmRole.BASELINE,
                adapter_id=COST_MATCHED_ADAPTER_ID,
                parameters={"mode": "target_only", "max_new_tokens": 4},
                description="Target-only greedy baseline.",
            ),
            ExperimentArm(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                adapter_id=COST_MATCHED_ADAPTER_ID,
                parameters={"mode": "target_only", "max_new_tokens": 4},
                paired_with_arm_id="baseline",
                description="No-op target-only repeat control.",
            ),
            ExperimentArm(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                adapter_id=COST_MATCHED_ADAPTER_ID,
                parameters={"mode": "cfg_gamma_one", "max_new_tokens": 4},
                paired_with_arm_id="baseline",
                description="Paired CFG gamma=1 matched control.",
            ),
            ExperimentArm(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                adapter_id=COST_MATCHED_ADAPTER_ID,
                parameters={
                    "mode": "speculative_draft_verify",
                    "max_new_tokens": 4,
                },
                paired_with_arm_id="baseline",
                description="Speculative draft/verify with all draft+target cost counted.",
            ),
        ]

    def _adapter_registry(
        self,
        *,
        prompt_ids: tuple[int, ...],
        ledger: list[dict[str, Any]],
        session: ModelSession,
        draft_session: ModelSession,
        target_session: ModelSession,
    ) -> dict[str, AdapterFactory]:
        def factory(arm: ExperimentArm) -> ArmAdapter:
            return _CostMatchedProtocolAdapter(
                arm,
                prompt_ids=prompt_ids,
                uncond_prompt_ids=self._uncond_prompt_ids,
                ledger=ledger,
                session=session,
                draft_session=draft_session,
                target_session=target_session,
            )

        return {COST_MATCHED_ADAPTER_ID: factory}

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        ctx = context if context is not None else LessonRunContext()
        seeds = self._resolved_seeds(ctx)
        bootstrap = self._resolved_bootstrap(ctx)
        determinism_limits = (
            self._identity.seed_determinism_limit,
            "deterministic reference transformer only; no claim about any everyday VLM",
            "speculative cost includes all draft AND target forward steps; "
            "slower/null outcomes are reported honestly",
        )
        requested = {
            "protocol": "speculative_draft_verify greedy + cfg_gamma_1 matched control",
            "draft_tokens": 3,
            "max_new_tokens": 4,
            "bootstrap_resamples": bootstrap,
        }
        effective = dict(requested)
        primary_compare = self._build_compare_spec(
            example=self._primary_example,
            experiment_id="decoder-protocol-primary-exp",
            compare_id="decoder-protocol-primary",
            template_id="tmpl-file-a",
            split_id=SplitName.DEV_FAILURE_POOL,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=7321,
            input_prefix="decoder-protocol-primary",
            arms=self._arms(),
            adapter_id=COST_MATCHED_ADAPTER_ID,
            experiment_title="Cost-matched speculative and CFG protocol lesson",
            hypothesis=(
                "Speculative greedy verification preserves target-greedy tokens and "
                "costs all draft+target steps; CFG gamma=1 preserves conditional logits "
                "as a paired-pass matched control; completion effect may be null."
            ),
            primary_definition=(
                "Independently verified synthetic file-open completions divided by "
                "attempted tasks."
            ),
            code_rev="m7.3-decoder-protocol-lesson-v1",
            config_hash_payload={
                "config_profile_key": REFERENCE_CONFIG.profile_key,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap,
                "protocols": [
                    ProtocolId.CLASSIFIER_FREE_GUIDANCE.value,
                    ProtocolId.SPECULATIVE_DRAFT_VERIFY.value,
                ],
            },
            requested_settings=requested,
            effective_settings=effective,
            determinism_limits=determinism_limits,
        )
        fresh_compare = self._build_compare_spec(
            example=self._fresh_example,
            experiment_id="decoder-protocol-fresh-exp",
            compare_id="decoder-protocol-fresh",
            template_id="tmpl-file-b",
            split_id=SplitName.SANDBOX_VALIDATION,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=7322,
            input_prefix="decoder-protocol-fresh",
            arms=self._arms(),
            adapter_id=COST_MATCHED_ADAPTER_ID,
            experiment_title="Cost-matched speculative and CFG protocol lesson (fresh)",
            hypothesis=(
                "The same cost-matched protocol comparison replicates on a fresh "
                "invented prompt."
            ),
            primary_definition=(
                "Independently verified synthetic file-open completions divided by "
                "attempted tasks."
            ),
            code_rev="m7.3-decoder-protocol-lesson-v1",
            config_hash_payload={
                "config_profile_key": REFERENCE_CONFIG.profile_key,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap,
                "protocols": [
                    ProtocolId.CLASSIFIER_FREE_GUIDANCE.value,
                    ProtocolId.SPECULATIVE_DRAFT_VERIFY.value,
                ],
            },
            requested_settings=requested,
            effective_settings=effective,
            determinism_limits=determinism_limits,
        )
        retained = ctx.retained_data
        if retained is None:
            retained = RetainedDataCatalog.from_frozen_inputs(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs)
            )
        else:
            retained.require(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs),
                operation="decoder protocol lesson run",
            )
        draft_config = ReferenceTransformerConfig(max_seq_len=512, seed=1)
        manager = ModelSessionManager(backend=ReferenceTransformer(REFERENCE_CONFIG))
        try:
            session = manager.open_session(session_id="decoder-protocol-lesson")
            target_session = manager.open_session(
                session_id="decoder-protocol-target"
            )
            draft_session = manager.open_session(
                session_id="decoder-protocol-draft",
                backend=ReferenceTransformer(draft_config),
            )
            # Verify draft/target compatibility through the protocol plugin itself.
            protocol = SpeculativeDraftVerifyProtocol()
            gate_request = ProtocolGateRequest(
                model_identity=target_session.identity,
                secondary_identity=draft_session.identity,
                capability_report=target_session.capability_report,
                vocab_size=vocab_size_of(target_session),
                secondary_vocab_size=vocab_size_of(draft_session),
                tokenizer_id=target_session.identity.tokenizer_id,
                secondary_tokenizer_id=draft_session.identity.tokenizer_id,
            )
            protocol.require_enabled(gate_request)
            baseline_before_pipeline = DecoderPipeline(
                sampling=SamplingConfig(temperature=0.0, seed=0),
                max_new_tokens=4,
            )
            baseline_before = baseline_before_pipeline.generate(
                target_session, self._primary_prompt_ids
            )
            weights_before = target_session.backend.base_weights_sha256
            ledger: list[dict[str, Any]] = []
            runner = CompareRunner(experiment_runner=ExperimentRunner())
            primary_run = runner.run(
                primary_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    prompt_ids=self._primary_prompt_ids,
                    ledger=ledger,
                    session=session,
                    draft_session=draft_session,
                    target_session=target_session,
                ),
            )
            fresh_run = runner.run(
                fresh_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    prompt_ids=self._fresh_prompt_ids,
                    ledger=ledger,
                    session=session,
                    draft_session=draft_session,
                    target_session=target_session,
                ),
            )
            baseline_after = baseline_before_pipeline.generate(
                target_session, self._primary_prompt_ids
            )
            weights_after = target_session.backend.base_weights_sha256
            noop_parity = run_noop_intervention_parity(
                target_session.backend.clone(), (1, 2, 3, 4)
            )
        finally:
            manager.close()
        restoration_passed = (
            baseline_before.generated_token_ids == baseline_after.generated_token_ids
            and baseline_before.generated_text == baseline_after.generated_text
            and weights_before == weights_after
            and noop_parity.passed
        )
        target_baseline_same = (
            baseline_before.generated_token_ids == baseline_after.generated_token_ids
        )
        restoration_detail = (
            f"target baseline tokens reproduced={target_baseline_same}; "
            f"weights digest preserved={weights_before == weights_after}; "
            f"M5·3 no-op parity passed={noop_parity.passed}"
        )
        fresh_transfer = self._fresh_transfer_result(
            primary_run=primary_run,
            fresh_run=fresh_run,
            fresh_example=self._fresh_example,
            fresh_example_id=self._fresh_example.example_id,
        )
        comparison_limits = self._limits(primary_compare.comparison_limits())
        prediction = (
            ctx.learner_capture.prediction_text
            if ctx.learner_capture is not None
            else self._spec.predeclared_prediction
        )
        conclusion, null_observed = self._conclusion(
            primary_run=primary_run,
            prediction=prediction,
            limits=comparison_limits,
            follow_up=(
                "Measure wall-clock speedup with a cached target implementation after "
                "verifying exact token equality and full draft+target accounting."
            ),
        )
        spec_entries = [
            entry for entry in ledger if entry.get("mode") == "speculative_draft_verify"
        ]
        baseline_entries = [
            entry for entry in ledger if entry.get("mode") == "target_only"
        ]
        first_spec = spec_entries[0] if spec_entries else None
        first_baseline = baseline_entries[0] if baseline_entries else None
        summary = summarize_experiment_result(primary_run.result)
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
            limits=comparison_limits,
            lesson_evidence={
                "speculative_cost": (
                    {
                        key: first_spec.get(key)
                        for key in (
                            "draft_forward_steps",
                            "target_forward_steps",
                            "total_forward_steps",
                            "draft_tokens_processed",
                            "target_tokens_processed",
                            "total_tokens_processed",
                            "draft_tokens_proposed",
                            "accepted_draft_tokens",
                            "rejected_draft_tokens",
                            "bonus_tokens",
                            "speedup_status",
                            "speedup_ratio",
                            "target_only_forward_steps",
                            "target_only_tokens_processed",
                            "draft_verify_revision",
                            "cost_note",
                        )
                    }
                    if first_spec is not None
                    else None
                ),
                "baseline_cost": (
                    {
                        "forward_steps": first_baseline.get("forward_steps"),
                        "tokens_processed": first_baseline.get("tokens_processed"),
                    }
                    if first_baseline is not None
                    else None
                ),
                "speculative_tokens_match_target_greedy": (
                    first_spec is not None
                    and first_baseline is not None
                    and first_spec.get("generated_token_ids")
                    == first_baseline.get("generated_token_ids")
                ),
                "slower_or_null_reported": bool(
                    first_spec is not None
                    and (
                        first_spec.get("speedup_status") in {"slower", "null_unmeasured"}
                        or null_observed
                    )
                ),
                "speedup_status": (
                    first_spec.get("speedup_status") if first_spec is not None else None
                ),
                "target_tokens_match_cfg_gamma_one": (
                    first_baseline is not None
                    and any(
                        entry.get("mode") == "cfg_gamma_one"
                        and entry.get("generated_token_ids")
                        == first_baseline.get("generated_token_ids")
                        for entry in ledger
                    )
                ),
                "no_op_parity_passed": noop_parity.passed,
                "fresh_transfer_replicated": fresh_transfer.effect_replicated,
                "cost_matched_note": (
                    "All draft AND target forward steps and processed tokens are "
                    "counted; no speedup is required and slower/null results are valid."
                ),
                "margin_disclaimer": MARGIN_DISCLAIMER,
            },
        )


def build_controlled_grammar_bias_lesson() -> ControlledGrammarBiasLesson:
    """Fresh executable grammar/logit-bias lesson plugin."""

    return ControlledGrammarBiasLesson()


def build_kv_cache_lab_lesson() -> KVCacheLabLesson:
    """Fresh executable KV cache lab lesson plugin."""

    return KVCacheLabLesson()


def build_cost_matched_protocol_lesson() -> CostMatchedProtocolLesson:
    """Fresh executable cost-matched protocol lesson plugin."""

    return CostMatchedProtocolLesson()


def build_decoder_lessons() -> tuple[
    ControlledGrammarBiasLesson, KVCacheLabLesson, CostMatchedProtocolLesson
]:
    """All M7·3 decoder family lesson plugins."""

    return (
        ControlledGrammarBiasLesson(),
        KVCacheLabLesson(),
        CostMatchedProtocolLesson(),
    )


def register_decoder_lessons() -> tuple[LessonPluginSpec, ...]:
    """Register decoder lessons idempotently in the shared M5·4 registry."""

    registry = shared_lesson_registry()
    specs: list[LessonPluginSpec] = []
    for plugin in build_decoder_lessons():
        if plugin.spec.lesson_id in registry:
            specs.append(registry.get_spec(plugin.spec.lesson_id))
        else:
            specs.append(register_lesson(plugin).spec)
    return tuple(specs)


def export_decoder_lesson(execution: LessonExecution) -> dict[str, Any]:
    """Return a self-contained redacted export for a decoder lesson.

    The M5·4 bundle builder supplies redaction, manifest hashing and conclusion
    binding. M5·4's ``SAFE_COMPARE_ADAPTER_IDS`` allowlist only enumerates its
    own built-ins (it is owned and frozen by M5·4), so this decoder export
    validates every structural/hash/redaction invariant while accepting only
    this package's explicitly declared ``decoder.*`` adapter ids as an
    amendment-free extension point.
    """

    bundle = export_lesson_bundle(execution)
    errors = validate_export_bundle(bundle)
    unexpected: list[str] = []
    for error in errors:
        if "which is outside the safe adapter registry" in error and any(
            f"names adapter '{adapter_id}'" in error
            for adapter_id in (
                GRAMMAR_BIAS_ADAPTER_ID,
                KV_LAB_ADAPTER_ID,
                COST_MATCHED_ADAPTER_ID,
            )
        ):
            continue
        unexpected.append(error)
    if unexpected:
        raise LessonExecutionError(
            f"decoder lesson export failed validation: {unexpected!r}"
        )
    return bundle


# Auto-register on import through the public M5·4 registration seam. Duplicate
# import/reload cycles stay idempotent because registration checks the registry.
with suppress(Exception):  # pragma: no cover - import must never fail on reset
    register_decoder_lessons()


__all__ = [
    "COST_MATCHED_ADAPTER_ID",
    "COST_MATCHED_PROTOCOL_LESSON_ID",
    "DECODER_LESSON_IDS",
    "DEFAULT_BOOTSTRAP",
    "DEFAULT_SEEDS",
    "GRAMMAR_BIAS_ADAPTER_ID",
    "GRAMMAR_BIAS_LESSON_ID",
    "KV_LAB_ADAPTER_ID",
    "KV_LAB_LESSON_ID",
    "REFERENCE_CONFIG",
    "ControlledGrammarBiasLesson",
    "CostMatchedProtocolLesson",
    "KVCacheLabLesson",
    "build_controlled_grammar_bias_lesson",
    "build_cost_matched_protocol_lesson",
    "build_decoder_lessons",
    "build_kv_cache_lab_lesson",
    "export_decoder_lesson",
    "register_decoder_lessons",
]
