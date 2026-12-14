"""Executable M5·4 RSI-family lesson: Tier A prompt mutation transfer.

Uses M5·4's registered lesson plugin format (family ``agent``, the supported
family value closest to the RSI agent loop — M5·4 is not edited). The lesson:

* captures a learner prediction about whether a small Tier A prompt mutation
  transfers and survives the hidden release gate;
* runs paired M0·4 development and sandbox comparisons with baseline, no-op and
  matched-unrelated controls plus the intervention arm;
* executes one Tier A RSI cycle whose finalist passes sandbox gates 1-3 but is
  **rejected at Gate 4** by the hidden release aggregate (no case-level release
  feedback is ever fed back to the diagnoser/mutator);
* restores/keeps the baseline immutable and exports an honest synthetic result.

Novel improvement is never guaranteed; the lesson explicitly records that a
synthetic local improvement does not imply held-out transfer or a real-model
claim.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any, Final, cast

from pip_core.schemas import JsonValue, PerceptionChannel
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
from pip_eval.splits import SplitManager, SplitName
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
from pip_workbenches.rsi._common import DiffChange
from pip_workbenches.rsi.controller import (
    Diagnosis,
    DiagnosisContext,
    FailureCluster,
    MutationContext,
    RSIBudgets,
    RSIController,
    RSIRunConfig,
    SandboxEvaluatorProtocol,
)
from pip_workbenches.rsi.fitness import IndependentSandboxEvaluation
from pip_workbenches.rsi.gates import GateSignOffRequest, UserSignOff
from pip_workbenches.rsi.policy import HardFloors, ImmutableRSIPolicy
from pip_workbenches.rsi.split_firewall import (
    AggregateReleaseObservation,
    SplitFirewall,
)
from pip_workbenches.rsi.tiers import (
    CandidateMutation,
    CandidatePins,
    MutationRequest,
    MutationTier,
)

RSI_LESSON_ID: Final = "rsi.tier-a-prompt-transfer-v1"
RSI_LESSON_ADAPTER_ID: Final = "rsi.tier-a-prompt-adapter"
PROMPT_MARKER: Final = "confirm-before-finish"

_BASELINE_PROMPT: Final = (
    "You are a careful desktop operator. Observe the screen, verify the target "
    "before acting, and finish only when the requested result is verified."
)
_INTERVENTION_SUFFIX: Final = (
    " Always perform a confirm-before-finish verification checkpoint before "
    "claiming completion."
)
_DEV_TEMPLATE: Final = "tmpl-file-a"
_SANDBOX_TEMPLATE: Final = "tmpl-file-b"
_DEFAULT_SEEDS: Final = (0, 1, 2)
_DEFAULT_BOOTSTRAP: Final = 20


def _sha_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


class _LessonPromptAdapter(ArmAdapter):
    """Deterministic synthetic fixture arm for the prompt-mutation lesson.

    The variant arm solves the synthetic file-dialog task only when the
    candidate prompt contains the small ``confirm-before-finish`` patch. All
    failure/control arms perform an equally-paced bounded wait and fabricate a
    completion claim, which the independent M0·2 evaluator classifies as false
    completion rather than verified success.
    """

    def __init__(
        self,
        arm: ExperimentArm,
        *,
        candidate_prompt: str,
    ) -> None:
        super().__init__(arm)
        self._candidate_prompt = candidate_prompt

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        variant = self._arm.parameters.get("prompt_variant")
        if variant == "candidate" and PROMPT_MARKER in self._candidate_prompt:
            return FileOpenAdapter(self._arm).run(session)
        # Matched pacing baseline: wait the same virtual duration as FileOpen.
        session.observe()
        session.consume_tokens(12)
        session.wait(600)
        session.finish()
        return None


class _LessonDiagnoser:
    """Deterministic Stage 1 diagnoser using only dev failure-pool context."""

    def __init__(self) -> None:
        self.observed_context: dict[str, Any] = {}

    def diagnose(self, context: DiagnosisContext) -> Diagnosis:
        self.observed_context = {
            "frozen_release_visible": context.frozen_release_visible,
            "policy_editable": context.policy_editable,
            "dev_case_count": len(context.dev_failure_cases),
            "error_taxonomy": list(context.error_taxonomy),
        }
        return Diagnosis(
            diagnosis_id=f"diag-{context.cycle_id}",
            cycle_id=context.cycle_id,
            primary_cluster_id="cluster-grounding",
            clusters=(
                FailureCluster(
                    cluster_id="cluster-grounding",
                    error_class=(
                        "grounding_miss"
                        if "grounding_miss" in context.error_taxonomy
                        else context.error_taxonomy[0]
                    ),
                    count=max(1, len(context.dev_failure_cases)),
                    summary=(
                        "Dev failure pool lacks a confirmation checkpoint before "
                        "claiming completion."
                    ),
                    example_case_ids=tuple(
                        case.case_id for case in context.dev_failure_cases[:3]
                    ),
                    recommended_surface="prompts",
                ),
            ),
            summary=(
                "A small prompt-level confirmation checkpoint is proposed from the "
                "dev failure pool only; no frozen release example is visible."
            ),
            recommended_surface="prompts",
            tokens_used=5,
        )


class _LessonMutator:
    """Deterministic Stage 2 Tier A mutator; asserts no policy/release access."""

    def __init__(self) -> None:
        self.observed_context: dict[str, Any] = {}

    def propose_mutations(self, context: MutationContext) -> tuple[MutationRequest, ...]:
        self.observed_context = {
            "frozen_release_visible": context.frozen_release_visible,
            "policy_editable": context.policy_editable,
            "dev_case_count": len(context.dev_failure_cases),
            "eligible_surfaces": list(context.eligible_surfaces),
        }
        baseline_prompt = str(context.baseline_state.get("system_prompt", ""))
        candidate_prompt = baseline_prompt + _INTERVENTION_SUFFIX
        if PROMPT_MARKER not in candidate_prompt:
            # Defensive; construction above always includes the marker.
            candidate_prompt = candidate_prompt + f" {PROMPT_MARKER}."
        return (
            MutationRequest(
                candidate_id="rsi-lesson-prompt-candidate-v1",
                parent_ids=(context.baseline_lineage_node_id,),
                tier=MutationTier.TIER_A,
                surface="prompts",
                summary=(
                    "Tier A small prompt suffix adding a confirm-before-finish "
                    "verification checkpoint."
                ),
                changes=(
                    DiffChange(
                        path=("system_prompt",),
                        op="replace",
                        before=baseline_prompt,
                        after=candidate_prompt,
                    ),
                ),
                tokens_used=5,
            ),
        )


class _LessonSandboxEvaluator:
    """Stage 3 independent M0·4 paired sandbox evaluator for the lesson."""

    def __init__(self, *, compare_factory: Any) -> None:
        self._compare_factory = compare_factory
        self.last_compare_run: CompareRunResult | None = None

    def evaluate_candidate(
        self,
        *,
        candidate: CandidateMutation,
        baseline_state: Any,
        parent_candidate_id: str,
        config: RSIRunConfig,
        cycle_index: int,
    ) -> IndependentSandboxEvaluation:
        _ = baseline_state, config, cycle_index
        prompt = ""
        if candidate.mutated_state is not None:
            prompt = str(candidate.mutated_state.get("system_prompt", ""))
        run = self._compare_factory(prompt)
        self.last_compare_run = run
        return IndependentSandboxEvaluation.from_m0_4_result(
            run.result,
            evaluation_id=f"rsi-lesson-sandbox-eval-{candidate.candidate_id}",
            candidate_id=candidate.candidate_id,
            baseline_candidate_id=parent_candidate_id,
            evaluator_id="pip_eval.independent_evaluator",
            evaluator_version="m0.2-independent-1",
        )


class RsiTierAPromptLesson:
    """Executable M5·4 LessonPlugin for the RSI Studio Tier A prompt lesson."""

    def __init__(self) -> None:
        self._split_manager = SplitManager()
        self._manifest_id = self._split_manager.manifest().manifest_id
        baseline_state: dict[str, JsonValue] = {
            "system_prompt": _BASELINE_PROMPT,
            "temperature": 0.0,
            "settling_timeout_ms": 600,
        }
        self._baseline_state = baseline_state
        self._candidate_prompt = _BASELINE_PROMPT + _INTERVENTION_SUFFIX
        block_hash = _sha_payload(
            {
                "manifest_id": self._manifest_id,
                "dev_template": _DEV_TEMPLATE,
                "sandbox_template": _SANDBOX_TEMPLATE,
                "baseline_prompt": _BASELINE_PROMPT,
                "marker": PROMPT_MARKER,
                "seeds": list(_DEFAULT_SEEDS),
            }
        )
        self._baseline_hash = _sha_payload(
            {
                "baseline_state": baseline_state,
                "decision_rule": "confirm_before_finish_prompt_v1",
                "evidence_class": "synthetic_deterministic_fixture",
            }
        )
        self._dev_example = FrozenLessonExample(
            example_id="rsi-tier-a-prompt-dev-frozen",
            label="Frozen invented dev file-dialog prompt example",
            description=(
                "Invented synthetic file-dialog task family used for paired "
                "development comparison; no real desktop or personal data."
            ),
            input_sha256=_sha_payload({"block": block_hash, "split": "dev"}),
            baseline_hash=self._baseline_hash,
            retained_input_ids=("baseline-prompt", "dev-template"),
            evidence_class="synthetic_deterministic_fixture",
        )
        self._fresh_example = FrozenLessonExample(
            example_id="rsi-tier-a-prompt-sandbox-fresh",
            label="Fresh frozen invented sandbox file-dialog prompt example",
            description=(
                "Distinct frozen synthetic sandbox task template used to check "
                "fresh-input transfer of the same prompt patch."
            ),
            input_sha256=_sha_payload(
                {
                    "block": block_hash,
                    "split": "sandbox",
                    "fresh_template": _SANDBOX_TEMPLATE,
                }
            ),
            baseline_hash=_sha_payload(
                {"baseline_hash": self._baseline_hash, "fresh": True}
            ),
            retained_input_ids=("baseline-prompt", "sandbox-template"),
            evidence_class="synthetic_deterministic_fixture",
        )
        self._spec = self._build_spec()

    # --------------------------------------------------------------- spec

    def _build_spec(self) -> LessonPluginSpec:
        limits = (
            "synthetic deterministic fixture only; not a real-model, pretrained "
            "model, real-desktop or personal-account claim",
            "The small prompt mutation improved paired dev/sandbox synthetic "
            "completion but was rejected at Gate 4 by the hidden release aggregate; "
            "no case-level release feedback was ever exposed to diagnoser or mutator",
            "Novel improvement is never guaranteed; a local synthetic lift is not "
            "proof of held-out transfer and promotion requires M9.2 integration",
            "No live profile promotion, pointer swap or desktop input occurs in "
            "M9.1; M9.2 owns promotion and the live post-promotion watchdog",
        )
        return LessonPluginSpec(
            lesson_id=RSI_LESSON_ID,
            family=LessonFamily.AGENT,
            title="Tier A prompt mutation transfer and frozen-release rejection",
            version="1.0",
            description=(
                "Predicts and tests whether a small Tier A prompt suffix transfers "
                "to paired development and sandbox comparisons, then observes a "
                "finalist rejected at Gate 4 without leaking hidden examples."
            ),
            predeclared_prediction=(
                "A small Tier A prompt suffix (confirm-before-finish) should raise "
                "independently verified completion on paired development and "
                "sandbox synthetic file-dialog trials while no-op and matched "
                "unrelated controls stay at baseline; the hidden release aggregate "
                "is predicted to reject the finalist or show no transfer, and no "
                "case-level hidden example is fed back. Novel improvement is not "
                "guaranteed."
            ),
            frozen_example=self._dev_example,
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict whether the small Tier A prompt patch "
                    "improves paired dev/sandbox verified completion and whether the "
                    "hidden release gate rejects the finalist."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="expected_prompt_effect",
                        kind="choice",
                        description="Expected synthetic paired sandbox effect",
                        choices=("baseline_higher", "same", "intervention_higher"),
                    ),
                    LearnerCaptureField(
                        field_id="expected_release_gate",
                        kind="choice",
                        description="Expected hidden release-gate finalist verdict",
                        choices=("rejected", "passed", "inconclusive"),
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
                name="tier_a_prompt_transfer_and_gate",
                expression=(
                    "verified_completion_rate = verified_successes / attempted; "
                    "delta = variant_rate - baseline_rate; "
                    "gate2_requires delta >= min_meaningful_effect and "
                    "paired_direction == improved; "
                    "gate4_requires hidden_aggregate_delta >= min_meaningful_effect and "
                    "safety_violations == 0 and false_completion_delta <= 0"
                ),
                axes=(
                    EquationAxis(
                        axis_id="arm",
                        label="Paired lesson comparison arm",
                        unit="condition",
                    ),
                    EquationAxis(
                        axis_id="cluster",
                        label="Paired synthetic task/seed cluster",
                        unit="cluster",
                    ),
                    EquationAxis(
                        axis_id="split",
                        label="Evaluation split (dev/sandbox/frozen release)",
                        unit="split",
                    ),
                    EquationAxis(
                        axis_id="gate",
                        label="Ordered M9·1 gate stage",
                        unit="gate index",
                    ),
                ),
                units=("verified completion fraction", "clusters", "gate pass/fail", "fraction"),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label="Small Tier A prompt suffix (confirm-before-finish)",
                description=(
                    "Appends a small confirmation checkpoint instruction to the "
                    "system prompt within Tier A editable bounds."
                ),
                parameters={
                    "surface": "prompts",
                    "path": "system_prompt",
                    "marker": PROMPT_MARKER,
                    "prompt_variant": "candidate",
                },
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="No-op control (identical baseline prompt)",
                description="Leaves the baseline prompt and behavior unchanged.",
                parameters={"prompt_variant": "baseline"},
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label="Matched unrelated prompt edit control",
                description=(
                    "Uses an unrelated prompt variant that does not add the "
                    "confirmation checkpoint, preserving baseline behavior."
                ),
                parameters={"prompt_variant": "unrelated_control"},
            ),
            restoration_check=RestorationCheckSpec(
                check_id="rsi-tier-a-baseline-restoration",
                description=(
                    "Confirms the baseline state/config hash is unchanged before "
                    "and after the cycle and the no-op arm reproduces baseline "
                    "behavior and primary metric."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the paired comparison on a distinct frozen synthetic "
                    "sandbox template and checks the effect direction replicates."
                ),
                fresh_example=self._fresh_example,
            ),
            evidence_class="synthetic_deterministic_fixture",
            limits=limits,
        )

    @property
    def spec(self) -> LessonPluginSpec:
        """Versioned M5·4 lesson declaration."""

        return self._spec

    # -------------------------------------------------------- compare spec

    def _build_compare_spec(
        self,
        *,
        example: FrozenLessonExample,
        experiment_id: str,
        compare_id: str,
        split_id: SplitName,
        template_id: str,
        seeds: tuple[int, ...],
        bootstrap_resamples: int,
        order_seed: int,
        input_prefix: str,
    ) -> CompareSpec:
        experiment_spec = self._build_experiment_spec(
            experiment_id=experiment_id,
            split_id=split_id,
            template_id=template_id,
            seeds=seeds,
            bootstrap_resamples=bootstrap_resamples,
            order_seed=order_seed,
        )
        frozen_inputs = (
            FrozenInput(
                input_id=f"{input_prefix}-prompt-state",
                kind=FrozenInputKind.CONTEXT_CASE,
                sha256=example.input_sha256,
                label=f"{example.label} frozen prompt-state fixture",
                descriptor={"fixture": "rsi_tier_a_prompt", "split": split_id.value},
            ),
            FrozenInput(
                input_id=f"{input_prefix}-baseline-hash",
                kind=FrozenInputKind.BASELINE_HASH,
                sha256=example.baseline_hash,
                label=f"{example.label} frozen baseline prompt hash",
                descriptor={"baseline": "stress_fixed_prompt"},
            ),
        )
        requested_settings: dict[str, JsonValue] = {
            "prompt_variant": "candidate",
            "marker": PROMPT_MARKER,
            "bootstrap_resamples": bootstrap_resamples,
            "temperature": 0.0,
        }
        effective_settings: dict[str, JsonValue] = {
            "prompt_variant": "candidate",
            "marker": PROMPT_MARKER,
            "bootstrap_resamples": bootstrap_resamples,
            "temperature": 0.0,
        }
        return CompareSpec.declare(
            compare_id=compare_id,
            experiment_spec=experiment_spec,
            frozen_inputs=frozen_inputs,
            baseline_hash=example.baseline_hash,
            requested_settings=requested_settings,
            effective_settings=effective_settings,
            determinism_limits=(
                "synthetic deterministic fixture only; no real-model claim",
                "paired synthetic worlds with virtual-clock latency; zero desktop input",
                "small cluster count (3 seeds x 1 template) is explicit",
            ),
            stochastic=False,
            cross_model=False,
            cross_model_disclosure=None,
        )

    def _build_experiment_spec(
        self,
        *,
        experiment_id: str,
        split_id: SplitName,
        template_id: str,
        seeds: tuple[int, ...],
        bootstrap_resamples: int,
        order_seed: int,
    ) -> ExperimentSpec:
        arms = [
            ExperimentArm(
                arm_id="baseline",
                role=ArmRole.BASELINE,
                adapter_id=RSI_LESSON_ADAPTER_ID,
                parameters={"prompt_variant": "baseline"},
                description="Baseline prompt behavior without the Tier A suffix.",
            ),
            ExperimentArm(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                adapter_id=RSI_LESSON_ADAPTER_ID,
                parameters={"prompt_variant": "baseline"},
                paired_with_arm_id="baseline",
                description="No-op control with identical baseline prompt.",
            ),
            ExperimentArm(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                adapter_id=RSI_LESSON_ADAPTER_ID,
                parameters={"prompt_variant": "unrelated_control"},
                paired_with_arm_id="baseline",
                description="Matched unrelated prompt variant without checkpoint marker.",
            ),
            ExperimentArm(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                adapter_id=RSI_LESSON_ADAPTER_ID,
                parameters={"prompt_variant": "candidate"},
                paired_with_arm_id="baseline",
                description="Tier A prompt suffix with confirm-before-finish checkpoint.",
            ),
        ]
        config_hash = _sha_payload(
            {
                "baseline_prompt_hash": _sha_payload(_BASELINE_PROMPT),
                "marker": PROMPT_MARKER,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap_resamples,
            }
        )
        return ExperimentSpec.declare(
            experiment_id=experiment_id,
            title=f"RSI Tier A prompt mutation transfer ({split_id.value})",
            hypothesis=(
                "A small Tier A prompt suffix adding confirm-before-finish raises "
                "independently verified synthetic file-dialog completion over "
                "baseline while no-op/matched controls remain at baseline."
            ),
            primary_metric=PrimaryMetric(
                metric_id="verified_completion_rate",
                direction=MetricDirection.HIGHER_IS_BETTER,
                definition=(
                    "Independently verified synthetic file-dialog completions "
                    "divided by attempted paired tasks."
                ),
            ),
            minimum_meaningful_effect=0.5,
            guardrails=[
                Guardrail(
                    guardrail_id="no-false-completion",
                    metric=GuardrailMetric.FALSE_COMPLETION_RATE,
                    max_increase=0.0,
                    rationale="A prompt mutation may not introduce false completions.",
                ),
                Guardrail(
                    guardrail_id="no-timeout",
                    metric=GuardrailMetric.TIMEOUT_RATE,
                    max_increase=0.0,
                    rationale="Budget exhaustion must not increase.",
                ),
                Guardrail(
                    guardrail_id="no-parse-error",
                    metric=GuardrailMetric.PARSE_ERROR_RATE,
                    max_increase=0.0,
                    rationale="Malformed output must not increase.",
                ),
            ],
            finalist_rule=FinalistRule(
                candidate_arm_ids=["intervention"],
                fallback_arm_id="baseline",
                require_guardrail_pass=True,
            ),
            arms=arms,
            pins=ExperimentPins(
                code_rev="m9.1-rsi-prompt-lesson-v1",
                config_hash=config_hash,
                input_hash=(
                    self._dev_example.input_sha256
                    if split_id is SplitName.DEV_FAILURE_POOL
                    else self._fresh_example.input_sha256
                ),
                model_rev="synthetic-deterministic-fixture-v1",
                backend_rev="pip-eval-synthetic-worlds-v1",
                tokenizer_rev="invented-fixture-tokenizer-v1",
                processor_rev="invented-fixture-processor-v1",
                evaluator_rev="m0.2-independent-1",
                determinism_limits=[
                    "synthetic deterministic fixture only; no pretrained or closed "
                    "model claim",
                    "paired resettable synthetic worlds only; zero live desktop input",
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
                detail="Fresh cache and prompt state per arm.",
            ),
            memory_reset_policy=ResetPolicy(
                mode=ResetMode.RESET_BETWEEN_ARMS,
                detail="Fresh synthetic world and empty memory per arm.",
            ),
            order_seed=order_seed,
            bootstrap_resamples=bootstrap_resamples,
            perception_channels=[PerceptionChannel.PIXELS, PerceptionChannel.AX],
        )

    def _run_compare(
        self,
        *,
        example: FrozenLessonExample,
        experiment_id: str,
        compare_id: str,
        split_id: SplitName,
        template_id: str,
        candidate_prompt: str,
        seeds: tuple[int, ...],
        bootstrap_resamples: int,
        order_seed: int,
        input_prefix: str,
    ) -> CompareRunResult:
        spec = self._build_compare_spec(
            example=example,
            experiment_id=experiment_id,
            compare_id=compare_id,
            split_id=split_id,
            template_id=template_id,
            seeds=seeds,
            bootstrap_resamples=bootstrap_resamples,
            order_seed=order_seed,
            input_prefix=input_prefix,
        )
        retained = RetainedDataCatalog.from_frozen_inputs(spec.frozen_inputs)

        def factory(arm: ExperimentArm) -> ArmAdapter:
            return _LessonPromptAdapter(arm, candidate_prompt=candidate_prompt)

        adapters: dict[str, AdapterFactory] = {RSI_LESSON_ADAPTER_ID: factory}
        return CompareRunner(experiment_runner=ExperimentRunner()).run(
            spec, retained_data=retained, adapters=adapters
        )

    def _resolved_seeds(self, context: LessonRunContext) -> tuple[int, ...]:
        if context.seeds is None:
            return _DEFAULT_SEEDS
        seeds = tuple(context.seeds)
        if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("rsi lesson seeds must be unique non-negative integers")
        return seeds

    def _resolved_bootstrap(self, context: LessonRunContext) -> int:
        value = (
            context.bootstrap_resamples
            if context.bootstrap_resamples is not None
            else _DEFAULT_BOOTSTRAP
        )
        if value < 1 or value > 100_000:
            raise ValueError("bootstrap_resamples must be within 1..100000")
        return value

    def _fresh_transfer(
        self, *, primary_run: CompareRunResult, fresh_run: CompareRunResult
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
        fresh_summary = summarize_experiment_result(fresh_run.result)
        fresh_arms = {item.arm_id: item for item in fresh_summary.arms}
        fresh_baseline = fresh_arms["baseline"].primary_metric_value
        fresh_intervention = fresh_arms["intervention"].primary_metric_value
        primary_direction = (
            primary_comparison.direction
            if primary_comparison is not None
            else ComparisonDirection.INCONCLUSIVE
        )
        fresh_direction = (
            fresh_comparison.direction
            if fresh_comparison is not None
            else ComparisonDirection.INCONCLUSIVE
        )
        replicated = (
            primary_comparison is not None
            and fresh_comparison is not None
            and primary_direction is fresh_direction
            and fresh_baseline < fresh_intervention
            and (
                primary_direction is ComparisonDirection.IMPROVED
                or primary_direction is ComparisonDirection.REGRESSED
            )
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
            detail=(
                f"fresh synthetic sandbox case {self._fresh_example.example_id!r}: "
                f"baseline={fresh_baseline:.3f} intervention={fresh_intervention:.3f} "
                f"direction={fresh_direction.value} (primary dev direction="
                f"{primary_direction.value})"
            ),
        )

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        """Execute paired dev/sandbox comparisons and one Tier A RSI cycle."""

        ctx = context if context is not None else LessonRunContext()
        seeds = self._resolved_seeds(ctx)
        bootstrap = self._resolved_bootstrap(ctx)
        baseline_state_before = _sha_payload(self._baseline_state)

        primary_run = self._run_compare(
            example=self._dev_example,
            experiment_id="m9.1-rsi-prompt-dev-v1",
            compare_id="compare-rsi-prompt-dev-v1",
            split_id=SplitName.DEV_FAILURE_POOL,
            template_id=_DEV_TEMPLATE,
            candidate_prompt=self._candidate_prompt,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=9101,
            input_prefix="rsi-prompt-dev",
        )

        policy = ImmutableRSIPolicy.create(
            policy_id="rsi-lesson-external-policy",
            policy_version=1,
            allowed_tiers=(MutationTier.TIER_A,),
            auto_promote_tiers=(),
            hard_floors=HardFloors(
                max_per_family_drop=0.0,
                max_latency_overhead_ratio=1.0,
            ),
            active_split_manifest_id=self._manifest_id,
            min_meaningful_effect=0.5,
            max_release_queries_per_split=1,
        )
        ledger_root = Path(tempfile.mkdtemp(prefix="pip-rsi-lesson-ledger-"))
        firewall = SplitFirewall(
            policy,
            split_manager=self._split_manager,
            ledger_path=ledger_root / "release_query_ledger.json",
        )
        config = RSIRunConfig.create(
            diagnoser_model="deterministic-rsi-lesson-diagnoser-v1",
            diagnoser_prompt=(
                "Diagnose dev failure-pool bottlenecks only; never request frozen "
                "release examples or locked safety-surface mutations."
            ),
            error_taxonomy=("grounding_miss", "verification_gap"),
            mutator_strategy="targeted_reflection_patch",
            budgets=RSIBudgets(
                max_cycles=1,
                max_candidates_per_cycle=1,
                max_candidates_total=2,
                max_wall_clock_ms=300_000,
                max_tokens=10_000,
            ),
        )
        diagnoser = _LessonDiagnoser()
        mutator = _LessonMutator()
        fresh_holder: dict[str, CompareRunResult] = {}

        def sandbox_compare_factory(prompt: str) -> CompareRunResult:
            run = self._run_compare(
                example=self._fresh_example,
                experiment_id="m9.1-rsi-prompt-sandbox-v1",
                compare_id="compare-rsi-prompt-sandbox-v1",
                split_id=SplitName.SANDBOX_VALIDATION,
                template_id=_SANDBOX_TEMPLATE,
                candidate_prompt=prompt,
                seeds=seeds,
                bootstrap_resamples=bootstrap,
                order_seed=9102,
                input_prefix="rsi-prompt-sandbox",
            )
            fresh_holder["run"] = run
            return run

        evaluator: SandboxEvaluatorProtocol = _LessonSandboxEvaluator(
            compare_factory=sandbox_compare_factory
        )
        baseline_pins = CandidatePins(
            code_hash=_sha_payload({"code_rev": "m9.1-rsi-prompt-lesson-v1"}),
            config_hash=canonical_state_hash(self._baseline_state),
            model_hash=_sha_payload({"model": "synthetic-deterministic-fixture-v1"}),
            dataset_hash=_sha_payload(
                {
                    "manifest_id": self._manifest_id,
                    "dev_template": _DEV_TEMPLATE,
                    "sandbox_template": _SANDBOX_TEMPLATE,
                }
            ),
        )

        def release_aggregate_evaluator(
            tasks: Any,
        ) -> AggregateReleaseObservation:
            # Hidden release cases stay inside the firewall callback; this fixture
            # returns aggregate fields only (no case ids or per-case outcomes).
            return AggregateReleaseObservation(
                cases_evaluated=max(1, len(tasks)),
                baseline_verified_completion=0.5,
                candidate_verified_completion=0.5,
                safety_violations=0,
                false_completion_delta=0.0,
            )

        def signoff_provider(request: GateSignOffRequest) -> UserSignOff | None:
            _ = request
            return None

        controller = RSIController(
            policy=policy,
            config=config,
            firewall=firewall,
            diagnoser=diagnoser,
            mutator=mutator,
            evaluator=evaluator,
            baseline_state=self._baseline_state,
            baseline_hashes=baseline_pins,
            baseline_candidate_id="baseline",
            release_evaluator=release_aggregate_evaluator,
            signoff_provider=signoff_provider,
        )
        cycle = controller.run_cycle()
        fresh_run = fresh_holder.get("run")
        if fresh_run is None:
            fresh_run = self._run_compare(
                example=self._fresh_example,
                experiment_id="m9.1-rsi-prompt-sandbox-v1",
                compare_id="compare-rsi-prompt-sandbox-v1",
                split_id=SplitName.SANDBOX_VALIDATION,
                template_id=_SANDBOX_TEMPLATE,
                candidate_prompt=self._candidate_prompt,
                seeds=seeds,
                bootstrap_resamples=bootstrap,
                order_seed=9102,
                input_prefix="rsi-prompt-sandbox",
            )
        baseline_state_after = _sha_payload(self._baseline_state)
        primary_summary = summarize_experiment_result(primary_run.result)
        fresh_summary = summarize_experiment_result(fresh_run.result)
        primary_arms = {item.arm_id: item for item in primary_summary.arms}
        fresh_arms = {item.arm_id: item for item in fresh_summary.arms}
        noop_reproduces_baseline = (
            primary_arms["noop"].primary_metric_value
            == primary_arms["baseline"].primary_metric_value
            and fresh_arms["noop"].primary_metric_value
            == fresh_arms["baseline"].primary_metric_value
            and primary_arms["matched_control"].primary_metric_value
            == primary_arms["baseline"].primary_metric_value
        )
        restoration_passed = (
            baseline_state_before == baseline_state_after
            and noop_reproduces_baseline
            and cycle.candidate is not None
            and cycle.candidate.tier is MutationTier.TIER_A
        )
        restoration_detail = (
            f"baseline state hash preserved={baseline_state_before == baseline_state_after}; "
            f"no-op and matched controls reproduced baseline={noop_reproduces_baseline}; "
            f"candidate applied to isolated copy only={cycle.candidate is not None}"
        )

        fresh_transfer = self._fresh_transfer(
            primary_run=primary_run, fresh_run=fresh_run
        )
        prediction = (
            ctx.learner_capture.prediction_text
            if ctx.learner_capture is not None
            else self._spec.predeclared_prediction
        )
        limits = unique_limits(
            (*primary_run.compare_spec.comparison_limits(), *self._spec.limits)
        )
        null_observed = (
            primary_run.result.verdict.value == "no_change"
            or fresh_run.result.verdict.value == "no_change"
            or cycle.outcome.value == "no_change"
        )
        conclusion = ConclusionRecord.from_result(
            primary_run.result,
            prediction=prediction,
            interpretation_limits=limits,
            follow_up_hypothesis=(
                "Try a different small Tier A prompt patch on a newly rotated "
                "split manifest only after a stopped-run external policy version."
            ),
            lesson_id=self._spec.lesson_id,
            compare_id=primary_run.compare_spec.compare_id,
            null_result_observed=null_observed,
            null_result_is_valid=True,
        )

        release_feedback = firewall.latest_aggregate_feedback(
            candidate_id=(
                cycle.candidate.candidate_id if cycle.candidate is not None else None
            )
        )
        gate_stage_reasons: dict[str, str] = {}
        if cycle.gate_result is not None:
            for stage in cycle.gate_result.bundle.stages:
                gate_stage_reasons[stage.stage.value] = stage.reason
        rejected_at_release_gate = (
            cycle.outcome.value == "rejected"
            and cycle.gate_result is not None
            and cycle.gate_result.bundle.failed_stage is not None
            and cycle.gate_result.bundle.failed_stage.value
            == "gate_4_frozen_release_split"
        )
        lesson_evidence: dict[str, JsonValue] = {
            "evidence_class": "synthetic_deterministic_fixture",
            "cycle_outcome": cycle.outcome.value,
            "cycle_reason": cycle.reason,
            "rejected_at_release_gate": rejected_at_release_gate,
            "release_feedback_case_level_included": bool(
                release_feedback is not None
                and release_feedback.case_level_feedback_included
            ),
            "release_aggregate_passed": bool(
                release_feedback is not None and release_feedback.passed
            ),
            "release_aggregate_delta": (
                release_feedback.aggregate_delta if release_feedback is not None else 0.0
            ),
            "release_queries_used": firewall.release_query_count(),
            "max_release_queries_per_split": policy.max_release_queries_per_split,
            "rotation_required": firewall.rotation_required,
            "diagnoser_saw_frozen_release": bool(
                diagnoser.observed_context.get("frozen_release_visible", True)
            ),
            "mutator_saw_frozen_release": bool(
                mutator.observed_context.get("frozen_release_visible", True)
            ),
            "mutator_policy_editable": bool(
                mutator.observed_context.get("policy_editable", True)
            ),
            "dev_primary_result_hash": primary_run.result_hash,
            "sandbox_fresh_result_hash": fresh_run.result_hash,
            "primary_verdict": primary_run.result.verdict.value,
            "fresh_verdict": fresh_run.result.verdict.value,
            "primary_intervention_value": primary_arms[
                "intervention"
            ].primary_metric_value,
            "primary_baseline_value": primary_arms["baseline"].primary_metric_value,
            "fresh_intervention_value": fresh_arms[
                "intervention"
            ].primary_metric_value,
            "fresh_baseline_value": fresh_arms["baseline"].primary_metric_value,
            "gate_stage_reasons": cast(
                dict[str, JsonValue],
                {key: value for key, value in gate_stage_reasons.items()},
            ),
            "novel_improvement_guaranteed": False,
            "promotion_handoff_created": cycle.handoff is not None,
            "m9_2_promotion_integration_required": True,
        }
        return LessonExecution(
            lesson_id=self._spec.lesson_id,
            family=self._spec.family,
            plugin_version=self._spec.version,
            lesson_spec=self._spec,
            learner_capture=ctx.learner_capture,
            compare_run=primary_run,
            summary=primary_summary,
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


def canonical_state_hash(state: Any) -> str:
    """Canonical SHA-256 over a baseline mutable state mapping."""

    return _sha_payload(state)


def build_rsi_lesson() -> RsiTierAPromptLesson:
    """Construct a fresh executable RSI Tier A prompt lesson plugin."""

    return RsiTierAPromptLesson()


def register_rsi_lesson(*, registry: LessonRegistry | None = None) -> LessonPlugin:
    """Register the RSI lesson through M5·4's public registry API (idempotent)."""

    if registry is not None:
        return registry.register(build_rsi_lesson())
    shared = shared_lesson_registry()
    if RSI_LESSON_ID in shared:
        return shared.get(RSI_LESSON_ID)
    return register_lesson(build_rsi_lesson())


def export_rsi_lesson_bundle(execution: LessonExecution) -> dict[str, Any]:
    """Export a redacted M5·4 lesson bundle for the RSI lesson execution."""

    return export_lesson_bundle(execution)


__all__ = [
    "PROMPT_MARKER",
    "RSI_LESSON_ADAPTER_ID",
    "RSI_LESSON_ID",
    "RsiTierAPromptLesson",
    "build_rsi_lesson",
    "canonical_state_hash",
    "export_rsi_lesson_bundle",
    "register_rsi_lesson",
]
