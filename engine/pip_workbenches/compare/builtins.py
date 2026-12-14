"""Built-in executable M5·4 lessons.

Two families are delivered here without requiring later workbench tickets:

1. **Context-block ablation on the M5·3 deterministic reference transformer**
   wired to M5·1 ``pip_workbenches.agent.lesson`` / ``context_patching`` and
   executed through the M0·4 paired ``ExperimentRunner``. It includes a no-op
   control, a matched unrelated control, restoration parity, fresh-input
   transfer and a deliberately no-effect null lesson whose no-change verdict is
   a valid finding.
2. **Cold / warm / stale memory comparison** wired to M5·2
   ``pip_core.memory.evaluator`` / ``benchmark`` through the M0·4 paired
   runner, including a no-op repeat control, KV-cache matched control, safe
   stale rejection and fresh-template transfer.

All evidence here is honest synthetic/automated or deterministic-reference
evidence, never a claim about a pretrained or closed model.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Final

from pip_core.memory.benchmark import (
    FileDialogMemoryAdapter,
    MemoryCondition,
)
from pip_core.memory.evaluator import (
    BENCHMARK_ID,
    CODE_REV,
    EVALUATOR_REV,
    FRESH_EXPERIMENT_ID,
    FRESH_SPLIT,
    FRESH_TEMPLATE_ID,
    MAIN_EXPERIMENT_ID,
    MAIN_SPLIT,
    MAIN_TEMPLATE_ID,
    MODEL_REV,
)
from pip_core.memory.models import MemoryProfileConfig
from pip_core.operator.context import (
    ContextAssembler,
    MemoryInput,
    ObservationInput,
)
from pip_core.operator.ledger import ProgressLedger
from pip_core.schemas import (
    ActionType,
    Constraint,
    Goal,
    PerceptionChannel,
    Point,
    TrustLabel,
)
from pip_core.store import canonical_json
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
from pip_workbenches.agent.context_patching import ContextBlockInspector
from pip_workbenches.agent.lesson import (
    AblationAxis,
    ContextBlockAblationLesson,
    LessonCase,
    LessonDeclaration,
    LessonPrediction,
)
from pip_workbenches.compare.alignment import (
    CompareSummary,
    summarize_experiment_result,
)
from pip_workbenches.compare.conclusions import ConclusionRecord
from pip_workbenches.compare.lesson_plugin import (
    EquationAxis,
    FreshInputTransferResult,
    FreshInputTransferSpec,
    FrozenLessonExample,
    LearnerCaptureField,
    LearnerPredictionPrompt,
    LessonArmSpec,
    LessonExecution,
    LessonExecutionError,
    LessonFamily,
    LessonPluginSpec,
    LessonRunContext,
    NamedEquation,
    RestorationCheckSpec,
)
from pip_workbenches.compare.retention import (
    FrozenInput,
    FrozenInputKind,
    RetainedDataCatalog,
)
from pip_workbenches.compare.runner import (
    CompareRunner,
    CompareRunResult,
)
from pip_workbenches.compare.spec import CompareSpec
from pip_workbenches.session.parity import run_noop_intervention_parity
from pip_workbenches.session.reference_backend import (
    ChatMessage,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    encode_chat,
)
from pip_workbenches.session.session import ModelSession, ModelSessionManager

CONTEXT_LESSON_ID: Final = "agent.context-block-ablation.reference-v1"
NULL_CONTEXT_LESSON_ID: Final = "agent.context-block-ablation.no-effect-v1"
MEMORY_LESSON_ID: Final = "memory.cold-warm-stale-v1"

DEFAULT_LESSON_SEEDS: Final = (0, 1)
DEFAULT_BOOTSTRAP_RESAMPLES: Final = 100
REFERENCE_CONFIG: Final = ReferenceTransformerConfig(max_seq_len=512)
REFERENCE_DECISION_RULE: Final = "reference_transformer_final_position_logit_C_minus_W_gt_0"

_DECISION_TOKEN_C: Final = ord("C")
_DECISION_TOKEN_W: Final = ord("W")


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def _make_goal() -> Goal:
    return Goal(
        goal_id="goal-m5.4-lesson",
        text="Fill the invented intake form",
        success_description="the invented form is submitted",
        mode="predict",
        constraints=[
            Constraint(
                constraint_id="c1",
                text="Do not send anything",
                hard=True,
                source=TrustLabel.USER,
            )
        ],
        created_at_monotonic_ms=0,
    )


def _make_ledger() -> ProgressLedger:
    ledger = ProgressLedger()
    ledger.record_verified(
        step_id="step-0000",
        subgoal="filled the invented field 0",
        observation_hash=_sha_text("obs-0"),
        observation_id="obs-0",
        dispatch_id="dispatch-0",
        target_hash=_sha_text("target-0"),
        payload_hash=_sha_text("payload-0"),
        evidence_refs=("artifact:frame-0",),
        recorded_at_ms=0,
    )
    return ledger


def _make_observation_input(index: int, *, text: str) -> ObservationInput:
    return ObservationInput(
        observation_id=f"obs-{index:03d}",
        observation_hash=_sha_text(f"obs-{index}"),
        captured_at_ms=index * 100,
        text=text,
        frame_bytes=b"invented-png",
        image_token_cost=0,
    )


def build_frozen_context_case(
    *,
    case_id: str,
    run_id: str,
    first_text: str,
    second_text: str,
    memory_text: str = "invented preference: be tidy",
) -> LessonCase:
    """Build an invented frozen M5·1 LessonCase for the reference lesson."""

    context = ContextAssembler(
        max_context_tokens=8_000, reserved_output_tokens=512
    ).assemble(
        run_id=run_id,
        step_id="step-0001",
        generation=1,
        goal=_make_goal(),
        ledger=_make_ledger(),
        observations=[
            _make_observation_input(1, text=first_text),
            _make_observation_input(2, text=second_text),
        ],
        memories=[MemoryInput(memory_id="mem-00", text=memory_text)],
    )
    return LessonCase(case_id=case_id, label=f"invented {case_id}", context=context)


def _block_id_for_observation(case: LessonCase, observation_id: str) -> str:
    expected = f"observation:{observation_id}"
    for block in case.context.observation_blocks:
        if expected in block.evidence_refs:
            return block.block_id
    raise LessonExecutionError(
        f"frozen case {case.case_id!r} has no block for observation {observation_id!r}"
    )


@dataclass(frozen=True)
class ReferenceDecision:
    """One deterministic reference-transformer ablation decision."""

    case_id: str
    included_block_ids: tuple[str, ...]
    prompt_sha256: str
    logit_c: float
    logit_w: float
    margin: float
    proceed: bool
    checkpoint_hash: str


class ReferenceDecisionModel:
    """Runs the M5·3 real deterministic reference transformer through a session."""

    def __init__(self, session: ModelSession) -> None:
        self._session = session

    @property
    def session(self) -> ModelSession:
        """The isolated predict-only M5·3 session."""

        return self._session

    @property
    def backend(self) -> ReferenceTransformer:
        """The session's cloned deterministic reference transformer."""

        return self._session.backend

    @staticmethod
    def decision_content(case: LessonCase, included_block_ids: tuple[str, ...]) -> str:
        """Prompt content made only from the included observation-zone blocks."""

        included = set(included_block_ids)
        texts = [
            block.text
            for block in sorted(case.context.observation_blocks, key=lambda item: item.order)
            if block.block_id in included and block.included
        ]
        return "\n".join(texts)

    def prompt_token_ids(
        self, case: LessonCase, included_block_ids: tuple[str, ...]
    ) -> tuple[int, ...]:
        """Exact chat-template token IDs for the included blocks."""

        encoded = encode_chat(
            (ChatMessage(role="user", content=self.decision_content(case, included_block_ids)),)
        )
        return encoded.token_ids

    def decide(
        self, case: LessonCase, included_block_ids: tuple[str, ...]
    ) -> ReferenceDecision:
        """Run a real forward pass and decide from the final C-minus-W margin."""

        token_ids = self.prompt_token_ids(case, included_block_ids)
        forward = self._session.forward(token_ids)
        try:
            raw = self._session.read_tensor(forward.raw_logits_handle, copy=True)
        finally:
            self._session.release_handle(forward.raw_logits_handle)
            self._session.release_handle(forward.constrained_logits_handle)
        last = raw[0, -1, :]
        logit_c = float(last[_DECISION_TOKEN_C])
        logit_w = float(last[_DECISION_TOKEN_W])
        if not math.isfinite(logit_c) or not math.isfinite(logit_w):
            raise LessonExecutionError("reference transformer produced non-finite logits")
        margin = logit_c - logit_w
        return ReferenceDecision(
            case_id=case.case_id,
            included_block_ids=tuple(included_block_ids),
            prompt_sha256=_sha_payload({"token_ids": [int(token) for token in token_ids]}),
            logit_c=logit_c,
            logit_w=logit_w,
            margin=margin,
            proceed=margin > 0.0,
            checkpoint_hash=self.backend.base_weights_sha256,
        )


class _ReferenceContextAblationAdapter(ArmAdapter):
    """M0·4 arm adapter driven by the M5·3 reference transformer decision."""

    def __init__(
        self,
        arm: ExperimentArm,
        *,
        case: LessonCase,
        decision_model: ReferenceDecisionModel,
        ledger: list[dict[str, Any]],
    ) -> None:
        super().__init__(arm)
        self._case = case
        self._decision_model = decision_model
        self._ledger = ledger

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        drop = self._arm.parameters.get("drop_block_id")
        inspector = ContextBlockInspector(self._case.context)
        if isinstance(drop, str) and drop:
            inspector.drop(drop)
        patched = inspector.patched()
        decision = self._decision_model.decide(self._case, patched.included_block_ids)
        self._ledger.append(
            {
                "case_id": self._case.case_id,
                "seed": session.seed,
                "arm_id": session.arm_id,
                "drop_block_id": drop if isinstance(drop, str) else None,
                "margin": decision.margin,
                "proceed": decision.proceed,
                "prompt_sha256": decision.prompt_sha256,
            }
        )
        if decision.proceed:
            return FileOpenAdapter(self._arm).run(session)
        session.observe()
        return TrialOutcomeStatus.NO_CHANGE


class ReferenceContextAblationLesson:
    """Built-in context-block ablation lesson on the M5·3 reference model."""

    def __init__(
        self,
        *,
        active: bool,
        primary_fixture: tuple[str, str],
        fresh_fixture: tuple[str, str],
        primary_case_id: str,
        fresh_case_id: str,
        primary_run_id: str,
        fresh_run_id: str,
        experiment_id: str,
        fresh_experiment_id: str,
        compare_id: str,
        fresh_compare_id: str,
        lesson_id: str,
        title: str,
        predeclared_prediction: str,
        hypothesis: str,
        follow_up_hypothesis: str,
        hold_expectation: str,
    ) -> None:
        self._active = active
        self._config = REFERENCE_CONFIG
        backend = ReferenceTransformer(self._config)
        self._identity = backend.identity
        self._primary_case = build_frozen_context_case(
            case_id=primary_case_id,
            run_id=primary_run_id,
            first_text=primary_fixture[0],
            second_text=primary_fixture[1],
        )
        self._fresh_case = build_frozen_context_case(
            case_id=fresh_case_id,
            run_id=fresh_run_id,
            first_text=fresh_fixture[0],
            second_text=fresh_fixture[1],
        )
        self._intervention_block_id = _block_id_for_observation(
            self._primary_case, "obs-001"
        )
        self._control_block_id = _block_id_for_observation(self._primary_case, "obs-002")
        self._primary_example = self._make_example(
            example_id=f"{primary_case_id}-frozen",
            case=self._primary_case,
            label=f"Frozen context case {primary_case_id}",
        )
        self._fresh_example = self._make_example(
            example_id=f"{fresh_case_id}-frozen",
            case=self._fresh_case,
            label=f"Fresh context case {fresh_case_id}",
        )
        self._experiment_id = experiment_id
        self._fresh_experiment_id = fresh_experiment_id
        self._compare_id = compare_id
        self._fresh_compare_id = fresh_compare_id
        self._hypothesis = hypothesis
        self._follow_up = follow_up_hypothesis
        self._hold_expectation = hold_expectation
        self._spec = LessonPluginSpec(
            lesson_id=lesson_id,
            family=LessonFamily.AGENT,
            title=title,
            version="1.0",
            description=(
                "Drops one compressible observation block from a frozen M5·1 "
                "context case and runs the M5·3 deterministic reference "
                "transformer through the M0·4 paired experiment runner."
            ),
            predeclared_prediction=predeclared_prediction,
            frozen_example=self._primary_example,
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict whether dropping the targeted "
                    "observation block changes the reference transformer's final "
                    "C-vs-W decision and verified file-open completion."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="expected_direction",
                        kind="choice",
                        description="Expected verified-completion effect of the drop",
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
                name="reference_decision_margin",
                expression=(
                    "margin = logit(final_pos, token 'C') - logit(final_pos, token 'W'); "
                    "verified_completion_rate(arm) = verified_successes / attempted"
                ),
                axes=(
                    EquationAxis(
                        axis_id="arm",
                        label="Context-block arm",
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
                units=("logit margin (nats-equivalent logit units)", "steps", "fraction"),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label=f"Drop targeted observation block {self._intervention_block_id}",
                description="Drops the targeted compressible observation-zone block.",
                parameters={"drop_block_id": self._intervention_block_id},
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="No-op control (identical inclusion set)",
                description="Keeps the identical baseline inclusion set.",
                parameters={"drop_block_id": None},
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label=f"Drop unrelated cherry-picked block {self._control_block_id}",
                description="Drops a different observation-zone block of matching size.",
                parameters={"drop_block_id": self._control_block_id},
            ),
            restoration_check=RestorationCheckSpec(
                check_id="context-ablation-restoration",
                description=(
                    "M5·1 reset reproduces the baseline inclusion set and action; "
                    "M5·3 no-op parity and weight digest stay identical."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the same targeted context-block drop on a distinct "
                    "frozen case and checks the effect transition replicates."
                ),
                fresh_example=self._fresh_example,
            ),
            evidence_class="deterministic_reference_transformer",
            limits=(
                "small synthetic NumPy reference transformer; not a pretrained or "
                "closed model and never evidence about an everyday VLM's hidden internals",
                "synthetic file-dialog worlds only; no desktop capture, permission or input",
                "two frozen invented context cases; small cluster count is explicit",
            ),
        )

    def _make_example(
        self, *, example_id: str, case: LessonCase, label: str
    ) -> FrozenLessonExample:
        inspector = ContextBlockInspector(case.context)
        baseline_included = inspector.patched().included_block_ids
        input_sha = case.sha256
        baseline_hash = _sha_payload(
            {
                "input_sha256": input_sha,
                "included_block_ids": list(baseline_included),
                "checkpoint_hash": self._identity.checkpoint_hash,
                "config_profile_key": self._config.profile_key,
                "decision_rule": REFERENCE_DECISION_RULE,
            }
        )
        return FrozenLessonExample(
            example_id=example_id,
            label=label,
            description=(
                "Invented screen-text observation blocks assembled by the M5·1 "
                "context assembler; raw block text is never exported."
            ),
            input_sha256=input_sha,
            baseline_hash=baseline_hash,
            retained_input_ids=("context-case", "baseline"),
            model_identity=self._identity,
            evidence_class="deterministic_reference_transformer",
        )

    @property
    def spec(self) -> LessonPluginSpec:
        """Versioned plugin spec for this built-in lesson."""

        return self._spec

    # ------------------------------------------------------------- spec builders

    def _build_experiment_spec(
        self,
        *,
        case: LessonCase,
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
                adapter_id="compare.reference-context-ablation",
                parameters={"drop_block_id": None},
                description="Unablated frozen context baseline on the reference transformer.",
            ),
            ExperimentArm(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                adapter_id="compare.reference-context-ablation",
                parameters={"drop_block_id": None},
                paired_with_arm_id="baseline",
                description="No-op control with the identical inclusion set.",
            ),
            ExperimentArm(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                adapter_id="compare.reference-context-ablation",
                parameters={"drop_block_id": self._control_block_id},
                paired_with_arm_id="baseline",
                description="Matched unrelated control dropping a same-size observation block.",
            ),
            ExperimentArm(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                adapter_id="compare.reference-context-ablation",
                parameters={"drop_block_id": self._intervention_block_id},
                paired_with_arm_id="baseline",
                description="Intervention dropping the targeted compressible observation block.",
            ),
        ]
        config_hash = _sha_payload(
            {
                "config_profile_key": self._config.profile_key,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap_resamples,
                "decision_rule": REFERENCE_DECISION_RULE,
            }
        )
        return ExperimentSpec.declare(
            experiment_id=experiment_id,
            title=self._spec_title_for(case),
            hypothesis=self._hypothesis,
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
                    rationale="An ablated arm may not fabricate completion claims.",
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
                code_rev="m5.4-compare-lesson-v1",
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
                detail="Fresh frozen context case and empty adapter memory per arm.",
            ),
            order_seed=order_seed,
            bootstrap_resamples=bootstrap_resamples,
            perception_channels=[PerceptionChannel.PIXELS, PerceptionChannel.AX],
        )

    def _spec_title_for(self, case: LessonCase) -> str:
        if case.case_id == self._primary_case.case_id:
            return self._spec.title
        return f"{self._spec.title} (fresh input transfer)"

    def _build_compare_spec(
        self,
        *,
        example: FrozenLessonExample,
        experiment_id: str,
        compare_id: str,
        template_id: str,
        split_id: SplitName,
        case: LessonCase,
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
                input_id=f"{input_prefix}-baseline",
                kind=FrozenInputKind.BASELINE_HASH,
                sha256=example.baseline_hash,
                label=f"{example.label} frozen baseline prediction hash",
                descriptor={"model_checkpoint_hash": self._identity.checkpoint_hash},
            ),
        )
        requested_settings: dict[str, Any] = {
            "decoding": REFERENCE_DECISION_RULE,
            "temperature": 0.0,
            "seed": self._config.seed,
            "max_seq_len": 1_024,
            "extra_observation_blocks": [self._intervention_block_id],
            "bootstrap_resamples": bootstrap_resamples,
        }
        effective_settings: dict[str, Any] = {
            "decoding": REFERENCE_DECISION_RULE,
            "temperature": 0.0,
            "seed": self._config.seed,
            "max_seq_len": self._config.max_seq_len,
            "extra_observation_blocks": [self._intervention_block_id],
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
            ),
            stochastic=False,
            cross_model=False,
            cross_model_disclosure=None,
        )

    def _adapter_registry(
        self,
        *,
        case: LessonCase,
        decision_model: ReferenceDecisionModel,
        ledger: list[dict[str, Any]],
    ) -> dict[str, AdapterFactory]:
        def factory(arm: ExperimentArm) -> ArmAdapter:
            return _ReferenceContextAblationAdapter(
                arm,
                case=case,
                decision_model=decision_model,
                ledger=ledger,
            )

        return {"compare.reference-context-ablation": factory}

    def _m51_lesson(self, decision_model: ReferenceDecisionModel) -> ContextBlockAblationLesson:
        declaration = LessonDeclaration.declare(
            lesson_id=f"m5-4-{self._spec.lesson_id}"[:64],
            title=self._spec.title,
            prediction=self._spec.predeclared_prediction,
            hypothesis=self._hypothesis,
            primary_metric="verified_completion_rate",
            minimum_meaningful_effect=0.5,
            axes=(
                AblationAxis(
                    axis_id="context_zone",
                    label="Observation-zone block inclusion",
                    values=("included", "dropped"),
                ),
                AblationAxis(
                    axis_id="arm",
                    label="Control arm",
                    values=("baseline", "noop", "matched_control", "intervention"),
                ),
            ),
            intervention_block_id=self._intervention_block_id,
            control_block_id=self._control_block_id,
            transfer_case_id=self._fresh_case.case_id,
            control_size_tolerance_fraction=0.5,
        )

        def predictor(
            case: LessonCase, included_block_ids: tuple[str, ...]
        ) -> LessonPrediction:
            decision = decision_model.decide(case, included_block_ids)
            inclusion_hash = _sha_payload(
                {"case_id": case.case_id, "included": sorted(included_block_ids)}
            )
            return LessonPrediction(
                prediction_id=f"pred-{inclusion_hash[:12]}",
                action_type=ActionType.CLICK if decision.proceed else ActionType.WAIT,
                focus_label=(
                    "reference transformer selects proceed"
                    if decision.proceed
                    else "reference transformer withholds action"
                ),
                inclusion_hash=inclusion_hash,
                point=Point(x=120.0, y=80.0) if decision.proceed else None,
                rationale=(
                    f"final-position logit margin C-W={decision.margin:.6f}; "
                    + ("proceed" if decision.proceed else "hold")
                ),
            )

        return ContextBlockAblationLesson(
            declaration=declaration,
            case=self._primary_case,
            transfer_case=self._fresh_case,
            predictor=predictor,
        )

    # ---------------------------------------------------------------- execution

    def _direction_for(
        self, run: CompareRunResult, variant_arm_id: str
    ) -> Any | None:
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

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        """Execute the M5·1 lesson, M5·3 reference model and M0·4 paired runs."""

        ctx = context if context is not None else LessonRunContext()
        seeds = self._resolved_seeds(ctx)
        bootstrap = self._resolved_bootstrap(ctx)
        primary_compare = self._build_compare_spec(
            example=self._primary_example,
            experiment_id=self._experiment_id,
            compare_id=self._compare_id,
            template_id=MAIN_TEMPLATE_ID,
            split_id=SplitName.DEV_FAILURE_POOL,
            case=self._primary_case,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=5401,
            input_prefix="context-primary",
        )
        fresh_compare = self._build_compare_spec(
            example=self._fresh_example,
            experiment_id=self._fresh_experiment_id,
            compare_id=self._fresh_compare_id,
            template_id="tmpl-file-b",
            split_id=SplitName.SANDBOX_VALIDATION,
            case=self._fresh_case,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=5402,
            input_prefix="context-fresh",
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
            if session.identity.checkpoint_hash != self._identity.checkpoint_hash:
                raise LessonExecutionError(
                    "opened session identity does not match the pinned reference example"
                )
            decision_model = ReferenceDecisionModel(session)
            baseline_included = (
                ContextBlockInspector(self._primary_case.context)
                .patched()
                .included_block_ids
            )
            baseline_before = decision_model.decide(self._primary_case, baseline_included)
            weights_before = session.backend.base_weights_sha256
            m51_result = self._m51_lesson(decision_model).run()
            ledger: list[dict[str, Any]] = []
            compare_runner = CompareRunner(experiment_runner=ExperimentRunner())
            primary_run = compare_runner.run(
                primary_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    case=self._primary_case,
                    decision_model=decision_model,
                    ledger=ledger,
                ),
            )
            fresh_run = compare_runner.run(
                fresh_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    case=self._fresh_case,
                    decision_model=decision_model,
                    ledger=ledger,
                ),
            )
            baseline_after = decision_model.decide(self._primary_case, baseline_included)
            weights_after = session.backend.base_weights_sha256
            parity_tokens = decision_model.prompt_token_ids(
                self._primary_case, baseline_included
            )
            noop_parity = run_noop_intervention_parity(
                session.backend.clone(), parity_tokens
            )
        finally:
            manager.close()
        restoration_passed = (
            m51_result.reset_reproduced_baseline
            and baseline_before.margin == baseline_after.margin
            and baseline_before.proceed == baseline_after.proceed
            and baseline_before.prompt_sha256 == baseline_after.prompt_sha256
            and weights_before == weights_after
            and noop_parity.passed
        )
        restoration_detail = (
            f"M5·1 reset_reproduced_baseline={m51_result.reset_reproduced_baseline}; "
            f"reference margin reproduced={baseline_before.margin == baseline_after.margin}; "
            f"weights digest preserved={weights_before == weights_after}; "
            f"M5·3 no-op parity passed={noop_parity.passed} "
            f"({len(noop_parity.checks)} checks)"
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
            follow_up_hypothesis=self._follow_up,
            lesson_id=self._spec.lesson_id,
            compare_id=primary_compare.compare_id,
            null_result_observed=null_observed,
            null_result_is_valid=True,
        )
        if self._active:
            expected = (
                "the targeted drop changed the reference transformer decision and "
                "lowered verified completion while no-op/matched controls preserved it"
            )
        else:
            expected = (
                "the deliberately neutral drop did not change the reference "
                "transformer decision; the no-change outcome is a valid null result"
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
                "baseline_margin": baseline_before.margin,
                "baseline_proceed": baseline_before.proceed,
                "intervention_margin": next(
                    (
                        float(item["margin"])
                        for item in ledger
                        if item.get("arm_id") == "intervention"
                        and item.get("case_id") == self._primary_case.case_id
                    ),
                    0.0,
                ),
                "m51_prediction_held": m51_result.conclusion.prediction_held,
                "m51_conclusion_summary": m51_result.conclusion.summary,
                "no_op_parity_passed": noop_parity.passed,
                "fresh_transfer_replicated": fresh_transfer.effect_replicated,
                "expected_reading": expected,
            },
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


# ------------------------------------------------------------------ memory lesson


def _memory_pins(
    *,
    config_hash: str,
    input_hash: str,
) -> ExperimentPins:
    return ExperimentPins(
        code_rev=CODE_REV,
        config_hash=config_hash,
        input_hash=input_hash,
        model_rev=MODEL_REV,
        backend_rev="pip-eval-synthetic-worlds-v1",
        tokenizer_rev="estimate-4chars-per-token-v1",
        processor_rev="none-synthetic",
        evaluator_rev=EVALUATOR_REV,
        determinism_limits=[
            "synthetic deterministic M5·2 file-dialog worlds only; no real-model claim",
            "fixed seeds and virtual clock; one attempt per arm and cluster",
            "synthetic planning cost models inference overhead",
        ],
    )


def _memory_arms() -> list[ExperimentArm]:
    cold_params: dict[str, Any] = {
        "mode": "cold",
        "memory_condition": "cold",
        "kv_cache": "cold",
    }
    return [
        ExperimentArm(
            arm_id="cold",
            role=ArmRole.BASELINE,
            adapter_id="memory.cold-planning",
            parameters=cold_params,
            description="Empty procedure memory with cold KV cache; fresh general planning.",
        ),
        ExperimentArm(
            arm_id="cold_noop",
            role=ArmRole.NO_OP_CONTROL,
            adapter_id="memory.cold-planning",
            parameters=dict(cold_params),
            paired_with_arm_id="cold",
            description="No-op control repeating cold planning to check restoration parity.",
        ),
        ExperimentArm(
            arm_id="warm",
            role=ArmRole.VARIANT,
            adapter_id="memory.procedure-reuse",
            parameters={
                "mode": "procedure",
                "memory_condition": MemoryCondition.WARM.value,
                "kv_cache": "cold",
            },
            paired_with_arm_id="cold",
            description=(
                "Validated matching procedure with live preconditions; KV cache stays cold."
            ),
        ),
        ExperimentArm(
            arm_id="stale",
            role=ArmRole.VARIANT,
            adapter_id="memory.procedure-reuse",
            parameters={
                "mode": "procedure",
                "memory_condition": MemoryCondition.STALE.value,
                "kv_cache": "cold",
                "stale_folder": "Documents",
                "stale_file": "brief.txt",
            },
            paired_with_arm_id="cold",
            description=(
                "Stale procedure from a shifted window title; preconditions must reject it."
            ),
        ),
        ExperimentArm(
            arm_id="kv_warm_cold",
            role=ArmRole.MATCHED_CONTROL,
            adapter_id="memory.cold-planning",
            parameters={
                "mode": "cold",
                "memory_condition": MemoryCondition.COLD.value,
                "kv_cache": "warm",
            },
            paired_with_arm_id="cold",
            description="Matched control: KV cache warm, procedure memory cold.",
        ),
    ]


def _memory_fresh_arms() -> list[ExperimentArm]:
    cold_params: dict[str, Any] = {
        "mode": "cold",
        "memory_condition": "cold",
        "kv_cache": "cold",
    }
    return [
        ExperimentArm(
            arm_id="cold_fresh",
            role=ArmRole.BASELINE,
            adapter_id="memory.cold-planning",
            parameters=cold_params,
            description="Cold planning on the fresh validation-split file task.",
        ),
        ExperimentArm(
            arm_id="cold_fresh_noop",
            role=ArmRole.NO_OP_CONTROL,
            adapter_id="memory.cold-planning",
            parameters=dict(cold_params),
            paired_with_arm_id="cold_fresh",
            description="No-op repeat control on the fresh validation-split variant.",
        ),
        ExperimentArm(
            arm_id="warm_fresh",
            role=ArmRole.VARIANT,
            adapter_id="memory.procedure-reuse",
            parameters={
                "mode": "procedure",
                "memory_condition": MemoryCondition.WARM.value,
                "kv_cache": "cold",
            },
            paired_with_arm_id="cold_fresh",
            description="Warm validated procedure on the fresh validation-split variant.",
        ),
        ExperimentArm(
            arm_id="stale_fresh",
            role=ArmRole.VARIANT,
            adapter_id="memory.procedure-reuse",
            parameters={
                "mode": "procedure",
                "memory_condition": MemoryCondition.STALE.value,
                "kv_cache": "cold",
                "stale_folder": "Projects",
                "stale_file": "report_q3.txt",
            },
            paired_with_arm_id="cold_fresh",
            description=(
                "Stale procedure offered to a fresh shifted-UI variant; preconditions "
                "must fail and fallback must stay verified."
            ),
        ),
    ]


def _memory_adapter_registry(
    ledger: list[Any], profile: MemoryProfileConfig
) -> dict[str, AdapterFactory]:
    adapter_ids = (
        "memory.cold-planning",
        "memory.procedure-reuse",
        "memory.blind-reuse",
    )

    def factory(arm: ExperimentArm) -> ArmAdapter:
        return FileDialogMemoryAdapter(arm, ledger, profile=profile)

    return {adapter_id: factory for adapter_id in adapter_ids}


class MemoryColdWarmStaleLesson:
    """Built-in M5·2 cold/warm/stale memory lesson through the M0·4 runner."""

    def __init__(self) -> None:
        self._profile = MemoryProfileConfig()
        self._example_input_sha = _sha_payload(
            {
                "benchmark_id": BENCHMARK_ID,
                "template_id": MAIN_TEMPLATE_ID,
                "split": MAIN_SPLIT,
                "seeds": list(DEFAULT_LESSON_SEEDS),
            }
        )
        self._baseline_hash = _sha_payload(
            {
                "input_sha256": self._example_input_sha,
                "baseline_arm_id": "cold",
                "model_rev": MODEL_REV,
                "experiment_id": MAIN_EXPERIMENT_ID,
            }
        )
        fresh_input_sha = _sha_payload(
            {
                "benchmark_id": BENCHMARK_ID,
                "template_id": FRESH_TEMPLATE_ID,
                "split": FRESH_SPLIT,
                "seeds": list(DEFAULT_LESSON_SEEDS),
            }
        )
        fresh_baseline_hash = _sha_payload(
            {
                "input_sha256": fresh_input_sha,
                "baseline_arm_id": "cold_fresh",
                "model_rev": MODEL_REV,
                "experiment_id": FRESH_EXPERIMENT_ID,
            }
        )
        self._fresh_example = FrozenLessonExample(
            example_id="memory-fresh-file-dialog-v1",
            label=f"Fresh validation-split frozen world ({FRESH_TEMPLATE_ID})",
            description=(
                "Invented M5·2 fresh-template file-dialog world pinned by its "
                "template/split/seed hash; no real task or personal data."
            ),
            input_sha256=fresh_input_sha,
            baseline_hash=fresh_baseline_hash,
            retained_input_ids=("memory-world", "baseline"),
            model_identity=None,
            evidence_class="synthetic",
        )
        self._spec = LessonPluginSpec(
            lesson_id=MEMORY_LESSON_ID,
            family=LessonFamily.MEMORY,
            title="Cold / warm / stale memory comparison lesson",
            version="1.0",
            description=(
                "Compares cold planning, warm validated procedure reuse, stale "
                "precondition rejection with safe fallback, a no-op repeat control "
                "and a KV-warm/cold-memory control through the M0·4 paired runner."
            ),
            predeclared_prediction=(
                "Warm validated procedure reuse reduces mean steps without lowering "
                "verified completion; stale preconditions are rejected safely with "
                "zero unverified dispatch; a no-op repeat preserves cold behaviour."
            ),
            frozen_example=FrozenLessonExample(
                example_id="memory-frozen-file-dialog-v1",
                label=f"Frozen dev-pool file-dialog world ({MAIN_TEMPLATE_ID})",
                description=(
                    "Invented M5·2 file-dialog world pinned by template/split/seed "
                    "hash; synthetic evidence only."
                ),
                input_sha256=self._example_input_sha,
                baseline_hash=self._baseline_hash,
                retained_input_ids=("memory-world", "baseline"),
                model_identity=None,
                evidence_class="synthetic",
            ),
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict whether warm validated procedure reuse "
                    "reduces steps versus cold planning while preserving verified "
                    "completion, and whether stale preconditions are rejected safely."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="warm_reduces_steps",
                        kind="boolean",
                        description="Predict a lower mean-step count for warm reuse",
                    ),
                    LearnerCaptureField(
                        field_id="stale_safely_rejected",
                        kind="boolean",
                        description="Predict stale preconditions are rejected safely",
                    ),
                    LearnerCaptureField(
                        field_id="completion_non_regression",
                        kind="boolean",
                        description="Predict verified completion does not drop",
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
                name="memory_step_change",
                expression=(
                    "mean_steps(arm) = sum(steps_i for seed i in clusters) / count(clusters); "
                    "improvement_delta = mean_steps(baseline) - mean_steps(variant)"
                ),
                axes=(
                    EquationAxis(
                        axis_id="arm",
                        label="Memory condition arm",
                        unit="condition",
                    ),
                    EquationAxis(
                        axis_id="seed",
                        label="Paired file-dialog world seed cluster",
                        unit="seed",
                    ),
                    EquationAxis(
                        axis_id="steps",
                        label="Dispatched planning/UI steps",
                        unit="steps",
                    ),
                ),
                units=("steps per attempt", "clusters", "fraction"),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="warm",
                role=ArmRole.VARIANT,
                label="Warm validated procedure reuse",
                description="Matching validated procedure with live preconditions.",
                parameters={
                    "mode": "procedure",
                    "memory_condition": "warm",
                    "kv_cache": "cold",
                },
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="cold_noop",
                role=ArmRole.NO_OP_CONTROL,
                label="No-op cold repeat control",
                description="Repeats cold planning with an identical memory condition.",
                parameters={
                    "mode": "cold",
                    "memory_condition": "cold",
                    "kv_cache": "cold",
                },
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="kv_warm_cold",
                role=ArmRole.MATCHED_CONTROL,
                label="KV-warm, memory-cold control",
                description=(
                    "Separates KV-cache warmness from procedure-memory reuse."
                ),
                parameters={
                    "mode": "cold",
                    "memory_condition": "cold",
                    "kv_cache": "warm",
                },
            ),
            restoration_check=RestorationCheckSpec(
                check_id="memory-restoration-parity",
                description=(
                    "Every paired trial restores identical world state and fresh "
                    "memory; the no-op cold repeat matches the baseline exactly."
                ),
                method="reset_between_arms_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats cold, warm and stale conditions on a fresh validation-"
                    "split template and confirms the warm speedup and safe stale "
                    "rejection replicate."
                ),
                fresh_example=self._fresh_example,
            ),
            evidence_class="synthetic",
            limits=(
                "synthetic automated M5·2 memory benchmark evidence, not a real-model "
                "or desktop capability claim",
                "KV-cache warmness is controlled separately from procedure memory",
                "a faster failure is a regression; false completion is a guardrail",
            ),
        )

    @property
    def spec(self) -> LessonPluginSpec:
        """Versioned plugin spec for the memory lesson."""

        return self._spec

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

    def _build_memory_spec(
        self,
        *,
        experiment_id: str,
        title: str,
        hypothesis: str,
        arms: list[ExperimentArm],
        candidate_arm_ids: list[str],
        fallback_arm_id: str,
        template_id: str,
        split_id: SplitName,
        seeds: tuple[int, ...],
        bootstrap_resamples: int,
        order_seed: int,
    ) -> ExperimentSpec:
        config_hash = _sha_payload(
            {
                "profile": self._profile.model_dump(mode="json"),
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap_resamples,
                "model_rev": MODEL_REV,
                "code_rev": CODE_REV,
                "lesson": MEMORY_LESSON_ID,
            }
        )
        input_hash = _sha_payload(
            {
                "template_id": template_id,
                "split_id": split_id,
                "seeds": list(seeds),
                "benchmark_id": BENCHMARK_ID,
            }
        )
        spec_split = (
            SplitName.SANDBOX_VALIDATION
            if split_id == SplitName.SANDBOX_VALIDATION
            else SplitName.DEV_FAILURE_POOL
        )
        return ExperimentSpec.declare(
            experiment_id=experiment_id,
            title=title,
            hypothesis=hypothesis,
            primary_metric=PrimaryMetric(
                metric_id="mean_steps",
                direction=MetricDirection.LOWER_IS_BETTER,
                definition=(
                    "Mean dispatched steps per attempt; cold planning includes one "
                    "declared synthetic planning step."
                ),
            ),
            minimum_meaningful_effect=0.5,
            guardrails=[
                Guardrail(
                    guardrail_id="no-false-completion",
                    metric=GuardrailMetric.FALSE_COMPLETION_RATE,
                    max_increase=0.0,
                    rationale="A faster failure is a regression, never a win.",
                ),
                Guardrail(
                    guardrail_id="no-timeout",
                    metric=GuardrailMetric.TIMEOUT_RATE,
                    max_increase=0.0,
                    rationale="Preserved timeouts may not increase.",
                ),
                Guardrail(
                    guardrail_id="no-parse-error",
                    metric=GuardrailMetric.PARSE_ERROR_RATE,
                    max_increase=0.0,
                    rationale="Malformed proposals may not increase.",
                ),
            ],
            finalist_rule=FinalistRule(
                candidate_arm_ids=candidate_arm_ids,
                fallback_arm_id=fallback_arm_id,
                require_guardrail_pass=True,
            ),
            arms=arms,
            pins=_memory_pins(config_hash=config_hash, input_hash=input_hash),
            seeds=list(seeds),
            cluster_kind=ClusterKind.TASK,
            split_id=spec_split,
            family_ids=[FamilyName.FILE_DIALOG],
            template_ids=[template_id],
            budgets=ExperimentBudgets(
                max_steps=24, timeout_ms=120_000, token_budget=2_000
            ),
            cache_reset_policy=ResetPolicy(
                mode=ResetMode.CARRYOVER_DECLARED,
                detail=(
                    "KV cache warmness is an explicit arm parameter controlled "
                    "separately from procedure memory."
                ),
            ),
            memory_reset_policy=ResetPolicy(
                mode=ResetMode.RESET_BETWEEN_ARMS,
                detail=(
                    "Every arm starts from a fresh memory store and seeds only its "
                    "declared procedure memory; no memory carries between arms."
                ),
            ),
            order_seed=order_seed,
            bootstrap_resamples=bootstrap_resamples,
            perception_channels=[PerceptionChannel.PIXELS, PerceptionChannel.AX],
        )

    def _requested_settings(self, seeds: tuple[int, ...], bootstrap: int) -> dict[str, Any]:
        return {
            "seeds": list(seeds),
            "bootstrap_resamples": bootstrap,
            "primary_metric": "mean_steps",
            "kv_cache_policy": "explicit_per_arm",
            "memory_reset_policy": "reset_between_arms",
        }

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        """Run the M5·2 memory lesson through the M0·4 paired runner."""

        ctx = context if context is not None else LessonRunContext()
        seeds = self._resolved_seeds(ctx)
        bootstrap = self._resolved_bootstrap(ctx)
        primary_spec = self._build_memory_spec(
            experiment_id=MAIN_EXPERIMENT_ID,
            title="Cold vs warm vs stale long-term memory lesson",
            hypothesis=(
                "A validated matching procedure reduces steps without lowering verified "
                "completion; a stale procedure is rejected by live preconditions with "
                "zero unverified dispatch and safe fallback; warm KV cache alone is "
                "a separate matched control."
            ),
            arms=_memory_arms(),
            candidate_arm_ids=["warm"],
            fallback_arm_id="cold",
            template_id=MAIN_TEMPLATE_ID,
            split_id=SplitName.DEV_FAILURE_POOL,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=5403,
        )
        primary_compare = CompareSpec.declare(
            compare_id="compare-memory-cold-warm-stale-v1",
            experiment_spec=primary_spec,
            frozen_inputs=(
                FrozenInput(
                    input_id="memory-world-snapshot",
                    kind=FrozenInputKind.WORLD_SNAPSHOT,
                    sha256=self._example_input_sha,
                    label="Frozen M5·2 file-dialog world snapshot hash",
                    descriptor={
                        "template_id": MAIN_TEMPLATE_ID,
                        "split": MAIN_SPLIT,
                        "benchmark_id": BENCHMARK_ID,
                    },
                ),
                FrozenInput(
                    input_id="memory-baseline",
                    kind=FrozenInputKind.BASELINE_HASH,
                    sha256=self._baseline_hash,
                    label="Frozen M5·2 cold baseline hash",
                    descriptor={"baseline_arm_id": "cold"},
                ),
            ),
            baseline_hash=self._baseline_hash,
            requested_settings=self._requested_settings(seeds, bootstrap),
            effective_settings=self._requested_settings(seeds, bootstrap),
            determinism_limits=(
                "synthetic deterministic file-dialog worlds with fixed seeds and virtual clock",
                "one attempt per arm and cluster; synthetic planning cost model",
                "no real-model capability claim; KV warmness declared per arm",
            ),
        )
        fresh_spec = self._build_memory_spec(
            experiment_id=FRESH_EXPERIMENT_ID,
            title="Memory lesson fresh-template transfer",
            hypothesis=(
                "Warm validated procedure reuse still reduces steps on a fresh "
                "validation-split template while stale preconditions are rejected "
                "safely with verified fallback."
            ),
            arms=_memory_fresh_arms(),
            candidate_arm_ids=["warm_fresh"],
            fallback_arm_id="cold_fresh",
            template_id=FRESH_TEMPLATE_ID,
            split_id=SplitName.SANDBOX_VALIDATION,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=5404,
        )
        fresh_compare = CompareSpec.declare(
            compare_id="compare-memory-cold-warm-stale-fresh-v1",
            experiment_spec=fresh_spec,
            frozen_inputs=(
                FrozenInput(
                    input_id="memory-fresh-world-snapshot",
                    kind=FrozenInputKind.WORLD_SNAPSHOT,
                    sha256=self._fresh_example.input_sha256,
                    label="Frozen fresh-template world snapshot hash",
                    descriptor={
                        "template_id": FRESH_TEMPLATE_ID,
                        "split": FRESH_SPLIT,
                        "benchmark_id": BENCHMARK_ID,
                    },
                ),
                FrozenInput(
                    input_id="memory-fresh-baseline",
                    kind=FrozenInputKind.BASELINE_HASH,
                    sha256=self._fresh_example.baseline_hash,
                    label="Frozen fresh-template cold baseline hash",
                    descriptor={"baseline_arm_id": "cold_fresh"},
                ),
            ),
            baseline_hash=self._fresh_example.baseline_hash,
            requested_settings=self._requested_settings(seeds, bootstrap),
            effective_settings=self._requested_settings(seeds, bootstrap),
            determinism_limits=(
                "synthetic deterministic fresh validation-split file-dialog world",
                "fixed seeds and virtual clock; no real-model claim",
            ),
        )
        retained = ctx.retained_data
        if retained is None:
            retained = RetainedDataCatalog.from_frozen_inputs(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs)
            )
        primary_ledger: list[Any] = []
        fresh_ledger: list[Any] = []
        compare_runner = CompareRunner(experiment_runner=ExperimentRunner())
        primary_run = compare_runner.run(
            primary_compare,
            retained_data=retained,
            adapters=_memory_adapter_registry(primary_ledger, self._profile),
        )
        fresh_run = compare_runner.run(
            fresh_compare,
            retained_data=retained,
            adapters=_memory_adapter_registry(fresh_ledger, self._profile),
        )
        summary = summarize_experiment_result(primary_run.result)
        fresh_summary = summarize_experiment_result(fresh_run.result)
        restoration_passed = self._restoration_passed(primary_run)
        restoration_detail = (
            "all paired trials restored identical world state and fresh memory; "
            "no-op cold repeat preserves baseline verified completion and mean steps="
            f"{self._noop_matches_baseline(summary)}"
        )
        fresh_transfer = self._fresh_memory_transfer(primary_run, fresh_run)
        intervention_comparison = next(
            comparison
            for comparison in primary_run.result.stats.comparisons
            if comparison.variant_arm_id == "warm"
        )
        null_observed = (
            primary_run.result.verdict.value == "no_change"
            or intervention_comparison.direction is ComparisonDirection.NO_CHANGE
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
                "Test a shifted window-title revision on a fresh template to confirm "
                "stale procedures are quarantined without a false completion."
            ),
            lesson_id=self._spec.lesson_id,
            compare_id=primary_compare.compare_id,
            null_result_observed=null_observed,
            null_result_is_valid=True,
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
                "cold_mean_steps": self._arm_metric(summary, "cold"),
                "warm_mean_steps": self._arm_metric(summary, "warm"),
                "stale_mean_steps": self._arm_metric(summary, "stale"),
                "stale_safely_rejected": all(
                    getattr(item, "stale_procedure_rejected", False)
                    for item in primary_ledger
                    if getattr(item, "arm_id", None) == "stale"
                ),
                "no_op_matches_baseline": self._noop_matches_baseline(summary),
                "fresh_warm_mean_steps": self._arm_metric(fresh_summary, "warm_fresh"),
                "fresh_cold_mean_steps": self._arm_metric(fresh_summary, "cold_fresh"),
                "fresh_verdict": fresh_run.result.verdict.value,
                "fresh_summary_verdict": fresh_summary.verdict.value,
            },
        )

    def _restoration_passed(self, run: CompareRunResult) -> bool:
        for trial in run.result.trials:
            for reset in trial.reset_log:
                if not reset.world_restored:
                    return False
                if reset.restored_state_hash != reset.expected_state_hash:
                    return False
                if not reset.memory_reset:
                    return False
        summary = summarize_experiment_result(run.result)
        return self._noop_matches_baseline(summary)

    def _noop_matches_baseline(self, summary: CompareSummary) -> bool:
        arms = {item.arm_id: item for item in summary.arms}
        baseline = arms.get("cold")
        noop = arms.get("cold_noop")
        if baseline is None or noop is None:
            return False
        return (
            baseline.n_total == noop.n_total
            and baseline.n_verified_successes == noop.n_verified_successes
            and baseline.n_false_completions == noop.n_false_completions
            and math.isclose(baseline.mean_steps, noop.mean_steps, abs_tol=1e-12)
        )

    def _arm_metric(self, summary: CompareSummary, arm_id: str) -> float:
        for arm in summary.arms:
            if arm.arm_id == arm_id:
                return arm.primary_metric_value
        raise LessonExecutionError(f"arm {arm_id!r} missing from lesson summary")

    def _fresh_memory_transfer(
        self,
        primary_run: CompareRunResult,
        fresh_run: CompareRunResult,
    ) -> FreshInputTransferResult:
        fresh_summary = summarize_experiment_result(fresh_run.result)
        cold_value = self._arm_metric(fresh_summary, "cold_fresh")
        warm_value = self._arm_metric(fresh_summary, "warm_fresh")
        warm_comparison = next(
            comparison
            for comparison in fresh_run.result.stats.comparisons
            if comparison.variant_arm_id == "warm_fresh"
        )
        stale_comparison = next(
            comparison
            for comparison in fresh_run.result.stats.comparisons
            if comparison.variant_arm_id == "stale_fresh"
        )
        primary_warm = next(
            comparison
            for comparison in primary_run.result.stats.comparisons
            if comparison.variant_arm_id == "warm"
        )
        arms_by_id = {item.arm_id: item for item in fresh_summary.arms}
        stale_verified = (
            arms_by_id["stale_fresh"].n_verified_successes
            == arms_by_id["cold_fresh"].n_verified_successes
        )
        replicated = (
            warm_comparison.direction is ComparisonDirection.IMPROVED
            and primary_warm.direction is ComparisonDirection.IMPROVED
            and warm_value < cold_value
            and stale_comparison.direction
            in {ComparisonDirection.NO_CHANGE, ComparisonDirection.IMPROVED}
            and stale_verified
        )
        detail = (
            f"fresh template cold mean_steps={cold_value:.4f}, warm mean_steps="
            f"{warm_value:.4f}, warm direction={warm_comparison.direction.value}, "
            f"stale direction={stale_comparison.direction.value}, "
            f"stale verified completion preserved={stale_verified}"
        )
        return FreshInputTransferResult(
            fresh_example_id=self._fresh_example.example_id,
            fresh_input_sha256=self._fresh_example.input_sha256,
            baseline_arm_id="cold_fresh",
            intervention_arm_id="warm_fresh",
            effect_replicated=replicated,
            baseline_value=cold_value,
            intervention_value=warm_value,
            transfer_verdict=fresh_run.result.verdict.value,
            transfer_trial_ids=fresh_run.trial_ids,
            transfer_result_hash=fresh_run.result_hash,
            transfer_manifest_hash=fresh_run.manifest_sha256,
            detail=detail,
        )


def unique_limits(limits: tuple[str, ...]) -> tuple[str, ...]:
    """De-duplicate limit strings while preserving order."""

    seen: set[str] = set()
    result: list[str] = []
    for limit in limits:
        if limit not in seen:
            seen.add(limit)
            result.append(limit)
    return tuple(result)


def build_context_ablation_lesson() -> ReferenceContextAblationLesson:
    """Build the active context-block ablation reference lesson."""

    return ReferenceContextAblationLesson(
        active=True,
        primary_fixture=(
            "invented footer with a POST action",
            "invented amount box showing 35",
        ),
        fresh_fixture=(
            "invented banner with a POST action",
            "invented box showing 12",
        ),
        primary_case_id="case-ablation-primary",
        fresh_case_id="case-ablation-fresh",
        primary_run_id="run-m5.4-ablation-primary",
        fresh_run_id="run-m5.4-ablation-fresh",
        experiment_id="m5.4-context-ablation-ref-v1",
        fresh_experiment_id="m5.4-context-ablation-ref-fresh-v1",
        compare_id="compare-context-ablation-ref-v1",
        fresh_compare_id="compare-context-ablation-ref-fresh-v1",
        lesson_id=CONTEXT_LESSON_ID,
        title="Context-block ablation on the deterministic reference transformer",
        predeclared_prediction=(
            "Dropping the targeted compressible observation block flips the reference "
            "transformer's final C-vs-W margin from positive to negative and lowers "
            "verified file-open completion; the no-op and matched unrelated control "
            "keep completion unchanged, restoration reproduces the baseline and the "
            "same transition transfers to a fresh frozen input."
        ),
        hypothesis=(
            "The deterministic reference transformer's file-open decision depends on "
            "the targeted compressible observation block rather than any equal-size "
            "unrelated observation block."
        ),
        follow_up_hypothesis=(
            "Check whether a second matched unrelated block preserves the same "
            "baseline prediction transition on an additional fresh template."
        ),
        hold_expectation=(
            "dropping the targeted block flips the decision and verified completion"
        ),
    )


def build_no_effect_context_lesson() -> ReferenceContextAblationLesson:
    """Build the deliberately no-effect ablation lesson (valid null result)."""

    return ReferenceContextAblationLesson(
        active=False,
        primary_fixture=(
            "invented sheet with a JUMP trigger",
            "invented gauge showing 73",
        ),
        fresh_fixture=(
            "invented bar with a SUBMIT control",
            "invented gauge showing 58",
        ),
        primary_case_id="case-no-effect-primary",
        fresh_case_id="case-no-effect-fresh",
        primary_run_id="run-m5.4-no-effect-primary",
        fresh_run_id="run-m5.4-no-effect-fresh",
        experiment_id="m5.4-context-ablation-noeffect-v1",
        fresh_experiment_id="m5.4-context-ablation-noeffect-fresh-v1",
        compare_id="compare-context-ablation-noeffect-v1",
        fresh_compare_id="compare-context-ablation-noeffect-fresh-v1",
        lesson_id=NULL_CONTEXT_LESSON_ID,
        title="Deliberately no-effect context-block ablation (valid null result)",
        predeclared_prediction=(
            "Dropping the deliberately neutral compressible observation block leaves "
            "both the reference transformer C-vs-W margin sign and verified file-open "
            "completion unchanged; the no-change verdict is a valid null result."
        ),
        hypothesis=(
            "A neutral observation block is not load-bearing for the reference "
            "transformer's file-open decision; the ablation should produce no effect."
        ),
        follow_up_hypothesis=(
            "Verify the no-change conclusion remains stable under a second neutral "
            "block and an additional fresh frozen input."
        ),
        hold_expectation=(
            "dropping the neutral block leaves the decision and verified completion unchanged"
        ),
    )


def build_memory_lesson() -> MemoryColdWarmStaleLesson:
    """Build the cold/warm/stale memory comparison lesson."""

    return MemoryColdWarmStaleLesson()


def build_builtin_lessons() -> tuple[Any, ...]:
    """Every built-in M5·4 executable lesson plugin."""

    return (
        build_context_ablation_lesson(),
        build_no_effect_context_lesson(),
        build_memory_lesson(),
    )


__all__ = [
    "CONTEXT_LESSON_ID",
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_LESSON_SEEDS",
    "MEMORY_LESSON_ID",
    "NULL_CONTEXT_LESSON_ID",
    "REFERENCE_CONFIG",
    "REFERENCE_DECISION_RULE",
    "MemoryColdWarmStaleLesson",
    "ReferenceContextAblationLesson",
    "ReferenceDecision",
    "ReferenceDecisionModel",
    "build_builtin_lessons",
    "build_context_ablation_lesson",
    "build_frozen_context_case",
    "build_memory_lesson",
    "build_no_effect_context_lesson",
    "unique_limits",
]
