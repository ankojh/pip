"""Executable lessons for M7·4 network-extension families (M5·4 plugin API).

Five executable :class:`~pip_workbenches.compare.lesson_plugin.LessonPlugin`
instances are registered in ``LessonFamily.LLM_INTERNALS`` through the public
M5·4 :func:`register_lesson` API without editing any M5·4 file:

* layer-skip flow surgery (predict -> baseline/no-op/matched control/intervene ->
  restore -> fresh-input transfer),
* attention-mask override flow surgery,
* tuned-lens + SAE feature probe with registered reference assets,
* reinitialized scratch topology sandbox,
* MoE router-gate override on the deterministic reference MoE
  (``evidence_class="deterministic_reference_moe"``; never real pretrained MoE).

Every lesson reports no-change/degeneration honestly and preserves all arm
outcomes and valid null results.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import numpy.typing as npt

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
from pip_workbenches.compare.export import export_lesson_bundle
from pip_workbenches.compare.redaction import COMPARE_REDACTION_POLICY, redact_payload
from pip_workbenches.compare.registry import register_lesson, shared_lesson_registry
from pip_workbenches.llm_internals.inspector import CaptureBudget
from pip_workbenches.network_extensions.errors import (
    PretrainedTopologyEditForbiddenError,
)
from pip_workbenches.network_extensions.flow_surgery import (
    AttentionMaskOverride,
    FlowSurgeryEngine,
    default_causal_mask,
)
from pip_workbenches.network_extensions.moe import (
    REFERENCE_MOE_EVIDENCE_CLASS,
    MoERouterLab,
    ReferenceMoEConfig,
    ReferenceMoETransformer,
    moe_extension_availability,
)
from pip_workbenches.network_extensions.probes import (
    SAEFeatureProbe,
    TunedLensProbe,
    build_reference_sae_asset,
    build_reference_tuned_lens_asset,
)
from pip_workbenches.network_extensions.registry import (
    DENSE_NOT_MOE_REASON,
    AssetRegistry,
    ExtensionKind,
)
from pip_workbenches.network_extensions.topology_sandbox import (
    ScratchActivation,
    ScratchTopologySandbox,
    TopologyEditRequest,
    TopologySpec,
)
from pip_workbenches.session.identity import ResearchModelIdentity
from pip_workbenches.session.parity import (
    compare_arrays,
    run_noop_intervention_parity,
    tolerance_for,
)
from pip_workbenches.session.reference_backend import (
    ActivationEdit,
    ChatMessage,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    encode_chat,
)
from pip_workbenches.session.session import ModelSession, ModelSessionManager

LAYER_SKIP_LESSON_ID: Final = "network_extensions.flow-layer-skip-v1"
ATTENTION_MASK_LESSON_ID: Final = "network_extensions.flow-attention-mask-v1"
TUNED_LENS_SAE_LESSON_ID: Final = "network_extensions.tuned-lens-sae-v1"
SCRATCH_TOPOLOGY_LESSON_ID: Final = "network_extensions.scratch-topology-v1"
MOE_ROUTER_LESSON_ID: Final = "network_extensions.moe-router-gate-v1"
NETWORK_EXTENSION_LESSON_IDS: Final = (
    LAYER_SKIP_LESSON_ID,
    ATTENTION_MASK_LESSON_ID,
    TUNED_LENS_SAE_LESSON_ID,
    SCRATCH_TOPOLOGY_LESSON_ID,
    MOE_ROUTER_LESSON_ID,
)

DEFAULT_SEEDS: Final = (0, 1)
DEFAULT_BOOTSTRAP: Final = 50
REFERENCE_CONFIG: Final = ReferenceTransformerConfig()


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
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _release_result(session: ModelSession, result: Any) -> None:
    session.release_handle(result.raw_logits_handle)
    session.release_handle(result.constrained_logits_handle)
    for handle in result.tap_handles.values():
        session.release_handle(handle)


def _logits_margin(
    logits: npt.NDArray[Any] | Any,
    *,
    position: int,
    target: int,
    foil: int,
) -> float:
    array = np.asarray(logits, dtype=np.float64)
    if array.ndim == 3:
        vector = array[0, position, :]
    elif array.ndim == 2:
        vector = array[position, :]
    else:
        vector = array.reshape(-1)
    margin = float(vector[target] - vector[foil])
    if not math.isfinite(margin):
        raise LessonExecutionError("lesson produced non-finite logits")
    return margin


def _session_forward_logits(
    session: ModelSession,
    tokens: tuple[int, ...],
    edits: Sequence[ActivationEdit] = (),
) -> npt.NDArray[np.float64]:
    result = session.forward(tokens, edits=tuple(edits))
    try:
        raw = session.read_tensor(result.raw_logits_handle, copy=True)
    finally:
        _release_result(session, result)
    return np.asarray(raw, dtype=np.float64)


@dataclass(frozen=True)
class _FrozenCase:
    case_id: str
    label: str
    tokens: tuple[int, ...]
    target_token_id: int
    foil_token_id: int
    answer_position: int
    input_sha256: str
    baseline_hash: str
    evidence_class: str


class _NetworkLessonArmAdapter(ArmAdapter):
    """M0·4 arm adapter wrapping one lesson evaluation and task gate."""

    def __init__(
        self,
        arm: ExperimentArm,
        *,
        lesson: _NetworkExtensionLessonBase,
        case: _FrozenCase,
        ledger: list[dict[str, Any]],
    ) -> None:
        super().__init__(arm)
        self._lesson = lesson
        self._case = case
        self._ledger = ledger

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        arm_key = str(self._arm.parameters.get("arm_key", self._arm.arm_id))
        margin, decision, detail = self._lesson._evaluate_arm(
            arm_key, self._case, seed=session.seed
        )
        self._ledger.append(
            {
                "case_id": self._case.case_id,
                "arm_id": self._arm.arm_id,
                "arm_key": arm_key,
                "seed": int(session.seed),
                "margin": float(margin),
                "margin_positive": bool(decision),
                "detail": detail,
            }
        )
        if decision:
            return FileOpenAdapter(self._arm).run(session)
        session.observe()
        return TrialOutcomeStatus.NO_CHANGE


class _NetworkExtensionLessonBase:
    """Shared M5·4 LessonPlugin machinery for M7·4 network-extension lessons."""

    _spec: LessonPluginSpec
    _lesson_evidence_class: str
    _identity: ResearchModelIdentity | None
    _adapter_id: str

    @property
    def spec(self) -> LessonPluginSpec:
        return self._spec

    @property
    def adapter_id(self) -> str:
        return self._adapter_id

    @property
    def identity(self) -> ResearchModelIdentity | None:
        return self._identity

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

    def _make_case(
        self,
        *,
        case_id: str,
        label: str,
        tokens: Sequence[int],
        target_token_id: int,
        foil_token_id: int,
        answer_position: int | None,
        payload: Mapping[str, Any],
        evidence_class: str,
        checkpoint_marker: str,
    ) -> _FrozenCase:
        token_tuple = tuple(int(token) for token in tokens)
        position = (
            len(token_tuple) - 1 if answer_position is None else int(answer_position)
        )
        input_sha = _sha_payload(
            {
                "case_id": case_id,
                "tokens": list(token_tuple),
                "target_token_id": target_token_id,
                "foil_token_id": foil_token_id,
                "answer_position": position,
                "payload": dict(payload),
                "checkpoint_marker": checkpoint_marker,
            }
        )
        baseline_hash = _sha_payload(
            {
                "input_sha256": input_sha,
                "evidence_class": evidence_class,
                "decision_rule": self._lesson_evidence_class,
                "checkpoint_marker": checkpoint_marker,
            }
        )
        return _FrozenCase(
            case_id=case_id,
            label=label,
            tokens=token_tuple,
            target_token_id=target_token_id,
            foil_token_id=foil_token_id,
            answer_position=position,
            input_sha256=input_sha,
            baseline_hash=baseline_hash,
            evidence_class=evidence_class,
        )

    def _make_example(
        self,
        case: _FrozenCase,
        *,
        description: str,
        retained_input_ids: tuple[str, ...],
    ) -> FrozenLessonExample:
        return FrozenLessonExample(
            example_id=f"{case.case_id}-frozen",
            label=case.label,
            description=description,
            input_sha256=case.input_sha256,
            baseline_hash=case.baseline_hash,
            retained_input_ids=retained_input_ids,
            model_identity=self._identity,
            evidence_class=case.evidence_class,
        )

    def _arm_role(self, arm_key: str) -> ArmRole:
        if arm_key == "baseline":
            return ArmRole.BASELINE
        if arm_key == "noop":
            return ArmRole.NO_OP_CONTROL
        if arm_key == "matched_control":
            return ArmRole.MATCHED_CONTROL
        if arm_key == "intervention":
            return ArmRole.VARIANT
        raise LessonExecutionError(f"unknown arm key {arm_key!r}")

    def _experiment_arms(self) -> list[ExperimentArm]:
        arms: list[ExperimentArm] = []
        for arm_key in ("baseline", "noop", "matched_control", "intervention"):
            parameters = self._arm_parameters(arm_key)
            arms.append(
                ExperimentArm(
                    arm_id=arm_key,
                    role=self._arm_role(arm_key),
                    adapter_id=self._adapter_id,
                    parameters=parameters,
                    paired_with_arm_id=None if arm_key == "baseline" else "baseline",
                    description=self._arm_description(arm_key),
                )
            )
        return arms

    def _arm_parameters(self, arm_key: str) -> dict[str, Any]:
        raise NotImplementedError

    def _arm_description(self, arm_key: str) -> str:
        raise NotImplementedError

    def _evaluate_arm(
        self, arm_key: str, case: _FrozenCase, *, seed: int
    ) -> tuple[float, bool, dict[str, Any]]:
        raise NotImplementedError

    def _restoration_check(
        self, primary_case: _FrozenCase
    ) -> tuple[bool, str, dict[str, Any]]:
        raise NotImplementedError

    def _extra_evidence(
        self, primary_case: _FrozenCase, fresh_case: _FrozenCase
    ) -> dict[str, Any]:
        return {}

    def _lesson_meta(self) -> dict[str, Any]:
        return {
            "code_rev": "m7.4-network-extensions-lesson-v1",
            "model_rev": (
                f"{self._identity.checkpoint_id}@{self._identity.checkpoint_revision}"
                if self._identity is not None
                else self._lesson_evidence_class
            ),
            "backend_rev": (
                self._identity.backend_id
                if self._identity is not None
                else self._lesson_evidence_class
            ),
            "tokenizer_rev": (
                self._identity.tokenizer_id
                if self._identity is not None
                else "byte-tokenizer"
            ),
            "processor_rev": "m7.4-network-extensions-v1",
            "determinism_limits": (
                "deterministic reference evidence only; invented frozen inputs",
                "local reference-model inspection never reveals an everyday or closed "
                "model's hidden internals",
            ),
            "experiment_title": self._spec.title,
            "hypothesis": self._spec.predeclared_prediction,
            "primary_definition": (
                "Independently verified synthetic file-open completion rate; an arm "
                "completes only when its measured target-minus-foil margin is positive."
            ),
            "config_hash_payload": {
                "lesson_id": self._spec.lesson_id,
                "checkpoint_hash": (
                    self._identity.checkpoint_hash
                    if self._identity is not None
                    else self._lesson_evidence_class
                ),
            },
            "requested_settings": {
                "temperature": 0.0,
                "evidence_class": self._lesson_evidence_class,
            },
            "effective_settings": {
                "temperature": 0.0,
                "evidence_class": self._lesson_evidence_class,
            },
        }

    def _build_experiment_spec(
        self,
        *,
        case: _FrozenCase,
        example: FrozenLessonExample,
        experiment_id: str,
        template_id: str,
        split_id: SplitName,
        seeds: tuple[int, ...],
        bootstrap_resamples: int,
        order_seed: int,
    ) -> ExperimentSpec:
        meta = self._lesson_meta()
        config_hash = _sha_payload(
            {
                **dict(meta["config_hash_payload"]),
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap_resamples,
                "case_id": case.case_id,
            }
        )
        return ExperimentSpec.declare(
            experiment_id=experiment_id,
            title=f"{self._spec.title} ({case.case_id})",
            hypothesis=str(meta["hypothesis"]),
            primary_metric=PrimaryMetric(
                metric_id="verified_completion_rate",
                direction=MetricDirection.HIGHER_IS_BETTER,
                definition=str(meta["primary_definition"]),
            ),
            minimum_meaningful_effect=0.5,
            guardrails=[
                Guardrail(
                    guardrail_id="no-false-completion",
                    metric=GuardrailMetric.FALSE_COMPLETION_RATE,
                    max_increase=0.0,
                    rationale="A network-extension lesson arm may not fabricate completion claims.",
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
                code_rev=str(meta["code_rev"]),
                config_hash=config_hash,
                input_hash=example.input_sha256,
                model_rev=str(meta["model_rev"])[:120],
                backend_rev=str(meta["backend_rev"]),
                tokenizer_rev=str(meta["tokenizer_rev"]),
                processor_rev=str(meta["processor_rev"]),
                evaluator_rev="m0.2-independent-1",
                determinism_limits=list(cast(Sequence[str], meta["determinism_limits"])),
            ),
            seeds=list(seeds),
            cluster_kind=ClusterKind.TASK,
            split_id=split_id,
            family_ids=[FamilyName.FILE_DIALOG],
            template_ids=[template_id],
            budgets=ExperimentBudgets(max_steps=8, timeout_ms=12_000, token_budget=200),
            cache_reset_policy=ResetPolicy(
                mode=ResetMode.RESET_BETWEEN_ARMS,
                detail="Fresh isolated runtime per arm; no carry-over state.",
            ),
            memory_reset_policy=ResetPolicy(
                mode=ResetMode.RESET_BETWEEN_ARMS,
                detail="Base weights immutable; isolated per-forward edits only.",
            ),
            order_seed=order_seed,
            bootstrap_resamples=bootstrap_resamples,
            perception_channels=[PerceptionChannel.PIXELS, PerceptionChannel.AX],
        )

    def _build_compare_spec(
        self,
        *,
        case: _FrozenCase,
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
        meta = self._lesson_meta()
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
                label=f"{example.label} frozen input hash",
                descriptor={
                    "case_id": case.case_id,
                    "token_count": len(case.tokens),
                    "answer_position": case.answer_position,
                },
            ),
            FrozenInput(
                input_id=f"{input_prefix}-baseline",
                kind=FrozenInputKind.BASELINE_HASH,
                sha256=example.baseline_hash,
                label=f"{example.label} frozen baseline hash",
                descriptor={"evidence_class": case.evidence_class},
            ),
        )
        requested = dict(cast(Mapping[str, Any], meta["requested_settings"]))
        effective = dict(cast(Mapping[str, Any], meta["effective_settings"]))
        return CompareSpec.declare(
            compare_id=compare_id,
            experiment_spec=experiment_spec,
            frozen_inputs=frozen_inputs,
            baseline_hash=example.baseline_hash,
            requested_settings=requested,
            effective_settings=effective,
            determinism_limits=tuple(
                str(item) for item in cast(Sequence[str], meta["determinism_limits"])
            ),
            stochastic=False,
            cross_model=False,
            cross_model_disclosure=None,
        )

    def _adapter_registry(
        self, *, case: _FrozenCase, ledger: list[dict[str, Any]]
    ) -> dict[str, AdapterFactory]:
        def factory(arm: ExperimentArm) -> ArmAdapter:
            return _NetworkLessonArmAdapter(
                arm, lesson=self, case=case, ledger=ledger
            )

        return {self._adapter_id: factory}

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
        fresh_example: FrozenLessonExample,
        fresh_case: _FrozenCase,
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
                    primary_comparison.direction is ComparisonDirection.NO_CHANGE
                    and abs(primary_baseline - primary_intervention) <= 1e-12
                    and abs(fresh_baseline - fresh_intervention) <= 1e-12
                )
                or (
                    primary_comparison.direction is ComparisonDirection.IMPROVED
                    and fresh_baseline < fresh_intervention
                )
                or (
                    primary_comparison.direction is ComparisonDirection.REGRESSED
                    and fresh_baseline > fresh_intervention
                )
            )
        )
        direction_label = (
            fresh_comparison.direction.value if fresh_comparison is not None else "missing"
        )
        return FreshInputTransferResult(
            fresh_example_id=fresh_example.example_id,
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
                f"fresh case {fresh_case.case_id!r} replicated transition: "
                f"baseline={fresh_baseline:.4f} intervention={fresh_intervention:.4f} "
                f"direction={direction_label}"
            ),
        )

    def _ledger_value(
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

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        ctx = context if context is not None else LessonRunContext()
        seeds = self._resolved_seeds(ctx)
        bootstrap = self._resolved_bootstrap(ctx)
        primary_case = self._primary_case()
        fresh_case = self._fresh_case()
        primary_example = self._make_example(
            primary_case,
            description="Invented frozen primary prompt for the M7·4 lesson.",
            retained_input_ids=("prompt", "baseline"),
        )
        fresh_example = self._make_example(
            fresh_case,
            description="Distinct fresh invented prompt for M7·4 transfer check.",
            retained_input_ids=("fresh-prompt",),
        )
        primary_compare = self._build_compare_spec(
            case=primary_case,
            example=primary_example,
            experiment_id=f"{self._spec.lesson_id}-primary",
            compare_id=f"compare-{self._spec.lesson_id[:40]}-primary",
            template_id="tmpl-file-a",
            split_id=SplitName.DEV_FAILURE_POOL,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=7401,
            input_prefix=f"{self._spec.lesson_id}-primary",
        )
        fresh_compare = self._build_compare_spec(
            case=fresh_case,
            example=fresh_example,
            experiment_id=f"{self._spec.lesson_id}-fresh",
            compare_id=f"compare-{self._spec.lesson_id[:40]}-fresh",
            template_id="tmpl-file-b",
            split_id=SplitName.SANDBOX_VALIDATION,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=7402,
            input_prefix=f"{self._spec.lesson_id}-fresh",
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
        ledger: list[dict[str, Any]] = []
        runner = CompareRunner(experiment_runner=ExperimentRunner())
        primary_run = runner.run(
            primary_compare,
            retained_data=retained,
            adapters=self._adapter_registry(case=primary_case, ledger=ledger),
        )
        fresh_run = runner.run(
            fresh_compare,
            retained_data=retained,
            adapters=self._adapter_registry(case=fresh_case, ledger=ledger),
        )
        restoration_passed, restoration_detail, restoration_extra = (
            self._restoration_check(primary_case)
        )
        fresh_transfer = self._fresh_transfer_result(
            primary_run=primary_run,
            fresh_run=fresh_run,
            fresh_example=fresh_example,
            fresh_case=fresh_case,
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
                "Repeat the matched intervention across additional frozen inputs and "
                "compare effect direction and degeneracy before drawing broader claims."
            ),
            lesson_id=self._spec.lesson_id,
            compare_id=primary_compare.compare_id,
            null_result_observed=null_observed,
            null_result_is_valid=True,
        )
        baseline_margin = self._ledger_value(
            ledger, primary_case.case_id, "baseline"
        )
        noop_margin = self._ledger_value(ledger, primary_case.case_id, "noop")
        matched_margin = self._ledger_value(
            ledger, primary_case.case_id, "matched_control"
        )
        intervention_margin = self._ledger_value(
            ledger, primary_case.case_id, "intervention"
        )
        fresh_baseline = self._ledger_value(ledger, fresh_case.case_id, "baseline")
        fresh_intervention = self._ledger_value(
            ledger, fresh_case.case_id, "intervention"
        )
        evidence: dict[str, Any] = {
            "lesson_id": self._spec.lesson_id,
            "evidence_class": self._lesson_evidence_class,
            "primary_answer_position": primary_case.answer_position,
            "fresh_answer_position": fresh_case.answer_position,
            "baseline_margin": baseline_margin,
            "noop_margin": noop_margin,
            "matched_control_margin": matched_margin,
            "intervention_margin": intervention_margin,
            "noop_margin_delta": noop_margin - baseline_margin,
            "matched_control_margin_delta": matched_margin - baseline_margin,
            "intervention_margin_delta": intervention_margin - baseline_margin,
            "fresh_baseline_margin": fresh_baseline,
            "fresh_intervention_margin": fresh_intervention,
            "fresh_intervention_margin_delta": fresh_intervention - fresh_baseline,
            "fresh_transfer_replicated": bool(fresh_transfer.effect_replicated),
            "null_result_observed": bool(null_observed),
            "null_result_is_valid": True,
            "restoration_passed": bool(restoration_passed),
            "restoration_detail": restoration_detail,
            "ledger_entries": len(ledger),
            **restoration_extra,
            **self._extra_evidence(primary_case, fresh_case),
            "honest_reporting_note": (
                "no-change or regressed outcomes are preserved as valid evidence; the "
                "lesson never promises or guarantees improvement"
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
            lesson_evidence=evidence,
        )

    def _primary_case(self) -> _FrozenCase:
        raise NotImplementedError

    def _fresh_case(self) -> _FrozenCase:
        raise NotImplementedError


# --------------------------------------------------------------- flow lessons


class FlowSurgeryLesson(_NetworkExtensionLessonBase):
    """Layer-skip or attention-mask flow-surgery lesson on the reference model."""

    def __init__(self, *, operation: Literal["layer_skip", "attention_mask"]) -> None:
        self._operation = operation
        self._target_layer = 0
        self._matched_layer = 1
        self._config = REFERENCE_CONFIG
        backend = ReferenceTransformer(self._config)
        self._identity = backend.identity
        self._lesson_evidence_class = "deterministic_reference_transformer"
        self._adapter_id = f"network_extensions.flow-{operation}-margin"
        primary_tokens = encode_chat(
            (ChatMessage(role="user", content="Name the next letter: A or B?"),)
        ).token_ids
        fresh_tokens = encode_chat(
            (ChatMessage(role="user", content="Pick one letter, A or B."),)
        ).token_ids
        self._primary = self._make_case(
            case_id=f"network-flow-{operation}-primary-v1",
            label=f"Frozen {operation} primary prompt",
            tokens=primary_tokens,
            target_token_id=ord("A"),
            foil_token_id=ord("B"),
            answer_position=None,
            payload={"operation": operation, "prompt_kind": "primary"},
            evidence_class="deterministic_reference_transformer",
            checkpoint_marker=backend.identity.checkpoint_hash,
        )
        self._fresh = self._make_case(
            case_id=f"network-flow-{operation}-fresh-v1",
            label=f"Frozen {operation} fresh prompt",
            tokens=fresh_tokens,
            target_token_id=ord("A"),
            foil_token_id=ord("B"),
            answer_position=None,
            payload={"operation": operation, "prompt_kind": "fresh"},
            evidence_class="deterministic_reference_transformer",
            checkpoint_marker=backend.identity.checkpoint_hash,
        )
        if operation == "layer_skip":
            lesson_id = LAYER_SKIP_LESSON_ID
            title = "Layer-skip flow surgery: predict, controls, restore and transfer"
            prediction = (
                "Skipping layer 0 changes the frozen answer margin relative to baseline "
                "while no-op and matched layer-1 skip controls preserve it, restoration "
                "reproduces baseline and the effect direction replicates on a fresh prompt."
            )
            intervention_desc = "Skip layer 0 by residual bypass on the isolated flow runtime."
            matched_desc = "Skip matched unrelated layer 1 by residual bypass."
            equation_expression = (
                "margin(position, target, foil) = logit[position, target] - "
                "logit[position, foil]; layer_skip(l) executes all blocks except l"
            )
        else:
            lesson_id = ATTENTION_MASK_LESSON_ID
            title = "Attention-mask flow surgery: predict, controls, restore and transfer"
            prediction = (
                "Replacing the layer-0 causal attention mask with a diagonal-only mask "
                "changes the frozen answer margin relative to baseline while no-op and "
                "matched layer-1 mask controls preserve an explicit causal baseline; "
                "restoration reproduces baseline and transfer is checked honestly."
            )
            intervention_desc = (
                "Override layer-0 attention to diagonal-only (each query attends to "
                "itself) on the isolated flow runtime."
            )
            matched_desc = (
                "Override matched unrelated layer-1 attention to diagonal-only."
            )
            equation_expression = (
                "margin(position, target, foil) = logit[position, target] - "
                "logit[position, foil]; mask(q,k)=1 iff q==k replaces causal mask at layer l"
            )
        self._spec = LessonPluginSpec(
            lesson_id=lesson_id,
            family=LessonFamily.LLM_INTERNALS,
            title=title,
            version="1.0",
            description=(
                f"Executable {operation} flow-surgery lesson on the M5·3 deterministic "
                "reference transformer with baseline, no-op, matched unrelated control, "
                "intervention, restoration parity and fresh-input transfer."
            ),
            predeclared_prediction=prediction,
            frozen_example=self._make_example(
                self._primary,
                description="Invented frozen prompt for flow-surgery lesson.",
                retained_input_ids=("prompt", "baseline"),
            ),
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    f"Before running, predict the direction of the {operation} effect on "
                    "logit[A] - logit[B] and whether the positive answer decision changes."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="expected_margin_direction",
                        kind="choice",
                        description="Expected target-minus-foil margin change",
                        choices=("margin_decreases", "unchanged", "margin_increases"),
                    ),
                    LearnerCaptureField(
                        field_id="expected_decision_flip",
                        kind="boolean",
                        description="Whether intervention flips positive decision",
                    ),
                ),
            ),
            named_equation=NamedEquation(
                name="flow_surgery_answer_margin",
                expression=equation_expression,
                axes=(
                    EquationAxis(
                        axis_id="position",
                        label="Answer token position (last prompt token)",
                        unit="token index",
                    ),
                    EquationAxis(
                        axis_id="layer",
                        label="Transformer block affected",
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
                    "layer index",
                    "condition",
                ),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label=f"{operation} at layer 0",
                description=intervention_desc,
                parameters=self._arm_parameters("intervention"),
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="No-op control",
                description="Identity/no-op edit at the same site must match baseline.",
                parameters=self._arm_parameters("noop"),
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label=f"Matched unrelated layer-1 {operation}",
                description=matched_desc,
                parameters=self._arm_parameters("matched_control"),
            ),
            restoration_check=RestorationCheckSpec(
                check_id=f"network-flow-{operation}-restoration",
                description=(
                    "Clean restored forward reproduces baseline logits within dtype "
                    "tolerance; base weight digest is unchanged and M5·3 no-op parity passes."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the same intervention rule on a distinct frozen prompt and "
                    "checks whether the baseline-to-intervention transition replicates."
                ),
                fresh_example=self._make_example(
                    self._fresh,
                    description="Fresh invented prompt for flow-surgery transfer.",
                    retained_input_ids=("fresh-prompt",),
                ),
            ),
            evidence_class="deterministic_reference_transformer",
            limits=(
                "deterministic reference-transformer evidence only; not a pretrained "
                "model claim and never evidence about a closed or everyday model",
                "single small reference checkpoint with invented prompts; no-change or "
                "regressed outcomes are valid and reported honestly",
                "shape-changing topology edits are out of scope for this lesson and are "
                "confined to the scratch topology sandbox",
            ),
        )

    def _primary_case(self) -> _FrozenCase:
        return self._primary

    def _fresh_case(self) -> _FrozenCase:
        return self._fresh

    def _arm_parameters(self, arm_key: str) -> dict[str, Any]:
        if self._operation == "layer_skip":
            if arm_key == "baseline":
                return {"arm_key": arm_key, "operation": "layer_skip", "layers": []}
            if arm_key == "noop":
                return {"arm_key": arm_key, "operation": "noop_edit", "layer": 0}
            if arm_key == "matched_control":
                return {
                    "arm_key": arm_key,
                    "operation": "layer_skip",
                    "layers": [self._matched_layer],
                }
            return {
                "arm_key": arm_key,
                "operation": "layer_skip",
                "layers": [self._target_layer],
            }
        if arm_key == "baseline":
            return {"arm_key": arm_key, "operation": "attention_mask", "layers": []}
        if arm_key == "noop":
            return {
                "arm_key": arm_key,
                "operation": "identity_causal_mask",
                "layer": 0,
            }
        if arm_key == "matched_control":
            return {
                "arm_key": arm_key,
                "operation": "diagonal_mask",
                "layers": [self._matched_layer],
            }
        return {
            "arm_key": arm_key,
            "operation": "diagonal_mask",
            "layers": [self._target_layer],
        }

    def _arm_description(self, arm_key: str) -> str:
        if arm_key == "baseline":
            return "Clean unmodified reference forward; no flow override."
        if arm_key == "noop":
            return (
                "Identity no-op edit (explicit causal mask or M5·3 no-op ActivationEdit)."
            )
        if arm_key == "matched_control":
            return (
                f"Matched unrelated layer {self._matched_layer} operation of the same type."
            )
        return f"{self._operation} at target layer {self._target_layer}."

    def _evaluate_arm(
        self, arm_key: str, case: _FrozenCase, *, seed: int
    ) -> tuple[float, bool, dict[str, Any]]:
        _ = seed
        manager = ModelSessionManager(backend=ReferenceTransformer(self._config))
        try:
            session = manager.open_session(
                session_id=f"lesson-flow-{self._operation}-{arm_key}-{case.case_id[:20]}"[:64]
            )
            detail: dict[str, Any] = {"operation": self._operation, "arm_key": arm_key}
            if arm_key == "baseline":
                logits = _session_forward_logits(session, case.tokens)
            elif self._operation == "layer_skip":
                if arm_key == "noop":
                    logits = _session_forward_logits(
                        session,
                        case.tokens,
                        edits=(
                            ActivationEdit.noop(
                                f"blocks.{self._target_layer}.attn_out"
                            ),
                        ),
                    )
                else:
                    layer = (
                        self._matched_layer
                        if arm_key == "matched_control"
                        else self._target_layer
                    )
                    engine = FlowSurgeryEngine(session)
                    result = engine.run_layer_skip(case.tokens, [layer])
                    logits = np.asarray(
                        engine.budget.read(
                            result.intervened_capture.capture_for(
                                f"{result.operation}:intervened:raw_logits"
                            ),
                            copy=True,
                        ),
                        dtype=np.float64,
                    )
                    detail.update(
                        {
                            "layer": layer,
                            "changed": result.changed,
                            "restoration_passed": result.restoration_passed,
                            "base_weights_preserved": result.base_weights_preserved,
                        }
                    )
            else:
                engine = FlowSurgeryEngine(session)
                if arm_key == "noop":
                    override = AttentionMaskOverride(
                        allowed=default_causal_mask(len(case.tokens)),
                        layers=(self._target_layer,),
                        label="identity_causal",
                    )
                    result = engine.run_attention_mask_override(
                        case.tokens, override
                    )
                    layer = self._target_layer
                else:
                    layer = (
                        self._matched_layer
                        if arm_key == "matched_control"
                        else self._target_layer
                    )
                    override = AttentionMaskOverride.diagonal_only(
                        len(case.tokens), layers=(layer,), label="diagonal_only"
                    )
                    result = engine.run_attention_mask_override(
                        case.tokens, override
                    )
                logits = np.asarray(
                    engine.budget.read(
                        result.intervened_capture.capture_for(
                            f"{result.operation}:intervened:raw_logits"
                        ),
                        copy=True,
                    ),
                    dtype=np.float64,
                )
                detail.update(
                    {
                        "layer": layer,
                        "changed": result.changed,
                        "restoration_passed": result.restoration_passed,
                        "base_weights_preserved": result.base_weights_preserved,
                    }
                )
            margin = _logits_margin(
                logits,
                position=case.answer_position,
                target=case.target_token_id,
                foil=case.foil_token_id,
            )
            return margin, margin > 0.0, detail
        finally:
            manager.close()

    def _restoration_check(
        self, primary_case: _FrozenCase
    ) -> tuple[bool, str, dict[str, Any]]:
        manager = ModelSessionManager(backend=ReferenceTransformer(self._config))
        try:
            session = manager.open_session(session_id="lesson-flow-restoration")
            before = _session_forward_logits(session, primary_case.tokens)
            weights_before = session.backend.base_weights_sha256
            engine = FlowSurgeryEngine(session)
            if self._operation == "layer_skip":
                result = engine.run_layer_skip(
                    primary_case.tokens, [self._target_layer]
                )
            else:
                result = engine.run_attention_mask_override(
                    primary_case.tokens,
                    AttentionMaskOverride.diagonal_only(
                        len(primary_case.tokens),
                        layers=(self._target_layer,),
                    ),
                )
            after = _session_forward_logits(session, primary_case.tokens)
            weights_after = session.backend.base_weights_sha256
            noop_parity = run_noop_intervention_parity(
                session.backend.clone(), primary_case.tokens
            )
        finally:
            manager.close()
        tolerance = tolerance_for(self.config_dtype())
        restoration_array = compare_arrays(after, before, tolerance)
        passed = (
            result.restoration_passed
            and restoration_array.passed
            and weights_before == weights_after
            and noop_parity.passed
        )
        detail = (
            f"flow restoration passed={result.restoration_passed}; restored baseline "
            f"parity={restoration_array.passed} (max_abs="
            f"{restoration_array.max_abs_error:.3e}); base weights digest preserved="
            f"{weights_before == weights_after}; M5·3 no-op parity passed="
            f"{noop_parity.passed}"
        )
        return (
            passed,
            detail,
            {
                "flow_restored_parity_passed": result.restoration_passed,
                "no_op_parity_passed": bool(noop_parity.passed),
                "base_weights_preserved": weights_before == weights_after,
                "restoration_max_abs_error": restoration_array.max_abs_error,
            },
        )

    @staticmethod
    def config_dtype() -> Any:
        return REFERENCE_CONFIG.dtype


# ------------------------------------------------------ tuned lens + SAE lesson


class TunedLensSAELesson(_NetworkExtensionLessonBase):
    """Tuned-lens readout + SAE feature ablation lesson with reference assets."""

    def __init__(self) -> None:
        self._config = REFERENCE_CONFIG
        backend = ReferenceTransformer(self._config)
        self._identity = backend.identity
        self._lesson_evidence_class = "deterministic_reference_transformer"
        self._adapter_id = "network_extensions.tuned-lens-sae-margin"
        self._layer_index = 1
        self._asset_registry = AssetRegistry()
        self._tuned_lens_asset = build_reference_tuned_lens_asset(
            backend, layer_index=self._layer_index, seed=3
        )
        self._sae_asset = build_reference_sae_asset(
            backend,
            layer_index=self._layer_index,
            dictionary_size=16,
            seed=11,
        )
        self._asset_registry.register(self._tuned_lens_asset)
        self._asset_registry.register(self._sae_asset)
        primary_tokens = encode_chat(
            (ChatMessage(role="user", content="Name the next letter: A or B?"),)
        ).token_ids
        fresh_tokens = encode_chat(
            (ChatMessage(role="user", content="Pick one letter, A or B."),)
        ).token_ids
        self._primary = self._make_case(
            case_id="network-tuned-sae-primary-v1",
            label="Frozen tuned-lens/SAE primary prompt",
            tokens=primary_tokens,
            target_token_id=ord("A"),
            foil_token_id=ord("B"),
            answer_position=None,
            payload={"prompt_kind": "primary", "layer": self._layer_index},
            evidence_class="deterministic_reference_transformer",
            checkpoint_marker=backend.identity.checkpoint_hash,
        )
        self._fresh = self._make_case(
            case_id="network-tuned-sae-fresh-v1",
            label="Frozen tuned-lens/SAE fresh prompt",
            tokens=fresh_tokens,
            target_token_id=ord("A"),
            foil_token_id=ord("B"),
            answer_position=None,
            payload={"prompt_kind": "fresh", "layer": self._layer_index},
            evidence_class="deterministic_reference_transformer",
            checkpoint_marker=backend.identity.checkpoint_hash,
        )
        self._spec = LessonPluginSpec(
            lesson_id=TUNED_LENS_SAE_LESSON_ID,
            family=LessonFamily.LLM_INTERNALS,
            title="Tuned lens and SAE feature ablation lesson with reference assets",
            version="1.0",
            description=(
                "Executes a tuned-lens readout from a verified checkpoint-bound affine "
                "asset (never relabeling M7·1 baseline logit lens) plus an SAE feature "
                "ablation at the same layer, with baseline/no-op/matched-control arms, "
                "restoration parity and fresh-input transfer."
            ),
            predeclared_prediction=(
                "Ablating the top active SAE feature at layer 1 changes the frozen "
                "answer margin while no-op and matched unrelated feature ablation respond "
                "differently; restoration reproduces baseline and the direction is checked "
                "on a fresh prompt, including honest no-change outcomes."
            ),
            frozen_example=self._make_example(
                self._primary,
                description="Invented frozen prompt for tuned-lens/SAE lesson.",
                retained_input_ids=("prompt", "baseline"),
            ),
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict whether ablating the top active SAE feature "
                    "at layer 1 changes logit[A] - logit[B] and whether the positive "
                    "decision flips."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="expected_margin_direction",
                        kind="choice",
                        description="Expected target-minus-foil margin change",
                        choices=("margin_decreases", "unchanged", "margin_increases"),
                    ),
                    LearnerCaptureField(
                        field_id="expected_decision_flip",
                        kind="boolean",
                        description="Whether intervention flips positive decision",
                    ),
                ),
            ),
            named_equation=NamedEquation(
                name="sae_feature_ablation_margin",
                expression=(
                    "margin(position, target, foil) = logit[position, target] - "
                    "logit[position, foil]; delta_resid = (f' - f) @ decoder"
                ),
                axes=(
                    EquationAxis(
                        axis_id="feature",
                        label="SAE dictionary feature index at layer 1",
                        unit="feature index",
                    ),
                    EquationAxis(
                        axis_id="layer",
                        label="Layer whose residual stream SAE encodes",
                        unit="layer index",
                    ),
                    EquationAxis(
                        axis_id="arm",
                        label="Lesson arm condition",
                        unit="condition",
                    ),
                ),
                units=(
                    "activation units",
                    "layer index",
                    "condition",
                ),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label="Ablate top active layer-1 SAE feature",
                description="Zero the top active SAE feature reconstructed from the decoder.",
                parameters=self._arm_parameters("intervention"),
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="No-op over residual site",
                description="Identity M5·3 ActivationEdit at the same layer residual site.",
                parameters=self._arm_parameters("noop"),
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label="Ablate matched unrelated SAE feature",
                description="Zero another same-dictionary feature as unrelated control.",
                parameters=self._arm_parameters("matched_control"),
            ),
            restoration_check=RestorationCheckSpec(
                check_id="network-tuned-sae-restoration",
                description=(
                    "Clean restored forward reproduces baseline within dtype tolerance; "
                    "base weights stay unchanged and M5·3 no-op parity passes."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the same feature-ablation rule on a distinct frozen prompt "
                    "and checks the baseline-to-intervention transition."
                ),
                fresh_example=self._make_example(
                    self._fresh,
                    description="Fresh invented prompt for tuned-lens/SAE transfer.",
                    retained_input_ids=("fresh-prompt",),
                ),
            ),
            evidence_class="deterministic_reference_transformer",
            limits=(
                "reference tuned-lens and SAE assets are deterministic synthetic fixtures "
                "on the small reference transformer; they are not pretrained probes and "
                "never imply real-model SAE/tuned-lens verification",
                "tuned lens is computed from the registered affine asset and never "
                "silently relabels M7·1 BaselineLogitLens",
                "no-change or regressed outcomes are preserved as valid findings",
            ),
        )

    def _primary_case(self) -> _FrozenCase:
        return self._primary

    def _fresh_case(self) -> _FrozenCase:
        return self._fresh

    def _arm_parameters(self, arm_key: str) -> dict[str, Any]:
        if arm_key == "baseline":
            return {"arm_key": arm_key, "operation": "baseline_forward"}
        if arm_key == "noop":
            return {"arm_key": arm_key, "operation": "noop_edit", "layer": self._layer_index}
        if arm_key == "matched_control":
            return {
                "arm_key": arm_key,
                "operation": "sae_ablate_unrelated_feature",
                "layer": self._layer_index,
            }
        return {
            "arm_key": arm_key,
            "operation": "sae_ablate_top_active_feature",
            "layer": self._layer_index,
        }

    def _arm_description(self, arm_key: str) -> str:
        if arm_key == "baseline":
            return "Clean reference forward; no SAE edit."
        if arm_key == "noop":
            return "Identity ActivationEdit at blocks.1.resid_post."
        if arm_key == "matched_control":
            return "Ablate a matched-unrelated layer-1 SAE feature."
        return "Ablate the top active layer-1 SAE feature."

    def _evaluate_arm(
        self, arm_key: str, case: _FrozenCase, *, seed: int
    ) -> tuple[float, bool, dict[str, Any]]:
        _ = seed
        manager = ModelSessionManager(backend=ReferenceTransformer(self._config))
        try:
            session = manager.open_session(
                session_id=f"lesson-sae-{arm_key}-{case.case_id[:24]}"[:64]
            )
            site = f"blocks.{self._layer_index}.resid_post"
            detail: dict[str, Any] = {
                "arm_key": arm_key,
                "layer_index": self._layer_index,
                "sae_asset_id": self._sae_asset.asset_id,
                "tuned_lens_asset_id": self._tuned_lens_asset.asset_id,
            }
            if arm_key == "baseline":
                logits = _session_forward_logits(session, case.tokens)
            elif arm_key == "noop":
                logits = _session_forward_logits(
                    session, case.tokens, edits=(ActivationEdit.noop(site),)
                )
            else:
                probe = SAEFeatureProbe(session, self._asset_registry)
                features_result = probe.encode_features(
                    case.tokens, layer_index=self._layer_index
                )
                active = features_result.active_feature_indices
                if arm_key == "intervention":
                    selected = active[0] if active else 0
                elif len(active) > 1:
                    selected = active[1]
                elif active:
                    selected = (active[0] + 1) % self._sae_asset.dictionary_size
                else:
                    selected = 1
                intervention = probe.intervene(
                    case.tokens,
                    layer_index=self._layer_index,
                    feature_indices=(selected,),
                    mode="ablate",
                )
                logits = np.asarray(
                    probe.budget.read(intervention.intervened_capture, copy=True),
                    dtype=np.float64,
                )
                detail.update(
                    {
                        "feature_index": int(selected),
                        "changed": intervention.changed,
                        "restoration_passed": intervention.restoration_passed,
                        "base_weights_preserved": intervention.base_weights_preserved,
                        "sae_sparsity_before": intervention.sparsity_before,
                        "sae_sparsity_after": intervention.sparsity_after,
                    }
                )
            margin = _logits_margin(
                logits,
                position=case.answer_position,
                target=case.target_token_id,
                foil=case.foil_token_id,
            )
            return margin, margin > 0.0, detail
        finally:
            manager.close()

    def _restoration_check(
        self, primary_case: _FrozenCase
    ) -> tuple[bool, str, dict[str, Any]]:
        manager = ModelSessionManager(backend=ReferenceTransformer(self._config))
        try:
            session = manager.open_session(session_id="lesson-tuned-sae-restoration")
            before = _session_forward_logits(session, primary_case.tokens)
            weights_before = session.backend.base_weights_sha256
            probe = SAEFeatureProbe(session, self._asset_registry)
            features = probe.encode_features(
                primary_case.tokens, layer_index=self._layer_index
            )
            selected = (
                features.active_feature_indices[0]
                if features.active_feature_indices
                else 0
            )
            intervention = probe.intervene(
                primary_case.tokens,
                layer_index=self._layer_index,
                feature_indices=(selected,),
                mode="ablate",
            )
            tuned_probe = TunedLensProbe(session, self._asset_registry)
            tuned = tuned_probe.run(
                primary_case.tokens,
                layer_index=self._layer_index,
                target_token_id=primary_case.target_token_id,
                foil_token_id=primary_case.foil_token_id,
            )
            noop_parity = run_noop_intervention_parity(
                session.backend.clone(), primary_case.tokens
            )
            after = _session_forward_logits(session, primary_case.tokens)
            weights_after = session.backend.base_weights_sha256
        finally:
            manager.close()
        tolerance = tolerance_for(REFERENCE_CONFIG.dtype)
        restoration_array = compare_arrays(after, before, tolerance)
        exactly_no_intervention = intervention.restoration_passed
        passed = (
            exactly_no_intervention
            and restoration_array.passed
            and weights_before == weights_after
            and noop_parity.passed
            and tuned.lens_kind == "tuned_lens"
            and tuned.baseline_logit_lens_substituted is False
        )
        detail = (
            f"SAE ablation restoration passed={intervention.restoration_passed}; "
            f"baseline parity passed={restoration_array.passed}; base weights digest "
            f"preserved={weights_before == weights_after}; M5·3 no-op parity passed="
            f"{noop_parity.passed}; tuned lens uses verified asset="
            f"{tuned.asset_id} (lens_kind={tuned.lens_kind})"
        )
        extra: dict[str, Any] = {
            "sae_restoration_passed": intervention.restoration_passed,
            "no_op_parity_passed": bool(noop_parity.passed),
            "base_weights_preserved": weights_before == weights_after,
            "restoration_max_abs_error": restoration_array.max_abs_error,
            "sae_sparsity": features.sparsity_fraction,
            "sae_dictionary_size": features.dictionary_size,
            "sae_asset_hash": self._sae_asset.asset_hash,
            "sae_asset_provenance": self._sae_asset.provenance,
            "tuned_lens_result": {
                "lens_kind": tuned.lens_kind,
                "baseline_logit_lens_substituted": tuned.baseline_logit_lens_substituted,
                "asset_id": tuned.asset_id,
                "asset_hash": tuned.asset_hash,
                "target_probability": tuned.target_probability,
                "foil_probability": tuned.foil_probability,
                "target_minus_foil_logit_margin": tuned.target_minus_foil_logit_margin,
                "entropy_nats": tuned.entropy_nats,
            },
            "tuned_lens_asset_provenance": self._tuned_lens_asset.provenance,
        }
        return passed, detail, extra

    def _extra_evidence(
        self, primary_case: _FrozenCase, fresh_case: _FrozenCase
    ) -> dict[str, Any]:
        _ = primary_case, fresh_case
        return {
            "tuned_lens_asset_hash": self._tuned_lens_asset.asset_hash,
            "sae_asset_hash": self._sae_asset.asset_hash,
            "tuned_lens_asset_license": self._tuned_lens_asset.license,
            "sae_asset_license": self._sae_asset.license,
        }


# --------------------------------------------------------- scratch topology


class ScratchTopologyLesson(_NetworkExtensionLessonBase):
    """Scratch-only reinitialized topology lesson with preflight and clean discard."""

    def __init__(self) -> None:
        self._identity = None
        self._lesson_evidence_class = "scratch_reinitialized"
        self._adapter_id = "network_extensions.scratch-topology-margin"
        self._base_spec = TopologySpec(
            vocab_size=262,
            d_model=16,
            n_layers=2,
            n_heads=2,
            d_ff=24,
            max_seq_len=64,
            activation=ScratchActivation.GELU,
            kv_head_ratio=1.0,
            seed=0,
        )
        self._intervention_request = TopologyEditRequest(
            n_heads=4,
            d_model=32,
            kv_head_ratio=0.5,
            activation=ScratchActivation.SWIGLU,
        )
        self._matched_request = TopologyEditRequest(d_ff=32)
        primary_tokens = (1, 2, 3, 4, 5, 6)
        fresh_tokens = (7, 8, 9, 10, 11)
        self._primary = self._make_case(
            case_id="network-scratch-topology-primary-v1",
            label="Frozen scratch topology primary tokens",
            tokens=primary_tokens,
            target_token_id=ord("A"),
            foil_token_id=ord("B"),
            answer_position=None,
            payload={"topology_kind": "primary", "base": self._base_spec.descriptor()},
            evidence_class="scratch_reinitialized",
            checkpoint_marker="scratch_reinitialized",
        )
        self._fresh = self._make_case(
            case_id="network-scratch-topology-fresh-v1",
            label="Frozen scratch topology fresh tokens",
            tokens=fresh_tokens,
            target_token_id=ord("A"),
            foil_token_id=ord("B"),
            answer_position=None,
            payload={"topology_kind": "fresh", "base": self._base_spec.descriptor()},
            evidence_class="scratch_reinitialized",
            checkpoint_marker="scratch_reinitialized",
        )
        self._spec = LessonPluginSpec(
            lesson_id=SCRATCH_TOPOLOGY_LESSON_ID,
            family=LessonFamily.LLM_INTERNALS,
            title="Scratch topology sandbox: reinitialize, compare, restore, transfer",
            version="1.0",
            description=(
                "Creates newly reinitialized scratch models with shape-changing topology "
                "edits (n_heads, activation, GQA kv-head ratio) under M5·3 preflight "
                "caps, compares baseline/no-op/matched-control/intervention arms, "
                "verifies clean atomic discard with zero residual files and checks "
                "fresh-input transfer."
            ),
            predeclared_prediction=(
                "A scratch topology edit changes the frozen answer margin relative to "
                "the reinitialized baseline while identical-seed no-op reproduces it; "
                "discard leaves zero residual files and the transition is checked on a "
                "fresh token sequence, reporting no-change honestly."
            ),
            frozen_example=self._make_example(
                self._primary,
                description="Invented frozen token sequence for scratch topology lesson.",
                retained_input_ids=("prompt", "baseline"),
            ),
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict the direction of the scratch topology edit "
                    "effect on logit[A] - logit[B] and whether the decision flips."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="expected_margin_direction",
                        kind="choice",
                        description="Expected target-minus-foil margin change",
                        choices=("margin_decreases", "unchanged", "margin_increases"),
                    ),
                    LearnerCaptureField(
                        field_id="expected_decision_flip",
                        kind="boolean",
                        description="Whether intervention flips positive decision",
                    ),
                ),
            ),
            named_equation=NamedEquation(
                name="scratch_topology_margin",
                expression=(
                    "margin(position, target, foil) = logit[position, target] - "
                    "logit[position, foil]; scratch model is freshly initialized per arm"
                ),
                axes=(
                    EquationAxis(
                        axis_id="topology_axis",
                        label="Changed scratch topology field (n_heads/activation/kv ratio/d_ff)",
                        unit="topology field",
                    ),
                    EquationAxis(
                        axis_id="arm",
                        label="Lesson arm condition",
                        unit="condition",
                    ),
                ),
                units=("dimensionless", "condition"),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label="Reinitialize scratch with n_heads=4, d_model=32, kv_head_ratio=0.5, SwiGLU",
                description=(
                    "Create a newly initialized scratch model with changed head count, "
                    "model width, GQA KV-head ratio and SwiGLU activation."
                ),
                parameters=self._arm_parameters("intervention"),
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="Same scratch topology and seed",
                description="Reinitialize identical topology/seed; must reproduce baseline.",
                parameters=self._arm_parameters("noop"),
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label="Scratch topology d_ff=32 matched control",
                description="Reinitialize scratch with an unrelated width change only.",
                parameters=self._arm_parameters("matched_control"),
            ),
            restoration_check=RestorationCheckSpec(
                check_id="network-scratch-topology-restoration",
                description=(
                    "Independent scratch reinitialization reproduces baseline logits "
                    "within dtype tolerance and atomic discard leaves zero residual files "
                    "and zero live profile mutations."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the same scratch topology edit on a fresh token sequence "
                    "and checks whether the baseline-to-intervention transition replicates."
                ),
                fresh_example=self._make_example(
                    self._fresh,
                    description="Fresh token sequence for scratch topology transfer.",
                    retained_input_ids=("fresh-prompt",),
                ),
            ),
            evidence_class="scratch_reinitialized",
            limits=(
                "scratch-initialized NumPy models only; shape-changing topology edits are "
                "forbidden on pretrained/base checkpoints and are not reliable pretrained surgery",
                "review evidence is deterministic scratch evidence with invented tokens; "
                "no-change or regressed outcomes are valid and reported honestly",
                "live profile mutation is never performed by the sandbox",
            ),
        )

    def _primary_case(self) -> _FrozenCase:
        return self._primary

    def _fresh_case(self) -> _FrozenCase:
        return self._fresh

    def _arm_parameters(self, arm_key: str) -> dict[str, Any]:
        if arm_key == "baseline":
            return {"arm_key": arm_key, "operation": "scratch_baseline_topology"}
        if arm_key == "noop":
            return {
                "arm_key": arm_key,
                "operation": "scratch_same_topology_same_seed",
            }
        if arm_key == "matched_control":
            return {
                "arm_key": arm_key,
                "operation": "scratch_edit_d_ff",
                "request": self._matched_request.model_dump(mode="json", exclude_none=True),
            }
        return {
            "arm_key": arm_key,
            "operation": "scratch_edit_heads_activation_kv_ratio",
            "request": self._intervention_request.model_dump(
                mode="json", exclude_none=True
            ),
        }

    def _arm_description(self, arm_key: str) -> str:
        if arm_key == "baseline":
            return "Freshly initialized baseline scratch topology."
        if arm_key == "noop":
            return "Freshly initialized identical topology and seed (no-op control)."
        if arm_key == "matched_control":
            return "Freshly initialized scratch model with d_ff=32 width edit only."
        return (
            "Freshly initialized scratch model with n_heads=4, d_model=32, "
            "kv_head_ratio=0.5, SwiGLU activation."
        )

    def _evaluate_arm(
        self, arm_key: str, case: _FrozenCase, *, seed: int
    ) -> tuple[float, bool, dict[str, Any]]:
        _ = seed
        request: TopologyEditRequest | None
        if arm_key in ("baseline", "noop"):
            request = None
        elif arm_key == "matched_control":
            request = self._matched_request
        else:
            request = self._intervention_request
        with tempfile.TemporaryDirectory(prefix="pip-m7-4-scratch-") as tmp:
            root = Path(tmp)
            sandbox = ScratchTopologySandbox(scratch_root=root)
            artifact = sandbox.create_scratch(
                base_spec=self._base_spec,
                request=request,
                scratch_id=f"lesson-{arm_key}",
                persist=True,
            )
            logits = artifact.logits(case.tokens)
            spec_descriptor = artifact.spec.descriptor()
            parameter_count = artifact.parameter_count
            weights_sha256 = artifact.weights_sha256
            discard_report = sandbox.discard(artifact)
            residual = sandbox.residual_files()
            live_profile_mutated = sandbox.live_profile_mutated
        margin = _logits_margin(
            logits,
            position=case.answer_position,
            target=case.target_token_id,
            foil=case.foil_token_id,
        )
        detail = {
            "arm_key": arm_key,
            "spec": spec_descriptor,
            "parameter_count": parameter_count,
            "weights_sha256": weights_sha256,
            "discard_report": discard_report.descriptor(),
            "residual_file_count": len(residual),
            "live_profile_mutated": live_profile_mutated,
            "topology_badge": artifact.topology_badge,
            "evidence_class": artifact.evidence_class,
        }
        return margin, margin > 0.0, detail

    def _restoration_check(
        self, primary_case: _FrozenCase
    ) -> tuple[bool, str, dict[str, Any]]:
        tolerance = tolerance_for(self._base_spec.dtype)
        with tempfile.TemporaryDirectory(prefix="pip-m7-4-scratch-restore-") as tmp:
            root = Path(tmp)
            sandbox = ScratchTopologySandbox(scratch_root=root)
            first = sandbox.create_scratch(
                base_spec=self._base_spec,
                scratch_id="restore-first",
                persist=True,
            )
            before = first.logits(primary_case.tokens)
            first_weights = first.weights_sha256
            first_report = sandbox.discard(first)
            second = sandbox.create_scratch(
                base_spec=self._base_spec,
                scratch_id="restore-second",
                persist=True,
            )
            after = second.logits(primary_case.tokens)
            second_weights = second.weights_sha256
            second_report = sandbox.discard(second)
            residual = sandbox.residual_files()
            live_profile_mutated = sandbox.live_profile_mutated
            sandbox.discard_all()
        comparison = compare_arrays(after, before, tolerance)
        forbidden_ok = False
        try:
            ScratchTopologySandbox().edit_pretrained_topology(
                ReferenceTransformer(REFERENCE_CONFIG),
                self._intervention_request,
            )
        except PretrainedTopologyEditForbiddenError:
            forbidden_ok = True
        passed = (
            comparison.passed
            and first_weights == second_weights
            and len(residual) == 0
            and not live_profile_mutated
            and forbidden_ok
        )
        detail = (
            f"scratch reinitialization restored parity passed={comparison.passed} "
            f"(max_abs={comparison.max_abs_error:.3e}); residual files={len(residual)}; "
            f"live profile mutated={live_profile_mutated}; pretrained topology edit "
            f"forbidden={forbidden_ok}"
        )
        return (
            passed,
            detail,
            {
                "scratch_restoration_passed": comparison.passed,
                "residual_file_count": len(residual),
                "live_profile_mutated": live_profile_mutated,
                "pretrained_topology_edit_forbidden": forbidden_ok,
                "first_discard_removed_files": first_report.removed_file_count,
                "second_discard_removed_files": second_report.removed_file_count,
                "topology_badge": first.topology_badge,
            },
        )


# ----------------------------------------------------------------- MoE lesson


class MoERouterLesson(_NetworkExtensionLessonBase):
    """Router-gate override lesson on the deterministic reference MoE model."""

    def __init__(self) -> None:
        self._identity = None
        self._lesson_evidence_class = REFERENCE_MOE_EVIDENCE_CLASS
        self._adapter_id = "network_extensions.moe-router-margin"
        self._config = ReferenceMoEConfig()
        self._model = ReferenceMoETransformer(self._config)
        self._layer_index = 0
        self._matched_layer = 1
        primary_tokens = (1, 2, 3, 4, 5, 6)
        fresh_tokens = (7, 8, 9, 10, 11)
        self._primary = self._make_case(
            case_id="network-moe-router-primary-v1",
            label="Frozen MoE router primary tokens",
            tokens=primary_tokens,
            target_token_id=ord("A"),
            foil_token_id=ord("B"),
            answer_position=None,
            payload={"moe_kind": "primary", "config": self._config.profile_key},
            evidence_class=REFERENCE_MOE_EVIDENCE_CLASS,
            checkpoint_marker=self._model.checkpoint_hash,
        )
        self._fresh = self._make_case(
            case_id="network-moe-router-fresh-v1",
            label="Frozen MoE router fresh tokens",
            tokens=fresh_tokens,
            target_token_id=ord("A"),
            foil_token_id=ord("B"),
            answer_position=None,
            payload={"moe_kind": "fresh", "config": self._config.profile_key},
            evidence_class=REFERENCE_MOE_EVIDENCE_CLASS,
            checkpoint_marker=self._model.checkpoint_hash,
        )
        self._spec = LessonPluginSpec(
            lesson_id=MOE_ROUTER_LESSON_ID,
            family=LessonFamily.LLM_INTERNALS,
            title="MoE router gate override lesson on deterministic reference MoE",
            version="1.0",
            description=(
                "Executes a real isolated router-gate logit override on the "
                "deterministic_reference_moe sparse transformer with baseline, no-op, "
                "matched unrelated layer control, restoration parity, dense-model "
                "unavailability evidence and fresh-input transfer. Never claims real "
                "pretrained MoE verification."
            ),
            predeclared_prediction=(
                "Boosting expert 0 router logits at the last position of layer 0 "
                "changes routing and the frozen answer margin while zero-delta no-op "
                "and matched layer-1 control remain checked; restoration reproduces "
                "baseline and fresh-input transfer is reported honestly."
            ),
            frozen_example=self._make_example(
                self._primary,
                description="Invented frozen token sequence for reference MoE lesson.",
                retained_input_ids=("prompt", "baseline"),
            ),
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict whether forcing higher layer-0 router gate "
                    "logits for expert 0 changes logit[A] - logit[B] and flips the decision."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="expected_margin_direction",
                        kind="choice",
                        description="Expected target-minus-foil margin change",
                        choices=("margin_decreases", "unchanged", "margin_increases"),
                    ),
                    LearnerCaptureField(
                        field_id="expected_decision_flip",
                        kind="boolean",
                        description="Whether intervention flips positive decision",
                    ),
                ),
            ),
            named_equation=NamedEquation(
                name="moe_router_gate_margin",
                expression=(
                    "margin(position, target, foil) = logit[position, target] - "
                    "logit[position, foil]; topk_experts = top_k(router_logits)"
                ),
                axes=(
                    EquationAxis(
                        axis_id="expert",
                        label="MoE expert index at layer 0",
                        unit="expert index",
                    ),
                    EquationAxis(
                        axis_id="layer",
                        label="MoE transformer block",
                        unit="layer index",
                    ),
                    EquationAxis(
                        axis_id="arm",
                        label="Lesson arm condition",
                        unit="condition",
                    ),
                ),
                units=("router logit units", "layer index", "condition"),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label="Layer-0 router gate logit delta +6 for expert 0",
                description="Add +6.0 to layer-0 expert-0 router logit at last position.",
                parameters=self._arm_parameters("intervention"),
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="Zero-delta router gate override",
                description="Add 0.0 to router logits; must reproduce baseline.",
                parameters=self._arm_parameters("noop"),
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label="Matched unrelated layer-1 router gate override",
                description="Apply the same +6.0 expert-0 delta at layer 1 instead of layer 0.",
                parameters=self._arm_parameters("matched_control"),
            ),
            restoration_check=RestorationCheckSpec(
                check_id="network-moe-router-restoration",
                description=(
                    "Clean forward after MoE override matches baseline within dtype "
                    "tolerance; base weights stay unchanged."
                ),
                method="baseline_reset_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the same router-gate override on a fresh token sequence and "
                    "checks whether the baseline-to-intervention transition replicates."
                ),
                fresh_example=self._make_example(
                    self._fresh,
                    description="Fresh token sequence for reference MoE transfer.",
                    retained_input_ids=("fresh-prompt",),
                ),
            ),
            evidence_class=REFERENCE_MOE_EVIDENCE_CLASS,
            limits=(
                "deterministic_reference_moe evidence on a synthetic small sparse MoE "
                "transformer only; never verification of a real pretrained MoE checkpoint",
                "dense models cannot claim MoE support and stay disabled with reason "
                "architecture_is_dense_not_moe",
                "no-change or regressed outcomes are preserved as valid findings",
            ),
        )

    def _primary_case(self) -> _FrozenCase:
        return self._primary

    def _fresh_case(self) -> _FrozenCase:
        return self._fresh

    def _arm_parameters(self, arm_key: str) -> dict[str, Any]:
        if arm_key == "baseline":
            return {"arm_key": arm_key, "operation": "baseline_forward"}
        if arm_key == "noop":
            return {
                "arm_key": arm_key,
                "operation": "router_gate_override",
                "layer": self._layer_index,
                "expert_delta": {"0": 0.0},
            }
        if arm_key == "matched_control":
            return {
                "arm_key": arm_key,
                "operation": "router_gate_override",
                "layer": self._matched_layer,
                "expert_delta": {"0": 6.0},
            }
        return {
            "arm_key": arm_key,
            "operation": "router_gate_override",
            "layer": self._layer_index,
            "expert_delta": {"0": 6.0},
        }

    def _arm_description(self, arm_key: str) -> str:
        if arm_key == "baseline":
            return "Clean sparse-MoE forward with no routing override."
        if arm_key == "noop":
            return "Zero-delta router gate override on layer 0."
        if arm_key == "matched_control":
            return "Same +6 expert-0 router delta on matched unrelated layer 1."
        return "Add +6.0 router gate logit for expert 0 on layer 0 at last position."

    def _evaluate_arm(
        self, arm_key: str, case: _FrozenCase, *, seed: int
    ) -> tuple[float, bool, dict[str, Any]]:
        _ = seed
        lab = MoERouterLab(
            self._model,
            budget=CaptureBudget(dtype=self._config.dtype, session_id="m7.4-moe-lesson"),
        )
        detail: dict[str, Any] = {
            "arm_key": arm_key,
            "evidence_class": REFERENCE_MOE_EVIDENCE_CLASS,
        }
        if arm_key == "baseline":
            result = self._model.forward(case.tokens)
            logits = np.asarray(result.raw_logits, dtype=np.float64)
        else:
            layer = (
                self._matched_layer
                if arm_key == "matched_control"
                else self._layer_index
            )
            delta = 0.0 if arm_key == "noop" else 6.0
            positions: tuple[int, ...] | None = None
            if arm_key != "noop":
                positions = (len(case.tokens) - 1,)
            outcome = lab.router_gate_override(
                case.tokens,
                layer_index=layer,
                positions=positions,
                logit_delta={0: delta},
            )
            logits = np.asarray(
                lab.budget.read(outcome.intervened_logits_capture, copy=True),
                dtype=np.float64,
            )
            detail.update(
                {
                    "layer_index": layer,
                    "changed": outcome.changed,
                    "restoration_passed": outcome.restoration_passed,
                    "base_weights_preserved": outcome.base_weights_preserved,
                    "load_balance_entropy_before": (
                        outcome.baseline_routing.load_balance_entropy_nats
                    ),
                    "load_balance_entropy_after": (
                        outcome.intervened_routing.load_balance_entropy_nats
                    ),
                    "intervened_top_k_indices": (
                        outcome.intervened_routing.top_k_indices_by_position
                    ),
                    "evidence_class_result": outcome.evidence_class,
                }
            )
        margin = _logits_margin(
            logits,
            position=case.answer_position,
            target=case.target_token_id,
            foil=case.foil_token_id,
        )
        return margin, margin > 0.0, detail

    def _restoration_check(
        self, primary_case: _FrozenCase
    ) -> tuple[bool, str, dict[str, Any]]:
        lab = MoERouterLab(
            self._model,
            budget=CaptureBudget(dtype=self._config.dtype, session_id="m7.4-moe-restore"),
        )
        reset_check = lab.verify_baseline_reset(
            primary_case.tokens, layer_index=self._layer_index
        )
        dense_model = ReferenceTransformer(REFERENCE_CONFIG)
        dense_compat = moe_extension_availability(
            dense_model, kind=ExtensionKind.MOE_ROUTER_GATE
        )
        dense_disabled = (
            not dense_compat.available
            and dense_compat.unavailable_state is not None
            and dense_compat.unavailable_state.reason_code == DENSE_NOT_MOE_REASON
        )
        passed = reset_check.passed and dense_disabled
        detail = (
            f"MoE clean baseline reset parity passed={reset_check.passed} "
            f"(max_abs={reset_check.comparison.max_abs_error:.3e}); dense gate "
            f"disabled={dense_disabled} reason={DENSE_NOT_MOE_REASON}; evidence="
            f"{REFERENCE_MOE_EVIDENCE_CLASS}"
        )
        return (
            passed,
            detail,
            {
                "moe_reset_passed": reset_check.passed,
                "dense_moe_disabled": dense_disabled,
                "dense_moe_reason_code": DENSE_NOT_MOE_REASON,
                "moe_evidence_class": REFERENCE_MOE_EVIDENCE_CLASS,
                "real_pretrained_moe_verified": False,
            },
        )


def build_flow_surgery_lessons() -> tuple[FlowSurgeryLesson, FlowSurgeryLesson]:
    return (
        FlowSurgeryLesson(operation="layer_skip"),
        FlowSurgeryLesson(operation="attention_mask"),
    )


def build_tuned_lens_sae_lesson() -> TunedLensSAELesson:
    return TunedLensSAELesson()


def build_scratch_topology_lesson() -> ScratchTopologyLesson:
    return ScratchTopologyLesson()


def build_moe_router_lesson() -> MoERouterLesson:
    return MoERouterLesson()


def build_network_extension_lessons() -> tuple[
    FlowSurgeryLesson,
    FlowSurgeryLesson,
    TunedLensSAELesson,
    ScratchTopologyLesson,
    MoERouterLesson,
]:
    layer_skip, attention = build_flow_surgery_lessons()
    return (
        layer_skip,
        attention,
        build_tuned_lens_sae_lesson(),
        build_scratch_topology_lesson(),
        build_moe_router_lesson(),
    )


def register_network_extension_lessons() -> tuple[LessonPluginSpec, ...]:
    """Idempotently register all M7·4 lessons in the M5·4 shared registry."""

    registry = shared_lesson_registry()
    specs: list[LessonPluginSpec] = []
    for plugin in build_network_extension_lessons():
        if plugin.spec.lesson_id in registry:
            specs.append(registry.get_spec(plugin.spec.lesson_id))
        else:
            specs.append(registry.register(plugin).spec)
    return tuple(specs)


def register_network_extension_lesson(plugin: Any | None = None) -> Any:
    """Register one M7·4 lesson through the public M5·4 ``register_lesson`` API."""

    target = plugin if plugin is not None else build_tuned_lens_sae_lesson()
    return register_lesson(target)


def export_network_extension_lesson(execution: LessonExecution) -> dict[str, Any]:
    """Redacted reproducible export of a network-extension lesson execution."""

    bundle = export_lesson_bundle(execution)
    redacted, count = redact_payload(bundle)
    exported = dict(redacted) if isinstance(redacted, Mapping) else {}
    exported["redaction"] = {
        "policy": COMPARE_REDACTION_POLICY,
        "redacted_field_count": count,
        "includes_raw_secrets": False,
        "includes_private_paths": False,
        "reproducible": True,
    }
    return exported


# Import-time idempotent registration through the M5·4 public API.
with suppress(LessonRegistrationError):
    register_network_extension_lessons()

__all__ = [
    "ATTENTION_MASK_LESSON_ID",
    "DEFAULT_BOOTSTRAP",
    "DEFAULT_SEEDS",
    "LAYER_SKIP_LESSON_ID",
    "MOE_ROUTER_LESSON_ID",
    "NETWORK_EXTENSION_LESSON_IDS",
    "REFERENCE_CONFIG",
    "SCRATCH_TOPOLOGY_LESSON_ID",
    "TUNED_LENS_SAE_LESSON_ID",
    "FlowSurgeryLesson",
    "MoERouterLesson",
    "ScratchTopologyLesson",
    "TunedLensSAELesson",
    "build_flow_surgery_lessons",
    "build_moe_router_lesson",
    "build_network_extension_lessons",
    "build_scratch_topology_lesson",
    "build_tuned_lens_sae_lesson",
    "export_network_extension_lesson",
    "register_network_extension_lesson",
    "register_network_extension_lessons",
]
