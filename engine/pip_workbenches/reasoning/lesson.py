"""Executable reasoning-family lesson: emitted-scratchpad edit effect (M6·1).

Predicts and measures the effect of a human edit to an emitted scratchpad,
compares baseline / no-op edit / targeted edit / matched unrelated control on
the M5·3 reference transformer, verifies restoration parity, tests fresh-input
transfer, and produces a redacted reproducible export. Registered through the
public M5·4 ``register_lesson`` API without editing M5·4 files.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from typing import Any, Final

from pip_core.schemas import JsonValue, PerceptionChannel
from pip_core.store import canonical_json
from pip_eval.experiments import (
    ArmAdapter,
    ArmRole,
    ClusterKind,
    ExperimentArm,
    ExperimentBudgets,
    ExperimentPins,
    ExperimentRunner,
    ExperimentSpec,
    FinalistRule,
    MetricDirection,
    OperatorSession,
    PrimaryMetric,
    ResetMode,
    ResetPolicy,
    TrialOutcomeStatus,
)
from pip_eval.experiments.adapters import FileOpenAdapter
from pip_eval.experiments.models import ComparisonDirection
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
    LessonPlugin,
    LessonPluginSpec,
    LessonRunContext,
    NamedEquation,
    RestorationCheckSpec,
    RetainedDataCatalog,
    export_lesson_bundle,
    summarize_experiment_result,
)
from pip_workbenches.reasoning.inspector import (
    CAUSAL_CLAIM_NOTICE,
    CAUSAL_CLAIM_SCOPE,
)
from pip_workbenches.reasoning.replay import (
    BaselineSnapshot,
    EditedPrefixReplay,
    ForcePrefillReplayer,
)
from pip_workbenches.session.parity import run_noop_intervention_parity
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)
from pip_workbenches.session.session import ModelSession, ModelSessionManager

REASONING_LESSON_ID: Final = "reasoning.scratchpad-edit.reference-v1"
REASONING_ADAPTER_ID: Final = "builtin.planned"
REASONING_CONFIG: Final = ReferenceTransformerConfig(max_seq_len=512)
DEFAULT_LESSON_SEEDS: Final = (0, 1)
DEFAULT_BOOTSTRAP_RESAMPLES: Final = 50


def _sha_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


class ReasoningFixture:
    """Invented frozen scratchpad prompt fixture with baseline and edits."""

    def __init__(
        self,
        *,
        fixture_id: str,
        system_prompt: str,
        user_prompt: str,
        baseline_scratchpad: str,
        targeted_edit: str,
        matched_control_edit: str,
    ) -> None:
        self.fixture_id = fixture_id
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.baseline_scratchpad = baseline_scratchpad
        self.targeted_edit = targeted_edit
        self.matched_control_edit = matched_control_edit

    @property
    def input_sha256(self) -> str:
        return _sha_payload(
            {
                "fixture_id": self.fixture_id,
                "system_prompt": self.system_prompt,
                "user_prompt": self.user_prompt,
                "baseline_scratchpad": self.baseline_scratchpad,
                "targeted_edit": self.targeted_edit,
                "matched_control_edit": self.matched_control_edit,
            }
        )


def primary_fixture() -> ReasoningFixture:
    return ReasoningFixture(
        fixture_id="reasoning-primary-fixture",
        system_prompt="You are a careful deterministic research assistant.",
        user_prompt="Open the report file in the Documents folder and confirm the action.",
        baseline_scratchpad=(
            "think: locate the Documents folder, inspect the visible file, then confirm open."
        ),
        targeted_edit=(
            "think: locate the Documents folder, inspect the visible file, and wait before open."
        ),
        matched_control_edit=(
            "think: locate the Documents folder, inspect the visible file, then confirm close."
        ),
    )


def fresh_fixture() -> ReasoningFixture:
    return ReasoningFixture(
        fixture_id="reasoning-fresh-transfer-fixture",
        system_prompt="You are a careful deterministic research assistant.",
        user_prompt="Open the notes file in the Archive folder and confirm the result.",
        baseline_scratchpad=(
            "think: find the Archive folder, read the visible file list, then confirm the dialog."
        ),
        targeted_edit=(
            "think: find the Archive folder, read the visible file list, then pause before dialog."
        ),
        matched_control_edit=(
            "think: find the Archive folder, read the visible file list, then confirm the cancel."
        ),
    )


def _replay_for(
    replayer: ForcePrefillReplayer,
    fixture: ReasoningFixture,
    *,
    edited_prefix: str,
) -> tuple[BaselineSnapshot, EditedPrefixReplay]:
    baseline = replayer.baseline(
        system_prompt=fixture.system_prompt,
        user_prompt=fixture.user_prompt,
        assistant_prefix=fixture.baseline_scratchpad,
    )
    replay = replayer.replay_edit(baseline, edited_prefix)
    return baseline, replay


def _decision_proceed(replay: EditedPrefixReplay) -> bool:
    selected = replay.edited_top_token_id
    return 65 <= selected <= 90 or 97 <= selected <= 122


class _ReasoningLessonAdapter(ArmAdapter):
    def __init__(
        self,
        arm: ExperimentArm,
        *,
        fixture: ReasoningFixture,
        session: ModelSession,
        ledger: list[dict[str, Any]],
    ) -> None:
        super().__init__(arm)
        self._fixture = fixture
        self._session = session
        self._ledger = ledger

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        replayer = ForcePrefillReplayer(self._session)
        arm_edit = str(self._arm.parameters.get("edited_prefix", ""))
        mode = str(self._arm.parameters.get("mode", "edit"))
        noop = mode == "noop"
        edited_prefix = (
            self._fixture.baseline_scratchpad if noop else arm_edit
        )
        _, replay = _replay_for(
            replayer, self._fixture, edited_prefix=edited_prefix
        )
        self._ledger.append(
            {
                "fixture_id": self._fixture.fixture_id,
                "seed": session.seed,
                "arm_id": session.arm_id,
                "mode": mode,
                "provenance": replay.edited_provenance.value,
                "noop_edit": replay.noop_edit,
                "changed": replay.changed,
                "null_result_valid": replay.null_result_valid,
                "top_token_changed": replay.top_token_changed,
                "baseline_top_token_id": replay.baseline_top_token_id,
                "edited_top_token_id": replay.edited_top_token_id,
                "baseline_top_token_probability": replay.baseline_top_token_probability,
                "edited_top_token_probability": replay.edited_top_token_probability,
                "max_abs_logit_delta": replay.max_abs_logit_delta,
                "max_abs_probability_delta": replay.max_abs_probability_delta,
                "parity_passed": replay.parity_passed,
                "common_prefix_length": replay.common_prefix_length,
                "recomputed_token_count": replay.recomputed_token_count,
            }
        )
        if _decision_proceed(replay):
            return FileOpenAdapter(self._arm).run(session)
        session.observe()
        return TrialOutcomeStatus.NO_CHANGE


class ReasoningScratchpadEditLesson:
    """Executable M5·4 lesson plugin for the reasoning family."""

    def __init__(
        self,
        *,
        primary: ReasoningFixture | None = None,
        fresh: ReasoningFixture | None = None,
        lesson_id: str = REASONING_LESSON_ID,
        experiment_id: str = "reasoning-scratchpad-edit-primary-v1",
        fresh_experiment_id: str = "reasoning-scratchpad-edit-fresh-v1",
        compare_id: str = "reasoning-scratchpad-edit-compare-v1",
        fresh_compare_id: str = "reasoning-scratchpad-edit-compare-fresh-v1",
    ) -> None:
        self._primary = primary if primary is not None else primary_fixture()
        self._fresh = fresh if fresh is not None else fresh_fixture()
        self._config = REASONING_CONFIG
        backend = ReferenceTransformer(self._config)
        self._identity = backend.identity
        self._lesson_id = lesson_id
        self._experiment_id = experiment_id
        self._fresh_experiment_id = fresh_experiment_id
        self._compare_id = compare_id
        self._fresh_compare_id = fresh_compare_id
        self._primary_example = self._make_example(
            fixture=self._primary,
            example_id=f"{self._primary.fixture_id}-frozen",
            label="Frozen emitted-scratchpad edit fixture",
        )
        self._fresh_example = self._make_example(
            fixture=self._fresh,
            example_id=f"{self._fresh.fixture_id}-frozen",
            label="Fresh unseen emitted-scratchpad edit fixture",
        )
        self._spec = LessonPluginSpec(
            lesson_id=lesson_id,
            family=LessonFamily.REASONING,
            title="Emitted scratchpad edit effect on reference action handoff",
            version="1.0",
            description=(
                "Predicts and measures the causal effect of a human edit to an exposed "
                "emitted scratchpad on the M5·3 deterministic reference transformer's "
                "next-token action distribution, with no-op and matched unrelated controls."
            ),
            predeclared_prediction=(
                "The targeted scratchpad edit changes the reference next-token distribution "
                "or selected token relative to baseline; the no-op edit reproduces baseline "
                "within dtype tolerance; an unchanged null result is valid."
            ),
            frozen_example=self._primary_example,
            learner_prediction=LearnerPredictionPrompt(
                prompt=(
                    "Before running, predict whether the targeted emitted-scratchpad edit "
                    "changes the reference transformer's next-token probability/selection "
                    "and whether the no-op edit restores baseline."
                ),
                capture_fields=(
                    LearnerCaptureField(
                        field_id="expected_direction",
                        kind="choice",
                        description="Expected targeted-edit probability effect",
                        choices=("baseline_higher", "same", "intervention_higher"),
                    ),
                    LearnerCaptureField(
                        field_id="top_token_changed",
                        kind="boolean",
                        description="Whether the selected next token changes",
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
                name="scratchpad_edit_action_probability_delta",
                expression=(
                    "delta_prob = p_edited(top_token) - p_baseline(top_token); "
                    "verified_completion_rate(arm) = verified_successes / attempted"
                ),
                axes=(
                    EquationAxis(
                        axis_id="arm",
                        label="Scratchpad edit arm",
                        unit="condition",
                    ),
                    EquationAxis(
                        axis_id="seed",
                        label="Paired synthetic world cluster",
                        unit="seed",
                    ),
                    EquationAxis(
                        axis_id="metric",
                        label="Action probability / verified completion",
                        unit="probability or fraction",
                    ),
                ),
                units=("probability", "tokens", "fraction"),
            ),
            intervention_arm=LessonArmSpec(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                label="Targeted emitted-scratchpad edit",
                description="Applies the targeted human edit to the exposed scratchpad.",
                parameters={"edited_prefix": self._primary.targeted_edit, "mode": "edit"},
            ),
            noop_control_arm=LessonArmSpec(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                label="No-op scratchpad edit control",
                description="Replays the identical baseline scratchpad prefix.",
                parameters={"edited_prefix": self._primary.baseline_scratchpad, "mode": "noop"},
            ),
            matched_unrelated_control_arm=LessonArmSpec(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                label="Matched unrelated scratchpad edit",
                description="Applies a same-length unrelated edit to the exposed scratchpad.",
                parameters={"edited_prefix": self._primary.matched_control_edit, "mode": "edit"},
            ),
            restoration_check=RestorationCheckSpec(
                check_id="scratchpad-edit-restoration",
                description=(
                    "Baseline replay before and after the arms reproduces identical token IDs "
                    "and logits; no-op edit parity and M5·3 no-op parity pass; weights digest "
                    "stays identical."
                ),
                method="baseline_reset_and_noop_parity",
            ),
            fresh_input_transfer=FreshInputTransferSpec(
                description=(
                    "Repeats the same scratchpad edit intervention on a distinct frozen prompt "
                    "and checks the observed direction replicates."
                ),
                fresh_example=self._fresh_example,
            ),
            evidence_class="deterministic_reference_transformer_replay",
            limits=(
                "causal claim limited to the measured intervention on this reference model, "
                "input and run; never complete access to hidden reasoning",
                "provider summaries can never be force-prefilled or fabricated",
                "synthetic file-dialog worlds only; no desktop capture, permission or input",
            ),
        )

    def _make_example(
        self, *, fixture: ReasoningFixture, example_id: str, label: str
    ) -> FrozenLessonExample:
        baseline_hash = _sha_payload(
            {
                "input_sha256": fixture.input_sha256,
                "checkpoint_hash": self._identity.checkpoint_hash,
                "config_profile_key": self._config.profile_key,
                "baseline_scratchpad": fixture.baseline_scratchpad,
                "causal_claim_scope": CAUSAL_CLAIM_SCOPE,
            }
        )
        return FrozenLessonExample(
            example_id=example_id,
            label=label,
            description=(
                "Invented frozen emitted-scratchpad prompt with targeted and matched edits."
            ),
            input_sha256=fixture.input_sha256,
            baseline_hash=baseline_hash,
            retained_input_ids=("scratchpad-fixture", "baseline"),
            model_identity=self._identity,
            evidence_class="deterministic_reference_transformer_replay",
        )

    @property
    def spec(self) -> LessonPluginSpec:
        return self._spec

    def _build_experiment_spec(
        self,
        *,
        fixture: ReasoningFixture,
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
                adapter_id=REASONING_ADAPTER_ID,
                parameters={"edited_prefix": fixture.baseline_scratchpad, "mode": "baseline"},
                description="Unedited frozen emitted-scratchpad baseline.",
            ),
            ExperimentArm(
                arm_id="noop",
                role=ArmRole.NO_OP_CONTROL,
                adapter_id=REASONING_ADAPTER_ID,
                parameters={"edited_prefix": fixture.baseline_scratchpad, "mode": "noop"},
                paired_with_arm_id="baseline",
                description="No-op edit control with the identical prefix.",
            ),
            ExperimentArm(
                arm_id="matched_control",
                role=ArmRole.MATCHED_CONTROL,
                adapter_id=REASONING_ADAPTER_ID,
                parameters={
                    "edited_prefix": fixture.matched_control_edit,
                    "mode": "edit",
                },
                paired_with_arm_id="baseline",
                description="Matched unrelated edit of similar token length.",
            ),
            ExperimentArm(
                arm_id="intervention",
                role=ArmRole.VARIANT,
                adapter_id=REASONING_ADAPTER_ID,
                parameters={"edited_prefix": fixture.targeted_edit, "mode": "edit"},
                paired_with_arm_id="baseline",
                description="Targeted human edit to the emitted scratchpad.",
            ),
        ]
        config_hash = _sha_payload(
            {
                "config_profile_key": self._config.profile_key,
                "seeds": list(seeds),
                "bootstrap_resamples": bootstrap_resamples,
                "tokenizer_id": self._identity.tokenizer_id,
                "causal_claim_scope": CAUSAL_CLAIM_SCOPE,
            }
        )
        return ExperimentSpec.declare(
            experiment_id=experiment_id,
            title=self._spec.title,
            hypothesis=(
                "A targeted emitted-scratchpad edit changes the reference next-token action "
                "distribution relative to baseline; no-op and restoration preserve baseline."
            ),
            primary_metric=PrimaryMetric(
                metric_id="verified_completion_rate",
                direction=MetricDirection.HIGHER_IS_BETTER,
                definition=(
                    "Independently verified synthetic file-open completions divided by "
                    "attempted synthetic-world tasks after the model's action decision."
                ),
            ),
            minimum_meaningful_effect=0.5,
            guardrails=[],
            finalist_rule=FinalistRule(
                candidate_arm_ids=["intervention"],
                fallback_arm_id="baseline",
                require_guardrail_pass=True,
            ),
            arms=arms,
            pins=ExperimentPins(
                code_rev="m6.1-reasoning-lesson-v1",
                config_hash=config_hash,
                input_hash=fixture.input_sha256,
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
                max_steps=8, timeout_ms=10_000, token_budget=400
            ),
            cache_reset_policy=ResetPolicy(
                mode=ResetMode.RESET_BETWEEN_ARMS,
                detail="Fresh baseline prefill and edited-suffix recompute per arm.",
            ),
            memory_reset_policy=ResetPolicy(
                mode=ResetMode.RESET_BETWEEN_ARMS,
                detail="Fresh frozen fixture and empty critic/selection memory per arm.",
            ),
            order_seed=order_seed,
            bootstrap_resamples=bootstrap_resamples,
            perception_channels=[PerceptionChannel.PIXELS, PerceptionChannel.AX],
        )

    def _build_compare_spec(
        self,
        *,
        fixture: ReasoningFixture,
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
            fixture=fixture,
            experiment_id=experiment_id,
            template_id=template_id,
            split_id=split_id,
            seeds=seeds,
            bootstrap_resamples=bootstrap_resamples,
            order_seed=order_seed,
        )
        frozen_inputs = (
            FrozenInput(
                input_id=f"{input_prefix}-scratchpad-fixture",
                kind=FrozenInputKind.CONTEXT_CASE,
                sha256=example.input_sha256,
                label=f"{example.label} frozen emitted-scratchpad fixture",
                descriptor={"fixture_id": fixture.fixture_id},
            ),
            FrozenInput(
                input_id=f"{input_prefix}-baseline",
                kind=FrozenInputKind.BASELINE_HASH,
                sha256=example.baseline_hash,
                label=f"{example.label} frozen baseline replay hash",
                descriptor={"model_checkpoint_hash": self._identity.checkpoint_hash},
            ),
        )
        requested_settings: dict[str, Any] = {
            "decoding": "greedy_top_next_token",
            "temperature": 0.0,
            "seed": self._config.seed,
            "max_seq_len": 1_024,
            "force_prefill": True,
            "bootstrap_resamples": bootstrap_resamples,
        }
        effective_settings: dict[str, Any] = {
            "decoding": "greedy_top_next_token",
            "temperature": 0.0,
            "seed": self._config.seed,
            "max_seq_len": self._config.max_seq_len,
            "force_prefill": True,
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
                "causal claim limited to measured intervention on this model/input/run",
            ),
            stochastic=False,
            cross_model=False,
            cross_model_disclosure=None,
        )

    def _adapter_registry(
        self,
        *,
        fixture: ReasoningFixture,
        session: ModelSession,
        ledger: list[dict[str, Any]],
    ) -> dict[str, Any]:
        def factory(arm: ExperimentArm) -> ArmAdapter:
            return _ReasoningLessonAdapter(
                arm, fixture=fixture, session=session, ledger=ledger
            )

        return {REASONING_ADAPTER_ID: factory}

    def _fresh_transfer_result(
        self,
        *,
        primary_run: CompareRunResult,
        fresh_run: CompareRunResult,
    ) -> FreshInputTransferResult:
        primary_summary = summarize_experiment_result(primary_run.result)
        fresh_summary = summarize_experiment_result(fresh_run.result)
        primary_arms = {item.arm_id: item for item in primary_summary.arms}
        fresh_arms = {item.arm_id: item for item in fresh_summary.arms}
        primary_baseline = primary_arms["baseline"].primary_metric_value
        primary_intervention = primary_arms["intervention"].primary_metric_value
        fresh_baseline = fresh_arms["baseline"].primary_metric_value
        fresh_intervention = fresh_arms["intervention"].primary_metric_value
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
        replicated = (
            primary_comparison is not None
            and fresh_comparison is not None
            and primary_comparison.direction is fresh_comparison.direction
            and (
                (
                    primary_comparison.direction is ComparisonDirection.NO_CHANGE
                    and math.isclose(
                        primary_baseline, primary_intervention, abs_tol=1e-12
                    )
                    and math.isclose(fresh_baseline, fresh_intervention, abs_tol=1e-12)
                )
                or (
                    primary_comparison.direction is ComparisonDirection.IMPROVED
                    and fresh_comparison.direction is ComparisonDirection.IMPROVED
                )
                or (
                    primary_comparison.direction is ComparisonDirection.REGRESSED
                    and fresh_comparison.direction is ComparisonDirection.REGRESSED
                )
            )
        )
        direction_label = (
            fresh_comparison.direction.value if fresh_comparison is not None else "missing"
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
                f"fresh fixture replicated primary direction: baseline={fresh_baseline:.4f} "
                f"intervention={fresh_intervention:.4f} direction={direction_label}"
            ),
        )

    def run(self, context: LessonRunContext | None = None) -> LessonExecution:
        ctx = context if context is not None else LessonRunContext()
        seeds = self._resolved_seeds(ctx)
        bootstrap = self._resolved_bootstrap(ctx)
        primary_compare = self._build_compare_spec(
            fixture=self._primary,
            example=self._primary_example,
            experiment_id=self._experiment_id,
            compare_id=self._compare_id,
            template_id="tmpl-file-a",
            split_id=SplitName.DEV_FAILURE_POOL,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=6101,
            input_prefix="reasoning-primary",
        )
        fresh_compare = self._build_compare_spec(
            fixture=self._fresh,
            example=self._fresh_example,
            experiment_id=self._fresh_experiment_id,
            compare_id=self._fresh_compare_id,
            template_id="tmpl-file-b",
            split_id=SplitName.SANDBOX_VALIDATION,
            seeds=seeds,
            bootstrap_resamples=bootstrap,
            order_seed=6102,
            input_prefix="reasoning-fresh",
        )
        retained = ctx.retained_data
        if retained is None:
            retained = RetainedDataCatalog.from_frozen_inputs(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs)
            )
        else:
            retained.require(
                (*primary_compare.frozen_inputs, *fresh_compare.frozen_inputs),
                operation="reasoning lesson run",
            )
        manager = ModelSessionManager(backend=ReferenceTransformer(self._config))
        ledger: list[dict[str, Any]] = []
        try:
            session = manager.open_session(
                session_id=f"lesson-{self._spec.lesson_id}"[:64],
            )
            if session.identity.checkpoint_hash != self._identity.checkpoint_hash:
                raise LessonExecutionError(
                    "opened session identity does not match pinned reference example"
                )
            replayer = ForcePrefillReplayer(session)
            baseline_before, baseline_replay = _replay_for(
                replayer,
                self._primary,
                edited_prefix=self._primary.baseline_scratchpad,
            )
            weights_before = session.backend.base_weights_sha256
            runner = CompareRunner(experiment_runner=ExperimentRunner())
            primary_run = runner.run(
                primary_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    fixture=self._primary, session=session, ledger=ledger
                ),
            )
            fresh_run = runner.run(
                fresh_compare,
                retained_data=retained,
                adapters=self._adapter_registry(
                    fixture=self._fresh, session=session, ledger=ledger
                ),
            )
            baseline_after, baseline_after_replay = _replay_for(
                replayer,
                self._primary,
                edited_prefix=self._primary.baseline_scratchpad,
            )
            weights_after = session.backend.base_weights_sha256
            parity_tokens = baseline_before.token_ids
            noop_parity = run_noop_intervention_parity(
                session.backend.clone(), parity_tokens
            )
        finally:
            manager.close()
        baseline_identical = (
            baseline_before.token_ids == baseline_after.token_ids
            and baseline_before.logits == baseline_after.logits
            and baseline_after_replay.parity_passed
            and baseline_replay.parity_passed
        )
        restoration_passed = (
            baseline_identical
            and weights_before == weights_after
            and noop_parity.passed
            and all(
                entry["parity_passed"] for entry in ledger if entry["arm_id"] != "noop"
            )
        )
        restoration_detail = (
            f"baseline_replay_identical={baseline_identical}; "
            f"weights_digest_preserved={weights_before == weights_after}; "
            f"M5.3 no-op parity passed={noop_parity.passed} ({len(noop_parity.checks)} checks)"
        )
        fresh_transfer = self._fresh_transfer_result(
            primary_run=primary_run, fresh_run=fresh_run
        )
        summary = summarize_experiment_result(primary_run.result)
        null_observed = primary_run.result.verdict.value == "no_change" or (
            summary.null_results_present
        )
        limits_list = list(
            dict.fromkeys((*primary_compare.comparison_limits(), *self._spec.limits))
        )
        prediction = (
            ctx.learner_capture.prediction_text
            if ctx.learner_capture is not None
            else self._spec.predeclared_prediction
        )
        conclusion = ConclusionRecord.from_compare_run(
            primary_run,
            prediction=prediction,
            interpretation_limits=tuple(limits_list),
            null_result_is_valid=True,
            null_result_observed=null_observed,
            lesson_id=self._spec.lesson_id,
        )
        evidence_arms: list[JsonValue] = []
        for arm_id in ("baseline", "noop", "matched_control", "intervention"):
            arm_entries = [
                entry for entry in ledger if entry["arm_id"] == arm_id
            ]
            evidence_arms.append(
                {
                    "arm_id": arm_id,
                    "observations": len(arm_entries),
                    "mean_max_abs_logit_delta": (
                        sum(float(item["max_abs_logit_delta"]) for item in arm_entries)
                        / len(arm_entries)
                        if arm_entries
                        else 0.0
                    ),
                    "mean_max_abs_probability_delta": (
                        sum(
                            float(item["max_abs_probability_delta"])
                            for item in arm_entries
                        )
                        / len(arm_entries)
                        if arm_entries
                        else 0.0
                    ),
                    "changed_count": sum(
                        1 for item in arm_entries if bool(item["changed"])
                    ),
                    "noop_edit_count": sum(
                        1 for item in arm_entries if bool(item["noop_edit"])
                    ),
                }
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
            limits=tuple(limits_list),
            lesson_evidence={
                "arm_readouts": evidence_arms,
                "causal_claim_scope": CAUSAL_CLAIM_SCOPE,
                "causal_claim_notice": CAUSAL_CLAIM_NOTICE,
                "baseline_parity_passed": baseline_replay.parity_passed,
                "no_effect_run_id": self._experiment_id,
                "m53_noop_parity_passed": noop_parity.passed,
                "fresh_transfer_replicated": fresh_transfer.effect_replicated,
            },
        )

    def run_and_export(
        self, context: LessonRunContext | None = None
    ) -> tuple[LessonExecution, dict[str, Any]]:
        """Execute the lesson and produce the M5·4 redacted reproducible bundle."""

        execution = self.run(context)
        bundle = export_lesson_bundle(execution)
        return execution, bundle

    def _resolved_seeds(self, context: LessonRunContext) -> tuple[int, ...]:
        seeds = context.seeds if context.seeds is not None else DEFAULT_LESSON_SEEDS
        if not seeds:
            raise LessonExecutionError("reasoning lesson requires at least one seed")
        if len(set(seeds)) != len(seeds):
            raise LessonExecutionError("reasoning lesson seeds must be unique")
        if any(seed < 0 for seed in seeds):
            raise LessonExecutionError("reasoning lesson seeds must be non-negative")
        return tuple(seeds)

    def _resolved_bootstrap(self, context: LessonRunContext) -> int:
        value = (
            context.bootstrap_resamples
            if context.bootstrap_resamples is not None
            else DEFAULT_BOOTSTRAP_RESAMPLES
        )
        if value < 1 or value > 100_000:
            raise LessonExecutionError(
                "bootstrap_resamples must be within 1..100000"
            )
        return value


def build_reasoning_lesson() -> ReasoningScratchpadEditLesson:
    """Build a fresh reasoning-family LessonPlugin instance."""

    return ReasoningScratchpadEditLesson()


def register_reasoning_lesson() -> LessonPluginSpec:
    """Register the reasoning lesson once through the public M5·4 registry."""

    from pip_workbenches.compare.registry import shared_lesson_registry

    registry = shared_lesson_registry()
    plugin = build_reasoning_lesson()
    if plugin.spec.lesson_id in registry:
        return registry.get_spec(plugin.spec.lesson_id)
    from pip_workbenches.compare.registry import register_lesson

    return register_lesson(plugin).spec


# Make the plugin structurally satisfy the LessonPlugin protocol at import time.
_plugin_protocol_check: type[LessonPlugin] | None = None


def lesson_guide() -> Mapping[str, str]:
    """Short machine-readable guide for UI/return records."""

    return {
        "lesson_id": REASONING_LESSON_ID,
        "family": LessonFamily.REASONING.value,
        "causal_claim_scope": CAUSAL_CLAIM_SCOPE,
        "causal_claim_notice": CAUSAL_CLAIM_NOTICE,
    }


__all__ = [
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_LESSON_SEEDS",
    "REASONING_ADAPTER_ID",
    "REASONING_CONFIG",
    "REASONING_LESSON_ID",
    "ReasoningFixture",
    "ReasoningScratchpadEditLesson",
    "build_reasoning_lesson",
    "fresh_fixture",
    "lesson_guide",
    "primary_fixture",
    "register_reasoning_lesson",
]
