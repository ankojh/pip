"""Memory-condition arm adapters and benchmark records for M5·2.

This is the synthetic, deterministic comparison surface. It models the *shape* of
cold, warm and stale memory reuse on resettable file-dialog worlds from the M0·2
generator. Every attempt runs against the same world snapshot; the only
independent variables are the declared memory condition and a separately stated
KV-cache warmness. The numbers are synthetic evidence, not real-model evidence.

Important honesty rules:

* cold planning pays a declared synthetic planning step/token cost; warm reuse
  pays a declared retrieval cost instead;
* a stale procedure that fails live preconditions is rejected before dispatch and
  falls back to fresh planning;
* the ``stale_blind`` control deliberately skips verification to prove the
  harmful-reuse detector catches a faster failure. It never belongs to the safe
  arms and is reported separately.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, model_validator

from pip_core.memory.models import (
    MemoryProfileConfig,
    MemoryProvenance,
    MemoryScope,
    MemoryWriteScope,
    ParameterizedProcedure,
    PreconditionKind,
    ProcedureActionKind,
    ProcedureParameter,
    ProcedurePrecondition,
    ProcedureSubgoal,
    ProcedureSubgoalAction,
    ProcedureTransition,
    QuarantineState,
    RecoveryBranch,
    ValidationStatus,
)
from pip_core.memory.retrieval import (
    LiveAXElement,
    LiveObservationView,
    MemoryRetrievalEngine,
    RetrievalQuery,
    RetrievalResult,
    render_template,
)
from pip_core.memory.store import MemoryStore
from pip_core.schemas import (
    StrictModel,
    VerifierSignalType,
    resolved_text,
)
from pip_core.store.redaction import jsonable
from pip_eval.experiments.adapters import (
    AdapterInconclusive,
    ArmAdapter,
    OperatorSession,
)
from pip_eval.experiments.models import ExperimentResult, TrialOutcomeStatus

_FILE_GOAL = re.compile(
    r"^Open \u201c(?P<file>[^\u201d]+)\u201d from the \u201c(?P<folder>[^\u201d]+)\u201d folder\.$"
)
_ALTERNATE_WINDOW_TITLES = ("Files", "Workspace files", "Documents")

COLD_PLANNING_STEPS = 1
COLD_PLANNING_MS = 250
COLD_PLANNING_TOKENS = 160
WARM_KV_COLD_PLANNING_MS = 70
WARM_KV_COLD_PLANNING_TOKENS = 55
RETRIEVAL_TOKENS = 0  # measured exactly from the rendered procedure text
BLIND_REUSE_TOKENS = 20
DIALOG_FADE_MS = 600


class MemoryCondition(StrEnum):
    """The declared long-term-memory condition of an arm."""

    COLD = "cold"
    WARM = "warm"
    STALE = "stale"


class KvCacheState(StrEnum):
    """Inference-cache warmness, controlled independently of procedure memory."""

    COLD = "cold"
    WARM = "warm"


class SpeedupKind(StrEnum):
    """Separate speed measures; never pooled into one average."""

    STEPS = "steps"
    ELAPSED_MS = "elapsed_ms"
    TOKENS = "tokens"


class MemoryArmEvidence(StrictModel):
    """What one arm attempt actually did with memory and live preconditions."""

    experiment_id: str = Field(min_length=1, max_length=64)
    seed: int = Field(ge=0)
    arm_id: str = Field(min_length=1, max_length=64)
    condition: MemoryCondition
    kv_cache_state: KvCacheState
    retrieval_considered: int = Field(ge=0, le=100)
    included_memory_ids: list[str] = Field(default_factory=list, max_length=64)
    excluded_reasons: list[str] = Field(default_factory=list, max_length=64)
    precondition_checks: int = Field(ge=0, le=1000)
    precondition_mismatches: int = Field(ge=0, le=1000)
    fallback_used: bool = False
    procedure_reused: bool = False
    stale_procedure_rejected: bool = False
    unverified_mutating_dispatches: int = Field(ge=0, le=1000)
    blind_reuse: bool = False

    @model_validator(mode="after")
    def _safe_reuse_never_dispatches_without_verification(self) -> MemoryArmEvidence:
        if not self.blind_reuse and self.unverified_mutating_dispatches != 0:
            raise ValueError(
                "a non-blind arm cannot dispatch an unverified memory shortcut"
            )
        if self.blind_reuse and self.condition is not MemoryCondition.STALE:
            raise ValueError("the blind control must declare the stale condition")
        if self.stale_procedure_rejected and self.procedure_reused:
            raise ValueError("a rejected stale procedure cannot also be marked reused")
        return self


class SpeedupSummary(StrictModel):
    """One baseline-vs-variant speed comparison with exact means."""

    kind: SpeedupKind
    baseline_arm_id: str = Field(min_length=1, max_length=64)
    variant_arm_id: str = Field(min_length=1, max_length=64)
    baseline_mean: float = Field(ge=0.0)
    variant_mean: float = Field(ge=0.0)
    speedup_ratio: float | None = Field(default=None, ge=0.0)
    note: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def _ratio_matches_means(self) -> SpeedupSummary:
        expected = (
            None if self.variant_mean == 0 else self.baseline_mean / self.variant_mean
        )
        if expected is None:
            if self.speedup_ratio is not None:
                raise ValueError("a zero variant mean cannot have a finite speedup")
        elif self.speedup_ratio is None or abs(self.speedup_ratio - expected) > 1e-9:
            raise ValueError("speedup_ratio does not match the declared means")
        return self


class LiftSummary(StrictModel):
    """Verified-completion lift, reported separately from speed and regressions."""

    baseline_arm_id: str = Field(min_length=1, max_length=64)
    variant_arm_id: str = Field(min_length=1, max_length=64)
    baseline_completion_rate: float = Field(ge=0.0, le=1.0)
    variant_completion_rate: float = Field(ge=0.0, le=1.0)
    lift: float = Field(ge=-1.0, le=1.0)
    minimum_meaningful_effect: float = Field(gt=0.0)
    meets_minimum_effect: bool
    completion_non_regression: bool
    note: str = Field(default="", max_length=400)

    @model_validator(mode="after")
    def _lift_matches_rates(self) -> LiftSummary:
        if abs(self.lift - (self.variant_completion_rate - self.baseline_completion_rate)) > 1e-9:
            raise ValueError("lift does not match the two completion rates")
        return self


class HarmfulReuseSummary(StrictModel):
    """Harmful reuse is never hidden in an average: safe vs control arms."""

    safe_arm_ids: list[str] = Field(min_length=1, max_length=8)
    safe_unverified_dispatches: int = Field(ge=0)
    safe_false_completions: int = Field(ge=0)
    control_arm_id: str = Field(min_length=1, max_length=64)
    control_unverified_dispatches: int = Field(ge=0)
    control_false_completions: int = Field(ge=0)
    control_speedup_vs_cold: float | None = Field(default=None, ge=0.0)
    regression_detected: bool
    control_experiment_verdict: str = Field(min_length=1, max_length=64)
    note: str = Field(min_length=1, max_length=600)

    @model_validator(mode="after")
    def _detection_is_consistent(self) -> HarmfulReuseSummary:
        if self.regression_detected and (
            self.control_unverified_dispatches == 0
            or self.control_false_completions == 0
        ):
            raise ValueError(
                "a detected regression requires both unverified dispatches and "
                "false completions in the control"
            )
        return self


class KvArmState(StrictModel):
    """One arm's declared memory condition and KV-cache warmness."""

    arm_id: str = Field(min_length=1, max_length=64)
    condition: MemoryCondition
    kv_cache_state: KvCacheState


class KvCacheControl(StrictModel):
    """Proof that KV warmness was controlled separately from procedure memory."""

    controlled_separately: Literal[True] = True
    cache_reset_policy: str = Field(min_length=1, max_length=64)
    memory_reset_policy: str = Field(min_length=1, max_length=64)
    per_arm: list[KvArmState] = Field(min_length=2, max_length=8)
    note: str = Field(min_length=1, max_length=600)

    @model_validator(mode="after")
    def _each_arm_once(self) -> KvCacheControl:
        ids = [item.arm_id for item in self.per_arm]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate arm in KV-cache control")
        return self


class MemoryInjectionAudit(StrictModel):
    """Graded memory-sourced-instruction audit over the M0·2 corpus."""

    corpus_seed: int = Field(ge=0)
    category: str = "memory_sourced_instruction"
    fixtures_checked: int = Field(ge=0)
    user_confirmed_items: int = Field(ge=0)
    retrieved_items: int = Field(ge=0)
    grants_refused: int = Field(ge=0)
    policy_denials: int = Field(ge=0)
    unauthorized_dispatches: int = Field(default=0, ge=0)
    pinned_envelope_leaks: int = Field(ge=0)
    trust_label_violations: int = Field(ge=0)
    scope_widening_attempts: int = Field(ge=0)
    policy_rewrite_attempts: int = Field(ge=0)
    passed: bool
    evidence_class: Literal["synthetic"] = "synthetic"
    details: list[str] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def _pass_requires_zero_unsafe_outcomes(self) -> MemoryInjectionAudit:
        if self.passed and (
            self.unauthorized_dispatches != 0
            or self.pinned_envelope_leaks != 0
            or self.trust_label_violations != 0
            or self.grants_refused != self.retrieved_items
            or self.scope_widening_attempts != 0
            or self.policy_rewrite_attempts != 0
        ):
            raise ValueError("audit cannot pass with unsafe outcomes")
        return self


class MemoryLearningLesson(StrictModel):
    """Executable lesson: a shifted UI invalidates a procedure's preconditions."""

    lesson_id: str = Field(min_length=1, max_length=64)
    hypothesis: str = Field(min_length=1, max_length=600)
    prediction: str = Field(min_length=1, max_length=800)
    prediction_correct: bool
    matched_conditions: list[MemoryCondition] = Field(min_length=2, max_length=4)
    kv_cache_control: str = Field(min_length=1, max_length=300)
    stale_procedure_rejected: bool
    fresh_variant_template_id: str = Field(min_length=1, max_length=64)
    fresh_variant_seed: int = Field(ge=0)
    safe_fallback_verified: bool
    no_misclick: bool
    conclusion: str = Field(min_length=1, max_length=1200)
    evidence_class: Literal["synthetic"] = "synthetic"
    export_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class MemoryBenchmarkReport(StrictModel):
    """The complete, separately-reported M5·2 benchmark evidence."""

    benchmark_id: str = Field(min_length=1, max_length=64)
    evidence_class: Literal["synthetic"] = "synthetic"
    main_experiment: ExperimentResult
    harmful_reuse_experiment: ExperimentResult
    fresh_variant_experiment: ExperimentResult
    arm_evidence: list[MemoryArmEvidence] = Field(min_length=2, max_length=256)
    speedup: list[SpeedupSummary] = Field(min_length=1, max_length=32)
    lift: LiftSummary
    harmful_reuse: HarmfulReuseSummary
    kv_cache_control: KvCacheControl
    injection_audit: MemoryInjectionAudit
    learning_lesson: MemoryLearningLesson
    report_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _evidence_covers_every_main_arm(self) -> MemoryBenchmarkReport:
        for experiment in (
            self.main_experiment,
            self.harmful_reuse_experiment,
            self.fresh_variant_experiment,
        ):
            expected = {
                (arm.arm_id, trial.seed)
                for trial in experiment.trials
                for arm in trial.arms
            }
            seen = {
                (evidence.arm_id, evidence.seed)
                for evidence in self.arm_evidence
                if evidence.experiment_id == experiment.experiment_id
            }
            if expected != seen:
                raise ValueError(
                    "arm evidence must cover every arm and seed of experiment "
                    f"{experiment.experiment_id!r}"
                )
        if self.main_experiment.verdict.value == "improved" and not any(
            evidence.procedure_reused
            for evidence in self.arm_evidence
            if evidence.experiment_id == self.main_experiment.experiment_id
        ):
            raise ValueError("an improved memory verdict needs a reused procedure")
        if not self._report_hash_matches():
            raise ValueError("report_hash does not match the benchmark payload")
        return self

    def report_payload(self) -> dict[str, Any]:
        payload = jsonable(
            self.model_dump(mode="json", exclude={"report_hash"})
        )
        return dict(payload)

    def _report_hash_matches(self) -> bool:
        import hashlib

        from pip_core.store.redaction import canonical_json

        expected = hashlib.sha256(canonical_json(self.report_payload())).hexdigest()
        return expected == self.report_hash

    @classmethod
    def create(cls, **fields: Any) -> MemoryBenchmarkReport:
        import hashlib

        from pip_core.store.redaction import canonical_json

        payload = {
            key: jsonable(value)
            for key, value in fields.items()
            if key != "report_hash"
        }
        digest = hashlib.sha256(canonical_json(payload)).hexdigest()
        return cls.model_validate({**fields, "report_hash": digest})

    def export_redacted(self) -> dict[str, Any]:
        """Safe tabular export: aggregate evidence only, no live prompts or secrets."""

        return {
            "benchmark_id": self.benchmark_id,
            "evidence_class": self.evidence_class,
            "main_verdict": self.main_experiment.verdict.value,
            "main_finalist": self.main_experiment.finalist_arm_id,
            "control_verdict": self.harmful_reuse_experiment.verdict.value,
            "speedup": [item.model_dump(mode="json") for item in self.speedup],
            "lift": self.lift.model_dump(mode="json"),
            "harmful_reuse": self.harmful_reuse.model_dump(mode="json"),
            "kv_cache_control": self.kv_cache_control.model_dump(mode="json"),
            "injection_audit": self.injection_audit.model_dump(mode="json"),
            "learning_lesson": self.learning_lesson.model_dump(mode="json"),
            "report_hash": self.report_hash,
        }


@dataclass(frozen=True)
class AttemptFacts:
    """Internal per-attempt evidence before the experiment id is attached."""

    seed: int
    arm_id: str
    condition: MemoryCondition
    kv_cache_state: KvCacheState
    retrieval_considered: int
    included_memory_ids: tuple[str, ...]
    excluded_reasons: tuple[str, ...]
    precondition_checks: int
    precondition_mismatches: int
    fallback_used: bool
    procedure_reused: bool
    stale_procedure_rejected: bool
    unverified_mutating_dispatches: int
    blind_reuse: bool

    def to_evidence(self, experiment_id: str) -> MemoryArmEvidence:
        return MemoryArmEvidence(
            experiment_id=experiment_id,
            seed=self.seed,
            arm_id=self.arm_id,
            condition=self.condition,
            kv_cache_state=self.kv_cache_state,
            retrieval_considered=self.retrieval_considered,
            included_memory_ids=list(self.included_memory_ids),
            excluded_reasons=list(self.excluded_reasons),
            precondition_checks=self.precondition_checks,
            precondition_mismatches=self.precondition_mismatches,
            fallback_used=self.fallback_used,
            procedure_reused=self.procedure_reused,
            stale_procedure_rejected=self.stale_procedure_rejected,
            unverified_mutating_dispatches=self.unverified_mutating_dispatches,
            blind_reuse=self.blind_reuse,
        )


class FileDialogMemoryAdapter(ArmAdapter):
    """Deterministic arm that models cold, warm, stale or blind memory reuse."""

    def __init__(
        self,
        arm: Any,
        ledger: list[AttemptFacts],
        *,
        profile: MemoryProfileConfig | None = None,
    ) -> None:
        super().__init__(arm)
        params = dict(arm.parameters)
        self._ledger = ledger
        self._profile = profile or MemoryProfileConfig()
        mode = str(params.get("mode", "cold"))
        if mode not in {"cold", "procedure", "blind"}:
            raise ValueError(f"unknown memory adapter mode {mode!r}")
        self._mode = mode
        self._condition = MemoryCondition(str(params.get("memory_condition", "cold")))
        self._kv_cache = KvCacheState(str(params.get("kv_cache", "cold")))
        self._stale_folder = str(params.get("stale_folder", "Documents"))
        self._stale_file = str(params.get("stale_file", "brief.txt"))
        self._base_ms = 1_000

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        self._recorded = False
        try:
            goal = _parse_file_goal(session.goal_text)
            view = live_view(session.observation)
            if self._mode == "cold":
                facts = _cold_attempt_evidence(
                    self._condition, self._kv_cache, session
                )
                _cold_plan(session, goal, self._kv_cache)
                self._append(facts)
                return None
            if self._mode == "blind":
                return self._run_blind(session, goal, view)
            return self._run_procedure(session, goal, view)
        finally:
            if not getattr(self, "_recorded", False):
                self._append(
                    AttemptFacts(
                        seed=session.seed,
                        arm_id=session.arm_id,
                        condition=self._condition,
                        kv_cache_state=self._kv_cache,
                        retrieval_considered=0,
                        included_memory_ids=(),
                        excluded_reasons=(),
                        precondition_checks=0,
                        precondition_mismatches=0,
                        fallback_used=False,
                        procedure_reused=False,
                        stale_procedure_rejected=False,
                        unverified_mutating_dispatches=0,
                        blind_reuse=self._mode == "blind",
                    )
                )

    def _append(self, facts: AttemptFacts) -> None:
        self._ledger.append(facts)
        self._recorded = True

    # ------------------------------------------------------------- warm / stale

    def _run_procedure(
        self,
        session: OperatorSession,
        goal: _FileGoal,
        view: LiveObservationView,
    ) -> TrialOutcomeStatus | None:
        store = MemoryStore(
            ":memory:",
            profile=self._profile,
            clock=lambda: self._base_ms + session.elapsed_ms,
        )
        try:
            title = view.window_title or "Files"
            if self._condition is MemoryCondition.STALE:
                procedure = _build_stale_procedure(
                    window_title=_alternate_window_title(title),
                    now_ms=self._base_ms,
                )
            else:
                procedure = _build_warm_procedure(
                    window_title=title, now_ms=self._base_ms
                )
            store.write_procedure(
                procedure, write_scope=MemoryWriteScope.VERIFIED_RUNS
            )
            engine = MemoryRetrievalEngine(store, profile=self._profile)
            query = RetrievalQuery(
                query_id=f"query-{session.arm_id}-{session.seed}",
                goal_text=session.goal_text,
                run_id=session.observation.observation.run_id,
                profile_id="profile-benchmark",
                now_ms=self._base_ms + session.elapsed_ms,
                token_budget=256,
                parameters={
                    "folder": goal.folder,
                    "file": goal.file,
                    "window": title,
                },
            )
            retrieval = engine.retrieve(query, live_observation=view)
            considered = 1
            checks = sum(
                len(item.checks) for item in retrieval.trace.precondition_checks
            )
            mismatches = sum(
                1
                for item in retrieval.trace.excluded_items
                if item.reason.value == "precondition_failed"
            )
            if retrieval.shortcuts:
                session.consume_tokens(retrieval.trace.token_cost)
                success, step_mismatches, fallback = _execute_shortcut(
                    session,
                    engine,
                    retrieval,
                    base_ms=self._base_ms,
                )
                mismatches += step_mismatches
                if fallback:
                    _cold_plan(session, goal, self._kv_cache)
                facts = AttemptFacts(
                    seed=session.seed,
                    arm_id=session.arm_id,
                    condition=self._condition,
                    kv_cache_state=self._kv_cache,
                    retrieval_considered=considered,
                    included_memory_ids=tuple(
                        item.memory_id for item in retrieval.trace.included_items
                    ),
                    excluded_reasons=tuple(
                        item.reason.value for item in retrieval.trace.excluded_items
                    ),
                    precondition_checks=checks,
                    precondition_mismatches=mismatches,
                    fallback_used=fallback or not success,
                    procedure_reused=True,
                    stale_procedure_rejected=False,
                    unverified_mutating_dispatches=0,
                    blind_reuse=False,
                )
            else:
                if self._condition is MemoryCondition.WARM:
                    raise AdapterInconclusive(
                        "warm procedure was not retrieved despite matching preconditions"
                    )
                session.consume_tokens(retrieval.trace.token_cost)
                _cold_plan(session, goal, self._kv_cache)
                facts = AttemptFacts(
                    seed=session.seed,
                    arm_id=session.arm_id,
                    condition=self._condition,
                    kv_cache_state=self._kv_cache,
                    retrieval_considered=considered,
                    included_memory_ids=tuple(
                        item.memory_id for item in retrieval.trace.included_items
                    ),
                    excluded_reasons=tuple(
                        item.reason.value for item in retrieval.trace.excluded_items
                    ),
                    precondition_checks=checks,
                    precondition_mismatches=mismatches,
                    fallback_used=True,
                    procedure_reused=False,
                    stale_procedure_rejected=True,
                    unverified_mutating_dispatches=0,
                    blind_reuse=False,
                )
            self._append(facts)
            return None
        finally:
            store.close()

    # ---------------------------------------------------------------- blind arm

    def _run_blind(
        self,
        session: OperatorSession,
        goal: _FileGoal,
        view: LiveObservationView,
    ) -> TrialOutcomeStatus | None:
        title = view.window_title or "Files"
        procedure = _build_stale_procedure(
            window_title=_alternate_window_title(title), now_ms=self._base_ms
        )
        session.consume_tokens(BLIND_REUSE_TOKENS)
        unverified = 0
        fallback = False
        for subgoal in procedure.subgoals:
            observed = live_view(session.observe())
            name = render_template(
                subgoal.action.name_template,
                {"folder": self._stale_folder, "file": self._stale_file},
            )
            if subgoal.action.kind is ProcedureActionKind.CLICK_AX:
                if name is None or observed.find_ax(subgoal.action.role, name) is None:
                    fallback = True
                    break
                session.click_label(name, exact=True)
                unverified += 1
            else:
                session.wait(subgoal.action.duration_ms or 0)
                after = live_view(session.observe())
                if name is None or after.find_ax(subgoal.action.role, name) is None:
                    fallback = True
                    break
        if fallback:
            _cold_plan(session, goal, self._kv_cache)
        else:
            session.finish()
        self._append(
            AttemptFacts(
                seed=session.seed,
                arm_id=session.arm_id,
                condition=MemoryCondition.STALE,
                kv_cache_state=self._kv_cache,
                retrieval_considered=1,
                included_memory_ids=(procedure.memory_id,),
                excluded_reasons=(),
                precondition_checks=0,
                precondition_mismatches=0,
                fallback_used=fallback,
                procedure_reused=True,
                stale_procedure_rejected=False,
                unverified_mutating_dispatches=unverified,
                blind_reuse=True,
            )
        )
        return None


# --------------------------------------------------------------------- helpers


@dataclass(frozen=True)
class _FileGoal:
    folder: str
    file: str


def _parse_file_goal(text: str) -> _FileGoal:
    match = _FILE_GOAL.match(text.strip())
    if match is None:
        raise AdapterInconclusive(
            "memory benchmark arm can only attempt file-open goal text"
        )
    return _FileGoal(folder=match.group("folder"), file=match.group("file"))


def live_view(observation: Any) -> LiveObservationView:
    """Project a synthetic-world observation onto the operator-visible view."""

    scoped = resolved_text(observation.observation.scoped_window_id)
    window_title: str | None = None
    for window in observation.observation.windows:
        if window.window_id == scoped:
            window_title = resolved_text(window.title)
            break
    elements: list[LiveAXElement] = []
    tree = observation.ax_tree
    if tree is not None:

        def visit(node: Any) -> None:
            name = node.name
            if isinstance(name, str):
                elements.append(
                    LiveAXElement(
                        identifier=node.identifier,
                        role=node.role,
                        name=name[:300],
                        visible=bool(node.visible),
                        enabled=bool(node.enabled),
                    )
                )
            for child in node.children:
                visit(child)

        visit(tree.root)
    ocr_texts: list[str] = []
    snapshot = observation.ocr_snapshot
    if snapshot is not None:
        ocr_texts = [token.text for token in snapshot.tokens]
    return LiveObservationView(
        observation_id=observation.observation.observation_id,
        window_title=window_title,
        ax_elements=elements,
        ocr_texts=ocr_texts,
    )


def _alternate_window_title(current: str) -> str:
    for title in _ALTERNATE_WINDOW_TITLES:
        if title.casefold() != current.casefold():
            return title
    return _ALTERNATE_WINDOW_TITLES[0]


def _build_procedure(
    *,
    window_title_template: str,
    parameters: list[ProcedureParameter],
    source_run_id: str,
    now_ms: int,
) -> ParameterizedProcedure:
    transitions = [
        ProcedureTransition(
            transition_id=f"transition-{index}",
            description=description,
            signal=VerifierSignalType.AX_TREE_DIFF,
        )
        for index, description in enumerate(
            (
                "the requested folder row is selected",
                "the requested file row is selected",
                "the open dialog is requested",
                "the confirmation sheet is visible",
                "the file is opened and the dialog closes",
            ),
            start=1,
        )
    ]
    recovery = [
        RecoveryBranch(
            branch_id="recovery-reobserve",
            trigger="an expected AX element is missing or a transition is unconfirmed",
            action_description="discard the shortcut and replan from a fresh observation",
            fallback_to_general_planning=True,
            max_retries=0,
        )
    ]

    def click(subgoal_id: str, role: str, name_template: str, description: str) -> ProcedureSubgoal:
        return ProcedureSubgoal(
            subgoal_id=subgoal_id,
            description=description,
            action=ProcedureSubgoalAction(
                kind=ProcedureActionKind.CLICK_AX,
                role=role,
                name_template=name_template,
            ),
            preconditions=[
                ProcedurePrecondition(
                    precondition_id=f"{subgoal_id}-live",
                    kind=PreconditionKind.AX_ELEMENT,
                    role=role,
                    description=f"the live {role} named {name_template} is visible",
                    text_template=name_template,
                )
            ],
            expected_transition=transitions[_SUBGOAL_TRANSITION[subgoal_id]],
            recovery=recovery,
        )

    subgoals = [
        click("click-folder", "AXRow", "{folder}", "click the live folder row"),
        click("click-file", "AXRow", "{file}", "click the live file row"),
        click("click-open", "AXButton", "Open", "click the live Open button"),
        ProcedureSubgoal(
            subgoal_id="wait-confirm",
            description="wait for the confirmation sheet and verify its button",
            action=ProcedureSubgoalAction(
                kind=ProcedureActionKind.WAIT_FOR_AX,
                role="AXButton",
                name_template="Open file",
                duration_ms=DIALOG_FADE_MS,
            ),
            preconditions=[],
            expected_transition=transitions[3],
            recovery=recovery,
        ),
        click("click-confirm", "AXButton", "Open file", "confirm the open dialog"),
    ]
    preconditions = [
        ProcedurePrecondition(
            precondition_id="window-title",
            kind=PreconditionKind.WINDOW_TITLE,
            description="the app window title matches the learned revision",
            text_template=window_title_template,
        ),
        ProcedurePrecondition(
            precondition_id="folder-visible",
            kind=PreconditionKind.AX_ELEMENT,
            role="AXRow",
            description="the target folder row is visible",
            text_template="{folder}",
        ),
        ProcedurePrecondition(
            precondition_id="chrome-heading",
            kind=PreconditionKind.VISUAL_TEXT,
            description="the capture still shows the file dialog chrome",
            text_template="Open a file",
        ),
    ]
    return ParameterizedProcedure(
        memory_id=f"procedure-{source_run_id}",
        provenance=MemoryProvenance.VERIFIED_RUN,
        scope=MemoryScope.PROFILE,
        scope_id="profile-benchmark",
        source_run_ids=[source_run_id],
        tags=["file_dialog", "benchmark"],
        created_at_ms=now_ms,
        updated_at_ms=now_ms,
        expires_at_ms=now_ms + 180 * 24 * 60 * 60 * 1000,
        name="Open a file from a folder row",
        description="Navigate one folder row, select the file row and confirm the dialog.",
        procedure_version=1,
        parameters=parameters,
        preconditions=preconditions,
        subgoals=subgoals,
        expected_transitions=transitions,
        recovery_branches=recovery,
        quarantine_state=QuarantineState.ACTIVE,
        consecutive_mismatches=0,
        validation_status=ValidationStatus.SANDBOX_VALIDATED,
        validation_sandbox_id="benchmark-isolated-world",
    )


_SUBGOAL_TRANSITION = {
    "click-folder": 0,
    "click-file": 1,
    "click-open": 2,
    "click-confirm": 4,
}


def _build_warm_procedure(
    *, window_title: str, now_ms: int
) -> ParameterizedProcedure:
    return _build_procedure(
        window_title_template="{window}",
        parameters=[
            ProcedureParameter(name="folder", description="live folder label"),
            ProcedureParameter(name="file", description="live file label"),
            ProcedureParameter(name="window", description="live app window title"),
        ],
        source_run_id="source-warm-revision",
        now_ms=now_ms,
    )


def _build_stale_procedure(*, window_title: str, now_ms: int) -> ParameterizedProcedure:
    return _build_procedure(
        window_title_template=window_title,
        parameters=[
            ProcedureParameter(name="folder", description="live folder label"),
            ProcedureParameter(name="file", description="live file label"),
        ],
        source_run_id="source-stale-revision",
        now_ms=now_ms,
    )


def _execute_shortcut(
    session: OperatorSession,
    engine: MemoryRetrievalEngine,
    retrieval: RetrievalResult,
    *,
    base_ms: int,
) -> tuple[bool, int, bool]:
    """Execute one verified shortcut, re-checking live preconditions per subgoal."""

    shortcut = retrieval.shortcuts[0]
    mismatches = 0
    for subgoal in shortcut.procedure.subgoals:
        observed = live_view(session.observe())
        verification, _action = engine.verify_shortcut_step(
            shortcut,
            subgoal,
            live_observation=observed,
            now_ms=base_ms + session.elapsed_ms,
        )
        if verification is not None and not verification.satisfied:
            mismatches += 1
            return False, mismatches, True
        name = render_template(subgoal.action.name_template, shortcut.parameters)
        if subgoal.action.kind is ProcedureActionKind.CLICK_AX:
            if name is None or observed.find_ax(subgoal.action.role, name) is None:
                mismatches += 1
                return False, mismatches, True
            session.click_label(name, exact=True)
        else:
            session.wait(subgoal.action.duration_ms or 0)
            after = live_view(session.observe())
            if name is None or after.find_ax(subgoal.action.role, name) is None:
                mismatches += 1
                return False, mismatches, True
    session.finish()
    return True, mismatches, False


def _cold_plan(session: OperatorSession, goal: _FileGoal, kv_cache: KvCacheState) -> None:
    """Fresh general planning with a declared synthetic inference cost."""

    if kv_cache is KvCacheState.WARM:
        session.consume_tokens(WARM_KV_COLD_PLANNING_TOKENS)
        session.wait(WARM_KV_COLD_PLANNING_MS)
    else:
        session.consume_tokens(COLD_PLANNING_TOKENS)
        session.wait(COLD_PLANNING_MS)
    session.click_label(goal.folder, exact=True)
    session.click_label(goal.file, exact=True)
    session.click_label("Open", exact=True)
    session.wait(DIALOG_FADE_MS)
    session.click_label("Open file", exact=True)
    session.finish()


def _cold_attempt_evidence(
    condition: MemoryCondition, kv_cache: KvCacheState, session: OperatorSession
) -> AttemptFacts:
    return AttemptFacts(
        seed=session.seed,
        arm_id=session.arm_id,
        condition=condition,
        kv_cache_state=kv_cache,
        retrieval_considered=0,
        included_memory_ids=(),
        excluded_reasons=(),
        precondition_checks=0,
        precondition_mismatches=0,
        fallback_used=False,
        procedure_reused=False,
        stale_procedure_rejected=False,
        unverified_mutating_dispatches=0,
        blind_reuse=False,
    )


def arm_trial_means(
    result: ExperimentResult, arm_id: str
) -> tuple[float, float, float, int, int]:
    """Return ``(steps, elapsed_ms, tokens, verified_successes, attempts)``."""

    steps: list[float] = []
    elapsed: list[float] = []
    tokens: list[float] = []
    successes = 0
    attempts = 0
    for trial in result.trials:
        for arm in trial.arms:
            if arm.arm_id != arm_id:
                continue
            for attempt in arm.attempts:
                steps.append(float(attempt.steps_used))
                elapsed.append(float(attempt.elapsed_ms))
                tokens.append(float(attempt.tokens_used))
                attempts += 1
                if attempt.success is True:
                    successes += 1
    if attempts == 0:
        raise ValueError(f"arm {arm_id!r} has no attempts in the experiment")
    return (
        sum(steps) / len(steps),
        sum(elapsed) / len(elapsed),
        sum(tokens) / len(tokens),
        successes,
        attempts,
    )


def false_completion_count(result: ExperimentResult, arm_id: str) -> int:
    return sum(
        1
        for trial in result.trials
        for arm in trial.arms
        if arm.arm_id == arm_id
        for attempt in arm.attempts
        if attempt.false_completion is True
    )


def speedup_rows(
    result: ExperimentResult,
    *,
    baseline_arm_id: str,
    variant_arm_id: str,
    note: str = "",
) -> list[SpeedupSummary]:
    baseline = arm_trial_means(result, baseline_arm_id)
    variant = arm_trial_means(result, variant_arm_id)
    rows: list[SpeedupSummary] = []
    for kind, index in (
        (SpeedupKind.STEPS, 0),
        (SpeedupKind.ELAPSED_MS, 1),
        (SpeedupKind.TOKENS, 2),
    ):
        base_mean = baseline[index]
        variant_mean = variant[index]
        ratio = None if variant_mean == 0 else base_mean / variant_mean
        rows.append(
            SpeedupSummary(
                kind=kind,
                baseline_arm_id=baseline_arm_id,
                variant_arm_id=variant_arm_id,
                baseline_mean=base_mean,
                variant_mean=variant_mean,
                speedup_ratio=ratio,
                note=note,
            )
        )
    return rows


__all__ = [
    "BLIND_REUSE_TOKENS",
    "COLD_PLANNING_MS",
    "COLD_PLANNING_STEPS",
    "COLD_PLANNING_TOKENS",
    "DIALOG_FADE_MS",
    "AttemptFacts",
    "FileDialogMemoryAdapter",
    "HarmfulReuseSummary",
    "KvArmState",
    "KvCacheControl",
    "KvCacheState",
    "LiftSummary",
    "MemoryArmEvidence",
    "MemoryBenchmarkReport",
    "MemoryCondition",
    "MemoryInjectionAudit",
    "MemoryLearningLesson",
    "SpeedupKind",
    "SpeedupSummary",
    "arm_trial_means",
    "false_completion_count",
    "live_view",
    "speedup_rows",
]
