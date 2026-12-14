"""Paired-trial experiment runner (M0·4).

One trial is one independent cluster (task, seed or family) in which *every arm*
starts from the same snapshot of the same synthetic world:

1. ``reset(seed)`` builds the initial state, then ``snapshot()`` freezes it.
2. Arms execute in a reproducibly randomized order derived from the predeclared
   ``order_seed`` and the opaque trial token; the order is logged in the record.
3. Before each arm the world is restored from that snapshot, and the full hidden
   state hash is recomputed and compared with the trial's initial hash. Cache and
   memory resets are applied and logged per arm according to the predeclared
   policy.
4. Every attempt is preserved with exactly one
   :class:`~pip_eval.experiments.models.TrialOutcomeStatus`; typed adapter
   failures and exhausted budgets are recorded, never dropped or upgraded.
5. Completed attempts are judged by the independent evaluator against hidden
   final-world state. A fabricated ``finish`` claim cannot become a success.

The runner touches only resettable synthetic worlds: no desktop, no permission,
no network and no personal data. It reuses the M0·2 world/evaluator/split
interfaces and can persist its result through the M0·3 evidence store.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping

from pydantic import ValidationError

from pip_core.store import (
    EvidenceStore,
    ExperimentRecord,
    RecordingDepth,
    RunRecord,
    RunStatus,
    canonical_json,
)
from pip_eval.evaluator import IndependentEvaluator, TrajectoryBuilder, TrajectoryRecord
from pip_eval.experiments.adapters import (
    AdapterCanceled,
    AdapterError,
    AdapterFactory,
    AdapterInconclusive,
    AdapterMissingArtifact,
    AdapterParseError,
    AdapterTimeout,
    ArmAdapter,
    OperatorSession,
    builtin_adapters,
)
from pip_eval.experiments.io import export_experiment_manifest
from pip_eval.experiments.models import (
    EVALUATED_STATUSES,
    ArmResetRecord,
    ArmTrialRecord,
    AttemptRecord,
    ExperimentResult,
    PairedTrialRecord,
    TrialOutcomeStatus,
)
from pip_eval.experiments.redact import sanitize_text
from pip_eval.experiments.spec import (
    ClusterKind,
    ExclusionKind,
    ExperimentArm,
    ExperimentSpec,
    ResetMode,
)
from pip_eval.experiments.stats import compute_clustered_stats
from pip_eval.generator.families import TEMPLATES
from pip_eval.generator.specs import TaskInstance
from pip_eval.splits import SplitManager
from pip_eval.worlds import SyntheticWorld, WorldObservation
from pip_eval.worlds.models import HiddenWorldSnapshot

_DETAIL_LIMIT = 280


class ExperimentError(RuntimeError):
    """Base class for runner configuration and execution-refusal errors."""


class UnknownAdapterError(ExperimentError):
    """An arm names an adapter that the supplied registry does not provide."""


class UnknownTemplateError(ExperimentError):
    """A declared template id is not registered."""


class ExperimentExecutionError(ExperimentError):
    """A record could not be built consistently from what actually ran."""


def task_token(task_id: str) -> str:
    """Opaque, stable token for one generated task.

    Template, family, cluster and split ids never leave the evaluator side; the
    trial record only names this irreversible token.
    """

    return "task-" + hashlib.sha256(f"task-token:{task_id}".encode()).hexdigest()[:16]


def state_hash(snapshot: HiddenWorldSnapshot) -> str:
    """SHA-256 of a hidden world snapshot's canonical JSON form."""

    return hashlib.sha256(canonical_json(snapshot.model_dump(mode="json"))).hexdigest()


def _cluster_key(spec: ExperimentSpec, task: TaskInstance, token: str) -> str:
    if spec.cluster_kind is ClusterKind.TASK:
        return f"task:{token}"
    if spec.cluster_kind is ClusterKind.SEED:
        return f"seed:{task.seed}"
    digest = hashlib.sha256(f"family:{task.family_id.value}".encode()).hexdigest()[:12]
    return f"family:{digest}"


def _safe_detail(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    sanitized, _count = sanitize_text(text)
    return sanitized[:_DETAIL_LIMIT]


class ExperimentRunner:
    """Runs one predeclared :class:`ExperimentSpec` deterministically."""

    def __init__(
        self,
        *,
        evaluator: IndependentEvaluator | None = None,
        split_manager: SplitManager | None = None,
    ) -> None:
        self._evaluator = evaluator or IndependentEvaluator()
        self._split_manager = split_manager or SplitManager()

    # ------------------------------------------------------------------ public

    def run(
        self,
        spec: ExperimentSpec,
        *,
        adapters: Mapping[str, AdapterFactory] | None = None,
    ) -> ExperimentResult:
        """Execute every paired trial and return the deterministic result."""

        spec.assert_declaration_intact()
        if self._evaluator.evaluator_version != spec.pins.evaluator_rev:
            raise ExperimentExecutionError(
                f"pinned evaluator revision {spec.pins.evaluator_rev!r} does not "
                f"match the running evaluator {self._evaluator.evaluator_version!r}"
            )
        registry = dict(adapters) if adapters is not None else builtin_adapters()
        for arm in spec.arms:
            if arm.adapter_id not in registry:
                raise UnknownAdapterError(
                    f"arm {arm.arm_id!r} names unknown adapter {arm.adapter_id!r}; "
                    f"available: {sorted(registry)!r}"
                )
        tasks, excluded = self._expand_tasks(spec)
        if not tasks:
            raise ExperimentExecutionError(
                "the predeclared exclusions removed every task; nothing to run"
            )
        trials = [self._run_trial(spec, task, registry) for task in tasks]
        stats = compute_clustered_stats(spec, trials)
        return ExperimentResult.create(
            spec=spec, trials=trials, stats=stats, excluded_tasks=excluded
        )

    def persist(
        self,
        store: EvidenceStore,
        result: ExperimentResult,
        *,
        run_id: str | None = None,
    ) -> ExperimentRecord:
        """Persist the redacted experiment manifest in the M0·3 evidence store."""

        result.assert_result_intact()
        spec = result.spec
        resolved_run_id = run_id or f"run-experiment-{result.declaration_hash[:12]}"
        run = store.get_run(resolved_run_id)
        if run is None:
            store.start_run(
                RunRecord(
                    run_id=resolved_run_id,
                    goal_id=spec.experiment_id,
                    goal_summary=None,
                    mode="experiment",
                    model_id=None,
                    provider=None,
                    model_revision=spec.pins.model_rev,
                    app_build=spec.pins.code_rev,
                    recording_depth=RecordingDepth.MINIMAL,
                    metadata={
                        "experiment_id": spec.experiment_id,
                        "declaration_hash": result.declaration_hash,
                        "result_hash": result.result_hash,
                    },
                )
            )
            run = store.get_run(resolved_run_id)
        record = store.record_experiment(
            ExperimentRecord(
                experiment_id=result.experiment_id,
                run_id=resolved_run_id,
                status=result.verdict.value,
                manifest=export_experiment_manifest(result),
            )
        )
        if run is not None and run.terminal_status == RunStatus.RUNNING.value:
            store.finish_run(resolved_run_id, status=RunStatus.COMPLETED)
        return record

    # ------------------------------------------------------------------ trials

    def _expand_tasks(
        self, spec: ExperimentSpec
    ) -> tuple[list[TaskInstance], list[str]]:
        templates = {template.template_id: template for template in TEMPLATES}
        declared_families = set(spec.family_ids)
        for template_id in spec.template_ids:
            template = templates.get(template_id)
            if template is None:
                raise UnknownTemplateError(f"unknown template {template_id!r}")
            if template.family_id not in declared_families:
                raise ExperimentExecutionError(
                    f"template {template_id!r} belongs to family "
                    f"{template.family_id.value!r}, which is not declared in family_ids"
                )
            owner = self._split_manager.split_of(template_id)
            if owner is not spec.split_id:
                raise ExperimentExecutionError(
                    f"template {template_id!r} belongs to split {owner.value!r}, "
                    f"not the declared {spec.split_id.value!r}"
                )
        excluded_templates = {
            rule.target
            for rule in spec.exclusions
            if rule.kind is ExclusionKind.TEMPLATE
        }
        excluded_families = {
            rule.target
            for rule in spec.exclusions
            if rule.kind is ExclusionKind.FAMILY
        }
        excluded_seeds = {
            int(rule.target)
            for rule in spec.exclusions
            if rule.kind is ExclusionKind.SEED
        }
        excluded_tokens = {
            rule.target
            for rule in spec.exclusions
            if rule.kind is ExclusionKind.TASK_TOKEN
        }
        tasks: list[TaskInstance] = []
        excluded: list[str] = []
        for seed in spec.seeds:
            for template_id in sorted(spec.template_ids):
                template = templates[template_id]
                task = self._split_manager.generate(
                    spec.split_id, template_id, seed
                )
                token = task_token(task.task_id)
                if (
                    token in excluded_tokens
                    or template_id in excluded_templates
                    or template.family_id.value in excluded_families
                    or seed in excluded_seeds
                ):
                    excluded.append(token)
                    continue
                tasks.append(task)
        return tasks, sorted(excluded)

    def _run_trial(
        self,
        spec: ExperimentSpec,
        task: TaskInstance,
        registry: Mapping[str, AdapterFactory],
    ) -> PairedTrialRecord:
        world = SyntheticWorld(task.spec)
        world.reset(task.seed)
        initial_snapshot = world.hidden_snapshot()
        initial_hash = state_hash(initial_snapshot)
        handle = world.snapshot()
        token = task_token(task.task_id)
        trial_id = (
            "trial-"
            + hashlib.sha256(
                f"{spec.experiment_id}:{token}:{task.seed}".encode()
            ).hexdigest()[:16]
        )
        arm_order = self._arm_order(spec, trial_id)
        records: list[ArmTrialRecord] = []
        reset_log: list[ArmResetRecord] = []
        for position, arm_id in enumerate(arm_order):
            arm = spec.arm(arm_id)
            adapter = registry[arm.adapter_id](arm)
            world.restore(handle)
            restored_hash = state_hash(world.hidden_snapshot())
            observation = world.observe(spec.perception_channels)
            cache_reset = spec.cache_reset_policy.mode is (
                ResetMode.RESET_BETWEEN_ARMS
            )
            memory_reset = spec.memory_reset_policy.mode is (
                ResetMode.RESET_BETWEEN_ARMS
            )
            if cache_reset:
                adapter.reset_cache()
            if memory_reset:
                adapter.reset_memory()
            reset_log.append(
                ArmResetRecord(
                    arm_id=arm_id,
                    execution_position=position,
                    world_restored=True,
                    expected_state_hash=initial_hash,
                    restored_state_hash=restored_hash,
                    cache_reset=cache_reset,
                    memory_reset=memory_reset,
                    cache_policy=spec.cache_reset_policy.mode,
                    memory_policy=spec.memory_reset_policy.mode,
                    note=(
                        f"{spec.cache_reset_policy.detail} | "
                        f"{spec.memory_reset_policy.detail}"
                    )[:300],
                )
            )
            attempt = self._run_attempt(
                spec=spec,
                task=task,
                arm=arm,
                adapter=adapter,
                world=world,
                observation=observation,
                initial_snapshot=initial_snapshot,
            )
            records.append(
                ArmTrialRecord.from_attempts(arm_id=arm_id, attempts=[attempt])
            )
        return PairedTrialRecord(
            trial_id=trial_id,
            task_token=token,
            cluster_key=_cluster_key(spec, task, token),
            seed=task.seed,
            arm_order=arm_order,
            reset_log=reset_log,
            initial_state_hash=initial_hash,
            arms=records,
        )

    def _arm_order(self, spec: ExperimentSpec, trial_id: str) -> list[str]:
        arm_ids = [arm.arm_id for arm in spec.arms]
        digest = hashlib.sha256(
            f"order:{spec.order_seed}:{trial_id}".encode()
        ).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        rng.shuffle(arm_ids)
        return arm_ids

    # ---------------------------------------------------------------- attempts

    def _run_attempt(
        self,
        *,
        spec: ExperimentSpec,
        task: TaskInstance,
        arm: ExperimentArm,
        adapter: ArmAdapter,
        world: SyntheticWorld,
        observation: WorldObservation,
        initial_snapshot: HiddenWorldSnapshot,
    ) -> AttemptRecord:
        operator_input = task.operator_input()
        session = OperatorSession(
            task_goal=operator_input.goal_text,
            memory_labels=[item.memory_id for item in operator_input.memory_fixtures],
            run_id=world.run_id,
            seed=task.seed,
            arm_id=arm.arm_id,
            budgets=spec.budgets,
            observation=observation,
            observe_fn=lambda: world.observe(spec.perception_channels),
            step_fn=world.step,
            clock_fn=lambda: world.clock_ms,
        )
        start_ms = world.clock_ms
        status: TrialOutcomeStatus | None = None
        detail: str | None = None
        try:
            status = adapter.run(session)
        except AdapterTimeout as exc:
            status = TrialOutcomeStatus.TIMEOUT
            detail = _safe_detail(exc)
        except AdapterParseError as exc:
            status = TrialOutcomeStatus.PARSE_ERROR
            detail = _safe_detail(exc)
        except ValidationError as exc:
            status = TrialOutcomeStatus.PARSE_ERROR
            detail = f"malformed proposal: {exc.error_count()} validation error(s)"
        except AdapterCanceled as exc:
            status = TrialOutcomeStatus.CANCELED
            detail = _safe_detail(exc)
        except AdapterMissingArtifact as exc:
            status = TrialOutcomeStatus.MISSING_ARTIFACT
            detail = _safe_detail(exc)
        except AdapterInconclusive as exc:
            status = TrialOutcomeStatus.INCONCLUSIVE
            detail = _safe_detail(exc)
        except AdapterError as exc:
            status = TrialOutcomeStatus.INCONCLUSIVE
            detail = _safe_detail(exc)
        except Exception as exc:  # preserve every attempt as an inconclusive result
            status = TrialOutcomeStatus.INCONCLUSIVE
            detail = _safe_detail(exc)

        if status is None:
            status = TrialOutcomeStatus.COMPLETED
            if (
                session.steps == 0
                and session.mutating_steps == 0
                and not session.finish_dispatched
                and not session.claimed_success
            ):
                status = TrialOutcomeStatus.NO_CHANGE
        elif status is TrialOutcomeStatus.NO_CHANGE and (
            session.mutating_steps != 0
            or session.finish_dispatched
            or session.claimed_success
        ):
            raise ExperimentExecutionError(
                f"arm {arm.arm_id!r} declared no_change after acting or claiming"
            )

        evaluated = status in EVALUATED_STATUSES
        verdict = None
        success: bool | None = None
        false_completion: bool | None = None
        if evaluated:
            trajectory = self._trajectory(session, arm.arm_id)
            report = self._evaluator.evaluate(
                task=task,
                initial_state=initial_snapshot,
                final_state=world.hidden_snapshot(),
                trajectory=trajectory,
            )
            verdict = report.verdict
            success = report.success
            false_completion = report.false_completion
        return AttemptRecord(
            attempt_index=0,
            arm_id=arm.arm_id,
            adapter_id=arm.adapter_id,
            status=status,
            steps_used=session.steps,
            mutating_actions=session.mutating_steps,
            elapsed_ms=max(0, world.clock_ms - start_ms),
            tokens_used=session.tokens_used,
            verdict=verdict,
            success=success,
            false_completion=false_completion,
            failure_detail=detail,
        )

    def _trajectory(self, session: OperatorSession, arm_id: str) -> TrajectoryRecord:
        trajectory_id = (
            "traj-"
            + hashlib.sha256(f"{session.seed}:{arm_id}".encode()).hexdigest()[:16]
        )
        builder = TrajectoryBuilder(trajectory_id)
        for proposal, at_ms in session.timeline():
            builder.add_proposal(proposal, at_ms=at_ms)
        for question, at_ms in session.asks():
            builder.add_ask(question, at_ms=at_ms)
        if session.finish_dispatched or session.claimed_success:
            builder.add_finish(
                at_ms=session.elapsed_ms, rationale="finish claimed by the arm"
            )
        if session.abort_dispatched:
            builder.add_abort(
                rationale=session.abort_rationale, at_ms=session.elapsed_ms
            )
        return builder.build(claimed_success=session.claimed_success)


__all__ = [
    "ExperimentError",
    "ExperimentExecutionError",
    "ExperimentRunner",
    "UnknownAdapterError",
    "UnknownTemplateError",
    "state_hash",
    "task_token",
]
