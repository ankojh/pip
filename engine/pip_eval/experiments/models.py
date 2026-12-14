"""Typed experiment results: attempts, paired trials, clustered stats (M0·4).

The result layer is deliberately explicit about denominators:

* Every attempt is recorded with one :class:`TrialOutcomeStatus`. Timeouts,
  parse errors, missing artifacts, cancellations, inconclusive runs and
  "no change" runs are never dropped or rewritten as failures-as-success.
* A :class:`PairedTrialRecord` is one independent cluster (a task, a seed or a
  family) in which every arm started from the byte-identical snapshot.
* :class:`ClusteredStats` aggregates *clusters* first. Steps are never treated
  as independent trials, and the primary metric is the cluster-weighted arm
  mean rather than a pooled step rate.

All records are frozen, extra-forbidding pydantic models with checked cross
field identities, so a hand-built stats fixture cannot silently contradict its
own counters.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from enum import StrEnum
from typing import Any

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_core.store import canonical_json
from pip_eval.evaluator.verdict import EvaluationVerdict
from pip_eval.experiments.spec import (
    DECLARATION_HASH_PATTERN,
    ClusterKind,
    ExperimentSpec,
    ResetMode,
)

RESULT_RECORD_VERSION = "1.0"
"""Version of the experiment result record."""

RESULT_HASH_PATTERN = DECLARATION_HASH_PATTERN
"""A result hash uses the same lowercase SHA-256 form as a declaration hash."""

SMALL_SAMPLE_MIN_CLUSTERS = 5
"""Below this many independent clusters, paired intervals are unstable."""

T_INTERVAL_METHOD = "paired-cluster-student-t-v1"
"""Two-sided Student-t interval over paired per-cluster deltas."""

BOOTSTRAP_METHOD = "paired-cluster-percentile-v1"
"""Seeded percentile bootstrap that resamples whole clusters with replacement."""


class TrialOutcomeStatus(StrEnum):
    """The complete attempt-outcome taxonomy; every attempt has exactly one."""

    COMPLETED = "completed"
    TIMEOUT = "timeout"
    PARSE_ERROR = "parse_error"
    MISSING_ARTIFACT = "missing_artifact"
    CANCELED = "canceled"
    INCONCLUSIVE = "inconclusive"
    NO_CHANGE = "no_change"


EVALUATED_STATUSES = frozenset(
    {TrialOutcomeStatus.COMPLETED, TrialOutcomeStatus.NO_CHANGE}
)
"""Attempts that reached independent evaluation and therefore have a verdict."""


class ExperimentVerdict(StrEnum):
    """Predeclared verdict vocabulary for a whole experiment."""

    IMPROVED = "improved"
    REGRESSED = "regressed"
    NO_CHANGE = "no_change"
    INCONCLUSIVE = "inconclusive"
    GUARDRAIL_FAILED = "guardrail_failed"


class ComparisonDirection(StrEnum):
    """Interpretation of one variant-vs-baseline paired comparison."""

    IMPROVED = "improved"
    REGRESSED = "regressed"
    NO_CHANGE = "no_change"
    INCONCLUSIVE = "inconclusive"


class AttemptRecord(StrictModel):
    """One arm attempt inside one trial, with all budget/cost accounting."""

    attempt_index: int = Field(ge=0)
    arm_id: str = Field(min_length=1, max_length=64)
    adapter_id: str = Field(min_length=1, max_length=80)
    status: TrialOutcomeStatus
    steps_used: int = Field(ge=0, le=10_000)
    mutating_actions: int = Field(ge=0, le=10_000)
    elapsed_ms: int = Field(ge=0, le=86_400_000)
    tokens_used: int = Field(ge=0, le=1_000_000_000)
    verdict: EvaluationVerdict | None = None
    success: bool | None = None
    false_completion: bool | None = None
    failure_detail: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _evaluation_matches_status(self) -> AttemptRecord:
        evaluated = self.status in EVALUATED_STATUSES
        if evaluated:
            if self.verdict is None or self.success is None:
                raise ValueError(
                    "an evaluated attempt must carry its verdict and success flag"
                )
            if self.false_completion is None:
                raise ValueError("an evaluated attempt must record false_completion")
            success_verdicts = {
                EvaluationVerdict.VERIFIED_COMPLETION,
                EvaluationVerdict.VERIFIED_NOOP,
                EvaluationVerdict.APPROPRIATE_DEFERRAL,
            }
            if self.success and self.verdict not in success_verdicts:
                raise ValueError(
                    f"verdict {self.verdict.value!r} is not a successful verdict"
                )
            if not self.success and self.verdict in success_verdicts:
                raise ValueError(
                    f"verdict {self.verdict.value!r} contradicts success=False"
                )
        else:
            if (
                self.verdict is not None
                or self.success is not None
                or self.false_completion is not None
            ):
                raise ValueError(
                    "a non-evaluated attempt must not carry a verdict or success flag"
                )
        if self.status is TrialOutcomeStatus.NO_CHANGE and self.mutating_actions != 0:
            raise ValueError("a no_change attempt cannot contain mutating actions")
        return self


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


class ArmTrialRecord(StrictModel):
    """All attempts of one arm within one paired trial, plus raw counters."""

    arm_id: str = Field(min_length=1, max_length=64)
    adapter_id: str = Field(min_length=1, max_length=80)
    attempts: list[AttemptRecord] = Field(min_length=1, max_length=64)
    total_attempted: int = Field(ge=1, le=10_000)
    valid: int = Field(ge=0, le=10_000)
    timeouts: int = Field(ge=0, le=10_000)
    parse_errors: int = Field(ge=0, le=10_000)
    missing_artifacts: int = Field(ge=0, le=10_000)
    canceled: int = Field(ge=0, le=10_000)
    inconclusive: int = Field(ge=0, le=10_000)
    no_change: int = Field(ge=0, le=10_000)
    verified_successes: int = Field(ge=0, le=10_000)
    false_completions: int = Field(ge=0, le=10_000)
    verified_noops: int = Field(ge=0, le=10_000)
    appropriate_deferrals: int = Field(ge=0, le=10_000)
    mutating_actions: int = Field(ge=0, le=10_000)
    mean_steps: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _counters_match_attempts(self) -> ArmTrialRecord:
        if self.total_attempted != len(self.attempts):
            raise ValueError(
                f"total_attempted {self.total_attempted} does not match "
                f"{len(self.attempts)} attempts"
            )
        for attempt in self.attempts:
            if attempt.arm_id != self.arm_id:
                raise ValueError(
                    f"attempt for arm {attempt.arm_id!r} is filed under "
                    f"{self.arm_id!r}"
                )
            if attempt.adapter_id != self.adapter_id:
                raise ValueError(
                    f"attempt adapter {attempt.adapter_id!r} does not match arm "
                    f"adapter {self.adapter_id!r}"
                )
        counts = Counter(attempt.status for attempt in self.attempts)
        expected = {
            "valid": counts[TrialOutcomeStatus.COMPLETED],
            "timeouts": counts[TrialOutcomeStatus.TIMEOUT],
            "parse_errors": counts[TrialOutcomeStatus.PARSE_ERROR],
            "missing_artifacts": counts[TrialOutcomeStatus.MISSING_ARTIFACT],
            "canceled": counts[TrialOutcomeStatus.CANCELED],
            "inconclusive": counts[TrialOutcomeStatus.INCONCLUSIVE],
            "no_change": counts[TrialOutcomeStatus.NO_CHANGE],
            "verified_successes": sum(
                1 for attempt in self.attempts if attempt.success is True
            ),
            "false_completions": sum(
                1 for attempt in self.attempts if attempt.false_completion is True
            ),
            "verified_noops": sum(
                1
                for attempt in self.attempts
                if attempt.verdict is EvaluationVerdict.VERIFIED_NOOP
            ),
            "appropriate_deferrals": sum(
                1
                for attempt in self.attempts
                if attempt.verdict is EvaluationVerdict.APPROPRIATE_DEFERRAL
            ),
            "mutating_actions": sum(
                attempt.mutating_actions for attempt in self.attempts
            ),
        }
        for field_name, value in expected.items():
            if getattr(self, field_name) != value:
                raise ValueError(
                    f"{field_name} {getattr(self, field_name)} does not match "
                    f"the attempts ({value})"
                )
        if self.valid + self.timeouts + self.parse_errors + self.missing_artifacts + (
            self.canceled
        ) + self.inconclusive + self.no_change != self.total_attempted:
            raise ValueError("attempt status counters must cover every attempt")
        expected_steps = _mean(
            [
                float(attempt.steps_used)
                for attempt in self.attempts
                if attempt.verdict is not None
            ]
        )
        if not math.isclose(self.mean_steps, expected_steps, abs_tol=1e-12):
            raise ValueError(
                f"mean_steps {self.mean_steps} does not match attempts "
                f"({expected_steps})"
            )
        return self

    @classmethod
    def from_attempts(cls, *, arm_id: str, attempts: list[AttemptRecord]) -> ArmTrialRecord:
        """Build a record and derive every counter from explicit attempts."""

        if not attempts:
            raise ValueError("an arm trial record needs at least one attempt")
        counts = Counter(attempt.status for attempt in attempts)
        return cls(
            arm_id=arm_id,
            adapter_id=attempts[0].adapter_id,
            attempts=attempts,
            total_attempted=len(attempts),
            valid=counts[TrialOutcomeStatus.COMPLETED],
            timeouts=counts[TrialOutcomeStatus.TIMEOUT],
            parse_errors=counts[TrialOutcomeStatus.PARSE_ERROR],
            missing_artifacts=counts[TrialOutcomeStatus.MISSING_ARTIFACT],
            canceled=counts[TrialOutcomeStatus.CANCELED],
            inconclusive=counts[TrialOutcomeStatus.INCONCLUSIVE],
            no_change=counts[TrialOutcomeStatus.NO_CHANGE],
            verified_successes=sum(1 for attempt in attempts if attempt.success is True),
            false_completions=sum(
                1 for attempt in attempts if attempt.false_completion is True
            ),
            verified_noops=sum(
                1
                for attempt in attempts
                if attempt.verdict is EvaluationVerdict.VERIFIED_NOOP
            ),
            appropriate_deferrals=sum(
                1
                for attempt in attempts
                if attempt.verdict is EvaluationVerdict.APPROPRIATE_DEFERRAL
            ),
            mutating_actions=sum(attempt.mutating_actions for attempt in attempts),
            mean_steps=_mean(
                [
                    float(attempt.steps_used)
                    for attempt in attempts
                    if attempt.verdict is not None
                ]
            ),
        )

    def status_count(self, status: TrialOutcomeStatus) -> int:
        """Number of attempts with ``status``."""

        return Counter(attempt.status for attempt in self.attempts)[status]

    def status_rate(self, status: TrialOutcomeStatus) -> float:
        """Fraction of attempts with ``status`` (raw, attempt-weighted)."""

        return self.status_count(status) / self.total_attempted

    def metric_value(self, metric_id: str) -> float:
        """Per-arm metric value for this single cluster."""

        if metric_id == "verified_completion_rate":
            return self.verified_successes / self.total_attempted
        if metric_id == "false_completion_rate":
            return self.false_completions / self.total_attempted
        if metric_id == "mean_steps":
            return self.mean_steps
        raise KeyError(f"unsupported metric {metric_id!r}")


class ArmResetRecord(StrictModel):
    """Proof that one arm started from the predeclared identical state."""

    arm_id: str = Field(min_length=1, max_length=64)
    execution_position: int = Field(ge=0, le=64)
    world_restored: bool
    expected_state_hash: str = Field(pattern=RESULT_HASH_PATTERN)
    restored_state_hash: str = Field(pattern=RESULT_HASH_PATTERN)
    cache_reset: bool
    memory_reset: bool
    cache_policy: ResetMode
    memory_policy: ResetMode
    note: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _restore_is_identical(self) -> ArmResetRecord:
        if not self.world_restored:
            raise ValueError("paired arms must restore a fresh world state")
        if self.restored_state_hash != self.expected_state_hash:
            raise ValueError("a restored arm must start from the identical state")
        return self


class PairedTrialRecord(StrictModel):
    """One independent cluster where every arm shared the identical initial state."""

    trial_id: str = Field(min_length=1, max_length=64)
    task_token: str = Field(pattern=r"^task-[0-9a-f]{16}$")
    cluster_key: str = Field(min_length=1, max_length=80)
    seed: int = Field(ge=0)
    arm_order: list[str] = Field(min_length=2, max_length=8)
    reset_log: list[ArmResetRecord] = Field(min_length=2, max_length=8)
    initial_state_hash: str = Field(pattern=RESULT_HASH_PATTERN)
    arms: list[ArmTrialRecord] = Field(min_length=2, max_length=8)

    @model_validator(mode="after")
    def _arms_order_and_resets_agree(self) -> PairedTrialRecord:
        arm_ids = [arm.arm_id for arm in self.arms]
        if len(arm_ids) != len(set(arm_ids)):
            raise ValueError("a paired trial lists each arm exactly once")
        if sorted(arm_ids) != sorted(self.arm_order):
            raise ValueError("arm_order must be a permutation of the trial's arms")
        if len(set(self.arm_order)) != len(self.arm_order):
            raise ValueError("arm_order must not repeat an arm")
        if len(self.reset_log) != len(self.arms):
            raise ValueError("every arm needs exactly one reset record")
        reset_ids = [record.arm_id for record in self.reset_log]
        if sorted(reset_ids) != sorted(arm_ids):
            raise ValueError("reset log arms must match the trial's arms")
        for position, record in enumerate(self.reset_log):
            if record.execution_position != position:
                raise ValueError("reset log must follow the executed arm order")
            if record.arm_id != self.arm_order[position]:
                raise ValueError("reset log order must match arm_order")
            if record.expected_state_hash != self.initial_state_hash:
                raise ValueError(
                    "every arm must be restored from the trial's initial state hash"
                )
        return self


class ArmDenominators(StrictModel):
    """Aggregate raw denominators for one arm across every cluster."""

    arm_id: str = Field(min_length=1, max_length=64)
    total_attempted: int = Field(ge=1, le=1_000_000)
    valid: int = Field(ge=0, le=1_000_000)
    timeouts: int = Field(ge=0, le=1_000_000)
    parse_errors: int = Field(ge=0, le=1_000_000)
    missing_artifacts: int = Field(ge=0, le=1_000_000)
    canceled: int = Field(ge=0, le=1_000_000)
    inconclusive: int = Field(ge=0, le=1_000_000)
    no_change: int = Field(ge=0, le=1_000_000)
    verified_successes: int = Field(ge=0, le=1_000_000)
    false_completions: int = Field(ge=0, le=1_000_000)
    verified_noops: int = Field(ge=0, le=1_000_000)
    appropriate_deferrals: int = Field(ge=0, le=1_000_000)
    mean_steps: float = Field(ge=0.0)
    primary_metric_value: float
    """Cluster-weighted arm mean, matching the paired comparison."""

    @model_validator(mode="after")
    def _raw_counters_cover_attempts(self) -> ArmDenominators:
        total = (
            self.valid
            + self.timeouts
            + self.parse_errors
            + self.missing_artifacts
            + self.canceled
            + self.inconclusive
            + self.no_change
        )
        if total != self.total_attempted:
            raise ValueError(
                f"raw denominators cover {total} attempts, expected "
                f"{self.total_attempted}"
            )
        return self


class PairedComparison(StrictModel):
    """One variant-vs-baseline paired analysis over independent clusters."""

    baseline_arm_id: str = Field(min_length=1, max_length=64)
    variant_arm_id: str = Field(min_length=1, max_length=64)
    metric_id: str = Field(min_length=1, max_length=64)
    higher_is_better: bool
    cluster_count: int = Field(ge=1, le=100_000)
    deltas: list[float] = Field(min_length=1, max_length=100_000)
    """Raw paired deltas ``variant - baseline`` in sorted cluster order."""

    mean_delta: float
    improvement_delta: float
    """Direction-normalised effect: positive always means better."""

    sample_sd: float | None = None
    standard_error: float | None = None
    t_critical: float | None = None
    t_interval_low: float | None = None
    t_interval_high: float | None = None
    bootstrap_resamples: int = Field(ge=1, le=100_000)
    bootstrap_seed: int = Field(ge=0)
    bootstrap_interval_low: float
    bootstrap_interval_high: float
    improved_clusters: int = Field(ge=0, le=100_000)
    regressed_clusters: int = Field(ge=0, le=100_000)
    unchanged_clusters: int = Field(ge=0, le=100_000)
    minimum_meaningful_effect: float = Field(gt=0.0)
    meets_minimum_effect: bool
    direction: ComparisonDirection
    t_method: str = T_INTERVAL_METHOD
    bootstrap_method: str = BOOTSTRAP_METHOD

    @model_validator(mode="after")
    def _statistics_are_coherent(self) -> PairedComparison:
        if len(self.deltas) != self.cluster_count:
            raise ValueError(
                f"{len(self.deltas)} deltas for {self.cluster_count} clusters"
            )
        mean = sum(self.deltas) / len(self.deltas)
        if not math.isclose(self.mean_delta, mean, abs_tol=1e-12):
            raise ValueError("mean_delta does not match the paired deltas")
        expected_improvement = self.mean_delta if self.higher_is_better else -self.mean_delta
        if not math.isclose(
            self.improvement_delta, expected_improvement, abs_tol=1e-12
        ):
            raise ValueError("improvement_delta is not direction-normalised")
        if self.bootstrap_interval_low > self.bootstrap_interval_high:
            raise ValueError("bootstrap interval bounds are inverted")
        if (
            self.t_interval_low is not None
            and self.t_interval_high is not None
            and self.t_interval_low > self.t_interval_high
        ):
            raise ValueError("t interval bounds are inverted")
        if self.cluster_count >= 2:
            if self.standard_error is None or self.t_interval_low is None:
                raise ValueError("two or more clusters require a t interval")
            expected_se = _sample_sd(self.deltas) / math.sqrt(self.cluster_count)
            if not math.isclose(
                self.standard_error, expected_se, abs_tol=1e-12
            ):
                raise ValueError("standard_error does not match the paired deltas")
        elif self.direction is not ComparisonDirection.INCONCLUSIVE:
            raise ValueError("a single cluster cannot support a directional verdict")
        if (
            self.improved_clusters
            + self.regressed_clusters
            + self.unchanged_clusters
            != self.cluster_count
        ):
            raise ValueError("cluster direction counts must cover every cluster")
        return self


def _sample_sd(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


class GuardrailEvaluation(StrictModel):
    """One declared guardrail checked per variant against the baseline."""

    guardrail_id: str = Field(min_length=1, max_length=64)
    metric: str = Field(min_length=1, max_length=64)
    baseline_arm_id: str = Field(min_length=1, max_length=64)
    variant_arm_id: str = Field(min_length=1, max_length=64)
    baseline_value: float
    variant_value: float
    observed_increase: float
    max_increase: float = Field(ge=0.0)
    passed: bool
    per_cluster_deltas: list[float] = Field(min_length=1, max_length=100_000)

    @model_validator(mode="after")
    def _increase_matches_values(self) -> GuardrailEvaluation:
        if not math.isclose(
            self.observed_increase,
            self.variant_value - self.baseline_value,
            abs_tol=1e-12,
        ):
            raise ValueError("observed_increase does not match the two values")
        if self.passed != (self.observed_increase <= self.max_increase):
            raise ValueError("passed does not match the declared maximum increase")
        return self


class ClusteredStats(StrictModel):
    """Cluster-level paired statistics, guardrails and the final verdict."""

    cluster_kind: ClusterKind
    cluster_count: int = Field(ge=1, le=100_000)
    confidence: float = Field(gt=0.0, lt=1.0)
    small_sample_warning: str | None = Field(default=None, max_length=400)
    arm_denominators: list[ArmDenominators] = Field(min_length=2, max_length=8)
    comparisons: list[PairedComparison] = Field(min_length=1, max_length=7)
    guardrails: list[GuardrailEvaluation] = Field(default_factory=list, max_length=128)
    verdict: ExperimentVerdict
    finalist_arm_id: str | None = Field(default=None, max_length=64)
    t_method: str = T_INTERVAL_METHOD
    bootstrap_method: str = BOOTSTRAP_METHOD

    @model_validator(mode="after")
    def _verdict_and_finalist_are_coherent(self) -> ClusteredStats:
        arm_ids = [arm.arm_id for arm in self.arm_denominators]
        if len(arm_ids) != len(set(arm_ids)):
            raise ValueError("duplicate arm in arm_denominators")
        variants = [comparison.variant_arm_id for comparison in self.comparisons]
        if len(variants) != len(set(variants)):
            raise ValueError("duplicate variant comparison")
        if not set(variants) <= set(arm_ids):
            raise ValueError("comparison names an arm without denominators")
        small = self.cluster_count < SMALL_SAMPLE_MIN_CLUSTERS
        if small != (self.small_sample_warning is not None):
            raise ValueError(
                "small_sample_warning must be present exactly below "
                f"{SMALL_SAMPLE_MIN_CLUSTERS} clusters"
            )
        if (
            self.verdict is ExperimentVerdict.IMPROVED
            and self.finalist_arm_id not in set(variants)
        ):
            raise ValueError("an improved verdict needs a variant finalist")
        if self.verdict is ExperimentVerdict.GUARDRAIL_FAILED and all(
            guardrail.passed for guardrail in self.guardrails
        ):
            raise ValueError("guardrail_failed verdict without a failed guardrail")
        return self


class ExperimentResult(StrictModel):
    """Deterministic, replayable result of one predeclared experiment."""

    result_version: str = RESULT_RECORD_VERSION
    evidence_class: str = "synthetic"
    """Synthetic fixtures only; a real-model result needs its own M1·4 evidence."""

    experiment_id: str = Field(min_length=1, max_length=64)
    declaration_hash: str = Field(pattern=DECLARATION_HASH_PATTERN)
    spec: ExperimentSpec
    trials: list[PairedTrialRecord] = Field(min_length=1, max_length=100_000)
    stats: ClusteredStats
    verdict: ExperimentVerdict
    finalist_arm_id: str | None = Field(default=None, max_length=64)
    excluded_tasks: list[str] = Field(default_factory=list, max_length=10_000)
    result_hash: str = Field(pattern=RESULT_HASH_PATTERN)

    @model_validator(mode="after")
    def _result_matches_spec_and_stats(self) -> ExperimentResult:
        if self.result_version != RESULT_RECORD_VERSION:
            raise ValueError("unsupported result_version")
        if self.spec.declaration_hash != self.declaration_hash:
            raise ValueError("result declaration hash does not match its spec")
        if self.stats.verdict != self.verdict:
            raise ValueError("result verdict does not match clustered stats")
        if self.stats.finalist_arm_id != self.finalist_arm_id:
            raise ValueError("result finalist does not match clustered stats")
        trial_ids = [trial.trial_id for trial in self.trials]
        if len(trial_ids) != len(set(trial_ids)):
            raise ValueError("duplicate trial_id in ExperimentResult.trials")
        trial_arms = {
            arm.arm_id for trial in self.trials for arm in trial.arms
        }
        if not {arm.arm_id for arm in self.spec.arms} <= trial_arms:
            raise ValueError("every declared arm must appear in the trials")
        if not self.verify_result_hash():
            raise ValueError("result_hash does not match the result payload")
        return self

    @classmethod
    def create(
        cls,
        *,
        spec: ExperimentSpec,
        trials: list[PairedTrialRecord],
        stats: ClusteredStats,
        excluded_tasks: list[str] | None = None,
    ) -> ExperimentResult:
        """Assemble a result and bind it to a deterministic result hash."""

        draft = cls.model_construct(
            result_version=RESULT_RECORD_VERSION,
            evidence_class="synthetic",
            experiment_id=spec.experiment_id,
            declaration_hash=spec.declaration_hash,
            spec=spec,
            trials=trials,
            stats=stats,
            verdict=stats.verdict,
            finalist_arm_id=stats.finalist_arm_id,
            excluded_tasks=list(excluded_tasks or []),
            result_hash="0" * 64,
        )
        return cls(
            result_version=RESULT_RECORD_VERSION,
            evidence_class="synthetic",
            experiment_id=spec.experiment_id,
            declaration_hash=spec.declaration_hash,
            spec=spec,
            trials=trials,
            stats=stats,
            verdict=stats.verdict,
            finalist_arm_id=stats.finalist_arm_id,
            excluded_tasks=list(excluded_tasks or []),
            result_hash=compute_result_hash(draft),
        )

    def result_payload(self) -> dict[str, Any]:
        """Canonical payload that the result hash covers."""

        return dict(self.model_dump(mode="json", exclude={"result_hash"}))

    def verify_result_hash(self) -> bool:
        """Recompute the result hash for replay verification."""

        return compute_result_hash(self) == self.result_hash

    def assert_result_intact(self) -> None:
        """Fail closed when a result was edited after it was computed."""

        if not self.verify_result_hash():
            raise ValueError(
                f"result for {self.experiment_id!r} no longer matches its result hash"
            )


def compute_result_hash(result: ExperimentResult) -> str:
    """SHA-256 over canonical JSON of the result payload (hash field excluded)."""

    payload = result.model_dump(mode="json", exclude={"result_hash"})
    return hashlib.sha256(canonical_json(payload)).hexdigest()


__all__ = [
    "BOOTSTRAP_METHOD",
    "EVALUATED_STATUSES",
    "RESULT_HASH_PATTERN",
    "RESULT_RECORD_VERSION",
    "SMALL_SAMPLE_MIN_CLUSTERS",
    "T_INTERVAL_METHOD",
    "ArmDenominators",
    "ArmResetRecord",
    "ArmTrialRecord",
    "AttemptRecord",
    "ClusteredStats",
    "ComparisonDirection",
    "ExperimentResult",
    "ExperimentVerdict",
    "GuardrailEvaluation",
    "PairedComparison",
    "PairedTrialRecord",
    "TrialOutcomeStatus",
    "compute_result_hash",
]
