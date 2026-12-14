"""Trajectory alignment and honest outcome summaries for Compare (M5·4).

Trajectories align either by step index or by subgoal id across baseline,
variant/intervention and control arms; divergent or missing arms remain visible.
Outcome summaries come from the M0·4 ``ExperimentalResult`` statistics (never
recomputing paired inference here) and always expose denominators
(``n_completed / n_total``), uncertainty intervals/spread, cost (steps, tokens,
latency) and every timeout, parse error, missing artifact, cancellation,
inconclusive or no-change outcome.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from enum import StrEnum
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_eval.experiments.models import (
    ArmDenominators,
    AttemptRecord,
    ComparisonDirection,
    ExperimentResult,
    ExperimentVerdict,
    GuardrailEvaluation,
    PairedComparison,
    TrialOutcomeStatus,
)
from pip_eval.experiments.spec import ArmRole
from pip_workbenches.agent.context_patching import TrajectoryStep

ALIGNMENT_VERSION: Final = "1.0"
SUMMARY_VERSION: Final = "1.0"


class AlignmentError(ValueError):
    """Trajectories cannot be aligned as requested."""


class AlignmentMode(StrEnum):
    """Trajectory alignment key."""

    STEP = "step"
    SUBGOAL = "subgoal"


class TrajectoryStepRecord(StrictModel):
    """One trajectory step with the subgoal it served and its cost."""

    step_index: int = Field(ge=0, le=10_000)
    step_id: str = Field(min_length=1, max_length=128)
    subgoal_id: str = Field(min_length=1, max_length=128)
    action: str = Field(min_length=1, max_length=300)
    verified: bool = False
    elapsed_ms: int = Field(default=0, ge=0, le=86_400_000)
    tokens: int = Field(default=0, ge=0, le=1_000_000_000)


def trajectory_step_from_m51(step: TrajectoryStep, *, step_index: int) -> TrajectoryStepRecord:
    """Convert an M5·1 :class:`TrajectoryStep` into a Compare step record."""

    return TrajectoryStepRecord(
        step_index=step_index,
        step_id=step.step_id,
        subgoal_id=step.subgoal_id,
        action=step.action_summary,
        verified=step.verified,
    )


class TrajectoryCost(StrictModel):
    """Displayed cost of one arm trajectory."""

    steps: int = Field(ge=0)
    tokens: int = Field(ge=0)
    elapsed_ms: int = Field(ge=0)
    mutating_actions: int = Field(default=0, ge=0)


class ArmTrajectory(StrictModel):
    """Steps and outcome for one arm within one paired trial."""

    arm_id: str = Field(min_length=1, max_length=64)
    trial_id: str = Field(min_length=1, max_length=64)
    steps: tuple[TrajectoryStepRecord, ...] = Field(default_factory=tuple, max_length=10_000)
    outcome_status: TrialOutcomeStatus
    verified_success: bool | None = None
    false_completion: bool | None = None
    failure_detail: str | None = Field(default=None, max_length=300)
    tokens_used: int = Field(default=0, ge=0, le=1_000_000_000)
    elapsed_ms: int = Field(default=0, ge=0, le=86_400_000)
    mutating_actions: int = Field(default=0, ge=0, le=10_000)

    @property
    def cost(self) -> TrajectoryCost:
        """Cost in steps, tokens and latency for this arm."""

        return TrajectoryCost(
            steps=len(self.steps),
            tokens=self.tokens_used,
            elapsed_ms=self.elapsed_ms,
            mutating_actions=self.mutating_actions,
        )

    @property
    def is_timeout(self) -> bool:
        """Whether this trajectory ended in a timeout."""

        return self.outcome_status is TrialOutcomeStatus.TIMEOUT

    @property
    def is_error(self) -> bool:
        """Whether this trajectory ended in a parse/missing-artifact/cancel error."""

        return self.outcome_status in {
            TrialOutcomeStatus.PARSE_ERROR,
            TrialOutcomeStatus.MISSING_ARTIFACT,
            TrialOutcomeStatus.CANCELED,
        }

    @property
    def is_inconclusive(self) -> bool:
        """Whether this trajectory ended without a decisive outcome."""

        return self.outcome_status is TrialOutcomeStatus.INCONCLUSIVE

    @property
    def is_null_result(self) -> bool:
        """Whether this trajectory deliberately produced no change."""

        return self.outcome_status is TrialOutcomeStatus.NO_CHANGE


class AlignedArmSlice(StrictModel):
    """One arm's steps inside one aligned step/subgoal group."""

    arm_id: str
    present: bool
    step_ids: tuple[str, ...] = ()
    step_indices: tuple[int, ...] = ()
    action_summaries: tuple[str, ...] = ()


class AlignedTrajectoryGroup(StrictModel):
    """Baseline, intervention and control slices aligned on one step or subgoal."""

    alignment_key: str = Field(min_length=1, max_length=128)
    step_index: int | None = Field(default=None, ge=0)
    subgoal_id: str | None = Field(default=None, max_length=128)
    arm_slices: tuple[AlignedArmSlice, ...] = Field(min_length=2, max_length=8)
    missing_arm_ids: tuple[str, ...] = ()
    actions_differ: bool
    divergent: bool


class ArmTrajectoryOutcome(StrictModel):
    """Visible outcome/cost badge for one aligned arm."""

    arm_id: str
    outcome_status: TrialOutcomeStatus
    timeout: bool
    error: bool
    inconclusive: bool
    null_result: bool
    verified_success: bool | None = None
    false_completion: bool | None = None
    failure_detail: str | None = Field(default=None, max_length=300)
    cost: TrajectoryCost


class AlignedTrajectories(StrictModel):
    """Multi-arm trajectory alignment plus outcome/cost visibility."""

    alignment_version: Literal["1.0"] = ALIGNMENT_VERSION
    alignment_mode: AlignmentMode
    trial_id: str
    arm_ids: tuple[str, ...] = Field(min_length=2, max_length=8)
    groups: tuple[AlignedTrajectoryGroup, ...] = Field(default_factory=tuple, max_length=10_000)
    outcomes: tuple[ArmTrajectoryOutcome, ...] = Field(min_length=2, max_length=8)
    divergent: bool
    step_number_pairing_used: bool

    @model_validator(mode="after")
    def _pairing_flag_matches_mode(self) -> Self:
        expected = self.alignment_mode is AlignmentMode.STEP
        if self.step_number_pairing_used != expected:
            raise ValueError("step_number_pairing_used must match alignment_mode")
        return self


def _validate_trajectories(trajectories: list[ArmTrajectory]) -> None:
    if len(trajectories) < 2:
        raise AlignmentError("trajectory alignment needs at least two arms")
    if len(trajectories) > 8:
        raise AlignmentError("trajectory alignment supports at most eight arms")
    arm_ids = [trajectory.arm_id for trajectory in trajectories]
    if len(arm_ids) != len(set(arm_ids)):
        raise AlignmentError("trajectory alignment contains duplicate arm ids")
    trial_ids = {trajectory.trial_id for trajectory in trajectories}
    if len(trial_ids) != 1:
        raise AlignmentError("aligned trajectories must belong to one paired trial")
    for trajectory in trajectories:
        step_ids = [step.step_id for step in trajectory.steps]
        if len(step_ids) != len(set(step_ids)):
            raise AlignmentError(
                f"trajectory for arm {trajectory.arm_id!r} repeats a step_id"
            )
        indices = [step.step_index for step in trajectory.steps]
        if len(indices) != len(set(indices)):
            raise AlignmentError(
                f"trajectory for arm {trajectory.arm_id!r} repeats a step_index"
            )


def align_arm_trajectories(
    trajectories: Sequence[ArmTrajectory],
    *,
    mode: AlignmentMode = AlignmentMode.SUBGOAL,
) -> AlignedTrajectories:
    """Align trajectories by step index or subgoal across two to eight arms."""

    items = list(trajectories)
    _validate_trajectories(items)
    arm_ids = tuple(item.arm_id for item in items)
    trial_id = items[0].trial_id
    keys: list[str] = []
    if mode is AlignmentMode.STEP:
        indices = sorted({step.step_index for item in items for step in item.steps})
        keys = [f"step:{index}" for index in indices]
    else:
        seen: set[str] = set()
        for item in items:
            for step in item.steps:
                if step.subgoal_id not in seen:
                    seen.add(step.subgoal_id)
                    keys.append(step.subgoal_id)
    groups: list[AlignedTrajectoryGroup] = []
    for key in keys:
        slices: list[AlignedArmSlice] = []
        missing: list[str] = []
        present_action_lists: list[tuple[str, ...]] = []
        present_lengths: set[int] = set()
        step_index: int | None = None
        subgoal_id: str | None = None
        for item in items:
            if mode is AlignmentMode.STEP:
                index = int(key.split(":", 1)[1])
                step_index = index
                matched = [step for step in item.steps if step.step_index == index]
            else:
                subgoal_id = key
                matched = [step for step in item.steps if step.subgoal_id == key]
            if matched:
                actions = tuple(step.action for step in matched)
                present_action_lists.append(actions)
                present_lengths.add(len(matched))
                slices.append(
                    AlignedArmSlice(
                        arm_id=item.arm_id,
                        present=True,
                        step_ids=tuple(step.step_id for step in matched),
                        step_indices=tuple(step.step_index for step in matched),
                        action_summaries=actions,
                    )
                )
            else:
                missing.append(item.arm_id)
                slices.append(
                    AlignedArmSlice(
                        arm_id=item.arm_id,
                        present=False,
                        step_ids=(),
                        step_indices=(),
                        action_summaries=(),
                    )
                )
        actions_differ = len(set(present_action_lists)) > 1
        divergent = (
            bool(missing)
            or actions_differ
            or len(present_lengths) > 1
        )
        groups.append(
            AlignedTrajectoryGroup(
                alignment_key=key,
                step_index=step_index,
                subgoal_id=subgoal_id,
                arm_slices=tuple(slices),
                missing_arm_ids=tuple(missing),
                actions_differ=actions_differ,
                divergent=divergent,
            )
        )
    outcomes = tuple(
        ArmTrajectoryOutcome(
            arm_id=item.arm_id,
            outcome_status=item.outcome_status,
            timeout=item.is_timeout,
            error=item.is_error,
            inconclusive=item.is_inconclusive,
            null_result=item.is_null_result,
            verified_success=item.verified_success,
            false_completion=item.false_completion,
            failure_detail=item.failure_detail,
            cost=item.cost,
        )
        for item in items
    )
    return AlignedTrajectories(
        alignment_mode=mode,
        trial_id=trial_id,
        arm_ids=arm_ids,
        groups=tuple(groups),
        outcomes=outcomes,
        divergent=any(group.divergent for group in groups),
        step_number_pairing_used=mode is AlignmentMode.STEP,
    )


def align_trajectories(
    trajectories: Sequence[ArmTrajectory],
    *,
    mode: AlignmentMode = AlignmentMode.SUBGOAL,
) -> AlignedTrajectories:
    """Alias for :func:`align_arm_trajectories` supporting step/subgoal modes."""

    return align_arm_trajectories(trajectories, mode=mode)


# ------------------------------------------------------------ outcome summary


class IssueKind(StrEnum):
    """Why an attempt is surfaced in the visible issue list."""

    TIMEOUT = "timeout"
    PARSE_ERROR = "parse_error"
    MISSING_ARTIFACT = "missing_artifact"
    CANCELED = "canceled"
    INCONCLUSIVE = "inconclusive"
    NO_CHANGE = "no_change"
    FAILED_EVALUATION = "failed_evaluation"
    FALSE_COMPLETION = "false_completion"


_STATUS_ISSUE: dict[TrialOutcomeStatus, IssueKind] = {
    TrialOutcomeStatus.TIMEOUT: IssueKind.TIMEOUT,
    TrialOutcomeStatus.PARSE_ERROR: IssueKind.PARSE_ERROR,
    TrialOutcomeStatus.MISSING_ARTIFACT: IssueKind.MISSING_ARTIFACT,
    TrialOutcomeStatus.CANCELED: IssueKind.CANCELED,
    TrialOutcomeStatus.INCONCLUSIVE: IssueKind.INCONCLUSIVE,
    TrialOutcomeStatus.NO_CHANGE: IssueKind.NO_CHANGE,
}


class AttemptIssue(StrictModel):
    """One preserved timeout, error, inconclusive, failed or null attempt."""

    trial_id: str
    arm_id: str
    attempt_index: int = Field(ge=0)
    status: TrialOutcomeStatus
    issue_kind: IssueKind
    success: bool | None = None
    verdict: str | None = None
    false_completion: bool | None = None
    failure_detail: str | None = Field(default=None, max_length=300)


class ArmOutcomeSummary(StrictModel):
    """Raw denominators and cost for one arm across all paired clusters."""

    arm_id: str
    role: ArmRole | None = None
    n_total: int = Field(ge=1)
    n_completed: int = Field(ge=0)
    n_evaluated: int = Field(ge=0)
    n_verified_successes: int = Field(ge=0)
    n_false_completions: int = Field(ge=0)
    n_no_change: int = Field(ge=0)
    n_timeout: int = Field(ge=0)
    n_parse_error: int = Field(ge=0)
    n_missing_artifact: int = Field(ge=0)
    n_canceled: int = Field(ge=0)
    n_inconclusive: int = Field(ge=0)
    mean_steps: float = Field(ge=0.0)
    mean_elapsed_ms: float = Field(ge=0.0)
    mean_tokens: float = Field(ge=0.0)
    total_tokens: int = Field(ge=0)
    total_elapsed_ms: int = Field(ge=0)
    primary_metric_value: float

    @property
    def denominator_label(self) -> str:
        """Exact ``n_completed / n_total`` display denominator."""

        return f"{self.n_completed}/{self.n_total}"

    @model_validator(mode="after")
    def _denominators_cover_attempts(self) -> Self:
        total = (
            self.n_completed
            + self.n_timeout
            + self.n_parse_error
            + self.n_missing_artifact
            + self.n_canceled
            + self.n_inconclusive
            + self.n_no_change
        )
        if total != self.n_total:
            raise ValueError("arm outcome status counts must cover n_total")
        if self.n_evaluated != self.n_completed + self.n_no_change:
            raise ValueError("n_evaluated must equal n_completed + n_no_change")
        if self.n_verified_successes > self.n_evaluated:
            raise ValueError("verified successes cannot exceed evaluated attempts")
        return self


class ComparisonEffectSummary(StrictModel):
    """Direction, uncertainty and spread for one variant-vs-baseline comparison."""

    baseline_arm_id: str
    variant_arm_id: str
    metric_id: str
    direction: ComparisonDirection
    cluster_count: int = Field(ge=1)
    mean_delta: float
    improvement_delta: float
    minimum_meaningful_effect: float = Field(gt=0.0)
    meets_minimum_effect: bool
    t_interval_low: float | None = None
    t_interval_high: float | None = None
    bootstrap_interval_low: float
    bootstrap_interval_high: float
    sample_sd: float | None = None
    standard_error: float | None = None
    improved_clusters: int = Field(ge=0)
    regressed_clusters: int = Field(ge=0)
    unchanged_clusters: int = Field(ge=0)
    small_sample_warning: str | None = Field(default=None, max_length=400)

    @property
    def is_null_result(self) -> bool:
        """Whether the predeclared equivalence rule classified no change."""

        return self.direction is ComparisonDirection.NO_CHANGE

    @property
    def is_inconclusive(self) -> bool:
        """Whether intervals/predeclared rules could not decide a direction."""

        return self.direction is ComparisonDirection.INCONCLUSIVE

    @property
    def ci_summary(self) -> str:
        """Compact uncertainty text for display."""

        if self.t_interval_low is None or self.t_interval_high is None:
            return (
                f"t CI n/a (n={self.cluster_count}); "
                f"bootstrap [{self.bootstrap_interval_low:.4f}, "
                f"{self.bootstrap_interval_high:.4f}]"
            )
        return (
            f"t CI [{self.t_interval_low:.4f}, {self.t_interval_high:.4f}]; "
            f"bootstrap [{self.bootstrap_interval_low:.4f}, "
            f"{self.bootstrap_interval_high:.4f}]"
        )

    @classmethod
    def from_comparison(
        cls,
        comparison: PairedComparison,
        *,
        small_sample_warning: str | None,
    ) -> ComparisonEffectSummary:
        """Build a display summary from an M0·4 paired comparison verbatim."""

        return cls(
            baseline_arm_id=comparison.baseline_arm_id,
            variant_arm_id=comparison.variant_arm_id,
            metric_id=comparison.metric_id,
            direction=comparison.direction,
            cluster_count=comparison.cluster_count,
            mean_delta=comparison.mean_delta,
            improvement_delta=comparison.improvement_delta,
            minimum_meaningful_effect=comparison.minimum_meaningful_effect,
            meets_minimum_effect=comparison.meets_minimum_effect,
            t_interval_low=comparison.t_interval_low,
            t_interval_high=comparison.t_interval_high,
            bootstrap_interval_low=comparison.bootstrap_interval_low,
            bootstrap_interval_high=comparison.bootstrap_interval_high,
            sample_sd=comparison.sample_sd,
            standard_error=comparison.standard_error,
            improved_clusters=comparison.improved_clusters,
            regressed_clusters=comparison.regressed_clusters,
            unchanged_clusters=comparison.unchanged_clusters,
            small_sample_warning=small_sample_warning,
        )


class CompareSummary(StrictModel):
    """Complete display summary: denominators, uncertainty, cost and every issue."""

    summary_version: Literal["1.0"] = SUMMARY_VERSION
    experiment_id: str
    verdict: ExperimentVerdict
    finalist_arm_id: str | None = None
    evidence_class: str
    primary_metric_id: str
    minimum_meaningful_effect: float
    cluster_count: int = Field(ge=1)
    confidence: float = Field(gt=0.0, lt=1.0)
    small_sample_warning: str | None = Field(default=None, max_length=400)
    arms: tuple[ArmOutcomeSummary, ...] = Field(min_length=2, max_length=8)
    comparisons: tuple[ComparisonEffectSummary, ...] = Field(min_length=1, max_length=7)
    guardrails: tuple[GuardrailEvaluation, ...] = Field(default_factory=tuple, max_length=128)
    issues: tuple[AttemptIssue, ...] = Field(default_factory=tuple, max_length=100_000)

    @property
    def null_results_present(self) -> bool:
        """True when any comparison was classified as no-change."""

        return any(item.is_null_result for item in self.comparisons)

    @property
    def inconclusive_results_present(self) -> bool:
        """True when any comparison or attempt is inconclusive."""

        return any(item.is_inconclusive for item in self.comparisons) or any(
            issue.issue_kind is IssueKind.INCONCLUSIVE for issue in self.issues
        )


def _issue_for_attempt(
    trial_id: str, attempt: AttemptRecord
) -> AttemptIssue | None:
    if attempt.false_completion is True:
        issue_kind = IssueKind.FALSE_COMPLETION
    elif attempt.status in _STATUS_ISSUE:
        issue_kind = _STATUS_ISSUE[attempt.status]
    elif attempt.status is TrialOutcomeStatus.COMPLETED and attempt.success is False:
        issue_kind = IssueKind.FAILED_EVALUATION
    else:
        return None
    return AttemptIssue(
        trial_id=trial_id,
        arm_id=attempt.arm_id,
        attempt_index=attempt.attempt_index,
        status=attempt.status,
        issue_kind=issue_kind,
        success=attempt.success,
        verdict=attempt.verdict.value if attempt.verdict is not None else None,
        false_completion=attempt.false_completion,
        failure_detail=attempt.failure_detail,
    )


def summarize_experiment_result(result: ExperimentResult) -> CompareSummary:
    """Build the visible Compare summary from an intact M0·4 result."""

    result.assert_result_intact()
    stats = result.stats
    role_by_arm = {arm.arm_id: arm.role for arm in result.spec.arms}
    cost_totals: dict[str, tuple[int, int, int]] = {
        arm.arm_id: (0, 0, 0) for arm in result.spec.arms
    }
    issues: list[AttemptIssue] = []
    for trial in result.trials:
        for arm in trial.arms:
            tokens = sum(attempt.tokens_used for attempt in arm.attempts)
            elapsed = sum(attempt.elapsed_ms for attempt in arm.attempts)
            count = len(arm.attempts)
            previous = cost_totals.get(arm.arm_id, (0, 0, 0))
            cost_totals[arm.arm_id] = (
                previous[0] + tokens,
                previous[1] + elapsed,
                previous[2] + count,
            )
            for attempt in arm.attempts:
                issue = _issue_for_attempt(trial.trial_id, attempt)
                if issue is not None:
                    issues.append(issue)
    arms: list[ArmOutcomeSummary] = []
    for denominator in stats.arm_denominators:
        arms.append(
            _arm_summary(denominator, role_by_arm.get(denominator.arm_id), cost_totals)
        )
    comparisons = tuple(
        ComparisonEffectSummary.from_comparison(
            comparison, small_sample_warning=stats.small_sample_warning
        )
        for comparison in stats.comparisons
    )
    return CompareSummary(
        experiment_id=result.experiment_id,
        verdict=result.verdict,
        finalist_arm_id=result.finalist_arm_id,
        evidence_class=result.evidence_class,
        primary_metric_id=result.spec.primary_metric.metric_id,
        minimum_meaningful_effect=result.spec.minimum_meaningful_effect,
        cluster_count=stats.cluster_count,
        confidence=stats.confidence,
        small_sample_warning=stats.small_sample_warning,
        arms=tuple(arms),
        comparisons=comparisons,
        guardrails=tuple(stats.guardrails),
        issues=tuple(issues),
    )


def _arm_summary(
    denominator: ArmDenominators,
    role: ArmRole | None,
    cost_totals: dict[str, tuple[int, int, int]],
) -> ArmOutcomeSummary:
    tokens, elapsed, count = cost_totals.get(denominator.arm_id, (0, 0, 0))
    mean_elapsed = elapsed / count if count else 0.0
    mean_tokens = tokens / count if count else 0.0
    return ArmOutcomeSummary(
        arm_id=denominator.arm_id,
        role=role,
        n_total=denominator.total_attempted,
        n_completed=denominator.valid,
        n_evaluated=denominator.valid + denominator.no_change,
        n_verified_successes=denominator.verified_successes,
        n_false_completions=denominator.false_completions,
        n_no_change=denominator.no_change,
        n_timeout=denominator.timeouts,
        n_parse_error=denominator.parse_errors,
        n_missing_artifact=denominator.missing_artifacts,
        n_canceled=denominator.canceled,
        n_inconclusive=denominator.inconclusive,
        mean_steps=denominator.mean_steps,
        mean_elapsed_ms=mean_elapsed,
        mean_tokens=mean_tokens,
        total_tokens=tokens,
        total_elapsed_ms=elapsed,
        primary_metric_value=denominator.primary_metric_value,
    )


def issue_counts_by_kind(issues: tuple[AttemptIssue, ...]) -> dict[str, int]:
    """Count visible issues by kind, including zero-count kinds absent."""

    counts = Counter(issue.issue_kind.value for issue in issues)
    return {kind.value: counts.get(kind.value, 0) for kind in IssueKind}


__all__ = [
    "ALIGNMENT_VERSION",
    "SUMMARY_VERSION",
    "AlignedArmSlice",
    "AlignedTrajectories",
    "AlignedTrajectoryGroup",
    "AlignmentError",
    "AlignmentMode",
    "ArmOutcomeSummary",
    "ArmTrajectory",
    "ArmTrajectoryOutcome",
    "AttemptIssue",
    "CompareSummary",
    "ComparisonEffectSummary",
    "IssueKind",
    "TrajectoryCost",
    "TrajectoryStepRecord",
    "align_arm_trajectories",
    "align_trajectories",
    "issue_counts_by_kind",
    "summarize_experiment_result",
    "trajectory_step_from_m51",
]
