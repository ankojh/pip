"""Trajectory alignment, denominators/uncertainty/cost/issues and conclusion records."""

from __future__ import annotations

from pathlib import Path

import pytest
from compare_support import (
    build_experiment_spec,
    make_attempt,
    make_trial,
    planned_arm,
)

from pip_eval.experiments.models import ComparisonDirection, ExperimentResult, TrialOutcomeStatus
from pip_eval.experiments.spec import ArmRole
from pip_eval.experiments.stats import compute_clustered_stats
from pip_workbenches.agent.context_patching import TrajectoryStep
from pip_workbenches.compare import (
    AlignmentError,
    AlignmentMode,
    ArmTrajectory,
    ConclusionIntegrityError,
    ConclusionRecord,
    IssueKind,
    TrajectoryStepRecord,
    align_arm_trajectories,
    issue_counts_by_kind,
    manifest_sha256_for_result,
    summarize_experiment_result,
    trajectory_step_from_m51,
)


def _mixed_result() -> ExperimentResult:
    spec = build_experiment_spec(
        seeds=(0, 1),
        arms=[
            planned_arm("baseline", ArmRole.BASELINE, default="noop"),
            planned_arm("variant", ArmRole.VARIANT, default="noop"),
            planned_arm("control", ArmRole.NO_OP_CONTROL, default="noop"),
        ],
    )
    trials = [
        make_trial(
            "task-a",
            {
                "baseline": [
                    make_attempt(
                        "baseline",
                        success=True,
                        steps=4,
                        tokens=10,
                        elapsed_ms=100,
                    )
                ],
                "variant": [
                    make_attempt(
                        "variant",
                        status=TrialOutcomeStatus.TIMEOUT,
                        steps=3,
                        tokens=5,
                        elapsed_ms=200,
                        detail="invented timeout detail",
                    )
                ],
                "control": [
                    make_attempt(
                        "control",
                        status=TrialOutcomeStatus.INCONCLUSIVE,
                        steps=2,
                        tokens=4,
                        elapsed_ms=50,
                    )
                ],
            },
            seed=0,
        ),
        make_trial(
            "task-b",
            {
                "baseline": [
                    make_attempt(
                        "baseline",
                        success=True,
                        steps=5,
                        tokens=12,
                        elapsed_ms=120,
                    )
                ],
                "variant": [
                    make_attempt(
                        "variant",
                        status=TrialOutcomeStatus.PARSE_ERROR,
                        steps=1,
                        tokens=2,
                        elapsed_ms=30,
                        detail="invented parse detail",
                    )
                ],
                "control": [
                    make_attempt(
                        "control",
                        status=TrialOutcomeStatus.NO_CHANGE,
                        success=False,
                        steps=0,
                        tokens=0,
                        elapsed_ms=5,
                    )
                ],
            },
            seed=1,
        ),
    ]
    stats = compute_clustered_stats(spec, trials)
    return ExperimentResult.create(spec=spec, trials=trials, stats=stats)


def _null_result() -> ExperimentResult:
    spec = build_experiment_spec(
        seeds=(0, 1),
        arms=[
            planned_arm("baseline", ArmRole.BASELINE, default="noop"),
            planned_arm("variant", ArmRole.VARIANT, default="noop"),
            planned_arm("control", ArmRole.NO_OP_CONTROL, default="noop"),
        ],
        minimum_meaningful_effect=0.5,
    )
    trials = []
    for seed in (0, 1):
        arms = {
            arm_id: [
                make_attempt(
                    arm_id,
                    success=True,
                    steps=4,
                    tokens=8,
                    elapsed_ms=80,
                )
            ]
            for arm_id in ("baseline", "variant", "control")
        }
        trials.append(make_trial(f"task-null-{seed}", arms, seed=seed))
    stats = compute_clustered_stats(spec, trials)
    return ExperimentResult.create(spec=spec, trials=trials, stats=stats)


def test_summary_shows_denominators_uncertainty_cost_and_every_non_success() -> None:
    result = _mixed_result()
    summary = summarize_experiment_result(result)
    arms = {item.arm_id: item for item in summary.arms}
    assert arms["baseline"].n_completed == 2
    assert arms["baseline"].n_total == 2
    assert arms["baseline"].denominator_label == "2/2"
    assert arms["baseline"].n_verified_successes == 2
    assert arms["variant"].denominator_label == "0/2"
    assert arms["variant"].n_timeout == 1
    assert arms["variant"].n_parse_error == 1
    assert arms["variant"].n_evaluated == 0
    assert arms["control"].denominator_label == "0/2"
    assert arms["control"].n_inconclusive == 1
    assert arms["control"].n_no_change == 1
    assert arms["control"].n_evaluated == 1

    # Cost (steps / tokens / latency) remains visible for every arm.
    assert arms["baseline"].mean_steps == 4.5
    assert arms["baseline"].total_tokens == 22
    assert arms["baseline"].mean_elapsed_ms == 110.0
    assert arms["variant"].total_tokens == 7
    assert arms["control"].total_elapsed_ms == 55

    # Paired uncertainty/spread came straight from M0·4 statistics.
    comparison = next(
        item for item in summary.comparisons if item.variant_arm_id == "variant"
    )
    assert comparison.direction is ComparisonDirection.REGRESSED
    assert comparison.mean_delta == pytest.approx(-1.0)
    assert comparison.improvement_delta == pytest.approx(-1.0)
    assert comparison.cluster_count == 2
    assert comparison.sample_sd == pytest.approx(0.0)
    assert comparison.standard_error == pytest.approx(0.0)
    assert comparison.t_interval_low == pytest.approx(-1.0)
    assert comparison.t_interval_high == pytest.approx(-1.0)
    assert "t CI" in comparison.ci_summary
    assert comparison.small_sample_warning is not None

    # EVERY timeout, parse error, inconclusive and no-change outcome is listed.
    kinds = {issue.issue_kind for issue in summary.issues}
    assert kinds == {
        IssueKind.TIMEOUT,
        IssueKind.PARSE_ERROR,
        IssueKind.INCONCLUSIVE,
        IssueKind.NO_CHANGE,
    }
    assert len(summary.issues) == 4
    timeout_issue = next(
        issue for issue in summary.issues if issue.issue_kind is IssueKind.TIMEOUT
    )
    assert timeout_issue.arm_id == "variant"
    assert timeout_issue.status is TrialOutcomeStatus.TIMEOUT
    assert timeout_issue.failure_detail == "invented timeout detail"
    counts = issue_counts_by_kind(summary.issues)
    assert counts["timeout"] == 1
    assert counts["parse_error"] == 1
    assert counts["inconclusive"] == 1
    assert counts["no_change"] == 1


def test_null_result_summary_is_first_class_and_not_hidden() -> None:
    result = _null_result()
    summary = summarize_experiment_result(result)
    assert result.verdict.value == "no_change"
    assert summary.null_results_present is True
    assert summary.inconclusive_results_present is False
    assert all(
        comparison.direction is ComparisonDirection.NO_CHANGE
        for comparison in summary.comparisons
    )
    assert summary.issues == ()


def _trajectories() -> list[ArmTrajectory]:
    return [
        ArmTrajectory(
            arm_id="baseline",
            trial_id="trial-align-1",
            outcome_status=TrialOutcomeStatus.COMPLETED,
            verified_success=True,
            tokens_used=10,
            elapsed_ms=100,
            steps=(
                TrajectoryStepRecord(
                    step_index=0,
                    step_id="b-step-0",
                    subgoal_id="open-file",
                    action="click folder",
                ),
                TrajectoryStepRecord(
                    step_index=1,
                    step_id="b-step-1",
                    subgoal_id="select-file",
                    action="click file",
                ),
            ),
        ),
        ArmTrajectory(
            arm_id="intervention",
            trial_id="trial-align-1",
            outcome_status=TrialOutcomeStatus.TIMEOUT,
            failure_detail="invented timeout",
            tokens_used=5,
            elapsed_ms=200,
            steps=(
                TrajectoryStepRecord(
                    step_index=0,
                    step_id="i-step-0",
                    subgoal_id="open-file",
                    action="wait",
                ),
                TrajectoryStepRecord(
                    step_index=1,
                    step_id="i-step-1",
                    subgoal_id="verify-state",
                    action="read screen",
                ),
            ),
        ),
        ArmTrajectory(
            arm_id="matched_control",
            trial_id="trial-align-1",
            outcome_status=TrialOutcomeStatus.NO_CHANGE,
            verified_success=False,
            steps=(
                TrajectoryStepRecord(
                    step_index=0,
                    step_id="c-step-0",
                    subgoal_id="open-file",
                    action="click folder",
                ),
                TrajectoryStepRecord(
                    step_index=1,
                    step_id="c-step-1",
                    subgoal_id="select-file",
                    action="click file",
                ),
            ),
        ),
    ]


def test_alignment_by_subgoal_never_pairs_step_numbers() -> None:
    aligned = align_arm_trajectories(_trajectories(), mode=AlignmentMode.SUBGOAL)
    assert aligned.alignment_mode is AlignmentMode.SUBGOAL
    assert aligned.step_number_pairing_used is False
    assert aligned.divergent is True
    assert [group.alignment_key for group in aligned.groups] == [
        "open-file",
        "select-file",
        "verify-state",
    ]
    open_group = aligned.groups[0]
    assert open_group.subgoal_id == "open-file"
    assert open_group.step_index is None
    assert [slice.arm_id for slice in open_group.arm_slices] == [
        "baseline",
        "intervention",
        "matched_control",
    ]
    assert open_group.actions_differ is True
    assert open_group.missing_arm_ids == ()
    select_group = aligned.groups[1]
    assert select_group.missing_arm_ids == ("intervention",)
    verify_group = aligned.groups[2]
    assert verify_group.missing_arm_ids == ("baseline", "matched_control")
    assert verify_group.arm_slices[1].action_summaries == ("read screen",)

    outcomes = {item.arm_id: item for item in aligned.outcomes}
    assert outcomes["intervention"].timeout is True
    assert outcomes["intervention"].error is False
    assert outcomes["intervention"].inconclusive is False
    assert outcomes["matched_control"].null_result is True
    assert outcomes["baseline"].cost.tokens == 10
    assert outcomes["baseline"].cost.steps == 2
    assert outcomes["baseline"].cost.elapsed_ms == 100


def test_alignment_by_step_marks_divergence_and_missing() -> None:
    aligned = align_arm_trajectories(_trajectories(), mode=AlignmentMode.STEP)
    assert aligned.alignment_mode is AlignmentMode.STEP
    assert aligned.step_number_pairing_used is True
    assert [group.alignment_key for group in aligned.groups] == ["step:0", "step:1"]
    assert aligned.groups[0].step_index == 0
    assert aligned.groups[0].subgoal_id is None
    assert aligned.groups[0].actions_differ is True
    assert aligned.groups[0].divergent is True
    # Missing steps in a longer arm are surfaced rather than dropped.
    short = ArmTrajectory(
        arm_id="short",
        trial_id="trial-align-1",
        outcome_status=TrialOutcomeStatus.INCONCLUSIVE,
        steps=(),
    )
    aligned_short = align_arm_trajectories(
        [*_trajectories(), short], mode=AlignmentMode.STEP
    )
    assert "short" in aligned_short.groups[0].missing_arm_ids
    assert aligned_short.divergent is True


def test_alignment_rejects_duplicate_arms_or_mixed_trials() -> None:
    trajectories = _trajectories()
    with pytest.raises(AlignmentError):
        align_arm_trajectories([trajectories[0]])
    with pytest.raises(AlignmentError):
        align_arm_trajectories([trajectories[0], trajectories[0]])
    mixed = trajectories[1].model_copy(update={"trial_id": "trial-other"})
    with pytest.raises(AlignmentError):
        align_arm_trajectories([trajectories[0], mixed])


def test_m51_trajectory_step_conversion() -> None:
    record = trajectory_step_from_m51(
        TrajectoryStep(
            step_id="step-1",
            subgoal_id="fill-field",
            action_summary="click field",
            verified=True,
        ),
        step_index=3,
    )
    assert record.step_index == 3
    assert record.step_id == "step-1"
    assert record.subgoal_id == "fill-field"
    assert record.verified is True


def test_conclusion_record_links_exact_trials_manifest_and_redacts(tmp_path: Path) -> None:
    result = _mixed_result()
    secret_prediction = (
        "Predict baseline wins; leaked api_key=sk-test-secret-1234567890 and "
        "token=super-secret-token password=hunter2 email person@example.com"
    )
    record = ConclusionRecord.from_result(
        result,
        prediction=secret_prediction,
        interpretation_limits=(
            "stochastic seed limit: sampling requires explicit seeds",
            "cross-model limit: research model X vs everyday VLM Y; "
            "X does not reveal Y's hidden internals",
        ),
        follow_up_hypothesis="Re-run with a fresh input; bearer=alpha-secret",
        lesson_id="lesson-fixture",
        compare_id="compare-fixture",
        null_result_is_valid=True,
    )
    assert record.schema_version == "1.0"
    assert record.lesson_id == "lesson-fixture"
    assert record.compare_id == "compare-fixture"
    assert record.null_result_is_valid is True
    assert record.null_result_observed is False
    assert record.trial_ids == tuple(trial.trial_id for trial in result.trials)
    assert record.experiment_manifest_hash == manifest_sha256_for_result(result)
    assert record.experiment_result_hash == result.result_hash
    assert "verdict=regressed" in record.observed_effect
    assert "preserved_issues=4" in record.observed_effect
    assert record.redaction_count >= 4
    serialized = record.to_json()
    for raw_secret in (
        "sk-test-secret-1234567890",
        "super-secret-token",
        "hunter2",
        "person@example.com",
        "alpha-secret",
    ):
        assert raw_secret not in serialized
    assert "<redacted>" in serialized
    assert record.verify_record_hash() is True
    record.assert_intact()

    json_path = record.save_json(tmp_path / "conclusion.json")
    loaded = ConclusionRecord.load_json(json_path)
    assert loaded == record
    assert loaded.to_json() == record.to_json()

    sqlite_path = record.save_sqlite(tmp_path / "conclusions.sqlite3")
    from_sqlite = ConclusionRecord.load_sqlite(sqlite_path, record.conclusion_id)
    assert from_sqlite == record
    assert ConclusionRecord.load_sqlite(sqlite_path, "unknown-id") is None

    tampered = record.model_copy(update={"observed_effect": "edited after seal"})
    assert tampered.verify_record_hash() is False
    with pytest.raises(ConclusionIntegrityError):
        tampered.assert_intact()

    conflicting = ConclusionRecord.create(
        conclusion_id=record.conclusion_id,
        prediction="different prediction",
        observed_effect="different observed effect",
        interpretation_limits=("stochastic seed limit",),
        trial_ids=record.trial_ids,
        experiment_manifest_hash=record.experiment_manifest_hash,
    )
    with pytest.raises(ConclusionIntegrityError):
        conflicting.save_sqlite(tmp_path / "conclusions.sqlite3")


def test_conclusion_null_result_is_valid_and_linked_without_redaction_loss() -> None:
    result = _null_result()
    record = ConclusionRecord.from_result(
        result,
        prediction="Neutral block should have no effect; null result is valid.",
        interpretation_limits=("deterministic fixture limit",),
    )
    assert record.null_result_is_valid is True
    assert record.null_result_observed is True
    assert record.trial_ids == tuple(trial.trial_id for trial in result.trials)
    assert record.redaction_count == 0
    assert "#redaction" not in record.to_json()
