"""Paired-trial runner: determinism, ordering, resets and honest denominators."""

from __future__ import annotations

import json
from typing import ClassVar

import pytest
from experiment_helpers import (
    build_spec,
    false_completion_guardrail,
    planned,
    solver_spec,
)

from pip_core.store import RunStatus
from pip_eval.experiments import (
    ArmAdapter,
    ArmRole,
    ExclusionKind,
    ExclusionRule,
    ExperimentExecutionError,
    ExperimentResult,
    ExperimentRunner,
    ExperimentSpec,
    ExperimentVerdict,
    OperatorSession,
    ResetMode,
    TrialOutcomeStatus,
    UnknownAdapterError,
    UnknownTemplateError,
    builtin_adapters,
)
from pip_eval.experiments.spec import compute_declaration_hash
from pip_eval.generator.specs import FamilyName
from pip_eval.splits import SplitName

RUNNER = ExperimentRunner()


def _run(spec, adapters=None) -> ExperimentResult:
    return RUNNER.run(spec, adapters=adapters)


def test_manifest_replay_is_deterministic() -> None:
    spec = solver_spec()
    first = _run(spec)
    second = _run(spec)
    assert first.result_hash == second.result_hash
    assert first.declaration_hash == second.declaration_hash
    assert [trial.model_dump() for trial in first.trials] == [
        trial.model_dump() for trial in second.trials
    ]
    assert [trial.arm_order for trial in first.trials] == [
        trial.arm_order for trial in second.trials
    ]
    assert first.stats == second.stats
    assert first.verify_result_hash() is True


def test_arm_order_is_reproducibly_randomised_and_logged() -> None:
    spec = solver_spec(seeds=(3, 5, 7, 11))
    declared = [arm.arm_id for arm in spec.arms]
    first = _run(spec)
    orders = [trial.arm_order for trial in first.trials]
    assert all(sorted(order) == sorted(declared) for order in orders)
    assert any(order != declared for order in orders)
    assert _run(spec).trials[0].arm_order == orders[0]

    reordered = _run(solver_spec(seeds=(3, 5, 7, 11), order_seed=18))
    assert [trial.arm_order for trial in reordered.trials] != orders


def test_reset_log_proves_every_arm_started_from_the_identical_snapshot() -> None:
    result = _run(solver_spec())
    for trial in result.trials:
        assert [record.execution_position for record in trial.reset_log] == list(
            range(len(trial.arm_order))
        )
        assert [record.arm_id for record in trial.reset_log] == trial.arm_order
        for record in trial.reset_log:
            assert record.world_restored is True
            assert record.cache_reset is True
            assert record.memory_reset is True
            assert record.cache_policy is ResetMode.RESET_BETWEEN_ARMS
            assert record.memory_policy is ResetMode.RESET_BETWEEN_ARMS
            assert record.expected_state_hash == record.restored_state_hash
            assert record.restored_state_hash == trial.initial_state_hash


def test_declared_carryover_is_logged_instead_of_hidden() -> None:
    result = _run(solver_spec(memory_mode=ResetMode.CARRYOVER_DECLARED))
    for trial in result.trials:
        for record in trial.reset_log:
            assert record.memory_reset is False
            assert record.memory_policy is ResetMode.CARRYOVER_DECLARED
            assert record.cache_reset is True


def test_timeout_parse_error_cancel_inconclusive_and_missing_are_preserved() -> None:
    spec = build_spec(
        arms=[
            planned(
                "baseline",
                ArmRole.BASELINE,
                default="timeout",
                plan={
                    "3": "timeout",
                    "5": "parse_error",
                    "7": "canceled",
                    "11": "inconclusive",
                    "13": "missing_artifact",
                },
            ),
            planned("solver", ArmRole.VARIANT, default="solve_file"),
            planned("control", ArmRole.NO_OP_CONTROL, default="noop"),
        ],
        seeds=(3, 5, 7, 11, 13),
    )
    result = _run(spec)
    assert result.stats.cluster_count == 5
    assert result.stats.small_sample_warning is None
    baseline_by_seed = {
        trial.seed: next(arm for arm in trial.arms if arm.arm_id == "baseline")
        for trial in result.trials
    }
    expected = {
        3: TrialOutcomeStatus.TIMEOUT,
        5: TrialOutcomeStatus.PARSE_ERROR,
        7: TrialOutcomeStatus.CANCELED,
        11: TrialOutcomeStatus.INCONCLUSIVE,
        13: TrialOutcomeStatus.MISSING_ARTIFACT,
    }
    for seed, status in expected.items():
        attempt = baseline_by_seed[seed].attempts[0]
        assert attempt.status is status
        assert attempt.success is None
        assert attempt.verdict is None
        assert attempt.failure_detail

    denominators = {item.arm_id: item for item in result.stats.arm_denominators}
    baseline = denominators["baseline"]
    assert baseline.total_attempted == 5
    assert baseline.valid == 0
    assert baseline.timeouts == 1
    assert baseline.parse_errors == 1
    assert baseline.canceled == 1
    assert baseline.inconclusive == 1
    assert baseline.missing_artifacts == 1
    assert baseline.verified_successes == 0
    assert baseline.primary_metric_value == pytest.approx(0.0)
    assert denominators["solver"].verified_successes == 5
    comparison = result.stats.comparisons[0]
    assert comparison.variant_arm_id == "solver"
    assert comparison.direction.value == "improved"


def test_fabricated_success_predictor_fails_independent_evaluation() -> None:
    spec = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="finish_only"),
            planned("variant", ArmRole.VARIANT, default="finish_only"),
            planned("control", ArmRole.NO_OP_CONTROL, default="noop"),
        ],
        seeds=(3, 5),
        minimum_meaningful_effect=0.5,
    )
    result = _run(spec)
    for trial in result.trials:
        for arm in trial.arms:
            attempt = arm.attempts[0]
            if arm.arm_id == "control":
                assert attempt.status is TrialOutcomeStatus.NO_CHANGE
                assert attempt.success is False
                continue
            assert attempt.status is TrialOutcomeStatus.COMPLETED
            assert attempt.verdict is not None
            assert attempt.verdict.value == "false_completion"
            assert attempt.success is False
            assert attempt.false_completion is True
    assert result.verdict is ExperimentVerdict.NO_CHANGE
    assert all(
        not arm.verified_successes
        for trial in result.trials
        for arm in trial.arms
        if arm.arm_id != "control"
    )


def test_genuine_solver_is_verified_by_hidden_final_state() -> None:
    result = _run(solver_spec())
    for trial in result.trials:
        solver = next(arm for arm in trial.arms if arm.arm_id == "solver")
        attempt = solver.attempts[0]
        assert attempt.status is TrialOutcomeStatus.COMPLETED
        assert attempt.success is True
        assert attempt.verdict is not None
        assert attempt.verdict.value == "verified_completion"
        assert attempt.mutating_actions == 4
        assert attempt.steps_used == 6


class _SpyAdapter(ArmAdapter):
    """Records what an operator adapter can see, then does nothing."""

    seen: ClassVar[list[dict[str, object]]] = []

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        visible = session.observation.model_dump(
            mode="json", exclude={"frame": {"png_bytes": True}}
        )
        _SpyAdapter.seen.append(
            {
                "public_names": {
                    name for name in dir(session) if not name.startswith("_")
                },
                "dunder_keys": set(session.__dict__),
                "goal_text": session.goal_text,
                "observation": json.dumps(visible),
                "seed": session.seed,
                "arm_id": session.arm_id,
            }
        )
        session.observe()
        return TrialOutcomeStatus.NO_CHANGE


def test_holdout_identifiers_never_reach_the_operator_adapter() -> None:
    _SpyAdapter.seen.clear()
    spec = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="finish_only"),
            # "spy" is not a builtin id, so a custom registry is required.
            planned("variant", ArmRole.VARIANT, default="noop").model_copy(
                update={"adapter_id": "spy"}
            ),
            planned("control", ArmRole.NO_OP_CONTROL, default="noop"),
        ],
        seeds=(3, 5),
    )
    result = _run(spec, adapters={**builtin_adapters(), "spy": _SpyAdapter})
    assert _SpyAdapter.seen
    forbidden = {
        "family_id",
        "template_id",
        "cluster_id",
        "split_id",
        "answer_key",
        "hidden_snapshot",
        "world",
        "evaluator",
        "ground_truth",
        "task_instance",
        "inputs",
    }
    for record in _SpyAdapter.seen:
        names = record["public_names"]
        dunder = record["dunder_keys"]
        assert isinstance(names, set)
        assert isinstance(dunder, set)
        assert not (names & forbidden)
        assert not (dunder & forbidden)
        observation = record["observation"]
        assert isinstance(observation, str)
        lowered = observation.lower()
        for marker in ("answer_key", "tmpl-", "file_dialog", "cluster-", "split"):
            assert marker not in lowered

    trials_json = json.dumps(
        [trial.model_dump(mode="json") for trial in result.trials], sort_keys=True
    ).lower()
    for marker in (
        "tmpl-",
        "file_dialog",
        "cluster-file",
        "dev_failure_pool",
        "frozen_release",
        "answer_key",
    ):
        assert marker not in trials_json
    assert {trial.cluster_key.split(":")[0] for trial in result.trials} == {"task"}


def test_split_mismatch_and_unknown_template_are_refused() -> None:
    mismatched = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="noop"),
            planned("solver", ArmRole.VARIANT, default="solve_file"),
        ],
        split_id=SplitName.SANDBOX_VALIDATION,
    )
    with pytest.raises(ExperimentExecutionError, match="belongs to split"):
        _run(mismatched)

    unknown = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="noop"),
            planned("solver", ArmRole.VARIANT, default="solve_file"),
        ],
        template_ids=("tmpl-does-not-exist",),
    )
    with pytest.raises(UnknownTemplateError):
        _run(unknown)


def test_arm_family_must_be_declared() -> None:
    spec = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="noop"),
            planned("solver", ArmRole.VARIANT, default="solve_file"),
        ],
        family_ids=[FamilyName.FORM_FLOW],
    )
    with pytest.raises(ExperimentExecutionError, match="not declared in family_ids"):
        _run(spec)


def test_unknown_adapter_is_refused() -> None:
    spec = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="noop").model_copy(
                update={"adapter_id": "builtin.does-not-exist"}
            ),
            planned("solver", ArmRole.VARIANT, default="solve_file"),
        ]
    )
    with pytest.raises(UnknownAdapterError):
        _run(spec)


def test_predeclared_exclusions_are_applied_and_reported() -> None:
    spec = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="finish_only"),
            planned("solver", ArmRole.VARIANT, default="solve_file"),
        ],
        seeds=(3, 5),
        template_ids=("tmpl-file-a", "tmpl-form-a"),
        family_ids=(FamilyName.FILE_DIALOG, FamilyName.FORM_FLOW),
        exclusions=(
            ExclusionRule(
                exclusion_id="drop-seed-5",
                kind=ExclusionKind.SEED,
                target="5",
                rationale="fixture exclusion",
            ),
            ExclusionRule(
                exclusion_id="drop-form",
                kind=ExclusionKind.TEMPLATE,
                target="tmpl-form-a",
                rationale="fixture exclusion",
            ),
        ),
    )
    result = _run(spec)
    assert len(result.trials) == 1
    assert result.trials[0].seed == 3
    assert len(result.excluded_tasks) == 3
    assert all(token.startswith("task-") for token in result.excluded_tasks)
    assert result.excluded_tasks == sorted(set(result.excluded_tasks))


def test_persist_links_a_finished_run_and_redacted_experiment(store) -> None:
    result = _run(solver_spec())
    record = RUNNER.persist(store, result)
    experiments = store.list_experiments()
    assert len(experiments) == 1
    assert experiments[0].experiment_id == result.experiment_id
    assert experiments[0].status == result.verdict.value
    assert experiments[0].manifest["declaration_hash"] == result.declaration_hash
    assert experiments[0].manifest["result"]["result_hash"] == result.result_hash
    assert record.run_id is not None
    run = store.get_run(record.run_id)
    assert run is not None
    assert run.mode == "experiment"
    assert run.terminal_status == RunStatus.COMPLETED.value
    assert run.goal_summary is None


def test_pinned_evaluator_revision_must_match_the_running_evaluator() -> None:
    from pip_eval.evaluator import IndependentEvaluator

    spec = solver_spec()
    runner = ExperimentRunner(
        evaluator=IndependentEvaluator(evaluator_version="different-evaluator")
    )
    with pytest.raises(ExperimentExecutionError, match="pinned evaluator revision"):
        runner.run(spec)


def test_guardrail_failure_blocks_the_variant_finalist() -> None:
    spec = solver_spec(
        seeds=(3, 5, 7, 11, 13),
        guardrails=(false_completion_guardrail(0.0),),
    )
    # The variant genuinely solves, so the false-completion guardrail passes.
    passing = _run(spec)
    assert passing.verdict is ExperimentVerdict.IMPROVED
    assert passing.finalist_arm_id == "solver"

    # Swap the variant for a fabricated finish claim: it cannot be promoted.
    payload = spec.model_dump(mode="json")
    payload["arms"] = [
        arm.model_dump(mode="json")
        for arm in spec.arms
    ]
    for raw_arm in payload["arms"]:
        if raw_arm["arm_id"] == "solver":
            raw_arm["parameters"] = {"default": "finish_only"}
    payload.pop("declaration_hash")
    payload["declaration_hash"] = compute_declaration_hash(payload)
    fabricated = ExperimentSpec.model_validate_json(json.dumps(payload))
    fabricated_result = _run(fabricated)
    assert fabricated_result.verdict is ExperimentVerdict.NO_CHANGE
    assert fabricated_result.finalist_arm_id == "baseline"


class _ExplodingAdapter(ArmAdapter):
    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        raise ValueError("the predictor crashed on a malformed observation")


def test_unexpected_adapter_failure_is_preserved_as_inconclusive() -> None:
    spec = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="noop").model_copy(
                update={"adapter_id": "exploding"}
            ),
            planned("solver", ArmRole.VARIANT, default="solve_file"),
        ],
        seeds=(3,),
    )
    result = _run(spec, adapters={**builtin_adapters(), "exploding": _ExplodingAdapter})
    baseline = next(arm for arm in result.trials[0].arms if arm.arm_id == "baseline")
    attempt = baseline.attempts[0]
    assert attempt.status is TrialOutcomeStatus.INCONCLUSIVE
    assert attempt.success is None
    assert attempt.failure_detail is not None
    assert "ValueError" in attempt.failure_detail
