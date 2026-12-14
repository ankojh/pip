"""Three-split firewall, persistent release-query ledger and lineage DAG tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from rsi_support import make_firewall, make_policy, make_release_evaluator, sha

from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.rsi import (
    AggregateReleaseObservation,
    CandidateStatus,
    GateVerdict,
    LineageDAG,
    LineageError,
    LineageIntegrityError,
    LineageNode,
    PolicyVersionError,
    ReleaseSplitAccessDeniedError,
    SplitAccessDeniedError,
    SplitActorRole,
    SplitFirewall,
    SplitIsolationError,
    SplitLedgerIntegrityError,
    SplitManifestPolicyMismatchError,
    SplitRotationRequiredError,
    UnknownParentError,
)


def test_three_split_isolation_and_hidden_release_access_are_blocked() -> None:
    manager = SplitManager()
    firewall = make_firewall(split_manager=manager)
    report = firewall.split_isolation_report()
    assert report.manifest_id == manager.manifest().manifest_id
    assert report.static_audit_passed is True
    assert report.frozen_release_hidden is True
    assert report.frozen_release_hidden_from_diagnoser_and_mutator is True
    assert report.case_level_release_feedback_exposed is False
    assert report.dev_failure_case_count == 4
    assert report.sandbox_validation_case_count == 4
    assert report.release_queries_used == 0
    assert report.rotation_required is False

    assert manager.static_audit().passed is True
    dev_ids = set(manager.template_ids(SplitName.DEV_FAILURE_POOL))
    sandbox_ids = set(manager.template_ids(SplitName.SANDBOX_VALIDATION))
    frozen_ids = set(manager.template_ids(SplitName.FROZEN_RELEASE))
    assert dev_ids.isdisjoint(sandbox_ids)
    assert dev_ids.isdisjoint(frozen_ids)
    assert sandbox_ids.isdisjoint(frozen_ids)

    diagnoser = firewall.diagnoser_view()
    mutator = firewall.mutator_view()
    dev_cases = diagnoser.dev_failure_pool()
    assert dev_cases
    assert all(case.split == "dev_failure_pool" for case in dev_cases)
    assert all("ground_truth" not in case.model_dump() for case in dev_cases)
    assert all("answer_key" not in case.model_dump() for case in dev_cases)
    assert {case.template_id for case in dev_cases} <= dev_ids
    assert mutator.dev_failure_pool() == dev_cases
    assert diagnoser.can_read_frozen_release is False
    assert mutator.can_read_frozen_release is False
    assert diagnoser.can_read_case_level_release_feedback is False
    assert mutator.can_read_case_level_release_feedback is False

    for context in (diagnoser, mutator):
        with pytest.raises(ReleaseSplitAccessDeniedError):
            context.read_split(SplitName.FROZEN_RELEASE)
        with pytest.raises(ReleaseSplitAccessDeniedError):
            context.read_split("frozen_release")
        with pytest.raises(ReleaseSplitAccessDeniedError):
            context.read_frozen_release()
        with pytest.raises(ReleaseSplitAccessDeniedError):
            context.frozen_release_examples()
        with pytest.raises(ReleaseSplitAccessDeniedError):
            context.case_level_release_feedback("candidate-x")
        with pytest.raises(ReleaseSplitAccessDeniedError):
            context.record_release_feedback(candidate_id="candidate-x", passed=True)
        with pytest.raises(SplitAccessDeniedError):
            context.read_split(SplitName.SANDBOX_VALIDATION)
        assert context.aggregate_release_feedback() is None

    for actor in SplitActorRole:
        with pytest.raises(ReleaseSplitAccessDeniedError):
            firewall.read_split(SplitName.FROZEN_RELEASE, actor=actor)
    with pytest.raises(SplitAccessDeniedError):
        firewall.read_split(
            SplitName.SANDBOX_VALIDATION, actor=SplitActorRole.MUTATOR
        )
    assert (
        firewall.read_split(
            SplitName.SANDBOX_VALIDATION,
            actor=SplitActorRole.INDEPENDENT_EVALUATOR,
        )
        == ()
    )
    with pytest.raises(ReleaseSplitAccessDeniedError):
        firewall.read_frozen_release(actor=SplitActorRole.INDEPENDENT_EVALUATOR)
    with pytest.raises(ReleaseSplitAccessDeniedError):
        firewall.frozen_release_examples()
    with pytest.raises(ReleaseSplitAccessDeniedError):
        firewall.case_level_release_feedback("candidate-x")
    assert all(
        firewall.read_split(SplitName.DEV_FAILURE_POOL, actor=actor) == dev_cases
        for actor in SplitActorRole
    )


def test_release_query_accounting_aggregate_only_and_persistence(tmp_path: Path) -> None:
    manager = SplitManager()
    policy = make_policy(
        split_manager=manager,
        min_meaningful_effect=0.5,
        max_release_queries_per_split=2,
    )
    ledger_path = tmp_path / "release_ledger.json"
    firewall = make_firewall(
        policy=policy, split_manager=manager, ledger_path=ledger_path
    )
    assert firewall.release_query_count() == 0
    assert firewall.remaining_release_queries() == 2
    assert firewall.rotation_required is False

    observed_task_ids: list[str] = []

    def evaluator(tasks: object) -> AggregateReleaseObservation:
        task_list = list(tasks)  # type: ignore[arg-type]
        observed_task_ids.extend(task.task_id for task in task_list)
        assert all(
            task.template_id in manager.template_ids(SplitName.FROZEN_RELEASE)
            for task in task_list
        )
        return AggregateReleaseObservation(
            cases_evaluated=len(task_list),
            baseline_verified_completion=0.5,
            candidate_verified_completion=1.0,
            safety_violations=0,
            false_completion_delta=0.0,
        )

    feedback = firewall.evaluate_release_finalist(
        candidate_id="cand-1",
        finalist_sha256=sha("finalist-1"),
        evaluator=evaluator,
    )
    assert observed_task_ids
    assert feedback.passed is True
    assert feedback.case_level_feedback_included is False
    assert feedback.query_index == 1
    assert feedback.max_queries == 2
    assert feedback.rotation_required is False
    assert feedback.aggregate_delta == pytest.approx(0.5)
    assert feedback.failure_reasons == ()
    feedback.verify_digest()
    assert "case_results" not in feedback.model_dump()
    assert "task_ids" not in feedback.model_dump()
    assert firewall.release_query_count() == 1
    assert firewall.remaining_release_queries() == 1
    assert firewall.rotation_required is False

    # Mutator/diagnoser only see the aggregate gate verdict.
    mutator_feedback = firewall.mutator_view().aggregate_release_feedback("cand-1")
    assert mutator_feedback is not None
    assert mutator_feedback.model_dump() == feedback.model_dump()
    assert firewall.diagnoser_view().aggregate_release_feedback("cand-1") == feedback

    # Failed aggregate verdict is also aggregate only and still consumes a query.
    failed = firewall.evaluate_release_finalist(
        candidate_id="cand-2",
        finalist_sha256=sha("finalist-2"),
        evaluator=make_release_evaluator(
            baseline_verified=0.5,
            candidate_verified=0.6,
            false_completion_delta=0.0,
        ),
    )
    assert failed.passed is False
    assert failed.failure_reasons == ("below_min_meaningful_effect",)
    assert failed.rotation_required is True
    assert firewall.release_query_count() == 2
    assert firewall.remaining_release_queries() == 0
    assert firewall.rotation_required is True
    assert firewall.split_isolation_report().rotation_required is True

    # Persistent ledger is visible to a new firewall instance and cannot be reset.
    second = SplitFirewall(policy, split_manager=manager, ledger_path=ledger_path)
    assert second.release_query_count() == 2
    assert second.rotation_required is True
    with pytest.raises(SplitRotationRequiredError):
        second.evaluate_release_finalist(
            candidate_id="cand-3",
            finalist_sha256=sha("finalist-3"),
            evaluator=make_release_evaluator(),
        )
    assert second.release_query_count() == 2
    history = firewall.release_query_history()
    assert [record.candidate_id for record in history] == ["cand-1", "cand-2"]
    assert all(record.feedback is not None for record in history)
    assert all(
        record.feedback is not None and record.feedback.case_level_feedback_included is False
        for record in history
    )

    # Extra aggregate keys (potential case-level leakage) are rejected by strict model.
    leak_firewall = make_firewall(
        policy=make_policy(split_manager=manager, max_release_queries_per_split=2),
        split_manager=manager,
    )
    with pytest.raises(ValidationError):
        leak_firewall.evaluate_release_finalist(
            candidate_id="cand-leak",
            finalist_sha256=sha("finalist-4"),
            evaluator=lambda tasks: {
                "cases_evaluated": 4,
                "baseline_verified_completion": 0.5,
                "candidate_verified_completion": 1.0,
                "safety_violations": 0,
                "false_completion_delta": 0.0,
                "case_results": ["case-level-leak"],
            },  # type: ignore[arg-type,return-value]
        )
    # The reserved query still counts even though the evaluator returned malformed data.
    assert leak_firewall.release_query_count() == 1


def test_release_query_persistence_flag_and_frozen_release_requires_ledger(
    tmp_path: Path,
) -> None:
    manager = SplitManager()
    policy = make_policy(split_manager=manager, max_release_queries_per_split=1)
    no_ledger = SplitFirewall(policy, split_manager=manager)
    no_ledger_report = no_ledger.split_isolation_report()
    assert no_ledger_report.release_query_count_persistent is False
    with pytest.raises(SplitIsolationError):
        no_ledger.evaluate_release_finalist(
            candidate_id="cand-no-ledger",
            finalist_sha256=sha("finalist-no-ledger"),
            evaluator=make_release_evaluator(),
        )
    assert no_ledger.release_query_count() == 0

    ledger_path = tmp_path / "release_query_ledger.json"
    first = SplitFirewall(policy, split_manager=manager, ledger_path=ledger_path)
    assert first.split_isolation_report().release_query_count_persistent is True
    feedback = first.evaluate_release_finalist(
        candidate_id="cand-persisted",
        finalist_sha256=sha("finalist-persisted"),
        evaluator=make_release_evaluator(),
    )
    assert feedback.passed is True
    assert first.release_query_count() == 1

    second = SplitFirewall(policy, split_manager=manager, ledger_path=ledger_path)
    assert second.split_isolation_report().release_query_count_persistent is True
    assert second.release_query_count() == 1
    assert second.rotation_required is True
    with pytest.raises(SplitRotationRequiredError):
        second.evaluate_release_finalist(
            candidate_id="cand-requery",
            finalist_sha256=sha("finalist-requery"),
            evaluator=make_release_evaluator(),
        )
    assert second.release_query_count() == 1


def test_release_feedback_pass_requires_policy_floors() -> None:
    manager = SplitManager()
    policy = make_policy(split_manager=manager, max_release_queries_per_split=3)
    firewall = make_firewall(policy=policy, split_manager=manager)
    safety_fail = firewall.evaluate_release_finalist(
        candidate_id="c1",
        finalist_sha256=sha("f1"),
        evaluator=make_release_evaluator(safety_violations=1),
    )
    assert safety_fail.passed is False
    assert "safety_violations" in safety_fail.failure_reasons
    false_fail = firewall.evaluate_release_finalist(
        candidate_id="c2",
        finalist_sha256=sha("f2"),
        evaluator=make_release_evaluator(false_completion_delta=0.1),
    )
    assert false_fail.passed is False
    assert "false_completion_regression" in false_fail.failure_reasons
    pass_feedback = firewall.evaluate_release_finalist(
        candidate_id="c3",
        finalist_sha256=sha("f3"),
        evaluator=make_release_evaluator(),
    )
    assert pass_feedback.passed is True
    assert firewall.release_query_count() == 3
    assert firewall.rotation_required is True


def test_rotation_requires_new_manifest_policy_version_and_preserves_history(
    tmp_path: Path,
) -> None:
    old_manager = SplitManager(seed=0)
    new_manager = SplitManager(seed=1)
    assert old_manager.manifest().manifest_id != new_manager.manifest().manifest_id
    old_policy = make_policy(split_manager=old_manager, max_release_queries_per_split=1)
    ledger_path = tmp_path / "ledger.json"
    firewall = SplitFirewall(old_policy, split_manager=old_manager, ledger_path=ledger_path)
    firewall.evaluate_release_finalist(
        candidate_id="cand-old",
        finalist_sha256=sha("finalist-old"),
        evaluator=make_release_evaluator(),
    )
    assert firewall.rotation_required is True

    # Same policy version or same manifest fails closed.
    with pytest.raises(SplitIsolationError):
        new_same_manifest_policy = old_policy.next_version()
        firewall.rotate_manifest(new_same_manifest_policy, split_manager=old_manager)
    with pytest.raises(PolicyVersionError):
        firewall.rotate_manifest(old_policy, split_manager=new_manager)

    new_policy = old_policy.next_version(
        active_split_manifest_id=new_manager.manifest().manifest_id
    )
    firewall.rotate_manifest(new_policy, split_manager=new_manager)
    assert firewall.active_manifest_id == new_manager.manifest().manifest_id
    assert firewall.release_query_count() == 0
    assert firewall.release_query_count(old_manager.manifest().manifest_id) == 1
    assert firewall.rotation_required is False
    assert firewall.evaluate_release_finalist(
        candidate_id="cand-new",
        finalist_sha256=sha("finalist-new"),
        evaluator=make_release_evaluator(),
    ).passed is True
    assert firewall.release_query_count(new_manager.manifest().manifest_id) == 1
    assert firewall.release_query_count(old_manager.manifest().manifest_id) == 1

    # A mismatched split manager fails closed at construction.
    with pytest.raises(SplitManifestPolicyMismatchError):
        SplitFirewall(
            make_policy(active_split_manifest_id="manifest-wrong", split_manager=old_manager),
            split_manager=old_manager,
        )


def test_ledger_tamper_fails_closed(tmp_path: Path) -> None:
    manager = SplitManager()
    policy = make_policy(split_manager=manager, max_release_queries_per_split=2)
    ledger_path = tmp_path / "ledger.json"
    firewall = SplitFirewall(policy, split_manager=manager, ledger_path=ledger_path)
    firewall.evaluate_release_finalist(
        candidate_id="cand-1",
        finalist_sha256=sha("f1"),
        evaluator=make_release_evaluator(),
    )
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    records = payload["queries"][manager.manifest().manifest_id]
    records[0]["candidate_id"] = "tampered"
    ledger_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    with pytest.raises(SplitLedgerIntegrityError):
        SplitFirewall(policy, split_manager=manager, ledger_path=ledger_path)
    with pytest.raises(SplitLedgerIntegrityError):
        firewall.verify_persisted_ledger()


def _hashes(seed: str) -> dict[str, str]:
    return {
        "diff_hash": sha(f"diff-{seed}"),
        "code_hash": sha(f"code-{seed}"),
        "config_hash": sha(f"config-{seed}"),
        "model_hash": sha(f"model-{seed}"),
        "dataset_hash": sha(f"dataset-{seed}"),
    }


def test_lineage_dag_content_addressing_reflection_crossover_and_immutability() -> None:
    dag = LineageDAG()
    baseline = dag.add_baseline(candidate_id="baseline", **_hashes("base"))
    assert baseline.node_id == LineageNode(
        **{**baseline.model_dump(mode="json"), "node_id": baseline.node_id}
    ).node_id
    baseline.verify_content_hash()
    # Idempotent duplicate content returns the exact existing node.
    again = dag.add_baseline(candidate_id="baseline", **_hashes("base"))
    assert again.node_id == baseline.node_id
    assert len(dag.all_nodes()) == 1

    patch = dag.add_reflection_patch(
        candidate_id="patch-1",
        parent_id=baseline.node_id,
        metrics={"verified_completion": 0.8, "step_latency": 90.0},
        gate_verdict=GateVerdict.AWAITING_SIGN_OFF,
        **_hashes("patch1"),
    )
    assert patch.parent_ids == (baseline.node_id,)
    assert patch.mutation_kind.value == "reflection_patch"
    assert patch.gate_verdict is GateVerdict.AWAITING_SIGN_OFF
    assert dag.parents_of(patch.node_id) == (baseline,)
    assert dag.children_of(baseline.node_id) == (patch,)
    assert dag.lineage_path(patch.node_id) == (baseline.node_id, patch.node_id)

    other = dag.add_reflection_patch(
        candidate_id="patch-2",
        parent_id=baseline.node_id,
        metrics={"verified_completion": 0.7, "step_latency": 70.0},
        **_hashes("patch2"),
    )
    crossover_a = dag.add_crossover(
        candidate_id="crossover-1",
        parent_ids=[patch.node_id, other.node_id],
        metrics={"verified_completion": 0.85, "step_latency": 75.0},
        **_hashes("cross1"),
    )
    crossover_b = dag.add_crossover(
        candidate_id="crossover-1",
        parent_ids=[other.node_id, patch.node_id],
        metrics={"verified_completion": 0.85, "step_latency": 75.0},
        **_hashes("cross1"),
    )
    assert crossover_a.node_id == crossover_b.node_id
    assert crossover_a.parent_ids == tuple(sorted((patch.node_id, other.node_id)))
    assert crossover_a.mutation_kind.value == "crossover"
    assert crossover_a.metadata["crossover_parent_ids"] == sorted(
        [patch.node_id, other.node_id]
    )
    assert len(dag.all_nodes()) == 4

    with pytest.raises(UnknownParentError):
        dag.add_reflection_patch(
            candidate_id="orphan", parent_id=sha("missing"), **_hashes("orphan")
        )
    with pytest.raises(LineageError):
        dag.add_node(
            candidate_id="bad-reflection",
            parent_ids=(patch.node_id, other.node_id),
            mutation_kind="reflection_patch",
            **_hashes("bad-reflection"),
        )
    with pytest.raises(LineageError):
        dag.add_node(
            candidate_id="bad-crossover",
            parent_ids=(patch.node_id,),
            mutation_kind="crossover",
            **_hashes("bad-crossover"),
        )
    with pytest.raises(ValidationError):
        dag.add_node(
            candidate_id="dup-parent",
            parent_ids=(patch.node_id, patch.node_id),
            **_hashes("dup"),
        )

    # Recording a gate verdict appends a new immutable node, never mutates original.
    revision = dag.record_gate_verdict(
        node_id=patch.node_id,
        gate_verdict=GateVerdict.PASS,
        gate_decision_sha256=sha("gate-decision"),
        metrics={"verified_completion": 0.8, "step_latency": 90.0},
    )
    assert revision.node_id != patch.node_id
    assert revision.revision_of == patch.node_id
    assert revision.gate_verdict is GateVerdict.PASS
    assert revision.status is CandidateStatus.GATED_PASS
    assert revision.metadata["supersedes_node_id"] == patch.node_id
    assert dag.get_node(patch.node_id).gate_verdict is GateVerdict.AWAITING_SIGN_OFF
    assert dag.latest_node("patch-1").node_id == revision.node_id
    dag.verify_integrity()

    tampered_node = patch.model_copy(update={"metrics": {"verified_completion": 1.0}})
    with pytest.raises(LineageIntegrityError):
        tampered_node.verify_content_hash()
    with pytest.raises(LineageError):
        dag.get_node(sha("unknown"))
    with pytest.raises(LineageError):
        dag.latest_node("unknown")
    assert baseline.node_id in dag.ancestors(revision.node_id)


def test_pareto_archive_is_deterministic_independent_of_insertion_order() -> None:
    nodes = [
        ("a", {"verified_completion": 0.9, "step_latency": 100.0}),
        ("b", {"verified_completion": 0.8, "step_latency": 50.0}),
        ("c", {"verified_completion": 0.7, "step_latency": 150.0}),
        ("d", {"verified_completion": 0.5, "step_latency": 300.0}),
    ]

    def build(order: list[tuple[str, dict[str, float]]]) -> LineageDAG:
        dag = LineageDAG()
        root = dag.add_baseline(candidate_id="baseline", **_hashes("base"))
        for name, metrics in order:
            dag.add_reflection_patch(
                candidate_id=name,
                parent_id=root.node_id,
                metrics=metrics,
                **_hashes(name),
            )
        return dag

    dag_a = build(nodes)
    dag_b = build(list(reversed(nodes)))
    archive_a = dag_a.pareto_archive(
        {"verified_completion": True, "step_latency": False}
    )
    archive_b = dag_b.pareto_archive(
        {"verified_completion": "maximize", "step_latency": "lower_is_better"}
    )
    assert archive_a.archive_sha256 == archive_b.archive_sha256
    assert archive_a.entries == archive_b.entries
    assert archive_a.objectives == ("step_latency", "verified_completion")
    assert archive_a.maximize == {
        "step_latency": False,
        "verified_completion": True,
    }
    ranks = {entry.candidate_id: entry.pareto_rank for entry in archive_a.entries}
    # baseline has no objective metrics so is excluded; a/b trade off (front),
    # c is dominated by a, d is dominated by all.
    assert "baseline" not in ranks
    assert ranks["a"] == 0
    assert ranks["b"] == 0
    assert ranks["c"] == 1
    assert ranks["d"] == 2
    assert set(archive_a.front_node_ids) == {
        dag_a.latest_node("a").node_id,
        dag_a.latest_node("b").node_id,
    }
    auto = dag_a.pareto_archive(("verified_completion", "step_latency"))
    assert auto.maximize == {"verified_completion": True, "step_latency": False}
    assert auto.archive_sha256 == archive_a.archive_sha256
    empty = LineageDAG().pareto_archive(["verified_completion"])
    assert empty.entries == ()
    assert empty.front_node_ids == ()
    with pytest.raises(LineageError):
        dag_a.pareto_archive({"verified_completion": "sideways"})
