"""M2 calibration/dev/sandbox tasks must never overlap production frozen release."""

from __future__ import annotations

from m2_benchmark import build_calibration_tasks

from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.training.firewall import LeakCandidate
from pip_workbenches.training.firewall import SplitFirewall as TrainingSplitFirewall


def _leak_candidates(tasks: object) -> tuple[LeakCandidate, ...]:
    candidates: list[LeakCandidate] = []
    for task in tasks:  # type: ignore[union-attr]
        candidates.append(
            LeakCandidate(
                item_id=task.task_id,
                content_hashes=(
                    TrainingSplitFirewall.content_hash_for(
                        task.operator_input().goal_text,
                        task.ground_truth.success_description,
                    ),
                ),
                task_id=task.task_id,
                provenance_lineage=TrainingSplitFirewall.lineage_hash_for_task(
                    task
                ),
                template_family=task.template_id,
                task_family=task.family_id.value,
            )
        )
    return tuple(candidates)


def test_m2_calibration_tasks_and_template_families_pass_split_firewall() -> None:
    tasks = build_calibration_tasks()
    assert tasks
    production = SplitManager()
    frozen = production.manifest().assignment(SplitName.FROZEN_RELEASE)
    frozen_templates = set(frozen.template_ids)
    frozen_families = {family.value for family in frozen.family_ids}
    assert {task.template_id for task in tasks}.isdisjoint(frozen_templates)
    assert {task.family_id.value for task in tasks}.isdisjoint(frozen_families)

    report = TrainingSplitFirewall().audit(_leak_candidates(tasks))
    assert report.checked_count == len(tasks)
    assert report.passed is True
    assert report.violations == ()


def test_m2_dev_and_sandbox_tasks_and_template_families_pass_split_firewall() -> None:
    production = SplitManager()
    tasks = []
    for split in (
        SplitName.DEV_FAILURE_POOL,
        SplitName.SANDBOX_VALIDATION,
    ):
        for template_id in production.template_ids(split):
            tasks.append(production.generate(split, template_id, seed=1))
    report = TrainingSplitFirewall().audit(_leak_candidates(tasks))
    assert report.checked_count > 0
    assert report.passed is True
    assert report.violations == ()
