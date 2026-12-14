"""Split manifest construction, frozen-release guard and static isolation audit."""

from __future__ import annotations

import pytest

from pip_eval.generator.families import TEMPLATES
from pip_eval.generator.specs import FamilyName
from pip_eval.splits import (
    FrozenSplitAccessError,
    SplitLeakageError,
    SplitManager,
    SplitName,
    SplitViolation,
)


def test_manifest_partitions_every_template_exactly_once() -> None:
    manager = SplitManager()
    audit = manager.static_audit()
    assert audit.passed is True
    assert audit.template_overlaps == []
    assert audit.cluster_overlaps == []
    assert audit.frozen_in_development == []
    assert audit.frozen_in_validation == []
    assert audit.release_family_leaks == []
    assert audit.unassigned_templates == []

    template_ids: list[str] = []
    cluster_ids: list[str] = []
    for assignment in manager.manifest().assignments:
        template_ids.extend(assignment.template_ids)
        cluster_ids.extend(assignment.cluster_ids)
        assert assignment.split is not None
    assert sorted(template_ids) == sorted(template.template_id for template in TEMPLATES)
    assert len(cluster_ids) == len(set(cluster_ids))
    assert len(manager.manifest().assignments) == 3


def test_release_families_are_entirely_held_out() -> None:
    manager = SplitManager()
    frozen = manager.manifest().assignment(SplitName.FROZEN_RELEASE)
    assert set(frozen.family_ids) == {
        FamilyName.MULTI_PATH,
        FamilyName.IMPOSSIBLE,
    }
    for family in (FamilyName.MULTI_PATH, FamilyName.IMPOSSIBLE):
        family_templates = [
            template.template_id
            for template in TEMPLATES
            if template.family_id is family
        ]
        assert set(family_templates) <= set(frozen.template_ids)
        for split in (SplitName.DEV_FAILURE_POOL, SplitName.SANDBOX_VALIDATION):
            assert not set(family_templates) & set(manager.template_ids(split))
    assert manager.static_audit().release_family_leaks == []


def test_frozen_split_requires_explicit_audit_access() -> None:
    manager = SplitManager()
    frozen_template = manager.template_ids(SplitName.FROZEN_RELEASE)[0]
    with pytest.raises(FrozenSplitAccessError):
        manager.generate(SplitName.FROZEN_RELEASE, frozen_template, 0)
    task = manager.generate(
        SplitName.FROZEN_RELEASE, frozen_template, 0, allow_frozen=True
    )
    assert task.template_id == frozen_template


def test_generate_refuses_a_template_from_another_split() -> None:
    manager = SplitManager()
    template_id = manager.template_ids(SplitName.DEV_FAILURE_POOL)[0]
    other = SplitName.SANDBOX_VALIDATION
    with pytest.raises(SplitViolation):
        manager.generate(other, template_id, 0)


def test_suite_contains_only_owned_templates_and_unique_instances() -> None:
    manager = SplitManager()
    for split in SplitName:
        tasks = manager.suite(split, seed_base=3, allow_frozen=True)
        owned = set(manager.template_ids(split))
        assert tasks
        assert {task.template_id for task in tasks} <= owned
        assert len({task.task_id for task in tasks}) == len(tasks)
        for task in tasks:
            assert manager.split_of(task.template_id) is split


def test_duplicate_template_assignment_is_detected() -> None:
    duplicated = [TEMPLATES[0], *TEMPLATES]
    with pytest.raises(SplitLeakageError):
        SplitManager(duplicated)
