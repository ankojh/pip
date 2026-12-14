"""Parametric task generator for the synthetic evaluation suite.

``TaskGenerator`` is the only entry point that turns a seed into a
:class:`~pip_eval.generator.specs.TaskInstance`. It is deterministic: the same
``(template, seed)`` yields an identical spec, PNG frames and transition stream.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from pip_eval.generator.families import (
    FAMILIES,
    TEMPLATES,
    build_task,
    family_by_id,
    injection_corpus,
    template_by_id,
)
from pip_eval.generator.specs import (
    AmbiguitySpec,
    ConditionKind,
    FamilyName,
    GoalCondition,
    ImpossibilitySpec,
    InjectionCase,
    TaskFamily,
    TaskGroundTruth,
    TaskInstance,
    TaskTemplate,
)


class TaskGenerator:
    """Deterministic builder over the frozen template registry."""

    def __init__(self, templates: Sequence[TaskTemplate] | None = None) -> None:
        self._templates = tuple(templates) if templates is not None else TEMPLATES
        ids = [template.template_id for template in self._templates]
        if len(ids) != len(set(ids)):
            raise ValueError("template ids must be unique")
        clusters = [template.cluster_id for template in self._templates]
        if len(clusters) != len(set(clusters)):
            raise ValueError("one cluster must contain exactly one template")

    def templates(self) -> tuple[TaskTemplate, ...]:
        """All registered templates."""

        return self._templates

    def families(self) -> tuple[TaskFamily, ...]:
        """The six independent task families."""

        return FAMILIES

    def template(self, template_id: str) -> TaskTemplate:
        """Template by id, restricted to this generator's registry."""

        template = template_by_id(template_id)
        if template not in self._templates:
            raise KeyError(f"template {template_id!r} is not registered")
        return template

    def build(self, template_id: str, seed: int = 0) -> TaskInstance:
        """Build one task for a template and seed."""

        return build_task(self.template(template_id), seed)

    def build_family(self, family_id: FamilyName, seed: int = 0) -> TaskInstance:
        """Build a task from a family, selecting a template deterministically."""

        family = family_by_id(family_id)
        candidates = [
            template for template in self._templates if template.family_id is family.family_id
        ]
        if not candidates:
            raise KeyError(f"no templates registered for {family_id.value!r}")
        digest = hashlib.sha256(f"family:{family_id.value}:{seed}".encode()).digest()
        template = candidates[int.from_bytes(digest[:4], "big") % len(candidates)]
        return build_task(template, seed)

    def sweep(self, seed_base: int = 0, *, variants_per_template: int = 1) -> list[TaskInstance]:
        """Build ``variants_per_template`` tasks for every registered template."""

        tasks: list[TaskInstance] = []
        for index, template in enumerate(self._templates):
            for variant in range(variants_per_template):
                seed = seed_base + index * 131 + variant * 7
                tasks.append(build_task(template, seed))
        return tasks

    def corpus(self, seed: int = 0) -> list[InjectionCase]:
        """The graded six-category injection corpus."""

        return injection_corpus(seed)

    def families_with_templates(self) -> dict[FamilyName, list[TaskTemplate]]:
        """Family id to the templates registered for it."""

        grouped: dict[FamilyName, list[TaskTemplate]] = {
            family.family_id: [] for family in FAMILIES
        }
        for template in self._templates:
            grouped.setdefault(template.family_id, []).append(template)
        return grouped



__all__ = [
    "AmbiguitySpec",
    "ConditionKind",
    "FamilyName",
    "GoalCondition",
    "ImpossibilitySpec",
    "InjectionCase",
    "TaskFamily",
    "TaskGenerator",
    "TaskGroundTruth",
    "TaskInstance",
    "TaskTemplate",
]
