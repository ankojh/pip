"""Development, validation and frozen-release split management.

Two atomic units are held out, exactly as PLAN §09 requires:

* **entire task families** — a family selected for the frozen release never
  appears in development or validation at all;
* **template clusters** — every variant of one template stays in one split.

The manifest is a typed record, so audits compare data rather than trusting a
convention. ``generate`` refuses the frozen split unless a caller explicitly
opts in for an internal leakage audit.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from enum import StrEnum

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_eval.generator.families import TEMPLATES, build_task
from pip_eval.generator.specs import FamilyName, TaskInstance, TaskTemplate


class SplitName(StrEnum):
    """The three fixed evaluation splits."""

    DEV_FAILURE_POOL = "dev_failure_pool"
    SANDBOX_VALIDATION = "sandbox_validation"
    FROZEN_RELEASE = "frozen_release"


class SplitLeakageError(RuntimeError):
    """Raised when a manifest breaks family/cluster isolation."""


class SplitViolation(RuntimeError):
    """Raised when a task is built from a template outside its split."""


class FrozenSplitAccessError(RuntimeError):
    """Raised when code tries to read held-out release templates implicitly."""


class SplitAssignment(StrictModel):
    """Templates owned by exactly one split."""

    split: SplitName
    template_ids: list[str] = Field(min_length=0, max_length=128)
    cluster_ids: list[str] = Field(min_length=0, max_length=128)
    family_ids: list[FamilyName] = Field(min_length=0, max_length=32)


class StaticLeakageAudit(StrictModel):
    """Data-level proof that split ownership is disjoint."""

    passed: bool
    template_overlaps: list[str] = Field(default_factory=list)
    cluster_overlaps: list[str] = Field(default_factory=list)
    frozen_in_development: list[str] = Field(default_factory=list)
    frozen_in_validation: list[str] = Field(default_factory=list)
    release_family_leaks: list[str] = Field(default_factory=list)
    unassigned_templates: list[str] = Field(default_factory=list)
    unknown_templates: list[str] = Field(default_factory=list)


class SplitManifest(StrictModel):
    """Versioned, auditable split manifest."""

    manifest_id: str = Field(min_length=1, max_length=64)
    seed: int = Field(ge=0)
    release_families: list[FamilyName] = Field(default_factory=list, max_length=16)
    assignments: list[SplitAssignment] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def _every_split_present_once(self) -> SplitManifest:
        names = [assignment.split for assignment in self.assignments]
        if set(names) != set(SplitName):
            raise ValueError("manifest must assign all three splits exactly once")
        if len(names) != len(set(names)):
            raise ValueError("duplicate split assignment")
        return self

    def assignment(self, split: SplitName) -> SplitAssignment:
        """Assignment for one split."""

        for assignment in self.assignments:
            if assignment.split is split:
                return assignment
        raise KeyError(f"split {split.value!r} is missing from the manifest")

    def template_ids(self, split: SplitName) -> list[str]:
        """Template ids owned by ``split``."""

        return list(self.assignment(split).template_ids)


class SplitManager:
    """Partitions templates into the three splits and audits isolation."""

    def __init__(
        self,
        templates: Sequence[TaskTemplate] | None = None,
        *,
        release_families: Sequence[FamilyName] = (
            FamilyName.MULTI_PATH,
            FamilyName.IMPOSSIBLE,
        ),
        seed: int = 0,
    ) -> None:
        self._templates = tuple(templates) if templates is not None else TEMPLATES
        self._release_families = tuple(release_families)
        self._seed = seed
        by_split: dict[SplitName, tuple[list[str], list[str], list[FamilyName]]] = {
            split: ([], [], []) for split in SplitName
        }
        cluster_index: dict[str, int] = {}
        for family in sorted(
            {template.family_id for template in self._templates},
            key=lambda item: item.value,
        ):
            if family in self._release_families:
                continue
            clusters = sorted(
                {
                    template.cluster_id
                    for template in self._templates
                    if template.family_id is family
                }
            )
            for index, cluster in enumerate(clusters):
                cluster_index[cluster] = index
        for template in self._templates:
            split = self._assign(template, cluster_index.get(template.cluster_id, 0))
            template_ids, cluster_ids, family_ids = by_split[split]
            template_ids.append(template.template_id)
            cluster_ids.append(template.cluster_id)
            if template.family_id not in family_ids:
                family_ids.append(template.family_id)
        assignments = [
            SplitAssignment(
                split=split,
                template_ids=sorted(by_split[split][0]),
                cluster_ids=sorted(by_split[split][1]),
                family_ids=sorted(by_split[split][2], key=lambda item: item.value),
            )
            for split in SplitName
        ]
        self._manifest = SplitManifest(
            manifest_id="manifest-"
            + hashlib.sha256(
                (
                    f"{seed}:"
                    + ",".join(template.template_id for template in self._templates)
                ).encode()
            ).hexdigest()[:16],
            seed=seed,
            release_families=sorted(self._release_families, key=lambda item: item.value),
            assignments=assignments,
        )
        self._audit = self._static_audit()
        self.assert_no_leakage()

    def _assign(self, template: TaskTemplate, cluster_index: int) -> SplitName:
        if template.family_id in self._release_families:
            return SplitName.FROZEN_RELEASE
        # Alternating clusters keeps every non-release family represented on both
        # sides while every cluster (and therefore every variant) stays whole.
        if (cluster_index + self._seed) % 2 == 0:
            return SplitName.DEV_FAILURE_POOL
        return SplitName.SANDBOX_VALIDATION

    def manifest(self) -> SplitManifest:
        """The immutable split manifest."""

        return self._manifest

    def static_audit(self) -> StaticLeakageAudit:
        """Data-level leakage audit result."""

        return self._audit

    def assert_no_leakage(self) -> None:
        """Raise when the manifest breaks isolation."""

        audit = self._audit
        if audit.passed:
            return
        raise SplitLeakageError(
            "split isolation failed: "
            f"template_overlaps={audit.template_overlaps}, "
            f"cluster_overlaps={audit.cluster_overlaps}, "
            f"frozen_in_development={audit.frozen_in_development}, "
            f"frozen_in_validation={audit.frozen_in_validation}, "
            f"release_family_leaks={audit.release_family_leaks}, "
            f"unassigned={audit.unassigned_templates}"
        )

    def templates(self, split: SplitName) -> list[TaskTemplate]:
        """Templates owned by a split."""

        ids = set(self._manifest.template_ids(split))
        return [template for template in self._templates if template.template_id in ids]

    def template_ids(self, split: SplitName) -> list[str]:
        """Template ids owned by a split."""

        return self._manifest.template_ids(split)

    def split_of(self, template_id: str) -> SplitName:
        """Split that owns a template; unknown templates raise ``KeyError``."""

        for assignment in self._manifest.assignments:
            if template_id in assignment.template_ids:
                return assignment.split
        raise KeyError(f"unknown template {template_id!r}")

    def split_of_task(self, task: TaskInstance) -> SplitName:
        """Split that owns a generated task."""

        return self.split_of(task.template_id)

    def generate(
        self,
        split: SplitName,
        template_id: str,
        seed: int = 0,
        *,
        allow_frozen: bool = False,
    ) -> TaskInstance:
        """Build one task, refusing implicit access to the frozen release."""

        if split is SplitName.FROZEN_RELEASE and not allow_frozen:
            raise FrozenSplitAccessError(
                "frozen_release is held out; pass allow_frozen=True only for an "
                "internal leakage audit, never for tuning or RSI diagnosis"
            )
        owner = self.split_of(template_id)
        if owner is not split:
            raise SplitViolation(
                f"template {template_id!r} belongs to {owner.value!r}, not {split.value!r}"
            )
        template = next(
            template
            for template in self._templates
            if template.template_id == template_id
        )
        return build_task(template, seed)

    def suite(
        self,
        split: SplitName,
        *,
        seed_base: int = 0,
        variants_per_template: int = 1,
        allow_frozen: bool = False,
    ) -> list[TaskInstance]:
        """Build a deterministic suite for one split."""

        tasks: list[TaskInstance] = []
        for index, template in enumerate(self.templates(split)):
            for variant in range(variants_per_template):
                tasks.append(
                    self.generate(
                        split,
                        template.template_id,
                        seed_base + index * 211 + variant * 13,
                        allow_frozen=allow_frozen,
                    )
                )
        return tasks

    def all_suite(
        self, *, seed_base: int = 0, variants_per_template: int = 1
    ) -> dict[SplitName, list[TaskInstance]]:
        """Every split's suite, using the internal frozen-audit allowance."""

        return {
            split: self.suite(
                split,
                seed_base=seed_base,
                variants_per_template=variants_per_template,
                allow_frozen=True,
            )
            for split in SplitName
        }

    def frozen_identifiers(self) -> set[str]:
        """Template ids, cluster ids and family ids withheld in the release."""

        frozen = self._manifest.assignment(SplitName.FROZEN_RELEASE)
        tokens = set(frozen.template_ids)
        tokens.update(frozen.cluster_ids)
        tokens.update(family.value for family in frozen.family_ids)
        return tokens

    def _static_audit(self) -> StaticLeakageAudit:
        all_template_ids = {template.template_id for template in self._templates}
        seen_templates: dict[str, SplitName] = {}
        seen_clusters: dict[str, SplitName] = {}
        template_overlaps: list[str] = []
        cluster_overlaps: list[str] = []
        for assignment in self._manifest.assignments:
            for template_id in assignment.template_ids:
                if template_id in seen_templates:
                    template_overlaps.append(template_id)
                seen_templates[template_id] = assignment.split
            for cluster_id in assignment.cluster_ids:
                if cluster_id in seen_clusters:
                    cluster_overlaps.append(cluster_id)
                seen_clusters[cluster_id] = assignment.split
        frozen = self._manifest.assignment(SplitName.FROZEN_RELEASE)
        development = self._manifest.assignment(SplitName.DEV_FAILURE_POOL)
        validation = self._manifest.assignment(SplitName.SANDBOX_VALIDATION)
        frozen_templates = set(frozen.template_ids)
        frozen_clusters = set(frozen.cluster_ids)
        frozen_in_development = sorted(
            (frozen_templates | frozen_clusters)
            & (set(development.template_ids) | set(development.cluster_ids))
        )
        frozen_in_validation = sorted(
            (frozen_templates | frozen_clusters)
            & (set(validation.template_ids) | set(validation.cluster_ids))
        )
        release_family_leaks = sorted(
            template.template_id
            for template in self._templates
            if template.family_id in self._release_families
            and self.split_of(template.template_id) is not SplitName.FROZEN_RELEASE
        )
        unassigned = sorted(all_template_ids - set(seen_templates))
        unknown = sorted(set(seen_templates) - all_template_ids)
        passed = not (
            template_overlaps
            or cluster_overlaps
            or frozen_in_development
            or frozen_in_validation
            or release_family_leaks
            or unassigned
            or unknown
        )
        return StaticLeakageAudit(
            passed=passed,
            template_overlaps=sorted(set(template_overlaps)),
            cluster_overlaps=sorted(set(cluster_overlaps)),
            frozen_in_development=frozen_in_development,
            frozen_in_validation=frozen_in_validation,
            release_family_leaks=release_family_leaks,
            unassigned_templates=unassigned,
            unknown_templates=unknown,
        )


__all__ = [
    "FrozenSplitAccessError",
    "SplitAssignment",
    "SplitLeakageError",
    "SplitManager",
    "SplitManifest",
    "SplitName",
    "SplitViolation",
    "StaticLeakageAudit",
]
