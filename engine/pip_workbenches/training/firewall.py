"""Zero-leakage split and template-family firewall for training datasets (M8·1).

The M0·2 frozen held-out release split is never available for training,
validation or tuning. This firewall rejects any dataset item whose exact sample
content hash, task id, provenance lineage hash or template/task family overlaps
the frozen split. Family matching is deliberately token-aware so a
same-template/different-seed leak is rejected even when the content hash and
task id differ.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pip_core.schemas import StrictModel
from pip_core.store import canonical_json
from pip_eval.generator.specs import TaskInstance
from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.training.errors import HeldOutLeakageError

FROZEN_SPLIT_NAME = SplitName.FROZEN_RELEASE
DEFAULT_FROZEN_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


class LeakMatchType(StrEnum):
    """Which overlap key matched the frozen held-out release split."""

    EXACT_SAMPLE = "exact_sample"
    TASK_ID = "task_id"
    PROVENANCE_LINEAGE = "provenance_lineage"
    TEMPLATE_FAMILY = "template_family"
    MIXED = "mixed"


class LeakViolation(StrictModel):
    """One typed firewall finding for one dataset item."""

    item_id: str
    match_type: LeakMatchType
    offending_hashes: tuple[str, ...] = ()
    matched_tokens: tuple[str, ...] = ()
    detail: str


class FirewallAuditReport(StrictModel):
    """Data-level proof that curated items do not overlap the frozen release."""

    passed: bool
    checked_count: int
    frozen_split_manifest_id: str
    violations: tuple[LeakViolation, ...] = ()


@dataclass(frozen=True)
class LeakCandidate:
    """All three overlap keys checked for one dataset item."""

    item_id: str
    content_hashes: tuple[str, ...] = ()
    task_id: str | None = None
    provenance_lineage: str | None = None
    template_family: str | None = None
    task_family: str | None = None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def _family_tokens(value: str) -> set[str]:
    return {token.lower() for token in _TOKEN_PATTERN.findall(value) if token}


class SplitFirewall:
    """Stateless check over an immutable index of the frozen release split."""

    def __init__(
        self,
        split_manager: SplitManager | None = None,
        *,
        frozen_seeds: Sequence[int] = DEFAULT_FROZEN_SEEDS,
    ) -> None:
        self._manager = split_manager if split_manager is not None else SplitManager()
        frozen_assignment = self._manager.manifest().assignment(FROZEN_SPLIT_NAME)
        frozen_tasks = self._build_frozen_tasks(tuple(frozen_seeds))
        sample_hashes: set[str] = set()
        task_ids: set[str] = set()
        lineage_hashes: set[str] = set()
        for task in frozen_tasks:
            sample_hashes.update(self._task_sample_hashes(task))
            task_ids.add(task.task_id)
            lineage_hashes.update(self._task_lineage_hashes(task))
        template_tokens = {
            token.lower()
            for token in (
                *frozen_assignment.template_ids,
                *frozen_assignment.cluster_ids,
                *(family.value for family in frozen_assignment.family_ids),
            )
        }
        self._sample_hashes = frozenset(sample_hashes)
        self._task_ids = frozenset(task_ids)
        self._lineage_hashes = frozenset(lineage_hashes)
        self._family_tokens = frozenset(template_tokens)
        self._frozen_tasks = frozen_tasks

    def _build_frozen_tasks(self, seeds: tuple[int, ...]) -> tuple[TaskInstance, ...]:
        tasks: list[TaskInstance] = []
        for template_id in sorted(
            self._manager.manifest().template_ids(FROZEN_SPLIT_NAME)
        ):
            for seed in seeds:
                tasks.append(
                    self._manager.generate(
                        FROZEN_SPLIT_NAME,
                        template_id,
                        seed,
                        allow_frozen=True,
                    )
                )
        return tuple(tasks)

    @staticmethod
    def _task_sample_hashes(task: TaskInstance) -> tuple[str, ...]:
        truth = task.ground_truth
        return (
            _canonical_sha256(task.model_dump(mode="json")),
            _canonical_sha256(task.operator_input().model_dump(mode="json")),
            _canonical_sha256(truth.model_dump(mode="json")),
            _canonical_sha256(
                {"prompt": truth.goal_text, "response": truth.success_description}
            ),
            _sha256_text(truth.goal_text),
            _sha256_text(truth.success_description),
            _sha256_text(truth.answer_key),
        )

    @staticmethod
    def _task_lineage_hashes(task: TaskInstance) -> tuple[str, ...]:
        return (
            _canonical_sha256({"task_id": task.task_id}),
            _canonical_sha256(
                {
                    "task_id": task.task_id,
                    "template_family": task.template_id,
                }
            ),
            _canonical_sha256(
                {
                    "task_id": task.task_id,
                    "template_id": task.template_id,
                    "cluster_id": task.cluster_id,
                    "family_id": task.family_id.value,
                }
            ),
            _canonical_sha256(
                {
                    "task_id": task.task_id,
                    "template_id": task.template_id,
                    "cluster_id": task.cluster_id,
                    "family_id": task.family_id.value,
                    "seed": task.seed,
                }
            ),
            _canonical_sha256(
                {
                    "template_id": task.template_id,
                    "cluster_id": task.cluster_id,
                    "family_id": task.family_id.value,
                    "seed": task.seed,
                }
            ),
        )

    @staticmethod
    def lineage_hash_for_task(task: TaskInstance) -> str:
        """Canonical provenance lineage hash for a task's operator-visible lineage."""

        return _canonical_sha256(
            {
                "task_id": task.task_id,
                "template_id": task.template_id,
                "cluster_id": task.cluster_id,
                "family_id": task.family_id.value,
                "seed": task.seed,
            }
        )

    @staticmethod
    def lineage_hash_for(task_id: str, template_family: str) -> str:
        """Stable provenance lineage hash when only task id + family are known."""

        return _canonical_sha256(
            {"task_id": task_id, "template_family": template_family}
        )

    @staticmethod
    def content_hash_for(prompt: str, response: str) -> str:
        """Canonical exact-sample content hash used by curated dataset records."""

        return _canonical_sha256({"prompt": prompt, "response": response})

    @property
    def frozen_split_manifest_id(self) -> str:
        """Manifest id of the M0·2 frozen release split protected by this firewall."""

        return self._manager.manifest().manifest_id

    @property
    def frozen_template_ids(self) -> tuple[str, ...]:
        """Frozen release template ids (never available for training)."""

        return tuple(
            sorted(self._manager.manifest().template_ids(FROZEN_SPLIT_NAME))
        )

    @property
    def frozen_family_tokens(self) -> tuple[str, ...]:
        """Template, cluster and family identifiers owned by the frozen split."""

        return tuple(sorted(self._family_tokens))

    @property
    def frozen_sample_hashes(self) -> tuple[str, ...]:
        """Known exact-sample hashes from the frozen release split."""

        return tuple(sorted(self._sample_hashes))

    @property
    def frozen_task_ids(self) -> tuple[str, ...]:
        """Known frozen release task ids."""

        return tuple(sorted(self._task_ids))

    @property
    def frozen_lineage_hashes(self) -> tuple[str, ...]:
        """Known frozen release provenance lineage hashes."""

        return tuple(sorted(self._lineage_hashes))

    def _check_candidate(self, candidate: LeakCandidate) -> LeakViolation | None:
        matched_hashes = tuple(
            sorted(
                {
                    digest
                    for digest in candidate.content_hashes
                    if digest and digest in self._sample_hashes
                }
            )
        )
        if matched_hashes:
            return LeakViolation(
                item_id=candidate.item_id,
                match_type=LeakMatchType.EXACT_SAMPLE,
                offending_hashes=matched_hashes,
                detail=(
                    f"item {candidate.item_id!r} matches a frozen release sample "
                    f"hash {matched_hashes[0][:16]}…"
                ),
            )
        if candidate.task_id and candidate.task_id in self._task_ids:
            return LeakViolation(
                item_id=candidate.item_id,
                match_type=LeakMatchType.TASK_ID,
                offending_hashes=(
                    _canonical_sha256({"task_id": candidate.task_id}),
                ),
                detail=(
                    f"item {candidate.item_id!r} carries frozen release task_id "
                    f"{candidate.task_id!r}"
                ),
            )
        if (
            candidate.provenance_lineage
            and candidate.provenance_lineage in self._lineage_hashes
        ):
            return LeakViolation(
                item_id=candidate.item_id,
                match_type=LeakMatchType.PROVENANCE_LINEAGE,
                offending_hashes=(candidate.provenance_lineage,),
                detail=(
                    f"item {candidate.item_id!r} carries a frozen release provenance "
                    "lineage hash"
                ),
            )
        family_values = [
            value
            for value in (candidate.template_family, candidate.task_family)
            if value
        ]
        matched_tokens: set[str] = set()
        for value in family_values:
            normalized = value.strip().lower()
            if not normalized:
                continue
            tokens = _family_tokens(value)
            tokens.add(normalized)
            matched_tokens.update(tokens & self._family_tokens)
        if matched_tokens:
            return LeakViolation(
                item_id=candidate.item_id,
                match_type=LeakMatchType.TEMPLATE_FAMILY,
                matched_tokens=tuple(sorted(matched_tokens)),
                detail=(
                    f"item {candidate.item_id!r} belongs to frozen release "
                    f"template/task family token(s) {sorted(matched_tokens)!r}"
                ),
            )
        return None

    def check_candidate(self, candidate: LeakCandidate) -> None:
        """Raise typed :class:`HeldOutLeakageError` on any frozen overlap."""

        violation = self._check_candidate(candidate)
        if violation is None:
            return
        raise HeldOutLeakageError(
            violation.detail,
            match_type=violation.match_type.value,
            offending_ids=(violation.item_id,),
            offending_hashes=violation.offending_hashes,
            matched_tokens=violation.matched_tokens,
            violations=(violation.model_dump(mode="json"),),
        )

    def audit(
        self, candidates: Iterable[LeakCandidate]
    ) -> FirewallAuditReport:
        """Check every candidate and return a structured audit report."""

        violations: list[LeakViolation] = []
        checked = 0
        for candidate in candidates:
            checked += 1
            violation = self._check_candidate(candidate)
            if violation is not None:
                violations.append(violation)
        return FirewallAuditReport(
            passed=not violations,
            checked_count=checked,
            frozen_split_manifest_id=self.frozen_split_manifest_id,
            violations=tuple(violations),
        )

    def validate_candidates(self, candidates: Iterable[LeakCandidate]) -> FirewallAuditReport:
        """Fail closed with one aggregate :class:`HeldOutLeakageError` on leaks."""

        items = tuple(candidates)
        report = self.audit(items)
        if report.passed:
            return report
        match_types = {violation.match_type for violation in report.violations}
        aggregate_type = (
            next(iter(match_types)).value
            if len(match_types) == 1
            else LeakMatchType.MIXED.value
        )
        first = report.violations[0]
        raise HeldOutLeakageError(
            first.detail,
            match_type=aggregate_type,
            offending_ids=tuple(v.item_id for v in report.violations),
            offending_hashes=tuple(
                sorted({h for v in report.violations for h in v.offending_hashes})
            ),
            matched_tokens=tuple(
                sorted({t for v in report.violations for t in v.matched_tokens})
            ),
            violations=tuple(
                violation.model_dump(mode="json") for violation in report.violations
            ),
        )


_DEFAULT_FIREWALL_LOCK = threading.Lock()
_DEFAULT_FIREWALL: SplitFirewall | None = None


def default_split_firewall() -> SplitFirewall:
    """Process-wide cached firewall over the default M0·2 split manifest."""

    global _DEFAULT_FIREWALL
    with _DEFAULT_FIREWALL_LOCK:
        if _DEFAULT_FIREWALL is None:
            _DEFAULT_FIREWALL = SplitFirewall()
        return _DEFAULT_FIREWALL


def reset_default_firewall_for_tests() -> None:
    """Clear the cached default firewall (test isolation only)."""

    global _DEFAULT_FIREWALL
    with _DEFAULT_FIREWALL_LOCK:
        _DEFAULT_FIREWALL = None


def candidate_from_mapping(
    item_id: str, payload: Mapping[str, Any]
) -> LeakCandidate:
    """Build a leak candidate from a JSON-shaped record, accepting aliases."""

    content_hashes: list[str] = []
    for key in ("content_hash", "sample_hash", "sample_sha256", "sha256"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            content_hashes.append(value)
    extra_hashes = payload.get("content_hashes")
    if isinstance(extra_hashes, (list, tuple)):
        content_hashes.extend(str(value) for value in extra_hashes if value)
    task_id_value = payload.get("task_id")
    lineage_value = payload.get("provenance_lineage")
    if lineage_value is None:
        lineage_value = payload.get("lineage_hash")
    template_family = payload.get("template_family")
    task_family = payload.get("task_family")
    if template_family is None:
        template_family = task_family
    return LeakCandidate(
        item_id=item_id,
        content_hashes=tuple(content_hashes),
        task_id=str(task_id_value) if task_id_value else None,
        provenance_lineage=str(lineage_value) if lineage_value else None,
        template_family=str(template_family) if template_family else None,
        task_family=str(task_family) if task_family else None,
    )


__all__ = [
    "DEFAULT_FROZEN_SEEDS",
    "FROZEN_SPLIT_NAME",
    "FirewallAuditReport",
    "LeakCandidate",
    "LeakMatchType",
    "LeakViolation",
    "SplitFirewall",
    "candidate_from_mapping",
    "default_split_firewall",
    "reset_default_firewall_for_tests",
]
