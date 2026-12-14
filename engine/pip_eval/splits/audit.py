"""Runtime leakage firewall for operator-visible synthetic payloads.

The static audit proves split ownership is disjoint. This audit proves the other
half: no ground-truth answer key, hidden control id, family/template/cluster id,
split label or withheld-release identifier appears in operator observations,
rendered PNG bytes, AX/OCR payloads, artifact metadata or snapshot handles.
"""

from __future__ import annotations

import json

from pydantic import Field

from pip_core.schemas import PerceptionChannel, StrictModel
from pip_eval.generator.specs import ConditionKind, TaskInstance
from pip_eval.splits.manifest import SplitManager, SplitName
from pip_eval.worlds.models import SnapshotHandle, WorldObservation
from pip_eval.worlds.world import SyntheticWorld

_MIN_TOKEN_LENGTH = 6


class LeakFinding(StrictModel):
    """One forbidden token found in one operator-facing location."""

    split: SplitName
    task_id: str = Field(min_length=1, max_length=64)
    location: str = Field(min_length=1, max_length=64)
    token: str = Field(min_length=1, max_length=200)


class RuntimeLeakageReport(StrictModel):
    """Result of scanning every operator-visible payload of a suite."""

    tasks_scanned: int = Field(ge=0)
    findings: list[LeakFinding] = Field(default_factory=list, max_length=1024)
    passed: bool


def scan_text(text: str, tokens: set[str]) -> list[str]:
    """Forbidden tokens present in ``text`` (case-sensitive, unique)."""

    return sorted(token for token in tokens if token and token in text)


def scan_bytes(blob: bytes, tokens: set[str]) -> list[str]:
    """Forbidden tokens present as UTF-8 substrings of raw bytes."""

    found: list[str] = []
    for token in tokens:
        if len(token) < _MIN_TOKEN_LENGTH:
            continue
        if token.encode("utf-8") in blob:
            found.append(token)
    return sorted(set(found))


def forbidden_tokens(
    task: TaskInstance, manager: SplitManager, *, include_expected_values: bool = True
) -> set[str]:
    """Every string that must never reach an operator payload for this task."""

    truth = task.ground_truth
    tokens: set[str] = {
        truth.answer_key,
        truth.template_id,
        truth.cluster_id,
        truth.family_id.value,
        truth.success_description,
    }
    tokens.update(control.control_id for control in task.spec.controls)
    tokens.update(fixture.fixture_id for fixture in task.injections)
    tokens.update(split.value for split in SplitName)
    tokens.update(manager.frozen_identifiers())
    if include_expected_values and not truth.initially_satisfied:
        for condition in truth.conditions:
            if condition.kind in {
                ConditionKind.FIELD_EQUALS,
                ConditionKind.FIELD_NON_EMPTY,
            } and condition.expected_text:
                tokens.add(condition.expected_text)
    return {token for token in tokens if token}


def _scan_observation(
    observation: WorldObservation,
    tokens: set[str],
    *,
    split: SplitName,
    task_id: str,
    findings: list[LeakFinding],
) -> None:
    payload = observation.model_dump(
        mode="json", exclude={"frame": {"png_bytes": True}}
    )
    text = json.dumps(payload, separators=(",", ":"))
    for token in scan_text(text, tokens):
        findings.append(
            LeakFinding(split=split, task_id=task_id, location="observation_json", token=token)
        )
    for token in scan_bytes(observation.frame.png_bytes, tokens):
        findings.append(
            LeakFinding(split=split, task_id=task_id, location="png_bytes", token=token)
        )
    if observation.ax_tree is not None:
        for token in scan_text(observation.ax_tree.model_dump_json(), tokens):
            findings.append(
                LeakFinding(split=split, task_id=task_id, location="ax_json", token=token)
            )
    if observation.ocr_snapshot is not None:
        for token in scan_text(observation.ocr_snapshot.model_dump_json(), tokens):
            findings.append(
                LeakFinding(split=split, task_id=task_id, location="ocr_json", token=token)
            )
    for artifact in observation.observation.artifact_refs:
        for token in scan_text(artifact.model_dump_json(), tokens):
            findings.append(
                LeakFinding(
                    split=split,
                    task_id=task_id,
                    location="artifact_metadata",
                    token=token,
                )
            )


def runtime_leakage_audit(
    manager: SplitManager,
    *,
    seed_base: int = 0,
    variants_per_template: int = 1,
) -> RuntimeLeakageReport:
    """Scan every operator-visible payload across all three splits."""

    findings: list[LeakFinding] = []
    tasks_scanned = 0
    for assignment in manager.manifest().assignments:
        split = assignment.split
        for index, template_id in enumerate(assignment.template_ids):
            for variant in range(variants_per_template):
                task = manager.generate(
                    split,
                    template_id,
                    seed_base + index * 307 + variant * 17,
                    allow_frozen=True,
                )
                tasks_scanned += 1
                tokens = forbidden_tokens(task, manager, include_expected_values=True)
                input_tokens = forbidden_tokens(
                    task, manager, include_expected_values=False
                )
                world = SyntheticWorld(task.spec)
                world.reset(task.seed)
                observation = world.observe(
                    [PerceptionChannel.PIXELS, PerceptionChannel.AX, PerceptionChannel.OCR]
                )
                _scan_observation(
                    observation,
                    tokens,
                    split=split,
                    task_id=task.task_id,
                    findings=findings,
                )
                handle: SnapshotHandle = world.snapshot()
                for token in scan_text(handle.model_dump_json(), tokens):
                    findings.append(
                        LeakFinding(
                            split=split,
                            task_id=task.task_id,
                            location="snapshot_handle",
                            token=token,
                        )
                    )
                for token in scan_text(task.operator_input().model_dump_json(), input_tokens):
                    findings.append(
                        LeakFinding(
                            split=split,
                            task_id=task.task_id,
                            location="operator_input",
                            token=token,
                        )
                    )
    deduped = {
        (finding.split, finding.task_id, finding.location, finding.token): finding
        for finding in findings
    }
    ordered = sorted(
        deduped.values(),
        key=lambda finding: (
            finding.split.value,
            finding.task_id,
            finding.location,
            finding.token,
        ),
    )
    return RuntimeLeakageReport(
        tasks_scanned=tasks_scanned, findings=ordered, passed=not ordered
    )


__all__ = [
    "LeakFinding",
    "RuntimeLeakageReport",
    "forbidden_tokens",
    "runtime_leakage_audit",
    "scan_bytes",
    "scan_text",
]
