"""Deterministic invented fixtures and helpers for the M8·2 DPO test suite."""

from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path
from typing import Any

from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)
from pip_workbenches.training import (
    CuratedPreferenceRecord,
    DatasetCurator,
    PreferenceDataset,
    PreferencePairExample,
    SplitFirewall,
    TrainingBudgets,
)
from pip_workbenches.weights import WeightCheckpointManager


def tiny_config(**overrides: object) -> ReferenceTransformerConfig:
    fields: dict[str, object] = {
        "d_model": 8,
        "d_mlp": 8,
        "n_layers": 1,
        "n_heads": 1,
        "max_seq_len": 128,
        "seed": 0,
    }
    fields.update(overrides)
    return ReferenceTransformerConfig(**fields)  # type: ignore[arg-type]


def default_budgets(**overrides: object) -> TrainingBudgets:
    fields: dict[str, object] = {
        "max_steps": 16,
        "max_wall_seconds": 60.0,
        "max_peak_memory_bytes": 2 * 1024 * 1024 * 1024,
        "max_disk_bytes": 128 * 1024 * 1024,
    }
    fields.update(overrides)
    return TrainingBudgets(**fields)  # type: ignore[arg-type]


def make_base(
    manager: WeightCheckpointManager,
    *,
    config: ReferenceTransformerConfig | None = None,
) -> tuple[ReferenceTransformer, Any]:
    backend = ReferenceTransformer(config if config is not None else tiny_config())
    artifact = manager.register_base(backend)
    return backend, artifact


def make_curator() -> DatasetCurator:
    return DatasetCurator(SplitFirewall())


def make_preference_dataset(
    curator: DatasetCurator,
    *,
    dataset_id: str = "test-dpo",
    version: int = 1,
    pairs: tuple[tuple[str, str, str, str], ...] = (
        ("p1", "say hi", "hi there", "bye now"),
    ),
    template_family: str = "tmpl-form-b",
) -> PreferenceDataset:
    records: list[CuratedPreferenceRecord] = []
    for record_id, prompt, chosen, rejected in pairs:
        task_id = f"task-{dataset_id}-{record_id}"
        records.append(
            CuratedPreferenceRecord(
                record_id=record_id,
                prompt=prompt,
                chosen=chosen,
                rejected=rejected,
                source_kind="synthetic_trajectory",
                task_id=task_id,
                template_family=template_family,
                provenance_lineage=SplitFirewall.lineage_hash_for(
                    task_id, template_family
                ),
                approved=True,
                notes="invented DPO preference fixture",
            )
        )
    return curator.curate_preference(
        records, dataset_id=dataset_id, version=version, created_at_ms=0
    )


def make_pair(
    *,
    pair_id: str = "pair-1",
    prompt: str = "say hi",
    chosen: str = "hi there",
    rejected: str = "bye now",
    task_id: str | None = "task-safe-dpo",
    template_family: str = "tmpl-form-b",
    lineage: str | None = None,
    approved: bool = True,
    redaction_applied: bool = True,
) -> PreferencePairExample:
    from pip_workbenches.training import DatasetProvenance

    return PreferencePairExample(
        pair_id=pair_id,
        prompt=prompt,
        chosen=chosen,
        rejected=rejected,
        provenance=DatasetProvenance(
            source_kind="synthetic_trajectory",
            source_id=pair_id,
            task_id=task_id,
            template_family=template_family,
            provenance_lineage=lineage
            if lineage is not None
            else SplitFirewall.lineage_hash_for(
                task_id or f"task-{pair_id}", template_family
            ),
            approved=approved,
            redaction_applied=redaction_applied,
        ),
    )


def make_writable(root: Path) -> None:
    if not root.exists():
        return
    for path in sorted(root.rglob("*"), reverse=True):
        with contextlib.suppress(OSError):
            os.chmod(path, 0o700 if path.is_dir() else 0o600)
    with contextlib.suppress(OSError):
        os.chmod(root, 0o700)


def file_digest_map(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(chunk)
        result[relative] = hasher.hexdigest()
    return result
