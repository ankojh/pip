"""Deterministic invented fixtures and helpers for the M8·1 training test suite."""

from __future__ import annotations

import contextlib
import hashlib
import os
import platform
import shutil
from pathlib import Path
from typing import Any

from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)
from pip_workbenches.training import (
    CuratedTraceRecord,
    DatasetCurator,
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


def make_sft_dataset(
    curator: DatasetCurator,
    *,
    dataset_id: str = "test-sft",
    version: int = 1,
    examples: tuple[tuple[str, str, str], ...] = (("e1", "say hi", "hi"),),
    template_family: str = "tmpl-form-b",
) -> Any:
    records: list[CuratedTraceRecord] = []
    for record_id, prompt, response in examples:
        task_id = f"task-{dataset_id}-{record_id}"
        records.append(
            CuratedTraceRecord(
                record_id=record_id,
                prompt=prompt,
                response=response,
                source_kind="synthetic_trajectory",
                task_id=task_id,
                template_family=template_family,
                provenance_lineage=SplitFirewall.lineage_hash_for(
                    task_id, template_family
                ),
                approved=True,
                notes="invented training fixture",
            )
        )
    return curator.curate_sft(
        records, dataset_id=dataset_id, version=version, created_at_ms=0
    )


def make_curator() -> DatasetCurator:
    return DatasetCurator(SplitFirewall())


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


def local_real_model_available() -> tuple[bool, str]:
    """Honest local open-weight SFT runtime probe (linux-x64 is UNVERIFIED)."""

    system = platform.system().lower()
    machine = platform.machine().lower()
    if system != "darwin" or machine not in {"arm64", "aarch64"}:
        return (
            False,
            "UNVERIFIED: real local open-weight SFT/LoRA requires Apple-silicon macOS "
            "with a local model and MLX/PyTorch MPS runtime; this host has none",
        )
    if shutil.which("python3") is None:
        return False, "UNVERIFIED: no local Python runtime for an open-weight model"
    model_path = os.environ.get("PIP_TRAINING_REAL_MODEL_PATH")
    if not model_path or not Path(model_path).exists():
        return (
            False,
            "UNVERIFIED: set PIP_TRAINING_REAL_MODEL_PATH to a disposable local "
            "open-weight checkpoint before running the real-model SFT smoke test",
        )
    try:
        import mlx.core  # type: ignore[import-not-found]  # noqa: F401
    except Exception:
        try:
            import torch  # type: ignore[import-not-found]  # noqa: F401
        except Exception:
            return (
                False,
                "UNVERIFIED: neither MLX nor PyTorch is installed on this host",
            )
    return (
        False,
        "UNVERIFIED: the real open-weight runtime adapter is not exercised by the "
        "linux-verified M8.1 suite; run on Apple silicon with a disposable checkpoint",
    )
