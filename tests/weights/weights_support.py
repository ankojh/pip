"""Deterministic invented fixtures and helpers for the M7·2 weights test suite."""

from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path

import numpy as np
import numpy.typing as npt

from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)
from pip_workbenches.weights.checkpoint_manager import (
    CheckpointArtifact,
    WeightCheckpointManager,
)


def tiny_config(**overrides: object) -> ReferenceTransformerConfig:
    fields: dict[str, object] = {
        "d_model": 8,
        "d_mlp": 8,
        "n_layers": 1,
        "n_heads": 1,
        "max_seq_len": 16,
        "seed": 0,
    }
    fields.update(overrides)
    return ReferenceTransformerConfig(**fields)  # type: ignore[arg-type]


def make_base(
    manager: WeightCheckpointManager,
    *,
    config: ReferenceTransformerConfig | None = None,
) -> tuple[ReferenceTransformer, CheckpointArtifact]:
    backend = ReferenceTransformer(config if config is not None else tiny_config())
    artifact = manager.register_base(backend)
    return backend, artifact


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


def sample_tokens() -> tuple[int, ...]:
    return (1, 2, 3, 4)


def token_column_edit_vectors(
    backend: ReferenceTransformer, token_index: int, *, scale: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    weight = np.asarray(backend.parameters["lm_head.weight"], dtype=np.float64)
    column = weight[:, token_index]
    one_hot = np.zeros(weight.shape[1], dtype=np.float64)
    one_hot[token_index] = 1.0
    return (scale - 1.0) * column, one_hot


def logits_of(backend: ReferenceTransformer, tokens: tuple[int, ...]) -> npt.NDArray[np.float64]:
    return np.asarray(backend.forward(tokens).raw_logits, dtype=np.float64)
