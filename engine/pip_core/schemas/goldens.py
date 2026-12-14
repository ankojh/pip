"""Locate and load the shared Schema v1 golden fixtures.

Goldens are generated from the Python models (see
:mod:`pip_core.schemas.generate_goldens`) and committed at ``schemas/v1/goldens``.
Both the Python contract suite and the Swift test target read the same files, which
is what makes the cross-language parity check meaningful.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

MANIFEST_NAME = "manifest.json"
GOLDENS_ENV_VAR = "PIP_GOLDENS_DIR"


def repo_root() -> Path:
    """Best-effort repository root for an editable checkout."""

    module_path = Path(__file__).resolve()
    for candidate in module_path.parents:
        if (candidate / "schemas" / "v1" / "goldens").is_dir():
            return candidate
    return module_path.parents[3]


def goldens_dir() -> Path:
    """Directory holding the committed golden JSON fixtures."""

    override = os.environ.get(GOLDENS_ENV_VAR)
    if override:
        return Path(override)
    return repo_root() / "schemas" / "v1" / "goldens"


@dataclass(frozen=True)
class GoldenFixture:
    """One golden file and the Schema v1 model it must round-trip through."""

    file: str
    model: str
    description: str

    def path(self) -> Path:
        """Absolute path of the fixture file."""

        return goldens_dir() / self.file

    def load(self) -> dict[str, object]:
        """Decoded JSON object for this fixture."""

        loaded = json.loads(self.path().read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"golden {self.file} must be a JSON object")
        return loaded


def load_manifest() -> list[GoldenFixture]:
    """Read the golden manifest, failing loudly when it is missing or malformed."""

    manifest_path = goldens_dir() / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"missing golden manifest at {manifest_path}; run "
            "`python -m pip_core.schemas.generate_goldens`"
        )
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    fixtures = []
    for entry in raw["fixtures"]:
        fixtures.append(
            GoldenFixture(
                file=str(entry["file"]),
                model=str(entry["model"]),
                description=str(entry.get("description", "")),
            )
        )
    return fixtures


def load_golden(file: str) -> dict[str, object]:
    """Load one golden by file name."""

    path = goldens_dir() / file
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"golden {file} must be a JSON object")
    return loaded


__all__ = [
    "GOLDENS_ENV_VAR",
    "MANIFEST_NAME",
    "GoldenFixture",
    "goldens_dir",
    "load_golden",
    "load_manifest",
    "repo_root",
]
