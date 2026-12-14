"""Side-effect-free environment and weight probes shared by local backends.

Startup must be able to say *honestly* whether a backend can run before any
allocation: are we on Apple silicon, is the runtime importable, and does the
configured weights directory contain a checkpoint? These helpers only inspect
the filesystem and ``importlib`` metadata. They never import a heavyweight runtime
to probe, never create directories and never fetch anything.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import Field

from pip_core.schemas import StrictModel

WEIGHT_FILE_GLOBS: tuple[str, ...] = (
    "*.safetensors",
    "*.safetensors.index.json",
    "*.npz",
    "*.bin",
    "*.gguf",
)
CORE_CONFIG_FILES: tuple[str, ...] = ("config.json",)
TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer_config.json",
    "tokenizer.json",
    "preprocessor_config.json",
)
CONFIG_FILES: tuple[str, ...] = CORE_CONFIG_FILES + TOKENIZER_FILES


@dataclass(frozen=True, slots=True)
class PlatformProbe:
    """Observed platform facts, injectable for deterministic tests."""

    system: str
    machine: str
    modules: Mapping[str, bool] = field(default_factory=dict)
    mps_available: bool = False
    python_version: str = ""

    @property
    def platform_label(self) -> str:
        """Short label used in errors and health records."""

        return f"{self.system.lower()}-{self.machine}"

    @property
    def is_apple_silicon(self) -> bool:
        """True on macOS running on an arm64 host."""

        return self.system.lower() == "darwin" and self.machine.lower() in {
            "arm64",
            "aarch64",
        }

    def module_available(self, name: str) -> bool:
        """Whether ``name`` was observed importable."""

        return bool(self.modules.get(name, False))


def detect_platform(module_names: Sequence[str] = ()) -> PlatformProbe:
    """Probe the current host without importing the named heavyweight modules."""

    modules = {
        name: importlib.util.find_spec(name) is not None for name in module_names
    }
    return PlatformProbe(
        system=sys.platform,
        machine=platform.machine(),
        modules=modules,
        python_version=platform.python_version(),
    )


class WeightProbe(StrictModel):
    """Result of looking for a local checkpoint on disk (read-only)."""

    checkpoint_id: str = Field(min_length=1, max_length=200)
    weights_path: str | None = Field(default=None, max_length=4_096)
    searched_paths: tuple[str, ...] = Field(default_factory=tuple)
    present: bool
    missing_files: tuple[str, ...] = Field(default_factory=tuple)
    weight_files: tuple[str, ...] = Field(default_factory=tuple)
    download_attempted: bool = False

    @property
    def missing_detail(self) -> str:
        """Bounded explanation of what is missing."""

        if not self.weights_path:
            return "no weights_path configured"
        if not self.present:
            return f"checkpoint directory {self.weights_path!r} is missing or empty"
        return f"missing files: {', '.join(self.missing_files)}"


def probe_weights(
    checkpoint_id: str, weights_path: Path | str | None
) -> WeightProbe:
    """Inspect a configured checkpoint directory without mutating anything."""

    if weights_path is None:
        return WeightProbe(
            checkpoint_id=checkpoint_id,
            weights_path=None,
            searched_paths=(),
            present=False,
            missing_files=CONFIG_FILES + WEIGHT_FILE_GLOBS,
        )
    path = Path(weights_path).expanduser()
    searched = (str(path),)
    if not path.is_dir():
        return WeightProbe(
            checkpoint_id=checkpoint_id,
            weights_path=str(path),
            searched_paths=searched,
            present=False,
            missing_files=CONFIG_FILES,
        )
    present_files = sorted(item.name for item in path.iterdir() if item.is_file())
    present_set = set(present_files)
    missing_config = tuple(
        name for name in CORE_CONFIG_FILES if name not in present_set
    )
    tokenizer_present = any(name in present_set for name in TOKENIZER_FILES)
    weight_files: list[str] = []
    for name in present_files:
        for pattern in WEIGHT_FILE_GLOBS:
            if Path(name).match(pattern):
                weight_files.append(name)
                break
    if missing_config or not tokenizer_present or not weight_files:
        missing: list[str] = list(missing_config)
        if not tokenizer_present:
            missing.extend(TOKENIZER_FILES)
        if not weight_files:
            missing.extend(WEIGHT_FILE_GLOBS)
        return WeightProbe(
            checkpoint_id=checkpoint_id,
            weights_path=str(path),
            searched_paths=searched,
            present=False,
            missing_files=tuple(missing),
            weight_files=tuple(weight_files),
        )
    return WeightProbe(
        checkpoint_id=checkpoint_id,
        weights_path=str(path),
        searched_paths=searched,
        present=True,
        weight_files=tuple(weight_files),
    )


def require_module(probe: PlatformProbe, name: str) -> bool:
    """Whether a required runtime module was observed."""

    return probe.module_available(name)


__all__ = [
    "CONFIG_FILES",
    "CORE_CONFIG_FILES",
    "TOKENIZER_FILES",
    "WEIGHT_FILE_GLOBS",
    "PlatformProbe",
    "WeightProbe",
    "detect_platform",
    "probe_weights",
    "require_module",
]
