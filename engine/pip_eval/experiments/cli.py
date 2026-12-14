"""Command-line replay for safe experiment manifests (M0·4).

Usage::

    python -m pip_eval.experiments.cli replay <manifest.json> [--output report.json]

The command reads a safe manifest, validates it as inert data, resolves only the
builtin deterministic fake adapters, reruns the predeclared experiment and
compares the recomputed result hash with the manifest's recorded hash. It never
loads a module, executes a hook, grants a permission or touches the desktop.

Exit codes: ``0`` reproduced, ``1`` replay mismatch, ``2`` refused manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pip_eval.experiments.adapters import builtin_adapters
from pip_eval.experiments.io import (
    ExperimentManifestError,
    import_experiment_manifest,
    manifest_result_hash,
    read_manifest_file,
)
from pip_eval.experiments.redact import UnsafeManifestError
from pip_eval.experiments.runner import ExperimentRunner

EXIT_REPRODUCED = 0
EXIT_MISMATCH = 1
EXIT_REFUSED = 2

PROGRAM = "python -m pip_eval.experiments.cli"


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser; one subcommand, ``replay``."""

    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description=(
            "Replay a safe synthetic experiment manifest deterministically. "
            "Manifests are data only: no code, hooks or permissions are loaded."
        ),
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    replay = subcommands.add_parser(
        "replay", help="validate a manifest and reproduce its result hash"
    )
    replay.add_argument("manifest", help="path to a safe experiment manifest JSON")
    replay.add_argument(
        "--output",
        default=None,
        help="optional path for the JSON replay report",
    )
    return parser


def replay_manifest(manifest_path: Path | str) -> dict[str, Any]:
    """Validate, rerun and compare one manifest; returns the replay report."""

    manifest = read_manifest_file(manifest_path)
    spec = import_experiment_manifest(manifest)
    result = ExperimentRunner().run(spec, adapters=builtin_adapters())
    expected = manifest_result_hash(manifest)
    return {
        "command": "replay",
        "manifest": Path(manifest_path).name,
        "experiment_id": result.experiment_id,
        "declaration_hash": result.declaration_hash,
        "expected_result_hash": expected,
        "replayed_result_hash": result.result_hash,
        "reproduced": expected == result.result_hash,
        "cluster_count": result.stats.cluster_count,
        "verdict": result.verdict.value,
        "finalist_arm_id": result.finalist_arm_id,
        "evidence_class": result.evidence_class,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns a process exit code."""

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command != "replay":
        parser.error(f"unknown command {args.command!r}")
    try:
        report = replay_manifest(args.manifest)
    except (
        ExperimentManifestError,
        UnsafeManifestError,
        OSError,
        ValueError,
    ) as exc:
        print(f"replay refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return EXIT_REPRODUCED if report["reproduced"] is True else EXIT_MISMATCH


if __name__ == "__main__":
    raise SystemExit(main())
