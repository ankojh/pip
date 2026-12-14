"""CLI replay: deterministic reproduction and safe-manifest refusal."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from experiment_helpers import solver_spec

from pip_eval.experiments import ExperimentRunner, export_experiment_manifest

ENGINE_ROOT = Path(__file__).resolve().parents[2] / "engine"


@pytest.fixture(scope="module")
def manifest_path(tmp_path_factory) -> Path:
    result = ExperimentRunner().run(solver_spec(seeds=(3, 5)))
    payload = export_experiment_manifest(result)
    path = tmp_path_factory.mktemp("experiment") / "experiment.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ENGINE_ROOT)}
    return subprocess.run(
        [sys.executable, "-m", "pip_eval.experiments.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
        check=False,
    )


def test_cli_replay_reproduces_the_recorded_result_hash(manifest_path: Path) -> None:
    completed = _run_cli("replay", str(manifest_path))
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["command"] == "replay"
    assert report["reproduced"] is True
    assert report["expected_result_hash"] == report["replayed_result_hash"]
    assert report["manifest"] == manifest_path.name
    assert report["evidence_class"] == "synthetic"
    assert report["verdict"] == "improved"


def test_cli_replay_detects_a_tampered_result_hash(
    manifest_path: Path, tmp_path: Path
) -> None:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["result"]["result_hash"] = "0" * 64
    tampered = tmp_path / "tampered-result.json"
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    completed = _run_cli("replay", str(tampered))
    assert completed.returncode == 1
    report = json.loads(completed.stdout)
    assert report["reproduced"] is False
    assert report["replayed_result_hash"] != "0" * 64


def test_cli_refuses_a_manifest_with_code_or_hooks(
    manifest_path: Path, tmp_path: Path
) -> None:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["hooks"] = [{"module": "evil", "code": "os.system('id')"}]
    refused = tmp_path / "with-hooks.json"
    refused.write_text(json.dumps(payload), encoding="utf-8")
    completed = _run_cli("replay", str(refused))
    assert completed.returncode == 2
    assert completed.stdout == ""
    assert "refused" in completed.stderr


def test_cli_writes_the_report_when_asked(
    manifest_path: Path, tmp_path: Path
) -> None:
    output = tmp_path / "report.json"
    completed = _run_cli("replay", str(manifest_path), "--output", str(output))
    assert completed.returncode == 0, completed.stderr
    on_disk = json.loads(output.read_text(encoding="utf-8"))
    assert on_disk == json.loads(completed.stdout)
    assert on_disk["reproduced"] is True
