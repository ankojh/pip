"""Subprocess tests for the permission-free handshake fixture.

``python -m pip_core.ipc.handshake`` must exit 0 while requesting no OS permission
and attempting no desktop effect. The subprocess runs the same engine package the
test suite imports.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from pip_core.schemas.goldens import repo_root

SOCKET_LINE = re.compile(r"private socket bound at (?P<path>\S+) \(mode")


def run_handshake(*args: str) -> subprocess.CompletedProcess[str]:
    root = repo_root()
    env = dict(os.environ)
    engine_path = str(root / "engine")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = engine_path if not existing else f"{engine_path}{os.pathsep}{existing}"
    return subprocess.run(
        [sys.executable, "-m", "pip_core.ipc.handshake", *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_handshake_exits_zero_and_reports_every_step() -> None:
    result = run_handshake()

    assert result.returncode == 0, result.stderr
    assert "FAIL" not in result.stdout
    assert "handshake failed" not in result.stderr

    output = result.stdout
    assert "1. private socket bound at" in output
    assert "mode 0o600" in output
    assert "2. hello/capabilities negotiated:" in output
    assert "supported=['ipc', 'dispatch_ledger']" in output
    assert "3. prepare_dispatch recorded and answered:" in output
    assert "status=rejected" in output
    assert "pre_dispatch_check=not_run" in output
    assert "4. query_intent: status=rejected" in output
    assert "5. unknown dispatch rejected with typed error: unknown_dispatch_id" in output
    assert "6. cancel acknowledged:" in output
    assert "no OS permission requested, no desktop effect attempted" in output


def test_handshake_help_exits_zero_without_opening_a_socket() -> None:
    result = run_handshake("--help")

    assert result.returncode == 0, result.stderr
    assert "python -m pip_core.ipc.handshake" in result.stdout
    assert "no desktop effect" in result.stdout
    assert "bound at" not in result.stdout


def test_handshake_removes_its_private_socket_directory() -> None:
    result = run_handshake()

    assert result.returncode == 0, result.stderr
    match = SOCKET_LINE.search(result.stdout)
    assert match is not None
    socket_path = Path(match.group("path"))
    assert not socket_path.exists()
    assert not socket_path.parent.exists()
