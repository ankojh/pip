"""Pip local engine.

The engine owns model runtimes, perception preprocessing, agent orchestration and
evaluation. It never holds a desktop input handle: every desktop effect is
requested through the private IPC contract in :mod:`pip_core.ipc` and executed by
the native macOS shell.
"""

from __future__ import annotations

from typing import Final

__all__ = ["SCHEMA_VERSION"]

SCHEMA_VERSION: Final = "1.0"
