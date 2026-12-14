"""Shared pytest helpers for the Pip contract suite.

Nothing here touches a real desktop, a live account, or the network: fixtures are
invented and every socket lives in a private temporary directory.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pip_core.schemas.goldens import repo_root


@pytest.fixture(scope="session")
def repository_root() -> Path:
    """Absolute path of the checkout under test."""

    return repo_root()


@pytest.fixture()
def golden_dir() -> Path:
    """Committed golden fixture directory."""

    return repo_root() / "schemas" / "v1" / "goldens"
