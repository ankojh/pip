"""Shared deterministic fixtures for the M7·1 LLM internals test suite."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from pip_workbenches.session.reference_backend import ReferenceTransformer
from pip_workbenches.session.session import ModelSession, ModelSessionManager


@pytest.fixture()
def session_manager() -> Iterator[ModelSessionManager]:
    manager = ModelSessionManager(backend=ReferenceTransformer())
    try:
        yield manager
    finally:
        manager.close()


@pytest.fixture()
def session(session_manager: ModelSessionManager) -> ModelSession:
    return session_manager.open_session(session_id="llm-internals-test")
