"""Shared deterministic fixtures for the M7·4 network extensions test suite."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from pip_workbenches.network_extensions import (
    default_extension_registry,
    register_flow_surgery_plugins,
)
from pip_workbenches.network_extensions.registry import NetworkExtensionRegistry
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
    return session_manager.open_session(session_id="network-extensions-test")


@pytest.fixture()
def registry() -> NetworkExtensionRegistry:
    return default_extension_registry()


@pytest.fixture(autouse=True)
def _ensure_flow_surgery_plugins_registered() -> None:
    register_flow_surgery_plugins()
