"""Fixtures for the M1·2 deterministic model/perception suite."""

from __future__ import annotations

import socket
from collections.abc import Iterator

import pytest
from model_support import ManualClock


@pytest.fixture()
def manual_clock() -> ManualClock:
    """A clock tests advance explicitly for deterministic stage timings."""

    return ManualClock()


@pytest.fixture()
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail any attempt to open a network socket (proves zero silent downloads)."""

    def blocked_connect(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            "network access is forbidden in the deterministic suite; "
            "Pip must never download weights or call a remote provider implicitly"
        )

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)
    monkeypatch.setattr(socket, "create_connection", blocked_connect)
    yield
