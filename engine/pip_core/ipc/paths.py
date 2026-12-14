"""Private filesystem locations for IPC sockets and artifacts.

A Pip socket lives in a 0o700 directory with a 0o600 socket file, so another local
user can neither connect nor read the endpoint. Nothing here touches a personal
directory: callers hand in a base directory or take a temporary one.
"""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

PRIVATE_DIR_MODE = 0o700
PRIVATE_SOCKET_MODE = 0o600


@contextmanager
def private_socket_dir(prefix: str = "pip-ipc-") -> Iterator[Path]:
    """Create a temporary 0o700 directory and remove it afterwards."""

    directory = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        os.chmod(directory, PRIVATE_DIR_MODE)
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def restrict_socket(socket_path: str | os.PathLike[str]) -> None:
    """Force a bound socket file to 0o600 and verify the result."""

    os.chmod(socket_path, PRIVATE_SOCKET_MODE)
    mode = stat.S_IMODE(os.stat(socket_path).st_mode)
    if mode != PRIVATE_SOCKET_MODE:
        raise PermissionError(
            f"socket {socket_path} has mode {oct(mode)}; expected "
            f"{oct(PRIVATE_SOCKET_MODE)}"
        )


def verify_private_socket(socket_path: str | os.PathLike[str]) -> None:
    """Raise when a socket endpoint is reachable by other local users."""

    mode = stat.S_IMODE(os.stat(socket_path).st_mode)
    if mode & 0o077:
        raise PermissionError(
            f"socket {socket_path} is group/world accessible (mode {oct(mode)})"
        )


def verify_private_dir(directory: str | os.PathLike[str]) -> None:
    """Raise when the socket's parent directory is not owner-only."""

    mode = stat.S_IMODE(os.stat(directory).st_mode)
    if mode & 0o077:
        raise PermissionError(
            f"directory {directory} is group/world accessible (mode {oct(mode)})"
        )


__all__ = [
    "PRIVATE_DIR_MODE",
    "PRIVATE_SOCKET_MODE",
    "private_socket_dir",
    "restrict_socket",
    "verify_private_dir",
    "verify_private_socket",
]
