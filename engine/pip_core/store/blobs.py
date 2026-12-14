"""Private content-addressed blob store (SHA-256), decoupled from SQLite.

Guarantees:

* the root directory is created ``0o700`` and every blob is ``0o600``;
* a blob is written to a private temporary file in the same directory, fsynced,
  then atomically renamed, so a reader never observes a partial payload;
* interrupted temp files are discoverable and removable (:meth:`cleanup_temp_files`);
* unreachable blobs left behind by a failed metadata commit are removed by
  :meth:`gc`, which only keeps content addresses named by retained metadata.

No method here trusts a caller-provided path: content is addressed by its digest
and a malformed digest is rejected before touching the filesystem.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import tempfile
from collections.abc import Iterator, Set
from dataclasses import dataclass
from pathlib import Path

from pip_core.store.errors import BlobNotFoundError

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DIR_MODE = 0o700
_FILE_MODE = 0o600


@dataclass(frozen=True)
class BlobWriteResult:
    """Result of an atomic content-addressed write."""

    sha256: str
    size_bytes: int
    original_bytes: int
    retained_bytes: int
    truncated: bool
    created: bool
    path: Path


class BlobStore:
    """A private directory of SHA-256 addressed payloads."""

    def __init__(self, root: Path | str, *, fsync: bool = True) -> None:
        self._root = Path(root)
        self._fsync = fsync
        self._ensure_root()

    @property
    def root(self) -> Path:
        """The private blob directory."""

        return self._root

    def put_bytes(self, data: bytes, *, max_bytes: int | None = None) -> BlobWriteResult:
        """Store ``data``, truncated to ``max_bytes`` when a cap is supplied.

        Truncation is reported with ``original_bytes``/``retained_bytes`` and
        ``truncated``; the retained *prefix* is what the content address names.
        """

        if max_bytes is not None and max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        original_bytes = len(data)
        if max_bytes is not None and original_bytes > max_bytes:
            retained = data[:max_bytes]
            truncated = True
        else:
            retained = data
            truncated = False
        sha256 = hashlib.sha256(retained).hexdigest()
        path = self._path(sha256)
        if path.is_file():
            os.chmod(path, _FILE_MODE)
            return BlobWriteResult(
                sha256=sha256,
                size_bytes=len(retained),
                original_bytes=original_bytes,
                retained_bytes=len(retained),
                truncated=truncated,
                created=False,
                path=path,
            )
        parent = path.parent
        parent.mkdir(parents=True, exist_ok=True)
        os.chmod(parent, _DIR_MODE)
        fd, temp_name = tempfile.mkstemp(prefix=".tmp-", dir=parent)
        temp_path = Path(temp_name)
        renamed = False
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(retained)
                handle.flush()
                if self._fsync:
                    os.fsync(handle.fileno())
            os.chmod(temp_path, _FILE_MODE)
            os.replace(temp_path, path)
            renamed = True
            if self._fsync:
                self._fsync_dir(parent)
        finally:
            if not renamed:
                with contextlib.suppress(FileNotFoundError):
                    temp_path.unlink()
        os.chmod(path, _FILE_MODE)
        return BlobWriteResult(
            sha256=sha256,
            size_bytes=len(retained),
            original_bytes=original_bytes,
            retained_bytes=len(retained),
            truncated=truncated,
            created=True,
            path=path,
        )

    def get_bytes(self, sha256: str) -> bytes:
        """Read one blob, failing explicitly when it is missing."""

        path = self._path(sha256)
        try:
            return path.read_bytes()
        except FileNotFoundError as exc:
            raise BlobNotFoundError(f"blob {sha256} is not present") from exc

    def has(self, sha256: str) -> bool:
        """True when the blob file exists."""

        return self._path(sha256).is_file()

    def path_for(self, sha256: str) -> Path:
        """Return the deterministic path for ``sha256`` (it may not exist)."""

        return self._path(sha256)

    def delete(self, sha256: str) -> bool:
        """Delete one blob; returns whether a file was removed."""

        path = self._path(sha256)
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        return True

    def iter_shas(self) -> Iterator[str]:
        """Yield every plausible content address currently on disk, sorted."""

        found: list[str] = []
        if not self._root.is_dir():
            return iter(())
        for directory in sorted(self._root.iterdir()):
            if not directory.is_dir():
                continue
            for entry in directory.iterdir():
                if entry.is_file() and _SHA256_RE.match(entry.name):
                    found.append(entry.name)
        found.sort()
        return iter(found)

    def scan_temp_files(self) -> tuple[Path, ...]:
        """List interrupted temporary writes, newest path order is irrelevant."""

        if not self._root.is_dir():
            return ()
        return tuple(sorted(path for path in self._root.rglob(".tmp-*") if path.is_file()))

    def cleanup_temp_files(self) -> int:
        """Remove interrupted temporary writes and return how many were deleted."""

        removed = 0
        for path in self.scan_temp_files():
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            removed += 1
        return removed

    def scan_orphans(self, reachable: Set[str]) -> tuple[str, ...]:
        """Content addresses on disk that no retained metadata references."""

        return tuple(sha for sha in self.iter_shas() if sha not in reachable)

    def gc(self, reachable: Set[str], *, dry_run: bool = False) -> tuple[str, ...]:
        """Delete blobs not in ``reachable``; shared content stays by construction."""

        removed: list[str] = []
        for sha in self.iter_shas():
            if sha in reachable:
                continue
            if not dry_run:
                self.delete(sha)
            removed.append(sha)
        if not dry_run:
            self._prune_empty_directories()
        return tuple(sorted(removed))

    def total_bytes(self) -> int:
        """Total retained blob bytes."""

        total = 0
        for sha in self.iter_shas():
            try:
                total += self._path(sha).stat().st_size
            except FileNotFoundError:  # pragma: no cover - concurrent deletion race
                continue
        return total

    def _path(self, sha256: str) -> Path:
        if not _SHA256_RE.match(sha256):
            raise ValueError("blob ids must be lowercase SHA-256 hex digests")
        return self._root / sha256[:2] / sha256

    def _ensure_root(self) -> None:
        if self._root.exists() and not self._root.is_dir():
            raise ValueError(f"blob root {self._root} exists and is not a directory")
        self._root.mkdir(parents=True, exist_ok=True)
        os.chmod(self._root, _DIR_MODE)

    def _fsync_dir(self, directory: Path) -> None:
        try:
            descriptor = os.open(directory, os.O_RDONLY)
        except OSError:  # pragma: no cover - platform dependent
            return
        try:
            os.fsync(descriptor)
        except OSError:  # pragma: no cover - platform dependent
            return
        finally:
            os.close(descriptor)

    def _prune_empty_directories(self) -> None:
        for directory in sorted(self._root.iterdir(), reverse=True):
            if not directory.is_dir():
                continue
            try:
                directory.rmdir()
            except OSError:
                continue


__all__ = ["BlobStore", "BlobWriteResult"]
