"""Content-addressed blob store: modes, atomic writes, dedupe, GC and cleanup."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from pip_core.store import BlobNotFoundError, BlobStore


def test_blob_store_is_private_content_addressed_and_deduplicated(
    tmp_path: Path,
) -> None:
    store = BlobStore(tmp_path / "blobs")
    assert stat.S_IMODE(store.root.stat().st_mode) == 0o700
    first = store.put_bytes(b"same payload")
    second = store.put_bytes(b"same payload")
    assert first.sha256 == second.sha256
    assert first.created is True
    assert second.created is False
    assert first.path == store.path_for(first.sha256)
    assert stat.S_IMODE(first.path.stat().st_mode) == 0o600
    assert store.get_bytes(first.sha256) == b"same payload"
    assert store.has(first.sha256) is True
    assert list(store.iter_shas()) == [first.sha256]


def test_blob_store_rejects_malformed_content_addresses(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    with pytest.raises(ValueError):
        store.path_for("../../escape")
    with pytest.raises(ValueError):
        store.get_bytes("not-a-digest")
    with pytest.raises(BlobNotFoundError):
        store.get_bytes("0" * 64)


def test_blob_truncation_reports_both_sizes(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    result = store.put_bytes(bytes(range(100)), max_bytes=10)
    assert result.truncated is True
    assert result.original_bytes == 100
    assert result.retained_bytes == 10
    assert result.size_bytes == 10
    assert store.get_bytes(result.sha256) == bytes(range(10))


def test_blob_gc_removes_only_unreachable_content(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    kept = store.put_bytes(b"kept")
    orphan = store.put_bytes(b"orphan")
    assert store.scan_orphans({kept.sha256}) == (orphan.sha256,)
    removed = store.gc({kept.sha256})
    assert removed == (orphan.sha256,)
    assert store.has(kept.sha256) is True
    assert store.has(orphan.sha256) is False
    assert store.delete(kept.sha256) is True
    assert store.delete(kept.sha256) is False


def test_interrupted_temp_writes_are_discoverable_and_removable(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    result = store.put_bytes(b"payload")
    temp = result.path.parent / ".tmp-interrupted"
    temp.write_bytes(b"partial")
    assert store.scan_temp_files() == (temp,)
    assert store.cleanup_temp_files() == 1
    assert store.scan_temp_files() == ()
    assert store.get_bytes(result.sha256) == b"payload"
