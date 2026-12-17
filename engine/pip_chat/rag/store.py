"""Local SQLite FTS5 + float32 embedding store for Pip RAG.

Persists collections, documents, scrubbed chunks, dense float32 embeddings, and
an FTS5 full-text index in ``~/Library/Application Support/Pip/rag.db`` (WAL
mode, ``0o600`` permissions, configurable path for tests).

Synchronization of ``chunks_fts`` is maintained automatically by SQLite
triggers on ``chunks`` (insert, delete, update) so document updates, stale
file removals, and collection cascade deletes never leave orphan FTS rows.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pip_chat.rag.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_FILE_BYTES,
    MAX_CHUNK_SIZE,
    MIN_CHUNK_SIZE,
    ChunkDraft,
    ChunkStrategy,
    RagError,
    RagNotFoundError,
    RagPathError,
    ScannedFile,
    chunk_text,
    scan_local_paths,
    validate_local_path,
)
from pip_chat.rag.embedder import (
    DEFAULT_EMBED_MODEL,
    Embedder,
    EmbedderError,
    deserialize_embedding,
    serialize_embedding,
)

SCHEMA_VERSION = 1
PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600

_SCHEMA = """
CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    root_paths TEXT NOT NULL DEFAULT '[]',
    chunk_strategy TEXT NOT NULL DEFAULT 'recursive_text',
    chunk_size INTEGER NOT NULL DEFAULT 1000,
    chunk_overlap INTEGER NOT NULL DEFAULT 150,
    embed_model TEXT NOT NULL DEFAULT 'nomic-embed-text',
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    mtime_ns INTEGER NOT NULL,
    byte_size INTEGER NOT NULL,
    indexed_at INTEGER NOT NULL,
    UNIQUE (collection_id, path)
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    heading_path TEXT NOT NULL DEFAULT '',
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    text TEXT NOT NULL,
    token_estimate INTEGER NOT NULL,
    embedding BLOB
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    heading_path,
    content='chunks',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text, heading_path)
    VALUES (new.rowid, new.text, new.heading_path);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text, heading_path)
    VALUES ('delete', old.rowid, old.text, old.heading_path);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text, heading_path)
    VALUES ('delete', old.rowid, old.text, old.heading_path);
    INSERT INTO chunks_fts(rowid, text, heading_path)
    VALUES (new.rowid, new.text, new.heading_path);
END;

CREATE INDEX IF NOT EXISTS documents_by_collection ON documents (collection_id, path);
CREATE INDEX IF NOT EXISTS chunks_by_collection ON chunks (collection_id);
CREATE INDEX IF NOT EXISTS chunks_by_doc ON chunks (doc_id, chunk_index);
"""


def default_rag_db_path() -> Path:
    """Default per-user RAG SQLite database path (never inside a checkout)."""

    override = os.environ.get("PIP_RAG_DB")
    if override and override.strip():
        return Path(override).expanduser()
    return Path.home() / "Library" / "Application Support" / "Pip" / "rag.db"


def _now_ms() -> int:
    return int(time.time() * 1_000)


# MARK: - Records


@dataclass(frozen=True)
class RagCollectionRecord:
    """Stored RAG collection configuration plus live document/chunk counts."""

    id: str
    name: str
    root_paths: list[str]
    chunk_strategy: ChunkStrategy
    chunk_size: int
    chunk_overlap: int
    embed_model: str
    created_at: int
    document_count: int = 0
    chunk_count: int = 0
    last_indexed_at: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "root_paths": list(self.root_paths),
            "chunk_strategy": self.chunk_strategy.value,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embed_model": self.embed_model,
            "created_at": self.created_at,
            "document_count": self.document_count,
            "chunk_count": self.chunk_count,
            "last_indexed_at": self.last_indexed_at,
        }


@dataclass(frozen=True)
class RagDocumentRecord:
    """One indexed local file tracked for incremental change detection."""

    id: str
    collection_id: str
    path: str
    sha256: str
    mtime_ns: int
    byte_size: int
    indexed_at: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "collection_id": self.collection_id,
            "path": self.path,
            "sha256": self.sha256,
            "mtime_ns": self.mtime_ns,
            "byte_size": self.byte_size,
            "indexed_at": self.indexed_at,
        }


@dataclass(frozen=True)
class RagChunkRecord:
    """One persisted chunk with provenance metadata and optional float32 embedding."""

    id: str
    doc_id: str
    collection_id: str
    source_path: str
    chunk_index: int
    heading_path: str
    line_start: int
    line_end: int
    text: str
    token_estimate: int
    embedding: NDArray[np.float32] | None = None


@dataclass(frozen=True)
class FtsMatch:
    """One SQLite FTS5 BM25 lexical hit."""

    chunk: RagChunkRecord
    bm25_rank: int
    bm25_score: float


@dataclass(frozen=True)
class IndexSummary:
    """Transparent accounting of one incremental indexing pass."""

    collection_id: str
    files_scanned: int
    files_indexed: int
    files_skipped: int
    files_removed: int
    chunks_created: int
    chunks_removed: int
    redactions_applied: int
    redactions_by_kind: dict[str, int] = field(default_factory=dict)
    embed_model: str = ""
    embedding_dim: int = 0
    lexical_only: bool = False
    duration_ms: float = 0.0
    skipped_reasons: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "collection_id": self.collection_id,
            "files_scanned": self.files_scanned,
            "files_indexed": self.files_indexed,
            "files_skipped": self.files_skipped,
            "files_removed": self.files_removed,
            "chunks_created": self.chunks_created,
            "chunks_removed": self.chunks_removed,
            "redactions_applied": self.redactions_applied,
            "redactions_by_kind": dict(self.redactions_by_kind),
            "embed_model": self.embed_model,
            "embedding_dim": self.embedding_dim,
            "lexical_only": self.lexical_only,
            "duration_ms": round(self.duration_ms, 3),
            "skipped_reasons": dict(self.skipped_reasons),
        }


@dataclass
class _PendingFileWork:
    scanned: ScannedFile
    canon_path: str
    sha256: str
    drafts: list[ChunkDraft]
    replacing_doc_id: str | None


# MARK: - Store


class RagStore:
    """Thread-safe local SQLite FTS5 + dense embedding store."""

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        clock: Callable[[], int] = _now_ms,
    ) -> None:
        self._path = Path(path).expanduser() if path is not None else default_rag_db_path()
        self._clock = clock
        self._lock = threading.RLock()
        self._closed = False
        self._prepare_directory()
        self._connection = sqlite3.connect(str(self._path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        with self._lock:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.execute("PRAGMA recursive_triggers=ON")
            self._connection.execute("PRAGMA synchronous=NORMAL")
            self._connection.executescript(_SCHEMA)
            self._connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            self._connection.commit()
        self._harden_permissions()

    # MARK: - Lifecycle

    @property
    def path(self) -> Path:
        return self._path

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._connection.close()

    def __enter__(self) -> RagStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _prepare_directory(self) -> None:
        parent = self._path.parent
        created = False
        try:
            if not parent.exists():
                parent.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
                created = True
            if created:
                os.chmod(parent, PRIVATE_DIR_MODE)
        except OSError as exc:
            raise RagError(f"could not create the RAG database directory: {exc}") from None

    def _harden_permissions(self) -> None:
        try:
            for candidate in (
                self._path,
                self._path.with_name(self._path.name + "-wal"),
                self._path.with_name(self._path.name + "-shm"),
            ):
                if candidate.exists():
                    os.chmod(candidate, PRIVATE_FILE_MODE)
        except OSError as exc:
            raise RagError(f"could not secure the RAG database: {exc}") from None

    def _ensure_open(self) -> None:
        if self._closed:
            raise RagError("the RAG store is closed")

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._ensure_open()
        with self._connection:
            yield self._connection

    # MARK: - Collections

    def create_collection(
        self,
        name: str,
        *,
        root_paths: Sequence[str | Path] = (),
        chunk_strategy: ChunkStrategy | str = ChunkStrategy.RECURSIVE_TEXT,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        embed_model: str = DEFAULT_EMBED_MODEL,
        validate_roots: bool = True,
    ) -> RagCollectionRecord:
        if not isinstance(name, str) or not name.strip():
            raise RagError("collection name must be a non-empty string")
        try:
            strategy = (
                chunk_strategy
                if isinstance(chunk_strategy, ChunkStrategy)
                else ChunkStrategy(chunk_strategy)
            )
        except ValueError:
            raise RagError(f"unsupported chunk_strategy: {chunk_strategy!r}") from None
        if (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int)
            or chunk_size < MIN_CHUNK_SIZE
            or chunk_size > MAX_CHUNK_SIZE
        ):
            raise RagError(
                f"chunk_size must be an integer between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE}"
            )
        if (
            isinstance(chunk_overlap, bool)
            or not isinstance(chunk_overlap, int)
            or chunk_overlap < 0
            or chunk_overlap >= chunk_size
        ):
            raise RagError(
                f"chunk_overlap must be an integer in [0, {chunk_size - 1}]"
            )
        if not isinstance(embed_model, str) or not embed_model.strip():
            raise RagError("embed_model must be a non-empty string")

        normalized_roots: list[str] = []
        seen_roots: set[str] = set()
        for raw_root in root_paths:
            raw_str = str(raw_root)
            if validate_roots:
                resolved = validate_local_path(raw_str)
                canon = str(resolved)
            else:
                if not raw_str.strip() or "\x00" in raw_str or ".." in Path(raw_str).parts:
                    raise RagPathError(f"invalid root path: {raw_str}")
                canon = str(Path(raw_str).expanduser())
            if canon not in seen_roots:
                seen_roots.add(canon)
                normalized_roots.append(canon)

        collection_id = f"col_{uuid.uuid4().hex[:12]}"
        now = self._clock()
        with self._lock, self._transaction():
            self._connection.execute(
                """
                INSERT INTO collections (
                    id, name, root_paths, chunk_strategy, chunk_size,
                    chunk_overlap, embed_model, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    collection_id,
                    name.strip(),
                    json.dumps(normalized_roots),
                    strategy.value,
                    chunk_size,
                    chunk_overlap,
                    embed_model.strip(),
                    now,
                ),
            )
        self._harden_permissions()
        return self.get_collection(collection_id)

    def get_collection(self, collection_id: str) -> RagCollectionRecord:
        with self._lock:
            self._ensure_open()
            row = self._connection.execute(
                "SELECT * FROM collections WHERE id = ?", (collection_id,)
            ).fetchone()
            if row is None:
                raise RagNotFoundError(f"RAG collection not found: {collection_id}")
            return self._collection_record(row)

    def list_collections(self) -> list[RagCollectionRecord]:
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute(
                "SELECT * FROM collections ORDER BY created_at DESC, id ASC"
            ).fetchall()
            return [self._collection_record(row) for row in rows]

    def delete_collection(self, collection_id: str) -> bool:
        with self._lock, self._transaction():
            cursor = self._connection.execute(
                "DELETE FROM collections WHERE id = ?", (collection_id,)
            )
            deleted = cursor.rowcount > 0
        self._harden_permissions()
        return deleted

    def list_documents(self, collection_id: str) -> list[RagDocumentRecord]:
        self.get_collection(collection_id)
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute(
                "SELECT * FROM documents WHERE collection_id = ? ORDER BY path ASC",
                (collection_id,),
            ).fetchall()
            return [self._document_record(row) for row in rows]

    # MARK: - Incremental indexing

    def index_collection(
        self,
        collection_id: str,
        *,
        embedder: Embedder | None,
        paths: Sequence[str | Path] | None = None,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        allow_lexical_only: bool = False,
        on_progress: Callable[[float, str], Any] | None = None,
    ) -> IndexSummary:
        """Incrementally index local files into ``collection_id``.

        * Skips unchanged files by ``(mtime_ns, sha256)``.
        * Deletes stale chunks/documents when files change or disappear.
        * Respects ``.gitignore`` and skips ``.env*``, binaries, oversized files,
          and symlink escapes outside scanned roots.
        * Scrubs every chunk through Pip's redaction layer before storage or
          embedding.
        * Fails honestly with :class:`EmbedderError` when dense embeddings are
          unavailable unless ``allow_lexical_only=True`` is explicitly passed.
        """

        started = time.perf_counter()
        if isinstance(max_file_bytes, bool) or max_file_bytes < 1:
            raise RagError("max_file_bytes must be a positive integer")

        collection = self.get_collection(collection_id)
        collection_roots = [Path(p) for p in collection.root_paths]

        using_override = paths is not None and len(paths) > 0
        raw_targets: Sequence[str | Path] = (
            paths if using_override and paths is not None else collection.root_paths
        )
        if not raw_targets:
            raise RagPathError(
                "collection has no root_paths configured and no paths were provided"
            )

        validated_roots: list[Path] = []
        allowed = collection_roots if (using_override and collection_roots) else None
        for target in raw_targets:
            validated_roots.append(validate_local_path(str(target), allowed_roots=allowed))

        if on_progress is not None:
            on_progress(0.05, "scanning local files")

        scan = scan_local_paths(validated_roots, max_file_bytes=max_file_bytes)
        skipped_reasons = dict(scan.skipped_reasons)

        existing_docs = {doc.path: doc for doc in self.list_documents(collection_id)}
        seen_paths: set[str] = set()
        pending: list[_PendingFileWork] = []
        touch_mtime_updates: list[tuple[int, str]] = []
        empty_remove_doc_ids: list[str] = []

        files_unchanged = 0
        redactions_applied = 0
        redactions_by_kind: dict[str, int] = {}

        if on_progress is not None:
            on_progress(0.2, f"checking {len(scan.files)} candidate files")

        for scanned in scan.files:
            canon = str(scanned.path)
            seen_paths.add(canon)
            try:
                raw_bytes = scanned.path.read_bytes()
            except OSError:
                skipped_reasons["unreadable"] = skipped_reasons.get("unreadable", 0) + 1
                continue

            digest = hashlib.sha256(raw_bytes).hexdigest()
            existing = existing_docs.get(canon)
            if existing is not None:
                if existing.mtime_ns == scanned.mtime_ns and existing.sha256 == digest:
                    files_unchanged += 1
                    skipped_reasons["unchanged"] = skipped_reasons.get("unchanged", 0) + 1
                    continue
                if existing.sha256 == digest:
                    files_unchanged += 1
                    skipped_reasons["unchanged"] = skipped_reasons.get("unchanged", 0) + 1
                    touch_mtime_updates.append((scanned.mtime_ns, existing.id))
                    continue

            decoded = raw_bytes.decode("utf-8", errors="replace")
            drafts = chunk_text(
                decoded,
                strategy=collection.chunk_strategy,
                chunk_size=collection.chunk_size,
                chunk_overlap=collection.chunk_overlap,
                file_path=canon,
            )
            if not drafts:
                skipped_reasons["empty"] = skipped_reasons.get("empty", 0) + 1
                if existing is not None:
                    empty_remove_doc_ids.append(existing.id)
                continue

            for draft in drafts:
                redactions_applied += draft.redaction_count
                for kind, count in draft.redactions_by_kind.items():
                    redactions_by_kind[kind] = redactions_by_kind.get(kind, 0) + count

            pending.append(
                _PendingFileWork(
                    scanned=scanned,
                    canon_path=canon,
                    sha256=digest,
                    drafts=drafts,
                    replacing_doc_id=existing.id if existing is not None else None,
                )
            )

        # Determine stale documents that disappeared from the scanned roots.
        stale_doc_ids: list[str] = list(empty_remove_doc_ids)
        for doc_path_str, doc in existing_docs.items():
            if doc_path_str in seen_paths:
                continue
            if not using_override or _path_within_any_root(Path(doc_path_str), validated_roots):
                stale_doc_ids.append(doc.id)

        # Embed all new/modified chunks BEFORE mutating SQLite so missing-model
        # errors leave the index untouched and consistent.
        all_chunk_texts = [draft.text for work in pending for draft in work.drafts]
        embeddings_matrix: NDArray[np.float32] | None = None
        lexical_only = False
        embedding_dim = 0
        resolved_embed_model = embedder.model_id if embedder is not None else collection.embed_model

        if all_chunk_texts:
            if on_progress is not None:
                on_progress(0.5, f"embedding {len(all_chunk_texts)} chunks")
            if embedder is None:
                if not allow_lexical_only:
                    raise EmbedderError(
                        "no embedder configured; supply an embedder or set allow_lexical_only=True"
                    )
                lexical_only = True
            else:
                try:
                    embeddings_matrix = embedder.embed(all_chunk_texts)
                    if embeddings_matrix.ndim == 2 and embeddings_matrix.shape[0] == len(
                        all_chunk_texts
                    ):
                        embedding_dim = int(embeddings_matrix.shape[1])
                except EmbedderError:
                    if not allow_lexical_only:
                        raise
                    lexical_only = True
                    embeddings_matrix = None

        if on_progress is not None:
            on_progress(0.85, "persisting chunks to SQLite FTS5")

        now = self._clock()
        chunks_created = 0
        chunks_removed = 0
        files_removed = 0

        with self._lock, self._transaction():
            for new_mtime, doc_id in touch_mtime_updates:
                self._connection.execute(
                    "UPDATE documents SET mtime_ns = ? WHERE id = ?",
                    (new_mtime, doc_id),
                )

            for stale_id in stale_doc_ids:
                row = self._connection.execute(
                    "SELECT COUNT(*) AS cnt FROM chunks WHERE doc_id = ?", (stale_id,)
                ).fetchone()
                if row is not None:
                    chunks_removed += int(row["cnt"])
                cur = self._connection.execute(
                    "DELETE FROM documents WHERE id = ?", (stale_id,)
                )
                if cur.rowcount > 0:
                    files_removed += 1

            embed_offset = 0
            for work in pending:
                if work.replacing_doc_id is not None:
                    row = self._connection.execute(
                        "SELECT COUNT(*) AS cnt FROM chunks WHERE doc_id = ?",
                        (work.replacing_doc_id,),
                    ).fetchone()
                    if row is not None:
                        chunks_removed += int(row["cnt"])
                    self._connection.execute(
                        "DELETE FROM documents WHERE id = ?", (work.replacing_doc_id,)
                    )

                doc_id = f"doc_{uuid.uuid4().hex[:12]}"
                self._connection.execute(
                    """
                    INSERT INTO documents (
                        id, collection_id, path, sha256, mtime_ns, byte_size, indexed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        collection_id,
                        work.canon_path,
                        work.sha256,
                        work.scanned.mtime_ns,
                        work.scanned.byte_size,
                        now,
                    ),
                )
                for draft in work.drafts:
                    blob: bytes | None = None
                    if embeddings_matrix is not None:
                        blob = serialize_embedding(embeddings_matrix[embed_offset])
                    embed_offset += 1
                    chunk_id = f"chk_{uuid.uuid4().hex[:12]}"
                    self._connection.execute(
                        """
                        INSERT INTO chunks (
                            id, doc_id, collection_id, chunk_index, heading_path,
                            line_start, line_end, text, token_estimate, embedding
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk_id,
                            doc_id,
                            collection_id,
                            draft.chunk_index,
                            draft.heading_path,
                            draft.line_start,
                            draft.line_end,
                            draft.text,
                            draft.token_estimate,
                            blob,
                        ),
                    )
                    chunks_created += 1

        self._harden_permissions()
        if on_progress is not None:
            on_progress(1.0, "indexing complete")

        non_gitignore_skips = sum(
            count for reason, count in skipped_reasons.items() if reason != "gitignore"
        )
        files_indexed = len(pending)
        files_scanned = files_indexed + non_gitignore_skips
        duration_ms = (time.perf_counter() - started) * 1_000.0

        return IndexSummary(
            collection_id=collection_id,
            files_scanned=files_scanned,
            files_indexed=files_indexed,
            files_skipped=non_gitignore_skips,
            files_removed=files_removed,
            chunks_created=chunks_created,
            chunks_removed=chunks_removed,
            redactions_applied=redactions_applied,
            redactions_by_kind=redactions_by_kind,
            embed_model=resolved_embed_model,
            embedding_dim=embedding_dim,
            lexical_only=lexical_only,
            duration_ms=duration_ms,
            skipped_reasons=skipped_reasons,
        )

    # MARK: - Query primitives for HybridRetriever

    def search_fts(
        self,
        collection_ids: Sequence[str],
        fts_query: str,
        *,
        limit: int = 100,
    ) -> list[FtsMatch]:
        """Run an FTS5 BM25 query across ``collection_ids``."""

        if not collection_ids or not fts_query.strip():
            return []
        placeholders = ", ".join("?" for _ in collection_ids)
        sql = f"""
            SELECT
                c.id,
                c.doc_id,
                c.collection_id,
                d.path AS source_path,
                c.chunk_index,
                c.heading_path,
                c.line_start,
                c.line_end,
                c.text,
                c.token_estimate,
                bm25(chunks_fts, 1.0, 1.5) AS raw_bm25
            FROM chunks_fts
            JOIN chunks AS c ON c.rowid = chunks_fts.rowid
            JOIN documents AS d ON d.id = c.doc_id
            WHERE chunks_fts MATCH ?
              AND c.collection_id IN ({placeholders})
            ORDER BY raw_bm25 ASC, c.id ASC
            LIMIT ?
        """
        params: list[Any] = [fts_query, *collection_ids, max(1, int(limit))]
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute(sql, params).fetchall()

        matches: list[FtsMatch] = []
        for rank, row in enumerate(rows, start=1):
            raw_bm25 = float(row["raw_bm25"])
            positive_score = max(0.0, -raw_bm25)
            matches.append(
                FtsMatch(
                    chunk=self._chunk_record(row, include_embedding=False),
                    bm25_rank=rank,
                    bm25_score=positive_score,
                )
            )
        return matches

    def load_collection_chunks(
        self,
        collection_ids: Sequence[str],
        *,
        only_with_embeddings: bool = False,
    ) -> list[RagChunkRecord]:
        """Load chunks (and optionally embeddings) for one or more collections."""

        if not collection_ids:
            return []
        placeholders = ", ".join("?" for _ in collection_ids)
        where_extra = " AND c.embedding IS NOT NULL" if only_with_embeddings else ""
        sql = f"""
            SELECT
                c.id,
                c.doc_id,
                c.collection_id,
                d.path AS source_path,
                c.chunk_index,
                c.heading_path,
                c.line_start,
                c.line_end,
                c.text,
                c.token_estimate,
                c.embedding
            FROM chunks AS c
            JOIN documents AS d ON d.id = c.doc_id
            WHERE c.collection_id IN ({placeholders}){where_extra}
            ORDER BY c.collection_id ASC, d.path ASC, c.chunk_index ASC
        """
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute(sql, list(collection_ids)).fetchall()
        return [self._chunk_record(row, include_embedding=True) for row in rows]

    # MARK: - Row mapping

    def _collection_record(self, row: sqlite3.Row) -> RagCollectionRecord:
        col_id = str(row["id"])
        stats = self._connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM documents WHERE collection_id = ?) AS docs,
                (SELECT COUNT(*) FROM chunks WHERE collection_id = ?) AS chunks,
                (SELECT MAX(indexed_at) FROM documents WHERE collection_id = ?) AS last_indexed
            """,
            (col_id, col_id, col_id),
        ).fetchone()
        try:
            roots = json.loads(str(row["root_paths"]))
        except json.JSONDecodeError:
            roots = []
        root_list = [str(item) for item in roots] if isinstance(roots, list) else []
        last_indexed = stats["last_indexed"] if stats is not None else None
        return RagCollectionRecord(
            id=col_id,
            name=str(row["name"]),
            root_paths=root_list,
            chunk_strategy=ChunkStrategy(str(row["chunk_strategy"])),
            chunk_size=int(row["chunk_size"]),
            chunk_overlap=int(row["chunk_overlap"]),
            embed_model=str(row["embed_model"]),
            created_at=int(row["created_at"]),
            document_count=int(stats["docs"]) if stats is not None else 0,
            chunk_count=int(stats["chunks"]) if stats is not None else 0,
            last_indexed_at=int(last_indexed) if last_indexed is not None else None,
        )

    def _document_record(self, row: sqlite3.Row) -> RagDocumentRecord:
        return RagDocumentRecord(
            id=str(row["id"]),
            collection_id=str(row["collection_id"]),
            path=str(row["path"]),
            sha256=str(row["sha256"]),
            mtime_ns=int(row["mtime_ns"]),
            byte_size=int(row["byte_size"]),
            indexed_at=int(row["indexed_at"]),
        )

    def _chunk_record(
        self, row: sqlite3.Row, *, include_embedding: bool
    ) -> RagChunkRecord:
        vec: NDArray[np.float32] | None = None
        if include_embedding:
            raw_blob = row["embedding"]
            if isinstance(raw_blob, (bytes, bytearray, memoryview)) and len(raw_blob) > 0:
                vec = deserialize_embedding(bytes(raw_blob))
        return RagChunkRecord(
            id=str(row["id"]),
            doc_id=str(row["doc_id"]),
            collection_id=str(row["collection_id"]),
            source_path=str(row["source_path"]),
            chunk_index=int(row["chunk_index"]),
            heading_path=str(row["heading_path"]),
            line_start=int(row["line_start"]),
            line_end=int(row["line_end"]),
            text=str(row["text"]),
            token_estimate=int(row["token_estimate"]),
            embedding=vec,
        )


def _path_within_any_root(candidate: Path, roots: Sequence[Path]) -> bool:
    return any(candidate == root or root in candidate.parents for root in roots)


__all__ = [
    "PRIVATE_DIR_MODE",
    "PRIVATE_FILE_MODE",
    "SCHEMA_VERSION",
    "FtsMatch",
    "IndexSummary",
    "RagChunkRecord",
    "RagCollectionRecord",
    "RagDocumentRecord",
    "RagStore",
    "default_rag_db_path",
]
