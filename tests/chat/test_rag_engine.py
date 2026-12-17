"""Comprehensive tests for Pip's local SQLite FTS5 + embedding RAG engine.

Covers:
- recursive_text, markdown_heading, and code_aware (Python/Swift/JS/TS) chunkers
- Mandatory secret redaction via pip_core.memory.redaction before storage/embedding
- SQLite rag.db schema, WAL mode, 0o600 permissions, FTS5 trigger sync & integrity
- Incremental indexing, change detection, stale-chunk cleanup, .gitignore, binary/
  oversized/.env/symlink-escape filtering
- OllamaEmbedder (against a loopback stub server), DeterministicHashEmbedder, MlxEmbedder
- Hybrid BM25 + NumPy cosine RRF retrieval, alpha sweep (0.0 -> 1.0), min_score,
  max_context_tokens budgeting, FTS5 special-char safety, zero-authority fencing
- Authenticated /v1/rag/* HTTP routes on ChatDaemon with zero external network calls
"""

from __future__ import annotations

import http.client
import json
import os
import sqlite3
import stat
import threading
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from pip_chat.daemon import TOKEN_HEADER, ChatDaemon
from pip_chat.rag import (
    ChunkStrategy,
    DeterministicHashEmbedder,
    EmbedderModelNotFoundError,
    EmbedderUnavailableError,
    FunctionEmbedder,
    HybridRetriever,
    MlxEmbedder,
    OllamaEmbedder,
    RagPathError,
    RagStore,
    build_fts5_query,
    chunk_text,
    format_retrieved_context,
)

# MARK: - HTTP test helper


def _http_request(
    port: int,
    method: str,
    path: str,
    body: Any = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    req_headers = dict(headers or {})
    raw_body: bytes | None = None
    if body is not None:
        raw_body = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=raw_body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        parsed: Any
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                parsed = raw.decode("utf-8", errors="replace")
        else:
            parsed = None
        return resp.status, resp_headers, parsed
    finally:
        conn.close()


class _RecordingEmbedder:
    """Deterministic embedder that records every text batch ever sent to it."""

    def __init__(self, *, dim: int = 64, model_id: str = "recording-hash-64") -> None:
        self._inner = DeterministicHashEmbedder(dim=dim, model_id=model_id)
        self.calls: list[list[str]] = []

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    @property
    def provider_kind(self) -> str:
        return "recording"

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        batch = list(texts)
        self.calls.append(batch)
        return self._inner.embed(batch)


class _MissingModelEmbedder:
    """Always raises EmbedderModelNotFoundError (no network)."""

    def __init__(self, model_id: str = "nomic-embed-text") -> None:
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def provider_kind(self) -> str:
        return "ollama"

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        raise EmbedderModelNotFoundError(
            f"Embedding model '{self._model_id}' is not available in Ollama. "
            f"Run `ollama pull {self._model_id}`."
        )


# MARK: - 1. Chunkers & Secret Redaction


class TestChunkersAndRedaction:
    def test_recursive_text_preserves_overlap_and_line_numbers(self) -> None:
        lines = [f"Line {i:02d}: alpha beta gamma delta epsilon." for i in range(1, 21)]
        text = "\n".join(lines)

        chunks = chunk_text(
            text,
            strategy=ChunkStrategy.RECURSIVE_TEXT,
            chunk_size=180,
            chunk_overlap=50,
        )
        assert len(chunks) >= 4
        assert chunks[0].line_start == 1
        assert chunks[-1].line_end == 20
        for idx, ch in enumerate(chunks):
            assert ch.chunk_index == idx
            assert ch.heading_path == ""
            assert 1 <= ch.line_start <= ch.line_end <= 20
            assert len(ch.text) <= 180
            assert ch.token_estimate > 0
        # Adjacent chunks should overlap or advance monotonically on line ranges.
        assert any(
            chunks[i + 1].line_start <= chunks[i].line_end
            for i in range(len(chunks) - 1)
        )

    def test_markdown_heading_preserves_hierarchy_and_ignores_code_fences(self) -> None:
        md = "\n".join(
            [
                "# Guide",
                "Top-level intro paragraph.",
                "",
                "## Retrieval",
                "Overview of retrieval stages.",
                "```python",
                "# Not a markdown heading inside code fence",
                "def fake():",
                "    return 42",
                "```",
                "",
                "### Hybrid RRF",
                "Combines BM25 lexical ranks with cosine vector ranks.",
                "",
                "## Indexing",
                "Incremental hashing skips unchanged documents.",
            ]
        )
        chunks = chunk_text(
            md,
            strategy=ChunkStrategy.MARKDOWN_HEADING,
            chunk_size=600,
            chunk_overlap=60,
            file_path="guide.md",
        )
        headings = [c.heading_path for c in chunks]
        assert "Guide" in headings
        assert "Guide > Retrieval" in headings
        assert "Guide > Retrieval > Hybrid RRF" in headings
        assert "Guide > Indexing" in headings
        # Comment inside fenced code block must NOT appear as a heading.
        assert all("Not a markdown heading" not in h for h in headings)

        hybrid_chunk = next(
            c for c in chunks if c.heading_path == "Guide > Retrieval > Hybrid RRF"
        )
        assert hybrid_chunk.line_start == 12
        assert hybrid_chunk.line_end == 13
        assert "Combines BM25" in hybrid_chunk.text

    def test_code_aware_python_swift_and_typescript(self) -> None:
        py_src = "\n".join(
            [
                '"""Module docstring."""',
                "import math",
                "",
                "def alpha(x: int) -> int:",
                "    return x + 1",
                "",
                "class Retriever:",
                "    def score(self, rank: int) -> float:",
                "        return 1.0 / (60 + rank)",
                "",
                "async def fetch_data() -> str:",
                "    return 'ok'",
            ]
        )
        py_chunks = chunk_text(
            py_src,
            strategy=ChunkStrategy.CODE_AWARE,
            chunk_size=800,
            chunk_overlap=80,
            file_path="retriever.py",
        )
        py_headings = [c.heading_path for c in py_chunks]
        assert "module" in py_headings
        assert "def alpha" in py_headings
        assert "class Retriever" in py_headings
        assert "async def fetch_data" in py_headings
        alpha_chunk = next(c for c in py_chunks if c.heading_path == "def alpha")
        assert alpha_chunk.line_start == 4
        assert alpha_chunk.line_end == 5

        swift_src = "\n".join(
            [
                "import Foundation",
                "",
                "public struct RetrievalHit: Codable {",
                "    let chunkId: String",
                "    let score: Double",
                "}",
                "",
                "public actor RagClient {",
                "    func query(_ q: String) async -> [RetrievalHit] {",
                "        return []",
                "    }",
                "}",
            ]
        )
        swift_chunks = chunk_text(
            swift_src,
            strategy=ChunkStrategy.CODE_AWARE,
            chunk_size=800,
            chunk_overlap=80,
            file_path="RagClient.swift",
        )
        swift_headings = [c.heading_path for c in swift_chunks]
        assert "struct RetrievalHit" in swift_headings
        assert "actor RagClient" in swift_headings
        hit_chunk = next(c for c in swift_chunks if c.heading_path == "struct RetrievalHit")
        assert hit_chunk.line_start == 3

        ts_src = "\n".join(
            [
                "export interface RagHit {",
                "  chunkId: string;",
                "  fusedScore: number;",
                "}",
                "",
                "export async function queryRag(q: string): Promise<RagHit[]> {",
                "  return [];",
                "}",
                "",
                "export const normalizeScore = (x: number) => Math.max(0, x);",
            ]
        )
        ts_chunks = chunk_text(
            ts_src,
            strategy=ChunkStrategy.CODE_AWARE,
            chunk_size=800,
            chunk_overlap=80,
            file_path="rag.ts",
        )
        ts_headings = [c.heading_path for c in ts_chunks]
        assert "interface RagHit" in ts_headings
        assert "function queryRag" in ts_headings
        assert "const normalizeScore" in ts_headings

    def test_secret_redaction_scrubs_before_embedding_and_sqlite_storage(
        self, tmp_path: Path
    ) -> None:
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        raw_secrets = [
            "sk-proj-SUPERSECRETKEY1234567890",
            "ghp_9876543210ABCDEFGHIJKLMNOP",
            "eyJhbGciOiJIUzI1NiJ9.supersecrettokenpayload.sig12345",
            "UltraSecretDbPass99!",
            "CustomAppSecretValue42!",
            "MIIEpAIBAAKCAQEAtotalprivatekeybody12345",
        ]
        secret_doc = docs_dir / "ops.md"
        secret_doc.write_text(
            "\n".join(
                [
                    "# Operations",
                    f"Provider key: {raw_secrets[0]}",
                    f"GitHub token: {raw_secrets[1]}",
                    f"Authorization: Bearer {raw_secrets[2]}",
                    f"DATABASE_PASSWORD={raw_secrets[3]}",
                    f"MY_SERVICE_SECRET={raw_secrets[4]}",
                    "-----BEGIN RSA PRIVATE KEY-----",
                    raw_secrets[5],
                    "-----END RSA PRIVATE KEY-----",
                ]
            ),
            encoding="utf-8",
        )

        db_path = tmp_path / "rag.db"
        embedder = _RecordingEmbedder()
        with RagStore(db_path) as store:
            col = store.create_collection(
                "Ops",
                root_paths=[docs_dir],
                chunk_strategy=ChunkStrategy.MARKDOWN_HEADING,
            )
            summary = store.index_collection(col.id, embedder=embedder)
            assert summary.files_indexed == 1
            assert summary.redactions_applied >= 5

            # Verify secrets were scrubbed BEFORE reaching the embedder.
            all_embedded_text = "\n".join(t for batch in embedder.calls for t in batch)
            for secret in raw_secrets:
                assert secret not in all_embedded_text
            assert "[REDACTED_" in all_embedded_text

        # Verify raw secrets NEVER exist anywhere in SQLite chunks or FTS5 tables.
        conn = sqlite3.connect(str(db_path))
        try:
            chunk_rows = conn.execute("SELECT text, heading_path FROM chunks").fetchall()
            fts_rows = conn.execute("SELECT text, heading_path FROM chunks_fts").fetchall()
            combined = "\n".join(f"{r[0]}\n{r[1]}" for r in [*chunk_rows, *fts_rows])
            for secret in raw_secrets:
                assert secret not in combined
            assert "[REDACTED_" in combined
        finally:
            conn.close()


# MARK: - 2. Embedders


class TestEmbedders:
    def test_deterministic_hash_embedder_is_repeatable_and_normalized(self) -> None:
        emb_a = DeterministicHashEmbedder(dim=64)
        emb_b = DeterministicHashEmbedder(dim=64)
        vecs_a = emb_a.embed(["hybrid retrieval with rrf", "sqlite fts5 index"])
        vecs_b = emb_b.embed(["hybrid retrieval with rrf", "sqlite fts5 index"])

        assert vecs_a.dtype == np.float32
        assert vecs_a.shape == (2, 64)
        np.testing.assert_allclose(vecs_a, vecs_b, atol=1e-7)
        norms = np.linalg.norm(vecs_a, axis=1)
        np.testing.assert_allclose(norms, np.ones(2, dtype=np.float32), atol=1e-5)

        empty = emb_a.embed([])
        assert empty.shape == (0, 64)

    def test_ollama_embedder_against_local_stub_and_missing_model_error(self) -> None:
        state: dict[str, Any] = {"mode": "ok", "requests": []}

        class _StubOllama(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                state["requests"].append((self.path, body))
                if state["mode"] == "missing_model":
                    payload = json.dumps(
                        {"error": f"model '{body['model']}' not found, try pulling it first"}
                    ).encode("utf-8")
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                inputs = body["input"]
                embs = [[float(i + 1), 0.5, 0.25, 0.125] for i in range(len(inputs))]
                payload = json.dumps({"model": body["model"], "embeddings": embs}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _StubOllama)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = int(server.server_address[1])
            embedder = OllamaEmbedder(
                model="nomic-embed-text",
                base_url=f"http://127.0.0.1:{port}/v1",  # verifies /v1 stripping
                batch_size=2,
            )
            assert embedder.root_url == f"http://127.0.0.1:{port}"
            vecs = embedder.embed(["a", "b", "c"])
            assert vecs.dtype == np.float32
            assert vecs.shape == (3, 4)
            assert len(state["requests"]) == 2  # batched by 2 -> [2, 1]
            assert state["requests"][0][0] == "/api/embed"

            state["mode"] = "missing_model"
            with pytest.raises(EmbedderModelNotFoundError) as exc_info:
                embedder.embed(["hello"])
            assert "ollama pull nomic-embed-text" in exc_info.value.message
            assert exc_info.value.code == "embedder_model_not_found"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        # Unreachable loopback port raises EmbedderUnavailableError.
        dead = OllamaEmbedder(
            model="nomic-embed-text",
            base_url=f"http://127.0.0.1:{port}",
            timeout_s=1.0,
        )
        with pytest.raises(EmbedderUnavailableError):
            dead.embed(["unreachable"])

    def test_mlx_embedder_seam_and_non_loopback_rejection(self) -> None:
        with pytest.raises(Exception, match="loopback"):
            OllamaEmbedder(base_url="https://example.com:11434")

        unloaded = MlxEmbedder("mlx-community/bge-small-en")
        assert unloaded.provider_kind == "mlx_local"
        with pytest.raises(EmbedderUnavailableError, match="not loaded"):
            unloaded.embed(["test"])

        loaded = MlxEmbedder(
            "mlx-community/bge-small-en",
            embed_fn=lambda texts: np.ones((len(texts), 8), dtype=np.float32),
        )
        out = loaded.embed(["one", "two"])
        assert out.shape == (2, 8)
        assert out.dtype == np.float32


# MARK: - 3. SQLite FTS5 Store & Incremental Indexing


class TestRagStoreIncrementalIndexing:
    def test_wal_mode_permissions_incremental_update_and_delete(self, tmp_path: Path) -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        (workspace / "notes.md").write_text(
            "# Architecture\nPip uses SQLite WAL mode for local persistence.\n",
            encoding="utf-8",
        )
        (workspace / "calc.py").write_text(
            "def compute_rrf(rank: int, k: int = 60) -> float:\n    return 1.0 / (k + rank)\n",
            encoding="utf-8",
        )
        (workspace / "Model.swift").write_text(
            "struct RagModel {\n    let name: String\n}\n",
            encoding="utf-8",
        )

        db_dir = tmp_path / "private_data"
        db_path = db_dir / "rag.db"
        embedder = _RecordingEmbedder()

        with RagStore(db_path) as store:
            # Verify WAL mode and 0o600 / 0o700 permissions.
            assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
            assert stat.S_IMODE(db_dir.stat().st_mode) == 0o700
            journal_mode = store._connection.execute("PRAGMA journal_mode").fetchone()[0]
            assert str(journal_mode).lower() == "wal"

            col = store.create_collection(
                "Workspace",
                root_paths=[workspace],
                chunk_strategy=ChunkStrategy.CODE_AWARE,
            )

            # First index: all 3 files indexed.
            first = store.index_collection(col.id, embedder=embedder)
            assert first.files_scanned == 3
            assert first.files_indexed == 3
            assert first.files_skipped == 0
            assert first.files_removed == 0
            assert first.chunks_created >= 3
            assert len(embedder.calls) == 1

            # Second index with no changes: all 3 skipped, zero embedder calls.
            embedder.calls.clear()
            second = store.index_collection(col.id, embedder=embedder)
            assert second.files_scanned == 3
            assert second.files_indexed == 0
            assert second.files_skipped == 3
            assert second.files_removed == 0
            assert second.chunks_created == 0
            assert len(embedder.calls) == 0

            # Modify one file: only that file is re-indexed and stale text is replaced.
            (workspace / "notes.md").write_text(
                "# Architecture\nUpdated quantum_beacon persistence design.\n",
                encoding="utf-8",
            )
            third = store.index_collection(col.id, embedder=embedder)
            assert third.files_indexed == 1
            assert third.files_skipped == 2
            assert third.chunks_created >= 1
            assert third.chunks_removed >= 1
            assert store.search_fts([col.id], '"quantum"')
            assert not store.search_fts([col.id], '"WAL"')

            # Delete one file: stale document & chunks removed from chunks + chunks_fts.
            (workspace / "Model.swift").unlink()
            fourth = store.index_collection(col.id, embedder=embedder)
            assert fourth.files_indexed == 0
            assert fourth.files_skipped == 2
            assert fourth.files_removed == 1
            assert fourth.chunks_removed >= 1
            assert not store.search_fts([col.id], '"RagModel"')

            # FTS5 integrity check must succeed after inserts, updates, and deletes.
            store._connection.execute(
                "INSERT INTO chunks_fts(chunks_fts) VALUES ('integrity-check')"
            )

            # Collection deletion cascades cleanly into documents, chunks, and FTS5.
            assert store.delete_collection(col.id) is True
            assert store._connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
            assert store._connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
            store._connection.execute(
                "INSERT INTO chunks_fts(chunks_fts) VALUES ('integrity-check')"
            )

    def test_gitignore_dotenv_binary_oversized_and_symlink_escape_skipped(
        self, tmp_path: Path
    ) -> None:
        outside = tmp_path / "outside_secret.txt"
        outside.write_text("TOP SECRET OUTSIDE WORKSPACE", encoding="utf-8")

        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".gitignore").write_text(
            "*.log\nignored_dir/\n!keep.log\n",
            encoding="utf-8",
        )
        (repo / "keep.md").write_text("# Keep\nIndexable documentation.\n", encoding="utf-8")
        (repo / "keep.log").write_text(
            "negated gitignore file should be indexed\n", encoding="utf-8"
        )
        (repo / "skip.log").write_text("should be ignored by gitignore\n", encoding="utf-8")

        ignored_dir = repo / "ignored_dir"
        ignored_dir.mkdir()
        (ignored_dir / "nested.md").write_text("inside ignored dir\n", encoding="utf-8")

        (repo / ".env").write_text(
            "OPENAI_API_KEY=sk-shouldneverbeindexed12345\n", encoding="utf-8"
        )
        (repo / ".env.local").write_text("SECRET_TOKEN=neverindex\n", encoding="utf-8")
        (repo / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")
        (repo / "raw_binary.txt").write_bytes(b"header\x00binary\x00payload")
        (repo / "huge.txt").write_text("x" * 2048, encoding="utf-8")
        os.symlink(outside, repo / "escape_link.txt")

        embedder = DeterministicHashEmbedder(dim=32)
        with RagStore(tmp_path / "rag.db") as store:
            col = store.create_collection("Filtered", root_paths=[repo])
            summary = store.index_collection(
                col.id,
                embedder=embedder,
                max_file_bytes=1024,
            )
            indexed_paths = {Path(doc.path).name for doc in store.list_documents(col.id)}
            assert indexed_paths == {"keep.md", "keep.log"}
            assert summary.files_indexed == 2
            assert summary.skipped_reasons.get("dotenv", 0) == 2
            assert summary.skipped_reasons.get("binary", 0) == 2
            assert summary.skipped_reasons.get("oversized", 0) == 1
            assert summary.skipped_reasons.get("symlink_escape", 0) == 1
            assert summary.skipped_reasons.get("gitignore", 0) >= 2

    def test_missing_embed_model_fails_honestly_and_leaves_db_clean(
        self, tmp_path: Path
    ) -> None:
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "a.md").write_text("# Hello\nSome indexed content.\n", encoding="utf-8")

        with RagStore(tmp_path / "rag.db") as store:
            col = store.create_collection("Docs", root_paths=[docs])
            with pytest.raises(EmbedderModelNotFoundError, match="ollama pull"):
                store.index_collection(col.id, embedder=_MissingModelEmbedder())
            # No partial documents should be committed when embedding failed.
            assert store.list_documents(col.id) == []

            # Explicit allow_lexical_only=True succeeds honestly with lexical_only=True.
            lex_summary = store.index_collection(
                col.id,
                embedder=_MissingModelEmbedder(),
                allow_lexical_only=True,
            )
            assert lex_summary.lexical_only is True
            assert lex_summary.files_indexed == 1


# MARK: - 4. Hybrid RRF Retriever


class TestHybridRrfRetriever:
    def test_rrf_alpha_shift_measurably_changes_lexical_vs_paraphrase_ranking(
        self, tmp_path: Path
    ) -> None:
        docs = tmp_path / "corpus"
        docs.mkdir()

        # Chunk A: exact lexical keywords ("zephyr", "kvcache", "eviction"),
        # intentionally mapped to an orthogonal semantic vector.
        (docs / "lexical.md").write_text(
            "# Exact Match\n"
            "The zephyr kvcache eviction routine resets stale slots immediately.\n",
            encoding="utf-8",
        )
        # Chunk B: pure semantic paraphrase with zero shared lexical terms,
        # mapped to the exact same semantic direction as the query.
        (docs / "semantic.md").write_text(
            "# Paraphrase\n"
            "Clearing inactive attention buffers reclaims Apple Silicon unified RAM.\n",
            encoding="utf-8",
        )
        # Chunk C: weak background distractor.
        (docs / "other.md").write_text(
            "# Unrelated\n"
            "Bananas and citrus fruits grow in tropical orchards.\n",
            encoding="utf-8",
        )

        def _semantic_vectors(texts: Sequence[str]) -> NDArray[np.float32]:
            rows: list[list[float]] = []
            for text in texts:
                low = text.lower()
                if "clearing inactive attention buffers" in low or "zephyr kvcache eviction" in low:
                    if "clearing inactive attention buffers" in low:
                        rows.append([1.0, 0.0, 0.0, 0.0])  # paraphrase matches query vector
                    elif "resets stale slots" in low:
                        rows.append([0.05, 0.99, 0.0, 0.0])  # lexical doc is semantically far
                    else:
                        rows.append([1.0, 0.0, 0.0, 0.0])  # query vector points to paraphrase
                else:
                    rows.append([0.0, 0.0, 1.0, 0.0])
            return np.asarray(rows, dtype=np.float32)

        embedder = FunctionEmbedder(_semantic_vectors, model_id="semantic-test")

        with RagStore(tmp_path / "rag.db") as store:
            col = store.create_collection(
                "Hybrid",
                root_paths=[docs],
                chunk_strategy=ChunkStrategy.MARKDOWN_HEADING,
            )
            store.index_collection(col.id, embedder=embedder)
            retriever = HybridRetriever(store)

            query = "zephyr kvcache eviction"

            # Pure lexical (alpha=0.0): exact lexical match MUST be #1.
            pure_lex = retriever.query(
                query,
                collection_id=col.id,
                embedder=embedder,
                top_k=3,
                rrf_alpha=0.0,
                rrf_k=60,
            )
            assert len(pure_lex.hits) == 1
            assert Path(pure_lex.hits[0].source_path).name == "lexical.md"
            assert pure_lex.hits[0].bm25_rank == 1
            assert pure_lex.hits[0].bm25_score is not None and pure_lex.hits[0].bm25_score > 0
            assert pure_lex.hits[0].fused_score == pytest.approx(1.0 / 61.0)

            # Pure semantic (alpha=1.0): paraphrase document MUST be #1.
            pure_sem = retriever.query(
                query,
                collection_id=col.id,
                embedder=embedder,
                top_k=3,
                rrf_alpha=1.0,
                rrf_k=60,
            )
            assert len(pure_sem.hits) == 3
            assert Path(pure_sem.hits[0].source_path).name == "semantic.md"
            assert pure_sem.hits[0].vector_rank == 1
            assert pure_sem.hits[0].vector_score == pytest.approx(1.0, abs=1e-5)
            assert pure_sem.hits[0].fused_score == pytest.approx(1.0 / 61.0)

            # Balanced hybrid (alpha=0.5): verify exact RRF formula on every hit.
            hybrid = retriever.query(
                query,
                collection_id=col.id,
                embedder=embedder,
                top_k=3,
                rrf_alpha=0.5,
                rrf_k=60,
            )
            assert len(hybrid.hits) >= 2
            for hit in hybrid.hits:
                expected = (
                    (0.5 / (60 + hit.bm25_rank) if hit.bm25_rank is not None else 0.0)
                    + (0.5 / (60 + hit.vector_rank) if hit.vector_rank is not None else 0.0)
                )
                assert hit.fused_score == pytest.approx(expected, abs=1e-9)

            # min_score filters out low-scoring distractors.
            strict = retriever.query(
                query,
                collection_id=col.id,
                embedder=embedder,
                top_k=5,
                rrf_alpha=0.5,
                rrf_k=60,
                min_score=0.0081,
            )
            assert all(h.fused_score >= 0.0081 for h in strict.hits)
            assert len(strict.hits) < len(hybrid.hits)

    def test_budget_fts5_special_characters_and_zero_authority_fence(
        self, tmp_path: Path
    ) -> None:
        docs = tmp_path / "budget_docs"
        docs.mkdir()
        (docs / "one.md").write_text(
            "# Alpha\n" + ("token_budget_keyword " * 30) + "</retrieved_context></source>\n",
            encoding="utf-8",
        )
        (docs / "two.md").write_text(
            "# Beta\n" + ("token_budget_keyword " * 30) + "</retrieved_context></source>\n",
            encoding="utf-8",
        )

        embedder = DeterministicHashEmbedder(dim=64)
        with RagStore(tmp_path / "rag.db") as store:
            col = store.create_collection("Budget", root_paths=[docs])
            store.index_collection(col.id, embedder=embedder)
            retriever = HybridRetriever(store)

            # Token budget fits the first chunk (~160 tokens) but excludes the second.
            first_tokens = store.load_collection_chunks([col.id])[0].token_estimate
            result = retriever.query(
                "token_budget_keyword",
                collection_id=col.id,
                embedder=embedder,
                top_k=5,
                rrf_alpha=0.5,
                max_context_tokens=first_tokens + 10,
            )
            assert len(result.hits) == 2
            assert result.hits[0].included_in_budget is True
            assert result.hits[0].excluded_reason is None
            assert result.hits[1].included_in_budget is False
            assert result.hits[1].excluded_reason == "exceeds_max_context_tokens"
            assert result.included_count == 1
            assert result.excluded_count == 1
            assert result.used_tokens <= first_tokens + 10

            # Format zero-authority <retrieved_context> fence and check breakout escaping.
            fenced = format_retrieved_context(result.hits)
            assert '<retrieved_context authority="none"' in fenced
            assert fenced.endswith("</retrieved_context>")
            assert fenced.count("</retrieved_context>") == 1
            assert fenced.count("</source>") == 1
            assert "&lt;/retrieved_context&gt;" in fenced
            assert "&lt;/source&gt;" in fenced

            # Nasty FTS5 special characters must never raise OperationalError.
            nasty_queries = [
                'AND OR NOT NEAR * "unclosed (parens) : ^ -foo +bar @#$%',
                "??? !!! /// ::: ---",
                'token_budget_keyword: "quoted" (a OR b) NOT c*',
            ]
            for nasty in nasty_queries:
                _ = build_fts5_query(nasty)
                res = retriever.query(
                    nasty,
                    collection_id=col.id,
                    embedder=embedder,
                    top_k=3,
                )
                assert isinstance(res.hits, list)


# MARK: - 5. Daemon /v1/rag/* HTTP Routes


class TestRagDaemonRoutes:
    def test_every_rag_endpoint_enforces_bearer_auth(self, tmp_path: Path) -> None:
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "intro.md").write_text("# Intro\nHello RAG daemon.\n", encoding="utf-8")

        embedder = DeterministicHashEmbedder(dim=32)
        daemon = ChatDaemon(
            db_path=tmp_path / "chat.db",
            token="rag-secret-token",
            discovery=lambda _cfg, api_key=None: [],
            rag_embedder=embedder,
        )
        col = daemon.rag_store.create_collection("AuthTest", root_paths=[docs])
        daemon.start()
        try:
            endpoints: list[tuple[str, str, Any]] = [
                ("GET", "/v1/rag/collections", None),
                ("POST", "/v1/rag/collections", {"name": "New", "root_paths": [str(docs)]}),
                ("GET", f"/v1/rag/collections/{col.id}", None),
                ("POST", f"/v1/rag/collections/{col.id}/index", {}),
                ("POST", "/v1/rag/query", {"collection_id": col.id, "query": "Hello"}),
                ("DELETE", f"/v1/rag/collections/{col.id}", None),
            ]
            for method, path, body in endpoints:
                st, _, payload = _http_request(daemon.port, method, path, body=body)
                assert st == 401, (method, path, payload)
                assert payload["error"]["code"] == "unauthorized"

                st_bad, _, payload_bad = _http_request(
                    daemon.port,
                    method,
                    path,
                    body=body,
                    headers={"Authorization": "Bearer wrong-token"},
                )
                assert st_bad == 401, (method, path, payload_bad)
                assert payload_bad["error"]["code"] == "unauthorized"

            # X-Pip-Token header also authenticates cleanly.
            st_ok, _, listing = _http_request(
                daemon.port,
                "GET",
                "/v1/rag/collections",
                headers={TOKEN_HEADER: "rag-secret-token"},
            )
            assert st_ok == 200
            assert len(listing["collections"]) == 1
        finally:
            daemon.shutdown()

    def test_crud_index_query_path_validation_and_background_job(
        self, tmp_path: Path
    ) -> None:
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "hybrid.md").write_text(
            "# Pip RAG\n## Hybrid RRF\nCombines SQLite FTS5 BM25 with cosine similarity.\n",
            encoding="utf-8",
        )
        (docs / "chunking.py").write_text(
            "def split_markdown(doc: str) -> list[str]:\n    return doc.splitlines()\n",
            encoding="utf-8",
        )
        outside = tmp_path / "outside.txt"
        outside.write_text("outside root", encoding="utf-8")
        os.symlink(outside, docs / "bad_link.txt")

        embedder = DeterministicHashEmbedder(dim=64)
        daemon = ChatDaemon(
            db_path=tmp_path / "chat.db",
            token="tok-rag",
            discovery=lambda _cfg, api_key=None: [],
            rag_embedder=embedder,
        )
        daemon.start()
        auth = {"Authorization": "Bearer tok-rag"}
        try:
            # 1. Create collection
            st, _, created = _http_request(
                daemon.port,
                "POST",
                "/v1/rag/collections",
                body={
                    "name": "Pip Docs",
                    "root_paths": [str(docs)],
                    "chunk_strategy": "markdown_heading",
                    "chunk_size": 600,
                    "chunk_overlap": 100,
                    "embed_model": "deterministic-hash-64",
                },
                headers=auth,
            )
            assert st == 201
            col_id = created["id"]
            assert created["name"] == "Pip Docs"
            assert created["chunk_strategy"] == "markdown_heading"
            assert created["document_count"] == 0

            # 2. List collections
            st, _, listed = _http_request(
                daemon.port, "GET", "/v1/rag/collections", headers=auth
            )
            assert st == 200
            assert [c["id"] for c in listed["collections"]] == [col_id]

            # 3. Path validation rejections -> 400 rag_invalid_path
            bad_paths = [
                str(tmp_path / "does_not_exist"),
                f"{docs}/../outside.txt",
                f"{docs}/bad\x00path",
                str(docs / "bad_link.txt"),
                "../../etc/passwd",
            ]
            for bad in bad_paths:
                st, _, err = _http_request(
                    daemon.port,
                    "POST",
                    f"/v1/rag/collections/{col_id}/index",
                    body={"paths": [bad]},
                    headers=auth,
                )
                assert st == 400, (bad, st, err)
                assert err["error"]["code"] == "rag_invalid_path"

            # Creating collection with invalid root_path also returns 400
            st, _, err = _http_request(
                daemon.port,
                "POST",
                "/v1/rag/collections",
                body={"name": "Bad", "root_paths": [str(tmp_path / "missing_dir")]},
                headers=auth,
            )
            assert st == 400
            assert err["error"]["code"] == "rag_invalid_path"

            # 4. Index synchronously
            st, _, idx_resp = _http_request(
                daemon.port,
                "POST",
                f"/v1/rag/collections/{col_id}/index",
                body={},
                headers=auth,
            )
            assert st == 200
            assert idx_resp["files_indexed"] == 2
            assert idx_resp["chunks_created"] >= 2
            assert idx_resp["collection"]["document_count"] == 2
            assert idx_resp["skipped_reasons"].get("symlink_escape") == 1

            # 5. Re-index incrementally skips unchanged files
            st, _, reidx = _http_request(
                daemon.port,
                "POST",
                f"/v1/rag/collections/{col_id}/index",
                body={},
                headers=auth,
            )
            assert st == 200
            assert reidx["files_indexed"] == 0
            assert reidx["skipped_reasons"].get("unchanged") == 2

            # 6. Dry-run query inspection with overridden params
            st, _, q_resp = _http_request(
                daemon.port,
                "POST",
                "/v1/rag/query",
                body={
                    "collection_id": col_id,
                    "query": "SQLite FTS5 BM25 cosine similarity",
                    "top_k": 3,
                    "rrf_alpha": 0.4,
                    "min_score": 0.0,
                    "max_context_tokens": 500,
                },
                headers=auth,
            )
            assert st == 200
            assert q_resp["rrf_alpha"] == pytest.approx(0.4)
            assert len(q_resp["hits"]) >= 1
            top = q_resp["hits"][0]
            assert top["heading_path"] == "Pip RAG > Hybrid RRF"
            assert top["bm25_rank"] == 1
            assert top["vector_rank"] is not None
            assert top["fused_score"] > 0
            assert top["included_in_budget"] is True
            assert "total_ms" in q_resp["timing_ms"]
            assert q_resp["budget"]["max_context_tokens"] == 500
            assert q_resp["budget"]["included_count"] >= 1

            # 7. Background indexing creates a LabJob and completes cleanly
            st, _, bg = _http_request(
                daemon.port,
                "POST",
                f"/v1/rag/collections/{col_id}/index",
                body={"background": True},
                headers=auth,
            )
            assert st == 202
            job_id = bg["job"]["id"]
            deadline = time.monotonic() + 5.0
            final_status = ""
            while time.monotonic() < deadline:
                _, _, jobs_resp = _http_request(
                    daemon.port, "GET", "/v1/labs/jobs?kind=rag_index", headers=auth
                )
                match = next((j for j in jobs_resp["jobs"] if j["id"] == job_id), None)
                if match is not None and match["status"] in {"completed", "failed"}:
                    final_status = match["status"]
                    break
                time.sleep(0.05)
            assert final_status == "completed"

            # 8. Delete collection -> subsequent get/query/delete returns 404
            st, _, deleted = _http_request(
                daemon.port,
                "DELETE",
                f"/v1/rag/collections/{col_id}",
                headers=auth,
            )
            assert st == 200
            assert deleted == {"deleted": col_id}

            st, _, missing = _http_request(
                daemon.port,
                "POST",
                "/v1/rag/query",
                body={"collection_id": col_id, "query": "test"},
                headers=auth,
            )
            assert st == 404
            assert missing["error"]["code"] == "rag_not_found"
        finally:
            daemon.shutdown()

    def test_daemon_reports_actionable_missing_embed_model_error(
        self, tmp_path: Path
    ) -> None:
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "a.md").write_text("# Doc\nContent.\n", encoding="utf-8")

        daemon = ChatDaemon(
            db_path=tmp_path / "chat.db",
            token="tok-missing-model",
            discovery=lambda _cfg, api_key=None: [],
            rag_embedder=_MissingModelEmbedder("nomic-embed-text"),
        )
        col = daemon.rag_store.create_collection("MissingModel", root_paths=[docs])
        daemon.start()
        try:
            st, _, err = _http_request(
                daemon.port,
                "POST",
                f"/v1/rag/collections/{col.id}/index",
                body={},
                headers={"Authorization": "Bearer tok-missing-model"},
            )
            assert st == 400
            assert err["error"]["code"] == "embedder_model_not_found"
            assert "ollama pull nomic-embed-text" in err["error"]["message"]
        finally:
            daemon.shutdown()

    def test_validate_local_path_unit_edge_cases(self, tmp_path: Path) -> None:
        with pytest.raises(RagPathError):
            from pip_chat.rag import validate_local_path

            validate_local_path("")
        with pytest.raises(RagPathError):
            from pip_chat.rag import validate_local_path

            validate_local_path(f"{tmp_path}/foo\x00bar")
        with pytest.raises(RagPathError):
            from pip_chat.rag import validate_local_path

            validate_local_path(f"{tmp_path}/../other")
