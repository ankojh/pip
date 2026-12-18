"""Private local SQLite conversation store.

One file under ``~/Library/Application Support/Pip/chat.db`` (override with
``--db`` / ``PIP_CHAT_DB``) holds threads, turns, tool calls and non-secret
settings. API keys are never written here: they live in the macOS Keychain and
are supplied per request.

Every write happens inside one lock-guarded connection in WAL mode with foreign
keys on, so a cascade delete really removes a thread's turns and tool calls and
a daemon thread can read while a stream is in flight.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from pip_chat.contracts import (
    ApprovalStatus,
    ProviderPreset,
    RagCitation,
    RagTurnMeta,
    ReasoningEffort,
    ReasoningProvenance,
    RuntimeConfig,
    ThreadDetail,
    ThreadRagConfig,
    ThreadRecord,
    ToolCallRecord,
    ToolPolicy,
    ToolRiskLevel,
    TurnRecord,
    TurnStatus,
)
from pip_chat.errors import StoreError

SCHEMA_VERSION = 2
PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600
DEFAULT_THREAD_TITLE = "New chat"

THREAD_UPDATE_FIELDS = (
    "title",
    "workspace_path",
    "model_id",
    "reasoning_effort",
    "system_prompt",
    "rag_config",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    workspace_path TEXT NOT NULL,
    model_id TEXT NOT NULL DEFAULT '',
    provider_preset TEXT NOT NULL DEFAULT 'local_ollama',
    system_prompt TEXT NOT NULL DEFAULT '',
    reasoning_effort TEXT NOT NULL DEFAULT 'off',
    rag_collection_id TEXT,
    rag_config_json TEXT NOT NULL DEFAULT '{}',
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    sequence INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    reasoning_text TEXT NOT NULL DEFAULT '',
    reasoning_provenance TEXT NOT NULL DEFAULT 'unavailable',
    thinking_tokens INTEGER,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cached_prompt_tokens INTEGER,
    context_excluded INTEGER NOT NULL DEFAULT 0,
    context_override TEXT,
    ttft_ms REAL,
    total_ms REAL,
    model_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'completed',
    config_snapshot_json TEXT NOT NULL DEFAULT '{}',
    rag_citations_json TEXT NOT NULL DEFAULT '[]',
    rag_meta_json TEXT NOT NULL DEFAULT '',
    created_at_ms INTEGER NOT NULL,
    UNIQUE (thread_id, sequence)
);

CREATE TABLE IF NOT EXISTS tool_calls (
    id TEXT NOT NULL,
    turn_id TEXT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    thread_id TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    call_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments_json TEXT NOT NULL DEFAULT '{}',
    risk_level TEXT NOT NULL DEFAULT 'read',
    approval_status TEXT NOT NULL DEFAULT 'auto',
    output_text TEXT NOT NULL DEFAULT '',
    is_error INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER,
    created_at_ms INTEGER NOT NULL,
    PRIMARY KEY (turn_id, id)
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS turns_by_thread ON turns (thread_id, sequence);
CREATE INDEX IF NOT EXISTS tool_calls_by_thread ON tool_calls (thread_id);
CREATE INDEX IF NOT EXISTS threads_by_updated ON threads (updated_at_ms DESC);
"""


def default_db_path() -> Path:
    """The documented per-user database location (never inside a checkout)."""

    return Path.home() / "Library" / "Application Support" / "Pip" / "chat.db"


def _now_ms() -> int:
    return int(time.time() * 1000)


def _escape_like(query: str) -> str:
    return query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _normalize_rag_config(config: ThreadRagConfig | None) -> ThreadRagConfig:
    if config is None:
        return ThreadRagConfig()
    col_id = (
        config.collection_id.strip()
        if isinstance(config.collection_id, str) and config.collection_id.strip()
        else None
    )
    if col_id != config.collection_id:
        return config.model_copy(update={"collection_id": col_id})
    return config


def derive_thread_title(prompt: str, max_length: int = 60) -> str:
    """Derive a concise single-line thread title from the first user prompt."""

    collapsed = " ".join(prompt.split()).strip()
    if not collapsed:
        return DEFAULT_THREAD_TITLE
    if len(collapsed) <= max_length:
        return collapsed
    cutoff = collapsed[: max_length - 1]
    if " " in cutoff:
        word_cut = cutoff.rsplit(" ", 1)[0].rstrip(" ,;:-")
        if len(word_cut) >= max_length // 3:
            cutoff = word_cut
    return f"{cutoff.rstrip()}…"


class ChatStore:
    """Threads, turns, tool calls and non-secret settings in one SQLite file."""

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        clock: Callable[[], int] = _now_ms,
    ) -> None:
        self._path = Path(path).expanduser() if path is not None else default_db_path()
        self._clock = clock
        self._lock = threading.RLock()
        self._closed = False
        self._prepare_directory()
        self._connection = sqlite3.connect(str(self._path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        with self._lock:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.execute("PRAGMA synchronous=NORMAL")
            self._connection.executescript(_SCHEMA)
            self._migrate_schema()
            self._connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            self._connection.commit()
        self._harden_permissions()

    def _migrate_schema(self) -> None:
        """Apply additive migrations cleanly to existing v1 SQLite databases."""

        thread_columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(threads)").fetchall()
        }
        if "rag_collection_id" not in thread_columns:
            self._connection.execute("ALTER TABLE threads ADD COLUMN rag_collection_id TEXT")
        if "rag_config_json" not in thread_columns:
            self._connection.execute(
                "ALTER TABLE threads ADD COLUMN rag_config_json TEXT NOT NULL DEFAULT '{}'"
            )

        turn_columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(turns)").fetchall()
        }
        if "rag_citations_json" not in turn_columns:
            self._connection.execute(
                "ALTER TABLE turns ADD COLUMN rag_citations_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "rag_meta_json" not in turn_columns:
            self._connection.execute(
                "ALTER TABLE turns ADD COLUMN rag_meta_json TEXT NOT NULL DEFAULT ''"
            )
        if "cached_prompt_tokens" not in turn_columns:
            self._connection.execute("ALTER TABLE turns ADD COLUMN cached_prompt_tokens INTEGER")
        if "context_excluded" not in turn_columns:
            self._connection.execute(
                "ALTER TABLE turns ADD COLUMN context_excluded INTEGER NOT NULL DEFAULT 0"
            )
        if "context_override" not in turn_columns:
            self._connection.execute("ALTER TABLE turns ADD COLUMN context_override TEXT")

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

    def __enter__(self) -> ChatStore:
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
            raise StoreError(f"could not create the chat database directory: {exc}") from None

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
            raise StoreError(f"could not secure the chat database: {exc}") from None

    def _ensure_open(self) -> None:
        if self._closed:
            raise StoreError("the chat store is closed")

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """One write transaction, refused up front once the store is closed."""

        self._ensure_open()
        with self._connection:
            yield self._connection

    def recover_stale_streaming_turns(self) -> int:
        """Mark any turns left in 'streaming' state after an unclean exit as cancelled."""

        with self._lock, self._transaction():
            self._ensure_open()
            cursor = self._connection.execute(
                "UPDATE turns SET status = ? WHERE status = ?",
                (TurnStatus.CANCELLED.value, TurnStatus.STREAMING.value),
            )
            return cursor.rowcount

    # MARK: - Threads

    def create_thread(
        self,
        title: str = "New chat",
        workspace_path: str | None = None,
        *,
        model_id: str = "",
        provider_preset: str = ProviderPreset.LOCAL_OLLAMA.value,
        system_prompt: str = "",
        reasoning_effort: str = ReasoningEffort.OFF.value,
        rag_config: ThreadRagConfig | None = None,
    ) -> ThreadRecord:
        workspace = str(Path(workspace_path or Path.home()).expanduser())
        now = self._clock()
        thread_id = uuid.uuid4().hex
        normalized_rag = _normalize_rag_config(rag_config)
        with self._lock, self._transaction():
            self._ensure_open()
            self._connection.execute(
                """
                INSERT INTO threads (
                    id, title, workspace_path, model_id, provider_preset,
                    system_prompt, reasoning_effort, rag_collection_id, rag_config_json,
                    created_at_ms, updated_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    title,
                    workspace,
                    model_id,
                    provider_preset,
                    system_prompt,
                    reasoning_effort,
                    normalized_rag.collection_id,
                    normalized_rag.model_dump_json(),
                    now,
                    now,
                ),
            )
        return self.get_thread(thread_id)

    def get_thread(self, thread_id: str) -> ThreadRecord:
        with self._lock:
            self._ensure_open()
            row = self._connection.execute(
                "SELECT * FROM threads WHERE id = ?", (thread_id,)
            ).fetchone()
            if row is None:
                raise StoreError(f"thread not found: {thread_id}")
            return self._thread_record(row)

    def list_threads(self, query: str | None = None) -> list[ThreadRecord]:
        with self._lock:
            self._ensure_open()
            if query:
                pattern = f"%{_escape_like(query)}%"
                rows = self._connection.execute(
                    """
                    SELECT DISTINCT threads.*
                    FROM threads
                    LEFT JOIN turns ON turns.thread_id = threads.id
                    WHERE threads.title LIKE ? ESCAPE '\\'
                       OR turns.content LIKE ? ESCAPE '\\'
                    ORDER BY threads.updated_at_ms DESC, threads.id ASC
                    """,
                    (pattern, pattern),
                ).fetchall()
            else:
                rows = self._connection.execute(
                    "SELECT * FROM threads ORDER BY updated_at_ms DESC, id ASC"
                ).fetchall()
            return [self._thread_record(row) for row in rows]

    def update_thread(self, thread_id: str, **fields: Any) -> ThreadRecord:
        unknown = set(fields) - set(THREAD_UPDATE_FIELDS)
        if unknown:
            raise StoreError(f"unsupported thread fields: {sorted(unknown)}")
        if not fields:
            return self.get_thread(thread_id)
        columns: list[str] = []
        values: list[Any] = []
        for name, value in fields.items():
            if name == "rag_config":
                if isinstance(value, ThreadRagConfig):
                    cfg = _normalize_rag_config(value)
                elif isinstance(value, dict):
                    cfg = _normalize_rag_config(ThreadRagConfig.model_validate(value))
                elif value is None:
                    cfg = ThreadRagConfig()
                else:
                    raise StoreError("rag_config must be a ThreadRagConfig or mapping")
                columns.append("rag_collection_id = ?")
                values.append(cfg.collection_id)
                columns.append("rag_config_json = ?")
                values.append(cfg.model_dump_json())
            else:
                columns.append(f"{name} = ?")
                values.append(value)
        assignments = ", ".join(columns)
        with self._lock, self._transaction():
            self._ensure_open()
            cursor = self._connection.execute(
                f"UPDATE threads SET {assignments}, updated_at_ms = ? WHERE id = ?",
                [*values, self._clock(), thread_id],
            )
            if cursor.rowcount == 0:
                raise StoreError(f"thread not found: {thread_id}")
        return self.get_thread(thread_id)

    def update_thread_rag(self, thread_id: str, config: ThreadRagConfig) -> ThreadRecord:
        """Persist per-thread RAG attachment and retrieval parameters."""

        return self.update_thread(thread_id, rag_config=config)

    def delete_thread(self, thread_id: str) -> bool:
        with self._lock, self._transaction():
            self._ensure_open()
            cursor = self._connection.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
            return cursor.rowcount > 0

    def touch_thread(self, thread_id: str) -> None:
        with self._lock, self._transaction():
            self._ensure_open()
            self._connection.execute(
                "UPDATE threads SET updated_at_ms = ? WHERE id = ?", (self._clock(), thread_id)
            )

    def get_thread_detail(self, thread_id: str) -> ThreadDetail:
        thread = self.get_thread(thread_id)
        with self._lock:
            self._ensure_open()
            turn_rows = self._connection.execute(
                "SELECT * FROM turns WHERE thread_id = ? ORDER BY sequence ASC", (thread_id,)
            ).fetchall()
            call_rows = self._connection.execute(
                "SELECT * FROM tool_calls WHERE thread_id = ? ORDER BY created_at_ms ASC, id ASC",
                (thread_id,),
            ).fetchall()
        calls: dict[str, list[ToolCallRecord]] = {}
        for row in call_rows:
            calls.setdefault(str(row["turn_id"]), []).append(self._tool_call_record(row))
        turns = [
            self._turn_record(row, calls.get(str(row["id"]), [])) for row in turn_rows
        ]
        return ThreadDetail(thread=thread, turns=turns)

    def fork_thread(
        self,
        thread_id: str,
        from_turn_id: str,
        *,
        title: str | None = None,
        include_target: bool = True,
    ) -> ThreadRecord:
        source = self.get_thread_detail(thread_id)
        target = next((turn for turn in source.turns if turn.id == from_turn_id), None)
        if target is None:
            raise StoreError(f"turn not found in thread {thread_id}: {from_turn_id}")
        fork = self.create_thread(
            title=title or f"{source.thread.title} (fork)",
            workspace_path=source.thread.workspace_path,
            model_id=source.thread.model_id,
            provider_preset=source.thread.provider_preset,
            system_prompt=source.thread.system_prompt,
            reasoning_effort=source.thread.reasoning_effort,
            rag_config=source.thread.rag_config,
        )
        with self._lock, self._transaction():
            self._ensure_open()
            last_sequence = target.sequence if include_target else target.sequence - 1
            for turn in source.turns:
                if turn.sequence > last_sequence:
                    break
                new_turn_id = f"{fork.id}-{turn.sequence:04d}"
                self._insert_turn_row(new_turn_id, fork.id, turn)
                for record in turn.tool_calls:
                    self._insert_tool_call_row(new_turn_id, fork.id, record, turn.created_at_ms)
            self._connection.execute(
                "UPDATE threads SET updated_at_ms = ? WHERE id = ?",
                (self._clock(), fork.id),
            )
        return self.get_thread(fork.id)

    # MARK: - Turns and tool calls

    def append_turn(
        self,
        thread_id: str,
        role: str,
        content: str = "",
        *,
        reasoning_text: str = "",
        reasoning_provenance: ReasoningProvenance = ReasoningProvenance.UNAVAILABLE,
        thinking_tokens: int | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        ttft_ms: float | None = None,
        total_ms: float | None = None,
        model_id: str = "",
        status: TurnStatus = TurnStatus.COMPLETED,
        config_snapshot: dict[str, Any] | None = None,
        tool_calls: Iterable[ToolCallRecord] = (),
        rag_citations: Sequence[RagCitation] = (),
        rag_meta: RagTurnMeta | None = None,
    ) -> TurnRecord:
        now = self._clock()
        citations_list = list(rag_citations)
        with self._lock, self._transaction():
            self._ensure_open()
            self.get_thread(thread_id)
            sequence = self._next_sequence(thread_id)
            turn_id = uuid.uuid4().hex
            turn = TurnRecord(
                id=turn_id,
                thread_id=thread_id,
                sequence=sequence,
                role=role,
                content=content,
                reasoning_text=reasoning_text,
                reasoning_provenance=reasoning_provenance.value,
                thinking_tokens=thinking_tokens,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                model_id=model_id,
                status=status.value,
                config_snapshot=config_snapshot or {},
                created_at_ms=now,
                rag_citations=citations_list,
                rag_meta=rag_meta,
            )
            self._insert_turn_row(turn_id, thread_id, turn)
            records = list(tool_calls)
            for record in records:
                self._insert_tool_call_row(turn_id, thread_id, record, now)
            self._connection.execute(
                "UPDATE threads SET updated_at_ms = ? WHERE id = ?", (now, thread_id)
            )
        return turn.model_copy(update={"tool_calls": records})

    def update_turn(
        self,
        turn_id: str,
        *,
        content: str | None = None,
        reasoning_text: str | None = None,
        reasoning_provenance: ReasoningProvenance | None = None,
        thinking_tokens: int | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cached_prompt_tokens: int | None = None,
        ttft_ms: float | None = None,
        total_ms: float | None = None,
        status: TurnStatus | None = None,
        config_snapshot: dict[str, Any] | None = None,
        tool_calls: Iterable[ToolCallRecord] | None = None,
        rag_citations: Sequence[RagCitation] | None = None,
        rag_meta: RagTurnMeta | None = None,
    ) -> TurnRecord:
        assignments: list[str] = []
        values: list[Any] = []
        simple: dict[str, Any] = {
            "content": content,
            "reasoning_text": reasoning_text,
            "thinking_tokens": thinking_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_prompt_tokens": cached_prompt_tokens,
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
        }
        for column, value in simple.items():
            if value is not None:
                assignments.append(f"{column} = ?")
                values.append(value)
        if reasoning_provenance is not None:
            assignments.append("reasoning_provenance = ?")
            values.append(reasoning_provenance.value)
        if status is not None:
            assignments.append("status = ?")
            values.append(status.value)
        if config_snapshot is not None:
            assignments.append("config_snapshot_json = ?")
            values.append(json.dumps(config_snapshot, sort_keys=True))
        if rag_citations is not None:
            assignments.append("rag_citations_json = ?")
            values.append(
                json.dumps(
                    [citation.model_dump(mode="json") for citation in rag_citations],
                    sort_keys=True,
                )
            )
        if rag_meta is not None:
            assignments.append("rag_meta_json = ?")
            values.append(rag_meta.model_dump_json())

        with self._lock, self._transaction():
            self._ensure_open()
            row = self._connection.execute(
                "SELECT * FROM turns WHERE id = ?", (turn_id,)
            ).fetchone()
            if row is None:
                raise StoreError(f"turn not found: {turn_id}")
            if assignments:
                self._connection.execute(
                    f"UPDATE turns SET {', '.join(assignments)} WHERE id = ?",
                    [*values, turn_id],
                )
            if tool_calls is not None:
                self._connection.execute("DELETE FROM tool_calls WHERE turn_id = ?", (turn_id,))
                for record in tool_calls:
                    self._insert_tool_call_row(
                        turn_id, str(row["thread_id"]), record, int(row["created_at_ms"])
                    )
            self._connection.execute(
                "UPDATE threads SET updated_at_ms = ? WHERE id = ?",
                (self._clock(), str(row["thread_id"])),
            )
        return self.get_turn(turn_id)

    def set_turn_context(
        self,
        thread_id: str,
        turn_id: str,
        *,
        excluded: bool | None = None,
        override_text: str | None = None,
        clear_override: bool = False,
        reset: bool = False,
    ) -> TurnRecord:
        """Change what the model receives for one turn; the transcript is untouched."""

        turn = self.get_turn(turn_id)
        if turn.thread_id != thread_id:
            raise StoreError(f"turn not found in thread {thread_id}: {turn_id}")
        assignments: list[str] = []
        values: list[Any] = []
        if reset:
            assignments += ["context_excluded = 0", "context_override = NULL"]
        if excluded is not None and not reset:
            assignments.append("context_excluded = ?")
            values.append(1 if excluded else 0)
        if clear_override:
            assignments.append("context_override = NULL")
        elif override_text is not None:
            # Saving the original text back is the same as having no edit.
            assignments.append("context_override = ?")
            values.append(None if override_text == turn.content else override_text)
        if assignments:
            with self._lock, self._transaction():
                self._ensure_open()
                self._connection.execute(
                    f"UPDATE turns SET {', '.join(assignments)} WHERE id = ?",
                    [*values, turn_id],
                )
                self._connection.execute(
                    "UPDATE threads SET updated_at_ms = ? WHERE id = ?",
                    (self._clock(), thread_id),
                )
        return self.get_turn(turn_id)

    def get_turn(self, turn_id: str) -> TurnRecord:
        with self._lock:
            self._ensure_open()
            row = self._connection.execute(
                "SELECT * FROM turns WHERE id = ?", (turn_id,)
            ).fetchone()
            if row is None:
                raise StoreError(f"turn not found: {turn_id}")
            call_rows = self._connection.execute(
                "SELECT * FROM tool_calls WHERE turn_id = ? ORDER BY created_at_ms ASC, id ASC",
                (turn_id,),
            ).fetchall()
        return self._turn_record(row, [self._tool_call_record(call) for call in call_rows])

    def append_tool_call(
        self,
        turn_id: str,
        thread_id: str,
        record: ToolCallRecord,
        *,
        created_at_ms: int | None = None,
    ) -> None:
        created = created_at_ms if created_at_ms is not None else self._clock()
        with self._lock, self._transaction():
            self._ensure_open()
            self._insert_tool_call_row(turn_id, thread_id, record, created)

    def _next_sequence(self, thread_id: str) -> int:
        row = self._connection.execute(
            "SELECT COALESCE(MAX(sequence), -1) + 1 AS next FROM turns WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        return int(row["next"])

    def _insert_turn_row(self, turn_id: str, thread_id: str, turn: TurnRecord) -> None:
        citations_json = json.dumps(
            [citation.model_dump(mode="json") for citation in turn.rag_citations],
            sort_keys=True,
        )
        rag_meta_json = turn.rag_meta.model_dump_json() if turn.rag_meta is not None else ""
        self._connection.execute(
            """
            INSERT INTO turns (
                id, thread_id, sequence, role, content, reasoning_text,
                reasoning_provenance, thinking_tokens, prompt_tokens, completion_tokens,
                cached_prompt_tokens, context_excluded, context_override, ttft_ms, total_ms,
                model_id, status, config_snapshot_json,
                rag_citations_json, rag_meta_json, created_at_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                turn_id,
                thread_id,
                turn.sequence,
                turn.role,
                turn.content,
                turn.reasoning_text,
                turn.reasoning_provenance,
                turn.thinking_tokens,
                turn.prompt_tokens,
                turn.completion_tokens,
                turn.cached_prompt_tokens,
                1 if turn.context_excluded else 0,
                turn.context_override,
                turn.ttft_ms,
                turn.total_ms,
                turn.model_id,
                turn.status,
                json.dumps(turn.config_snapshot, sort_keys=True),
                citations_json,
                rag_meta_json,
                turn.created_at_ms,
            ),
        )

    def _insert_tool_call_row(
        self, turn_id: str, thread_id: str, record: ToolCallRecord, created_at_ms: int
    ) -> None:
        self._connection.execute(
            """
            INSERT INTO tool_calls (
                id, turn_id, thread_id, call_id, tool_name, arguments_json,
                risk_level, approval_status, output_text, is_error, duration_ms, created_at_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.call_id,
                turn_id,
                thread_id,
                record.call_id,
                record.tool_name,
                json.dumps(record.arguments, sort_keys=True),
                record.risk_level.value,
                record.approval_status.value,
                record.output_text,
                1 if record.is_error else 0,
                record.duration_ms,
                created_at_ms,
            ),
        )

    # MARK: - Settings

    def load_settings(self) -> dict[str, str]:
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute("SELECT key, value FROM settings").fetchall()
        return {str(row["key"]): str(row["value"]) for row in rows}

    def save_settings(self, values: dict[str, str]) -> None:
        with self._lock, self._transaction():
            self._ensure_open()
            for key, value in values.items():
                self._connection.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )

    def load_runtime_config(self) -> RuntimeConfig:
        raw = self.load_settings()

        def _number(name: str, default: float) -> float:
            try:
                return float(raw[name])
            except (KeyError, ValueError):
                return default

        def _integer(name: str, default: int) -> int:
            try:
                return int(raw[name])
            except (KeyError, ValueError):
                return default

        def _preset() -> ProviderPreset:
            try:
                return ProviderPreset(
                    raw.get("provider_preset", ProviderPreset.LOCAL_OLLAMA.value)
                )
            except ValueError:
                return ProviderPreset.LOCAL_OLLAMA

        def _effort() -> ReasoningEffort:
            try:
                return ReasoningEffort(
                    raw.get("reasoning_effort", ReasoningEffort.OFF.value)
                )
            except ValueError:
                return ReasoningEffort.OFF

        policies: dict[str, ToolPolicy] = {}
        try:
            stored = json.loads(raw.get("tool_policies_json", "{}"))
        except json.JSONDecodeError:
            stored = {}
        if isinstance(stored, dict):
            for name, policy in stored.items():
                try:
                    policies[str(name)] = ToolPolicy(str(policy))
                except ValueError:
                    continue

        return RuntimeConfig(
            provider_preset=_preset(),
            base_url=raw.get("base_url", ""),
            allow_remote=raw.get("allow_remote") == "true",
            default_model=raw.get("default_model", ""),
            reasoning_effort=_effort(),
            temperature=_number("temperature", 0.7),
            top_p=_number("top_p", 1.0),
            max_tokens=_integer("max_tokens", 1_024),
            max_steps=_integer("max_steps", 8),
            system_prompt=raw.get("system_prompt", ""),
            tool_policies=policies,
        )

    def save_runtime_config(self, config: RuntimeConfig) -> None:
        self.save_settings(
            {
                "provider_preset": config.provider_preset.value,
                "base_url": config.base_url,
                "allow_remote": "true" if config.allow_remote else "false",
                "default_model": config.default_model,
                "reasoning_effort": config.reasoning_effort.value,
                "temperature": repr(config.temperature),
                "top_p": repr(config.top_p),
                "max_tokens": str(config.max_tokens),
                "max_steps": str(config.max_steps),
                "system_prompt": config.system_prompt,
                "tool_policies_json": json.dumps(
                    {name: policy.value for name, policy in sorted(config.tool_policies.items())},
                    sort_keys=True,
                ),
            }
        )

    # MARK: - Export

    def export_thread(self, thread_id: str, fmt: str = "json") -> str:
        detail = self.get_thread_detail(thread_id)
        if fmt == "json":
            return detail.model_dump_json(indent=2)
        if fmt == "markdown":
            return _thread_markdown(detail)
        raise StoreError(f"unsupported export format: {fmt}")

    # MARK: - Row mapping

    def _thread_record(self, row: sqlite3.Row) -> ThreadRecord:
        counts = self._connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM turns WHERE thread_id = ?) AS turns,
                (SELECT COUNT(*) FROM tool_calls WHERE thread_id = ?) AS calls
            """,
            (row["id"], row["id"]),
        ).fetchone()
        row_keys = set(row.keys())
        raw_col = row["rag_collection_id"] if "rag_collection_id" in row_keys else None
        col_id = str(raw_col).strip() if isinstance(raw_col, str) and raw_col.strip() else None
        raw_rag_json = row["rag_config_json"] if "rag_config_json" in row_keys else "{}"
        rag_config = _parse_thread_rag_config(str(raw_rag_json or "{}"), fallback_col_id=col_id)
        effective_col_id = rag_config.collection_id or col_id
        return ThreadRecord(
            id=str(row["id"]),
            title=str(row["title"]),
            workspace_path=str(row["workspace_path"]),
            model_id=str(row["model_id"]),
            provider_preset=str(row["provider_preset"]),
            system_prompt=str(row["system_prompt"]),
            reasoning_effort=str(row["reasoning_effort"]),
            created_at_ms=int(row["created_at_ms"]),
            updated_at_ms=int(row["updated_at_ms"]),
            turn_count=int(counts["turns"]),
            tool_call_count=int(counts["calls"]),
            rag_collection_id=effective_col_id,
            rag_config=rag_config,
        )

    def _turn_record(
        self, row: sqlite3.Row, tool_calls: list[ToolCallRecord]
    ) -> TurnRecord:
        try:
            snapshot = json.loads(str(row["config_snapshot_json"]))
        except json.JSONDecodeError:
            snapshot = {}
        row_keys = set(row.keys())
        raw_citations = (
            str(row["rag_citations_json"]) if "rag_citations_json" in row_keys else "[]"
        )
        raw_meta = str(row["rag_meta_json"]) if "rag_meta_json" in row_keys else ""
        return TurnRecord(
            id=str(row["id"]),
            thread_id=str(row["thread_id"]),
            sequence=int(row["sequence"]),
            role=str(row["role"]),
            content=str(row["content"]),
            reasoning_text=str(row["reasoning_text"]),
            reasoning_provenance=str(row["reasoning_provenance"]),
            thinking_tokens=_optional_int(row["thinking_tokens"]),
            prompt_tokens=_optional_int(row["prompt_tokens"]),
            completion_tokens=_optional_int(row["completion_tokens"]),
            cached_prompt_tokens=(
                _optional_int(row["cached_prompt_tokens"])
                if "cached_prompt_tokens" in row_keys
                else None
            ),
            ttft_ms=_optional_float(row["ttft_ms"]),
            total_ms=_optional_float(row["total_ms"]),
            model_id=str(row["model_id"]),
            status=str(row["status"]),
            context_excluded=(
                bool(row["context_excluded"]) if "context_excluded" in row_keys else False
            ),
            context_override=(
                str(row["context_override"])
                if "context_override" in row_keys and row["context_override"] is not None
                else None
            ),
            config_snapshot=snapshot if isinstance(snapshot, dict) else {},
            created_at_ms=int(row["created_at_ms"]),
            tool_calls=tool_calls,
            rag_citations=_parse_rag_citations(raw_citations),
            rag_meta=_parse_rag_meta(raw_meta),
        )

    def _tool_call_record(self, row: sqlite3.Row) -> ToolCallRecord:
        try:
            arguments = json.loads(str(row["arguments_json"]))
        except json.JSONDecodeError:
            arguments = {}
        return ToolCallRecord(
            call_id=str(row["call_id"]),
            tool_name=str(row["tool_name"]),
            arguments=arguments if isinstance(arguments, dict) else {},
            risk_level=ToolRiskLevel(str(row["risk_level"])),
            approval_status=ApprovalStatus(str(row["approval_status"])),
            output_text=str(row["output_text"]),
            is_error=bool(row["is_error"]),
            duration_ms=_optional_int(row["duration_ms"]),
        )


def _parse_thread_rag_config(
    raw_json: str, *, fallback_col_id: str | None = None
) -> ThreadRagConfig:
    try:
        parsed = json.loads(raw_json) if raw_json.strip() else {}
    except json.JSONDecodeError:
        parsed = {}
    if not isinstance(parsed, dict) or not parsed:
        return ThreadRagConfig(collection_id=fallback_col_id)
    try:
        cfg = _normalize_rag_config(ThreadRagConfig.model_validate(parsed))
    except ValidationError:
        return ThreadRagConfig(collection_id=fallback_col_id)
    if cfg.collection_id is None and fallback_col_id is not None:
        return cfg.model_copy(update={"collection_id": fallback_col_id})
    return cfg


def _parse_rag_citations(raw_json: str) -> list[RagCitation]:
    if not raw_json or not raw_json.strip():
        return []
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    citations: list[RagCitation] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        try:
            citations.append(RagCitation.model_validate(item))
        except ValidationError:
            continue
    return citations


def _parse_rag_meta(raw_json: str) -> RagTurnMeta | None:
    if not raw_json or not raw_json.strip():
        return None
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    try:
        return RagTurnMeta.model_validate(parsed)
    except ValidationError:
        return None


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _thread_markdown(detail: ThreadDetail) -> str:
    thread = detail.thread
    lines = [
        f"# {thread.title}",
        "",
        f"- thread: `{thread.id}`",
        f"- workspace: `{thread.workspace_path}`",
        f"- model: `{thread.model_id or 'default'}`",
        f"- created: {thread.created_at_ms}",
        f"- turns: {thread.turn_count}",
        "",
    ]
    for turn in detail.turns:
        lines.append(f"## {turn.sequence + 1}. {turn.role}")
        lines.append("")
        if turn.content:
            lines.extend([turn.content, ""])
        if turn.rag_citations:
            lines.append("### Sources")
            lines.append("")
            for citation in turn.rag_citations:
                if not citation.included_in_budget:
                    continue
                basename = Path(citation.source_path).name or citation.source_path
                lines.append(
                    f"- `{basename}:{citation.line_start}-{citation.line_end}` "
                    f"(score {citation.fused_score:.4f})"
                )
            lines.append("")
        if turn.reasoning_text:
            lines.extend(
                [
                    f"<details><summary>Reasoning ({turn.reasoning_provenance})</summary>",
                    "",
                    turn.reasoning_text,
                    "",
                    "</details>",
                    "",
                ]
            )
        for call in turn.tool_calls:
            lines.append(
                f"- `{call.tool_name}` ({call.risk_level.value}, {call.approval_status.value})"
            )
            if call.output_text:
                fenced = [f"  {line}" for line in call.output_text.splitlines()]
                lines.extend(["", "  ```", *fenced, "  ```"])
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
