"""SQLite-backed layered long-term memory store (M5·2).

The store is local-only and deliberately separate from the evidence store. It
opens its own database in WAL mode with foreign keys enabled and applies ordered
idempotent migrations on first use (or when a migration is interrupted).

Layering is enforced three ways:

1. One parent ``memory_items`` row per item; every layer table, index term,
   derived summary and provenance edge cascades from it.
2. Distinct typed tables/records for working state, facts/preferences, redacted
   episodes and parameterized procedures. Working state is never a retrieval
   candidate and is deleted at run end.
3. Write-scope checks on every long-term write. ``DISABLED`` refuses facts,
   episodes and procedures; only ephemeral working state remains writable.

No record stores raw frames, credentials, fixed coordinates or approval grants.
All narrative fields pass :mod:`pip_core.memory.sanitize` before an INSERT or
UPDATE, so a secret-bearing derivative cannot be preserved silently.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from pip_core.memory.errors import (
    DuplicateMemoryError,
    MemoryQuarantineError,
    MemoryStoreError,
    MemoryWriteRefused,
    ProcedureVersionConflict,
    UnknownMemoryError,
)
from pip_core.memory.models import (
    MEMORY_RECORD_VERSION,
    DeletionAffectedItem,
    FactPreference,
    MemoryItem,
    MemoryLayer,
    MemoryProfileConfig,
    MemoryRetrievalSignature,
    MemoryWriteScope,
    ParameterizedProcedure,
    ProcedurePrecondition,
    ProcedureSubgoal,
    ProcedureTransition,
    ProcedureValidation,
    QuarantineState,
    RecoveryBranch,
    RedactedEpisode,
    ValidationStatus,
    WorkingState,
    normalize_provenance,
)
from pip_core.memory.redaction import scrub_text
from pip_core.memory.sanitize import (
    sanitize_episode,
    sanitize_fact,
    sanitize_procedure,
    sanitize_working_state,
)

MEMORY_STORE_SCHEMA_VERSION = 1
"""Current local memory database schema version."""

_TERM_PATTERN = re.compile(r"[a-z0-9][a-z0-9'_-]{2,}")
_MAX_TERMS_PER_ITEM = 256
_MAX_SUMMARY_CHARS = 400


@dataclass(frozen=True)
class MemoryMigration:
    """One ordered, idempotent memory-database migration."""

    version: int
    name: str
    statements: tuple[str, ...]


MEMORY_MIGRATIONS: tuple[MemoryMigration, ...] = (
    MemoryMigration(
        version=1,
        name="layered_memory_store",
        statements=(
            """
            CREATE TABLE IF NOT EXISTS memory_items (
                memory_id TEXT PRIMARY KEY,
                layer TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS working_states (
                memory_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_working_states_run
            ON working_states(run_id)
            """,
            """
            CREATE TABLE IF NOT EXISTS facts_preferences (
                memory_id TEXT PRIMARY KEY
                    REFERENCES memory_items(memory_id) ON DELETE CASCADE,
                payload_json TEXT NOT NULL,
                provenance TEXT NOT NULL,
                scope TEXT NOT NULL,
                scope_id TEXT,
                text TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL,
                expires_at_ms INTEGER,
                manual_edit_protected INTEGER NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS redacted_episodes (
                memory_id TEXT PRIMARY KEY
                    REFERENCES memory_items(memory_id) ON DELETE CASCADE,
                payload_json TEXT NOT NULL,
                provenance TEXT NOT NULL,
                scope TEXT NOT NULL,
                scope_id TEXT,
                source_run_id TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL,
                expires_at_ms INTEGER
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_episodes_source_run
            ON redacted_episodes(source_run_id)
            """,
            """
            CREATE TABLE IF NOT EXISTS parameterized_procedures (
                memory_id TEXT PRIMARY KEY
                    REFERENCES memory_items(memory_id) ON DELETE CASCADE,
                payload_json TEXT NOT NULL,
                provenance TEXT NOT NULL,
                scope TEXT NOT NULL,
                scope_id TEXT,
                name TEXT NOT NULL,
                procedure_version INTEGER NOT NULL,
                quarantine_state TEXT NOT NULL,
                consecutive_mismatches INTEGER NOT NULL,
                manual_edit_protected INTEGER NOT NULL,
                validation_status TEXT NOT NULL,
                validation_sandbox_id TEXT,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL,
                expires_at_ms INTEGER
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_procedures_state
            ON parameterized_procedures(quarantine_state, procedure_version)
            """,
            """
            CREATE TABLE IF NOT EXISTS procedure_versions (
                memory_id TEXT NOT NULL
                    REFERENCES parameterized_procedures(memory_id) ON DELETE CASCADE,
                procedure_version INTEGER NOT NULL,
                quarantine_state TEXT NOT NULL,
                consecutive_mismatches INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                PRIMARY KEY (memory_id, procedure_version)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS precondition_events (
                event_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL
                    REFERENCES parameterized_procedures(memory_id) ON DELETE CASCADE,
                procedure_version INTEGER NOT NULL,
                satisfied INTEGER NOT NULL,
                precondition_id TEXT,
                observed_summary TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_precondition_events_item
            ON precondition_events(memory_id, procedure_version, created_at_ms)
            """,
            """
            CREATE TABLE IF NOT EXISTS memory_reviews (
                review_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL
                    REFERENCES parameterized_procedures(memory_id) ON DELETE CASCADE,
                action TEXT NOT NULL,
                reviewer TEXT NOT NULL,
                note TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_memory_reviews_item
            ON memory_reviews(memory_id, created_at_ms)
            """,
            """
            CREATE TABLE IF NOT EXISTS memory_terms (
                memory_id TEXT NOT NULL
                    REFERENCES memory_items(memory_id) ON DELETE CASCADE,
                layer TEXT NOT NULL,
                term TEXT NOT NULL,
                weight INTEGER NOT NULL,
                PRIMARY KEY (memory_id, term)
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_memory_terms_term
            ON memory_terms(term, memory_id)
            """,
            """
            CREATE TABLE IF NOT EXISTS memory_summaries (
                summary_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL
                    REFERENCES memory_items(memory_id) ON DELETE CASCADE,
                layer TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_memory_summaries_item
            ON memory_summaries(memory_id)
            """,
            """
            CREATE TABLE IF NOT EXISTS provenance_edges (
                memory_id TEXT NOT NULL
                    REFERENCES memory_items(memory_id) ON DELETE CASCADE,
                source_run_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                PRIMARY KEY (memory_id, source_run_id, relation)
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_provenance_source_run
            ON provenance_edges(source_run_id, memory_id)
            """,
        ),
    ),
)

_WRITE_ALLOWED: dict[MemoryWriteScope, frozenset[MemoryLayer]] = {
    MemoryWriteScope.DISABLED: frozenset(),
    MemoryWriteScope.FACTS_ONLY: frozenset({MemoryLayer.FACT_PREFERENCE}),
    MemoryWriteScope.VERIFIED_RUNS: frozenset(
        {
            MemoryLayer.FACT_PREFERENCE,
            MemoryLayer.REDACTED_EPISODE,
            MemoryLayer.PARAMETERIZED_PROCEDURE,
        }
    ),
    MemoryWriteScope.VERIFIED_RUNS_AND_DEMONSTRATIONS: frozenset(
        {
            MemoryLayer.FACT_PREFERENCE,
            MemoryLayer.REDACTED_EPISODE,
            MemoryLayer.PARAMETERIZED_PROCEDURE,
        }
    ),
}


def connect_memory(db_path: Path | str = ":memory:") -> sqlite3.Connection:
    """Open a memory-database connection with WAL and foreign keys enabled."""

    target = str(db_path)
    if target != ":memory:":
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(target, isolation_level=None, check_same_thread=False, timeout=5.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = FULL")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def initialize_memory(connection: sqlite3.Connection, *, now_ms: int = 0) -> int:
    """Apply every pending memory migration atomically and return the version."""

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at_ms INTEGER NOT NULL
        )
        """
    )
    applied = {
        int(row["version"])
        for row in connection.execute(
            "SELECT version FROM memory_schema_migrations"
        ).fetchall()
    }
    for migration in MEMORY_MIGRATIONS:
        if migration.version in applied:
            continue
        connection.execute("BEGIN IMMEDIATE")
        try:
            for statement in migration.statements:
                connection.execute(statement)
            connection.execute(
                "INSERT INTO memory_schema_migrations (version, name, applied_at_ms) "
                "VALUES (?, ?, ?)",
                (migration.version, migration.name, now_ms),
            )
            connection.execute(f"PRAGMA user_version = {migration.version}")
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
    return memory_schema_version(connection)


def memory_schema_version(connection: sqlite3.Connection) -> int:
    """Latest applied memory schema version (``0`` for a fresh database)."""

    row = connection.execute(
        "SELECT MAX(version) AS version FROM memory_schema_migrations"
    ).fetchone()
    return int(row["version"]) if row is not None and row["version"] is not None else 0


def tokenize_terms(text: str, *, limit: int = _MAX_TERMS_PER_ITEM) -> list[str]:
    """Deterministic keyword terms used by the inverted index."""

    terms: list[str] = []
    seen: set[str] = set()
    for match in _TERM_PATTERN.finditer(text.lower()):
        term = match.group(0)
        if term in seen:
            continue
        seen.add(term)
        terms.append(term)
        if len(terms) >= limit:
            break
    return terms


class MemoryStore:
    """Local layered memory store. Thread-safe for local concurrent callers."""

    def __init__(
        self,
        db_path: Path | str = ":memory:",
        *,
        profile: MemoryProfileConfig | None = None,
        clock: Callable[[], int] | None = None,
    ) -> None:
        self._path = str(db_path)
        self._profile = profile or MemoryProfileConfig()
        self._clock = clock or _wall_clock_ms
        self._lock = threading.RLock()
        self._connection = connect_memory(db_path)
        initialize_memory(self._connection, now_ms=self._clock())

    # -------------------------------------------------------------- lifecycle

    @property
    def profile(self) -> MemoryProfileConfig:
        """The versioned profile policy this store was opened with."""

        return self._profile

    @property
    def schema_version(self) -> int:
        """Current memory-database schema version."""

        return memory_schema_version(self._connection)

    def close(self) -> None:
        """Close the store, discarding all ephemeral working state first."""

        with self._lock:
            try:
                self.clear_working_states()
            finally:
                self._connection.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._connection
                self._connection.execute("COMMIT")
            except Exception:
                self._connection.execute("ROLLBACK")
                raise

    def _now(self) -> int:
        return self._clock()

    def _require_write(self, scope: MemoryWriteScope, layer: MemoryLayer) -> None:
        if layer not in _WRITE_ALLOWED[scope]:
            raise MemoryWriteRefused(scope.value, layer.value)

    # ------------------------------------------------------------------ writes

    def write_working_state(self, state: WorkingState) -> WorkingState:
        """Persist ephemeral in-run state (allowed even when memory is disabled)."""

        sanitized = sanitize_working_state(state)
        payload = sanitized.model_dump_json()
        with self._transaction() as connection:
            connection.execute(
                """
                INSERT INTO working_states
                    (memory_id, run_id, payload_json, created_at_ms, updated_at_ms)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    run_id = excluded.run_id,
                    payload_json = excluded.payload_json,
                    updated_at_ms = excluded.updated_at_ms
                """,
                (
                    sanitized.memory_id,
                    sanitized.run_id,
                    payload,
                    sanitized.created_at_ms,
                    sanitized.updated_at_ms,
                ),
            )
        return sanitized

    def write_fact(
        self, fact: FactPreference, *, write_scope: MemoryWriteScope
    ) -> FactPreference:
        """Sanitize and persist one fact/preference within the user's write scope."""

        self._require_write(write_scope, MemoryLayer.FACT_PREFERENCE)
        sanitized = sanitize_fact(fact)
        with self._transaction() as connection:
            self._insert_item(connection, sanitized)
            self._index_item(connection, sanitized)
        return sanitized

    def write_episode(
        self, episode: RedactedEpisode, *, write_scope: MemoryWriteScope
    ) -> RedactedEpisode:
        """Sanitize and persist one redacted episode derived from a verified run."""

        self._require_write(write_scope, MemoryLayer.REDACTED_EPISODE)
        sanitized = sanitize_episode(episode)
        with self._transaction() as connection:
            self._insert_item(connection, sanitized)
            self._index_item(connection, sanitized)
        return sanitized

    def write_procedure(
        self, procedure: ParameterizedProcedure, *, write_scope: MemoryWriteScope
    ) -> ParameterizedProcedure:
        """Sanitize and persist one parameterized procedure."""

        self._require_write(write_scope, MemoryLayer.PARAMETERIZED_PROCEDURE)
        sanitized, _report = sanitize_procedure(procedure)
        with self._transaction() as connection:
            self._insert_item(connection, sanitized)
            self._index_item(connection, sanitized)
            self._record_version(connection, sanitized)
        return sanitized

    def edit_fact(
        self, memory_id: str, *, text: str, now_ms: int | None = None
    ) -> FactPreference:
        """Apply a user edit, protecting it from future silent re-extraction."""

        now = self._now() if now_ms is None else now_ms
        existing = self.get(memory_id)
        if not isinstance(existing, FactPreference):
            raise UnknownMemoryError(f"no fact/preference {memory_id!r}")
        updated = FactPreference.model_validate(
            {
                **existing.model_dump(),
                "text": text,
                "manual_edit_protected": True,
                "updated_at_ms": max(now, existing.updated_at_ms),
            }
        )
        sanitized = sanitize_fact(updated)
        with self._transaction() as connection:
            self._replace_item(connection, sanitized)
            self._index_item(connection, sanitized)
        return sanitized

    def edit_procedure(
        self,
        memory_id: str,
        *,
        name: str,
        description: str,
        subgoals: Sequence[ProcedureSubgoal],
        preconditions: Sequence[ProcedurePrecondition],
        expected_transitions: Sequence[ProcedureTransition],
        recovery_branches: Sequence[RecoveryBranch],
        tags: Sequence[str] | None = None,
        expected_version: int | None = None,
        now_ms: int | None = None,
    ) -> ParameterizedProcedure:
        """Save a manual procedure edit as a new version.

        Manual edits are protected from re-extraction. The new content is
        deliberately moved to ``needs_review`` with unvalidated status: leaving
        quarantine requires the explicit ``revalidate_and_unquarantine`` call
        backed by a fresh sandbox validation.
        """

        now = self._now() if now_ms is None else now_ms
        existing = self.get(memory_id)
        if not isinstance(existing, ParameterizedProcedure):
            raise UnknownMemoryError(f"no parameterized procedure {memory_id!r}")
        if expected_version is not None and existing.procedure_version != expected_version:
            raise ProcedureVersionConflict(
                f"procedure {memory_id!r} is at version "
                f"{existing.procedure_version}, expected {expected_version}"
            )
        quarantine = (
            QuarantineState.QUARANTINED
            if existing.quarantine_state is QuarantineState.QUARANTINED
            else QuarantineState.NEEDS_REVIEW
        )
        updated = ParameterizedProcedure.model_validate(
            {
                **existing.model_dump(),
                "name": name,
                "description": description,
                "tags": list(existing.tags if tags is None else tags),
                "subgoals": [item.model_dump() for item in subgoals],
                "preconditions": [item.model_dump() for item in preconditions],
                "expected_transitions": [
                    item.model_dump() for item in expected_transitions
                ],
                "recovery_branches": [
                    item.model_dump() for item in recovery_branches
                ],
                "procedure_version": existing.procedure_version + 1,
                "manual_edit_protected": True,
                "quarantine_state": quarantine,
                "validation_status": ValidationStatus.UNVALIDATED,
                "validation_sandbox_id": None,
                "consecutive_mismatches": 0,
                "updated_at_ms": max(now, existing.updated_at_ms),
            }
        )
        sanitized, _report = sanitize_procedure(updated)
        with self._transaction() as connection:
            self._replace_item(connection, sanitized)
            self._index_item(connection, sanitized)
            self._record_version(connection, sanitized)
        return sanitized

    def apply_extracted_procedure(
        self,
        procedure: ParameterizedProcedure,
        *,
        expected_version: int,
        write_scope: MemoryWriteScope,
    ) -> ParameterizedProcedure:
        """Replace an unprotected procedure with a re-extracted revision.

        Manual-edit protection is enforced here, not just in the extractor: a
        caller cannot silently overwrite a user edit by constructing a new
        record with the same id.
        """

        self._require_write(write_scope, MemoryLayer.PARAMETERIZED_PROCEDURE)
        existing = self.get(procedure.memory_id)
        if not isinstance(existing, ParameterizedProcedure):
            raise UnknownMemoryError(f"no parameterized procedure {procedure.memory_id!r}")
        if existing.manual_edit_protected:
            raise ProcedureVersionConflict(
                f"procedure {procedure.memory_id!r} carries a protected manual edit"
            )
        if existing.procedure_version != expected_version:
            raise ProcedureVersionConflict(
                f"procedure {procedure.memory_id!r} is at version "
                f"{existing.procedure_version}, expected {expected_version}"
            )
        if procedure.procedure_version <= existing.procedure_version:
            raise ProcedureVersionConflict(
                "a re-extracted procedure must advance the procedure_version"
            )
        sanitized, _report = sanitize_procedure(procedure)
        with self._transaction() as connection:
            self._replace_item(connection, sanitized)
            self._index_item(connection, sanitized)
            self._record_version(connection, sanitized)
        return sanitized

    def quarantine_procedure(
        self,
        memory_id: str,
        *,
        reason: str,
        reviewer: str = "user",
        now_ms: int | None = None,
    ) -> ParameterizedProcedure:
        """Explicitly quarantine one procedure until a reviewed revalidation."""

        now = self._now() if now_ms is None else now_ms
        existing = self.get(memory_id)
        if not isinstance(existing, ParameterizedProcedure):
            raise UnknownMemoryError(f"no parameterized procedure {memory_id!r}")
        updated = ParameterizedProcedure.model_validate(
            {
                **existing.model_dump(),
                "quarantine_state": QuarantineState.QUARANTINED,
                "updated_at_ms": max(now, existing.updated_at_ms),
            }
        )
        with self._transaction() as connection:
            self._replace_item(connection, updated)
            self._insert_review(
                connection,
                memory_id=memory_id,
                action="quarantined",
                reviewer=reviewer,
                note=reason,
                now_ms=now,
            )
        return updated

    def revalidate_and_unquarantine(
        self,
        memory_id: str,
        *,
        validation: ProcedureValidation,
        reviewer: str,
        note: str,
        now_ms: int | None = None,
    ) -> ParameterizedProcedure:
        """Reset quarantine only after an explicit, validated user review."""

        if not validation.validated:
            raise MemoryQuarantineError(
                "cannot clear quarantine without a passing isolated validation"
            )
        now = self._now() if now_ms is None else now_ms
        existing = self.get(memory_id)
        if not isinstance(existing, ParameterizedProcedure):
            raise UnknownMemoryError(f"no parameterized procedure {memory_id!r}")
        updated = ParameterizedProcedure.model_validate(
            {
                **existing.model_dump(),
                "quarantine_state": QuarantineState.ACTIVE,
                "validation_status": ValidationStatus.SANDBOX_VALIDATED,
                "validation_sandbox_id": validation.sandbox_id,
                "consecutive_mismatches": 0,
                "updated_at_ms": max(now, existing.updated_at_ms),
            }
        )
        with self._transaction() as connection:
            self._replace_item(connection, updated)
            self._insert_review(
                connection,
                memory_id=memory_id,
                action="revalidated",
                reviewer=reviewer,
                note=note,
                now_ms=now,
            )
            connection.execute(
                """
                INSERT INTO precondition_events
                    (event_id, memory_id, procedure_version, satisfied,
                     precondition_id, observed_summary, created_at_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"event-{uuid.uuid4().hex[:16]}",
                    memory_id,
                    updated.procedure_version,
                    1,
                    None,
                    f"revalidated in {validation.sandbox_id}",
                    now,
                ),
            )
        return updated

    def record_precondition_check(
        self,
        memory_id: str,
        *,
        satisfied: bool,
        precondition_id: str | None = None,
        observed_summary: str = "",
        max_consecutive_mismatches: int | None = None,
        now_ms: int | None = None,
    ) -> tuple[QuarantineState, int]:
        """Record one live check and automatically quarantine on threshold.

        A successful check resets the *consecutive* mismatch count for an active
        procedure. It never clears a quarantine: only
        :meth:`revalidate_and_unquarantine` may return a procedure to active.
        """

        threshold = (
            self._profile.max_consecutive_mismatches
            if max_consecutive_mismatches is None
            else max_consecutive_mismatches
        )
        if threshold < 1:
            raise MemoryStoreError("quarantine threshold must be at least one")
        now = self._now() if now_ms is None else now_ms
        existing = self.get(memory_id)
        if not isinstance(existing, ParameterizedProcedure):
            raise UnknownMemoryError(f"no parameterized procedure {memory_id!r}")
        if satisfied:
            new_count = 0
            new_state = existing.quarantine_state
        else:
            new_count = existing.consecutive_mismatches + 1
            new_state = existing.quarantine_state
            if new_state is QuarantineState.ACTIVE and new_count >= threshold:
                new_state = QuarantineState.NEEDS_REVIEW
        updated = ParameterizedProcedure.model_validate(
            {
                **existing.model_dump(),
                "quarantine_state": new_state,
                "consecutive_mismatches": new_count,
                "updated_at_ms": max(now, existing.updated_at_ms),
            }
        )
        with self._transaction() as connection:
            self._replace_item(connection, updated)
            connection.execute(
                """
                INSERT INTO precondition_events
                    (event_id, memory_id, procedure_version, satisfied,
                     precondition_id, observed_summary, created_at_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"event-{uuid.uuid4().hex[:16]}",
                    memory_id,
                    existing.procedure_version,
                    1 if satisfied else 0,
                    precondition_id,
                    scrub_text(observed_summary)[0][:300],
                    now,
                ),
            )
        return new_state, new_count

    def end_run(self, run_id: str) -> int:
        """Delete every ephemeral working-state row for ``run_id``."""

        with self._transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM working_states WHERE run_id = ?", (run_id,)
            )
            return int(cursor.rowcount)

    def clear_working_states(self) -> int:
        """Delete all ephemeral working state (used at shutdown)."""

        with self._transaction() as connection:
            cursor = connection.execute("DELETE FROM working_states")
            return int(cursor.rowcount)

    # ------------------------------------------------------------------- reads

    def get(self, memory_id: str) -> MemoryItem | None:
        """One typed item by id, or ``None`` when it does not exist."""

        with self._lock:
            parent = self._connection.execute(
                "SELECT layer FROM memory_items WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            if parent is None:
                return None
            table = {
                MemoryLayer.FACT_PREFERENCE.value: "facts_preferences",
                MemoryLayer.REDACTED_EPISODE.value: "redacted_episodes",
                MemoryLayer.PARAMETERIZED_PROCEDURE.value: "parameterized_procedures",
            }[str(parent["layer"])]
            row = self._connection.execute(
                f"SELECT payload_json FROM {table} WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        if row is None:  # pragma: no cover - parent/child integrity failure
            raise MemoryStoreError(
                f"memory item {memory_id!r} has no layer payload; store is corrupt"
            )
        return _decode_item(str(row["payload_json"]))

    def list_facts(self) -> list[FactPreference]:
        return [
            item
            for item in self._list_layer("facts_preferences")
            if isinstance(item, FactPreference)
        ]

    def list_episodes(self) -> list[RedactedEpisode]:
        return [
            item
            for item in self._list_layer("redacted_episodes")
            if isinstance(item, RedactedEpisode)
        ]

    def list_procedures(self) -> list[ParameterizedProcedure]:
        return [
            item
            for item in self._list_layer("parameterized_procedures")
            if isinstance(item, ParameterizedProcedure)
        ]

    def list_all(self) -> list[MemoryItem]:
        """Every long-term memory item (working state is deliberately excluded)."""

        items: list[MemoryItem] = [
            *self.list_facts(),
            *self.list_episodes(),
            *self.list_procedures(),
        ]
        return sorted(items, key=lambda item: (item.created_at_ms, item.memory_id))

    def list_working_states(self, run_id: str | None = None) -> list[WorkingState]:
        sql = "SELECT payload_json FROM working_states"
        parameters: tuple[str, ...] = ()
        if run_id is not None:
            sql += " WHERE run_id = ?"
            parameters = (run_id,)
        sql += " ORDER BY created_at_ms, memory_id"
        with self._lock:
            rows = self._connection.execute(sql, parameters).fetchall()
        return [WorkingState.model_validate_json(str(row["payload_json"])) for row in rows]

    def find_by_source_run(self, source_run_id: str) -> list[MemoryItem]:
        """Every item whose provenance names ``source_run_id``."""

        with self._lock:
            rows = self._connection.execute(
                """
                SELECT memory_id FROM provenance_edges
                WHERE source_run_id = ? AND relation = 'derived_from'
                ORDER BY memory_id
                """,
                (source_run_id,),
            ).fetchall()
        items: list[MemoryItem] = []
        for row in rows:
            item = self.get(str(row["memory_id"]))
            if item is not None:
                items.append(item)
        return items

    def index_terms(self, memory_id: str) -> list[str]:
        """Sorted inverted-index terms for one item."""

        with self._lock:
            rows = self._connection.execute(
                "SELECT term FROM memory_terms WHERE memory_id = ? ORDER BY term",
                (memory_id,),
            ).fetchall()
        return [str(row["term"]) for row in rows]

    def summary_text(self, memory_id: str) -> str | None:
        """Derived index summary text for one item."""

        with self._lock:
            row = self._connection.execute(
                "SELECT text FROM memory_summaries WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
        return None if row is None else str(row["text"])

    def procedure_version_records(self, memory_id: str) -> list[dict[str, object]]:
        """Version history rows for one procedure."""

        with self._lock:
            rows = self._connection.execute(
                """
                SELECT procedure_version, quarantine_state, consecutive_mismatches,
                       content_hash, created_at_ms
                FROM procedure_versions WHERE memory_id = ?
                ORDER BY procedure_version
                """,
                (memory_id,),
            ).fetchall()
        return [
            {
                "procedure_version": int(row["procedure_version"]),
                "quarantine_state": str(row["quarantine_state"]),
                "consecutive_mismatches": int(row["consecutive_mismatches"]),
                "content_hash": str(row["content_hash"]),
                "created_at_ms": int(row["created_at_ms"]),
            }
            for row in rows
        ]

    def review_records(self, memory_id: str) -> list[dict[str, object]]:
        """Explicit review/revalidation audit rows for one procedure."""

        with self._lock:
            rows = self._connection.execute(
                """
                SELECT action, reviewer, note, created_at_ms
                FROM memory_reviews WHERE memory_id = ?
                ORDER BY created_at_ms, review_id
                """,
                (memory_id,),
            ).fetchall()
        return [
            {
                "action": str(row["action"]),
                "reviewer": str(row["reviewer"]),
                "note": str(row["note"]),
                "created_at_ms": int(row["created_at_ms"]),
            }
            for row in rows
        ]

    def retrieval_signature(self) -> MemoryRetrievalSignature:
        """Exact retrieval inputs (ids, terms, summaries, provenance, state)."""

        with self._lock:
            item_rows = self._connection.execute(
                "SELECT memory_id FROM memory_items ORDER BY memory_id"
            ).fetchall()
            term_rows = self._connection.execute(
                "SELECT memory_id, term FROM memory_terms ORDER BY memory_id, term"
            ).fetchall()
            summary_rows = self._connection.execute(
                "SELECT summary_id FROM memory_summaries ORDER BY summary_id"
            ).fetchall()
            edge_rows = self._connection.execute(
                """
                SELECT memory_id, source_run_id, relation FROM provenance_edges
                ORDER BY memory_id, source_run_id, relation
                """
            ).fetchall()
            state_rows = self._connection.execute(
                "SELECT memory_id FROM working_states ORDER BY memory_id"
            ).fetchall()
        return MemoryRetrievalSignature(
            item_ids=[str(row["memory_id"]) for row in item_rows],
            index_terms=[
                f"{row['memory_id']}:{row['term']}" for row in term_rows
            ],
            summary_ids=[str(row["summary_id"]) for row in summary_rows],
            provenance_edges=[
                f"{row['memory_id']}:{row['source_run_id']}:{row['relation']}"
                for row in edge_rows
            ],
            working_state_ids=[str(row["memory_id"]) for row in state_rows],
        )

    def count_items(self) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) AS count FROM memory_items"
            ).fetchone()
        return int(row["count"]) if row is not None else 0

    def count_index_terms(self) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) AS count FROM memory_terms"
            ).fetchone()
        return int(row["count"]) if row is not None else 0

    def count_summaries(self) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) AS count FROM memory_summaries"
            ).fetchone()
        return int(row["count"]) if row is not None else 0

    # ------------------------------------------------------------- deletion API

    def affected_items_for_source_run(self, source_run_id: str) -> list[MemoryItem]:
        return self.find_by_source_run(source_run_id)

    def index_term_count_for(self, memory_ids: Sequence[str]) -> int:
        if not memory_ids:
            return 0
        placeholders = ",".join("?" for _ in memory_ids)
        with self._lock:
            row = self._connection.execute(
                f"SELECT COUNT(*) AS count FROM memory_terms "
                f"WHERE memory_id IN ({placeholders})",
                tuple(memory_ids),
            ).fetchone()
        return int(row["count"]) if row is not None else 0

    def summary_count_for(self, memory_ids: Sequence[str]) -> int:
        if not memory_ids:
            return 0
        placeholders = ",".join("?" for _ in memory_ids)
        with self._lock:
            row = self._connection.execute(
                f"SELECT COUNT(*) AS count FROM memory_summaries "
                f"WHERE memory_id IN ({placeholders})",
                tuple(memory_ids),
            ).fetchone()
        return int(row["count"]) if row is not None else 0

    def working_state_count_for_run(self, run_id: str) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) AS count FROM working_states WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return int(row["count"]) if row is not None else 0

    def describe_affected(
        self, memory_ids: Sequence[str]
    ) -> list[DeletionAffectedItem]:
        described: list[DeletionAffectedItem] = []
        for memory_id in memory_ids:
            item = self.get(memory_id)
            if item is None:
                continue
            described.append(
                DeletionAffectedItem(
                    memory_id=item.memory_id,
                    layer=item.layer,
                    provenance=normalize_provenance(item.provenance),
                    manual_edit_protected=item.manual_edit_protected,
                    source_run_ids=list(item.source_run_ids),
                    quarantine_state=(
                        item.quarantine_state
                        if isinstance(item, ParameterizedProcedure)
                        else None
                    ),
                )
            )
        return described

    def delete_items(self, memory_ids: Sequence[str]) -> tuple[int, int, int]:
        """Delete items and cascade indexes/summaries/edges.

        Returns ``(deleted_items, deleted_index_terms, deleted_summaries)``. The
        caller (the deletion service) computes the honest impact first.
        """

        unique = sorted(set(memory_ids))
        if not unique:
            return 0, 0, 0
        with self._transaction() as connection:
            terms = 0
            summaries = 0
            for start in range(0, len(unique), 500):
                chunk = unique[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                terms += int(
                    connection.execute(
                        f"SELECT COUNT(*) AS count FROM memory_terms "
                        f"WHERE memory_id IN ({placeholders})",
                        tuple(chunk),
                    ).fetchone()["count"]
                )
                summaries += int(
                    connection.execute(
                        f"SELECT COUNT(*) AS count FROM memory_summaries "
                        f"WHERE memory_id IN ({placeholders})",
                        tuple(chunk),
                    ).fetchone()["count"]
                )
                connection.execute(
                    f"DELETE FROM memory_items WHERE memory_id IN ({placeholders})",
                    tuple(chunk),
                )
            return len(unique), terms, summaries

    # --------------------------------------------------------------- internals

    def _list_layer(self, table: str) -> list[MemoryItem]:
        with self._lock:
            rows = self._connection.execute(
                f"SELECT payload_json FROM {table} ORDER BY created_at_ms, memory_id"
            ).fetchall()
        return [_decode_item(str(row["payload_json"])) for row in rows]

    def _insert_item(self, connection: sqlite3.Connection, item: MemoryItem) -> None:
        try:
            connection.execute(
                """
                INSERT INTO memory_items
                    (memory_id, layer, created_at_ms, updated_at_ms)
                VALUES (?, ?, ?, ?)
                """,
                (
                    item.memory_id,
                    item.layer.value,
                    item.created_at_ms,
                    item.updated_at_ms,
                ),
            )
            payload = item.model_dump_json()
            if isinstance(item, FactPreference):
                connection.execute(
                    """
                    INSERT INTO facts_preferences
                        (memory_id, payload_json, provenance, scope, scope_id, text,
                         created_at_ms, updated_at_ms, expires_at_ms,
                         manual_edit_protected)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.memory_id,
                        payload,
                        item.provenance.value,
                        item.scope.value,
                        item.scope_id,
                        item.text,
                        item.created_at_ms,
                        item.updated_at_ms,
                        item.expires_at_ms,
                        int(item.manual_edit_protected),
                    ),
                )
            elif isinstance(item, RedactedEpisode):
                connection.execute(
                    """
                    INSERT INTO redacted_episodes
                        (memory_id, payload_json, provenance, scope, scope_id,
                         source_run_id, summary, created_at_ms, updated_at_ms,
                         expires_at_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.memory_id,
                        payload,
                        item.provenance.value,
                        item.scope.value,
                        item.scope_id,
                        item.source_run_ids[0],
                        item.summary,
                        item.created_at_ms,
                        item.updated_at_ms,
                        item.expires_at_ms,
                    ),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO parameterized_procedures
                        (memory_id, payload_json, provenance, scope, scope_id, name,
                         procedure_version, quarantine_state, consecutive_mismatches,
                         manual_edit_protected, validation_status,
                         validation_sandbox_id, created_at_ms, updated_at_ms,
                         expires_at_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.memory_id,
                        payload,
                        item.provenance.value,
                        item.scope.value,
                        item.scope_id,
                        item.name,
                        item.procedure_version,
                        item.quarantine_state.value,
                        item.consecutive_mismatches,
                        int(item.manual_edit_protected),
                        item.validation_status.value,
                        item.validation_sandbox_id,
                        item.created_at_ms,
                        item.updated_at_ms,
                        item.expires_at_ms,
                    ),
                )
            self._record_provenance(connection, item)
        except sqlite3.IntegrityError as exc:
            raise DuplicateMemoryError(
                f"memory id {item.memory_id!r} already exists"
            ) from exc

    def _replace_item(self, connection: sqlite3.Connection, item: MemoryItem) -> None:
        connection.execute(
            "UPDATE memory_items SET updated_at_ms = ? WHERE memory_id = ?",
            (item.updated_at_ms, item.memory_id),
        )
        payload = item.model_dump_json()
        if isinstance(item, FactPreference):
            connection.execute(
                """
                UPDATE facts_preferences SET
                    payload_json = ?, provenance = ?, scope = ?, scope_id = ?,
                    text = ?, updated_at_ms = ?, expires_at_ms = ?,
                    manual_edit_protected = ?
                WHERE memory_id = ?
                """,
                (
                    payload,
                    item.provenance.value,
                    item.scope.value,
                    item.scope_id,
                    item.text,
                    item.updated_at_ms,
                    item.expires_at_ms,
                    int(item.manual_edit_protected),
                    item.memory_id,
                ),
            )
        elif isinstance(item, RedactedEpisode):
            connection.execute(
                """
                UPDATE redacted_episodes SET
                    payload_json = ?, provenance = ?, scope = ?, scope_id = ?,
                    source_run_id = ?, summary = ?, updated_at_ms = ?,
                    expires_at_ms = ?
                WHERE memory_id = ?
                """,
                (
                    payload,
                    item.provenance.value,
                    item.scope.value,
                    item.scope_id,
                    item.source_run_ids[0],
                    item.summary,
                    item.updated_at_ms,
                    item.expires_at_ms,
                    item.memory_id,
                ),
            )
        else:
            connection.execute(
                """
                UPDATE parameterized_procedures SET
                    payload_json = ?, provenance = ?, scope = ?, scope_id = ?,
                    name = ?, procedure_version = ?, quarantine_state = ?,
                    consecutive_mismatches = ?, manual_edit_protected = ?,
                    validation_status = ?, validation_sandbox_id = ?,
                    updated_at_ms = ?, expires_at_ms = ?
                WHERE memory_id = ?
                """,
                (
                    payload,
                    item.provenance.value,
                    item.scope.value,
                    item.scope_id,
                    item.name,
                    item.procedure_version,
                    item.quarantine_state.value,
                    item.consecutive_mismatches,
                    int(item.manual_edit_protected),
                    item.validation_status.value,
                    item.validation_sandbox_id,
                    item.updated_at_ms,
                    item.expires_at_ms,
                    item.memory_id,
                ),
            )

    def _index_item(self, connection: sqlite3.Connection, item: MemoryItem) -> None:
        text = _indexable_text(item)
        counts = Counter(tokenize_terms(text))
        connection.execute("DELETE FROM memory_terms WHERE memory_id = ?", (item.memory_id,))
        for term, weight in sorted(counts.items()):
            connection.execute(
                "INSERT INTO memory_terms (memory_id, layer, term, weight) "
                "VALUES (?, ?, ?, ?)",
                (item.memory_id, item.layer.value, term, int(weight)),
            )
        summary_id = "sum-" + item.memory_id
        connection.execute(
            """
            INSERT INTO memory_summaries
                (summary_id, memory_id, layer, text, created_at_ms)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(summary_id) DO UPDATE SET text = excluded.text
            """,
            (
                summary_id,
                item.memory_id,
                item.layer.value,
                _summary_text(item),
                item.updated_at_ms,
            ),
        )

    def _record_provenance(
        self, connection: sqlite3.Connection, item: MemoryItem
    ) -> None:
        for run_id in item.source_run_ids:
            connection.execute(
                """
                INSERT OR IGNORE INTO provenance_edges
                    (memory_id, source_run_id, relation, created_at_ms)
                VALUES (?, ?, 'derived_from', ?)
                """,
                (item.memory_id, run_id, item.created_at_ms),
            )

    def _record_version(
        self, connection: sqlite3.Connection, procedure: ParameterizedProcedure
    ) -> None:
        connection.execute(
            """
            INSERT OR REPLACE INTO procedure_versions
                (memory_id, procedure_version, quarantine_state,
                 consecutive_mismatches, content_hash, created_at_ms)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                procedure.memory_id,
                procedure.procedure_version,
                procedure.quarantine_state.value,
                procedure.consecutive_mismatches,
                procedure.content_hash(),
                procedure.updated_at_ms,
            ),
        )

    def _insert_review(
        self,
        connection: sqlite3.Connection,
        *,
        memory_id: str,
        action: str,
        reviewer: str,
        note: str,
        now_ms: int,
    ) -> None:
        safe_note, _report = scrub_text(note)
        connection.execute(
            """
            INSERT INTO memory_reviews
                (review_id, memory_id, action, reviewer, note, created_at_ms)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                f"review-{uuid.uuid4().hex[:16]}",
                memory_id,
                action,
                reviewer,
                safe_note[:400],
                now_ms,
            ),
        )


def _decode_item(payload: str) -> MemoryItem:
    layer = MemoryLayer(str(_json_layer(payload)))
    if layer is MemoryLayer.FACT_PREFERENCE:
        return FactPreference.model_validate_json(payload)
    if layer is MemoryLayer.REDACTED_EPISODE:
        return RedactedEpisode.model_validate_json(payload)
    if layer is MemoryLayer.PARAMETERIZED_PROCEDURE:
        return ParameterizedProcedure.model_validate_json(payload)
    raise MemoryStoreError(f"working state cannot be decoded as a memory item: {layer}")


def _json_layer(payload: str) -> str:
    import json

    data = json.loads(payload)
    if not isinstance(data, dict) or not isinstance(data.get("layer"), str):
        raise MemoryStoreError("memory payload has no layer")
    return str(data["layer"])


def _indexable_text(item: MemoryItem) -> str:
    if isinstance(item, FactPreference):
        parts = [item.text, *item.tags]
    elif isinstance(item, RedactedEpisode):
        parts = [item.summary, *item.situation_tags, *item.tags]
    else:
        parts = [item.name, item.description, *item.tags]
        for subgoal in item.subgoals:
            parts.extend(
                [
                    subgoal.description,
                    subgoal.action.name_template,
                    subgoal.expected_transition.description,
                ]
            )
    return " ".join(part for part in parts if part)


def _summary_text(item: MemoryItem) -> str:
    if isinstance(item, FactPreference):
        text = item.text
    elif isinstance(item, RedactedEpisode):
        text = item.summary
    else:
        text = f"{item.name}: {item.description}"
    return text[:_MAX_SUMMARY_CHARS]


def _wall_clock_ms() -> int:
    return int(time.time() * 1000)


__all__ = [
    "MEMORY_MIGRATIONS",
    "MEMORY_RECORD_VERSION",
    "MEMORY_STORE_SCHEMA_VERSION",
    "MemoryMigration",
    "MemoryStore",
    "connect_memory",
    "initialize_memory",
    "memory_schema_version",
    "tokenize_terms",
]
