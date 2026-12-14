"""SQLite metadata schema for the evidence store.

The database is a local index only: large payloads live in the content-addressed
blob store. ``events`` is strictly append-only per run. A trigger rejects every
``UPDATE`` and rejects ``DELETE`` unless the same transaction first authorises a
whole-run purge in ``purge_authorizations`` (so ``delete_run`` still removes the
run while a stray event delete fails).

Ordering uses the per-run ``(run_id, seq)`` key, never a process wall clock:
two runs may interleave and one process clock may jump backwards without
affecting either run's trace.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

STORE_SCHEMA_VERSION = 3
"""Current local database schema version (independent of the wire schema)."""


@dataclass(frozen=True)
class Migration:
    """One ordered, idempotent database migration."""

    version: int
    name: str
    statements: tuple[str, ...]


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        name="core_evidence_schema",
        statements=(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                goal_id TEXT,
                goal_summary TEXT,
                mode TEXT NOT NULL,
                profile_snapshot_id TEXT,
                model_id TEXT,
                provider TEXT,
                model_revision TEXT,
                app_build TEXT,
                permission_scope_json TEXT NOT NULL DEFAULT '[]',
                recording_depth TEXT NOT NULL,
                parent_run_id TEXT,
                parent_step_id TEXT,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL,
                terminal_status TEXT NOT NULL,
                terminal_reason TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS steps (
                run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                step_id TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                generation INTEGER NOT NULL,
                state TEXT NOT NULL,
                observation_id TEXT,
                proposal_id TEXT,
                intent_id TEXT,
                dispatch_id TEXT,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL,
                summary_json TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (run_id, step_id),
                UNIQUE (run_id, step_index)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS events (
                run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                seq INTEGER NOT NULL,
                event_id TEXT NOT NULL UNIQUE,
                step_id TEXT,
                generation INTEGER NOT NULL,
                timestamp_monotonic_ms INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (run_id, seq)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS purge_authorizations (
                run_id TEXT PRIMARY KEY
            )
            """,
            """
            CREATE TRIGGER IF NOT EXISTS events_no_update
            BEFORE UPDATE ON events
            BEGIN
                SELECT RAISE(ABORT, 'events are append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS events_no_delete
            BEFORE DELETE ON events
            WHEN NOT EXISTS (
                SELECT 1 FROM purge_authorizations WHERE run_id = OLD.run_id
            )
            BEGIN
                SELECT RAISE(ABORT, 'events are append-only; delete the whole run');
            END
            """,
            """
            CREATE TABLE IF NOT EXISTS dispatch_intents (
                intent_id TEXT PRIMARY KEY,
                dispatch_id TEXT NOT NULL UNIQUE,
                run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                step_id TEXT NOT NULL,
                generation INTEGER NOT NULL,
                proposal_id TEXT NOT NULL,
                action_type TEXT,
                observation_id TEXT NOT NULL,
                observation_hash TEXT NOT NULL,
                target_hash TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                approval_grant_id TEXT,
                intent_json TEXT NOT NULL,
                intent_full INTEGER NOT NULL,
                summary_json TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                UNIQUE (run_id, step_id, generation),
                FOREIGN KEY (run_id, step_id) REFERENCES steps(run_id, step_id)
                    ON DELETE CASCADE
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS outcomes (
                outcome_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                step_id TEXT NOT NULL,
                dispatch_id TEXT,
                intent_id TEXT,
                verdict TEXT NOT NULL,
                unresolved INTEGER NOT NULL,
                outcome_json TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                FOREIGN KEY (run_id, step_id) REFERENCES steps(run_id, step_id)
                    ON DELETE CASCADE,
                FOREIGN KEY (intent_id) REFERENCES dispatch_intents(intent_id)
                    ON DELETE SET NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS config_snapshots (
                snapshot_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                created_at_ms INTEGER NOT NULL,
                catalog_version TEXT NOT NULL,
                profile_id TEXT,
                snapshot_json TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS artifacts (
                artifact_id TEXT PRIMARY KEY,
                step_id TEXT,
                sha256 TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                original_bytes INTEGER NOT NULL,
                retained_bytes INTEGER NOT NULL,
                truncated INTEGER NOT NULL,
                media_type TEXT NOT NULL,
                sensitivity TEXT NOT NULL,
                state TEXT NOT NULL,
                has_content INTEGER NOT NULL,
                created_at_ms INTEGER NOT NULL,
                derived_from_artifact_id TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS artifact_owners (
                artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id)
                    ON DELETE CASCADE,
                owner_type TEXT NOT NULL,
                owner_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                source_run_id TEXT,
                derived_from_artifact_id TEXT,
                created_at_ms INTEGER NOT NULL,
                PRIMARY KEY (artifact_id, owner_type, owner_id, relation)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
                status TEXT NOT NULL,
                manifest_json TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL
            )
            """,
        ),
    ),
    Migration(
        version=2,
        name="replay_query_indexes",
        statements=(
            """
            CREATE INDEX IF NOT EXISTS idx_events_step
            ON events(run_id, step_id, seq)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_artifacts_sha_state
            ON artifacts(sha256, state)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_artifact_owners_source
            ON artifact_owners(source_run_id, artifact_id)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_outcomes_step
            ON outcomes(run_id, step_id)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_intents_step
            ON dispatch_intents(run_id, step_id)
            """,
        ),
    ),
    Migration(
        version=3,
        name="dispatch_acknowledgements",
        statements=(
            """
            CREATE TABLE IF NOT EXISTS dispatch_acks (
                dispatch_id TEXT PRIMARY KEY REFERENCES dispatch_intents(dispatch_id)
                    ON DELETE CASCADE,
                posted_at_ms INTEGER NOT NULL,
                status TEXT NOT NULL,
                detail TEXT,
                pre_dispatch_check TEXT NOT NULL,
                ack_json TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_dispatch_acks_status
            ON dispatch_acks(status)
            """,
        ),
    ),
)


def connect(db_path: Path | str) -> sqlite3.Connection:
    """Open a connection with WAL, foreign keys and a bounded busy timeout."""

    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        str(path),
        isolation_level=None,
        check_same_thread=False,
        timeout=5.0,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = FULL")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def _ensure_migration_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at_ms INTEGER NOT NULL
        )
        """
    )


def applied_versions(connection: sqlite3.Connection) -> tuple[int, ...]:
    """Versions already recorded in ``schema_migrations``, ascending."""

    rows = connection.execute(
        "SELECT version FROM schema_migrations ORDER BY version"
    ).fetchall()
    return tuple(int(row["version"]) for row in rows)


def current_version(connection: sqlite3.Connection) -> int:
    """Latest applied migration version (``0`` for a brand-new database)."""

    versions = applied_versions(connection)
    return max(versions, default=0)


def initialize(connection: sqlite3.Connection, *, now_ms: int = 0) -> int:
    """Apply every pending migration in order and return the schema version.

    Each migration commits atomically with its ``schema_migrations`` row, so a
    process killed mid-migration re-runs only the incomplete one. Re-running on an
    up-to-date database is a no-op.
    """

    _ensure_migration_table(connection)
    applied = set(applied_versions(connection))
    for migration in MIGRATIONS:
        if migration.version in applied:
            continue
        connection.execute("BEGIN IMMEDIATE")
        try:
            for statement in migration.statements:
                connection.execute(statement)
            connection.execute(
                "INSERT INTO schema_migrations (version, name, applied_at_ms) "
                "VALUES (?, ?, ?)",
                (migration.version, migration.name, now_ms),
            )
            connection.execute(f"PRAGMA user_version = {migration.version}")
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
    return current_version(connection)


__all__ = [
    "MIGRATIONS",
    "STORE_SCHEMA_VERSION",
    "Migration",
    "applied_versions",
    "connect",
    "current_version",
    "initialize",
]
