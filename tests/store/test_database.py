"""SQLite schema, migration and append-only event-ordering tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ConfigSnapshot,
    EventType,
    validate_event_stream,
)
from pip_core.store import (
    DuplicateEventError,
    DuplicateRunError,
    EvidenceStore,
    EvidenceStoreError,
    RunRecord,
    RunStatus,
)
from pip_core.testing import FakeClock


def table_names(store: EvidenceStore) -> set[str]:
    rows = store._connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall()
    return {str(row["name"]) for row in rows}


def test_fresh_store_uses_wal_foreign_keys_and_migrations(store: EvidenceStore) -> None:
    assert store.schema_version == 3
    assert store.migration_versions == (1, 2, 3)
    journal = store._connection.execute("PRAGMA journal_mode").fetchone()
    foreign_keys = store._connection.execute("PRAGMA foreign_keys").fetchone()
    assert journal is not None and str(journal[0]).lower() == "wal"
    assert foreign_keys is not None and int(foreign_keys[0]) == 1
    names = table_names(store)
    assert {
        "runs",
        "steps",
        "events",
        "config_snapshots",
        "artifacts",
        "artifact_owners",
        "experiments",
        "dispatch_intents",
        "outcomes",
        "schema_migrations",
    } <= names


def test_migrations_are_idempotent_on_reopen(tmp_path: Path, clock: FakeClock) -> None:
    path = tmp_path / "evidence.sqlite3"
    first = EvidenceStore(path, clock=clock)
    versions = first.migration_versions
    first.close()
    second = EvidenceStore(path, clock=clock)
    try:
        assert second.migration_versions == versions
        rows = second._connection.execute(
            "SELECT COUNT(*) AS total FROM schema_migrations"
        ).fetchone()
        assert rows is not None and int(rows["total"]) == 3
    finally:
        second.close()


def test_event_sequence_is_per_run_gapless_and_survives_restart(
    store: EvidenceStore, tmp_path: Path, clock: FakeClock
) -> None:
    store.start_run(RunRecord(run_id="run_a"))
    store.start_run(RunRecord(run_id="run_b"))
    store.append_event("run_a", EventType.OBSERVATION_CAPTURED)
    store.append_event("run_b", EventType.OBSERVATION_CAPTURED)
    store.append_event("run_a", EventType.PROPOSAL_CREATED)
    store.append_event("run_b", EventType.PROPOSAL_CREATED)
    store.close()
    reopened = EvidenceStore(store.db_path, clock=clock)
    try:
        reopened.append_event("run_a", EventType.POLICY_DECIDED)
        reopened.append_event("run_b", EventType.POLICY_DECIDED)
        events_a = reopened.events("run_a")
        events_b = reopened.events("run_b")
        assert [event.seq for event in events_a] == [0, 1, 2, 3]
        assert [event.seq for event in events_b] == [0, 1, 2, 3]
        assert {event.run_id for event in events_a} == {"run_a"}
        validate_event_stream(events_a + events_b)
    finally:
        reopened.close()


def test_event_order_does_not_depend_on_a_backwards_wall_clock(
    store: EvidenceStore, clock: FakeClock
) -> None:
    store.start_run(RunRecord(run_id="run_clock"))
    started = store.events("run_clock")[0]
    first = store.append_event("run_clock", EventType.OBSERVATION_CAPTURED)
    clock.set(50)
    second = store.append_event("run_clock", EventType.PROPOSAL_CREATED)
    clock.set(1)
    third = store.append_event("run_clock", EventType.POLICY_DECIDED)
    assert (started.seq, first.seq, second.seq, third.seq) == (0, 1, 2, 3)
    assert second.timestamp_monotonic_ms < first.timestamp_monotonic_ms
    assert store.events("run_clock") == [started, first, second, third]


def test_events_are_append_only_even_with_direct_sql(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_immutable"))
    store.append_event("run_immutable", EventType.OBSERVATION_CAPTURED)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        store._connection.execute(
            "UPDATE events SET payload_json = '{}' WHERE run_id = 'run_immutable'"
        )
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        store._connection.execute(
            "DELETE FROM events WHERE run_id = 'run_immutable'"
        )
    assert store.event_count("run_immutable") == 2


def test_delete_run_is_the_only_authorised_event_delete_path(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_delete"))
    store.append_event("run_delete", EventType.OBSERVATION_CAPTURED)
    report = store.delete_run("run_delete")
    assert report.deleted_events == 2
    assert report.deleted_steps == 0
    assert store.get_run("run_delete") is None


def test_explicit_duplicate_sequence_is_rejected(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_seq"))
    store.append_event("run_seq", EventType.OBSERVATION_CAPTURED)
    with pytest.raises(DuplicateEventError):
        store._append_event_locked(
            run_id="run_seq",
            event_type=EventType.ERROR,
            payload={},
            step_id=None,
            generation=0,
            explicit_seq=5,
        )


def test_config_snapshots_round_trip_with_a_config_event(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_config"))
    snapshot = ConfigSnapshot(
        snapshot_id="snap_1",
        catalog_version="1.0.0",
        profile_id=AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE,
            type_hint="str",
            field_hint="profile_id",
        ),
        created_at_monotonic_ms=1_000,
        requested_values={"perception.scale": 2.0, "actions.budget": 20},
        effective_values={"perception.scale": 2.0, "actions.budget": 20},
    )
    store.record_config_snapshot("run_config", snapshot)
    assert store.get_config_snapshots("run_config") == [snapshot]
    events = store.events("run_config")
    assert events[-1].event_type is EventType.CONFIG_APPLIED
    assert events[-1].payload["snapshot_id"] == "snap_1"


def test_duplicate_runs_and_unknown_events_fail_closed(store: EvidenceStore) -> None:
    store.start_run(RunRecord(run_id="run_once"))
    with pytest.raises(DuplicateRunError):
        store.start_run(RunRecord(run_id="run_once"))
    with pytest.raises(EvidenceStoreError, match="unknown event_type"):
        store.append_event("run_once", "not_a_real_event")
    assert store.finish_run("run_once", status=RunStatus.COMPLETED).terminal_status == (
        RunStatus.COMPLETED.value
    )
