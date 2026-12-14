"""Local SQLite evidence store with a content-addressed blob side store.

The store implements PLAN §05:

* runs, steps, events, config snapshots, artifacts, explicit artifact
  ownership/derivation and experiments;
* strict append-only per-run event ordering that survives restarts and ignores
  unrelated process wall clocks;
* two-phase action persistence: :meth:`record_dispatch_intent` before actuation,
  :meth:`record_outcome` after verification, and interrupted intents surfaced as
  ``unresolved`` without automatic replay;
* recording-depth enforcement (Minimal never writes raw transient frames);
* cascading run deletion, honest full-content purge previews, and redacted
  manifest export / non-executing import.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionType,
    ArtifactRef,
    ConfigSnapshot,
    DispatchAck,
    DispatchIntent,
    DispatchStatus,
    Event,
    EventType,
    JsonValue,
    Outcome,
    validate_event_stream,
)
from pip_core.schemas.jsonio import validate_json
from pip_core.store.blobs import BlobStore
from pip_core.store.db import (
    applied_versions,
    connect,
    current_version,
    initialize,
)
from pip_core.store.depth import (
    MIB,
    ArtifactSensitivity,
    BoundedTransientBuffer,
    RecordingDepth,
    RecordingPolicy,
    TransientFrame,
)
from pip_core.store.errors import (
    BlobNotFoundError,
    DuplicateAckError,
    DuplicateArtifactError,
    DuplicateDispatchError,
    DuplicateEventError,
    DuplicateOutcomeError,
    DuplicateRunError,
    EvidenceStoreError,
    ManifestValidationError,
    RecordingDepthViolation,
    RunTerminalError,
    UnknownDispatchOutcomeError,
    UnknownRunError,
)
from pip_core.store.models import (
    ArtifactOwner,
    ArtifactResolution,
    ArtifactState,
    CleanupReport,
    DeletionReport,
    ExperimentRecord,
    ImportReport,
    ManifestValidation,
    OwnerRelation,
    PurgePreview,
    PurgeResult,
    RecoveryReport,
    RetainedArtifact,
    RunRecord,
    RunStatus,
    StepRecord,
    StepState,
    StoredArtifact,
    StoredOutcome,
    UnresolvedIntent,
)
from pip_core.store.redaction import canonical_json, redact_json

MAX_ARTIFACT_BYTES = 256 * MIB
"""Hard upper bound from :class:`~pip_core.schemas.ArtifactRef`."""

_MISSING_REASON_BY_ABSENCE: dict[
    AbsentReason,
    Literal[
        "missing_artifact",
        "expired",
        "pruned",
        "redacted_by_policy",
        "not_exposed",
    ],
] = {
    AbsentReason.PRUNED: "pruned",
    AbsentReason.MISSING_ARTIFACT: "missing_artifact",
    AbsentReason.NOT_EXPOSED: "not_exposed",
    AbsentReason.REDACTED_BY_POLICY: "redacted_by_policy",
    AbsentReason.EXPIRED: "expired",
}


def monotonic_ms() -> int:
    """Monotonic milliseconds used for evidence timestamps and ordering checks."""

    return time.monotonic_ns() // 1_000_000


def _absent_text(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentField[str]:
    return AbsentField[str](absent_reason=reason, type_hint="str")


def _json_dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _json_mapping(text: str, *, field: str) -> dict[str, JsonValue]:
    loaded = json.loads(text)
    if not isinstance(loaded, dict):
        raise EvidenceStoreError(f"{field} must decode to a JSON object")
    return cast(dict[str, JsonValue], loaded)


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    return dict(zip(row.keys(), row, strict=True))


def _require_text(row: Mapping[str, Any], key: str) -> str:
    value = row[key]
    if not isinstance(value, str):
        raise EvidenceStoreError(f"column {key!r} is not text")
    return value


def _optional_text(row: Mapping[str, Any], key: str) -> str | None:
    value = row[key]
    if value is None:
        return None
    if not isinstance(value, str):
        raise EvidenceStoreError(f"column {key!r} is not text")
    return value


def _require_int(row: Mapping[str, Any], key: str) -> int:
    value = row[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise EvidenceStoreError(f"column {key!r} is not an integer")
    return value


def _optional_int(row: Mapping[str, Any], key: str) -> int | None:
    value = row[key]
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise EvidenceStoreError(f"column {key!r} is not an integer")
    return value


def _require_bool(row: Mapping[str, Any], key: str) -> bool:
    value = row[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise EvidenceStoreError(f"column {key!r} is not a boolean integer")
    return bool(value)


class EvidenceStore:
    """A local evidence index plus a private content-addressed blob store."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        blob_store: BlobStore | None = None,
        clock: Callable[[], int] = monotonic_ms,
        transient_capacity_bytes: int = 8 * MIB,
        deep_byte_cap_bytes: int = 4 * MIB,
        fsync_blobs: bool = True,
        auto_recover: bool = False,
    ) -> None:
        self._db_path = Path(db_path)
        self._clock = clock
        self._lock = threading.RLock()
        self._blob_store = blob_store or BlobStore(
            Path(f"{self._db_path}.blobs"), fsync=fsync_blobs
        )
        self._deep_byte_cap_bytes = deep_byte_cap_bytes
        self._transient_capacity_bytes = transient_capacity_bytes
        self._transient = BoundedTransientBuffer(transient_capacity_bytes)
        self._closed = False
        self._connection = connect(self._db_path)
        initialize(self._connection, now_ms=self._clock())
        if auto_recover:
            self.recover()

    # ---------------------------------------------------------------- lifecycle

    @property
    def db_path(self) -> Path:
        """Path of the SQLite database."""

        return self._db_path

    @property
    def blob_store(self) -> BlobStore:
        """The private blob store paired with this metadata index."""

        return self._blob_store

    @property
    def schema_version(self) -> int:
        """Applied local database schema version."""

        with self._lock:
            return current_version(self._connection)

    @property
    def migration_versions(self) -> tuple[int, ...]:
        """Recorded migration versions in application order."""

        with self._lock:
            return applied_versions(self._connection)

    @property
    def transient_capacity_bytes(self) -> int:
        """Capacity of the bounded in-memory transient buffer."""

        return self._transient_capacity_bytes

    @property
    def dropped_transient_frames(self) -> int:
        """Frames evicted from the bounded transient buffer."""

        return self._transient.dropped_frames

    def close(self) -> None:
        """Close the database and discard every in-memory transient frame."""

        with self._lock:
            if self._closed:
                return
            self._transient.clear()
            self._connection.close()
            self._closed = True

    def __enter__(self) -> EvidenceStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -------------------------------------------------------------------- runs

    def start_run(self, run: RunRecord, *, append_started_event: bool = True) -> RunRecord:
        """Create a run row and append its ``run_started`` event."""

        with self._lock:
            self._require_open()
            depth = RecordingDepth(run.recording_depth)
            now = run.created_at_ms or self._clock()
            record = replace(
                run,
                recording_depth=depth,
                created_at_ms=now,
                updated_at_ms=now,
                terminal_status=run.terminal_status or RunStatus.RUNNING.value,
                permission_scope=tuple(run.permission_scope),
                metadata=dict(run.metadata),
            )
            with self._transaction():
                try:
                    self._connection.execute(
                        """
                        INSERT INTO runs (
                            run_id, goal_id, goal_summary, mode, profile_snapshot_id,
                            model_id, provider, model_revision, app_build,
                            permission_scope_json, recording_depth, parent_run_id,
                            parent_step_id, created_at_ms, updated_at_ms,
                            terminal_status, terminal_reason, metadata_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.run_id,
                            record.goal_id,
                            record.goal_summary,
                            record.mode,
                            record.profile_snapshot_id,
                            record.model_id,
                            record.provider,
                            record.model_revision,
                            record.app_build,
                            _json_dump(list(record.permission_scope)),
                            depth.value,
                            record.parent_run_id,
                            record.parent_step_id,
                            record.created_at_ms,
                            record.updated_at_ms,
                            record.terminal_status,
                            record.terminal_reason,
                            _json_dump(dict(record.metadata)),
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise DuplicateRunError(f"run {record.run_id!r} already exists") from exc
                if append_started_event:
                    self._append_event_locked(
                        run_id=record.run_id,
                        event_type=EventType.RUN_STARTED,
                        payload={
                            "goal_id": record.goal_id,
                            "mode": record.mode,
                            "recording_depth": depth.value,
                            "parent_run_id": record.parent_run_id,
                            "parent_step_id": record.parent_step_id,
                        },
                        generation=0,
                        step_id=None,
                    )
            return record

    def get_run(self, run_id: str) -> RunRecord | None:
        """Load one run row, or ``None`` when it does not exist."""

        with self._lock:
            return self._maybe_run_locked(run_id)

    def list_runs(self) -> list[RunRecord]:
        """Every run row ordered by creation then id."""

        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM runs ORDER BY created_at_ms, run_id"
            ).fetchall()
            return [self._run_from_row(_row_dict(row)) for row in rows]

    def finish_run(
        self,
        run_id: str,
        *,
        status: RunStatus | str = RunStatus.COMPLETED,
        reason: str | None = None,
    ) -> RunRecord:
        """Mark a run terminal and append ``run_finished`` exactly once."""

        with self._lock:
            self._require_run_locked(run_id)
            status_text = str(status)
            now = self._clock()
            with self._transaction():
                self._connection.execute(
                    "UPDATE runs SET terminal_status = ?, terminal_reason = ?, "
                    "updated_at_ms = ? WHERE run_id = ?",
                    (status_text, reason, now, run_id),
                )
                self._transient.clear(run_id=run_id)
                self._append_event_locked(
                    run_id=run_id,
                    event_type=EventType.RUN_FINISHED,
                    payload={"status": status_text, "reason": reason},
                    generation=0,
                    step_id=None,
                )
            record = self._require_run_locked(run_id)
            return record

    def cancel_run(self, run_id: str, *, reason: str = "user_stop") -> RunRecord:
        """Cancel a run, append ``cancelled`` and discard its transient frames."""

        with self._lock:
            self._require_run_locked(run_id)
            now = self._clock()
            with self._transaction():
                self._connection.execute(
                    "UPDATE runs SET terminal_status = ?, terminal_reason = ?, "
                    "updated_at_ms = ? WHERE run_id = ?",
                    (RunStatus.CANCELLED.value, reason, now, run_id),
                )
                self._transient.clear(run_id=run_id)
                self._append_event_locked(
                    run_id=run_id,
                    event_type=EventType.CANCELLED,
                    payload={"status": RunStatus.CANCELLED.value, "reason": reason},
                    generation=0,
                    step_id=None,
                )
            return self._require_run_locked(run_id)

    # ------------------------------------------------------------------- steps

    def ensure_step(
        self,
        run_id: str,
        step_id: str,
        *,
        generation: int = 0,
        summary: Mapping[str, JsonValue] | None = None,
    ) -> StepRecord:
        """Create a step row if needed and return it."""

        with self._lock:
            return self._ensure_step_locked(
                run_id, step_id, generation=generation, summary=summary
            )

    def get_step(self, run_id: str, step_id: str) -> StepRecord | None:
        """Load one step row."""

        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM steps WHERE run_id = ? AND step_id = ?",
                (run_id, step_id),
            ).fetchone()
            return None if row is None else self._step_from_row(_row_dict(row))

    def list_steps(self, run_id: str) -> list[StepRecord]:
        """Every step for a run in deterministic step-index order."""

        with self._lock:
            self._require_run_locked(run_id)
            rows = self._connection.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY step_index, step_id",
                (run_id,),
            ).fetchall()
            return [self._step_from_row(_row_dict(row)) for row in rows]

    # ------------------------------------------------------------------ events

    def append_event(
        self,
        run_id: str,
        event_type: EventType | str,
        payload: Mapping[str, JsonValue] | None = None,
        *,
        step_id: str | None = None,
        generation: int = 0,
        timestamp_monotonic_ms: int | None = None,
        event_id: str | None = None,
    ) -> Event:
        """Append one event, allocating the next per-run ``seq`` atomically."""

        with self._lock, self._transaction():
            return self._append_event_locked(
                run_id=run_id,
                event_type=event_type,
                payload=payload,
                step_id=step_id,
                generation=generation,
                timestamp_monotonic_ms=timestamp_monotonic_ms,
                event_id=event_id,
            )

    def events(self, run_id: str) -> list[Event]:
        """All events for a run in strict ``seq`` order, validated gapless."""

        with self._lock:
            self._require_run_locked(run_id)
            rows = self._connection.execute(
                "SELECT * FROM events WHERE run_id = ? ORDER BY seq", (run_id,)
            ).fetchall()
            events = [self._event_from_row(_row_dict(row)) for row in rows]
            return validate_event_stream(events)

    def iter_events(self, run_id: str) -> Iterator[Event]:
        """Yield events for a run in strict ``seq`` order."""

        yield from self.events(run_id)

    def event_page(
        self, run_id: str, *, after_seq: int | None = None, limit: int = 100
    ) -> list[Event]:
        """Bounded ordered page for a replay/UI consumer."""

        if limit < 1:
            raise ValueError("limit must be at least 1")
        with self._lock:
            self._require_run_locked(run_id)
            if after_seq is None:
                rows = self._connection.execute(
                    "SELECT * FROM events WHERE run_id = ? ORDER BY seq LIMIT ?",
                    (run_id, limit),
                ).fetchall()
            else:
                rows = self._connection.execute(
                    "SELECT * FROM events WHERE run_id = ? AND seq > ? "
                    "ORDER BY seq LIMIT ?",
                    (run_id, after_seq, limit),
                ).fetchall()
            return [self._event_from_row(_row_dict(row)) for row in rows]

    def event_count(self, run_id: str) -> int:
        """Number of appended events for a run."""

        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) AS total FROM events WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                return 0
            return int(row["total"])

    # ------------------------------------------------------- config snapshots

    def record_config_snapshot(self, run_id: str, snapshot: ConfigSnapshot) -> ConfigSnapshot:
        """Persist a frozen configuration snapshot and its evidence event."""

        with self._lock:
            self._require_run_locked(run_id)
            with self._transaction():
                self._insert_config_snapshot_locked(run_id, snapshot)
                self._append_event_locked(
                    run_id=run_id,
                    event_type=EventType.CONFIG_APPLIED,
                    payload={
                        "snapshot_id": snapshot.snapshot_id,
                        "catalog_version": snapshot.catalog_version,
                        "profile_id": (
                            None
                            if isinstance(snapshot.profile_id, AbsentField)
                            else snapshot.profile_id
                        ),
                    },
                    generation=0,
                    step_id=None,
                )
            return snapshot

    def get_config_snapshots(self, run_id: str) -> list[ConfigSnapshot]:
        """Load stored configuration snapshots in creation order."""

        with self._lock:
            self._require_run_locked(run_id)
            rows = self._connection.execute(
                "SELECT * FROM config_snapshots WHERE run_id = ? "
                "ORDER BY created_at_ms, snapshot_id",
                (run_id,),
            ).fetchall()
            snapshots: list[ConfigSnapshot] = []
            for row in rows:
                data = _json_mapping(
                    _require_text(_row_dict(row), "snapshot_json"), field="snapshot"
                )
                snapshots.append(ConfigSnapshot.model_validate_json(_json_dump(data)))
            return snapshots

    # ------------------------------------------------- two-phase action evidence

    def record_dispatch_intent(self, intent: DispatchIntent) -> UnresolvedIntent:
        """Persist an intent *before* actuation, with duplicate protection."""

        with self._lock:
            run = self._require_run_locked(intent.run_id)
            if run.terminal_status != RunStatus.RUNNING.value:
                raise RunTerminalError(
                    f"run {intent.run_id!r} is {run.terminal_status!r}; "
                    "no new dispatch intent may be recorded"
                )
            with self._transaction():
                self._ensure_step_locked(
                    intent.run_id,
                    intent.step_id,
                    generation=intent.generation,
                    summary=None,
                )
                self._reject_duplicate_intent_locked(intent)
                dumped = intent.model_dump(mode="json")
                summary = self._intent_summary(intent)
                intent_full = True
                if run.recording_depth is RecordingDepth.MINIMAL:
                    redacted_value, _redaction_count = redact_json(dumped)
                    intent_json = _json_dump(redacted_value)
                    intent_full = self._intent_round_trips(intent_json)
                else:
                    intent_json = _json_dump(dumped)
                self._connection.execute(
                    """
                    INSERT INTO dispatch_intents (
                        intent_id, dispatch_id, run_id, step_id, generation,
                        proposal_id, action_type, observation_id, observation_hash,
                        target_hash, payload_hash, approval_grant_id, intent_json,
                        intent_full, summary_json, created_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        intent.intent_id,
                        intent.dispatch_id,
                        intent.run_id,
                        intent.step_id,
                        intent.generation,
                        intent.proposal.proposal_id,
                        intent.proposal.action_type.value,
                        intent.proposal.observation_id,
                        intent.observation_hash,
                        intent.target_hash,
                        intent.payload_hash,
                        (
                            None
                            if intent.approval_grant is None
                            else intent.approval_grant.grant_id
                        ),
                        intent_json,
                        int(intent_full),
                        _json_dump(summary),
                        intent.created_at_monotonic_ms,
                    ),
                )
                now = self._clock()
                self._connection.execute(
                    """
                    UPDATE steps SET state = ?, generation = ?, intent_id = ?,
                        dispatch_id = ?, proposal_id = ?, observation_id = ?,
                        updated_at_ms = ?
                    WHERE run_id = ? AND step_id = ?
                    """,
                    (
                        StepState.INTENT_RECORDED.value,
                        intent.generation,
                        intent.intent_id,
                        intent.dispatch_id,
                        intent.proposal.proposal_id,
                        intent.proposal.observation_id,
                        now,
                        intent.run_id,
                        intent.step_id,
                    ),
                )
                self._append_event_locked(
                    run_id=intent.run_id,
                    event_type=EventType.DISPATCH_PREPARED,
                    payload={
                        "intent_id": intent.intent_id,
                        "dispatch_id": intent.dispatch_id,
                        "proposal_id": intent.proposal.proposal_id,
                        "action_type": intent.proposal.action_type.value,
                        "target_hash": intent.target_hash,
                        "payload_hash": intent.payload_hash,
                        "generation": intent.generation,
                    },
                    generation=intent.generation,
                    step_id=intent.step_id,
                )
            return self._require_intent_locked(intent.intent_id)

    def record_dispatch_ack(self, ack: DispatchAck) -> DispatchAck:
        """Persist the native acknowledgement for a previously recorded intent."""

        event_by_status = {
            DispatchStatus.POSTED: EventType.DISPATCH_POSTED,
            DispatchStatus.REJECTED: EventType.DISPATCH_REJECTED,
            DispatchStatus.CANCELED: EventType.CANCELLED,
        }
        with self._lock:
            with self._transaction():
                row = self._connection.execute(
                    "SELECT run_id, step_id, generation FROM dispatch_intents "
                    "WHERE dispatch_id = ?",
                    (ack.dispatch_id,),
                ).fetchone()
                if row is None:
                    raise EvidenceStoreError(
                        f"acknowledgement references unknown dispatch "
                        f"{ack.dispatch_id!r}"
                    )
                intent = _row_dict(row)
                run = self._require_run_locked(_require_text(intent, "run_id"))
                detail = (
                    None if isinstance(ack.detail, AbsentField) else ack.detail
                )
                ack_json = ack.model_dump_json()
                if run.recording_depth is RecordingDepth.MINIMAL:
                    redacted, _count = redact_json(ack.model_dump(mode="json"))
                    ack_json = _json_dump(redacted)
                try:
                    self._connection.execute(
                        """
                        INSERT INTO dispatch_acks (
                            dispatch_id, posted_at_ms, status, detail,
                            pre_dispatch_check, ack_json
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ack.dispatch_id,
                            ack.posted_at_ms,
                            ack.status.value,
                            detail,
                            ack.pre_dispatch_check,
                            ack_json,
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise DuplicateAckError(
                        f"dispatch {ack.dispatch_id!r} already has an acknowledgement"
                    ) from exc
                self._append_event_locked(
                    run_id=_require_text(intent, "run_id"),
                    event_type=event_by_status[ack.status],
                    payload={
                        "dispatch_id": ack.dispatch_id,
                        "status": ack.status.value,
                        "detail": detail,
                        "pre_dispatch_check": ack.pre_dispatch_check,
                    },
                    generation=_require_int(intent, "generation"),
                    step_id=_require_text(intent, "step_id"),
                )
            return ack

    def get_dispatch_ack(self, dispatch_id: str) -> DispatchAck | None:
        """Load the acknowledgement for one dispatch, or ``None``."""

        with self._lock:
            row = self._connection.execute(
                "SELECT ack_json FROM dispatch_acks WHERE dispatch_id = ?",
                (dispatch_id,),
            ).fetchone()
            if row is None:
                return None
            return DispatchAck.model_validate_json(_require_text(_row_dict(row), "ack_json"))

    def record_outcome(self, outcome: Outcome) -> StoredOutcome:
        """Persist a verification outcome and pair it with its intent."""

        with self._lock:
            run = self._require_run_locked(outcome.run_id)
            with self._transaction():
                intent_row = self._pair_intent_locked(outcome)
                generation = (
                    0 if intent_row is None else _require_int(intent_row, "generation")
                )
                if intent_row is not None:
                    existing = self._connection.execute(
                        "SELECT outcome_id FROM outcomes WHERE intent_id = ?",
                        (_require_text(intent_row, "intent_id"),),
                    ).fetchone()
                    if existing is not None:
                        raise DuplicateOutcomeError(
                            "this dispatch intent already has a recorded outcome; an "
                            "uncertain action is never silently verified twice"
                        )
                else:
                    existing = self._connection.execute(
                        "SELECT outcome_id FROM outcomes WHERE run_id = ? AND step_id = ?",
                        (outcome.run_id, outcome.step_id),
                    ).fetchone()
                    if existing is not None:
                        raise DuplicateOutcomeError(
                            "this step already has a recorded outcome"
                        )
                self._ensure_step_locked(
                    outcome.run_id, outcome.step_id, generation=generation, summary=None
                )
                try:
                    self._connection.execute(
                        """
                        INSERT INTO outcomes (
                            outcome_id, run_id, step_id, dispatch_id, intent_id,
                            verdict, unresolved, outcome_json, created_at_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            outcome.outcome_id,
                            outcome.run_id,
                            outcome.step_id,
                            (
                                None
                                if isinstance(outcome.dispatch_id, AbsentField)
                                else outcome.dispatch_id
                            ),
                            (
                                None
                                if intent_row is None
                                else _require_text(intent_row, "intent_id")
                            ),
                            outcome.verdict.value,
                            int(outcome.unresolved),
                            _outcome_evidence_json(outcome, run.recording_depth),
                            self._clock(),
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise DuplicateOutcomeError(
                        f"outcome {outcome.outcome_id!r} already exists"
                    ) from exc
                now = self._clock()
                state = (
                    StepState.UNRESOLVED
                    if outcome.unresolved
                    else StepState.OUTCOME_RECORDED
                )
                dispatch_id = (
                    None
                    if isinstance(outcome.dispatch_id, AbsentField)
                    else outcome.dispatch_id
                )
                self._connection.execute(
                    "UPDATE steps SET state = ?, dispatch_id = COALESCE(?, dispatch_id), "
                    "generation = ?, updated_at_ms = ? WHERE run_id = ? AND step_id = ?",
                    (
                        state.value,
                        dispatch_id,
                        generation if intent_row is not None else 0,
                        now,
                        outcome.run_id,
                        outcome.step_id,
                    ),
                )
                self._append_event_locked(
                    run_id=outcome.run_id,
                    event_type=EventType.OUTCOME_VERIFIED,
                    payload={
                        "outcome_id": outcome.outcome_id,
                        "verdict": outcome.verdict.value,
                        "unresolved": outcome.unresolved,
                        "ack_received": outcome.ack_received,
                        "dispatch_id": dispatch_id,
                        "signals": [
                            signal.signal_type.value
                            for signal in outcome.verifier_evidence
                        ],
                    },
                    generation=generation,
                    step_id=outcome.step_id,
                )
                self._transient.clear(run_id=outcome.run_id, step_id=outcome.step_id)
            return StoredOutcome(
                outcome=outcome,
                outcome_id=outcome.outcome_id,
                intent_id=(
                    None if intent_row is None else _require_text(intent_row, "intent_id")
                ),
                paired=intent_row is not None,
                created_at_ms=self._clock(),
            )

    def unresolved_intents(self, run_id: str | None = None) -> list[UnresolvedIntent]:
        """Intents without a matching outcome, ordered deterministically."""

        with self._lock:
            if run_id is None:
                rows = self._connection.execute(
                    """
                    SELECT i.* FROM dispatch_intents AS i
                    LEFT JOIN outcomes AS o ON o.intent_id = i.intent_id
                    WHERE o.outcome_id IS NULL
                    ORDER BY i.run_id, i.created_at_ms, i.intent_id
                    """
                ).fetchall()
            else:
                self._require_run_locked(run_id)
                rows = self._connection.execute(
                    """
                    SELECT i.* FROM dispatch_intents AS i
                    LEFT JOIN outcomes AS o ON o.intent_id = i.intent_id
                    WHERE o.outcome_id IS NULL AND i.run_id = ?
                    ORDER BY i.created_at_ms, i.intent_id
                    """,
                    (run_id,),
                ).fetchall()
            return [self._intent_from_row(_row_dict(row)) for row in rows]

    def get_intent_for_step(self, run_id: str, step_id: str) -> UnresolvedIntent | None:
        """Latest recorded intent for a step, whether or not it was resolved."""

        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM dispatch_intents WHERE run_id = ? AND step_id = ? "
                "ORDER BY created_at_ms DESC, intent_id DESC LIMIT 1",
                (run_id, step_id),
            ).fetchone()
            return None if row is None else self._intent_from_row(_row_dict(row))

    def get_outcome_for_step(self, run_id: str, step_id: str) -> Outcome | None:
        """Latest verification outcome for a step, or ``None``."""

        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM outcomes WHERE run_id = ? AND step_id = ? "
                "ORDER BY created_at_ms DESC, outcome_id DESC LIMIT 1",
                (run_id, step_id),
            ).fetchone()
            if row is None:
                return None
            data = _json_mapping(_require_text(_row_dict(row), "outcome_json"), field="outcome")
            return Outcome.model_validate_json(_json_dump(data))

    # --------------------------------------------------------------- artifacts

    def record_artifact(
        self,
        *,
        run_id: str,
        content: bytes | None,
        media_type: str,
        sensitivity: ArtifactSensitivity,
        step_id: str | None = None,
        artifact_id: str | None = None,
        derived_from_artifact_id: str | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> StoredArtifact:
        """Persist an artifact's metadata and (depth permitting) its bytes."""

        with self._lock:
            run = self._require_run_locked(run_id)
            policy = self._policy_for(run)
            depth = run.recording_depth
            if not policy.allows(sensitivity):
                raise RecordingDepthViolation(
                    f"depth {depth.value!r} does not permit sensitivity "
                    f"{sensitivity.value!r}"
                )
            if content is None and sensitivity not in {
                ArtifactSensitivity.REDACTED,
                ArtifactSensitivity.METADATA_ONLY,
            }:
                raise RecordingDepthViolation(
                    "metadata-only artifacts use redacted or metadata_only sensitivity"
                )
            if content is not None and sensitivity is ArtifactSensitivity.METADATA_ONLY:
                raise RecordingDepthViolation(
                    "metadata_only artifacts cannot carry payload bytes"
                )
            if content is not None and len(content) > MAX_ARTIFACT_BYTES:
                raise RecordingDepthViolation(
                    f"artifact exceeds the {MAX_ARTIFACT_BYTES}-byte evidence cap"
                )
            if (
                derived_from_artifact_id is not None
                and self._artifact_row_locked(derived_from_artifact_id) is None
            ):
                raise EvidenceStoreError(
                    f"derived artifact source {derived_from_artifact_id!r} is unknown"
                )
            identifier = artifact_id or f"art_{uuid.uuid4().hex[:16]}"
            if self._artifact_row_locked(identifier) is not None:
                raise DuplicateArtifactError(f"artifact {identifier!r} already exists")
            metadata_dict = self._redacted_metadata(run, metadata)
            if content is None:
                identity = canonical_json(
                    {
                        "media_type": media_type,
                        "sensitivity": sensitivity.value,
                        "metadata": metadata_dict,
                    }
                )
                sha256 = hashlib.sha256(identity).hexdigest()
                size_bytes = original_bytes = retained_bytes = 0
                truncated = False
                has_content = False
            else:
                max_bytes = (
                    policy.deep_byte_cap_bytes
                    if depth is RecordingDepth.DEEP
                    else None
                )
                write = self._blob_store.put_bytes(content, max_bytes=max_bytes)
                sha256 = write.sha256
                size_bytes = write.size_bytes
                original_bytes = write.original_bytes
                retained_bytes = write.retained_bytes
                truncated = write.truncated
                has_content = True
            now = self._clock()
            self._connection.execute(
                """
                INSERT INTO artifacts (
                    artifact_id, step_id, sha256, size_bytes, original_bytes,
                    retained_bytes, truncated, media_type, sensitivity, state,
                    has_content, created_at_ms, derived_from_artifact_id,
                    metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    identifier,
                    step_id,
                    sha256,
                    size_bytes,
                    original_bytes,
                    retained_bytes,
                    int(truncated),
                    media_type,
                    sensitivity.value,
                    ArtifactState.PRESENT.value,
                    int(has_content),
                    now,
                    derived_from_artifact_id,
                    _json_dump(metadata_dict),
                ),
            )
            self._insert_owner_locked(
                identifier,
                owner_type="run",
                owner_id=run_id,
                relation=OwnerRelation.OWNER,
                source_run_id=run_id,
                derived_from_artifact_id=derived_from_artifact_id,
                created_at_ms=now,
            )
            if derived_from_artifact_id is not None:
                self._insert_owner_locked(
                    identifier,
                    owner_type="run",
                    owner_id=run_id,
                    relation=OwnerRelation.DERIVED_FROM,
                    source_run_id=run_id,
                    derived_from_artifact_id=derived_from_artifact_id,
                    created_at_ms=now,
                )
            return self._require_artifact_locked(identifier)

    def record_tensor(
        self,
        *,
        run_id: str,
        step_id: str,
        tensor: bytes,
        artifact_id: str | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> StoredArtifact:
        """Deep-only bounded tensor payload with truncation markers."""

        with self._lock:
            run = self._require_run_locked(run_id)
            if run.recording_depth is not RecordingDepth.DEEP:
                raise RecordingDepthViolation("tensors require Deep recording")
            merged = {"kind": "tensor", **dict(metadata or {})}
            return self.record_artifact(
                run_id=run_id,
                step_id=step_id,
                content=tensor,
                media_type="application/x-pip-tensor",
                sensitivity=ArtifactSensitivity.RAW,
                artifact_id=artifact_id,
                metadata=merged,
            )

    def record_logprobs(
        self,
        *,
        run_id: str,
        step_id: str,
        logprobs: bytes,
        artifact_id: str | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> StoredArtifact:
        """Deep-only bounded logprob payload with truncation markers."""

        with self._lock:
            run = self._require_run_locked(run_id)
            if run.recording_depth is not RecordingDepth.DEEP:
                raise RecordingDepthViolation("logprobs require Deep recording")
            merged = {"kind": "logprobs", **dict(metadata or {})}
            return self.record_artifact(
                run_id=run_id,
                step_id=step_id,
                content=logprobs,
                media_type="application/x-pip-logprobs",
                sensitivity=ArtifactSensitivity.RAW,
                artifact_id=artifact_id,
                metadata=merged,
            )

    def get_artifact(self, artifact_id: str) -> StoredArtifact | None:
        """Load artifact metadata and current owner run ids."""

        with self._lock:
            row = self._artifact_row_locked(artifact_id)
            return None if row is None else self._artifact_from_row(row)

    def artifact_bytes(self, artifact_id: str) -> bytes | None:
        """Blob bytes for a retained artifact, or ``None`` when absent."""

        with self._lock:
            artifact = self.get_artifact(artifact_id)
            if artifact is None or not artifact.has_content:
                return None
            if artifact.state is not ArtifactState.PRESENT:
                return None
            try:
                return self._blob_store.get_bytes(artifact.sha256)
            except BlobNotFoundError:
                return None

    def artifact_ref(self, artifact_id: str) -> ArtifactRef:
        """Return a schema :class:`ArtifactRef` with explicit absence reasons."""

        with self._lock:
            artifact = self.get_artifact(artifact_id)
            if artifact is None:
                return ArtifactRef(
                    artifact_id=artifact_id,
                    owner="unknown",
                    sha256="0" * 64,
                    size_bytes=0,
                    media_type="application/octet-stream",
                    expires_at_ms=0,
                    storage_uri=_absent_text(AbsentReason.MISSING_ARTIFACT),
                    missing_reason="missing_artifact",
                )
            owner = artifact.owner_run_ids[0] if artifact.owner_run_ids else "unknown"
            reason = artifact.missing_reason
            if reason is None:
                return ArtifactRef(
                    artifact_id=artifact.artifact_id,
                    owner=owner,
                    sha256=artifact.sha256,
                    size_bytes=artifact.size_bytes,
                    media_type=artifact.media_type,
                    expires_at_ms=0,
                    storage_uri=f"artifact://{artifact.sha256}",
                    missing_reason=None,
                )
            missing_reason = _MISSING_REASON_BY_ABSENCE.get(reason, "missing_artifact")
            return ArtifactRef(
                artifact_id=artifact.artifact_id,
                owner=owner,
                sha256=artifact.sha256,
                size_bytes=artifact.size_bytes,
                media_type=artifact.media_type,
                expires_at_ms=0,
                storage_uri=_absent_text(reason),
                missing_reason=missing_reason,
            )

    def resolve_artifact(self, artifact_id: str) -> ArtifactResolution:
        """Resolve content plus the owner set that keeps the blob alive."""

        with self._lock:
            artifact = self.get_artifact(artifact_id)
            if artifact is None:
                return ArtifactResolution(
                    artifact_id=artifact_id,
                    ref=None,
                    state=None,
                    absent_reason=AbsentReason.MISSING_ARTIFACT,
                    owner_run_ids=(),
                )
            return ArtifactResolution(
                artifact_id=artifact_id,
                ref=self.artifact_ref(artifact_id),
                state=artifact.state,
                absent_reason=artifact.missing_reason,
                owner_run_ids=artifact.owner_run_ids,
            )

    def artifacts_for_run(self, run_id: str) -> list[StoredArtifact]:
        """Artifacts with an explicit owner or source edge to ``run_id``."""

        with self._lock:
            self._require_run_locked(run_id)
            rows = self._connection.execute(
                """
                SELECT DISTINCT a.* FROM artifacts AS a
                JOIN artifact_owners AS o ON o.artifact_id = a.artifact_id
                WHERE o.source_run_id = ? OR (o.owner_type = 'run' AND o.owner_id = ?)
                ORDER BY a.created_at_ms, a.artifact_id
                """,
                (run_id, run_id),
            ).fetchall()
            return [self._artifact_from_row(_row_dict(row)) for row in rows]

    def artifacts_for_step(self, run_id: str, step_id: str) -> list[StoredArtifact]:
        """Artifacts recorded for one step."""

        with self._lock:
            self._require_run_locked(run_id)
            rows = self._connection.execute(
                """
                SELECT a.* FROM artifacts AS a
                WHERE a.step_id = ? AND EXISTS (
                    SELECT 1 FROM artifact_owners AS o
                    WHERE o.artifact_id = a.artifact_id AND o.source_run_id = ?
                )
                ORDER BY a.created_at_ms, a.artifact_id
                """,
                (step_id, run_id),
            ).fetchall()
            return [self._artifact_from_row(_row_dict(row)) for row in rows]

    def owners_for_artifact(self, artifact_id: str) -> list[ArtifactOwner]:
        """Explicit owner/derivation rows for an artifact."""

        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM artifact_owners WHERE artifact_id = ? "
                "ORDER BY relation, owner_type, owner_id",
                (artifact_id,),
            ).fetchall()
            return [self._owner_from_row(_row_dict(row)) for row in rows]

    def add_artifact_owner(
        self,
        artifact_id: str,
        run_id: str,
        *,
        relation: OwnerRelation = OwnerRelation.OWNER,
        derived_from_artifact_id: str | None = None,
    ) -> StoredArtifact:
        """Give another retained run explicit ownership of an existing artifact."""

        with self._lock:
            if self._artifact_row_locked(artifact_id) is None:
                raise EvidenceStoreError(f"artifact {artifact_id!r} is unknown")
            self._require_run_locked(run_id)
            if relation is OwnerRelation.DERIVED_FROM and derived_from_artifact_id is None:
                raise ValueError("a derived_from edge needs its source artifact id")
            self._insert_owner_locked(
                artifact_id,
                owner_type="run",
                owner_id=run_id,
                relation=relation,
                source_run_id=run_id,
                derived_from_artifact_id=derived_from_artifact_id,
                created_at_ms=self._clock(),
            )
            return self._require_artifact_locked(artifact_id)

    # --------------------------------------------------- transient frames (Minimal)

    def stage_transient_frame(
        self,
        *,
        run_id: str,
        step_id: str,
        data: bytes,
        media_type: str = "image/png",
    ) -> TransientFrame:
        """Hold one capture strictly in process memory (Minimal depth only)."""

        with self._lock:
            run = self._require_run_locked(run_id)
            if run.recording_depth is not RecordingDepth.MINIMAL:
                raise RecordingDepthViolation(
                    "transient frames are a Minimal-depth tool; retained depths "
                    "record artifacts instead"
                )
            frame = TransientFrame(
                run_id=run_id,
                step_id=step_id,
                frame_id=f"frame_{uuid.uuid4().hex[:16]}",
                media_type=media_type,
                data=data,
                captured_at_ms=self._clock(),
            )
            self._transient.add(frame)
            return frame

    def transient_frames(
        self, *, run_id: str | None = None, step_id: str | None = None
    ) -> tuple[TransientFrame, ...]:
        """Inspect the bounded in-memory buffer (never a disk read)."""

        return self._transient.frames(run_id=run_id, step_id=step_id)

    def transient_bytes(self, *, run_id: str | None = None, step_id: str | None = None) -> int:
        """Retained transient bytes for the filter."""

        return self._transient.bytes_for(run_id=run_id, step_id=step_id)

    def clear_transient_frames(
        self, *, run_id: str | None = None, step_id: str | None = None
    ) -> int:
        """Discard matching in-memory frames and return the released count."""

        with self._lock:
            return self._transient.clear(run_id=run_id, step_id=step_id)

    # ---------------------------------------------------------- recovery/cleanup

    def recover(self, run_id: str | None = None) -> RecoveryReport:
        """Surface every unpaired intent as unresolved, then clean orphan state."""

        with self._lock:
            unresolved = self.unresolved_intents(run_id)
            newly_marked: list[str] = []
            already_marked: list[str] = []
            with self._transaction():
                for intent in unresolved:
                    step = self.get_step(intent.run_id, intent.step_id)
                    if step is not None and step.state is StepState.UNRESOLVED:
                        already_marked.append(intent.intent_id)
                        continue
                    now = self._clock()
                    self._connection.execute(
                        "UPDATE steps SET state = ?, updated_at_ms = ? "
                        "WHERE run_id = ? AND step_id = ?",
                        (
                            StepState.UNRESOLVED.value,
                            now,
                            intent.run_id,
                            intent.step_id,
                        ),
                    )
                    self._append_event_locked(
                        run_id=intent.run_id,
                        event_type=EventType.UNRESOLVED,
                        payload={
                            "intent_id": intent.intent_id,
                            "dispatch_id": intent.dispatch_id,
                            "reason": "interrupted_before_outcome",
                            "generation": intent.generation,
                        },
                        generation=intent.generation,
                        step_id=intent.step_id,
                    )
                    newly_marked.append(intent.intent_id)
            transient = self._transient.clear(run_id=run_id)
            temp_files = self._blob_store.cleanup_temp_files()
            missing = self._reconcile_blobs_locked()
            removed = self._gc_orphans_locked()
            return RecoveryReport(
                unresolved=tuple(unresolved),
                newly_marked=tuple(newly_marked),
                already_marked=tuple(already_marked),
                transient_frames_discarded=transient,
                temp_files_removed=temp_files,
                orphan_blobs_removed=removed,
                missing_artifact_ids=missing,
            )

    def cleanup_interrupted_commits(self) -> CleanupReport:
        """Discard in-memory frames and remove temp/orphan blobs safely."""

        with self._lock:
            transient = self._transient.clear()
            temp_files = self._blob_store.cleanup_temp_files()
            missing = self._reconcile_blobs_locked()
            removed = self._gc_orphans_locked()
            return CleanupReport(
                transient_frames_discarded=transient,
                temp_files_removed=temp_files,
                orphan_blobs_removed=removed,
                missing_artifact_ids=missing,
            )

    def reconcile_blobs(self) -> tuple[str, ...]:
        """Mark present artifacts whose blob vanished as explicitly missing."""

        with self._lock:
            return self._reconcile_blobs_locked()

    def gc_orphans(self) -> tuple[str, ...]:
        """Remove blobs not referenced by retained artifact metadata."""

        with self._lock:
            return self._gc_orphans_locked()

    # ----------------------------------------------------------------- deletion

    def delete_run(self, run_id: str) -> DeletionReport:
        """Delete a run's rows, owned references and now-unreachable blobs."""

        with self._lock:
            self._require_run_locked(run_id)
            with self._transaction():
                deleted_events = self._count_locked("events", run_id)
                deleted_steps = self._count_locked("steps", run_id)
                deleted_intents = self._count_locked("dispatch_intents", run_id)
                deleted_outcomes = self._count_locked("outcomes", run_id)
                deleted_acks = self._count_acks_locked(run_id)
                deleted_snapshots = self._count_locked("config_snapshots", run_id)
                deleted_experiments = self._count_locked("experiments", run_id)
                owned = self._owned_artifact_ids_locked(run_id)
                deleted_artifacts: list[str] = []
                retained_artifacts: list[str] = []
                for artifact_id in owned:
                    self._connection.execute(
                        """
                        DELETE FROM artifact_owners
                        WHERE artifact_id = ? AND (
                            source_run_id = ? OR (owner_type = 'run' AND owner_id = ?)
                        )
                        """,
                        (artifact_id, run_id, run_id),
                    )
                    remaining = self._owner_count_locked(artifact_id)
                    if remaining == 0:
                        self._connection.execute(
                            "DELETE FROM artifacts WHERE artifact_id = ?", (artifact_id,)
                        )
                        deleted_artifacts.append(artifact_id)
                    else:
                        retained_artifacts.append(artifact_id)
                derived: list[str] = []
                if deleted_artifacts:
                    placeholders = ",".join("?" for _ in deleted_artifacts)
                    rows = self._connection.execute(
                        f"SELECT artifact_id FROM artifacts WHERE "
                        f"derived_from_artifact_id IN ({placeholders})",
                        tuple(deleted_artifacts),
                    ).fetchall()
                    derived = sorted(_require_text(_row_dict(row), "artifact_id") for row in rows)
                self._connection.execute(
                    "INSERT OR IGNORE INTO purge_authorizations (run_id) VALUES (?)",
                    (run_id,),
                )
                self._connection.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
                self._connection.execute(
                    "DELETE FROM purge_authorizations WHERE run_id = ?", (run_id,)
                )
            reachable = self._reachable_shas_locked()
            removed = self._blob_store.gc(reachable)
            return DeletionReport(
                run_id=run_id,
                deleted_events=deleted_events,
                deleted_steps=deleted_steps,
                deleted_intents=deleted_intents,
                deleted_outcomes=deleted_outcomes,
                deleted_config_snapshots=deleted_snapshots,
                deleted_experiments=deleted_experiments,
                deleted_artifact_ids=tuple(sorted(deleted_artifacts)),
                retained_artifact_ids=tuple(sorted(retained_artifacts)),
                retained_derived_artifact_ids=tuple(derived),
                missing_artifact_ids=tuple(derived),
                removed_blob_shas=removed,
                retained_blob_shas=tuple(sorted(reachable)),
                deleted_acks=deleted_acks,
            )

    def preview_content_purge(self, sha256: str) -> PurgePreview:
        """Preview direct artifacts and every retained derivative that survives."""

        with self._lock:
            self._blob_store.path_for(sha256)  # validates the digest shape
            direct_rows = self._artifact_rows_for_sha_locked(sha256)
            direct_ids = tuple(
                sorted(_require_text(row, "artifact_id") for row in direct_rows)
            )
            owner_runs: set[str] = set()
            for artifact_id in direct_ids:
                owner_runs.update(self._owner_run_ids_locked(artifact_id))
            descendants = self._retained_descendants_locked(set(direct_ids), sha256)
            complete = not descendants
            if complete:
                note = "Purging this content removes every retained copy."
            else:
                note = (
                    "Content still persists in retained derivatives: "
                    f"{len(descendants)} artifact(s) must be reviewed before claiming "
                    "erasure."
                )
            return PurgePreview(
                sha256=sha256,
                blob_present=self._blob_store.has(sha256),
                artifact_ids=direct_ids,
                owner_run_ids=tuple(sorted(owner_runs)),
                retained_descendants=descendants,
                content_erasure_complete_if_executed=complete,
                note=note,
            )

    def execute_content_purge(self, sha256: str) -> PurgeResult:
        """Delete one content address and mark every artifact that named it purged."""

        with self._lock:
            preview = self.preview_content_purge(sha256)
            with self._transaction():
                blob_removed = self._blob_store.delete(sha256)
                self._connection.execute(
                    "UPDATE artifacts SET state = ?, has_content = 0 WHERE sha256 = ?",
                    (ArtifactState.PURGED.value, sha256),
                )
            return PurgeResult(
                sha256=sha256,
                blob_removed=blob_removed,
                purged_artifact_ids=preview.artifact_ids,
                affected_run_ids=preview.owner_run_ids,
                retained_descendants=preview.retained_descendants,
                content_erasure_complete=preview.content_erasure_complete_if_executed,
                note=preview.note,
            )

    # -------------------------------------------------------------- experiments

    def record_experiment(self, experiment: ExperimentRecord) -> ExperimentRecord:
        """Persist a minimal experiment row owned by M0·4's fuller manifest layer."""

        with self._lock:
            if experiment.run_id is not None:
                self._require_run_locked(experiment.run_id)
            now = self._clock()
            created = experiment.created_at_ms or now
            updated = experiment.updated_at_ms or created
            try:
                self._connection.execute(
                    """
                    INSERT INTO experiments (
                        experiment_id, run_id, status, manifest_json,
                        created_at_ms, updated_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        experiment.experiment_id,
                        experiment.run_id,
                        experiment.status,
                        _json_dump(dict(experiment.manifest)),
                        created,
                        updated,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise EvidenceStoreError(
                    f"experiment {experiment.experiment_id!r} already exists"
                ) from exc
            return replace(experiment, created_at_ms=created, updated_at_ms=updated)

    def list_experiments(self, run_id: str | None = None) -> list[ExperimentRecord]:
        """Experiment rows, optionally filtered by run."""

        with self._lock:
            if run_id is None:
                rows = self._connection.execute(
                    "SELECT * FROM experiments ORDER BY created_at_ms, experiment_id"
                ).fetchall()
            else:
                rows = self._connection.execute(
                    "SELECT * FROM experiments WHERE run_id = ? "
                    "ORDER BY created_at_ms, experiment_id",
                    (run_id,),
                ).fetchall()
            return [self._experiment_from_row(_row_dict(row)) for row in rows]

    # ------------------------------------------------------- export / safe import

    def export_manifest(self, run_id: str) -> dict[str, Any]:
        """Export a redacted manifest; blob bytes and raw paths never included."""

        from pip_core.store.export import export_run_manifest

        return export_run_manifest(self, run_id)

    def validate_manifest(self, manifest: Mapping[str, Any]) -> ManifestValidation:
        """Strictly validate a manifest without executing anything."""

        from pip_core.store.export import validate_manifest

        return validate_manifest(manifest)

    def import_manifest(
        self, manifest: Mapping[str, Any], *, run_id: str | None = None
    ) -> ImportReport:
        """Import a redacted manifest as inert metadata; never executes content."""

        from pip_core.store.export import normalize_event_data

        validation = self.validate_manifest(manifest)
        if not validation.valid:
            raise ManifestValidationError(validation.errors)
        run_data = cast(Mapping[str, Any], manifest["run"])
        target_run_id = run_id or f"run_import_{uuid.uuid4().hex[:12]}"
        with self._lock:
            if self._maybe_run_locked(target_run_id) is not None:
                raise DuplicateRunError(f"run {target_run_id!r} already exists")
            depth = RecordingDepth(str(run_data.get("recording_depth", "minimal")))
            now = self._clock()
            run = RunRecord(
                run_id=target_run_id,
                goal_id=(
                    None if run_data.get("goal_id") is None else str(run_data["goal_id"])
                ),
                goal_summary=None,
                mode=str(run_data.get("mode", "step")),
                profile_snapshot_id=(
                    None
                    if run_data.get("profile_snapshot_id") is None
                    else str(run_data["profile_snapshot_id"])
                ),
                model_id=(
                    None if run_data.get("model_id") is None else str(run_data["model_id"])
                ),
                provider=(
                    None if run_data.get("provider") is None else str(run_data["provider"])
                ),
                model_revision=(
                    None
                    if run_data.get("model_revision") is None
                    else str(run_data["model_revision"])
                ),
                app_build=(
                    None
                    if run_data.get("app_build") is None
                    else str(run_data["app_build"])
                ),
                recording_depth=depth,
                created_at_ms=now,
                updated_at_ms=now,
                terminal_status=RunStatus.IMPORTED.value,
                metadata={
                    "imported": True,
                    "manifest_version": str(manifest["manifest_version"]),
                },
            )
            with self._transaction():
                self._insert_run_row_locked(run)
                imported_steps = 0
                for raw_step in manifest.get("steps", []):
                    step_data = cast(Mapping[str, Any], raw_step)
                    self._connection.execute(
                        """
                        INSERT INTO steps (
                            run_id, step_id, step_index, generation, state,
                            observation_id, proposal_id, intent_id, dispatch_id,
                            created_at_ms, updated_at_ms, summary_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            target_run_id,
                            str(step_data["step_id"]),
                            int(step_data.get("step_index", imported_steps)),
                            int(step_data.get("generation", 0)),
                            str(step_data.get("state", StepState.OPEN.value)),
                            _optional_str(step_data.get("observation_id")),
                            _optional_str(step_data.get("proposal_id")),
                            None,
                            None,
                            now,
                            now,
                            _json_dump({"imported": True}),
                        ),
                    )
                    imported_steps += 1
                imported_events = 0
                for raw_event in manifest.get("events", []):
                    event = validate_json(
                        Event,
                        normalize_event_data(cast(Mapping[str, Any], raw_event)),
                    )
                    self._append_event_locked(
                        run_id=target_run_id,
                        event_type=event.event_type,
                        payload=event.payload,
                        step_id=(
                            None
                            if isinstance(event.step_id, AbsentField)
                            else event.step_id
                        ),
                        generation=event.generation,
                        timestamp_monotonic_ms=event.timestamp_monotonic_ms,
                        event_id=f"evt_imp_{uuid.uuid4().hex[:16]}",
                        explicit_seq=event.seq,
                    )
                    imported_events += 1
                validate_event_stream(self.events(target_run_id))
                imported_snapshots = 0
                skipped_snapshots = 0
                for raw_snapshot in manifest.get("config_snapshots", []):
                    try:
                        snapshot = validate_json(
                            ConfigSnapshot, cast(Mapping[str, Any], raw_snapshot)
                        )
                    except ValueError:
                        skipped_snapshots += 1
                        continue
                    self._insert_config_snapshot_locked(target_run_id, snapshot)
                    imported_snapshots += 1
                imported_artifacts = 0
                artifact_id_map: dict[str, str] = {}
                for raw_artifact in manifest.get("artifacts", []):
                    artifact_data = cast(Mapping[str, Any], raw_artifact)
                    raw_artifact_id = str(artifact_data["artifact_id"])
                    imported_artifact_id = f"imp_{uuid.uuid4().hex[:16]}"
                    artifact_id_map[raw_artifact_id] = imported_artifact_id
                    sha256 = str(artifact_data["sha256"])
                    raw_derived_from = _optional_str(
                        artifact_data.get("derived_from_artifact_id")
                    )
                    imported_derived_from = (
                        None
                        if raw_derived_from is None
                        else artifact_id_map.get(raw_derived_from)
                    )
                    metadata = dict(
                        cast(
                            Mapping[str, JsonValue],
                            artifact_data.get("metadata") or {},
                        )
                    )
                    if raw_derived_from is not None and imported_derived_from is None:
                        metadata["manifest_derived_from_artifact_id"] = raw_derived_from
                    cursor = self._connection.execute(
                        """
                        INSERT OR IGNORE INTO artifacts (
                            artifact_id, step_id, sha256, size_bytes, original_bytes,
                            retained_bytes, truncated, media_type, sensitivity,
                            state, has_content, created_at_ms,
                            derived_from_artifact_id, metadata_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                        """,
                        (
                            imported_artifact_id,
                            None,
                            sha256,
                            int(artifact_data.get("size_bytes", 0)),
                            int(artifact_data.get("original_bytes", 0)),
                            int(artifact_data.get("retained_bytes", 0)),
                            int(bool(artifact_data.get("truncated", False))),
                            str(
                                artifact_data.get(
                                    "media_type", "application/octet-stream"
                                )
                            ),
                            str(artifact_data.get("sensitivity", "metadata_only")),
                            ArtifactState.MISSING.value,
                            now,
                            imported_derived_from,
                            _json_dump(metadata),
                        ),
                    )
                    if cursor.rowcount != 0:
                        imported_artifacts += 1
                    self._insert_owner_locked(
                        imported_artifact_id,
                        owner_type="run",
                        owner_id=target_run_id,
                        relation=OwnerRelation.OWNER,
                        source_run_id=target_run_id,
                        derived_from_artifact_id=imported_derived_from,
                        created_at_ms=now,
                    )
                    if imported_derived_from is not None:
                        self._insert_owner_locked(
                            imported_artifact_id,
                            owner_type="run",
                            owner_id=target_run_id,
                            relation=OwnerRelation.DERIVED_FROM,
                            source_run_id=target_run_id,
                            derived_from_artifact_id=imported_derived_from,
                            created_at_ms=now,
                        )
            return ImportReport(
                run_id=target_run_id,
                imported_events=imported_events,
                imported_steps=imported_steps,
                imported_artifact_metadata=imported_artifacts,
                skipped_config_snapshots=skipped_snapshots,
                skipped_unresolved_intents=len(manifest.get("unresolved_intents", [])),
                validation=validation,
            )

    # ---------------------------------------------------------------- internals

    def _require_open(self) -> None:
        if self._closed:
            raise EvidenceStoreError("evidence store is closed")

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self._require_open()
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._connection.execute("ROLLBACK")
            raise
        else:
            self._connection.execute("COMMIT")

    def _maybe_run_locked(self, run_id: str) -> RunRecord | None:
        row = self._connection.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return None if row is None else self._run_from_row(_row_dict(row))

    def _require_run_locked(self, run_id: str) -> RunRecord:
        run = self._maybe_run_locked(run_id)
        if run is None:
            raise UnknownRunError(f"run {run_id!r} does not exist")
        return run

    def _policy_for(self, run: RunRecord) -> RecordingPolicy:
        return RecordingPolicy(
            depth=run.recording_depth,
            transient_capacity_bytes=self._transient_capacity_bytes,
            deep_byte_cap_bytes=self._deep_byte_cap_bytes,
        )

    def _ensure_step_locked(
        self,
        run_id: str,
        step_id: str,
        *,
        generation: int,
        summary: Mapping[str, JsonValue] | None,
    ) -> StepRecord:
        self._require_run_locked(run_id)
        existing = self.get_step(run_id, step_id)
        if existing is not None:
            return existing
        now = self._clock()
        row = self._connection.execute(
            "SELECT COALESCE(MAX(step_index), -1) + 1 AS next_index "
            "FROM steps WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        next_index = 0 if row is None else int(row["next_index"])
        self._connection.execute(
            """
            INSERT INTO steps (
                run_id, step_id, step_index, generation, state, created_at_ms,
                updated_at_ms, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                step_id,
                next_index,
                generation,
                StepState.OPEN.value,
                now,
                now,
                _json_dump(dict(summary or {})),
            ),
        )
        return self._require_step_locked(run_id, step_id)

    def _require_step_locked(self, run_id: str, step_id: str) -> StepRecord:
        step = self.get_step(run_id, step_id)
        if step is None:
            raise EvidenceStoreError(f"step {step_id!r} of run {run_id!r} is missing")
        return step

    def _reject_duplicate_intent_locked(self, intent: DispatchIntent) -> None:
        row = self._connection.execute(
            "SELECT intent_id FROM dispatch_intents WHERE intent_id = ?",
            (intent.intent_id,),
        ).fetchone()
        if row is not None:
            raise DuplicateDispatchError(f"intent {intent.intent_id!r} already exists")
        row = self._connection.execute(
            "SELECT intent_id FROM dispatch_intents WHERE dispatch_id = ?",
            (intent.dispatch_id,),
        ).fetchone()
        if row is not None:
            raise DuplicateDispatchError(
                f"dispatch_id {intent.dispatch_id!r} already has an intent; "
                "an uncertain action is never replayed as a new dispatch"
            )
        row = self._connection.execute(
            "SELECT intent_id FROM dispatch_intents "
            "WHERE run_id = ? AND step_id = ? AND generation = ?",
            (intent.run_id, intent.step_id, intent.generation),
        ).fetchone()
        if row is not None:
            raise DuplicateDispatchError(
                "this step/generation already recorded an intent"
            )

    def _append_event_locked(
        self,
        *,
        run_id: str,
        event_type: EventType | str,
        payload: Mapping[str, JsonValue] | None,
        step_id: str | None,
        generation: int,
        timestamp_monotonic_ms: int | None = None,
        event_id: str | None = None,
        explicit_seq: int | None = None,
    ) -> Event:
        run = self._require_run_locked(run_id)
        if isinstance(event_type, str) and not isinstance(event_type, EventType):
            try:
                event_type = EventType(event_type)
            except ValueError as exc:
                raise EvidenceStoreError(
                    f"unknown event_type {event_type!r}"
                ) from exc
        payload_dict = dict(payload or {})
        if run.recording_depth is RecordingDepth.MINIMAL:
            redacted, redactions = redact_json(payload_dict)
            payload_dict = cast(dict[str, JsonValue], redacted)
            if redactions:
                payload_dict["_redaction"] = {
                    "policy": "minimal",
                    "redacted_fields": redactions,
                }
        row = self._connection.execute(
            "SELECT COALESCE(MAX(seq), -1) + 1 AS next_seq FROM events WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        next_seq = 0 if row is None else int(row["next_seq"])
        if explicit_seq is not None and explicit_seq != next_seq:
            raise DuplicateEventError(
                f"run {run_id!r}: expected event seq {next_seq}, got {explicit_seq}"
            )
        seq = next_seq if explicit_seq is None else explicit_seq
        event = Event(
            event_id=event_id or f"evt_{uuid.uuid4().hex[:16]}",
            run_id=run_id,
            step_id=_absent_text() if step_id is None else step_id,
            generation=generation,
            seq=seq,
            timestamp_monotonic_ms=(
                self._clock() if timestamp_monotonic_ms is None else timestamp_monotonic_ms
            ),
            event_type=event_type,
            payload=payload_dict,
        )
        try:
            self._connection.execute(
                """
                INSERT INTO events (
                    run_id, seq, event_id, step_id, generation,
                    timestamp_monotonic_ms, event_type, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    event.seq,
                    event.event_id,
                    step_id,
                    event.generation,
                    event.timestamp_monotonic_ms,
                    event.event_type.value,
                    _json_dump(payload_dict),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise DuplicateEventError(
                f"event {event.event_id!r} or seq {seq} already exists"
            ) from exc
        return event

    def _event_from_row(self, row: Mapping[str, Any]) -> Event:
        step_id = _optional_text(row, "step_id")
        return Event(
            event_id=_require_text(row, "event_id"),
            run_id=_require_text(row, "run_id"),
            step_id=_absent_text() if step_id is None else step_id,
            generation=_require_int(row, "generation"),
            seq=_require_int(row, "seq"),
            timestamp_monotonic_ms=_require_int(row, "timestamp_monotonic_ms"),
            event_type=EventType(_require_text(row, "event_type")),
            payload=_json_mapping(_require_text(row, "payload_json"), field="event payload"),
        )

    def _run_from_row(self, row: Mapping[str, Any]) -> RunRecord:
        scope_data = json.loads(_require_text(row, "permission_scope_json"))
        if not isinstance(scope_data, list):
            raise EvidenceStoreError("permission_scope_json must decode to a list")
        return RunRecord(
            run_id=_require_text(row, "run_id"),
            goal_id=_optional_text(row, "goal_id"),
            goal_summary=_optional_text(row, "goal_summary"),
            mode=_require_text(row, "mode"),
            profile_snapshot_id=_optional_text(row, "profile_snapshot_id"),
            model_id=_optional_text(row, "model_id"),
            provider=_optional_text(row, "provider"),
            model_revision=_optional_text(row, "model_revision"),
            app_build=_optional_text(row, "app_build"),
            permission_scope=tuple(str(item) for item in scope_data),
            recording_depth=RecordingDepth(_require_text(row, "recording_depth")),
            parent_run_id=_optional_text(row, "parent_run_id"),
            parent_step_id=_optional_text(row, "parent_step_id"),
            created_at_ms=_require_int(row, "created_at_ms"),
            updated_at_ms=_require_int(row, "updated_at_ms"),
            terminal_status=_require_text(row, "terminal_status"),
            terminal_reason=_optional_text(row, "terminal_reason"),
            metadata=_json_mapping(_require_text(row, "metadata_json"), field="run metadata"),
        )

    def _step_from_row(self, row: Mapping[str, Any]) -> StepRecord:
        return StepRecord(
            run_id=_require_text(row, "run_id"),
            step_id=_require_text(row, "step_id"),
            step_index=_require_int(row, "step_index"),
            generation=_require_int(row, "generation"),
            state=StepState(_require_text(row, "state")),
            observation_id=_optional_text(row, "observation_id"),
            proposal_id=_optional_text(row, "proposal_id"),
            intent_id=_optional_text(row, "intent_id"),
            dispatch_id=_optional_text(row, "dispatch_id"),
            created_at_ms=_require_int(row, "created_at_ms"),
            updated_at_ms=_require_int(row, "updated_at_ms"),
            summary=_json_mapping(_require_text(row, "summary_json"), field="step summary"),
        )

    def _intent_summary(self, intent: DispatchIntent) -> dict[str, JsonValue]:
        return {
            "action_type": intent.proposal.action_type.value,
            "dispatch_id": intent.dispatch_id,
            "proposal_id": intent.proposal.proposal_id,
            "generation": intent.generation,
            "target_hash": intent.target_hash,
            "payload_hash": intent.payload_hash,
            "observation_id": intent.proposal.observation_id,
        }

    def _intent_round_trips(self, intent_json: str) -> bool:
        try:
            DispatchIntent.model_validate_json(intent_json)
        except ValueError:
            return False
        return True

    def _intent_from_row(self, row: Mapping[str, Any]) -> UnresolvedIntent:
        full = _require_bool(row, "intent_full")
        intent_json = _require_text(row, "intent_json")
        intent: DispatchIntent | None = None
        absent_reason: AbsentReason | None = None
        if full:
            try:
                intent = DispatchIntent.model_validate_json(intent_json)
            except ValueError:
                absent_reason = AbsentReason.MISSING_ARTIFACT
        else:
            absent_reason = AbsentReason.REDACTED_BY_POLICY
        action_value = _optional_text(row, "action_type")
        return UnresolvedIntent(
            run_id=_require_text(row, "run_id"),
            step_id=_require_text(row, "step_id"),
            intent_id=_require_text(row, "intent_id"),
            dispatch_id=_require_text(row, "dispatch_id"),
            generation=_require_int(row, "generation"),
            proposal_id=_require_text(row, "proposal_id"),
            action_type=None if action_value is None else ActionType(action_value),
            target_hash=_require_text(row, "target_hash"),
            payload_hash=_require_text(row, "payload_hash"),
            created_at_ms=_require_int(row, "created_at_ms"),
            intent=intent,
            redacted=not full,
            absent_reason=absent_reason,
            summary=_json_mapping(
                _require_text(row, "summary_json"), field="intent summary"
            ),
        )

    def _require_intent_locked(self, intent_id: str) -> UnresolvedIntent:
        row = self._connection.execute(
            "SELECT * FROM dispatch_intents WHERE intent_id = ?", (intent_id,)
        ).fetchone()
        if row is None:
            raise EvidenceStoreError(f"intent {intent_id!r} is missing")
        return self._intent_from_row(_row_dict(row))

    def _pair_intent_locked(self, outcome: Outcome) -> dict[str, Any] | None:
        dispatch_id = (
            None if isinstance(outcome.dispatch_id, AbsentField) else outcome.dispatch_id
        )
        if dispatch_id is not None:
            row = self._connection.execute(
                "SELECT * FROM dispatch_intents WHERE dispatch_id = ?", (dispatch_id,)
            ).fetchone()
            if row is None:
                raise UnknownDispatchOutcomeError(
                    f"outcome references dispatch_id {dispatch_id!r} with no recorded intent"
                )
            return _row_dict(row)
        row = self._connection.execute(
            """
            SELECT i.* FROM dispatch_intents AS i
            LEFT JOIN outcomes AS o ON o.intent_id = i.intent_id
            WHERE i.run_id = ? AND i.step_id = ? AND o.outcome_id IS NULL
            ORDER BY i.created_at_ms DESC, i.intent_id DESC LIMIT 1
            """,
            (outcome.run_id, outcome.step_id),
        ).fetchone()
        return None if row is None else _row_dict(row)

    def _insert_run_row_locked(self, run: RunRecord) -> None:
        self._connection.execute(
            """
            INSERT INTO runs (
                run_id, goal_id, goal_summary, mode, profile_snapshot_id, model_id,
                provider, model_revision, app_build, permission_scope_json,
                recording_depth, parent_run_id, parent_step_id, created_at_ms,
                updated_at_ms, terminal_status, terminal_reason, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run.run_id,
                run.goal_id,
                run.goal_summary,
                run.mode,
                run.profile_snapshot_id,
                run.model_id,
                run.provider,
                run.model_revision,
                run.app_build,
                _json_dump(list(run.permission_scope)),
                run.recording_depth.value,
                run.parent_run_id,
                run.parent_step_id,
                run.created_at_ms,
                run.updated_at_ms,
                run.terminal_status,
                run.terminal_reason,
                _json_dump(dict(run.metadata)),
            ),
        )

    def _insert_config_snapshot_locked(self, run_id: str, snapshot: ConfigSnapshot) -> None:
        try:
            self._connection.execute(
                """
                INSERT INTO config_snapshots (
                    snapshot_id, run_id, created_at_ms, catalog_version,
                    profile_id, snapshot_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.snapshot_id,
                    run_id,
                    snapshot.created_at_monotonic_ms,
                    snapshot.catalog_version,
                    (
                        None
                        if isinstance(snapshot.profile_id, AbsentField)
                        else snapshot.profile_id
                    ),
                    snapshot.model_dump_json(),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise EvidenceStoreError(
                f"config snapshot {snapshot.snapshot_id!r} already exists"
            ) from exc

    def _redacted_metadata(
        self, run: RunRecord, metadata: Mapping[str, JsonValue] | None
    ) -> dict[str, JsonValue]:
        metadata_dict = {str(key): value for key, value in (metadata or {}).items()}
        if run.recording_depth is RecordingDepth.MINIMAL:
            redacted, count = redact_json(metadata_dict)
            metadata_dict = cast(dict[str, JsonValue], redacted)
            if count:
                metadata_dict["_redaction"] = {
                    "policy": "minimal",
                    "redacted_fields": count,
                }
        return metadata_dict

    def _insert_owner_locked(
        self,
        artifact_id: str,
        *,
        owner_type: str,
        owner_id: str,
        relation: OwnerRelation,
        source_run_id: str | None,
        derived_from_artifact_id: str | None,
        created_at_ms: int,
    ) -> None:
        self._connection.execute(
            """
            INSERT OR IGNORE INTO artifact_owners (
                artifact_id, owner_type, owner_id, relation, source_run_id,
                derived_from_artifact_id, created_at_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                artifact_id,
                owner_type,
                owner_id,
                relation.value,
                source_run_id,
                derived_from_artifact_id,
                created_at_ms,
            ),
        )

    def _artifact_row_locked(self, artifact_id: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
        ).fetchone()
        return None if row is None else _row_dict(row)

    def _require_artifact_locked(self, artifact_id: str) -> StoredArtifact:
        row = self._artifact_row_locked(artifact_id)
        if row is None:
            raise EvidenceStoreError(f"artifact {artifact_id!r} is missing")
        return self._artifact_from_row(row)

    def _artifact_from_row(self, row: Mapping[str, Any]) -> StoredArtifact:
        artifact_id = _require_text(row, "artifact_id")
        return StoredArtifact(
            artifact_id=artifact_id,
            sha256=_require_text(row, "sha256"),
            step_id=_optional_text(row, "step_id"),
            size_bytes=_require_int(row, "size_bytes"),
            original_bytes=_require_int(row, "original_bytes"),
            retained_bytes=_require_int(row, "retained_bytes"),
            truncated=_require_bool(row, "truncated"),
            media_type=_require_text(row, "media_type"),
            sensitivity=ArtifactSensitivity(_require_text(row, "sensitivity")),
            state=ArtifactState(_require_text(row, "state")),
            has_content=_require_bool(row, "has_content"),
            created_at_ms=_require_int(row, "created_at_ms"),
            owner_run_ids=self._owner_run_ids_locked(artifact_id),
            derived_from_artifact_id=_optional_text(row, "derived_from_artifact_id"),
            metadata=_json_mapping(
                _require_text(row, "metadata_json"), field="artifact metadata"
            ),
        )

    def _owner_from_row(self, row: Mapping[str, Any]) -> ArtifactOwner:
        return ArtifactOwner(
            artifact_id=_require_text(row, "artifact_id"),
            owner_type=_require_text(row, "owner_type"),
            owner_id=_require_text(row, "owner_id"),
            relation=OwnerRelation(_require_text(row, "relation")),
            source_run_id=_optional_text(row, "source_run_id"),
            derived_from_artifact_id=_optional_text(row, "derived_from_artifact_id"),
            created_at_ms=_require_int(row, "created_at_ms"),
        )

    def _owner_run_ids_locked(self, artifact_id: str) -> tuple[str, ...]:
        rows = self._connection.execute(
            """
            SELECT DISTINCT owner_id FROM artifact_owners
            WHERE artifact_id = ? AND owner_type = 'run' AND relation = 'owner'
            ORDER BY owner_id
            """,
            (artifact_id,),
        ).fetchall()
        return tuple(_require_text(_row_dict(row), "owner_id") for row in rows)

    def _owner_count_locked(self, artifact_id: str) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) AS total FROM artifact_owners WHERE artifact_id = ?",
            (artifact_id,),
        ).fetchone()
        return 0 if row is None else int(row["total"])

    def _owned_artifact_ids_locked(self, run_id: str) -> tuple[str, ...]:
        rows = self._connection.execute(
            """
            SELECT DISTINCT artifact_id FROM artifact_owners
            WHERE source_run_id = ? OR (owner_type = 'run' AND owner_id = ?)
            ORDER BY artifact_id
            """,
            (run_id, run_id),
        ).fetchall()
        return tuple(_require_text(_row_dict(row), "artifact_id") for row in rows)

    def _artifact_rows_for_sha_locked(self, sha256: str) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT * FROM artifacts WHERE sha256 = ? ORDER BY artifact_id",
            (sha256,),
        ).fetchall()
        return [_row_dict(row) for row in rows]

    def _retained_descendants_locked(
        self, direct_ids: set[str], sha256: str
    ) -> tuple[RetainedArtifact, ...]:
        rows = self._connection.execute(
            "SELECT artifact_id, derived_from_artifact_id FROM artifact_owners "
            "WHERE derived_from_artifact_id IS NOT NULL"
        ).fetchall()
        children: dict[str, set[str]] = {}
        for row in rows:
            data = _row_dict(row)
            parent = _require_text(data, "derived_from_artifact_id")
            child = _require_text(data, "artifact_id")
            children.setdefault(parent, set()).add(child)
        chain: dict[str, tuple[str, ...]] = {
            artifact_id: (artifact_id,) for artifact_id in direct_ids
        }
        frontier = sorted(direct_ids)
        found: dict[str, tuple[str, ...]] = {}
        while frontier:
            parent = frontier.pop(0)
            for child in sorted(children.get(parent, ())):
                if child in chain:
                    continue
                child_chain = chain[parent] + (child,)
                chain[child] = child_chain
                frontier.append(child)
                if child in direct_ids:
                    continue
                row = self._artifact_row_locked(child)
                if row is None:
                    continue
                if _require_text(row, "sha256") == sha256:
                    continue
                if ArtifactState(_require_text(row, "state")) is not ArtifactState.PRESENT:
                    continue
                found[child] = child_chain
        retained: list[RetainedArtifact] = []
        for artifact_id in sorted(found):
            row = self._artifact_row_locked(artifact_id)
            if row is None:  # pragma: no cover - defensive
                continue
            retained.append(
                RetainedArtifact(
                    artifact_id=artifact_id,
                    run_ids=self._owner_run_ids_locked(artifact_id),
                    media_type=_require_text(row, "media_type"),
                    derivation_chain=found[artifact_id],
                )
            )
        return tuple(retained)

    def _reachable_shas_locked(self) -> set[str]:
        rows = self._connection.execute(
            "SELECT DISTINCT sha256 FROM artifacts WHERE state = ? AND has_content = 1",
            (ArtifactState.PRESENT.value,),
        ).fetchall()
        return {_require_text(_row_dict(row), "sha256") for row in rows}

    def _reconcile_blobs_locked(self) -> tuple[str, ...]:
        rows = self._connection.execute(
            "SELECT artifact_id, sha256 FROM artifacts "
            "WHERE state = ? AND has_content = 1 ORDER BY artifact_id",
            (ArtifactState.PRESENT.value,),
        ).fetchall()
        missing: list[str] = []
        for row in rows:
            data = _row_dict(row)
            artifact_id = _require_text(data, "artifact_id")
            sha256 = _require_text(data, "sha256")
            if self._blob_store.has(sha256):
                continue
            self._connection.execute(
                "UPDATE artifacts SET state = ?, has_content = 0 WHERE artifact_id = ?",
                (ArtifactState.MISSING.value, artifact_id),
            )
            missing.append(artifact_id)
        return tuple(missing)

    def _gc_orphans_locked(self) -> tuple[str, ...]:
        return self._blob_store.gc(self._reachable_shas_locked())

    def _count_locked(self, table: str, run_id: str) -> int:
        row = self._connection.execute(
            f"SELECT COUNT(*) AS total FROM {table} WHERE run_id = ?", (run_id,)
        ).fetchone()
        return 0 if row is None else int(row["total"])

    def _count_acks_locked(self, run_id: str) -> int:
        row = self._connection.execute(
            """
            SELECT COUNT(*) AS total FROM dispatch_acks AS a
            JOIN dispatch_intents AS i ON i.dispatch_id = a.dispatch_id
            WHERE i.run_id = ?
            """,
            (run_id,),
        ).fetchone()
        return 0 if row is None else int(row["total"])

    def _experiment_from_row(self, row: Mapping[str, Any]) -> ExperimentRecord:
        return ExperimentRecord(
            experiment_id=_require_text(row, "experiment_id"),
            status=_require_text(row, "status"),
            manifest=_json_mapping(
                _require_text(row, "manifest_json"), field="experiment manifest"
            ),
            created_at_ms=_require_int(row, "created_at_ms"),
            updated_at_ms=_require_int(row, "updated_at_ms"),
            run_id=_optional_text(row, "run_id"),
        )


def _outcome_evidence_json(outcome: Outcome, depth: RecordingDepth) -> str:
    """Serialize an outcome, redacting verifier/human text only under Minimal.

    Redaction replaces text with an ``AbsentField``-shaped marker, so the stored
    JSON remains a valid :class:`~pip_core.schemas.Outcome` for a later reader.
    """

    dumped: Any = outcome.model_dump(mode="json")
    if depth is RecordingDepth.MINIMAL:
        dumped, _count = redact_json(dumped)
    return _json_dump(dumped)


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


__all__ = [
    "MAX_ARTIFACT_BYTES",
    "EvidenceStore",
    "monotonic_ms",
]
