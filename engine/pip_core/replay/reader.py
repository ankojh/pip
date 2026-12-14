"""Ordered event and replay readers for the local evidence store (M0·3).

The reader is the stable contract downstream M1·1 renders and M0·4 consumes:

* events are returned in per-run ``seq`` order, never sorted by wall clock;
* every step exposes whether an intent and outcome are available;
* a replay frame either names a retained artifact or carries an explicit
  :class:`~pip_core.schemas.AbsentReason` (``pruned``, ``redacted_by_policy``,
  ``not_exposed``, ``missing_artifact``) instead of inventing pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ArtifactRef,
    DispatchIntent,
    Event,
    EventType,
    Outcome,
    OutcomeVerdict,
)
from pip_core.store import (
    ArtifactState,
    EvidenceStore,
    RecordingDepth,
    RunRecord,
    StepState,
    StoredArtifact,
    UnknownRunError,
    UnresolvedIntent,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping


@dataclass(frozen=True)
class StepSummary:
    """One step plus the availability of its two-phase action evidence."""

    run_id: str
    step_id: str
    step_index: int
    generation: int
    state: StepState
    observation_id: str | None
    proposal_id: str | None
    dispatch_id: str | None
    intent_available: bool
    outcome_available: bool
    unresolved: bool
    intent_redacted: bool
    outcome_verdict: OutcomeVerdict | None


@dataclass(frozen=True)
class IntentAvailability:
    """Intent/outcome pairing for one step, with an explicit absence reason."""

    step_id: str
    intent: DispatchIntent | None
    outcome: Outcome | None
    unresolved: bool
    redacted: bool
    absent_reason: AbsentReason | None
    summary: str | None = None


@dataclass(frozen=True)
class ReplayFrame:
    """A redacted observation frame reference, or an honest absence reason."""

    step_id: str
    observation_id: str | None
    observation_hash: str | None
    event_seq: int | None
    captured_at_monotonic_ms: int | None
    artifact: ArtifactRef | None
    absent_reason: AbsentReason | None
    detail: str


class EventReader:
    """Stable ordered reads over one :class:`EvidenceStore`."""

    def __init__(self, store: EvidenceStore) -> None:
        self._store = store

    @property
    def store(self) -> EvidenceStore:
        """Underlying evidence store."""

        return self._store

    def run(self, run_id: str) -> RunRecord:
        """Load run metadata, failing loudly when the run is unknown."""

        run = self._store.get_run(run_id)
        if run is None:
            raise UnknownRunError(f"run {run_id!r} does not exist")
        return run

    def events(self, run_id: str) -> list[Event]:
        """Every event in strict per-run sequence order."""

        return self._store.events(run_id)

    def iter_events(self, run_id: str) -> Iterator[Event]:
        """Iterate events in strict per-run sequence order."""

        yield from self._store.iter_events(run_id)

    def event_page(
        self, run_id: str, *, after_seq: int | None = None, limit: int = 100
    ) -> list[Event]:
        """Bounded ordered event page for Swift/UI consumption."""

        return self._store.event_page(run_id, after_seq=after_seq, limit=limit)

    def step_summaries(self, run_id: str) -> list[StepSummary]:
        """Step summaries ordered by step index."""

        summaries: list[StepSummary] = []
        for step in self._store.list_steps(run_id):
            intent = self._store.get_intent_for_step(run_id, step.step_id)
            outcome = self._store.get_outcome_for_step(run_id, step.step_id)
            summaries.append(
                StepSummary(
                    run_id=run_id,
                    step_id=step.step_id,
                    step_index=step.step_index,
                    generation=step.generation,
                    state=step.state,
                    observation_id=step.observation_id,
                    proposal_id=step.proposal_id,
                    dispatch_id=step.dispatch_id,
                    intent_available=intent is not None,
                    outcome_available=outcome is not None,
                    unresolved=(
                        step.state is StepState.UNRESOLVED
                        or (intent is not None and outcome is None)
                    ),
                    intent_redacted=bool(intent is not None and intent.redacted),
                    outcome_verdict=None if outcome is None else outcome.verdict,
                )
            )
        return summaries

    def intent_availability(self, run_id: str, step_id: str) -> IntentAvailability:
        """Intent/outcome availability for one step, including absence reasons."""

        intent = self._store.get_intent_for_step(run_id, step_id)
        outcome = self._store.get_outcome_for_step(run_id, step_id)
        if intent is None and outcome is None:
            reason: AbsentReason | None = AbsentReason.NOT_APPLICABLE
        elif intent is not None and intent.redacted:
            reason = AbsentReason.REDACTED_BY_POLICY
        elif intent is not None and outcome is None:
            reason = AbsentReason.NOT_EXPOSED
        else:
            reason = None
        return IntentAvailability(
            step_id=step_id,
            intent=None if intent is None else intent.intent,
            outcome=outcome,
            unresolved=intent is not None and outcome is None,
            redacted=bool(intent is not None and intent.redacted),
            absent_reason=reason,
            summary=None if intent is None else str(intent.action_type),
        )

    def unresolved_intents(self, run_id: str | None = None) -> list[UnresolvedIntent]:
        """Intents that never received a matching outcome."""

        return self._store.unresolved_intents(run_id)

    def replay_frames(self, run_id: str) -> list[ReplayFrame]:
        """One redacted frame reference per step, with explicit absence reasons."""

        run = self.run(run_id)
        events_by_step: dict[str, list[Event]] = {}
        for event in self._store.events(run_id):
            if event.event_type is not EventType.OBSERVATION_CAPTURED:
                continue
            if isinstance(event.step_id, AbsentField):
                continue
            events_by_step.setdefault(event.step_id, []).append(event)
        frames: list[ReplayFrame] = []
        for step in self._store.list_steps(run_id):
            observation_events = events_by_step.get(step.step_id, [])
            artifacts = self._store.artifacts_for_step(run_id, step.step_id)
            frame_artifact = _pick_frame_artifact(artifacts)
            observation_event = observation_events[-1] if observation_events else None
            event_payload = {} if observation_event is None else observation_event.payload
            observation_id = _payload_text(event_payload, "observation_id") or step.observation_id
            observation_hash = _payload_text(event_payload, "observation_hash")
            captured_at = _payload_int(event_payload, "captured_at_monotonic_ms")
            if frame_artifact is not None:
                ref = self._store.artifact_ref(frame_artifact.artifact_id)
                if ref.missing_reason is None:
                    frames.append(
                        ReplayFrame(
                            step_id=step.step_id,
                            observation_id=observation_id,
                            observation_hash=observation_hash,
                            event_seq=(
                                None if observation_event is None else observation_event.seq
                            ),
                            captured_at_monotonic_ms=captured_at,
                            artifact=ref,
                            absent_reason=None,
                            detail="retained artifact",
                        )
                    )
                    continue
                frames.append(
                    ReplayFrame(
                        step_id=step.step_id,
                        observation_id=observation_id,
                        observation_hash=observation_hash,
                        event_seq=(
                            None if observation_event is None else observation_event.seq
                        ),
                        captured_at_monotonic_ms=captured_at,
                        artifact=None,
                        absent_reason=_artifact_absent_reason(frame_artifact),
                        detail=f"artifact {frame_artifact.artifact_id} is unavailable",
                    )
                )
                continue
            if observation_event is None:
                reason = AbsentReason.NOT_APPLICABLE
                detail = "no observation event was recorded for this step"
            elif run.recording_depth is RecordingDepth.MINIMAL:
                reason = AbsentReason.PRUNED
                detail = "Minimal recording discarded transient frames after verification"
            else:
                reason = AbsentReason.NOT_EXPOSED
                detail = "no retained observation artifact for this step"
            frames.append(
                ReplayFrame(
                    step_id=step.step_id,
                    observation_id=observation_id,
                    observation_hash=observation_hash,
                    event_seq=None if observation_event is None else observation_event.seq,
                    captured_at_monotonic_ms=captured_at,
                    artifact=None,
                    absent_reason=reason,
                    detail=detail,
                )
            )
        return frames

    def replay_fixture(self, run_id: str) -> dict[str, object]:
        """Deterministic replay fixture consumed by M1·1/M0·4 tests."""

        from pip_core.replay.fixtures import build_replay_fixture

        return build_replay_fixture(self, run_id)


class ReplayReader(EventReader):
    """Named replay reader; adds a ``frames`` convenience alias."""

    def frames(self, run_id: str) -> list[ReplayFrame]:
        """Alias for :meth:`EventReader.replay_frames`."""

        return self.replay_frames(run_id)


def _pick_frame_artifact(artifacts: list[StoredArtifact]) -> StoredArtifact | None:
    candidates = [
        artifact
        for artifact in artifacts
        if artifact.media_type.startswith("image/")
        or artifact.metadata.get("kind") in {"observation_frame", "capture", "frame"}
    ]
    if not candidates:
        return None
    return sorted(
        candidates, key=lambda artifact: (artifact.created_at_ms, artifact.artifact_id)
    )[-1]


def _artifact_absent_reason(artifact: StoredArtifact) -> AbsentReason:
    override = artifact.metadata.get("absent_reason")
    if isinstance(override, str):
        try:
            return AbsentReason(override)
        except ValueError:
            pass
    if artifact.state is ArtifactState.PURGED:
        return AbsentReason.PRUNED
    if artifact.state is ArtifactState.MISSING:
        return AbsentReason.MISSING_ARTIFACT
    if not artifact.has_content:
        return AbsentReason.NOT_EXPOSED
    return AbsentReason.MISSING_ARTIFACT


def _payload_text(payload: Mapping[str, object], key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) else None


def _payload_int(payload: Mapping[str, object], key: str) -> int | None:
    value = payload.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


__all__ = [
    "EventReader",
    "IntentAvailability",
    "ReplayFrame",
    "ReplayReader",
    "StepSummary",
]
