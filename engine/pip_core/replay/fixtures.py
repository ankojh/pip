"""Deterministic replay fixture published for M1·1 and M0·4 consumers.

The fixture contains only stable, semantic fields: it never embeds pixels, blob
bytes, absolute storage paths, wall-clock timestamps, or a Python object. Frames
that are unavailable carry an explicit ``absent_reason`` so a consumer cannot
mistake a pruned capture for a valid replay image.

Commit the resulting JSON as a test golden; the fixture version changes only when
the consumer contract changes.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from pip_core.schemas import AbsentField

if TYPE_CHECKING:
    from pip_core.replay.reader import EventReader, ReplayFrame

REPLAY_FIXTURE_VERSION = "1.0"


def build_replay_fixture(reader: EventReader, run_id: str) -> dict[str, Any]:
    """Build the deterministic replay fixture for one run."""

    run = reader.run(run_id)
    steps = reader.step_summaries(run_id)
    events = reader.events(run_id)
    frames = reader.replay_frames(run_id)
    unresolved = reader.unresolved_intents(run_id)
    return {
        "fixture_version": REPLAY_FIXTURE_VERSION,
        "run": {
            "run_id": run.run_id,
            "mode": run.mode,
            "recording_depth": run.recording_depth.value,
            "terminal_status": run.terminal_status,
            "parent_run_id": run.parent_run_id,
            "parent_step_id": run.parent_step_id,
            "created_at_ms": run.created_at_ms,
            "updated_at_ms": run.updated_at_ms,
        },
        "steps": [
            {
                "step_id": step.step_id,
                "step_index": step.step_index,
                "generation": step.generation,
                "state": step.state.value,
                "observation_id": step.observation_id,
                "proposal_id": step.proposal_id,
                "dispatch_id": step.dispatch_id,
                "intent_available": step.intent_available,
                "outcome_available": step.outcome_available,
                "unresolved": step.unresolved,
                "intent_redacted": step.intent_redacted,
                "outcome_verdict": (
                    None if step.outcome_verdict is None else step.outcome_verdict.value
                ),
            }
            for step in steps
        ],
        "events": [
            {
                "seq": event.seq,
                "event_type": event.event_type.value,
                "step_id": (
                    None if isinstance(event.step_id, AbsentField) else event.step_id
                ),
                "generation": event.generation,
            }
            for event in events
        ],
        "frames": [_frame_payload(frame) for frame in frames],
        "unresolved_intents": [
            {
                "intent_id": intent.intent_id,
                "dispatch_id": intent.dispatch_id,
                "step_id": intent.step_id,
                "generation": intent.generation,
                "action_type": (
                    None if intent.action_type is None else intent.action_type.value
                ),
                "redacted": intent.redacted,
                "absent_reason": (
                    None if intent.absent_reason is None else intent.absent_reason.value
                ),
            }
            for intent in unresolved
        ],
        "counts": {
            "steps": len(steps),
            "events": len(events),
            "frames": len(frames),
            "frames_absent": sum(1 for frame in frames if frame.artifact is None),
            "unresolved_intents": len(unresolved),
        },
    }


def replay_fixture_json(reader: EventReader, run_id: str) -> str:
    """Canonical JSON for golden comparison (sorted keys, stable separators)."""

    return json.dumps(
        build_replay_fixture(reader, run_id),
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
    )


def _frame_payload(frame: ReplayFrame) -> dict[str, Any]:
    return {
        "step_id": frame.step_id,
        "observation_id": frame.observation_id,
        "observation_hash": frame.observation_hash,
        "event_seq": frame.event_seq,
        "captured_at_monotonic_ms": frame.captured_at_monotonic_ms,
        "artifact": (
            None
            if frame.artifact is None
            else {
                "artifact_id": frame.artifact.artifact_id,
                "sha256": frame.artifact.sha256,
                "size_bytes": frame.artifact.size_bytes,
                "media_type": frame.artifact.media_type,
            }
        ),
        "absent_reason": (
            None if frame.absent_reason is None else frame.absent_reason.value
        ),
        "detail": frame.detail,
    }


__all__ = ["REPLAY_FIXTURE_VERSION", "build_replay_fixture", "replay_fixture_json"]
