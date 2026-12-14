"""Redacted manifest export and strict non-executing import validation.

Export never reads blob bytes and never writes a private storage path: it emits
metadata plus content digests. Validation treats a manifest as untrusted data —
it may include hooks, code or permission requests only by being *rejected*, never
by being executed. :meth:`EvidenceStore.import_manifest` only stores inert
metadata and events.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pip_core.schemas import (
    AbsentField,
    ConfigSnapshot,
    Event,
    EventType,
)
from pip_core.schemas.jsonio import validate_json
from pip_core.store.depth import ArtifactSensitivity
from pip_core.store.models import ManifestValidation, StepState, StoredArtifact
from pip_core.store.redaction import SENSITIVE_KEYS, count_sensitive_keys, redact_json

if TYPE_CHECKING:
    from pip_core.store.evidence import EvidenceStore

MANIFEST_VERSION = "1.0"
SUPPORTED_MANIFEST_VERSIONS = frozenset({MANIFEST_VERSION})

TOP_LEVEL_KEYS = frozenset(
    {
        "manifest_version",
        "schema_version",
        "run",
        "steps",
        "events",
        "config_snapshots",
        "artifacts",
        "unresolved_intents",
        "redaction",
    }
)
"""Every accepted top-level manifest key; unknown keys fail closed."""

EXECUTABLE_KEYS = frozenset(
    {
        "approval_grant",
        "code",
        "command",
        "commands",
        "eval",
        "exec",
        "execute",
        "hook_code",
        "hooks",
        "permission",
        "permissions",
        "python",
        "python_code",
        "script",
        "shell",
        "shell_command",
        "source_code",
        "subprocess",
    }
)
"""Keys that must never appear in an imported manifest, even as inert strings."""

LOCAL_PATH_KEYS = frozenset(
    {
        "blob_bytes",
        "blob_path",
        "file_path",
        "local_path",
        "raw_bytes",
        "storage_uri",
    }
)
"""Private payload/path keys that a redacted manifest may never carry."""

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def export_run_manifest(store: EvidenceStore, run_id: str) -> dict[str, Any]:
    """Build a redacted, JSON-safe manifest for one run."""

    run = store.get_run(run_id)
    if run is None:
        raise ValueError(f"run {run_id!r} does not exist")
    redaction_count = 0
    run_metadata, count = redact_json(dict(run.metadata))
    redaction_count += count
    goal_summary_redacted = run.goal_summary is not None
    if goal_summary_redacted:
        redaction_count += 1
    run_payload: dict[str, Any] = {
        "run_id": run.run_id,
        "goal_id": run.goal_id,
        "goal_summary": None,
        "goal_summary_redacted": goal_summary_redacted,
        "mode": run.mode,
        "profile_snapshot_id": run.profile_snapshot_id,
        "model_id": run.model_id,
        "provider": run.provider,
        "model_revision": run.model_revision,
        "app_build": run.app_build,
        "permission_scope": list(run.permission_scope),
        "recording_depth": run.recording_depth.value,
        "parent_run_id": run.parent_run_id,
        "parent_step_id": run.parent_step_id,
        "created_at_ms": run.created_at_ms,
        "updated_at_ms": run.updated_at_ms,
        "terminal_status": run.terminal_status,
        "terminal_reason": None,
        "terminal_reason_redacted": run.terminal_reason is not None,
        "metadata": run_metadata,
    }
    if run.terminal_reason is not None:
        redaction_count += 1
    steps_payload: list[dict[str, Any]] = []
    for step in store.list_steps(run_id):
        summary, count = redact_json(dict(step.summary))
        redaction_count += count
        steps_payload.append(
            {
                "step_id": step.step_id,
                "step_index": step.step_index,
                "generation": step.generation,
                "state": step.state.value,
                "observation_id": step.observation_id,
                "proposal_id": step.proposal_id,
                "intent_id": step.intent_id,
                "dispatch_id": step.dispatch_id,
                "created_at_ms": step.created_at_ms,
                "updated_at_ms": step.updated_at_ms,
                "summary": summary,
            }
        )
    events_payload: list[dict[str, Any]] = []
    for event in store.events(run_id):
        payload, count = redact_json(dict(event.payload))
        redaction_count += count
        events_payload.append(
            {
                "schema_version": event.schema_version,
                "event_id": event.event_id,
                "run_id": event.run_id,
                "step_id": (
                    None if isinstance(event.step_id, AbsentField) else event.step_id
                ),
                "generation": event.generation,
                "seq": event.seq,
                "timestamp_monotonic_ms": event.timestamp_monotonic_ms,
                "event_type": event.event_type.value,
                "payload": payload,
            }
        )
    snapshots_payload: list[dict[str, Any]] = []
    for snapshot in store.get_config_snapshots(run_id):
        snapshots_payload.append(_redacted_snapshot(snapshot))
    artifacts_payload: list[dict[str, Any]] = []
    for artifact in store.artifacts_for_run(run_id):
        artifacts_payload.append(_artifact_payload(artifact))
    unresolved_payload: list[dict[str, Any]] = []
    for intent in store.unresolved_intents(run_id):
        summary, count = redact_json(dict(intent.summary))
        redaction_count += count
        unresolved_payload.append(
            {
                "intent_id": intent.intent_id,
                "dispatch_id": intent.dispatch_id,
                "step_id": intent.step_id,
                "generation": intent.generation,
                "proposal_id": intent.proposal_id,
                "action_type": (
                    None if intent.action_type is None else intent.action_type.value
                ),
                "target_hash": intent.target_hash,
                "payload_hash": intent.payload_hash,
                "created_at_ms": intent.created_at_ms,
                "redacted": intent.redacted,
                "summary": summary,
            }
        )
    return {
        "manifest_version": MANIFEST_VERSION,
        "schema_version": "1.0",
        "run": run_payload,
        "steps": steps_payload,
        "events": events_payload,
        "config_snapshots": snapshots_payload,
        "artifacts": artifacts_payload,
        "unresolved_intents": unresolved_payload,
        "redaction": {
            "policy": "redacted_manifest_v1",
            "redacted_field_count": redaction_count,
            "includes_blob_bytes": False,
            "includes_private_paths": False,
        },
    }


def normalize_event_data(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a manifest event for Schema v1 validation.

    A redacted manifest writes ``step_id: null`` for run-level events; Schema v1
    represents absence with an explicit marker, so the validator maps null to the
    canonical ``not_applicable`` marker instead of inventing a step id.
    """

    data = dict(raw)
    if data.get("step_id") is None:
        data["step_id"] = {
            "absent_reason": "not_applicable",
            "type_hint": "str",
            "field_hint": "step_id",
        }
    return data


def validate_manifest(manifest: Mapping[str, Any]) -> ManifestValidation:
    """Validate a manifest strictly without executing or granting anything."""

    errors: list[str] = []
    warnings: list[str] = []
    executable = False
    unknown_keys = sorted(set(manifest) - TOP_LEVEL_KEYS)
    if unknown_keys:
        errors.append(f"unknown top-level keys: {unknown_keys!r}")
    if manifest.get("manifest_version") not in SUPPORTED_MANIFEST_VERSIONS:
        errors.append("unsupported manifest_version")
    if manifest.get("schema_version") != "1.0":
        errors.append("unsupported schema_version")
    forbidden, forbidden_paths = _scan_keys(manifest)
    if forbidden:
        executable = True
        errors.append(f"executable/permission keys are forbidden: {forbidden!r}")
    if forbidden_paths:
        errors.append(f"private blob paths/bytes are forbidden: {forbidden_paths!r}")
    try:
        json.dumps(manifest, allow_nan=False)
    except (TypeError, ValueError) as exc:
        errors.append(f"manifest is not JSON-safe JSON: {exc}")

    run = manifest.get("run")
    if not isinstance(run, Mapping):
        errors.append("manifest.run must be an object")
    else:
        if not isinstance(run.get("run_id"), str) or not run.get("run_id"):
            errors.append("manifest.run.run_id is required")
        depth = run.get("recording_depth")
        if depth not in {"minimal", "inspect", "deep"}:
            errors.append("manifest.run.recording_depth is invalid")
    steps = manifest.get("steps", [])
    if not isinstance(steps, list):
        errors.append("manifest.steps must be a list")
        steps = []
    seen_steps: set[str] = set()
    for index, raw_step in enumerate(steps):
        if not isinstance(raw_step, Mapping):
            errors.append(f"steps[{index}] must be an object")
            continue
        step_id = raw_step.get("step_id")
        if not isinstance(step_id, str) or not step_id:
            errors.append(f"steps[{index}].step_id is required")
            continue
        if step_id in seen_steps:
            errors.append(f"duplicate step_id {step_id!r}")
        seen_steps.add(step_id)
        state = raw_step.get("state", StepState.OPEN.value)
        if state not in {member.value for member in StepState}:
            errors.append(f"steps[{index}].state is invalid")
        step_index = raw_step.get("step_index", index)
        if not isinstance(step_index, int) or isinstance(step_index, bool):
            errors.append(f"steps[{index}].step_index must be an integer")

    events = manifest.get("events", [])
    if not isinstance(events, list):
        errors.append("manifest.events must be a list")
        events = []
    parsed_events: list[Event] = []
    for index, raw_event in enumerate(events):
        if not isinstance(raw_event, Mapping):
            errors.append(f"events[{index}] must be an object")
            continue
        try:
            parsed_events.append(validate_json(Event, normalize_event_data(raw_event)))
        except ValueError as exc:
            errors.append(f"events[{index}] failed Schema v1 validation: {exc}")
    expected_seq = 0
    for index, event in enumerate(parsed_events):
        if event.seq != expected_seq:
            errors.append(
                f"events[{index}] breaks append-only order: expected seq "
                f"{expected_seq}, got {event.seq}"
            )
        expected_seq = event.seq + 1
        if event.event_type not in {member for member in EventType}:
            errors.append(f"events[{index}] has an unknown event_type")

    artifacts = manifest.get("artifacts", [])
    if not isinstance(artifacts, list):
        errors.append("manifest.artifacts must be a list")
        artifacts = []
    for index, raw_artifact in enumerate(artifacts):
        if not isinstance(raw_artifact, Mapping):
            errors.append(f"artifacts[{index}] must be an object")
            continue
        artifact_id = raw_artifact.get("artifact_id")
        sha256 = raw_artifact.get("sha256")
        if not isinstance(artifact_id, str) or not artifact_id:
            errors.append(f"artifacts[{index}].artifact_id is required")
        if not isinstance(sha256, str) or not _SHA256_RE.match(sha256):
            errors.append(f"artifacts[{index}].sha256 must be a SHA-256 digest")
        for key in ("size_bytes", "original_bytes", "retained_bytes"):
            value = raw_artifact.get(key, 0)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                errors.append(f"artifacts[{index}].{key} must be a non-negative integer")
        sensitivity = raw_artifact.get("sensitivity", "metadata_only")
        if sensitivity not in {member.value for member in ArtifactSensitivity}:
            errors.append(f"artifacts[{index}].sensitivity is invalid")
        truncated = raw_artifact.get("truncated", False)
        if not isinstance(truncated, bool):
            errors.append(f"artifacts[{index}].truncated must be a boolean")
        metadata = raw_artifact.get("metadata", {})
        if not isinstance(metadata, Mapping):
            errors.append(f"artifacts[{index}].metadata must be an object")

    counts = count_sensitive_keys(manifest)
    if counts:
        warnings.append(f"{counts} sensitive field(s) will be imported already redacted")
    return ManifestValidation(
        valid=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        executable_content_detected=executable,
    )


def _artifact_payload(artifact: StoredArtifact) -> dict[str, Any]:
    metadata, _count = redact_json(dict(artifact.metadata))
    return {
        "artifact_id": artifact.artifact_id,
        "sha256": artifact.sha256,
        "size_bytes": artifact.size_bytes,
        "original_bytes": artifact.original_bytes,
        "retained_bytes": artifact.retained_bytes,
        "truncated": artifact.truncated,
        "media_type": artifact.media_type,
        "sensitivity": artifact.sensitivity.value,
        "state": artifact.state.value,
        "has_content": False,
        "derived_from_artifact_id": artifact.derived_from_artifact_id,
        "metadata": metadata,
    }


def _redacted_snapshot(snapshot: ConfigSnapshot) -> dict[str, Any]:
    dumped = snapshot.model_dump(mode="json")
    for key in ("requested_values", "effective_values"):
        values = dumped.get(key)
        if isinstance(values, dict):
            redacted: dict[str, Any] = {}
            for control_id, value in values.items():
                if _sensitive_control_id(str(control_id)):
                    redacted[str(control_id)] = {
                        "absent_reason": "redacted_by_policy",
                        "type_hint": "redacted",
                        "field_hint": None,
                    }
                else:
                    redacted[str(control_id)] = value
            dumped[key] = redacted
    return dumped


def _sensitive_control_id(control_id: str) -> bool:
    lowered = control_id.lower()
    return any(
        token in lowered
        for token in ("prompt", "secret", "password", "token", "api_key", "text")
    ) or control_id in SENSITIVE_KEYS


def _scan_keys(value: Any, *, path: str = "$") -> tuple[list[str], list[str]]:
    forbidden: list[str] = []
    paths: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}"
            if key_text in EXECUTABLE_KEYS:
                forbidden.append(child_path)
            if key_text in LOCAL_PATH_KEYS:
                paths.append(child_path)
            child_forbidden, child_paths = _scan_keys(item, path=child_path)
            forbidden.extend(child_forbidden)
            paths.extend(child_paths)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            child_forbidden, child_paths = _scan_keys(item, path=f"{path}[{index}]")
            forbidden.extend(child_forbidden)
            paths.extend(child_paths)
    return forbidden, paths


__all__ = [
    "EXECUTABLE_KEYS",
    "LOCAL_PATH_KEYS",
    "MANIFEST_VERSION",
    "SUPPORTED_MANIFEST_VERSIONS",
    "TOP_LEVEL_KEYS",
    "export_run_manifest",
    "normalize_event_data",
    "validate_manifest",
]
