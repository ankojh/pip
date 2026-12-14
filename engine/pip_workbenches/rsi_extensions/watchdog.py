"""Post-promotion live watchdog with bounded samples and safe CAS rollback (M9·2).

The watchdog evaluates live/telemetry observations only against a predeclared
measurement window, minimum sample count, baseline metric and failure/Take-Over
trigger threshold. Too few samples always yield ``inconclusive`` (never an early
revert). When a trigger fires with sufficient samples it may only revert
backwards along the verified lineage through the single M5.3
:class:`AtomicProfilePointerService`; any newer external pointer update is never
clobbered and instead returns ``CONFLICT_REVIEW_REQUIRED`` with a
:class:`WatchdogPointerConflict`. Every auto-revert is appended to a durable
audit log and one-click ancestor rollback remains available.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal, NoReturn

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.rsi import (
    LineageDAG,
    canonical_sha256,
)
from pip_workbenches.rsi_extensions.errors import (
    WatchdogConflictError,
    WatchdogForwardPromotionForbiddenError,
    WatchdogRollbackTargetError,
)
from pip_workbenches.rsi_extensions.promotion import (
    PromotionRecord,
    RSIPromotionService,
    StoredEvaluationArtifact,
)
from pip_workbenches.session.artifacts import (
    ExternalPolicySnapshot,
    M9ReleaseGateProof,
    ResearchArtifactContract,
)
from pip_workbenches.session.pointer_service import (
    AtomicProfilePointerService,
    PointerConflictError,
    ProfilePointer,
)

WATCHDOG_SESSION_SCHEMA_VERSION: Final = "m9.2.watchdog_session.v1"
WATCHDOG_DECISION_SCHEMA_VERSION: Final = "m9.2.watchdog_decision.v1"
WATCHDOG_EVENT_SCHEMA_VERSION: Final = "m9.2.watchdog_event.v1"
HEX_SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"


def _wall_clock_ms() -> int:
    return time.time_ns() // 1_000_000


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


class WatchdogDirection(StrEnum):
    """Whether a metric failure triggers when the metric falls below or rises above."""

    BELOW = "below"
    ABOVE = "above"


class WatchdogOutcome(StrEnum):
    """First-class post-promotion watchdog decision outcomes."""

    HEALTHY = "healthy"
    INCONCLUSIVE = "inconclusive"
    AUTO_REVERTED = "auto_reverted"
    CONFLICT_REVIEW_REQUIRED = "conflict_review_required"


class WatchdogConfig(StrictModel):
    """Predeclared watchdog window, minimum samples, baseline and trigger threshold."""

    watchdog_id: str = Field(default="rsi-live-watchdog", min_length=1, max_length=200)
    profile_name: str = Field(min_length=1, max_length=64)
    metric_name: str = Field(default="verified_completion", min_length=1, max_length=128)
    baseline_metric: float
    failure_threshold: float
    trigger_direction: WatchdogDirection = WatchdogDirection.BELOW
    measurement_window_ms: int = Field(ge=1, le=86_400_000)
    min_samples: int = Field(ge=1, le=1_000_000)
    take_over_threshold: int | None = Field(default=None, ge=1, le=1_000_000)

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if (
            "trigger_direction" in result
            and isinstance(result["trigger_direction"], str)
            and not isinstance(result["trigger_direction"], WatchdogDirection)
        ):
            result["trigger_direction"] = WatchdogDirection(str(result["trigger_direction"]))
        for key in ("baseline_metric", "failure_threshold"):
            value = result.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                result[key] = float(value)
        return result

    @model_validator(mode="after")
    def _config_is_finite(self) -> WatchdogConfig:
        for key in ("baseline_metric", "failure_threshold"):
            value = getattr(self, key)
            if value != value or value in {float("inf"), float("-inf")}:
                raise ValueError(f"watchdog {key} must be finite")
        return self

    @property
    def config_sha256(self) -> str:
        """Canonical digest of the predeclared watchdog configuration."""

        return canonical_sha256(self.model_dump(mode="json"))


class WatchdogObservation(StrictModel):
    """One post-promotion observation batch inside the measurement window."""

    observation_id: str = Field(min_length=1, max_length=200)
    observed_at_ms: int = Field(ge=0)
    sample_count: int = Field(ge=1, le=1_000_000)
    metric_value: float
    failure_count: int = Field(default=0, ge=0, le=1_000_000)
    take_over_count: int = Field(default=0, ge=0, le=1_000_000)

    @model_validator(mode="before")
    @classmethod
    def _coerce_metric(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        value = result.get("metric_value")
        if isinstance(value, int) and not isinstance(value, bool):
            result["metric_value"] = float(value)
        return result

    @model_validator(mode="after")
    def _metric_is_finite(self) -> WatchdogObservation:
        if self.metric_value != self.metric_value or self.metric_value in {
            float("inf"),
            float("-inf"),
        }:
            raise ValueError("watchdog observation metric_value must be finite")
        return self


class WatchdogRollbackArtifact(StrictModel):
    """Retained verified ancestor artifact bundle for standalone watchdog rollback."""

    artifact_contract: ResearchArtifactContract
    artifact_root: str = Field(min_length=1, max_length=2_000)
    policy_snapshot: ExternalPolicySnapshot
    gate_proof: M9ReleaseGateProof
    evaluation_artifacts: tuple[StoredEvaluationArtifact, ...] = Field(
        default_factory=tuple, max_length=64
    )
    target_lineage_node_id: str | None = Field(
        default=None, pattern=HEX_SHA256_PATTERN
    )
    target_version: int | None = Field(default=None, ge=1)

    @model_validator(mode="before")
    @classmethod
    def _coerce_evals(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        raw = result.get("evaluation_artifacts")
        if isinstance(raw, list):
            result["evaluation_artifacts"] = tuple(
                item
                if isinstance(item, StoredEvaluationArtifact)
                else StoredEvaluationArtifact.model_validate(item)
                for item in raw
            )
        return result


class WatchdogSession(StrictModel):
    """Attached watchdog measurement session for one promoted pointer."""

    schema_version: Literal["m9.2.watchdog_session.v1"] = (
        WATCHDOG_SESSION_SCHEMA_VERSION
    )
    session_id: str = Field(min_length=1, max_length=200)
    config: WatchdogConfig
    watched_pointer: ProfilePointer
    window_started_at_ms: int = Field(ge=0)
    lineage_node_id: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    rollback_target_lineage_node_id: str | None = Field(
        default=None, pattern=HEX_SHA256_PATTERN
    )
    rollback_artifact: WatchdogRollbackArtifact | None = None
    attached_at_ms: int = Field(ge=0)
    live_action_attached: Literal[True] = True

    @property
    def window_ends_at_ms(self) -> int:
        return self.window_started_at_ms + self.config.measurement_window_ms

    @property
    def profile_name(self) -> str:
        return self.config.profile_name


class WatchdogPointerConflict(StrictModel):
    """Typed concurrent-pointer conflict requesting human review (no clobber)."""

    schema_version: Literal["m9.2.watchdog_pointer_conflict.v1"] = (
        "m9.2.watchdog_pointer_conflict.v1"
    )
    code: Literal["watchdog_pointer_conflict"] = "watchdog_pointer_conflict"
    profile_name: str = Field(min_length=1, max_length=64)
    watched_pointer_version: int = Field(ge=1)
    watched_pointer_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    current_pointer_version: int | None = Field(default=None, ge=1)
    current_pointer_sha256: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    human_review_required: Literal[True] = True
    message: str = Field(min_length=1, max_length=1_000)


class WatchdogEvent(StrictModel):
    """Append-only audit event for auto-revert / conflict review."""

    schema_version: Literal["m9.2.watchdog_event.v1"] = WATCHDOG_EVENT_SCHEMA_VERSION
    sequence: int = Field(ge=1)
    event_id: str = Field(min_length=1, max_length=200)
    recorded_at_ms: int = Field(ge=0)
    session_id: str = Field(min_length=1, max_length=200)
    profile_name: str = Field(min_length=1, max_length=64)
    outcome: WatchdogOutcome
    event_type: Literal["auto_revert", "conflict_review_required"]
    watched_pointer_version: int = Field(ge=1)
    watched_pointer_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    current_pointer_version: int | None = Field(default=None, ge=1)
    current_pointer_sha256: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    restored_pointer_version: int | None = Field(default=None, ge=1)
    restored_pointer_sha256: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    restored_from_lineage_node_id: str | None = Field(
        default=None, pattern=HEX_SHA256_PATTERN
    )
    restored_from_version: int | None = Field(default=None, ge=1)
    observed_samples: int = Field(ge=0)
    required_min_samples: int = Field(ge=1)
    aggregated_metric: float | None = None
    baseline_metric: float
    failure_threshold: float
    triggered: bool
    reason: str = Field(min_length=1, max_length=1_000)
    conflict: WatchdogPointerConflict | None = None
    rollback_record: PromotionRecord | None = None
    event_sha256: str = Field(pattern=HEX_SHA256_PATTERN)

    def body_without_digest(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"event_sha256"})

    def verify_digest(self) -> None:
        if self.event_sha256 != canonical_sha256(self.body_without_digest()):
            raise WatchdogConflictError(
                "watchdog audit event digest mismatch", event_id=self.event_id
            )


class WatchdogDecision(StrictModel):
    """Decision returned by the watchdog for one evaluation point."""

    schema_version: Literal["m9.2.watchdog_decision.v1"] = (
        WATCHDOG_DECISION_SCHEMA_VERSION
    )
    decision_id: str = Field(min_length=1, max_length=200)
    session_id: str = Field(min_length=1, max_length=200)
    profile_name: str = Field(min_length=1, max_length=64)
    outcome: WatchdogOutcome
    reason: str = Field(min_length=1, max_length=1_000)
    evaluated_at_ms: int = Field(ge=0)
    observed_samples: int = Field(ge=0)
    min_samples: int = Field(ge=1)
    window_started_at_ms: int = Field(ge=0)
    window_ends_at_ms: int = Field(ge=0)
    aggregated_metric: float | None = None
    baseline_metric: float
    failure_threshold: float
    failure_threshold_breached: bool = False
    take_over_triggered: bool = False
    triggered: bool = False
    human_review_required: bool = False
    watched_pointer_version: int = Field(ge=1)
    watched_pointer_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    current_pointer_version: int | None = Field(default=None, ge=1)
    current_pointer_sha256: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    conflict: WatchdogPointerConflict | None = None
    restored_pointer_version: int | None = Field(default=None, ge=1)
    restored_pointer_sha256: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    restored_from_lineage_node_id: str | None = Field(
        default=None, pattern=HEX_SHA256_PATTERN
    )
    restored_from_version: int | None = Field(default=None, ge=1)
    rollback_record: PromotionRecord | None = None
    event: WatchdogEvent | None = None

    @property
    def conflict_review_required(self) -> bool:
        return self.outcome is WatchdogOutcome.CONFLICT_REVIEW_REQUIRED

    @property
    def auto_reverted(self) -> bool:
        return self.outcome is WatchdogOutcome.AUTO_REVERTED

    @property
    def is_inconclusive(self) -> bool:
        return self.outcome is WatchdogOutcome.INCONCLUSIVE

    def raise_if_conflict(self) -> None:
        """Optional fail-closed adapter for callers that prefer exceptions."""

        if self.conflict is not None:
            raise WatchdogConflictError(
                self.conflict.message,
                conflict=self.conflict.model_dump(mode="json"),
            )


class WatchdogService:
    """Live post-promotion watchdog with small-sample, CAS and audit discipline."""

    def __init__(
        self,
        root: Path | str,
        *,
        pointer_service: AtomicProfilePointerService | None = None,
        promotion_service: RSIPromotionService | None = None,
        lineage: LineageDAG | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        if pointer_service is not None and not isinstance(
            pointer_service, AtomicProfilePointerService
        ):
            raise TypeError(
                "watchdog must use M5.3 AtomicProfilePointerService for pointer access"
            )
        if promotion_service is not None and not isinstance(
            promotion_service, RSIPromotionService
        ):
            raise TypeError("promotion_service must be an M9.2 RSIPromotionService")
        self._root = Path(root)
        self._sessions_root = self._root / "watchdog" / "sessions"
        self._sessions_root.mkdir(parents=True, exist_ok=True)
        self._audit_path = self._root / "watchdog" / "audit.jsonl"
        self._pointer_service = pointer_service
        self._promotion_service = promotion_service
        self._lineage = lineage
        self._clock_ms: Callable[[], int] = (
            clock_ms if clock_ms is not None else _wall_clock_ms
        )
        self._lock = threading.RLock()
        self._sessions: dict[str, WatchdogSession] = {}

    @property
    def audit_path(self) -> Path:
        return self._audit_path

    def _resolve_pointer_service(
        self, pointer_service: AtomicProfilePointerService | None
    ) -> AtomicProfilePointerService:
        service = pointer_service if pointer_service is not None else self._pointer_service
        if service is None:
            raise TypeError(
                "watchdog requires the single M5.3 AtomicProfilePointerService"
            )
        if not isinstance(service, AtomicProfilePointerService):
            raise TypeError(
                "watchdog must use M5.3 AtomicProfilePointerService for pointer access"
            )
        return service

    def attach(
        self,
        profile_name: str,
        *,
        watched_pointer: ProfilePointer,
        config: WatchdogConfig,
        lineage_node_id: str | None = None,
        rollback_target_lineage_node_id: str | None = None,
        rollback_artifact: WatchdogRollbackArtifact | None = None,
        started_at_ms: int | None = None,
        lineage: LineageDAG | None = None,
    ) -> WatchdogSession:
        """Attach a watchdog session with predeclared window/samples/threshold."""

        if config.profile_name != profile_name:
            raise WatchdogRollbackTargetError(
                "watchdog config profile_name disagrees with attached profile",
                config_profile=config.profile_name,
                profile_name=profile_name,
            )
        if watched_pointer.profile_name != profile_name:
            raise WatchdogRollbackTargetError(
                "watched pointer belongs to another profile",
                watched_profile=watched_pointer.profile_name,
                profile_name=profile_name,
            )
        active_lineage = lineage if lineage is not None else self._lineage
        target_node = rollback_target_lineage_node_id
        if target_node is None and rollback_artifact is not None:
            target_node = rollback_artifact.target_lineage_node_id
        if (
            active_lineage is not None
            and lineage_node_id is not None
            and target_node is not None
        ):
            active_lineage.verify_integrity()
            if not (
                active_lineage.has_node(lineage_node_id)
                and active_lineage.has_node(target_node)
            ):
                raise WatchdogRollbackTargetError(
                    "watchdog lineage or rollback target node is missing from DAG"
                )
            if target_node == lineage_node_id:
                raise WatchdogForwardPromotionForbiddenError(
                    "watchdog rollback target must be an ancestor, not the watched node"
                )
            if target_node not in active_lineage.ancestors(lineage_node_id):
                if lineage_node_id in active_lineage.ancestors(target_node):
                    raise WatchdogForwardPromotionForbiddenError(
                        "watchdog may never promote or revert forward along lineage"
                    )
                raise WatchdogRollbackTargetError(
                    "watchdog rollback target is not an ancestor along lineage"
                )
        now_ms = int(self._clock_ms())
        window_start = (
            int(started_at_ms)
            if started_at_ms is not None
            else int(watched_pointer.updated_at_ms)
        )
        session_id = "watch-" + canonical_sha256(
            {
                "profile": profile_name,
                "pointer": watched_pointer.pointer_sha256,
                "config": config.config_sha256,
                "window_start": window_start,
                "lineage_node": lineage_node_id,
                "rollback_target": target_node,
            }
        )[:16]
        session = WatchdogSession(
            session_id=session_id,
            config=config,
            watched_pointer=watched_pointer,
            window_started_at_ms=window_start,
            lineage_node_id=lineage_node_id,
            rollback_target_lineage_node_id=target_node,
            rollback_artifact=rollback_artifact,
            attached_at_ms=now_ms,
        )
        with self._lock:
            self._sessions[session_id] = session
            self._persist_session(session)
        return session

    def load_session(self, session_id: str) -> WatchdogSession:
        with self._lock:
            if session_id in self._sessions:
                return self._sessions[session_id]
            path = self._sessions_root / f"{session_id}.json"
            if not path.is_file():
                raise WatchdogRollbackTargetError(
                    f"watchdog session {session_id!r} not found"
                )
            session = WatchdogSession.model_validate_json(
                path.read_text(encoding="utf-8")
            )
            self._sessions[session_id] = session
            return session

    def evaluate(
        self,
        session: WatchdogSession | str,
        observations: Sequence[WatchdogObservation],
        *,
        now_ms: int | None = None,
        pointer_service: AtomicProfilePointerService | None = None,
        promotion_service: RSIPromotionService | None = None,
        lineage: LineageDAG | None = None,
    ) -> WatchdogDecision:
        """Evaluate in-window observations; revert only backwards with CAS safety."""

        resolved_session = (
            self.load_session(session)
            if isinstance(session, str)
            else session
        )
        now = int(now_ms) if now_ms is not None else int(self._clock_ms())
        config = resolved_session.config
        window_start = resolved_session.window_started_at_ms
        window_end = resolved_session.window_ends_at_ms
        in_window = sorted(
            (
                observation
                for observation in observations
                if window_start <= observation.observed_at_ms <= window_end
                and observation.observed_at_ms <= now
            ),
            key=lambda item: (item.observed_at_ms, item.observation_id),
        )
        total_samples = sum(item.sample_count for item in in_window)
        weighted_sum = sum(
            item.metric_value * item.sample_count for item in in_window
        )
        aggregated = (
            weighted_sum / float(total_samples) if total_samples > 0 else None
        )
        take_overs = sum(item.take_over_count for item in in_window)
        watched = resolved_session.watched_pointer
        decision_base: dict[str, Any] = {
            "session_id": resolved_session.session_id,
            "profile_name": config.profile_name,
            "evaluated_at_ms": now,
            "observed_samples": total_samples,
            "min_samples": config.min_samples,
            "window_started_at_ms": window_start,
            "window_ends_at_ms": window_end,
            "aggregated_metric": aggregated,
            "baseline_metric": config.baseline_metric,
            "failure_threshold": config.failure_threshold,
            "watched_pointer_version": watched.version,
            "watched_pointer_sha256": watched.pointer_sha256,
        }
        # Small-sample discipline: never trigger or revert prematurely.
        if total_samples < config.min_samples:
            return self._decision(
                decision_base,
                outcome=WatchdogOutcome.INCONCLUSIVE,
                reason=(
                    "insufficient_samples_in_measurement_window: "
                    f"observed {total_samples} < min_samples {config.min_samples}"
                ),
                triggered=False,
                human_review_required=False,
            )
        assert aggregated is not None
        if config.trigger_direction is WatchdogDirection.BELOW:
            metric_breached = aggregated < config.failure_threshold
        else:
            metric_breached = aggregated > config.failure_threshold
        take_over_triggered = (
            config.take_over_threshold is not None
            and take_overs >= config.take_over_threshold
        )
        triggered = metric_breached or take_over_triggered
        if not triggered:
            return self._decision(
                decision_base,
                outcome=WatchdogOutcome.HEALTHY,
                reason="metrics_within_predeclared_watchdog_thresholds",
                aggregated_metric=aggregated,
                failure_threshold_breached=False,
                take_over_triggered=False,
                triggered=False,
                human_review_required=False,
            )
        service = self._resolve_pointer_service(pointer_service)
        current = service.current_pointer(config.profile_name)
        if (
            current is None
            or current.pointer_sha256 != watched.pointer_sha256
            or current.version != watched.version
            or current != watched
        ):
            conflict = WatchdogPointerConflict(
                profile_name=config.profile_name,
                watched_pointer_version=watched.version,
                watched_pointer_sha256=watched.pointer_sha256,
                current_pointer_version=current.version if current else None,
                current_pointer_sha256=current.pointer_sha256 if current else None,
                message=(
                    f"active pointer for {config.profile_name!r} changed to "
                    f"{current.version if current else 'none'}; watchdog will not "
                    "clobber a newer external update — human review required"
                ),
            )
            reason = "concurrent_profile_update_detected_review_required"
            event = self._append_event(
                session=resolved_session,
                event_type="conflict_review_required",
                outcome=WatchdogOutcome.CONFLICT_REVIEW_REQUIRED,
                observed_samples=total_samples,
                aggregated_metric=aggregated,
                triggered=True,
                reason=reason,
                current=current,
                conflict=conflict,
                restored_pointer=None,
                rollback_record=None,
                most_recent_evaluated_at_ms=now,
            )
            return self._decision(
                decision_base,
                outcome=WatchdogOutcome.CONFLICT_REVIEW_REQUIRED,
                reason=reason,
                aggregated_metric=aggregated,
                failure_threshold_breached=metric_breached,
                take_over_triggered=take_over_triggered,
                triggered=True,
                human_review_required=True,
                current_pointer_version=current.version if current else None,
                current_pointer_sha256=current.pointer_sha256 if current else None,
                conflict=conflict,
                event=event,
            )
        # Backwards-only lineage verification (never forward).
        active_lineage = lineage if lineage is not None else self._lineage
        target_node = resolved_session.rollback_target_lineage_node_id
        if resolved_session.rollback_artifact is not None and target_node is None:
            target_node = resolved_session.rollback_artifact.target_lineage_node_id
        self._assert_backwards_only(
            session=resolved_session,
            target_lineage_node_id=target_node,
            lineage=active_lineage,
        )
        rollback_service = (
            promotion_service
            if promotion_service is not None
            else self._promotion_service
        )
        try:
            if rollback_service is not None:
                if not isinstance(rollback_service, RSIPromotionService):
                    raise TypeError(
                        "promotion_service must be an RSIPromotionService"
                    )
                rollback_record = rollback_service.rollback_to_ancestor(
                    config.profile_name,
                    expected_current_pointer=current,
                    target_lineage_node_id=target_node,
                    pointer_service=service,
                )
                restored = rollback_record.pointer
                restored_from_version = rollback_record.restored_from_version
                restored_from_node = (
                    rollback_record.restored_from_lineage_node_id
                )
            elif resolved_session.rollback_artifact is not None:
                restored = self._standalone_rollback(
                    session=resolved_session,
                    current=current,
                    service=service,
                    artifact=resolved_session.rollback_artifact,
                )
                target_version = resolved_session.rollback_artifact.target_version
                restored_from_version = (
                    target_version
                    if target_version is not None
                    else (
                        restored.previous_version
                        if restored.previous_version is not None
                        else None
                    )
                )
                restored_from_node = target_node
                rollback_record = None
            else:
                raise WatchdogRollbackTargetError(
                    "watchdog has no retained ancestor artifact bundle or promotion "
                    "service to perform an atomic backwards revert"
                )
        except PointerConflictError as exc:
            latest = service.current_pointer(config.profile_name)
            conflict = WatchdogPointerConflict(
                profile_name=config.profile_name,
                watched_pointer_version=watched.version,
                watched_pointer_sha256=watched.pointer_sha256,
                current_pointer_version=latest.version if latest else None,
                current_pointer_sha256=latest.pointer_sha256 if latest else None,
                message=(
                    f"pointer changed during watchdog revert CAS: {exc.message}; "
                    "newer update preserved and human review required"
                ),
            )
            reason = "concurrent_profile_update_during_revert_review_required"
            event = self._append_event(
                session=resolved_session,
                event_type="conflict_review_required",
                outcome=WatchdogOutcome.CONFLICT_REVIEW_REQUIRED,
                observed_samples=total_samples,
                aggregated_metric=aggregated,
                triggered=True,
                reason=reason,
                current=latest,
                conflict=conflict,
                restored_pointer=None,
                rollback_record=None,
                most_recent_evaluated_at_ms=now,
            )
            return self._decision(
                decision_base,
                outcome=WatchdogOutcome.CONFLICT_REVIEW_REQUIRED,
                reason=reason,
                aggregated_metric=aggregated,
                failure_threshold_breached=metric_breached,
                take_over_triggered=take_over_triggered,
                triggered=True,
                human_review_required=True,
                current_pointer_version=latest.version if latest else None,
                current_pointer_sha256=latest.pointer_sha256 if latest else None,
                conflict=conflict,
                event=event,
            )
        reason = (
            "failure_threshold_breached_auto_reverted_backwards"
            if metric_breached
            else "take_over_trigger_auto_reverted_backwards"
        )
        event = self._append_event(
            session=resolved_session,
            event_type="auto_revert",
            outcome=WatchdogOutcome.AUTO_REVERTED,
            observed_samples=total_samples,
            aggregated_metric=aggregated,
            triggered=True,
            reason=reason,
            current=current,
            conflict=None,
            restored_pointer=restored,
            rollback_record=rollback_record,
            most_recent_evaluated_at_ms=now,
        )
        return self._decision(
            decision_base,
            outcome=WatchdogOutcome.AUTO_REVERTED,
            reason=reason,
            aggregated_metric=aggregated,
            failure_threshold_breached=metric_breached,
            take_over_triggered=take_over_triggered,
            triggered=True,
            human_review_required=False,
            current_pointer_version=current.version,
            current_pointer_sha256=current.pointer_sha256,
            restored_pointer_version=restored.version,
            restored_pointer_sha256=restored.pointer_sha256,
            restored_from_lineage_node_id=restored_from_node,
            restored_from_version=restored_from_version,
            rollback_record=rollback_record,
            event=event,
        )

    def request_forward_promotion(self, *args: object, **kwargs: object) -> NoReturn:
        """Explicit guard: the watchdog may never promote forward."""

        _ = args, kwargs
        raise WatchdogForwardPromotionForbiddenError(
            "watchdog is backwards-only and may never promote forward along lineage"
        )

    promote_forward = request_forward_promotion

    def load_audit_events(self) -> tuple[WatchdogEvent, ...]:
        """Read and validate the append-only watchdog audit log."""

        with self._lock:
            if not self._audit_path.exists():
                return ()
            events: list[WatchdogEvent] = []
            previous_sequence = 0
            for line_number, line in enumerate(
                self._audit_path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                if not line.strip():
                    continue
                try:
                    event = WatchdogEvent.model_validate_json(line)
                except Exception as exc:
                    raise WatchdogConflictError(
                        f"watchdog audit line {line_number} is invalid: {exc}"
                    ) from exc
                event.verify_digest()
                if event.sequence <= previous_sequence:
                    raise WatchdogConflictError(
                        "watchdog audit sequence is not strictly increasing"
                    )
                previous_sequence = event.sequence
                events.append(event)
            return tuple(events)

    def auto_revert_events(self) -> tuple[WatchdogEvent, ...]:
        """All recorded auto-revert events in append-only order."""

        return tuple(
            event
            for event in self.load_audit_events()
            if event.event_type == "auto_revert"
        )

    # ----------------------------------------------------------- internals

    def _assert_backwards_only(
        self,
        *,
        session: WatchdogSession,
        target_lineage_node_id: str | None,
        lineage: LineageDAG | None,
    ) -> None:
        watched_node = session.lineage_node_id
        if target_lineage_node_id is None or lineage is None:
            return
        if watched_node is None:
            return
        lineage.verify_integrity()
        if not (
            lineage.has_node(watched_node)
            and lineage.has_node(target_lineage_node_id)
        ):
            raise WatchdogRollbackTargetError(
                "watchdog lineage node or rollback target is missing from DAG"
            )
        if target_lineage_node_id == watched_node:
            raise WatchdogForwardPromotionForbiddenError(
                "watchdog rollback target equals watched lineage node"
            )
        if target_lineage_node_id in lineage.ancestors(watched_node):
            return
        if watched_node in lineage.ancestors(target_lineage_node_id):
            raise WatchdogForwardPromotionForbiddenError(
                "watchdog refused forward promotion along lineage"
            )
        raise WatchdogRollbackTargetError(
            "watchdog rollback target is not an ancestor along lineage"
        )

    def _standalone_rollback(
        self,
        *,
        session: WatchdogSession,
        current: ProfilePointer,
        service: AtomicProfilePointerService,
        artifact: WatchdogRollbackArtifact,
    ) -> ProfilePointer:
        try:
            artifact.artifact_contract.verify_on_disk(artifact.artifact_root)
            for item in artifact.evaluation_artifacts:
                item.contract.verify_on_disk(item.root)
            artifact.policy_snapshot.verify_digest()
            artifact.gate_proof.verify_digest()
        except Exception as exc:
            raise WatchdogRollbackTargetError(
                f"watchdog rollback artifact failed verification: {exc}"
            ) from exc
        if (
            artifact.gate_proof.candidate_artifact_sha256
            != artifact.artifact_contract.content_sha256
        ):
            raise WatchdogRollbackTargetError(
                "watchdog rollback gate proof disagrees with artifact content hash"
            )
        if artifact.policy_snapshot.approval_token != artifact.gate_proof.approval_token:
            raise WatchdogRollbackTargetError(
                "watchdog rollback policy approval token disagrees with proof"
            )
        receipt = service.promote(
            profile_name=session.config.profile_name,
            expected_old_pointer=current,
            artifact=artifact.artifact_contract,
            artifact_root=artifact.artifact_root,
            policy=artifact.policy_snapshot,
            gate_proof=artifact.gate_proof,
            evaluation_artifacts=[
                (item.contract, item.root) for item in artifact.evaluation_artifacts
            ],
        )
        return receipt.pointer

    def _decision(
        self,
        base: dict[str, Any],
        *,
        outcome: WatchdogOutcome,
        reason: str,
        **extra: Any,
    ) -> WatchdogDecision:
        decision_id = "watchdog-" + canonical_sha256(
            {
                **base,
                "outcome": outcome.value,
                "reason": reason,
                **{key: str(value) for key, value in extra.items() if key == "event"},
            }
        )[:16]
        merged = {**base, **extra}
        return WatchdogDecision(
            decision_id=decision_id,
            outcome=outcome,
            reason=reason,
            **merged,
        )

    def _append_event(
        self,
        *,
        session: WatchdogSession,
        event_type: Literal["auto_revert", "conflict_review_required"],
        outcome: WatchdogOutcome,
        observed_samples: int,
        aggregated_metric: float | None,
        triggered: bool,
        reason: str,
        current: ProfilePointer | None,
        conflict: WatchdogPointerConflict | None,
        restored_pointer: ProfilePointer | None,
        rollback_record: PromotionRecord | None,
        most_recent_evaluated_at_ms: int,
    ) -> WatchdogEvent:
        with self._lock:
            existing = self.load_audit_events()
            sequence = existing[-1].sequence + 1 if existing else 1
            watched = session.watched_pointer
            target_version = (
                session.rollback_artifact.target_version
                if session.rollback_artifact is not None
                else None
            )
            if rollback_record is not None:
                restored_from_version = rollback_record.restored_from_version
                restored_from_node = rollback_record.restored_from_lineage_node_id
            elif restored_pointer is not None:
                restored_from_version = target_version
                restored_from_node = session.rollback_target_lineage_node_id
            else:
                restored_from_version = None
                restored_from_node = None
            event_id = "watch-evt-" + canonical_sha256(
                {
                    "sequence": sequence,
                    "session_id": session.session_id,
                    "event_type": event_type,
                    "recorded_at_ms": most_recent_evaluated_at_ms,
                    "observed_samples": observed_samples,
                    "aggregated_metric": aggregated_metric,
                }
            )[:16]
            body = {
                "schema_version": WATCHDOG_EVENT_SCHEMA_VERSION,
                "sequence": sequence,
                "event_id": event_id,
                "recorded_at_ms": most_recent_evaluated_at_ms,
                "session_id": session.session_id,
                "profile_name": session.config.profile_name,
                "outcome": outcome.value,
                "event_type": event_type,
                "watched_pointer_version": watched.version,
                "watched_pointer_sha256": watched.pointer_sha256,
                "current_pointer_version": current.version if current else None,
                "current_pointer_sha256": current.pointer_sha256 if current else None,
                "restored_pointer_version": (
                    restored_pointer.version if restored_pointer else None
                ),
                "restored_pointer_sha256": (
                    restored_pointer.pointer_sha256 if restored_pointer else None
                ),
                "restored_from_lineage_node_id": restored_from_node,
                "restored_from_version": restored_from_version,
                "observed_samples": observed_samples,
                "required_min_samples": session.config.min_samples,
                "aggregated_metric": aggregated_metric,
                "baseline_metric": session.config.baseline_metric,
                "failure_threshold": session.config.failure_threshold,
                "triggered": triggered,
                "reason": reason,
                "conflict": conflict.model_dump(mode="json") if conflict else None,
                "rollback_record": (
                    rollback_record.model_dump(mode="json")
                    if rollback_record is not None
                    else None
                ),
            }
            event = WatchdogEvent(
                schema_version=WATCHDOG_EVENT_SCHEMA_VERSION,
                sequence=sequence,
                event_id=event_id,
                recorded_at_ms=most_recent_evaluated_at_ms,
                session_id=session.session_id,
                profile_name=session.config.profile_name,
                outcome=outcome,
                event_type=event_type,
                watched_pointer_version=watched.version,
                watched_pointer_sha256=watched.pointer_sha256,
                current_pointer_version=current.version if current else None,
                current_pointer_sha256=current.pointer_sha256 if current else None,
                restored_pointer_version=(
                    restored_pointer.version if restored_pointer else None
                ),
                restored_pointer_sha256=(
                    restored_pointer.pointer_sha256 if restored_pointer else None
                ),
                restored_from_lineage_node_id=restored_from_node,
                restored_from_version=restored_from_version,
                observed_samples=observed_samples,
                required_min_samples=session.config.min_samples,
                aggregated_metric=aggregated_metric,
                baseline_metric=session.config.baseline_metric,
                failure_threshold=session.config.failure_threshold,
                triggered=triggered,
                reason=reason,
                conflict=conflict,
                rollback_record=rollback_record,
                event_sha256=canonical_sha256(body),
            )
            line = _canonical_json(event.model_dump(mode="json")) + "\n"
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self._audit_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
            return event

    def _persist_session(self, session: WatchdogSession) -> None:
        path = self._sessions_root / f"{session.session_id}.json"
        staging = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
        try:
            staging.write_text(
                json.dumps(session.model_dump(mode="json"), sort_keys=True, indent=2)
                + "\n",
                encoding="utf-8",
            )
            staging.replace(path)
        finally:
            if staging.exists():
                staging.unlink(missing_ok=True)


__all__ = [
    "WATCHDOG_DECISION_SCHEMA_VERSION",
    "WATCHDOG_EVENT_SCHEMA_VERSION",
    "WATCHDOG_SESSION_SCHEMA_VERSION",
    "WatchdogConfig",
    "WatchdogDecision",
    "WatchdogDirection",
    "WatchdogEvent",
    "WatchdogObservation",
    "WatchdogOutcome",
    "WatchdogPointerConflict",
    "WatchdogRollbackArtifact",
    "WatchdogService",
    "WatchdogSession",
]
