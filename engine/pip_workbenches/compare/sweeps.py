"""Bounded compare sweeps with preflight, cooperative cancellation (M5·4).

A :class:`SweepSpec` declares every candidate Compare selection plus explicit
candidate, wall-time and memory caps. When model sessions are used (or a
resource request is supplied), M5·3 :class:`ResearchResourcePreflight` validates
the memory/disk/Stop-reserve plan before any candidate starts. Cancellation and
cap stops are cooperative: already-completed candidate results are kept intact
and remaining candidates are explicitly listed as skipped, never silently
dropped or corrupted.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_core.store.evidence import monotonic_ms
from pip_eval.experiments.adapters import AdapterFactory
from pip_workbenches.compare.retention import RetainedDataCatalog
from pip_workbenches.compare.runner import CompareRunner, CompareRunResult
from pip_workbenches.compare.spec import CompareSpec
from pip_workbenches.session.preflight import (
    ResearchResourcePlan,
    ResearchResourcePreflight,
    ResearchResourceRequest,
)

SWEEP_SPEC_VERSION: Final = "1.0"
SWEEP_RUN_VERSION: Final = "1.0"
_OPAQUE_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,63}$"
AdapterResolver = Callable[[CompareSpec], Mapping[str, AdapterFactory] | None]


class SweepLimitError(RuntimeError):
    """A sweep breached an explicit candidate, memory or preflight cap."""

    code: str = "sweep_limit_exceeded"

    def __init__(
        self,
        message: str,
        *,
        limit_kind: str,
        limit_value: int,
        requested: int,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.limit_kind = limit_kind
        self.limit_value = limit_value
        self.requested = requested
        self.details: dict[str, object] = dict(details or {})

    def to_dict(self) -> dict[str, object]:
        """JSON-safe description for UI/trace."""

        return {
            "error_code": self.code,
            "limit_kind": self.limit_kind,
            "limit_value": self.limit_value,
            "requested": self.requested,
            "message": str(self),
            **self.details,
        }


class SweepStop(StrEnum):
    """Why a sweep stopped running candidates."""

    COMPLETED = "completed"
    CANCELED = "canceled"
    WALL_TIME_CAP = "wall_time_cap"


class SweepCandidate(StrictModel):
    """One bounded candidate Compare selection in a sweep."""

    candidate_id: str = Field(pattern=_OPAQUE_ID)
    description: str = Field(default="", max_length=400)
    compare_spec: CompareSpec


class SweepSpec(StrictModel):
    """A bounded sweep over Compare candidates with explicit hard caps."""

    schema_version: Literal["1.0"] = SWEEP_SPEC_VERSION
    sweep_id: str = Field(pattern=_OPAQUE_ID)
    candidates: tuple[SweepCandidate, ...] = Field(min_length=1, max_length=256)
    max_candidates: int = Field(ge=1, le=64)
    max_memory_bytes: int = Field(ge=1, le=10**15)
    max_wall_time_ms: int = Field(ge=1, le=86_400_000)
    uses_model_sessions: bool = False
    resource_request: ResearchResourceRequest | None = None

    @model_validator(mode="after")
    def _candidates_are_unique(self) -> Self:
        if self.schema_version != SWEEP_SPEC_VERSION:
            raise ValueError("unsupported sweep schema_version")
        candidate_ids = [candidate.candidate_id for candidate in self.candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("sweep candidate_ids must be unique")
        compare_ids = [
            candidate.compare_spec.compare_id for candidate in self.candidates
        ]
        if len(compare_ids) != len(set(compare_ids)):
            raise ValueError("sweep candidate compare_ids must be unique")
        return self

    def validate_caps(self) -> ResearchResourcePlan | None:
        """Enforce candidate/memory caps and run M5·3 preflight when required.

        Raises :class:`SweepLimitError` for an exceeded cap and propagates
        :class:`~pip_workbenches.session.preflight.ResearchPreflightError` when
        the M5·3 memory/disk/Stop-reserve preflight rejects the workload.
        """

        if len(self.candidates) > self.max_candidates:
            raise SweepLimitError(
                f"sweep requests {len(self.candidates)} candidates but cap is "
                f"{self.max_candidates}",
                limit_kind="candidates",
                limit_value=self.max_candidates,
                requested=len(self.candidates),
            )
        if self.uses_model_sessions and self.resource_request is None:
            raise SweepLimitError(
                "model-session sweeps require an explicit ResearchResourceRequest "
                "for the M5·3 ResearchResourcePreflight",
                limit_kind="preflight_request",
                limit_value=0,
                requested=1,
            )
        if self.resource_request is not None:
            plan = ResearchResourcePreflight(self.resource_request).preflight()
            if plan.committed_bytes > self.max_memory_bytes:
                raise SweepLimitError(
                    f"preflight commits {plan.committed_bytes} bytes, exceeding the "
                    f"sweep memory cap of {self.max_memory_bytes} bytes",
                    limit_kind="memory_bytes",
                    limit_value=self.max_memory_bytes,
                    requested=plan.committed_bytes,
                    details={
                        "planned_committed_bytes": plan.committed_bytes,
                        "largest_consumer": plan.largest_consumer,
                        "available_bytes": plan.available_bytes,
                    },
                )
            return plan
        return None


class SweepCandidateOutcome(StrictModel):
    """One completed candidate with its intact Compare run result."""

    candidate_id: str
    compare_run: CompareRunResult

    @model_validator(mode="after")
    def _compare_run_is_intact(self) -> Self:
        self.compare_run.assert_intact()
        return self


class SweepRunResult(StrictModel):
    """Complete sweep ledger: completed candidates, skips, caps and stop reason."""

    run_version: Literal["1.0"] = SWEEP_RUN_VERSION
    sweep_id: str
    candidate_ids: tuple[str, ...] = Field(min_length=1, max_length=256)
    completed: tuple[SweepCandidateOutcome, ...] = Field(default_factory=tuple, max_length=64)
    skipped_candidate_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=64)
    stop_reason: SweepStop
    canceled: bool
    elapsed_ms: int = Field(ge=0)
    max_candidates: int = Field(ge=1)
    max_wall_time_ms: int = Field(ge=1)
    max_memory_bytes: int = Field(ge=1)
    preflight_plan: ResearchResourcePlan | None = None

    @property
    def completed_count(self) -> int:
        """Number of candidates with intact completed results."""

        return len(self.completed)

    @property
    def partial(self) -> bool:
        """True when not every candidate completed."""

        return self.completed_count < len(self.candidate_ids)

    @model_validator(mode="after")
    def _ledger_partitions_candidates(self) -> Self:
        if self.run_version != SWEEP_RUN_VERSION:
            raise ValueError("unsupported sweep run_version")
        if self.canceled != (self.stop_reason is SweepStop.CANCELED):
            raise ValueError("canceled flag must match stop_reason == canceled")
        completed_ids = [item.candidate_id for item in self.completed]
        if len(completed_ids) != len(set(completed_ids)):
            raise ValueError("sweep completed candidate_ids must be unique")
        if len(set(self.skipped_candidate_ids)) != len(self.skipped_candidate_ids):
            raise ValueError("sweep skipped candidate_ids must be unique")
        if set(completed_ids) & set(self.skipped_candidate_ids):
            raise ValueError("a candidate cannot be both completed and skipped")
        completed_and_skipped = tuple(completed_ids) + tuple(self.skipped_candidate_ids)
        if set(completed_and_skipped) != set(self.candidate_ids):
            raise ValueError("completed and skipped candidates must cover the sweep")
        if len(set(self.candidate_ids)) != len(self.candidate_ids):
            raise ValueError("sweep candidate_ids must be unique")
        expected_order = tuple(self.candidate_ids[: self.completed_count])
        if tuple(completed_ids) != expected_order:
            raise ValueError("completed candidates must be a prefix in declared order")
        expected_skipped = tuple(self.candidate_ids[self.completed_count :])
        if tuple(self.skipped_candidate_ids) != expected_skipped:
            raise ValueError("skipped candidates must be the remaining suffix")
        return self


class SweepRunner:
    """Runs bounded Compare candidates with preflight and safe cancellation."""

    def __init__(
        self,
        *,
        compare_runner: CompareRunner | None = None,
        clock: Callable[[], int] = monotonic_ms,
    ) -> None:
        self._compare_runner = (
            compare_runner if compare_runner is not None else CompareRunner()
        )
        self._clock = clock

    @property
    def compare_runner(self) -> CompareRunner:
        """Underlying Compare runner (which delegates to M0·4)."""

        return self._compare_runner

    def run(
        self,
        sweep_spec: SweepSpec,
        *,
        retained_data: RetainedDataCatalog,
        adapter_resolver: AdapterResolver | None = None,
        adapters: Mapping[str, AdapterFactory] | None = None,
        cancel_event: threading.Event | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> SweepRunResult:
        """Validate caps/preflight, run candidates and preserve partial results."""

        if adapter_resolver is not None and adapters is not None:
            raise ValueError("pass either adapter_resolver or static adapters, not both")
        preflight_plan = sweep_spec.validate_caps()
        candidate_ids = tuple(candidate.candidate_id for candidate in sweep_spec.candidates)
        completed: list[SweepCandidateOutcome] = []
        skipped: list[str] = []
        stop = SweepStop.COMPLETED
        started = self._clock()
        for index, candidate in enumerate(sweep_spec.candidates):
            if _is_canceled(cancel_event, should_cancel):
                stop = SweepStop.CANCELED
                skipped = list(candidate_ids[index:])
                break
            elapsed = max(0, self._clock() - started)
            if elapsed > sweep_spec.max_wall_time_ms:
                stop = SweepStop.WALL_TIME_CAP
                skipped = list(candidate_ids[index:])
                break
            resolved_adapters = (
                adapter_resolver(candidate.compare_spec)
                if adapter_resolver is not None
                else adapters
            )
            compare_run = self._compare_runner.run(
                candidate.compare_spec,
                retained_data=retained_data,
                adapters=resolved_adapters,
            )
            completed.append(
                SweepCandidateOutcome(
                    candidate_id=candidate.candidate_id,
                    compare_run=compare_run,
                )
            )
            if _is_canceled(cancel_event, should_cancel):
                stop = SweepStop.CANCELED
                skipped = list(candidate_ids[index + 1 :])
                break
            elapsed_after = max(0, self._clock() - started)
            if elapsed_after > sweep_spec.max_wall_time_ms:
                stop = SweepStop.WALL_TIME_CAP
                skipped = list(candidate_ids[index + 1 :])
                break
        elapsed_total = max(0, self._clock() - started)
        return SweepRunResult(
            sweep_id=sweep_spec.sweep_id,
            candidate_ids=candidate_ids,
            completed=tuple(completed),
            skipped_candidate_ids=tuple(skipped),
            stop_reason=stop,
            canceled=stop is SweepStop.CANCELED,
            elapsed_ms=elapsed_total,
            max_candidates=sweep_spec.max_candidates,
            max_wall_time_ms=sweep_spec.max_wall_time_ms,
            max_memory_bytes=sweep_spec.max_memory_bytes,
            preflight_plan=preflight_plan,
        )


def _is_canceled(
    cancel_event: threading.Event | None,
    should_cancel: Callable[[], bool] | None,
) -> bool:
    if cancel_event is not None and cancel_event.is_set():
        return True
    return should_cancel is not None and bool(should_cancel())


__all__ = [
    "SWEEP_RUN_VERSION",
    "SWEEP_SPEC_VERSION",
    "AdapterResolver",
    "SweepCandidate",
    "SweepCandidateOutcome",
    "SweepLimitError",
    "SweepRunResult",
    "SweepRunner",
    "SweepSpec",
    "SweepStop",
]
