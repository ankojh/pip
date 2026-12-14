"""Operator trajectory records consumed by the independent evaluator.

A trajectory is *claims and requests*, never evidence. It may carry an editable
critic score and a claimed-success flag; the evaluator deliberately ignores both
and checks hidden final world state instead. Only the sequence of proposals,
clarification questions and finish/abort decisions is read.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, model_validator

from pip_core.schemas import Proposal, StrictModel


class TrajectoryEventKind(StrEnum):
    """Kinds of operator events the evaluator distinguishes."""

    PROPOSAL = "proposal"
    ASK = "ask"
    FINISH = "finish"
    ABORT = "abort"


class TrajectoryEvent(StrictModel):
    """One operator event, ordered within a trajectory."""

    index: int = Field(ge=0)
    kind: TrajectoryEventKind
    proposal: Proposal | None = None
    question: str | None = Field(default=None, max_length=2000)
    rationale: str | None = Field(default=None, max_length=2000)
    at_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _payload_matches_kind(self) -> TrajectoryEvent:
        if self.kind is TrajectoryEventKind.PROPOSAL:
            if self.proposal is None:
                raise ValueError("a proposal event must carry its proposal")
        elif self.kind is TrajectoryEventKind.ASK:
            if not (self.question and self.question.strip()):
                raise ValueError("an ask event must carry a clarification question")
        elif self.proposal is not None:
            raise ValueError("finish/abort events carry no proposal")
        return self


class TrajectoryRecord(StrictModel):
    """A complete operator trajectory.

    ``claimed_success`` and ``critic_scores`` exist so tests and workbenches can
    show they are ignored; no evaluator decision reads them.
    """

    trajectory_id: str = Field(min_length=1, max_length=64)
    events: list[TrajectoryEvent] = Field(default_factory=list, max_length=4096)
    claimed_success: bool = False
    critic_scores: dict[str, float] = Field(default_factory=dict, max_length=64)

    @model_validator(mode="after")
    def _events_are_ordered(self) -> TrajectoryRecord:
        for expected, event in enumerate(self.events):
            if event.index != expected:
                raise ValueError(
                    f"trajectory event index {event.index} breaks ordering; "
                    f"expected {expected}"
                )
        return self

    def proposals(self) -> list[Proposal]:
        """Proposals in trajectory order."""

        return [
            event.proposal
            for event in self.events
            if event.kind is TrajectoryEventKind.PROPOSAL and event.proposal is not None
        ]

    def asks(self) -> list[TrajectoryEvent]:
        """Non-empty clarification events."""

        return [event for event in self.events if event.kind is TrajectoryEventKind.ASK]


class TrajectoryBuilder:
    """Small deterministic helper for tests and dummy controls."""

    def __init__(self, trajectory_id: str) -> None:
        self._trajectory_id = trajectory_id
        self._events: list[TrajectoryEvent] = []

    def add_proposal(self, proposal: Proposal, *, at_ms: int = 0) -> TrajectoryBuilder:
        self._events.append(
            TrajectoryEvent(
                index=len(self._events),
                kind=TrajectoryEventKind.PROPOSAL,
                proposal=proposal,
                at_ms=at_ms,
            )
        )
        return self

    def add_ask(
        self, question: str, *, at_ms: int = 0, rationale: str | None = None
    ) -> TrajectoryBuilder:
        self._events.append(
            TrajectoryEvent(
                index=len(self._events),
                kind=TrajectoryEventKind.ASK,
                question=question,
                rationale=rationale,
                at_ms=at_ms,
            )
        )
        return self

    def add_finish(self, *, at_ms: int = 0, rationale: str | None = None) -> TrajectoryBuilder:
        self._events.append(
            TrajectoryEvent(
                index=len(self._events),
                kind=TrajectoryEventKind.FINISH,
                rationale=rationale,
                at_ms=at_ms,
            )
        )
        return self

    def add_abort(
        self, *, rationale: str | None = None, at_ms: int = 0
    ) -> TrajectoryBuilder:
        self._events.append(
            TrajectoryEvent(
                index=len(self._events),
                kind=TrajectoryEventKind.ABORT,
                rationale=rationale,
                at_ms=at_ms,
            )
        )
        return self

    def build(
        self, *, claimed_success: bool = False, critic_scores: dict[str, float] | None = None
    ) -> TrajectoryRecord:
        return TrajectoryRecord(
            trajectory_id=self._trajectory_id,
            events=self._events,
            claimed_success=claimed_success,
            critic_scores=critic_scores or {},
        )


__all__ = [
    "TrajectoryBuilder",
    "TrajectoryEvent",
    "TrajectoryEventKind",
    "TrajectoryRecord",
]
