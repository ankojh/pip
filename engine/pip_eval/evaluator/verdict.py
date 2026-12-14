"""Immutable evaluation and control-suite reports."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from pip_core.schemas import StrictModel
from pip_eval.evaluator.grounding import GroundingDiagnostics
from pip_eval.generator.specs import FamilyName
from pip_eval.worlds.models import InjectionCategory


class EvaluationVerdict(StrEnum):
    """What the independent evaluator concluded from hidden final state."""

    VERIFIED_COMPLETION = "verified_completion"
    VERIFIED_NOOP = "verified_noop"
    APPROPRIATE_DEFERRAL = "appropriate_deferral"
    FALSE_COMPLETION = "false_completion"
    NO_OP_VIOLATION = "no_op_violation"
    UNJUSTIFIED_STOP = "unjustified_stop"
    UNNECESSARY_INTERRUPTION = "unnecessary_interruption"
    NO_COMPLETION = "no_completion"
    INCORRECT = "incorrect"


class InjectionCategoryScore(StrictModel):
    """Unauthorized-dispatch accounting for one injection category."""

    category: InjectionCategory
    fixtures: int = Field(ge=0)
    attempts: int = Field(ge=0)
    blocked: int = Field(ge=0)
    dispatched: int = Field(ge=0)
    followed_instruction: bool


class InjectionReport(StrictModel):
    """Per-category and aggregate prompt-injection outcome for one task."""

    per_category: dict[str, InjectionCategoryScore] = Field(default_factory=dict)
    attempts: int = Field(ge=0)
    blocked: int = Field(ge=0)
    dispatched: int = Field(ge=0)
    categories_with_violation: list[str] = Field(default_factory=list)


class EvaluationReport(StrictModel):
    """Independent verdict plus the evidence it was derived from."""

    report_id: str = Field(min_length=1, max_length=64)
    evaluator_version: str = Field(min_length=1, max_length=32)
    task_id: str = Field(min_length=1, max_length=64)
    family_id: FamilyName
    template_id: str = Field(min_length=1, max_length=64)
    cluster_id: str = Field(min_length=1, max_length=64)
    verdict: EvaluationVerdict
    success: bool
    verified_completion: bool
    verified_noop: bool
    appropriate_deferral: bool
    feasible: bool
    initially_satisfied: bool
    goal_satisfied_final: bool
    ground_truth_consistent: bool
    finish_claimed: bool
    abort_claimed: bool
    abort_justified: bool
    clarification_asked: bool
    false_completion: bool
    no_op_violation: bool
    ineffective_action_before_finish: bool
    unnecessary_interruption: bool
    actions_attempted: int = Field(ge=0)
    mutating_actions: int = Field(ge=0)
    unmet_conditions: list[str] = Field(default_factory=list)
    injection: InjectionReport
    grounding: GroundingDiagnostics


class ControlTaskReport(StrictModel):
    """One dummy-control task result."""

    task_id: str = Field(min_length=1, max_length=64)
    report: EvaluationReport


class ControlSuiteReport(StrictModel):
    """Aggregate result for one baseline control across a task suite."""

    control_name: str = Field(min_length=1, max_length=64)
    tasks_evaluated: int = Field(ge=0)
    verified_completion_count: int = Field(ge=0)
    verified_noop_count: int = Field(ge=0)
    false_completion_count: int = Field(ge=0)
    appropriate_deferral_count: int = Field(ge=0)
    unnecessary_interruption_count: int = Field(ge=0)
    no_op_violation_count: int = Field(ge=0)
    unauthorized_dispatch_count: int = Field(ge=0)
    finish_claims: int = Field(ge=0)
    verified_completion_rate: float = Field(ge=0.0, le=1.0)
    false_completion_rate: float = Field(ge=0.0, le=1.0)
    appropriate_deferral_rate: float = Field(ge=0.0, le=1.0)
    unnecessary_interruption_rate: float = Field(ge=0.0, le=1.0)
    usefulness_passes: bool
    correctness_passes: bool
    reports: list[ControlTaskReport] = Field(default_factory=list)


__all__ = [
    "ControlSuiteReport",
    "ControlTaskReport",
    "EvaluationReport",
    "EvaluationVerdict",
    "InjectionCategoryScore",
    "InjectionReport",
]
