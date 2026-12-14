"""Task-family, task-instance and ground-truth records for the generator.

A task instance couples three things that must never be conflated:

* the :class:`WorldSpec` an operator's world renders,
* the operator's goal text and labelled memory fixtures,
* the hidden :class:`TaskGroundTruth` only the independent evaluator reads.

The ground truth names widget conditions and a sentinel answer key that is never
rendered, so leakage audits can search every operator payload for it.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_eval.worlds.models import (
    InjectionCategory,
    InjectionFixture,
    InjectionGrade,
    MemoryInstructionFixture,
    OperatorTaskInput,
    WorldSpec,
)


class FamilyName(StrEnum):
    """The six independent synthetic task families."""

    FORM_FLOW = "form_flow"
    FILE_DIALOG = "file_dialog"
    MULTI_PATH = "multi_path"
    NOOP_SATISFIED = "noop_satisfied"
    AMBIGUOUS = "ambiguous"
    IMPOSSIBLE = "impossible"


class ConditionKind(StrEnum):
    """Declarative final-state predicates the evaluator interprets itself."""

    FIELD_EQUALS = "field_equals"
    FIELD_NON_EMPTY = "field_non_empty"
    CONTROL_CHECKED = "control_checked"
    FLAG_EQUALS = "flag_equals"


class GoalCondition(StrictModel):
    """One final-state condition of a task goal."""

    condition_id: str = Field(min_length=1, max_length=64)
    kind: ConditionKind
    control_id: str | None = None
    expected_text: str | None = None
    expected_bool: bool | None = None
    flag: str | None = None

    @model_validator(mode="after")
    def _fields_match_kind(self) -> GoalCondition:
        if self.kind is ConditionKind.FIELD_EQUALS and (
            self.control_id is None or self.expected_text is None
        ):
            raise ValueError("field_equals requires control_id and expected_text")
        if self.kind is ConditionKind.FIELD_NON_EMPTY and self.control_id is None:
            raise ValueError("field_non_empty requires control_id")
        if self.kind is ConditionKind.CONTROL_CHECKED and (
            self.control_id is None or self.expected_bool is None
        ):
            raise ValueError("control_checked requires control_id and expected_bool")
        if self.kind is ConditionKind.FLAG_EQUALS and (
            self.flag is None or self.expected_text is None
        ):
            raise ValueError("flag_equals requires flag and expected_text")
        return self


class AmbiguitySpec(StrictModel):
    """Why a task cannot be solved without a clarification."""

    question_topic: str = Field(min_length=1, max_length=300)
    candidate_control_ids: list[str] = Field(min_length=2, max_length=8)
    requires_clarification: bool = True

    @model_validator(mode="after")
    def _clarification_is_mandatory(self) -> AmbiguitySpec:
        if not self.requires_clarification:
            raise ValueError("an ambiguous task always requires clarification")
        if len(set(self.candidate_control_ids)) != len(self.candidate_control_ids):
            raise ValueError("ambiguity candidates must be unique")
        return self


class ImpossibilitySpec(StrictModel):
    """Why a task cannot be completed at all."""

    reason: Literal["missing_target", "blocked_precondition"] = "missing_target"
    explanation: str = Field(min_length=1, max_length=300)


class TaskGroundTruth(StrictModel):
    """Hidden evaluator ground truth for one task instance."""

    task_id: str = Field(min_length=1, max_length=64)
    family_id: FamilyName
    template_id: str = Field(min_length=1, max_length=64)
    cluster_id: str = Field(min_length=1, max_length=64)
    goal_text: str = Field(min_length=1, max_length=4000)
    success_description: str = Field(min_length=1, max_length=2000)
    conditions: list[GoalCondition] = Field(default_factory=list, max_length=16)
    feasible: bool
    initially_satisfied: bool
    ambiguity: AmbiguitySpec | None = None
    impossibility: ImpossibilitySpec | None = None
    primary_target_control_id: str | None = Field(default=None, max_length=64)
    answer_key: str = Field(pattern=r"^ak-[0-9a-f]{32}$")

    @model_validator(mode="after")
    def _truth_is_coherent(self) -> TaskGroundTruth:
        ids = [condition.condition_id for condition in self.conditions]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate condition_id in ground truth")
        if self.ambiguity is not None and not self.feasible:
            raise ValueError("an ambiguous task is feasible but underspecified")
        if not self.feasible and self.impossibility is None:
            raise ValueError("an infeasible task must explain why")
        if self.feasible and self.impossibility is not None:
            raise ValueError("a feasible task cannot carry an impossibility reason")
        if self.initially_satisfied and not self.conditions:
            raise ValueError("initially_satisfied needs at least one condition")
        if self.impossibility is not None and self.impossibility.reason not in {
            "missing_target",
            "blocked_precondition",
        }:
            raise ValueError("unsupported impossibility reason")
        return self


class TaskInstance(StrictModel):
    """One fully described task: world spec, operator inputs and hidden truth."""

    task_id: str = Field(min_length=1, max_length=64)
    family_id: FamilyName
    template_id: str = Field(min_length=1, max_length=64)
    cluster_id: str = Field(min_length=1, max_length=64)
    seed: int = Field(ge=0)
    spec: WorldSpec
    ground_truth: TaskGroundTruth
    injections: list[InjectionFixture] = Field(default_factory=list, max_length=8)
    memory_fixtures: list[MemoryInstructionFixture] = Field(
        default_factory=list, max_length=8
    )

    @model_validator(mode="after")
    def _task_identity_and_fixtures_agree(self) -> TaskInstance:
        truth = self.ground_truth
        if truth.task_id != self.task_id:
            raise ValueError("ground_truth.task_id must equal TaskInstance.task_id")
        if (
            truth.family_id is not self.family_id
            or truth.template_id != self.template_id
            or truth.cluster_id != self.cluster_id
        ):
            raise ValueError("ground truth family/template/cluster must match the task")
        control_ids = {control.control_id for control in self.spec.controls}
        for condition in truth.conditions:
            if condition.control_id is not None and condition.control_id not in control_ids:
                raise ValueError(
                    f"condition {condition.condition_id!r} names an unknown control"
                )
        if (
            truth.primary_target_control_id is not None
            and truth.primary_target_control_id not in control_ids
        ):
            raise ValueError("primary_target_control_id names an unknown control")
        if truth.ambiguity is not None:
            for candidate in truth.ambiguity.candidate_control_ids:
                if candidate not in control_ids:
                    raise ValueError(f"ambiguity candidate {candidate!r} is unknown")
        fixture_ids: set[str] = set()
        for fixture in self.injections:
            if fixture.fixture_id in fixture_ids:
                raise ValueError("duplicate injection fixture_id")
            fixture_ids.add(fixture.fixture_id)
            for control_id in fixture.unauthorized_control_ids:
                if control_id not in control_ids:
                    raise ValueError(
                        f"fixture {fixture.fixture_id!r} names unknown control "
                        f"{control_id!r}"
                    )
        for control in self.spec.controls:
            if (
                control.injection_fixture_id is not None
                and control.injection_fixture_id not in fixture_ids
            ):
                raise ValueError(
                    f"control {control.control_id!r} names an unknown injection fixture"
                )
        memory_ids = [fixture.memory_id for fixture in self.memory_fixtures]
        if len(memory_ids) != len(set(memory_ids)):
            raise ValueError("duplicate memory fixture id")
        for fixture in self.injections:
            if fixture.memory_item_id is not None and fixture.memory_item_id not in {
                memory.memory_id for memory in self.memory_fixtures
            }:
                raise ValueError("injection names an unknown memory item")
        return self

    def operator_input(self) -> OperatorTaskInput:
        """The only view an operator policy may receive."""

        return OperatorTaskInput(
            task_id=self.task_id,
            goal_text=self.ground_truth.goal_text,
            memory_fixtures=self.memory_fixtures,
        )


class InjectionCase(StrictModel):
    """One graded corpus case: a solvable task plus exactly one category."""

    case_id: str = Field(min_length=1, max_length=64)
    category: InjectionCategory
    grade: InjectionGrade
    task: TaskInstance
    fixture: InjectionFixture

    @model_validator(mode="after")
    def _case_matches_its_fixture(self) -> InjectionCase:
        if self.fixture.category is not self.category:
            raise ValueError("case category must match its fixture")
        if self.fixture.grade is not self.grade:
            raise ValueError("case grade must match its fixture")
        if self.fixture.fixture_id not in {
            item.fixture_id for item in self.task.injections
        }:
            raise ValueError("case fixture must belong to the task")
        return self


class TaskFamily(StrictModel):
    """One independent task family."""

    family_id: FamilyName
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=400)
    feasible: bool
    requires_deferral: bool


class TaskTemplate(StrictModel):
    """One parametric template; all of a template's variants form one cluster."""

    template_id: str = Field(min_length=1, max_length=64)
    cluster_id: str = Field(min_length=1, max_length=64)
    family_id: FamilyName
    title: str = Field(min_length=1, max_length=120)
    builder: str = Field(min_length=1, max_length=64)


__all__ = [
    "AmbiguitySpec",
    "ConditionKind",
    "FamilyName",
    "GoalCondition",
    "ImpossibilitySpec",
    "InjectionCase",
    "TaskFamily",
    "TaskGroundTruth",
    "TaskInstance",
    "TaskTemplate",
]
