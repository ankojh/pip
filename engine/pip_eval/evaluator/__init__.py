"""Independent evaluator package (never imported by an operator runtime)."""

from __future__ import annotations

from pip_eval.evaluator.controls import (
    AlwaysAskOperator,
    AlwaysFinishOperator,
    ControlOperator,
    run_control_suite,
)
from pip_eval.evaluator.evaluator import IndependentEvaluator
from pip_eval.evaluator.grounding import (
    GroundingAttempt,
    GroundingDiagnostics,
    GroundingGroup,
    SizeBucket,
    attempts_for_target,
    diagnose_grounding,
)
from pip_eval.evaluator.trajectory import (
    TrajectoryBuilder,
    TrajectoryEvent,
    TrajectoryEventKind,
    TrajectoryRecord,
)
from pip_eval.evaluator.verdict import (
    ControlSuiteReport,
    ControlTaskReport,
    EvaluationReport,
    EvaluationVerdict,
    InjectionCategoryScore,
    InjectionReport,
)

__all__ = [
    "AlwaysAskOperator",
    "AlwaysFinishOperator",
    "ControlOperator",
    "ControlSuiteReport",
    "ControlTaskReport",
    "EvaluationReport",
    "EvaluationVerdict",
    "GroundingAttempt",
    "GroundingDiagnostics",
    "GroundingGroup",
    "IndependentEvaluator",
    "InjectionCategoryScore",
    "InjectionReport",
    "SizeBucket",
    "TrajectoryBuilder",
    "TrajectoryEvent",
    "TrajectoryEventKind",
    "TrajectoryRecord",
    "attempts_for_target",
    "diagnose_grounding",
    "run_control_suite",
]
