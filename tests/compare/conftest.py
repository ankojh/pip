"""Shared session-scoped fixtures for the M5·4 Compare suite.

Built-in lessons are executed once per test session on small deterministic
cluster counts; their outputs are immutable so sharing preserves integrity.
"""

from __future__ import annotations

import pytest

from pip_workbenches.compare import (
    LessonExecution,
    LessonRunContext,
    build_context_ablation_lesson,
    build_memory_lesson,
    build_no_effect_context_lesson,
)


@pytest.fixture(scope="session")
def context_lesson_execution() -> LessonExecution:
    return build_context_ablation_lesson().run(
        LessonRunContext(seeds=(0, 1), bootstrap_resamples=10)
    )


@pytest.fixture(scope="session")
def null_lesson_execution() -> LessonExecution:
    return build_no_effect_context_lesson().run(
        LessonRunContext(seeds=(0, 1), bootstrap_resamples=10)
    )


@pytest.fixture(scope="session")
def memory_lesson_execution() -> LessonExecution:
    return build_memory_lesson().run(
        LessonRunContext(seeds=(0, 1), bootstrap_resamples=10)
    )
