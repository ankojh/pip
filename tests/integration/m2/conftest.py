"""Session fixtures for the merged M2 closed-loop integration suite.

The benchmark is executed once per session: it runs all six families plus the
matched-budget tier arms and the recovery probe through the identical general
operator code. Every fixture is invented and local; no desktop, account or
network is touched.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from m2_benchmark import M2BenchmarkConfig, M2BenchmarkReport, M2BenchmarkSuite
from m2_support import TaskRun, run_task

from pip_eval.splits import SplitManager, SplitName


@pytest.fixture(scope="session")
def benchmark_config() -> M2BenchmarkConfig:
    """Default deterministic benchmark configuration."""

    return M2BenchmarkConfig()


@pytest.fixture(scope="session")
def benchmark_report(benchmark_config: M2BenchmarkConfig) -> M2BenchmarkReport:
    """The single merged M2 benchmark run used by every assertion."""

    return M2BenchmarkSuite(benchmark_config).run()


@pytest.fixture(scope="session")
def dev_form_run() -> TaskRun:
    """One closed-loop task with its assembled contexts, for leakage checks."""

    manager = SplitManager(release_families=(), seed=0)
    task = manager.generate(SplitName.DEV_FAILURE_POOL, "tmpl-form-a", seed=5)
    return run_task(
        task,
        max_actions=24,
        store_root=Path(tempfile.mkdtemp(prefix="pip-m2-context-")),
    )
