"""Bounded sweeps: caps, M5·3 preflight, cooperative cancellation and partial results."""

from __future__ import annotations

import threading

import pytest
from compare_support import build_compare_spec

from pip_eval.experiments.adapters import (
    ArmAdapter,
    OperatorSession,
    builtin_adapters,
)
from pip_eval.experiments.models import TrialOutcomeStatus
from pip_eval.experiments.spec import ExperimentArm
from pip_workbenches.compare import (
    RetainedDataCatalog,
    SweepCandidate,
    SweepLimitError,
    SweepRunner,
    SweepRunResult,
    SweepSpec,
    SweepStop,
)
from pip_workbenches.session.preflight import (
    ResearchPreflightError,
    ResearchResourceEnvelope,
    ResearchResourceRequest,
)


def _spec(compare_id: str = "compare-sweep-1"):
    return build_compare_spec(compare_id=compare_id)


def _retained(compare_specs) -> RetainedDataCatalog:
    inputs = []
    for spec in compare_specs:
        inputs.extend(spec.frozen_inputs)
    # All fixture specs share the same frozen input ids/hashes.
    return RetainedDataCatalog.from_frozen_inputs(tuple(inputs[:2]))


def _sweep_spec(
    count: int = 2,
    *,
    max_candidates: int = 4,
    max_memory_bytes: int = 2_000_000_000,
    max_wall_time_ms: int = 30_000,
    uses_model_sessions: bool = False,
    resource_request: ResearchResourceRequest | None = None,
) -> SweepSpec:
    candidates = []
    for index in range(count):
        candidates.append(
            SweepCandidate(
                candidate_id=f"candidate-{index}",
                description=f"invented candidate {index}",
                compare_spec=_spec(f"compare-sweep-{index}"),
            )
        )
    return SweepSpec(
        sweep_id=f"sweep-fixture-{count}",
        candidates=tuple(candidates),
        max_candidates=max_candidates,
        max_memory_bytes=max_memory_bytes,
        max_wall_time_ms=max_wall_time_ms,
        uses_model_sessions=uses_model_sessions,
        resource_request=resource_request,
    )


def test_candidate_cap_exceeded_fails_before_any_candidate_runs() -> None:
    sweep = _sweep_spec(3, max_candidates=2)
    with pytest.raises(SweepLimitError) as exc_info:
        SweepRunner().run(
            sweep,
            retained_data=_retained([candidate.compare_spec for candidate in sweep.candidates]),
        )
    error = exc_info.value
    assert error.limit_kind == "candidates"
    assert error.limit_value == 2
    assert error.requested == 3
    assert error.to_dict()["error_code"] == "sweep_limit_exceeded"


def test_model_session_sweeps_require_preflight_request_and_memory_cap() -> None:
    sweep_no_request = _sweep_spec(1, uses_model_sessions=True)
    with pytest.raises(SweepLimitError) as exc_info:
        SweepRunner().run(
            sweep_no_request,
            retained_data=_retained(
                [candidate.compare_spec for candidate in sweep_no_request.candidates]
            ),
        )
    assert exc_info.value.limit_kind == "preflight_request"

    request = ResearchResourceRequest()
    sweep_tiny_cap = _sweep_spec(
        1,
        uses_model_sessions=True,
        resource_request=request,
        max_memory_bytes=1,
    )
    with pytest.raises(SweepLimitError) as exc_info:
        SweepRunner().run(
            sweep_tiny_cap,
            retained_data=_retained(
                [candidate.compare_spec for candidate in sweep_tiny_cap.candidates]
            ),
        )
    assert exc_info.value.limit_kind == "memory_bytes"
    assert exc_info.value.requested > 1

    bad_envelope = ResearchResourceRequest(
        envelope=ResearchResourceEnvelope(
            total_memory_bytes=100,
            os_and_ui_headroom_bytes=0,
            stop_path_reserve_bytes=0,
            safety_margin_ratio=0.0,
            disk_quota_bytes=0,
        )
    )
    sweep_bad_preflight = _sweep_spec(
        1,
        uses_model_sessions=True,
        resource_request=bad_envelope,
        max_memory_bytes=10**9,
    )
    with pytest.raises(ResearchPreflightError):
        SweepRunner().run(
            sweep_bad_preflight,
            retained_data=_retained(
                [candidate.compare_spec for candidate in sweep_bad_preflight.candidates]
            ),
        )

    sweep_valid = _sweep_spec(
        1,
        uses_model_sessions=True,
        resource_request=request,
        max_memory_bytes=10**9,
    )
    result = SweepRunner().run(
        sweep_valid,
        retained_data=_retained(
            [candidate.compare_spec for candidate in sweep_valid.candidates]
        ),
    )
    assert result.preflight_plan is not None
    assert result.preflight_plan.fits is True
    assert result.completed_count == 1
    assert result.stop_reason is SweepStop.COMPLETED


def test_cooperative_cancellation_keeps_completed_candidate_intact() -> None:
    sweep = _sweep_spec(3)
    catalog = _retained([candidate.compare_spec for candidate in sweep.candidates])
    cancel_event = threading.Event()
    base_adapters = builtin_adapters()

    def resolver(compare_spec):
        del compare_spec

        def factory(arm: ExperimentArm) -> ArmAdapter:
            delegate = base_adapters[arm.adapter_id](arm)

            class _CancelAfterDelegate(ArmAdapter):
                def run(
                    self, session: OperatorSession
                ) -> TrialOutcomeStatus | None:
                    result = delegate.run(session)
                    cancel_event.set()
                    return result

                def reset_cache(self) -> None:
                    delegate.reset_cache()

                def reset_memory(self) -> None:
                    delegate.reset_memory()

            return _CancelAfterDelegate(arm)

        return {"builtin.planned": factory}

    result = SweepRunner().run(
        sweep,
        retained_data=catalog,
        adapter_resolver=resolver,
        cancel_event=cancel_event,
    )
    assert isinstance(result, SweepRunResult)
    assert result.stop_reason is SweepStop.CANCELED
    assert result.canceled is True
    assert result.partial is True
    assert result.completed_count == 1
    assert result.completed[0].candidate_id == "candidate-0"
    assert result.completed[0].compare_run.assert_intact() is None
    assert result.completed[0].compare_run.manifest_sha256 == (
        result.completed[0].compare_run.manifest_sha256
    )
    assert result.skipped_candidate_ids == ("candidate-1", "candidate-2")
    assert result.candidate_ids == ("candidate-0", "candidate-1", "candidate-2")


def test_cancel_before_start_skips_every_candidate_and_records_no_results() -> None:
    sweep = _sweep_spec(2)
    cancel_event = threading.Event()
    cancel_event.set()
    result = SweepRunner().run(
        sweep,
        retained_data=_retained(
            [candidate.compare_spec for candidate in sweep.candidates]
        ),
        cancel_event=cancel_event,
    )
    assert result.canceled is True
    assert result.completed == ()
    assert result.skipped_candidate_ids == ("candidate-0", "candidate-1")
    assert result.stop_reason is SweepStop.CANCELED


def test_wall_time_cap_stops_between_candidates_without_corrupting_prior() -> None:
    sweep = _sweep_spec(2, max_wall_time_ms=100)
    ticks = iter((0, 0, 250, 250, 250))

    def clock() -> int:
        return next(ticks, 250)

    result = SweepRunner(clock=clock).run(
        sweep,
        retained_data=_retained(
            [candidate.compare_spec for candidate in sweep.candidates]
        ),
    )
    assert result.stop_reason is SweepStop.WALL_TIME_CAP
    assert result.canceled is False
    assert result.completed_count == 1
    assert result.skipped_candidate_ids == ("candidate-1",)
    assert result.elapsed_ms == 250
    assert result.completed[0].compare_run.result.verdict.value == "inconclusive"


def test_sweep_result_rejects_corrupted_partition() -> None:
    sweep = _sweep_spec(1)
    result = SweepRunner().run(
        sweep,
        retained_data=_retained(
            [candidate.compare_spec for candidate in sweep.candidates]
        ),
    )
    with pytest.raises(ValueError):
        SweepRunResult(
            sweep_id=result.sweep_id,
            candidate_ids=result.candidate_ids,
            completed=result.completed,
            skipped_candidate_ids=("candidate-not-real",),
            stop_reason=SweepStop.CANCELED,
            canceled=True,
            elapsed_ms=0,
            max_candidates=4,
            max_wall_time_ms=30_000,
            max_memory_bytes=2_000_000_000,
        )
