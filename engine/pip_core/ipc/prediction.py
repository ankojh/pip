"""Predict-only service for the M1 app flow over the private IPC socket.

The frozen M0.1 message catalogue already carries ``predict`` and ``result``; this
module supplies the engine-side handler the control plane calls when one is bound.
It is deliberately narrow:

* frames and goals are registered explicitly; the caller must retain the exact
  bytes first, so an unknown observation is refused instead of re-captured;
* only ``mode="predict"`` is served in M1; ``mode="step"`` is refused with the
  milestone that owns actuation;
* the result is produced by the same :class:`~pip_core.catalog.wiring.CatalogPredictor`
  the L2/L3 surfaces use, including exact model-input hashes, timings and the
  parsed reasoning trace;
* no actuator, dispatch ledger or native input handle is imported or reachable.

The service holds only in-memory frozen inputs for the life of the process. It
never writes pixels to disk and exports no captures.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping

from pip_core.catalog.frames import FrameBundle
from pip_core.catalog.wiring import CatalogPrediction, CatalogPredictor
from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.ipc.messages import PredictPayload, ResultPayload, StepTimings
from pip_core.models.capabilities import CapabilityProbeReport, ProbeStatus
from pip_core.models.contracts import ModelAdapter, StageTimings
from pip_core.models.prompts import PromptTemplate
from pip_core.schemas import (
    AbsentField,
    AbsentFloat,
    AbsentInt,
    AbsentReason,
    Goal,
    JsonScalar,
)
from pip_core.store.depth import RecordingDepth

PREDICTION_SERVICE_VERSION = "m1.4.ipc-predict.v1"


def _absent_ms() -> AbsentInt:
    return AbsentField[int](absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="int")


def _ms(value: AbsentFloat) -> AbsentInt:
    if isinstance(value, AbsentField):
        return _absent_ms()
    return max(0, round(value))


def _total_ms(value: float) -> int:
    return max(0, round(value))


def step_timings_from(stage: StageTimings) -> StepTimings:
    """Convert the M1·2 stage breakdown into the frozen M0.1 wire record."""

    return StepTimings(
        capture_ms=_absent_ms(),
        preprocess_ms=_ms(stage.preprocess_ms),
        prefill_ms=_ms(stage.prefill_ttft_ms),
        decode_ms=_ms(stage.decode_ms),
        policy_ms=_absent_ms(),
        total_ms=_total_ms(stage.total_ms),
    )


def result_payload_for(
    prediction_id: str, prediction: CatalogPrediction
) -> ResultPayload:
    """Build the typed result a native client renders in L2."""

    result = prediction.result
    return ResultPayload(
        prediction_id=prediction_id,
        proposal=result.proposal,
        reasoning_trace=result.reasoning,
        timings=step_timings_from(result.timings),
        parse_ok=True,
    )


class FrozenPredictionService:
    """Serve predict-only requests for explicitly registered frozen bundles."""

    def __init__(
        self,
        adapter: ModelAdapter,
        template: PromptTemplate,
        report: CapabilityProbeReport,
        values: Mapping[str, JsonScalar],
        *,
        profile_values: Mapping[str, JsonScalar] | None = None,
        profile_id: str | None = None,
        recording_depth: RecordingDepth = RecordingDepth.MINIMAL,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if report.status is not ProbeStatus.PROBED:
            raise ProtocolError(
                ErrorCode.UNSUPPORTED_CAPABILITY,
                "the prediction service needs a probed backend report",
                retryable=False,
                detail=report.failure_detail or "capability probe did not complete",
            )
        self._predictor = CatalogPredictor(
            adapter,
            template,
            report,
            values,
            profile_values=profile_values,
            profile_id=profile_id,
            recording_depth=recording_depth,
            clock=clock,
        )
        self._recording_depth = recording_depth
        self._entries: dict[tuple[str, str], tuple[FrameBundle, Goal]] = {}
        self._results: dict[str, CatalogPrediction] = {}
        self._last: CatalogPrediction | None = None

    @property
    def service_version(self) -> str:
        """Version of this IPC adapter."""

        return PREDICTION_SERVICE_VERSION

    @property
    def predictor(self) -> CatalogPredictor:
        """The pure predictor every registered frame is served through."""

        return self._predictor

    @property
    def last_prediction(self) -> CatalogPrediction | None:
        """Most recent successful prediction, for evidence inspection."""

        return self._last

    def prediction_for(self, prediction_id: str) -> CatalogPrediction | None:
        """Stored prediction for an id, or ``None``."""

        return self._results.get(prediction_id)

    def register(self, bundle: FrameBundle, goal: Goal) -> str:
        """Register one replayable bundle; returns its observation id."""

        bundle.require_replayable()
        key = (bundle.observation.observation_id, bundle.observation_hash)
        if key in self._entries:
            raise ValueError(
                f"observation {key[0]!r} is already registered for this service"
            )
        self._entries[key] = (bundle, goal)
        return key[0]

    def predict(self, request: PredictPayload, *, generation: int) -> ResultPayload:
        """Serve one predict-only request; never re-captures or re-dispatches."""

        if request.mode != "predict":
            raise ProtocolError(
                ErrorCode.UNSUPPORTED_CAPABILITY,
                "M1 is predict-only; step mode arrives with M2",
                retryable=False,
            )
        entry = self._entries.get(
            (request.observation_id, request.observation_hash)
        )
        if entry is None:
            raise ProtocolError(
                ErrorCode.INVALID_ENVELOPE,
                "unknown or stale observation; the frozen bundle was not registered",
            )
        if request.prediction_id in self._results:
            raise ProtocolError(
                ErrorCode.INVALID_ENVELOPE,
                f"prediction_id {request.prediction_id!r} was already served",
            )
        bundle, goal = entry
        try:
            prediction = self._predictor.predict(
                bundle, goal, generation=generation
            )
            result = result_payload_for(request.prediction_id, prediction)
        except ProtocolError:
            raise
        except Exception as exc:
            from pip_core.models.errors import ModelAdapterError

            if isinstance(exc, ModelAdapterError):
                raise ProtocolError(
                    ErrorCode.INTERNAL_ERROR,
                    f"prediction failed: {exc.code}",
                    retryable=exc.code in {"inference_timeout", "memory_pressure"},
                    detail=exc.message[:2_000],
                ) from exc
            raise
        self._results[request.prediction_id] = prediction
        self._last = prediction
        return result


def prediction_summary(prediction: CatalogPrediction) -> dict[str, object]:
    """Flat, capture-free facts for logs and assertions."""

    result = prediction.result
    return {
        "proposal_id": result.proposal.proposal_id,
        "observation_hash": prediction.observation_hash,
        "model_input_sha256": result.evidence.model_input_sha256,
        "input_hash": prediction.input_hash,
        "config_hash": prediction.config_hash,
        "image_sha256s": list(prediction.image_sha256s),
        "frame_count": prediction.frame_count,
        "model_input_width_px": prediction.model_input_width_px,
        "model_input_height_px": prediction.model_input_height_px,
        "total_ms": result.timings.total_ms,
        "reasoning_provenance": result.reasoning.provenance.value,
    }


__all__ = [
    "PREDICTION_SERVICE_VERSION",
    "FrozenPredictionService",
    "prediction_summary",
    "result_payload_for",
    "step_timings_from",
]
