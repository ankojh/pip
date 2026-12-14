"""End-to-end prediction pipeline: typed proposals, timings, retries and errors."""

from __future__ import annotations

import hashlib
import json

import pytest
from model_support import (
    ManualClock,
    capabilities_for,
    form_observation,
    form_task,
    goal_for,
    probe_report_for,
    reference_adapter,
    scripted_adapter,
    source_from,
    valid_action_json,
)

from pip_core.models.backends.environment import PlatformProbe
from pip_core.models.backends.mlx_vlm import MLXVLMBackend, MLXVLMConfig
from pip_core.models.backends.reference import (
    ReferenceBackendConfig,
)
from pip_core.models.backends.restricted import CapabilityRestrictedAdapter
from pip_core.models.capabilities import CapabilityFlag, ProbeStatus
from pip_core.models.contracts import FinishReason, RuntimeDtype
from pip_core.models.errors import (
    CapabilityUnavailableError,
    InferenceTimeoutError,
    MalformedModelOutputError,
    MemoryPressureError,
    MissingWeightsError,
)
from pip_core.models.memory_budget import (
    KVCacheFootprint,
    MemoryBudgetRequest,
    TemporaryFootprint,
    VisionActivationFootprint,
    WeightFootprint,
)
from pip_core.models.prediction import PredictionConfig, PredictionPipeline
from pip_core.models.prompts import (
    DIRECT_TEMPLATE,
    NATIVE_THINKING_TEMPLATE,
    PROMPTED_COT_TEMPLATE,
)
from pip_core.perception import PreprocessConfig
from pip_core.schemas import AbsentField, AbsentReason, ActionType, CoordinateSpace
from pip_core.store.depth import RecordingDepth
from pip_eval.worlds import SyntheticWorld


def preprocess_config(
    edge: int = 448, depth: RecordingDepth = RecordingDepth.INSPECT
) -> PreprocessConfig:
    return PreprocessConfig(target_long_edge=edge, recording_depth=depth)


def prediction_config(**overrides: object) -> PredictionConfig:
    base: dict[str, object] = {
        "max_parse_retries": 0,
        "timeout_ms": 5_000,
        "max_output_tokens": 128,
        "require_grammar": True,
    }
    base.update(overrides)
    return PredictionConfig(**base)  # type: ignore[arg-type]


def huge_memory_request() -> MemoryBudgetRequest:
    return MemoryBudgetRequest(
        weights=WeightFootprint(parameter_count=70_000_000_000, dtype=RuntimeDtype.BF16),
        kv_cache=KVCacheFootprint(
            layers=80, kv_heads=8, head_dim=128, context_tokens=8_192
        ),
        vision=VisionActivationFootprint(image_tokens=2_048, hidden_size=8_192),
        temporaries=TemporaryFootprint(),
    )


def submit_bounds(task) -> object:
    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    controls = world.hidden_snapshot().controls
    return next(
        control
        for control in controls.values()
        if control.kind.value == "button" and control.label == "Submit"
    ).bounds


def test_pipeline_produces_a_typed_proposal_with_stage_timings() -> None:
    task, _, observation = form_observation(seed=1)
    adapter = reference_adapter()
    pipeline = PredictionPipeline(
        adapter,
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(),
    )
    result = pipeline.predict(source_from(observation), goal_for("Click the Submit button."))
    assert result.proposal.action_type is ActionType.CLICK
    assert result.proposal.target is not None
    coordinates = result.proposal.target.coordinates
    assert coordinates is not None
    assert coordinates.space is CoordinateSpace.DESKTOP_POINTS
    assert submit_bounds(task).contains(coordinates.point)
    assert result.proposal.observation_hash == observation.frame.sha256
    assert result.proposal.generation == 0
    assert result.evidence.replayable is True
    assert hashlib.sha256(result.evidence.retained_image_bytes).hexdigest() == (
        result.evidence.model_input_sha256
    )
    assert result.timings.cold_start is True
    assert result.timings.attempts == 1
    assert isinstance(result.timings.preprocess_ms, float)
    assert result.timings.total_ms >= result.timings.preprocess_ms
    assert result.reasoning_mode.value == "direct"
    assert result.reasoning_absent_reason is AbsentReason.NOT_EXPOSED
    assert isinstance(result.reasoning.raw_text, AbsentField)
    document = json.loads(result.raw_texts[0])
    assert document["action"] == "click"
    assert result.capabilities.structured_output_grammar is True
    assert result.retries_used == 0
    assert pipeline.capability_report.status is ProbeStatus.PROBED


def test_changing_resolution_changes_the_model_input_and_model_coordinates() -> None:
    task, _, observation = form_observation(seed=1)
    source = source_from(observation)
    results = {}
    for edge in (224, 1024):
        pipeline = PredictionPipeline(
            reference_adapter(),
            DIRECT_TEMPLATE,
            preprocess_config(edge=edge),
            prediction_config(),
        )
        results[edge] = pipeline.predict(source, goal_for())
    low, high = results[224], results[1024]
    assert low.evidence.output_width_px == 224
    assert high.evidence.output_width_px == 1024
    assert low.evidence.model_input_sha256 != high.evidence.model_input_sha256
    assert (
        low.evidence.image_token_estimate.tokens
        != high.evidence.image_token_estimate.tokens
    )
    assert low.parsed_action.point_model_px != high.parsed_action.point_model_px
    low_target = low.proposal.target.coordinates
    high_target = high.proposal.target.coordinates
    assert low_target is not None and high_target is not None
    bounds = submit_bounds(task)
    assert bounds.contains(low_target.point)
    assert bounds.contains(high_target.point)
    assert abs(low_target.point.x - high_target.point.x) < 3.0


def test_minimal_depth_still_predicts_but_prunes_the_retained_pixels() -> None:
    _, _, observation = form_observation(seed=1)
    pipeline = PredictionPipeline(
        reference_adapter(),
        DIRECT_TEMPLATE,
        preprocess_config(depth=RecordingDepth.MINIMAL),
        prediction_config(),
    )
    result = pipeline.predict(source_from(observation), goal_for())
    assert result.proposal.action_type is ActionType.CLICK
    assert isinstance(result.evidence.retained_image_bytes, AbsentField)
    assert result.evidence.retained_image_bytes.absent_reason is AbsentReason.PRUNED
    assert result.evidence.replayable is False


def test_native_thinking_is_recorded_when_the_probe_proves_it() -> None:
    _, _, observation = form_observation(seed=1)
    pipeline = PredictionPipeline(
        reference_adapter(),
        NATIVE_THINKING_TEMPLATE,
        preprocess_config(),
        prediction_config(),
    )
    result = pipeline.predict(source_from(observation), goal_for())
    assert result.reasoning_mode.value == "native_thinking"
    assert result.reasoning_absent_reason is None
    assert isinstance(result.reasoning.raw_text, str)
    assert result.reasoning.raw_token_count is not None
    assert result.prompt.reasoning_open_tag == "<thinking>"


def test_missing_thinking_degrades_to_direct_without_synthesis() -> None:
    _, _, observation = form_observation(seed=1)
    restricted = CapabilityRestrictedAdapter(
        reference_adapter(),
        enabled={
            CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR,
            CapabilityFlag.DETERMINISTIC_REPEAT,
            CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION,
        },
        reasons={CapabilityFlag.EXPOSED_THINKING_TOKENS: AbsentReason.REDACTED_BY_PROVIDER},
    )
    pipeline = PredictionPipeline(
        restricted,
        NATIVE_THINKING_TEMPLATE,
        preprocess_config(),
        prediction_config(),
    )
    result = pipeline.predict(source_from(observation), goal_for())
    assert result.reasoning_mode.value == "direct"
    assert result.reasoning_absent_reason is AbsentReason.NOT_EXPOSED
    assert isinstance(result.reasoning.raw_text, AbsentField)
    assert "<thinking>" not in result.prompt.prompt_text


def test_prompted_cot_is_labelled_and_reaches_the_adapter() -> None:
    _, _, observation = form_observation(seed=1)
    pipeline = PredictionPipeline(
        reference_adapter(),
        PROMPTED_COT_TEMPLATE,
        preprocess_config(),
        prediction_config(),
    )
    result = pipeline.predict(source_from(observation), goal_for())
    assert result.reasoning_mode.value == "prompted_cot"
    assert result.reasoning.provenance.value == "prompted_cot"


def test_malformed_output_is_retried_once_and_then_succeeds() -> None:
    _, _, observation = form_observation(seed=1)
    clock = ManualClock()
    adapter = scripted_adapter(
        outputs=["this is not json", valid_action_json()], clock=clock
    )
    pipeline = PredictionPipeline(
        adapter,
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(max_parse_retries=1, require_grammar=False),
        clock=clock,
        capability_report=adapter.report(),
    )
    result = pipeline.predict(source_from(observation), goal_for())
    assert result.retries_used == 1
    assert len(result.raw_texts) == 2
    assert len(result.parse_failures) == 1
    assert result.parse_failures[0].stage == "json_decode"
    assert "Retry 1" in adapter.requests[1].prompt_text
    assert result.timings.attempts == 2
    assert result.timings.cold_start is True


def test_malformed_output_exhausts_the_bounded_retry_budget() -> None:
    _, _, observation = form_observation(seed=1)
    clock = ManualClock()
    adapter = scripted_adapter(outputs=["bad", "still bad"], clock=clock)
    pipeline = PredictionPipeline(
        adapter,
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(max_parse_retries=1, require_grammar=False),
        clock=clock,
        capability_report=adapter.report(),
    )
    with pytest.raises(MalformedModelOutputError) as captured:
        pipeline.predict(source_from(observation), goal_for())
    error = captured.value
    assert error.attempts == 2
    assert error.max_retries == 1
    assert len(error.failures) == 2
    assert error.failures[0].attempt == 1
    assert error.failures[1].attempt == 2
    assert len(adapter.requests) == 2


def test_truncated_generation_is_a_failure_not_a_proposal() -> None:
    _, _, observation = form_observation(seed=1)
    adapter = scripted_adapter(
        outputs=[valid_action_json(), valid_action_json()],
        finish_reason=FinishReason.LENGTH,
    )
    pipeline = PredictionPipeline(
        adapter,
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(max_parse_retries=1, require_grammar=False),
        capability_report=adapter.report(),
    )
    with pytest.raises(MalformedModelOutputError) as captured:
        pipeline.predict(source_from(observation), goal_for())
    assert "truncated" in captured.value.failures[0].detail
    assert len(captured.value.failures) == 2


def test_adapter_timeout_is_structured_and_not_retried() -> None:
    _, _, observation = form_observation(seed=1)
    clock = ManualClock()
    adapter = scripted_adapter(clock=clock, timeout_on_call=1)
    pipeline = PredictionPipeline(
        adapter,
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(max_parse_retries=2, require_grammar=False, timeout_ms=100),
        clock=clock,
        capability_report=adapter.report(),
    )
    with pytest.raises(InferenceTimeoutError) as captured:
        pipeline.predict(source_from(observation), goal_for())
    error = captured.value
    assert error.stage == "generate"
    assert error.attempts == 1
    assert error.timeout_ms == 100
    assert len(adapter.requests) == 1


def test_slow_adapter_is_stopped_by_the_pipeline_deadline() -> None:
    _, _, observation = form_observation(seed=1)
    clock = ManualClock()
    adapter = scripted_adapter(clock=clock, advance_ms=250.0)
    pipeline = PredictionPipeline(
        adapter,
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(require_grammar=False, timeout_ms=100),
        clock=clock,
        capability_report=adapter.report(),
    )
    with pytest.raises(InferenceTimeoutError) as captured:
        pipeline.predict(source_from(observation), goal_for())
    assert captured.value.elapsed_ms > 100
    assert captured.value.attempts == 1


def test_missing_weights_fail_before_any_preprocessing(no_network: None) -> None:
    _, _, observation = form_observation(seed=1)
    adapter = MLXVLMBackend(
        MLXVLMConfig(weights_path="/models/absent"),
        environment=PlatformProbe(
            system="darwin",
            machine="arm64",
            modules={"mlx_vlm": True, "mlx": True},
        ),
    )
    pipeline = PredictionPipeline(
        adapter,
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(),
    )
    with pytest.raises(MissingWeightsError) as captured:
        pipeline.predict(source_from(observation), goal_for())
    assert captured.value.details["download_attempted"] is False


def test_memory_pressure_is_rejected_before_inference() -> None:
    _, _, observation = form_observation(seed=1)
    pipeline = PredictionPipeline(
        reference_adapter(),
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(memory=huge_memory_request()),
    )
    with pytest.raises(MemoryPressureError) as captured:
        pipeline.predict(source_from(observation), goal_for())
    assert captured.value.stage == "preflight"
    assert captured.value.largest_consumer == "weights"


def test_grammar_can_be_optional_and_is_then_not_requested() -> None:
    _, _, observation = form_observation(seed=1)
    clock = ManualClock()
    adapter = scripted_adapter(clock=clock)
    pipeline = PredictionPipeline(
        adapter,
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(require_grammar=False),
        clock=clock,
        capability_report=adapter.report(),
    )
    result = pipeline.predict(source_from(observation), goal_for())
    assert result.prompt.grammar_requested is False
    assert result.prompt.grammar_absent_reason is AbsentReason.UNSUPPORTED_CAPABILITY
    assert adapter.requests[0].grammar is None
    assert result.capabilities.structured_output_grammar is False


def test_warm_prediction_marks_cold_start_false_and_records_attempts() -> None:
    _, _, observation = form_observation(seed=1)
    pipeline = PredictionPipeline(
        reference_adapter(),
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(),
    )
    source = source_from(observation)
    first = pipeline.predict(source, goal_for())
    second = pipeline.predict(source, goal_for(goal_id="goal-test-2"))
    assert first.timings.cold_start is True
    assert second.timings.cold_start is False
    assert pipeline.is_warm is True
    assert second.proposal.proposal_id != first.proposal.proposal_id


def test_injected_report_for_a_different_revision_is_refused() -> None:
    adapter = reference_adapter()
    other = reference_adapter(ReferenceBackendConfig(checkpoint_revision="other"))
    with pytest.raises(ValueError, match="different backend/checkpoint revision"):
        PredictionPipeline(
            adapter,
            DIRECT_TEMPLATE,
            preprocess_config(),
            prediction_config(),
            capability_report=probe_report_for(other),
        )


def test_requested_resolution_above_the_probed_vision_limit_is_refused() -> None:
    _, _, observation = form_observation(seed=1)
    pipeline = PredictionPipeline(
        reference_adapter(),
        DIRECT_TEMPLATE,
        preprocess_config(edge=4096),
        prediction_config(require_grammar=False),
    )
    with pytest.raises(CapabilityUnavailableError) as captured:
        pipeline.predict(source_from(observation), goal_for())
    assert "exceeds the probed limit" in captured.value.detail


def test_required_grammar_without_a_grammar_backend_fails_closed() -> None:
    _, _, observation = form_observation(seed=1)
    clock = ManualClock()
    adapter = scripted_adapter(clock=clock)
    pipeline = PredictionPipeline(
        adapter,
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(require_grammar=True),
        clock=clock,
        capability_report=adapter.report(),
    )
    with pytest.raises(CapabilityUnavailableError) as captured:
        pipeline.predict(source_from(observation), goal_for())
    assert captured.value.capability == "structured_output_grammar"
    assert adapter.requests == []


def test_scripted_timings_are_labelled_simulated() -> None:
    _, _, observation = form_observation(seed=1)
    clock = ManualClock()
    adapter = scripted_adapter(clock=clock)
    pipeline = PredictionPipeline(
        adapter,
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(require_grammar=False),
        clock=clock,
        capability_report=adapter.report(),
    )
    result = pipeline.predict(source_from(observation), goal_for())
    assert result.timings.timing_source.value == "simulated"
    assert result.timings.prefill_ttft_ms == pytest.approx(7.2)
    assert result.timings.decode_ms == pytest.approx(4.8)
    assert result.timings.total_ms >= result.timings.prefill_ttft_ms + result.timings.decode_ms  # type: ignore[operator]


def test_goal_constraints_and_observation_summary_reach_the_prompt() -> None:
    _, _, observation = form_observation(seed=1)
    pipeline = PredictionPipeline(
        reference_adapter(),
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(),
    )
    goal = goal_for(
        "Click the Submit button.",
        constraints=("do not submit twice",),
    )
    result = pipeline.predict(
        source_from(observation),
        goal,
        observation_summary="a form with a blue Submit button",
    )
    assert "do not submit twice" in result.prompt.prompt_text
    assert "a form with a blue Submit button" in result.prompt.prompt_text
    assert result.prompt.untrusted_observation_included is True


def test_logprobs_from_the_adapter_survive_into_the_result() -> None:
    _, _, observation = form_observation(seed=1)
    pipeline = PredictionPipeline(
        reference_adapter(),
        DIRECT_TEMPLATE,
        preprocess_config(),
        prediction_config(),
    )
    result = pipeline.predict(source_from(observation), goal_for())
    assert not isinstance(result.logprobs, AbsentField)
    assert result.logprobs
    assert all(entry.logprob <= 0.0 for entry in result.logprobs)


def test_capabilities_helper_is_consistent_for_scripted_reports() -> None:
    adapter = scripted_adapter()
    report = probe_report_for(
        adapter,
        flags={CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR: True},
    )
    assert report.capabilities.structured_output_grammar is True
    assert report.capabilities.flag(CapabilityFlag.EXPOSED_LOGPROBS) is False
    capabilities = capabilities_for(adapter.identity)
    assert capabilities.identity.adapter_id == adapter.identity.adapter_id
    assert form_task(1).template_id == "tmpl-form-a"
    assert RuntimeDtype.BF16.bits_per_element == 16
