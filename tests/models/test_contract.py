"""Frozen contract tests: identity, requests/responses, timings, grammar, errors."""

from __future__ import annotations

import hashlib
import json

import pytest
from model_support import (
    absent_float,
    absent_int,
    absent_list,
    absent_text,
    reference_adapter,
    valid_action_json,
)
from pydantic import ValidationError

from pip_core.models.capabilities import CapabilityFlag, ModelCapabilities
from pip_core.models.contracts import (
    AdapterRequest,
    AdapterResponse,
    BackendKind,
    FinishReason,
    GrammarConstraint,
    ImagePayload,
    ImageTokenEstimate,
    ModelAdapter,
    ModelIdentity,
    ReasoningMode,
    Resolution,
    RuntimeDtype,
    SamplingConfig,
    StageTimings,
    TimingSource,
    TokenLogprob,
)
from pip_core.models.errors import (
    CapabilityUnavailableError,
    InferenceTimeoutError,
    MalformedModelOutputError,
    MemoryPressureError,
    MissingWeightsError,
    ModelOutputFailure,
)
from pip_core.models.grammar import (
    ACTION_SCHEMA_JSON,
    GrammarError,
    validate_action_document,
    validate_json_instance,
)
from pip_core.schemas import AbsentField, AbsentReason

IMAGE_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
IMAGE_SHA = hashlib.sha256(IMAGE_BYTES).hexdigest()


def identity(**overrides: object) -> ModelIdentity:
    base: dict[str, object] = {
        "adapter_id": "test:adapter",
        "backend_id": "test",
        "backend_kind": BackendKind.REFERENCE_CPU,
        "backend_revision": "r1",
        "checkpoint_id": "pip/test",
        "checkpoint_revision": "rev-1",
        "tokenizer_revision": "tok-1",
        "processor_revision": "proc-1",
        "chat_template_revision": "tmpl-1",
        "dtype": RuntimeDtype.BF16,
        "quantization": absent_text(),
    }
    base.update(overrides)
    return ModelIdentity(**base)  # type: ignore[arg-type]


def response(**overrides: object) -> AdapterResponse:
    base: dict[str, object] = {
        "request_id": "req-1",
        "raw_text": valid_action_json(),
        "finish_reason": FinishReason.STOP,
        "prompt_token_count": absent_int(),
        "output_token_count": absent_int(),
        "image_token_count": absent_int(),
        "thinking_text": absent_text(AbsentReason.NOT_EXPOSED),
        "thinking_token_count": absent_int(AbsentReason.NOT_EXPOSED),
        "logprobs": absent_list(),
        "grammar_applied": False,
        "prefix_continuation_applied": False,
        "adapter_ms": 10.0,
        "prefill_ttft_ms": 6.0,
        "decode_ms": 4.0,
        "peak_memory_bytes": absent_int(AbsentReason.NOT_EXPOSED),
        "timing_source": TimingSource.SIMULATED,
    }
    base.update(overrides)
    return AdapterResponse(**base)  # type: ignore[arg-type]


def request(**overrides: object) -> AdapterRequest:
    base: dict[str, object] = {
        "request_id": "req-1",
        "run_id": "run-1",
        "step_id": "step-1",
        "observation_id": "obs-1",
        "prompt_text": "prompt",
        "images": (
            ImagePayload(
                media_type="image/png",
                width_px=64,
                height_px=48,
                sha256=IMAGE_SHA,
                data=IMAGE_BYTES,
            ),
        ),
        "reasoning_mode": ReasoningMode.DIRECT,
        "sampling": SamplingConfig(),
        "max_output_tokens": 128,
    }
    base.update(overrides)
    return AdapterRequest(**base)  # type: ignore[arg-type]


def test_registry_key_scopes_backend_checkpoint_and_dtype() -> None:
    first = identity()
    second = identity(dtype=RuntimeDtype.INT4)
    third = identity(checkpoint_revision="rev-2")
    assert first.registry_key != second.registry_key
    assert first.registry_key != third.registry_key
    assert first.registry_key == identity().registry_key
    assert first.registry_key == "test:pip/test@rev-1::bf16"


def test_model_adapter_is_abstract_and_reference_is_concrete() -> None:
    with pytest.raises(TypeError):
        ModelAdapter()  # type: ignore[abstract]
    adapter = reference_adapter()
    assert isinstance(adapter, ModelAdapter)
    assert adapter.identity.backend_kind is BackendKind.REFERENCE_CPU
    health = adapter.preflight()
    assert health.loaded is True
    assert health.weights_present is True


def test_adapter_request_rejects_grammar_plus_prefix() -> None:
    grammar = GrammarConstraint(name="g", schema_text=ACTION_SCHEMA_JSON)
    with pytest.raises(ValidationError, match="separate mechanisms"):
        request(grammar=grammar, assistant_prefix="{")


def test_adapter_request_rejects_thinking_without_native_mode() -> None:
    with pytest.raises(ValidationError, match="native_thinking"):
        request(want_thinking=True, reasoning_mode=ReasoningMode.DIRECT)


def test_image_payload_hash_is_bound_to_bytes() -> None:
    with pytest.raises(ValidationError, match="sha256"):
        ImagePayload(
            media_type="image/png",
            width_px=64,
            height_px=48,
            sha256="0" * 64,
            data=IMAGE_BYTES,
        )


def test_sampling_bounds_stop_sequences() -> None:
    with pytest.raises(ValidationError):
        SamplingConfig(stop_sequences=("",))


def test_response_rejects_invented_timings() -> None:
    with pytest.raises(ValidationError, match="exceed total adapter_ms"):
        response(prefill_ttft_ms=8.0, decode_ms=8.0, adapter_ms=10.0)


def test_response_rejects_positive_logprob() -> None:
    with pytest.raises(ValidationError):
        TokenLogprob(position=0, token="x", logprob=0.2)


def test_response_accepts_real_logprobs_and_prefix_continuation() -> None:
    parsed = response(
        logprobs=(
            TokenLogprob(position=0, token='"x":1', logprob=-0.7),
            TokenLogprob(position=1, token='"y":2', logprob=0.0),
        ),
        prefix_continuation_applied=True,
    )
    assert parsed.has_logprobs is True


def test_stage_timings_total_must_cover_sequential_stages() -> None:
    with pytest.raises(ValidationError, match="total_ms is smaller"):
        StageTimings(
            cold_start=True,
            preprocess_ms=10.0,
            prompt_build_ms=1.0,
            prefill_ttft_ms=5.0,
            decode_ms=5.0,
            parse_ms=1.0,
            total_ms=20.0,
            peak_memory_bytes=absent_int(AbsentReason.NOT_EXPOSED),
            attempts=1,
        )


def test_stage_timings_accepts_explicit_absence() -> None:
    timings = StageTimings(
        cold_start=False,
        preprocess_ms=absent_float(AbsentReason.NOT_EXPOSED),
        prompt_build_ms=1.0,
        prefill_ttft_ms=absent_float(AbsentReason.NOT_EXPOSED),
        decode_ms=absent_float(AbsentReason.NOT_EXPOSED),
        parse_ms=0.5,
        total_ms=2.0,
        peak_memory_bytes=absent_int(AbsentReason.NOT_EXPOSED),
        attempts=1,
    )
    assert timings.attempts == 1


def test_grammar_constraint_refuses_invalid_schema() -> None:
    with pytest.raises(ValidationError, match="not valid JSON"):
        GrammarConstraint(name="bad", schema_text="not-json")
    with pytest.raises(ValidationError, match="JSON object"):
        GrammarConstraint(name="bad", schema_text="[]")


def test_documented_grammar_subset_rejects_unknown_keywords() -> None:
    with pytest.raises(GrammarError, match="unsupported grammar keyword"):
        validate_json_instance({"a": 1}, {"type": "object", "oneOf": []})


def test_action_schema_validates_a_typed_action() -> None:
    document = json.loads(valid_action_json())
    assert validate_action_document(document) == ()
    assert validate_action_document({"action": "click"})
    assert validate_action_document({**document, "unexpected": 1})


def test_capabilities_require_reasons_for_every_gap() -> None:
    absent_estimate = AbsentField[ImageTokenEstimate](
        absent_reason=AbsentReason.NOT_EXPOSED, type_hint="ImageTokenEstimate"
    )
    base = dict(
        identity=identity(),
        supports_vision=True,
        vision_max_resolution=Resolution(width_px=1024, height_px=1024),
        image_token_estimate=absent_estimate,
        structured_output_grammar=True,
        exposed_logprobs=True,
        assistant_prefix_continuation=True,
        deterministic_repeat=True,
        kv_cache_controls=True,
        exposed_thinking_tokens=True,
        activation_layer_hooks=False,
    )
    with pytest.raises(ValidationError, match="is false; add an explicit"):
        ModelCapabilities(**base, unavailable_reasons={})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="absent image_token_estimate"):
        ModelCapabilities(  # type: ignore[arg-type]
            **base,
            unavailable_reasons={
                CapabilityFlag.ACTIVATION_LAYER_HOOKS.value: (
                    AbsentReason.UNSUPPORTED_CAPABILITY
                )
            },
        )


def test_missing_weights_error_is_structured_and_download_free() -> None:
    error = MissingWeightsError(
        checkpoint_id="mlx-community/example",
        searched_paths=["/models/example"],
        expected_files=["config.json"],
    )
    payload = error.to_dict()
    assert payload["error_code"] == "missing_weights"
    assert payload["download_attempted"] is False
    assert payload["searched_paths"] == ["/models/example"]


def test_timeout_error_carries_bounded_stage_details() -> None:
    error = InferenceTimeoutError(
        timeout_ms=100,
        elapsed_ms=150.5,
        stage="decode",
        attempts=2,
        adapter_id="reference:pixel-baseline",
    )
    assert error.timeout_ms == 100
    assert error.details["stage"] == "decode"
    assert error.details["attempts"] == 2


def test_memory_pressure_error_reports_overflow_and_stop_reserve() -> None:
    error = MemoryPressureError(
        stage="preflight",
        required_bytes=60_000,
        available_bytes=40_000,
        largest_consumer="weights",
        stop_path_reserve_bytes=256,
        guidance="reduce the checkpoint",
    )
    assert error.overflow_bytes == 20_000
    assert error.to_dict()["stop_path_reserve_bytes"] == 256


def test_malformed_output_error_keeps_bounded_attempts() -> None:
    failure = ModelOutputFailure(
        attempt=1,
        stage="json_decode",
        detail="not json",
        raw_text_sha256="0" * 64,
        raw_text_excerpt="not json",
    )
    error = MalformedModelOutputError(
        adapter_id="test",
        attempts=2,
        max_retries=1,
        failures=[failure, failure],
        last_detail="not json",
    )
    assert len(error.details["failures"]) == 2  # type: ignore[arg-type]


def test_capability_error_preserves_the_explicit_reason() -> None:
    error = CapabilityUnavailableError(
        adapter_id="test",
        capability="exposed_logprobs",
        absent_reason=AbsentReason.NOT_EXPOSED,
    )
    assert error.absent_reason is AbsentReason.NOT_EXPOSED
    assert error.to_dict()["absent_reason"] == "not_exposed"
