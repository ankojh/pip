"""Deterministic ordered decoder pipeline, grammar subset and telemetry tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from pip_workbenches.decoder import (
    MARGIN_DISCLAIMER,
    PIPELINE_STAGE_ORDER,
    SUPPORTED_GRAMMAR_SUBSET,
    DecoderConfigurationError,
    DecoderPipeline,
    GrammarSpec,
    LogitBiasConfig,
    SamplingConfig,
    UnsupportedGrammarConstructError,
    apply_logit_bias,
    apply_repetition_presence_penalty,
    distribution_metrics,
    filter_sampling_logits,
    validate_generated_grammar,
)
from pip_workbenches.session.reference_backend import (
    EOS_TOKEN_ID,
    ChatMessage,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    encode_chat,
)
from pip_workbenches.session.session import ModelSessionManager

DECISION_SCHEMA = {
    "type": "object",
    "properties": {"decision": {"type": "string", "enum": ["hold", "proceed"]}},
    "required": ["decision"],
    "additionalProperties": False,
}


def _prompt(text: str = "pipeline test") -> tuple[int, ...]:
    return encode_chat(
        (ChatMessage(role="user", content=text),), assistant_prefix=""
    ).token_ids


def test_fixed_stage_order_and_ordered_telemetry_units() -> None:
    assert PIPELINE_STAGE_ORDER == (
        "raw_logits",
        "logit_bias",
        "supported_grammar_mask",
        "sampling",
    )
    grammar = GrammarSpec.from_json_schema(DECISION_SCHEMA, schema_id="decision-v1")
    pipeline = DecoderPipeline(
        grammar=grammar,
        logit_bias=LogitBiasConfig(biases={112: 5.0}),
        sampling=SamplingConfig(temperature=0.0, top_k=4, seed=3),
    )
    raw = np.zeros(262, dtype=np.float64)
    raw[112] = 0.5
    raw[104] = 0.4
    prefix = tuple(b'{"decision":"')
    result = pipeline.step(
        raw,
        token_position=7,
        grammar_prefix_token_ids=prefix,
        seen_token_ids=(1, 2),
    )
    assert result.token_id is not None
    telemetry = result.telemetry
    assert telemetry.stage_order == PIPELINE_STAGE_ORDER
    assert telemetry.token_position == 7
    assert telemetry.vocabulary_axes == ("batch", "vocab")
    assert telemetry.pre_mask_units == ("nats", "bits")
    assert telemetry.post_mask_units == ("nats", "bits")
    assert telemetry.pre_mask_log_partition_nats == pytest.approx(
        telemetry.pre_mask_log_partition_bits * math.log(2.0), rel=1e-12
    )
    assert telemetry.post_mask_log_partition_nats == pytest.approx(
        telemetry.post_mask_log_partition_bits * math.log(2.0), rel=1e-12
    )
    assert telemetry.pre_mask_entropy_nats == pytest.approx(
        telemetry.pre_mask_entropy_bits * math.log(2.0), rel=1e-12
    )
    assert telemetry.post_mask_entropy_bits >= 0.0
    assert telemetry.logit_bias_applied is True
    assert telemetry.bias_entries_applied == 1
    assert telemetry.grammar_mask_applied is True
    assert telemetry.allowed_token_count == 2  # 'h' and 'p' at first byte
    assert telemetry.masked_token_count == 260
    assert telemetry.selected_token_id == 112  # bias tips branch to 'p'
    assert telemetry.top_k_margin > 0.0
    assert telemetry.top_k_logit_margin == telemetry.top_k_margin
    assert telemetry.margin_disclaimer == MARGIN_DISCLAIMER
    assert "not grounding certainty" in telemetry.margin_disclaimer

    # Bias before grammar mask: biasing a masked-out token must not select it.
    biased_only = apply_logit_bias(raw, LogitBiasConfig(biases={200: 100.0}))
    assert biased_only[200] == 100.0
    result2 = pipeline.step(
        raw,
        token_position=7,
        grammar_prefix_token_ids=prefix,
        seen_token_ids=(),
    )
    assert result2.token_id in (104, 112)

    first_step = pipeline.step(raw, token_position=0, grammar_prefix_token_ids=())
    assert first_step.telemetry.allowed_token_count == 1
    assert first_step.token_id == ord("{")


def test_grammar_subset_documented_and_unsupported_constructs_fail_closed() -> None:
    joined = " ".join(SUPPORTED_GRAMMAR_SUBSET).lower()
    assert "optional" in joined and "unsupported" in joined
    assert "unbounded" in joined and "array" in joined
    grammar = GrammarSpec.from_json_schema(DECISION_SCHEMA, schema_id="decision-v1")
    assert grammar.language() == (
        '{"decision":"hold"}',
        '{"decision":"proceed"}',
    )
    assert grammar.validate_text('{"decision":"proceed"}').valid is True
    assert grammar.validate_text('{"decision":"maybe"}').valid is False
    assert grammar.validate_text('{"wrong":"hold"}').valid is False
    assert grammar.validate_text("not json").valid is False

    for schema, fragment in (
        (
            {"type": "object", "properties": {}, "additionalProperties": False},
            "non-empty",
        ),
        (
            {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
            "unbounded",
        ),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "string", "enum": ["x"]}},
                "additionalProperties": True,
            },
            "additionalProperties",
        ),
        (
            {
                "type": "object",
                "properties": {
                    "a": {"type": "string", "enum": ["x"]},
                    "b": {"type": "string", "enum": ["y"]},
                },
                "required": ["a"],
                "additionalProperties": False,
            },
            "optional",
        ),
        (
            {"type": "array", "items": {"type": "string", "enum": ["x"]}},
            "unsupported",
        ),
        (
            {
                "type": "object",
                "properties": {
                    "a": {"type": "string", "enum": ["x"], "pattern": "^x$"}
                },
                "required": ["a"],
                "additionalProperties": False,
            },
            "pattern",
        ),
    ):
        with pytest.raises(UnsupportedGrammarConstructError) as exc:
            GrammarSpec.from_json_schema(schema, schema_id="bad")
        assert fragment.lower() in str(exc.value).lower()

    with pytest.raises(ValidationError):
        GrammarSpec(schema_id="bad-version", subset_version="other", root_kind="boolean")


def test_grammar_mask_advances_incrementally_and_runtime_validation_runs() -> None:
    grammar = GrammarSpec.from_json_schema(DECISION_SCHEMA, schema_id="decision-v1")
    backend = ReferenceTransformer(ReferenceTransformerConfig(max_seq_len=512))
    prompt = _prompt()
    pipeline = DecoderPipeline(
        grammar=grammar,
        logit_bias=LogitBiasConfig(biases={112: 20.0}),
        sampling=SamplingConfig(temperature=0.0),
        max_new_tokens=32,
    )
    result = pipeline.generate(backend, prompt)
    assert result.generated_text == '{"decision":"proceed"}'
    assert result.grammar_validation is not None
    assert result.grammar_validation.valid is True
    assert result.ended_on_eos is True
    assert result.truncated is False
    assert result.failure_reason is None
    assert result.margin_disclaimer == MARGIN_DISCLAIMER
    assert result.steps[0].token_position == len(prompt)
    assert all(step.grammar_mask_applied for step in result.steps)
    # Intermediate step masks are restrictive and advance through the document.
    allowed_counts = {step.allowed_token_count for step in result.steps}
    assert 1 in allowed_counts and 2 in allowed_counts


def test_truncation_eos_and_dead_end_failures_are_explicit() -> None:
    grammar = GrammarSpec.from_json_schema(DECISION_SCHEMA, schema_id="decision-v1")
    backend = ReferenceTransformer(ReferenceTransformerConfig(max_seq_len=512))
    prompt = _prompt()
    truncated_pipeline = DecoderPipeline(
        grammar=grammar,
        logit_bias=LogitBiasConfig(biases={112: 20.0}),
        sampling=SamplingConfig(temperature=0.0),
        max_new_tokens=5,
    )
    truncated = truncated_pipeline.generate(backend, prompt)
    assert truncated.truncated is True
    assert truncated.ended_on_eos is False
    assert truncated.failure_reason is not None
    assert truncated.failure_reason.startswith("truncated_before_grammar_complete")
    assert truncated.grammar_validation is not None
    assert truncated.grammar_validation.valid is False
    assert truncated.steps[-1].truncated is True
    assert truncated.steps[-1].failure_reason is not None

    validation = validate_generated_grammar(
        grammar,
        (*tuple(b'{"decision":"proceed"}'), EOS_TOKEN_ID, 34),
        eos_token_id=EOS_TOKEN_ID,
    )
    assert validation.valid is False
    assert "eos token appeared" in validation.reason

    dead_end_pipeline = DecoderPipeline(grammar=grammar, sampling=SamplingConfig(temperature=0.0))
    dead = dead_end_pipeline.step(
        np.zeros(262),
        token_position=0,
        grammar_prefix_token_ids=(200,),
    )
    assert dead.token_id is None
    assert dead.telemetry.failure_reason is not None
    assert "grammar_dead_end" in dead.telemetry.failure_reason

    nonfinite = dead_end_pipeline.step(
        np.array([np.nan] + [0.0] * 261), token_position=0
    )
    assert nonfinite.token_id is None
    assert nonfinite.telemetry.failure_reason == "non_finite_raw_logits"

    no_grammar = DecoderPipeline(
        sampling=SamplingConfig(temperature=0.0), max_new_tokens=3
    ).generate(backend, prompt)
    assert no_grammar.truncated is True
    assert no_grammar.failure_reason is None
    assert no_grammar.grammar_validation is None


def test_sampling_filters_penalties_and_deterministic_seeded_rng() -> None:
    logits = np.array([3.0, 2.0, 1.0, 0.0])
    filtered_k = filter_sampling_logits(
        logits, SamplingConfig(temperature=1.0, top_k=2)
    )
    assert np.isfinite(filtered_k[0]) and np.isfinite(filtered_k[1])
    assert np.all(np.isneginf(filtered_k[2:]))
    filtered_p = filter_sampling_logits(
        logits, SamplingConfig(temperature=1.0, top_p=0.7)
    )
    assert np.all(np.isfinite(filtered_p[:2]))
    assert np.isneginf(filtered_p[2])
    filtered_min = filter_sampling_logits(
        logits, SamplingConfig(temperature=1.0, min_p=0.5)
    )
    assert np.isfinite(filtered_min[0])
    assert np.all(np.isneginf(filtered_min[1:]))

    penalized = apply_repetition_presence_penalty(
        np.array([2.0, -2.0, 1.0]),
        seen_token_ids=(0, 1, 2),
        repetition_penalty=2.0,
        presence_penalty=0.5,
    )
    assert penalized[0] == pytest.approx(0.5)
    assert penalized[1] == pytest.approx(-4.5)
    assert penalized[2] == pytest.approx(0.0)

    raw = np.linspace(0.1, 2.0, 16)
    first = DecoderPipeline(
        sampling=SamplingConfig(temperature=1.0, seed=42)
    )
    second = DecoderPipeline(
        sampling=SamplingConfig(temperature=1.0, seed=42)
    )
    seq_first = [
        first.step(raw, token_position=index).token_id for index in range(24)
    ]
    seq_second = [
        second.step(raw, token_position=index).token_id for index in range(24)
    ]
    assert seq_first == seq_second
    first.reset_rng()
    assert [
        first.step(raw, token_position=index).token_id for index in range(24)
    ] == seq_first
    third = DecoderPipeline(
        sampling=SamplingConfig(temperature=1.0, seed=43)
    )
    seq_third = [
        third.step(raw, token_position=index).token_id for index in range(24)
    ]
    assert seq_third != seq_first

    greedy = DecoderPipeline(sampling=SamplingConfig(temperature=0.0))
    for _ in range(4):
        assert greedy.step(raw, token_position=0).token_id == int(np.argmax(raw))

    metrics = distribution_metrics(np.array([0.0, 0.0, 0.0, 0.0]))
    assert metrics.entropy_nats == pytest.approx(math.log(4.0))
    assert metrics.entropy_bits == pytest.approx(2.0)
    assert metrics.top_k_margin == 0.0
    assert metrics.allowed_token_count == 4

    with pytest.raises(DecoderConfigurationError):
        filter_sampling_logits(np.array([-np.inf, -np.inf]), SamplingConfig())
    with pytest.raises(DecoderConfigurationError):
        DecoderPipeline().step(np.zeros((2, 4)), token_position=0)


def test_pipeline_uses_m5_session_handles_and_bounded_export() -> None:
    grammar = GrammarSpec.from_json_schema(DECISION_SCHEMA, schema_id="decision-v1")
    manager = ModelSessionManager(
        backend=ReferenceTransformer(ReferenceTransformerConfig(max_seq_len=512))
    )
    try:
        session = manager.open_session(session_id="pipeline-session")
        pipeline = DecoderPipeline(
            grammar=grammar,
            logit_bias=LogitBiasConfig(biases={112: 20.0}),
            sampling=SamplingConfig(temperature=0.0),
            max_new_tokens=32,
        )
        prompt = _prompt("session integration")
        result = pipeline.generate(session, prompt)
        assert result.generated_text == '{"decision":"proceed"}'
        assert result.model_identity == session.identity
        assert session.tensor_store.handle_count == 0
        exported = result.bounded_export(max_steps=3, max_bytes=8_000)
        assert exported["bounded_capture"]["raw_tensors_included"] is False
        assert exported["bounded_capture"]["raw_logits_included"] is False
        assert len(exported["steps"]) <= 3
        assert exported["omitted_step_count"] >= 1
        assert exported["margin_disclaimer"] == MARGIN_DISCLAIMER

        tiny = result.bounded_export(max_steps=100, max_bytes=900)
        assert len(str(tiny)) < 2_000
        assert tiny["bounded_capture"]["raw_logits_included"] is False

        direct_backend = session.backend
        direct = pipeline.generate(direct_backend, prompt)
        assert direct.generated_token_ids == result.generated_token_ids
        assert direct.generated_text == result.generated_text
    finally:
        manager.close()


def test_eos_and_truncation_step_telemetry_fields_are_complete() -> None:
    pipeline = DecoderPipeline(
        grammar=GrammarSpec.from_json_schema(DECISION_SCHEMA, schema_id="decision-v1"),
        sampling=SamplingConfig(temperature=0.0),
        max_new_tokens=32,
    )
    result = pipeline.generate(
        ReferenceTransformer(ReferenceTransformerConfig(max_seq_len=512)),
        _prompt("eos telemetry"),
    )
    final = result.steps[-1]
    assert final.ended_on_eos is True
    assert final.truncated is False
    assert final.selected_token_id == EOS_TOKEN_ID
    assert final.failure_reason is None
