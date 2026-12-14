"""Constrained decoding: grammar mask, logit bias, honest scores and failures."""

from __future__ import annotations

import math

import pytest
from decision_support import (
    FakeClock,
    ScriptedLatticeBackend,
    action_schema,
    reject_large_x,
    validate_action_document_ok,
)

from pip_core.operator.decoding import (
    GREEDY,
    NO_BIAS,
    ConstrainedDecoder,
    DecodeRequest,
    DecodeStatus,
    JsonSchemaMask,
    LogitBias,
    ProbeResult,
    SamplingSpec,
    ScoreUnit,
    ThinkPhase,
    TokenAlternative,
)
from pip_core.operator.protocols import (
    CancellationToken,
    OperationCancelledError,
)

VALID_DOCUMENT = (
    '{"action":"click","expected_visible_change":"the invented control activates",'
    '"x":12.5,"y":20.0}'
)
SMALL_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action"],
    "properties": {
        "action": {"type": "string", "enum": ["click", "finish"]},
        "x": {"type": "number", "minimum": 0.0, "maximum": 100.0},
    },
}


def make_token(*, deadline_ms: int = 0, cancelled: bool = False) -> CancellationToken:
    token = CancellationToken(run_id="run-decision", generation=0, deadline_ms=deadline_ms)
    if cancelled:
        token.cancel("invented cancellation")
    return token


def request(
    *,
    schema: dict[str, object] | None = None,
    validate=validate_action_document_ok,
    max_output_tokens: int = 64,
    deadline_ms: int = 0,
    token: CancellationToken | None = None,
    native_mask: bool = True,
    think_budget: int = 0,
    sampling: SamplingSpec = GREEDY,
    bias: LogitBias = NO_BIAS,
) -> DecodeRequest:
    return DecodeRequest(
        schema=schema or action_schema(),
        validate=validate,
        generation=0,
        think_budget_tokens=think_budget,
        max_output_tokens=max_output_tokens,
        deadline_ms=deadline_ms,
        token=token,
        sampling=sampling,
        logit_bias=bias,
        native_mask=native_mask,
    )


# --------------------------------------------------------------------------- #
# Mask contract
# --------------------------------------------------------------------------- #


def test_mask_tracks_the_documented_schema_subset() -> None:
    mask = JsonSchemaMask(SMALL_SCHEMA)
    assert mask.probe("") is ProbeResult.INCOMPLETE
    assert mask.viable('{"action":')
    assert mask.viable('{"action":"cl')
    assert not mask.viable('{"action":"clok')
    assert mask.viable('{"action":"click","x":1')
    assert not mask.viable('{"action":"click","extra":')
    assert mask.probe('{"action":"click"}') is ProbeResult.VALID
    assert mask.errors('{"action":"click"}') == ()
    assert mask.errors('{"action":"click","x":101}') != ()
    assert mask.errors('{"x":1}') != ()
    assert not mask.viable("[")
    assert not mask.viable("{]")


def test_mask_cannot_prove_numeric_bounds_from_a_prefix_alone() -> None:
    mask = JsonSchemaMask(SMALL_SCHEMA)
    # A viable prefix can still finish outside the declared bounds, which is why
    # the final validator always runs after decoding.
    assert mask.viable('{"action":"click","x":101')
    assert mask.errors('{"action":"click","x":101}') != ()


# --------------------------------------------------------------------------- #
# Native mask versus honest fallback
# --------------------------------------------------------------------------- #


def test_native_mask_decodes_with_pre_and_post_mask_provenance() -> None:
    clock = FakeClock()
    backend = ScriptedLatticeBackend(
        target=VALID_DOCUMENT,
        decoys={0: TokenAlternative(token="[", score=5.0)},
    )
    decision = ConstrainedDecoder(backend, clock=clock).decode(request())
    assert decision.status is DecodeStatus.OK
    assert decision.ok
    assert decision.mask_applied is True
    assert decision.document is not None
    assert decision.semantic is not None
    assert decision.semantic.schema_valid
    assert decision.semantic.legality_valid
    assert decision.semantic.action_type == "click"
    assert decision.tokens
    assert [record.position for record in decision.tokens] == list(
        range(len(decision.tokens))
    )
    assert all(record.allowed_by_mask for record in decision.tokens)
    assert all(
        isinstance(record.post_mask_logprob, float)
        for record in decision.tokens
        if record.token
    )
    assert decision.syntax.available
    assert decision.syntax.unit is ScoreUnit.LOG_PROB
    assert decision.syntax.grammar_enforced
    assert isinstance(decision.syntax.sequence_logprob, float)


def test_without_a_native_mask_the_decoy_wins_and_the_decode_fails() -> None:
    backend = ScriptedLatticeBackend(
        target=VALID_DOCUMENT,
        native_mask=False,
        decoys={0: TokenAlternative(token="[", score=5.0)},
    )
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(
        request(native_mask=False)
    )
    assert decision.status is DecodeStatus.PARSE_ERROR
    assert decision.document is None
    assert decision.failure_detail
    assert decision.mask_applied is False


def test_without_a_native_mask_the_masked_result_is_an_explicit_absence() -> None:
    backend = ScriptedLatticeBackend(target=VALID_DOCUMENT)
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(
        request(native_mask=False)
    )
    assert decision.status is DecodeStatus.OK
    assert decision.mask_applied is False
    assert all(
        not isinstance(record.post_mask_logprob, float) for record in decision.tokens
    )


def test_bounded_retry_returns_every_attempt() -> None:
    backend = ScriptedLatticeBackend(
        target=VALID_DOCUMENT,
        native_mask=False,
        decoys={0: TokenAlternative(token="[", score=5.0)},
    )
    attempts = ConstrainedDecoder(backend, clock=FakeClock()).decode_with_retries(
        request(native_mask=False), max_attempts=2
    )
    assert len(attempts) == 2
    assert all(attempt.status is DecodeStatus.PARSE_ERROR for attempt in attempts)
    assert [attempt.attempt for attempt in attempts] == [1, 2]


# --------------------------------------------------------------------------- #
# Thinking budget, truncation, timeout, cancellation
# --------------------------------------------------------------------------- #


def test_think_budget_exhaustion_is_a_typed_failure() -> None:
    backend = ScriptedLatticeBackend(
        target=VALID_DOCUMENT,
        think_phase=ThinkPhase(
            text="partial reasoning", tokens=8, budget_tokens=8, closed_out=False
        ),
    )
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(
        request(think_budget=8)
    )
    assert decision.status is DecodeStatus.THINK_BUDGET_EXHAUSTED
    assert decision.document is None
    assert backend.calls == []


def test_closed_out_thinking_is_recorded() -> None:
    backend = ScriptedLatticeBackend(
        target=VALID_DOCUMENT,
        think_phase=ThinkPhase(
            text="checked the invented control", tokens=4, budget_tokens=8
        ),
    )
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(
        request(think_budget=8)
    )
    assert decision.status is DecodeStatus.OK
    assert decision.think.closed_out
    assert decision.think.tokens == 4


def test_truncation_is_a_typed_failure_not_an_action() -> None:
    backend = ScriptedLatticeBackend(target=VALID_DOCUMENT, chunk=4)
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(
        request(max_output_tokens=2)
    )
    assert decision.status is DecodeStatus.TRUNCATED
    assert decision.document is None


def test_deadline_expiry_is_a_typed_timeout() -> None:
    clock = FakeClock(now=1_000)
    backend = ScriptedLatticeBackend(target=VALID_DOCUMENT)
    backend.advance_clock = lambda: clock.advance(500)
    decision = ConstrainedDecoder(backend, clock=clock).decode(
        request(deadline_ms=1_100)
    )
    assert decision.status is DecodeStatus.TIMEOUT
    assert decision.document is None


def test_cancelled_generation_raises_without_a_document() -> None:
    token = make_token(cancelled=True)
    backend = ScriptedLatticeBackend(target=VALID_DOCUMENT)
    with pytest.raises(OperationCancelledError):
        ConstrainedDecoder(backend, clock=FakeClock()).decode(request(token=token))


# --------------------------------------------------------------------------- #
# Bias, sampling and score units
# --------------------------------------------------------------------------- #


def test_logit_bias_is_applied_before_selection_and_raw_score_is_kept() -> None:
    # A shorter (still viable) continuation loses on raw score but wins once the
    # bias is applied. The raw backend score must stay visible.
    shorter = VALID_DOCUMENT[4:6]
    backend = ScriptedLatticeBackend(
        target=VALID_DOCUMENT,
        decoys={1: TokenAlternative(token=shorter, score=0.01)},
    )
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(
        request(bias=LogitBias.uniform({shorter: 5.0}))
    )
    assert decision.status is DecodeStatus.OK
    biased = [
        record
        for record in decision.tokens
        if record.position == 1 and record.token == shorter
    ]
    assert biased
    assert biased[0].raw_score == pytest.approx(0.01)
    assert biased[0].biased_score == pytest.approx(5.01)


def test_sampling_is_seeded_and_reproducible() -> None:
    sampling = SamplingSpec(temperature=0.8, top_p=0.9, seed=7)
    first = ConstrainedDecoder(
        ScriptedLatticeBackend(target=VALID_DOCUMENT), clock=FakeClock()
    ).decode(request(sampling=sampling))
    second = ConstrainedDecoder(
        ScriptedLatticeBackend(target=VALID_DOCUMENT), clock=FakeClock()
    ).decode(request(sampling=sampling))
    assert first.status is DecodeStatus.OK
    assert second.status is DecodeStatus.OK
    assert first.action_text == second.action_text


def test_absent_logprobs_are_never_reported_as_zero() -> None:
    backend = ScriptedLatticeBackend(target=VALID_DOCUMENT, exposed_logprobs=False)
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(request())
    assert decision.status is DecodeStatus.OK
    assert decision.syntax.available is False
    assert not isinstance(decision.syntax.mean_token_probability, float)
    assert decision.syntax.absent_reason is not None
    assert decision.syntax.absent_reason.value == "not_exposed"


# --------------------------------------------------------------------------- #
# Grammar never proves semantics
# --------------------------------------------------------------------------- #


def test_final_validation_runs_after_a_successful_grammar_decode() -> None:
    backend = ScriptedLatticeBackend(target=VALID_DOCUMENT)
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(
        request(validate=reject_large_x(limit=5.0))
    )
    assert decision.status is DecodeStatus.NO_VALID_ACTION
    assert decision.document is None
    assert decision.semantic is not None
    assert decision.semantic.schema_valid is True
    assert decision.semantic.legality_valid is False
    assert decision.semantic.problems


def test_high_token_confidence_does_not_imply_a_legal_action() -> None:
    backend = ScriptedLatticeBackend(target=VALID_DOCUMENT, score=0.999)
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(
        request(validate=reject_large_x(limit=0.0))
    )
    assert decision.status is DecodeStatus.NO_VALID_ACTION
    assert decision.syntax.available
    mean = decision.syntax.mean_token_probability
    assert isinstance(mean, float)
    assert mean > 0.9
    assert decision.semantic is not None and not decision.semantic.legality_valid


def test_low_token_confidence_with_a_legal_action_still_succeeds() -> None:
    backend = ScriptedLatticeBackend(target=VALID_DOCUMENT, score=-12.0)
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(request())
    assert decision.status is DecodeStatus.OK
    assert decision.semantic is not None and decision.semantic.legality_valid


def test_document_must_be_a_json_object() -> None:
    backend = ScriptedLatticeBackend(target="[1,2,3]", chunk=4)
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(
        request(
            schema={"type": "array", "items": {"type": "number"}}, native_mask=False
        )
    )
    assert decision.status is DecodeStatus.PARSE_ERROR
    assert "not a JSON object" in (decision.failure_detail or "")


def test_tokens_carry_positions_and_units() -> None:
    backend = ScriptedLatticeBackend(target=VALID_DOCUMENT, unit=ScoreUnit.LOGIT)
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(
        request(native_mask=False)
    )
    assert decision.status is DecodeStatus.OK
    assert [record.position for record in decision.tokens] == list(
        range(len(decision.tokens))
    )
    assert all(record.unit is ScoreUnit.LOGIT for record in decision.tokens)


def test_masked_sequence_score_is_aggregated_in_log_probability() -> None:
    backend = ScriptedLatticeBackend(target=VALID_DOCUMENT)
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(request())
    sequence = decision.syntax.sequence_logprob
    assert isinstance(sequence, float)
    assert sequence <= 0.0
    assert not math.isnan(sequence)


def test_failed_decode_never_carries_a_document() -> None:
    backend = ScriptedLatticeBackend(
        target=VALID_DOCUMENT,
        native_mask=False,
        decoys={0: TokenAlternative(token="[", score=5.0)},
    )
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(
        request(native_mask=False)
    )
    assert decision.document is None
    assert decision.semantic is None
    assert decision.failure_detail


def test_masked_dead_end_is_reported() -> None:
    # A target that leaves the schema has no viable continuation once the mask
    # sees the illegal key; the decode must fail rather than emit a partial text.
    backend = ScriptedLatticeBackend(target='{"unknown":1}')
    decision = ConstrainedDecoder(backend, clock=FakeClock()).decode(
        request(schema=SMALL_SCHEMA)
    )
    assert decision.status is DecodeStatus.MASK_DEAD_END
    assert decision.document is None
    assert decision.mask_applied is True
