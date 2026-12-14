"""CFG / JSON-schema mask generator and constrained-logit tests (M6·1)."""

from __future__ import annotations

import numpy as np
import pytest

from pip_workbenches.reasoning.cfg import (
    ActionTagGrammar,
    GrammarMaskError,
    JsonSchemaGrammar,
    apply_grammar_mask,
    check_grammar_mask,
    constrain_logits_or_fallback,
    grammar_lock_gate,
    structured_cot_schema,
    validate_structured_cot_output,
)
from pip_workbenches.session.probes import CapabilityProbeSuite
from pip_workbenches.session.reference_backend import (
    EOS_TOKEN_ID,
    TOKENIZER_VOCAB_SIZE,
    ReferenceTransformer,
    ReferenceTransformerConfig,
)
from pip_workbenches.session.session import ModelSessionManager


def test_json_schema_grammar_walks_valid_structured_cot_output() -> None:
    grammar = JsonSchemaGrammar(structured_cot_schema())
    target = '{"think":"inspect files","action":"click"}'
    assert grammar.is_complete(target) is True
    assert validate_structured_cot_output(target) is True
    assert validate_structured_cot_output('{"think":"x","action":"bogus"}') is False
    prefix = ""
    for character in target:
        mask = grammar.mask_for_prefix(prefix)
        assert ord(character) in mask.allowed_token_ids, (prefix, character)
        prefix += character
    final_mask = grammar.mask_for_prefix(prefix)
    assert final_mask.complete is True
    assert final_mask.allowed_token_ids == (EOS_TOKEN_ID,)
    # Invalid syntax tokens are excluded.
    partial = '{"think":'
    partial_mask = grammar.mask_for_prefix(partial)
    assert ord('"') in partial_mask.allowed_token_ids
    assert ord("}") not in partial_mask.allowed_token_ids
    with pytest.raises(GrammarMaskError):
        grammar.mask_for_prefix('{"think":}')
    assert grammar.mask_for_prefix('{"think":"') is not None


def test_action_tag_grammar_is_deterministic_and_strict() -> None:
    grammar = ActionTagGrammar(("click", "finish"))
    target = "<action>click</action>"
    prefix = ""
    for character in target:
        mask = grammar.mask_for_prefix(prefix)
        assert ord(character) in mask.allowed_token_ids
        prefix += character
    assert grammar.mask_for_prefix(target).complete is True
    assert grammar.mask_for_prefix("<action>fi").allowed_characters == ("n",)
    with pytest.raises(GrammarMaskError):
        grammar.mask_for_prefix("<action>bad")


def test_grammar_mask_masks_invalid_logits_to_neg_inf_and_preserves_valid() -> None:
    grammar = JsonSchemaGrammar(structured_cot_schema())
    raw = np.zeros(TOKENIZER_VOCAB_SIZE, dtype=np.float64)
    raw[ord("{")] = 3.0
    raw[ord("x")] = 9.0
    masked, mask = apply_grammar_mask(raw, grammar, "")
    assert np.isfinite(masked[ord("{")]) and masked[ord("{")] == 3.0
    assert np.isneginf(masked[ord("x")])
    assert mask.token_is_allowed(ord("{"))
    assert not mask.token_is_allowed(ord("x"))
    report = check_grammar_mask(raw, masked, mask)
    assert report.valid is True
    assert report.disallowed_finite_count == 0
    # Simulate an unmasked invalid token and verify the check catches it.
    bad = masked.copy()
    bad[ord("x")] = 0.5
    bad_report = check_grammar_mask(raw, bad, mask)
    assert bad_report.valid is False
    assert bad_report.disallowed_finite_count >= 1


def test_grammar_mask_integrates_with_reference_session_constrained_logits() -> None:
    manager = ModelSessionManager(backend=ReferenceTransformer())
    try:
        session = manager.open_session(session_id="cfg-session")
        tokens = session.backend.tokenizer.encode("reason")
        grammar = JsonSchemaGrammar(structured_cot_schema())
        mask = grammar.mask_for_prefix("")
        result = session.forward(tokens, constraint=mask.constraint)
        raw = session.read_tensor(result.raw_logits_handle, copy=True)
        constrained = session.read_tensor(result.constrained_logits_handle, copy=True)
        session.release_handle(result.raw_logits_handle)
        session.release_handle(result.constrained_logits_handle)
        assert result.constraint_applied is True
        report = check_grammar_mask(raw, constrained, mask)
        assert report.valid is True
        assert np.isneginf(constrained[0, -1, ord("x")])
        assert np.isfinite(constrained[0, -1, ord("{")])
        # Gate passes honestly for the reference backend.
        assert grammar_lock_gate(session.capability_report).supported is True
    finally:
        manager.close()


def test_grammar_lock_reports_honest_fallback_for_unsupported_backend() -> None:
    backend = ReferenceTransformer(
        ReferenceTransformerConfig(disabled_capabilities=("constrained_logits",))
    )
    report = CapabilityProbeSuite().run(backend)
    gate = grammar_lock_gate(report)
    assert gate.supported is False
    assert "constrained_logits" in gate.reason
    raw = np.zeros(TOKENIZER_VOCAB_SIZE, dtype=np.float64)
    outcome = constrain_logits_or_fallback(
        raw, JsonSchemaGrammar(structured_cot_schema()), "", report=report
    )
    assert outcome.supported is False
    assert outcome.fallback_reason is not None
    assert "constrained_logits" in outcome.fallback_reason
    assert outcome.constrained_logits is None
