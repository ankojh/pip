"""Speculative draft/verify exact rules, compatibility and full cost tests."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from pip_workbenches.decoder import (
    COST_ACCOUNTING_NOTE,
    DecoderPipeline,
    IncompatibleDraftTargetError,
    SamplingConfig,
    SpeculativeConfig,
    SpeculativeDraftVerifyProtocol,
    SpeculativeProtocolError,
    SpeculativeResourceEnvelope,
    SpeculativeVerificationMode,
    acceptance_probability,
    residual_distribution,
    run_speculative_draft_verify,
    validate_draft_target_compatibility,
)
from pip_workbenches.session.reference_backend import (
    ChatMessage,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    encode_chat,
)

CONFIG = ReferenceTransformerConfig(max_seq_len=512)
PROMPT = encode_chat(
    (ChatMessage(role="user", content="speculative protocol test"),),
    assistant_prefix="",
).token_ids


def test_acceptance_probability_and_residual_resampling_exact_rules() -> None:
    assert acceptance_probability(0.5, 0.25) == 1.0
    assert acceptance_probability(0.1, 0.5) == pytest.approx(0.2)
    assert acceptance_probability(0.0, 0.5) == 0.0
    assert acceptance_probability(0.5, 0.0) == 1.0
    assert acceptance_probability(0.0, 0.0) == 0.0
    with pytest.raises(SpeculativeProtocolError):
        acceptance_probability(float("nan"), 0.5)
    with pytest.raises(SpeculativeProtocolError):
        acceptance_probability(-0.1, 0.5)

    residual = residual_distribution(
        np.array([0.6, 0.3, 0.1]), np.array([0.2, 0.5, 0.3])
    )
    assert np.allclose(residual, [1.0, 0.0, 0.0])
    mixed = residual_distribution(
        np.array([0.5, 0.5]), np.array([0.25, 0.75])
    )
    assert np.allclose(mixed, [1.0, 0.0])
    with pytest.raises(SpeculativeProtocolError):
        residual_distribution(np.array([0.5, 0.5]), np.array([0.5, 0.5]))
    with pytest.raises(SpeculativeProtocolError):
        residual_distribution(np.array([0.5, 0.5]), np.array([0.5]))


def test_incompatible_draft_target_fails_cleanly_with_typed_error() -> None:
    target = ReferenceTransformer(CONFIG)
    draft = ReferenceTransformer(ReferenceTransformerConfig(max_seq_len=512, seed=1))
    validate_draft_target_compatibility(
        draft.identity,
        target.identity,
        draft_vocab_size=262,
        target_vocab_size=262,
    )
    with pytest.raises(IncompatibleDraftTargetError) as vocab_exc:
        validate_draft_target_compatibility(
            draft.identity,
            target.identity,
            draft_vocab_size=262,
            target_vocab_size=300,
        )
    assert any("vocabulary size mismatch" in reason for reason in vocab_exc.value.reasons)
    payload = vocab_exc.value.to_dict()
    assert payload["error_code"] == "incompatible_draft_target"
    assert payload["draft_identity"] is not None
    assert payload["target_identity"] is not None

    wrong_tok = draft.identity.model_copy(update={"tokenizer_id": "other-tokenizer"})
    with pytest.raises(IncompatibleDraftTargetError) as tok_exc:
        validate_draft_target_compatibility(
            wrong_tok,
            target.identity,
            draft_vocab_size=262,
            target_vocab_size=262,
        )
    assert any("tokenizer mismatch" in reason for reason in tok_exc.value.reasons)

    wrong_template = draft.identity.model_copy(update={"chat_template_hash": "b" * 64})
    with pytest.raises(IncompatibleDraftTargetError) as template_exc:
        validate_draft_target_compatibility(
            wrong_template,
            target.identity,
            draft_vocab_size=262,
            target_vocab_size=262,
        )
    assert any("chat template" in reason for reason in template_exc.value.reasons)

    wide_draft = ReferenceTransformer(
        ReferenceTransformerConfig(max_seq_len=512, vocab_size=300, seed=1)
    )
    protocol = SpeculativeDraftVerifyProtocol()
    with pytest.raises(IncompatibleDraftTargetError):
        protocol.run(wide_draft, target, PROMPT, config=SpeculativeConfig(max_new_tokens=2))


def test_greedy_verification_matches_target_greedy_exactly_and_counts_all_cost() -> None:
    target = ReferenceTransformer(CONFIG)
    draft = ReferenceTransformer(ReferenceTransformerConfig(max_seq_len=512, seed=1))
    protocol = SpeculativeDraftVerifyProtocol()
    config = SpeculativeConfig(
        max_new_tokens=4,
        draft_tokens=3,
        verification_mode=SpeculativeVerificationMode.GREEDY,
        seed=0,
    )
    result = protocol.run(draft, target, PROMPT, config=config, compare_target_only=True)
    target_only = DecoderPipeline(
        sampling=SamplingConfig(temperature=0.0, seed=0), max_new_tokens=4
    ).generate(target, PROMPT)
    assert result.generated_token_ids == target_only.generated_token_ids
    assert result.ended_on_eos == target_only.ended_on_eos
    assert result.protocol_id.value == "speculative_draft_verify"
    assert result.draft_identity == draft.identity
    assert result.target_identity == target.identity

    envelope = result.resource_envelope
    assert result.cost is envelope
    assert envelope.total_forward_steps == (
        envelope.draft_forward_steps + envelope.target_forward_steps
    )
    assert envelope.draft_forward_steps > 0
    assert envelope.target_forward_steps > 0
    assert envelope.total_forward_steps > 0
    assert envelope.total_tokens_processed == (
        envelope.draft_tokens_processed + envelope.target_tokens_processed
    )
    assert envelope.accepted_draft_tokens + envelope.rejected_draft_tokens == (
        envelope.draft_tokens_proposed
    )
    assert envelope.total_forward_steps == sum(
        step.draft_forward_steps + step.target_forward_steps for step in result.steps
    )
    assert envelope.total_tokens_processed == sum(
        step.target_forward_tokens for step in result.steps
    ) + envelope.draft_tokens_processed
    assert envelope.cost_note == COST_ACCOUNTING_NOTE
    assert "ALL draft AND target" in envelope.cost_note
    assert envelope.speedup_status in {"faster", "slower", "equal", "null_unmeasured"}
    assert result.target_only_baseline is not None
    assert envelope.target_only_forward_steps == result.target_only_baseline.forward_steps
    assert result.target_only_baseline.generated_token_ids == result.generated_token_ids
    assert result.target_only_baseline.matched_output is True
    if envelope.speedup_status == "slower":
        assert envelope.speedup_ratio is not None and envelope.speedup_ratio < 1.0
    assert result.faster_than_target_only is (envelope.speedup_status == "faster")

    unmeasured = protocol.run(
        draft, target, PROMPT, config=config, compare_target_only=False
    )
    assert unmeasured.resource_envelope.speedup_status == "null_unmeasured"
    assert unmeasured.faster_than_target_only is None
    assert unmeasured.resource_envelope.speedup_ratio is None
    assert unmeasured.generated_token_ids == result.generated_token_ids


def test_same_model_draft_target_greedy_is_exact_and_lossless_is_seeded() -> None:
    model = ReferenceTransformer(CONFIG)
    protocol = SpeculativeDraftVerifyProtocol()
    greedy = protocol.run(
        model,
        model,
        PROMPT,
        config=SpeculativeConfig(
            max_new_tokens=3,
            draft_tokens=2,
            verification_mode=SpeculativeVerificationMode.GREEDY,
        ),
    )
    target_only = DecoderPipeline(
        sampling=SamplingConfig(temperature=0.0, seed=0), max_new_tokens=3
    ).generate(model, PROMPT)
    assert greedy.generated_token_ids == target_only.generated_token_ids

    lossless_config = SpeculativeConfig(
        max_new_tokens=4,
        draft_tokens=2,
        verification_mode=SpeculativeVerificationMode.LOSSLESS,
        seed=7,
    )
    first = protocol.run(model, model, PROMPT, config=lossless_config)
    second = protocol.run(model, model, PROMPT, config=lossless_config)
    assert first.generated_token_ids == second.generated_token_ids
    assert first.resource_envelope.acceptance_rate is not None
    assert 0.0 <= first.resource_envelope.acceptance_rate <= 1.0
    assert first.resource_envelope.total_forward_steps > 0

    zero = run_speculative_draft_verify(
        model,
        model,
        PROMPT,
        config=SpeculativeConfig(max_new_tokens=0, draft_tokens=2),
    )
    assert zero.generated_token_ids == ()
    assert zero.resource_envelope.total_forward_steps == 0


def test_lossless_acceptance_and_residual_branch_with_controlled_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = ReferenceTransformer(CONFIG)
    draft = ReferenceTransformer(ReferenceTransformerConfig(max_seq_len=512, seed=1))
    protocol = SpeculativeDraftVerifyProtocol()
    vocab = 262

    def high(token: int) -> np.ndarray:
        row = np.zeros(vocab, dtype=np.float64)
        row[token] = 80.0
        return row

    def draft_logits(source: object, token_ids: tuple[int, ...]) -> np.ndarray:
        _ = source, token_ids
        return high(0)

    # Rejection path: target strongly prefers token 1, residual resampling must
    # replace rejected draft token 0 with token 1.
    def target_reject(source: object, token_ids: tuple[int, ...]) -> np.ndarray:
        _ = source
        base_len = len(PROMPT)
        matrix = np.zeros((len(token_ids), vocab), dtype=np.float64)
        matrix[base_len - 1] = high(1)
        matrix[base_len] = high(1)
        return matrix

    import pip_workbenches.decoder.speculative as speculative_module

    monkeypatch.setattr(speculative_module, "forward_next_token_logits", draft_logits)
    monkeypatch.setattr(speculative_module, "forward_raw_logits_matrix", target_reject)
    rejected = protocol.run(
        draft,
        target,
        PROMPT,
        config=SpeculativeConfig(
            max_new_tokens=1,
            draft_tokens=1,
            verification_mode=SpeculativeVerificationMode.LOSSLESS,
            seed=0,
        ),
    )
    assert rejected.generated_token_ids == (1,)
    assert rejected.steps[0].proposed_tokens == (0,)
    assert rejected.steps[0].replacement_token_id == 1
    assert rejected.steps[0].accepted_draft_token_ids == ()
    assert rejected.steps[0].acceptance_probabilities[0] < 1e-6
    assert rejected.resource_envelope.accepted_draft_tokens == 0
    assert rejected.resource_envelope.rejected_draft_tokens == 1
    assert rejected.resource_envelope.draft_forward_steps == 1
    assert rejected.resource_envelope.target_forward_steps == 1
    assert rejected.resource_envelope.total_forward_steps == 2

    # Acceptance + bonus path: draft token 0 is accepted by target, then target
    # bonus distribution samples token 2.
    def target_accept(source: object, token_ids: tuple[int, ...]) -> np.ndarray:
        _ = source
        base_len = len(PROMPT)
        matrix = np.zeros((len(token_ids), vocab), dtype=np.float64)
        matrix[base_len - 1] = high(0)
        matrix[base_len] = high(2)
        return matrix

    monkeypatch.setattr(speculative_module, "forward_raw_logits_matrix", target_accept)
    accepted = protocol.run(
        draft,
        target,
        PROMPT,
        config=SpeculativeConfig(
            max_new_tokens=2,
            draft_tokens=1,
            verification_mode=SpeculativeVerificationMode.LOSSLESS,
            seed=0,
        ),
    )
    assert accepted.generated_token_ids == (0, 2)
    assert accepted.steps[0].proposed_tokens == (0,)
    assert accepted.steps[0].accepted_draft_token_ids == (0,)
    assert accepted.steps[0].bonus_token_id == 2
    assert accepted.steps[0].acceptance_probabilities[0] == pytest.approx(1.0, abs=1e-6)
    assert accepted.resource_envelope.accepted_draft_tokens == 1
    assert accepted.resource_envelope.rejected_draft_tokens == 0
    assert accepted.resource_envelope.bonus_tokens == 1


def test_resource_envelope_validation_rejects_inconsistent_accounting() -> None:
    base = {
        "draft_forward_steps": 2,
        "target_forward_steps": 1,
        "total_forward_steps": 3,
        "draft_tokens_processed": 10,
        "target_tokens_processed": 5,
        "total_tokens_processed": 15,
        "draft_tokens_proposed": 2,
        "accepted_draft_tokens": 1,
        "rejected_draft_tokens": 1,
        "bonus_tokens": 0,
        "acceptance_rate": 0.5,
        "elapsed_ms": 1.0,
        "target_only_forward_steps": None,
        "target_only_tokens_processed": None,
        "target_only_elapsed_ms": None,
        "speedup_ratio": None,
        "speedup_status": "null_unmeasured",
    }
    envelope = SpeculativeResourceEnvelope(**base)
    assert envelope.total_forward_steps == 3
    with pytest.raises(ValidationError):
        SpeculativeResourceEnvelope(**{**base, "total_forward_steps": 2})
    with pytest.raises(ValidationError):
        SpeculativeResourceEnvelope(**{**base, "total_tokens_processed": 14})
    with pytest.raises(ValidationError):
        SpeculativeResourceEnvelope(**{**base, "rejected_draft_tokens": 2})
    with pytest.raises(ValidationError):
        SpeculativeResourceEnvelope(
            **{**base, "speedup_status": "null_unmeasured", "speedup_ratio": 1.2}
        )
