"""Operation-gated decoding protocol plugins and citations tests."""

from __future__ import annotations

import numpy as np
import pytest

from pip_workbenches.decoder import (
    CFGConstrainedProtocol,
    ClassifierFreeGuidanceProtocol,
    ContrastiveDecodingProtocol,
    GrammarSpec,
    ProtocolError,
    ProtocolGateError,
    ProtocolGateRequest,
    ProtocolId,
    ProtocolRegistrationError,
    ProtocolRegistry,
    SpeculativeDraftVerifyProtocol,
    default_protocol_registry,
)
from pip_workbenches.session.probes import UnsupportedOperationError
from pip_workbenches.session.reference_backend import (
    ChatMessage,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    TokenConstraint,
    encode_chat,
)
from pip_workbenches.session.session import ModelSessionManager

DECISION_SCHEMA = {
    "type": "object",
    "properties": {"decision": {"type": "string", "enum": ["hold", "proceed"]}},
    "required": ["decision"],
    "additionalProperties": False,
}

REFERENCE_CONFIG = ReferenceTransformerConfig(max_seq_len=512)


def _prompt(text: str = "protocol test") -> tuple[int, ...]:
    return encode_chat(
        (ChatMessage(role="user", content=text),), assistant_prefix=""
    ).token_ids


def _request_for(session: object, *, grammar: GrammarSpec | None = None) -> ProtocolGateRequest:
    return ProtocolGateRequest.from_source(session, grammar_schema=grammar)  # type: ignore[arg-type]


def test_registry_lists_all_four_distinct_protocols_with_citations_and_revisions() -> None:
    registry = default_protocol_registry()
    specs = registry.list_specs()
    assert [spec.protocol_id for spec in specs] == [
        ProtocolId.CFG_CONSTRAINED,
        ProtocolId.CLASSIFIER_FREE_GUIDANCE,
        ProtocolId.CONTRASTIVE_DECODING,
        ProtocolId.SPECULATIVE_DRAFT_VERIFY,
    ]
    by_id = {spec.protocol_id: spec for spec in specs}
    assert "Willard" in by_id[ProtocolId.CFG_CONSTRAINED].citation
    assert "Sanchez et al., 2023" in by_id[ProtocolId.CLASSIFIER_FREE_GUIDANCE].citation
    assert "Li et al., 2023" in by_id[ProtocolId.CONTRASTIVE_DECODING].citation
    assert "Leviathan" in by_id[ProtocolId.SPECULATIVE_DRAFT_VERIFY].citation
    assert "Chen et al., 2023" in by_id[ProtocolId.SPECULATIVE_DRAFT_VERIFY].citation
    assert "Transformers" in by_id[ProtocolId.SPECULATIVE_DRAFT_VERIFY].citation
    assert "l_uncond + gamma * (l_cond - l_uncond)" in by_id[
        ProtocolId.CLASSIFIER_FREE_GUIDANCE
    ].formula
    assert by_id[ProtocolId.SPECULATIVE_DRAFT_VERIFY].is_logit_processor is False
    assert by_id[ProtocolId.SPECULATIVE_DRAFT_VERIFY].requires_secondary_model is True
    assert by_id[ProtocolId.CFG_CONSTRAINED].is_logit_processor is True
    assert all(spec.implementation_revision.startswith("m7.3.") for spec in specs)
    assert all(spec.prerequisites for spec in specs)
    assert len({spec.citation for spec in specs}) == 4

    registry2 = ProtocolRegistry()
    with pytest.raises(KeyError):
        registry2.get("nope")
    registry2.register(CFGConstrainedProtocol())
    with pytest.raises(ProtocolRegistrationError):
        registry2.register(CFGConstrainedProtocol())
    with pytest.raises(ProtocolRegistrationError):
        registry2.register(object())  # type: ignore[arg-type]


def test_grammar_protocol_mask_and_capability_gate() -> None:
    grammar = GrammarSpec.from_json_schema(DECISION_SCHEMA, schema_id="decision-v1")
    protocol = CFGConstrainedProtocol()
    manager = ModelSessionManager(backend=ReferenceTransformer(REFERENCE_CONFIG))
    try:
        session = manager.open_session(session_id="proto-grammar")
        request = _request_for(session, grammar=grammar)
        decision = protocol.gate(request)
        assert decision.enabled is True
        assert decision.spec.protocol_id is ProtocolId.CFG_CONSTRAINED
        protocol.require_enabled(request)

        missing_grammar = _request_for(session, grammar=None)
        disabled = protocol.gate(missing_grammar)
        assert disabled.enabled is False
        assert any("grammar schema" in reason for reason in disabled.reasons)
        with pytest.raises(ProtocolGateError) as exc:
            protocol.require_enabled(missing_grammar)
        payload = exc.value.to_dict()
        assert payload["enabled"] is False
        assert payload["reasons"]

        raw = np.zeros(262)
        raw[104] = 2.0
        raw[112] = 1.0
        masked = protocol.mask_logits(
            raw, grammar=grammar, prefix_token_ids=tuple(b'{"decision":"')
        )
        assert np.isfinite(masked[104]) and np.isfinite(masked[112])
        assert np.all(np.isneginf(masked[100]))
        assert masked[104] == pytest.approx(2.0)
    finally:
        manager.close()

    disabled_backend = ReferenceTransformer(
        ReferenceTransformerConfig(
            max_seq_len=512, disabled_capabilities=("constrained_logits",)
        )
    )
    manager2 = ModelSessionManager(backend=disabled_backend)
    try:
        disabled_session = manager2.open_session(session_id="proto-disabled")
        decision = protocol.gate(
            _request_for(disabled_session, grammar=grammar)
        )
        assert decision.enabled is False
        assert any(
            "constrained_logits" in reason and "not demonstrated" in reason
            for reason in decision.reasons
        )
        with pytest.raises(UnsupportedOperationError):
            disabled_session.forward(
                (1, 2), constraint=TokenConstraint.from_ids([0, 1])
            )
    finally:
        manager2.close()

    no_report = ProtocolGateRequest(model_identity=session.identity if False else None)
    decision = protocol.gate(no_report)
    assert decision.enabled is False
    assert any("capability probe report is missing" in reason for reason in decision.reasons)


def test_classifier_free_guidance_requires_paired_passes_and_formula() -> None:
    protocol = ClassifierFreeGuidanceProtocol()
    manager = ModelSessionManager(backend=ReferenceTransformer(REFERENCE_CONFIG))
    try:
        session = manager.open_session(session_id="proto-cfg")
        base_request = ProtocolGateRequest.from_source(session)
        missing = protocol.gate(base_request)
        assert missing.enabled is False
        assert any("conditional_prefix_token_ids" in reason for reason in missing.reasons)
        assert any("unconditional_prefix_token_ids" in reason for reason in missing.reasons)

        paired = base_request.model_copy(
            update={
                "conditional_prefix_token_ids": _prompt("conditional"),
                "unconditional_prefix_token_ids": _prompt("unconditional"),
            }
        )
        assert protocol.gate(paired).enabled is True
        protocol.require_enabled(paired)

        other = ReferenceTransformer(
            ReferenceTransformerConfig(max_seq_len=512, seed=4)
        ).identity
        wrong_secondary = paired.model_copy(update={"secondary_identity": other})
        decision = protocol.gate(wrong_secondary)
        assert decision.enabled is False
        assert any("same pinned model identity" in reason for reason in decision.reasons)

        cond = np.array([2.0, 0.0, -1.0])
        uncond = np.array([1.0, 1.0, 0.0])
        combined = protocol.combine_logits(cond, uncond, gamma=2.0)
        assert np.allclose(combined, [3.0, -1.0, -2.0])
        assert np.allclose(protocol.combine_logits(cond, uncond, gamma=1.0), cond)
        assert np.allclose(protocol.combine_logits(cond, uncond, gamma=0.0), uncond)
        paired_logits = protocol.combine_paired_passes(
            session,
            conditional_token_ids=_prompt("conditional"),
            unconditional_token_ids=_prompt("unconditional"),
            gamma=1.0,
        )
        expected = session.forward(_prompt("conditional"))
        try:
            raw_expected = session.read_tensor(expected.raw_logits_handle, copy=True)
        finally:
            session.release_handle(expected.raw_logits_handle)
            session.release_handle(expected.constrained_logits_handle)
        assert np.allclose(paired_logits, raw_expected[0, -1, :])

        with pytest.raises(ProtocolError):
            protocol.combine_logits(cond, uncond, gamma=-1.0)
        with pytest.raises(ProtocolError):
            protocol.combine_logits(cond, np.zeros(2))
    finally:
        manager.close()


def test_contrastive_decoding_gate_and_plausibility_constraint() -> None:
    protocol = ContrastiveDecodingProtocol()
    expert = ReferenceTransformer(REFERENCE_CONFIG)
    amateur = ReferenceTransformer(
        ReferenceTransformerConfig(max_seq_len=512, seed=2)
    )
    manager = ModelSessionManager(backend=ReferenceTransformer(REFERENCE_CONFIG))
    try:
        session = manager.open_session(session_id="proto-contrastive")
        base = ProtocolGateRequest.from_source(session)
        missing = protocol.gate(base)
        assert missing.enabled is False
        assert any("amateur model identity" in reason for reason in missing.reasons)

        expert_identity = session.identity
        amateur_identity = amateur.identity
        assert not expert_identity.matches_checkpoint(amateur_identity)
        request = base.model_copy(
            update={
                "secondary_identity": amateur_identity,
                "secondary_vocab_size": expert.config.vocab_size,
                "secondary_tokenizer_id": amateur_identity.tokenizer_id,
            }
        )
        assert protocol.gate(request).enabled is True
        protocol.require_enabled(request)

        same_identity = request.model_copy(update={"secondary_identity": expert_identity})
        same_decision = protocol.gate(same_identity)
        assert same_decision.enabled is False
        assert any("distinct pinned checkpoints" in r for r in same_decision.reasons)

        wrong_vocab = request.model_copy(update={"secondary_vocab_size": 300})
        vocab_decision = protocol.gate(wrong_vocab)
        assert vocab_decision.enabled is False
        assert any("vocabulary" in r for r in vocab_decision.reasons)

        wrong_tokenizer = request.model_copy(
            update={"secondary_tokenizer_id": "different-tokenizer"}
        )
        tok_decision = protocol.gate(wrong_tokenizer)
        assert tok_decision.enabled is False
        assert any("tokenizer" in r for r in tok_decision.reasons)

        expert_logits = np.array([0.0, 0.0])
        amateur_logits = np.array([10.0, 0.0])
        scores = protocol.contrastive_logits(
            expert_logits, amateur_logits, alpha=0.9, beta=1.0
        )
        assert np.isneginf(scores[0])
        assert np.isfinite(scores[1])
        # Higher expert preference than amateur receives a positive contrastive score.
        positive = protocol.contrastive_logits(
            np.array([4.0, 0.0]), np.array([0.0, 0.0]), alpha=0.1
        )
        assert positive[0] > positive[1]

        with pytest.raises(ProtocolError):
            protocol.contrastive_logits(expert_logits, expert_logits, alpha=0.0)
        with pytest.raises(ProtocolError):
            protocol.contrastive_logits(expert_logits, np.zeros(3))
        with pytest.raises(ProtocolError):
            protocol.contrastive_logits(np.array([np.nan, 0.0]), np.zeros(2))
        # Equal distributions with alpha <= 1 always leave at least one plausible token.
        assert np.all(np.isfinite(protocol.contrastive_logits(
            np.array([0.0, 0.0]), np.array([0.0, 0.0]), alpha=1.0
        )))
    finally:
        manager.close()


def test_speculative_protocol_gate_distinguishes_non_logit_processor_and_compat() -> None:
    protocol = SpeculativeDraftVerifyProtocol()
    target = ReferenceTransformer(REFERENCE_CONFIG)
    draft = ReferenceTransformer(ReferenceTransformerConfig(max_seq_len=512, seed=1))
    manager = ModelSessionManager(backend=target)
    try:
        session = manager.open_session(session_id="proto-spec")
        base = _request_for(session)
        missing_draft = protocol.gate(base)
        assert missing_draft.enabled is False
        assert any(
            "not an ordinary logit processor" in reason
            for reason in missing_draft.reasons
        )
        compatible = base.model_copy(
            update={
                "secondary_identity": draft.identity,
                "secondary_vocab_size": draft.config.vocab_size,
                "secondary_tokenizer_id": draft.identity.tokenizer_id,
            }
        )
        assert protocol.gate(compatible).enabled is True
        protocol.require_enabled(compatible)
        incompatible = compatible.model_copy(update={"secondary_vocab_size": 300})
        decision = protocol.gate(incompatible)
        assert decision.enabled is False
        assert any("incompatible vocabulary sizes" in r for r in decision.reasons)
        wrong_tok = compatible.model_copy(
            update={"secondary_tokenizer_id": "other-tokenizer"}
        )
        decision_tok = protocol.gate(wrong_tok)
        assert decision_tok.enabled is False
        assert any("tokenizer" in r for r in decision_tok.reasons)
    finally:
        manager.close()
