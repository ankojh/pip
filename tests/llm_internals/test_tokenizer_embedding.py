"""Prompt/template/tokenizer and embedding lab tests (M7·1)."""

from __future__ import annotations

import numpy as np
import pytest

from pip_workbenches.llm_internals import (
    EmbeddingLab,
    ImagePatchSpan,
    TokenizerLab,
    compare_tokenizers,
)
from pip_workbenches.session.reference_backend import (
    BYTE_TOKENIZER,
    ChatMessage,
    encode_chat,
)
from pip_workbenches.session.session import ModelSession


class _CharTokenizer:
    tokenizer_id = "test-invented-char-tokenizer-v1"
    vocab_size = 300

    def encode(self, text: str):
        return tuple(ord(character) for character in text)

    def decode(self, token_ids):
        return "".join(chr(int(token)) for token in token_ids)


def _prompt_tokens(content: str = "Name the next letter: A or B?") -> tuple[int, ...]:
    return encode_chat((ChatMessage(role="user", content=content),)).token_ids


def test_prompt_inspection_covers_raw_messages_template_specials_and_tokens() -> None:
    lab = TokenizerLab()
    messages = (
        ChatMessage(role="system", content="Be terse."),
        ChatMessage(role="user", content="Name the next letter: A or B?"),
    )
    inspection = lab.inspect_prompt(messages, assistant_prefix='{"answer":')
    encoded = encode_chat(messages, assistant_prefix='{"answer":')
    assert inspection.token_ids == encoded.token_ids
    assert inspection.token_count == len(encoded.token_ids)
    assert inspection.tokenizer_id == BYTE_TOKENIZER.tokenizer_id
    assert inspection.tokenizer_vocab_size == BYTE_TOKENIZER.vocab_size
    assert inspection.template_version == "pip-research-chat-v1"
    assert inspection.template_hash == encoded.chat_template_hash
    assert "bos>system>" in inspection.template_definition
    assert len(inspection.raw_messages) == 2
    assert inspection.raw_messages[0].role == "system"
    assert inspection.raw_messages[0].content == "Be terse."
    assert inspection.raw_messages[1].role == "user"
    assert "<bos>" in inspection.rendered_text
    names = [token.name for token in inspection.special_token_definitions]
    assert names == ["<bos>", "<eos>", "<user>", "<assistant>", "<end>", "<system>"]
    occurrence_names = [item.name for item in inspection.special_token_occurrences]
    assert occurrence_names[:2] == ["<bos>", "<system>"]
    assert "<user>" in occurrence_names
    assert "<assistant>" in occurrence_names
    assert inspection.assistant_prefix_token_count == len('{"answer":')
    prefix_ids = BYTE_TOKENIZER.encode('{"answer":')
    assert inspection.assistant_prefix_token_ids == prefix_ids
    assert inspection.assistant_prefix_positions == tuple(
        range(len(inspection.token_ids) - len(prefix_ids), len(inspection.token_ids))
    )
    assert inspection.decoded_text == BYTE_TOKENIZER.decode(inspection.token_ids)
    assert inspection.image_patches.spans == ()
    assert inspection.image_patches.total_patch_count == 0
    assert inspection.image_patches.total_image_token_count == 0
    assert inspection.image_patches.supports_image_tokens is False
    assert inspection.image_patches.caller_declared is False
    assert "no image patch tokens" in inspection.image_patches.reason

    descriptor = inspection.descriptor()
    assert descriptor["token_count"] == inspection.token_count
    assert descriptor["raw_messages"][0]["role"] == "system"


def test_image_patch_spans_are_validated_and_caller_declared() -> None:
    lab = TokenizerLab()
    messages = (ChatMessage(role="user", content="Describe the attached image."),)
    tokens = _prompt_tokens("Describe the attached image.")
    span = ImagePatchSpan(
        span_id="image-0",
        label="screenshot",
        start_position=2,
        token_count=3,
        patch_count=36,
        token_ids=tokens[2:5],
    )
    inspection = lab.inspect_prompt(messages, image_patch_spans=(span,))
    assert inspection.image_patches.total_patch_count == 36
    assert inspection.image_patches.total_image_token_count == 3
    assert inspection.image_patches.caller_declared is True
    assert inspection.image_patches.supports_image_tokens is False
    assert inspection.image_patches.image_token_support == "caller_declared_span"
    assert len(inspection.image_patches.spans) == 1
    assert inspection.image_patches.spans[0].end_position == 4
    assert "multimodal wrapper" in inspection.image_patches.reason

    # Out-of-range span rejected.
    with pytest.raises(ValueError, match="beyond token count"):
        lab.inspect_prompt(
            messages,
            image_patch_spans=(
                ImagePatchSpan(
                    span_id="too-far",
                    start_position=len(tokens) - 1,
                    token_count=4,
                    patch_count=9,
                ),
            ),
        )
    # Mismatched declared token IDs rejected.
    with pytest.raises(ValueError, match="token IDs disagree"):
        lab.inspect_prompt(
            messages,
            image_patch_spans=(
                ImagePatchSpan(
                    span_id="bad-ids",
                    start_position=2,
                    token_count=2,
                    patch_count=4,
                    token_ids=(999999, 999999),
                ),
            ),
        )
    # Duplicate span ids rejected.
    with pytest.raises(ValueError, match="duplicate image patch span"):
        lab.inspect_prompt(
            messages,
            image_patch_spans=(
                ImagePatchSpan(span_id="dup", start_position=1, token_count=2, patch_count=4),
                ImagePatchSpan(span_id="dup", start_position=3, token_count=2, patch_count=4),
            ),
        )


def test_tokenizer_side_by_side_comparison() -> None:
    text = "Aé B"
    comparison = compare_tokenizers(text, BYTE_TOKENIZER, _CharTokenizer())
    assert comparison.tokenizer_a_id == BYTE_TOKENIZER.tokenizer_id
    assert comparison.tokenizer_b_id == _CharTokenizer.tokenizer_id
    assert comparison.decoded_a == text
    assert comparison.decoded_b == text
    assert comparison.token_ids_a == tuple(text.encode("utf-8"))
    assert comparison.token_ids_b == tuple(ord(character) for character in text)
    assert comparison.length_match is False
    assert comparison.ids_match is False
    assert comparison.difference_count >= 1
    assert len(comparison.rows) == max(comparison.token_count_a, comparison.token_count_b)
    assert any(not row.same_token_id for row in comparison.rows)
    assert any(row.token_a_id is None or row.token_b_id is None for row in comparison.rows)
    assert "never implies equal model behavior" in " ".join(comparison.notes)

    same = TokenizerLab().compare_tokenizers("plain ascii", _CharTokenizer())
    assert same.tokenizer_a_id == BYTE_TOKENIZER.tokenizer_id
    assert same.ids_match is True
    assert same.length_match is True
    assert same.difference_count == 0


def test_embedding_lab_soft_prompt_and_perturbations_reset_cleanly(session: ModelSession) -> None:
    lab = EmbeddingLab(session)
    tokens = _prompt_tokens()
    baseline_logits = session.backend.forward(tokens).raw_logits
    weights_before = session.backend.base_weights_sha256

    embeddings = lab.input_embeddings(tokens)
    embedding_capture = embeddings.capture_for("embedding")
    assert embedding_capture.axes == ("batch", "seq", "d_model")
    assert embedding_capture.shape == (1, len(tokens), session.backend.config.d_model)
    assert embedding_capture.dtype == "float64"
    assert embedding_capture.tolerance.max_abs_error > 0.0

    vectors = np.random.default_rng(7).normal(0.0, 0.1, size=(2, session.backend.config.d_model))
    injected = lab.inject_soft_prompt(
        tokens, positions=(1, 2), vectors=vectors, mode="replace"
    )
    assert injected.operation == "soft_prompt_injection"
    assert injected.changed is True
    assert injected.restoration_passed is True
    assert injected.base_weights_preserved is True
    assert injected.cleanup_performed is True
    assert injected.active_soft_prompt_after_reset is False
    assert len(injected.edits) == 2
    assert injected.edits[0]["site"] == "embedding"
    assert injected.edits[0]["op"] == "replace"
    assert injected.restoration_comparison.passed is True
    assert session.backend.base_weights_sha256 == weights_before
    restored = lab.budget.read(injected.restored.logits_capture)
    assert np.allclose(restored, baseline_logits, atol=1e-12, rtol=0.0)

    added = lab.inject_soft_prompt(
        tokens, positions=(2,), vectors=vectors[:1], mode="add"
    )
    assert added.changed is True
    assert added.restoration_passed is True
    assert added.edits[0]["op"] == "add"

    direction = np.linspace(-0.05, 0.05, session.backend.config.d_model)
    pert_add = lab.add_embedding_vector(tokens, position=len(tokens) - 1, vector=direction)
    pert_scale = lab.scale_embedding_vector(tokens, position=2, factor=0.5)
    pert_replace = lab.replace_embedding_vector(
        tokens, position=len(tokens) - 1, vector=np.zeros(session.backend.config.d_model)
    )
    pert_zero = lab.add_embedding_vector(
        tokens, position=2, vector=np.zeros(session.backend.config.d_model)
    )
    for result in (pert_add, pert_scale, pert_replace):
        assert result.operation == "embedding_perturbation"
        assert result.changed is True
        assert result.restoration_passed is True
        assert result.base_weights_preserved is True
        assert result.active_soft_prompt_after_reset is False
    assert pert_zero.baseline_minus_intervened_max_abs_delta == 0.0
    assert pert_zero.changed is False
    assert pert_zero.restoration_passed is True

    with pytest.raises(ValueError, match="exceed sequence length"):
        lab.inject_soft_prompt(
            tokens, positions=(len(tokens),), vectors=vectors[:1], mode="add"
        )
    with pytest.raises(ValueError, match="shape"):
        lab.inject_soft_prompt(
            tokens, positions=(1, 2), vectors=np.ones((1, 4)), mode="replace"
        )
    with pytest.raises(ValueError):
        lab.inject_soft_prompt(
            tokens, positions=(1, 2), vectors=vectors, mode="invalid"  # type: ignore[arg-type]
        )


def test_stateful_soft_prompt_install_run_and_cleanup(session: ModelSession) -> None:
    lab = EmbeddingLab(session)
    tokens = _prompt_tokens()
    direction = np.zeros((2, session.backend.config.d_model))
    direction[0, 0] = 0.25
    direction[1, 1] = -0.25
    edits = lab.install_soft_prompt(tokens, positions=(1, 2), vectors=direction, mode="add")
    assert len(edits) == 2
    assert lab.has_installed_soft_prompt is True
    installed_snapshot = lab.run_installed(tokens, capture_sites=("embedding",))
    assert "embedding" in installed_snapshot.capture_map()
    clean_snapshot = lab.input_embeddings(tokens)
    installed_logits = lab.budget.read(installed_snapshot.logits_capture)
    clean_logits = lab.budget.read(clean_snapshot.logits_capture)
    assert float(np.max(np.abs(installed_logits - clean_logits))) > 0.0
    with pytest.raises(ValueError, match="frozen token sequence"):
        lab.run_installed(tokens[:-1])
    assert lab.clear_soft_prompts() is True
    assert lab.has_installed_soft_prompt is False
    assert lab.clear_soft_prompts() is False
    parity = lab.reset_parity(tokens)
    assert parity.passed is True
    assert np.allclose(
        lab.budget.read(lab.input_embeddings(tokens).logits_capture),
        session.backend.forward(tokens).raw_logits,
        atol=1e-12,
        rtol=0.0,
    )
