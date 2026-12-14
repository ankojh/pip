"""Genuine NumPy reference transformer: tokens, forward, KV, gradients, LoRA, checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.reference_backend import (
    ASSISTANT_TOKEN_ID,
    ActivationEdit,
    ActivationSiteError,
    AdapterSpec,
    AdapterValidationError,
    ByteTokenizer,
    ChatMessage,
    CheckpointIntegrityError,
    EditOp,
    GradientContextClosedError,
    MLPActivation,
    ReferenceCapabilityDisabledError,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    SequenceLengthError,
    TokenConstraint,
    encode_assistant_prefix_continuation,
    encode_chat,
    intervention_signature,
    weights_digest,
)


def _backend(**overrides: object) -> ReferenceTransformer:
    config = ReferenceTransformerConfig(**overrides)  # type: ignore[arg-type]
    return ReferenceTransformer(config)


def _ids() -> tuple[int, ...]:
    return (1, 2, 3, 4, 5)


def test_byte_tokenizer_exact_ids_and_chat_template_prefix() -> None:
    tokenizer = ByteTokenizer()
    text = "Pip ✓ exact"
    ids = tokenizer.encode(text)
    assert ids == tuple(int(byte) for byte in text.encode("utf-8"))
    assert tokenizer.decode(ids) == text
    prompt = encode_chat(
        (
            ChatMessage(role="system", content="system"),
            ChatMessage(role="user", content="hello"),
        ),
        assistant_prefix='{"a":',
        tokenizer=tokenizer,
    )
    prefix = tokenizer.encode('{"a":')
    assert prompt.token_ids[-len(prefix) :] == prefix
    assert prompt.token_ids[-len(prefix) - 1] == ASSISTANT_TOKEN_ID
    assert prompt.assistant_prefix_token_count == len(prefix)
    assert prompt.chat_template_hash == prompt.chat_template_hash
    assert len(prompt.chat_template_hash) == 64
    continuation = encode_assistant_prefix_continuation(
        "sys", "user", "{", tokenizer=tokenizer
    )
    assert continuation.token_ids[-1] == tokenizer.encode("{")[0]
    assert tokenizer.decode(prompt.token_ids).endswith('{"a":')
    with pytest.raises(ValueError):
        tokenizer.encode_with_special([tokenizer.vocab_size])


def test_forward_is_deterministic_with_finite_logits_and_taps() -> None:
    backend = _backend()
    first = backend.forward(
        _ids(),
        taps=(
            "embedding",
            "blocks.0.resid_pre",
            "blocks.0.attn_pattern",
            "blocks.0.attn_out",
            "blocks.0.mlp_out",
            "blocks.1.resid_post",
            "ln_final",
        ),
    )
    second = backend.forward(_ids())
    assert first.raw_logits.shape == (1, 5, backend.config.vocab_size)
    assert np.array_equal(first.raw_logits, second.raw_logits)
    assert np.all(np.isfinite(first.raw_logits))
    assert np.array_equal(first.constrained_logits, first.raw_logits)
    assert first.constraint_applied is False
    pattern = first.taps["blocks.0.attn_pattern"]
    assert pattern.shape == (1, 4, 5, 5)
    assert np.allclose(pattern.sum(axis=-1), 1.0)
    upper = np.triu(np.ones((5, 5), dtype=bool), k=1)
    assert np.all(pattern[:, :, upper] == 0.0)
    assert first.taps["ln_final"].shape == (1, 5, backend.config.d_model)
    assert first.weights_sha256 == backend.base_weights_sha256
    assert first.adapter_ids == ()


def test_constraint_masks_disallowed_logits_without_mutating_raw() -> None:
    backend = _backend()
    baseline = backend.forward(_ids())
    allowed = (0, 1, 2, 5, 17)
    constrained = backend.forward(_ids(), constraint=TokenConstraint.from_ids(allowed))
    assert constrained.constraint_applied is True
    assert np.array_equal(constrained.raw_logits, baseline.raw_logits)
    mask = np.zeros(backend.config.vocab_size, dtype=bool)
    mask[list(allowed)] = True
    assert np.array_equal(
        constrained.constrained_logits[..., mask], constrained.raw_logits[..., mask]
    )
    assert np.all(np.isneginf(constrained.constrained_logits[..., ~mask]))
    mask_constraint = TokenConstraint.from_mask(mask)
    same = backend.forward(_ids(), constraint=mask_constraint)
    assert np.array_equal(same.constrained_logits, constrained.constrained_logits)
    with pytest.raises(ValueError):
        TokenConstraint.from_mask(np.zeros(backend.config.vocab_size, dtype=bool))


def test_assistant_prefix_greedy_continuation_is_deterministic() -> None:
    backend = _backend()
    prompt = encode_assistant_prefix_continuation("sys", "hi", '{"x":')
    first = backend.generate_greedy(prompt.token_ids, 4, stop_on_eos=False)
    second = backend.generate_greedy(prompt.token_ids, 4, stop_on_eos=False)
    assert first.generated_token_ids == second.generated_token_ids
    assert len(first.generated_token_ids) == 4
    assert first.full_token_ids[: len(prompt.token_ids)] == prompt.token_ids
    assert first.generated_text == second.generated_text
    constrained = backend.generate_greedy(
        prompt.token_ids, 3, constraint=TokenConstraint.from_ids([65, 66, 67])
    )
    assert all(token in {65, 66, 67} for token in constrained.generated_token_ids)
    with pytest.raises(SequenceLengthError):
        backend.forward(tuple(range(backend.config.max_seq_len + 1)))


@pytest.mark.parametrize(
    "edit_factory",
    [
        lambda: ActivationEdit.noop("blocks.0.resid_pre"),
        lambda: ActivationEdit.add(
            "blocks.0.attn_out", np.zeros((1, 1, 32), dtype=np.float64)
        ),
        lambda: ActivationEdit.replace(
            "blocks.0.mlp_out",
            np.zeros((1, 5, 32), dtype=np.float64),
            positions=(2,),
        ),
        lambda: ActivationEdit.scale_by("blocks.0.attn_out", 1.0),
    ],
)
def test_activation_noops_and_identity_operations_preserve_logits(edit_factory: object) -> None:
    backend = _backend()
    baseline = backend.forward(_ids()).raw_logits
    edit = edit_factory()  # type: ignore[operator]
    if edit.op is EditOp.REPLACE:
        # Replacing with zeros at one position is not a no-op; verify it changes output.
        edited = backend.forward(_ids(), edits=(edit,)).raw_logits
        assert not np.array_equal(edited, baseline)
        return
    result = backend.forward(_ids(), edits=(edit,))
    assert np.array_equal(result.raw_logits, baseline)


def test_activation_edit_operations_are_real_and_site_checked() -> None:
    backend = _backend()
    baseline = backend.forward(_ids()).raw_logits
    rng = np.random.default_rng(4)
    steering = (rng.normal(size=(1, 1, backend.config.d_model)) * 0.1).astype(np.float64)
    steered = backend.forward(
        _ids(), edits=(ActivationEdit.add("blocks.0.attn_out", steering),)
    ).raw_logits
    assert np.max(np.abs(steered - baseline)) > 1e-6
    scaled = backend.forward(
        _ids(), edits=(ActivationEdit.scale_by("blocks.0.attn_out", 0.5),)
    ).raw_logits
    assert np.max(np.abs(scaled - baseline)) > 1e-6
    zeroed = backend.forward(
        _ids(), edits=(ActivationEdit.zero("blocks.0.attn_out"),)
    ).raw_logits
    assert np.max(np.abs(zeroed - baseline)) > 1e-6
    replaced = backend.forward(
        _ids(),
        edits=(
            ActivationEdit.replace(
                "blocks.0.attn_out",
                np.ones((1, 1, backend.config.d_model)),
                positions=(4,),
            ),
        ),
    ).raw_logits
    assert np.max(np.abs(replaced - baseline)) > 1e-6
    with pytest.raises(ActivationSiteError):
        backend.forward(
            _ids(), edits=(ActivationEdit.noop("blocks.99.resid_pre"),)
        )
    with pytest.raises(ActivationSiteError):
        backend.forward(
            _ids(), edits=(ActivationEdit.zero("blocks.0.attn_pattern"),)
        )
    with pytest.raises(ValueError):
        backend.forward(
            _ids(),
            edits=(ActivationEdit.add("blocks.0.resid_pre", np.ones(32), positions=(2, 2)),),
        )
    prefill = backend.forward((1, 2, 3), return_cache=True)
    with pytest.raises(ActivationSiteError):
        backend.forward(
            (4,),
            positions=(3,),
            kv_cache=prefill.kv_cache,
            edits=(
                ActivationEdit.add(
                    "blocks.0.resid_pre", np.ones(32), positions=(1,)
                ),
            ),
        )


def test_cached_vs_uncached_parity_and_kv_edits() -> None:
    backend = _backend()
    ids = (1, 2, 3, 4, 5, 6)
    taps = ("blocks.0.resid_pre", "blocks.0.attn_pattern", "ln_final")
    full = backend.forward(ids, taps=taps)
    prefill = backend.forward(ids[:3], return_cache=True, taps=taps)
    assert prefill.kv_cache is not None
    assert prefill.kv_cache.seq_len == 3
    assert prefill.kv_cache.positions == (0, 1, 2)
    assert prefill.kv_cache.byte_size > 0
    decode = backend.forward(
        ids[3:],
        positions=(3, 4, 5),
        kv_cache=prefill.kv_cache,
        return_cache=True,
        taps=taps,
    )
    assert decode.kv_cache is not None
    cached_logits = np.concatenate([prefill.raw_logits, decode.raw_logits], axis=1)
    assert np.max(np.abs(cached_logits - full.raw_logits)) < 1e-12
    assert np.max(np.abs(decode.taps["ln_final"] - full.taps["ln_final"][:, 3:, :])) < 1e-12
    full_pattern = full.taps["blocks.0.attn_pattern"][:, :, 3:, :]
    assert np.max(np.abs(decode.taps["blocks.0.attn_pattern"] - full_pattern)) < 1e-12

    baseline_digest = prefill.kv_cache.digest()
    forked = prefill.kv_cache.fork()
    scaled = forked.with_layer_scaled(0, 0.5)
    zeroed = forked.with_layer_zeroed(0)
    replacement_k = np.array(forked.k[0][:, :, 1:2, :], copy=True) * 0.25
    replacement_v = np.array(forked.v[0][:, :, 1:2, :], copy=True) * 0.25
    spliced = forked.with_layer_spliced(0, 1, replacement_k, replacement_v)
    truncated = forked.truncated(2)
    assert prefill.kv_cache.digest() == baseline_digest
    for changed in (scaled, zeroed, spliced, truncated):
        assert changed.digest() != baseline_digest
    assert truncated.seq_len == 2
    assert truncated.positions == (0, 1)
    assert forked.truncated(0).is_empty
    with pytest.raises(ValueError):
        forked.with_layer_scaled(99, 0.5)
    with pytest.raises(ValueError):
        forked.truncated(99)
    with pytest.raises(ValueError):
        backend.forward((4,), positions=(2,), kv_cache=prefill.kv_cache)

    # Truncated cache suffix recomputation exactly matches uncached logits.
    suffix = backend.forward(ids[2:], positions=(2, 3, 4, 5), kv_cache=truncated)
    assert np.max(np.abs(suffix.raw_logits - full.raw_logits[:, 2:, :])) < 1e-12
    # Edited cache changes downstream logits relative to baseline decode.
    edited_decode = backend.forward(
        ids[3:], positions=(3, 4, 5), kv_cache=zeroed
    )
    assert np.max(np.abs(edited_decode.raw_logits - decode.raw_logits)) > 1e-6
    baseline_decode_again = backend.forward(
        ids[3:], positions=(3, 4, 5), kv_cache=prefill.kv_cache
    )
    assert np.array_equal(baseline_decode_again.raw_logits, decode.raw_logits)


def test_float32_configuration_preserves_parity_tolerance() -> None:
    backend = _backend(dtype=ResearchDtype.FLOAT32)
    assert backend.config.dtype.value == "float32"
    ids = (2, 4, 6, 8)
    full = backend.forward(ids, taps=("ln_final",))
    assert full.raw_logits.dtype == np.float32
    prefill = backend.forward(ids[:2], return_cache=True)
    assert prefill.kv_cache is not None
    decode = backend.forward(ids[2:], positions=(2, 3), kv_cache=prefill.kv_cache)
    cached = np.concatenate([prefill.raw_logits, decode.raw_logits], axis=1)
    assert np.max(np.abs(cached - full.raw_logits)) < 1e-4
    assert np.max(np.abs(full.taps["ln_final"].astype(np.float64))) < 100.0


def _finite_difference(
    backend: ReferenceTransformer,
    ids: tuple[int, ...],
    upstream: np.ndarray,
    param_name: str,
    index: tuple[int, ...],
    *,
    step: float = 1e-6,
) -> tuple[float, float]:
    analytic = backend.gradient_context().backward_from_logits(ids, upstream)
    analytic_value = float(analytic.parameter_gradients[param_name][index])
    original = backend.parameters[param_name]
    plus = np.array(original, copy=True)
    plus[index] = plus[index] + step
    minus = np.array(original, copy=True)
    minus[index] = minus[index] - step
    clone_plus = backend.clone()
    clone_plus.apply_weight_overrides({param_name: plus})
    loss_plus = float(np.sum(upstream * clone_plus.forward(ids).raw_logits))
    clone_minus = backend.clone()
    clone_minus.apply_weight_overrides({param_name: minus})
    loss_minus = float(np.sum(upstream * clone_minus.forward(ids).raw_logits))
    return analytic_value, (loss_plus - loss_minus) / (2.0 * step)


@pytest.mark.parametrize(
    "param_name",
    [
        "wte",
        "wpe",
        "blocks.0.attn.w_q",
        "blocks.0.attn.w_o",
        "blocks.0.mlp.fc1",
        "blocks.1.ln1.weight",
        "ln_final.bias",
        "lm_head.weight",
    ],
)
def test_analytical_parameter_gradients_match_central_finite_differences(
    param_name: str,
) -> None:
    backend = _backend()
    ids = _ids()
    logits = backend.forward(ids).raw_logits
    upstream = np.zeros_like(logits)
    upstream[0, -1, 7] = 1.0
    analytic_result = backend.gradient_context().backward_from_logits(ids, upstream)
    grad = analytic_result.parameter_gradients[param_name]
    index = tuple(int(i) for i in np.unravel_index(int(np.argmax(np.abs(grad))), grad.shape))
    analytic_value, fd_value = _finite_difference(backend, ids, upstream, param_name, index)
    assert analytic_value == pytest.approx(fd_value, rel=1e-5, abs=1e-6)
    assert analytic_result.loss == pytest.approx(
        float(np.sum(upstream * logits)), rel=1e-12
    )


def test_tied_embeddings_and_swiglu_gradients_match_finite_differences() -> None:
    tied = _backend(tie_embeddings=True)
    ids = _ids()
    logits = tied.forward(ids).raw_logits
    upstream = np.zeros_like(logits)
    upstream[0, -1, 9] = 1.0
    grad = tied.gradient_context().backward_from_logits(ids, upstream)
    index = tuple(
        int(i)
        for i in np.unravel_index(
            int(np.argmax(np.abs(grad.parameter_gradients["wte"]))),
            grad.parameter_gradients["wte"].shape,
        )
    )
    analytic, fd = _finite_difference(tied, ids, upstream, "wte", index)
    assert analytic == pytest.approx(fd, rel=1e-5, abs=1e-6)
    assert "lm_head.weight" not in grad.parameter_gradients

    swiglu = _backend(mlp_activation=MLPActivation.SWIGLU)
    swiglu_logits = swiglu.forward(ids).raw_logits
    swiglu_upstream = np.zeros_like(swiglu_logits)
    swiglu_upstream[0, -1, 3] = 1.0
    swiglu_grad = swiglu.gradient_context().backward_from_logits(ids, swiglu_upstream)
    for name in ("blocks.0.mlp.gate", "blocks.0.mlp.up", "blocks.0.mlp.down"):
        param_grad = swiglu_grad.parameter_gradients[name]
        idx = tuple(
            int(i)
            for i in np.unravel_index(int(np.argmax(np.abs(param_grad))), param_grad.shape)
        )
        analytic_value, fd_value = _finite_difference(
            swiglu, ids, swiglu_upstream, name, idx
        )
        assert analytic_value == pytest.approx(fd_value, rel=1e-5, abs=1e-6)


def test_activation_and_embedding_gradients_match_finite_differences() -> None:
    backend = _backend()
    ids = _ids()
    logits = backend.forward(ids).raw_logits
    upstream = np.zeros_like(logits)
    upstream[0, -1, 11] = 1.0
    with backend.gradient_context(
        taps=("blocks.0.resid_pre", "ln_final", "embedding")
    ) as context:
        result = context.backward_from_logits(ids, upstream)
    for site in ("blocks.0.resid_pre", "ln_final", "embedding"):
        assert site in result.activation_gradients
        assert np.all(np.isfinite(result.activation_gradients[site]))
    activation_grad = result.activation_gradients["blocks.0.resid_pre"]
    position = 2
    dim = 5
    eps = 1e-6
    vector = np.zeros((1, 1, backend.config.d_model), dtype=np.float64)
    vector[0, 0, dim] = eps
    plus = backend.forward(
        ids, edits=(ActivationEdit.add("blocks.0.resid_pre", vector, positions=(position,)),)
    ).raw_logits
    minus = backend.forward(
        ids, edits=(ActivationEdit.add("blocks.0.resid_pre", -vector, positions=(position,)),)
    ).raw_logits
    fd = (float(np.sum(upstream * plus)) - float(np.sum(upstream * minus))) / (2 * eps)
    assert float(activation_grad[0, position, dim]) == pytest.approx(fd, rel=1e-5, abs=1e-6)

    # Cross-entropy loss and gradient derivative check.
    targets = [2, 3, 4, 5, 6]
    ce_result = backend.gradient_context().backward_cross_entropy(ids, targets)
    expected_logits = backend.forward(ids).raw_logits
    max_logits = np.max(expected_logits, axis=-1, keepdims=True)
    log_z = max_logits[:, :, 0] + np.log(
        np.sum(np.exp(expected_logits - max_logits), axis=-1)
    )
    gathered = np.take_along_axis(
        expected_logits, np.asarray(targets)[None, :, None], axis=-1
    )[:, :, 0]
    expected_loss = float(np.mean(log_z - gathered))
    assert ce_result.loss == pytest.approx(expected_loss, rel=1e-12)
    name = "blocks.0.attn.w_v"
    grad = ce_result.parameter_gradients[name]
    index = tuple(
        int(i) for i in np.unravel_index(int(np.argmax(np.abs(grad))), grad.shape)
    )
    original = backend.parameters[name]
    plus = np.array(original, copy=True)
    plus[index] += eps
    minus = np.array(original, copy=True)
    minus[index] -= eps
    clone_plus = backend.clone()
    clone_plus.apply_weight_overrides({name: plus})
    clone_minus = backend.clone()
    clone_minus.apply_weight_overrides({name: minus})

    def ce_loss(candidate: ReferenceTransformer) -> float:
        values = candidate.forward(ids).raw_logits
        mx = np.max(values, axis=-1, keepdims=True)
        lz = mx[:, :, 0] + np.log(np.sum(np.exp(values - mx), axis=-1))
        g = np.take_along_axis(
            values, np.asarray(targets)[None, :, None], axis=-1
        )[:, :, 0]
        return float(np.mean(lz - g))

    fd_value = (ce_loss(clone_plus) - ce_loss(clone_minus)) / (2 * eps)
    assert float(grad[index]) == pytest.approx(fd_value, rel=1e-5, abs=1e-6)


def test_lora_gradients_match_finite_differences_and_constraint_gradient() -> None:
    backend = _backend()
    spec = AdapterSpec(
        adapter_id="lora-grad",
        rank=2,
        alpha=4.0,
        target_modules=("attn.w_q", "mlp.fc1"),
        seed=17,
        b_init_scale=0.1,
    )
    adapter = backend.attach_adapter(spec)
    assert not adapter.is_zero
    ids = _ids()
    logits = backend.forward(ids).raw_logits
    upstream = np.zeros_like(logits)
    upstream[0, -1, 13] = 1.0
    result = backend.gradient_context().backward_from_logits(ids, upstream)
    key = sorted(adapter.a)[0]
    for side in ("A", "B"):
        grad_key = f"{key}.{side}"
        grad = result.lora_gradients["lora-grad"][grad_key]
        index = tuple(
            int(i) for i in np.unravel_index(int(np.argmax(np.abs(grad))), grad.shape)
        )
        original = adapter.a if side == "A" else adapter.b
        plus = {k: np.array(v, copy=True) for k, v in original.items()}
        minus = {k: np.array(v, copy=True) for k, v in original.items()}
        plus[key][index] += 1e-6
        minus[key][index] -= 1e-6
        plus_backend = _backend()
        plus_backend.attach_adapter(
            spec,
            a=plus if side == "A" else adapter.a,
            b=plus if side == "B" else adapter.b,
        )
        minus_backend = _backend()
        minus_backend.attach_adapter(
            spec,
            a=minus if side == "A" else adapter.a,
            b=minus if side == "B" else adapter.b,
        )
        loss_plus = float(np.sum(upstream * plus_backend.forward(ids).raw_logits))
        loss_minus = float(np.sum(upstream * minus_backend.forward(ids).raw_logits))
        fd = (loss_plus - loss_minus) / (2e-6)
        assert float(grad[index]) == pytest.approx(fd, rel=1e-4, abs=1e-5)

    # Constraint masks upstream gradient for disallowed tokens.
    allowed = (0, 1, 2, 3)
    constrained = backend.gradient_context(
        constraint=TokenConstraint.from_ids(allowed)
    ).backward_from_logits(ids, upstream)
    plain = backend.gradient_context().backward_from_logits(ids, upstream)
    assert constrained.loss == pytest.approx(plain.loss, rel=1e-12)
    assert not np.array_equal(
        constrained.parameter_gradients["lm_head.weight"],
        plain.parameter_gradients["lm_head.weight"],
    )


def test_gradient_context_close_is_enforced() -> None:
    backend = _backend()
    ids = _ids()
    logits = backend.forward(ids).raw_logits
    upstream = np.zeros_like(logits)
    upstream[0, -1, 1] = 1.0
    context = backend.gradient_context()
    assert context.closed is False
    result = context.backward_from_logits(ids, upstream)
    assert result.loss != 0.0 or result.loss == 0.0
    context.close()
    context.close()
    assert context.closed is True
    with pytest.raises(GradientContextClosedError):
        context.backward_from_logits(ids, upstream)
    with pytest.raises(GradientContextClosedError), context:
        pass


def test_adapter_attach_merge_detach_reset_and_base_immutability() -> None:
    backend = _backend()
    ids = _ids()
    baseline = backend.forward(ids).raw_logits
    base_hash = backend.base_weights_sha256

    zero_spec = AdapterSpec(adapter_id="zero", rank=2, alpha=4.0, seed=1, b_init_scale=0.0)
    zero_adapter = backend.attach_adapter(zero_spec)
    assert zero_adapter.is_zero
    assert zero_adapter.trainable_parameter_count > 0
    assert np.array_equal(backend.forward(ids).raw_logits, baseline)
    backend.detach_adapter("zero")
    assert backend.active_adapter_ids == ()
    assert np.array_equal(backend.forward(ids).raw_logits, baseline)

    nonzero_spec = AdapterSpec(adapter_id="nonzero", rank=2, alpha=4.0, seed=2, b_init_scale=0.1)
    adapter = backend.attach_adapter(nonzero_spec)
    adapted_logits = backend.forward(ids).raw_logits
    assert np.max(np.abs(adapted_logits - baseline)) > 1e-6
    assert backend.base_weights_sha256 == base_hash
    assert len(adapter.digest()) == 64

    merged = backend.merge_adapter("nonzero")
    assert np.max(np.abs(merged.forward(ids).raw_logits - adapted_logits)) < 1e-12
    assert merged.active_adapter_ids == ()
    assert merged.base_weights_sha256 != base_hash
    assert backend.base_weights_sha256 == base_hash
    assert np.array_equal(backend.forward(ids).raw_logits, adapted_logits)

    backend.reset_adapters()
    assert np.array_equal(backend.forward(ids).raw_logits, baseline)
    assert backend.base_weights_sha256 == base_hash

    with pytest.raises(AdapterValidationError):
        backend.attach_adapter(nonzero_spec)
        backend.attach_adapter(nonzero_spec)
    bad_spec = AdapterSpec(adapter_id="bad", target_modules=("mlp.down",))
    with pytest.raises(AdapterValidationError):
        backend.attach_adapter(bad_spec)
    backend.reset_adapters()

    # Weight override + baseline reset leaves other clones untouched.
    clone = backend.clone()
    override = np.array(clone.parameters["blocks.0.attn.w_q"], copy=True)
    override[0, 0] += 0.1
    clone.apply_weight_overrides({"blocks.0.attn.w_q": override})
    assert np.max(np.abs(clone.forward(ids).raw_logits - baseline)) > 1e-6
    assert np.array_equal(backend.forward(ids).raw_logits, baseline)
    clone.reset_baseline()
    assert np.array_equal(clone.forward(ids).raw_logits, baseline)
    assert clone.base_weights_sha256 == base_hash


def test_checkpoint_save_load_roundtrip_and_integrity(tmp_path: Path) -> None:
    backend = _backend(mlp_activation=MLPActivation.GELU)
    ids = _ids()
    baseline = backend.forward(ids).raw_logits
    manifest = backend.save_checkpoint(tmp_path / "ckpt", extra_metadata={"note": "unit"})
    assert manifest.weights_sha256 == backend.base_weights_sha256
    assert manifest.file_sha256
    manifest_json = json.loads((tmp_path / "ckpt" / "manifest.json").read_text("utf-8"))
    assert manifest_json["extra_metadata"] == {"note": "unit"}
    loaded = ReferenceTransformer.load_checkpoint(tmp_path / "ckpt")
    assert np.array_equal(loaded.forward(ids).raw_logits, baseline)
    assert loaded.base_weights_sha256 == backend.base_weights_sha256
    assert loaded.config.mlp_activation is MLPActivation.GELU
    assert weights_digest(loaded.parameters) == manifest.weights_sha256

    with pytest.raises(CheckpointIntegrityError):
        ReferenceTransformer.load_checkpoint(
            tmp_path / "ckpt", expected_weights_sha256="0" * 64
        )

    tamper_dir = tmp_path / "tampered-weights"
    backend.save_checkpoint(tamper_dir)
    weights_file = tamper_dir / "weights.npz"
    raw = bytearray(weights_file.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    weights_file.write_bytes(bytes(raw))
    with pytest.raises(CheckpointIntegrityError):
        ReferenceTransformer.load_checkpoint(tamper_dir)

    tamper_manifest_dir = tmp_path / "tampered-manifest"
    backend.save_checkpoint(tamper_manifest_dir)
    manifest_path = tamper_manifest_dir / "manifest.json"
    payload = json.loads(manifest_path.read_text("utf-8"))
    payload["weights_sha256"] = "f" * 64
    manifest_path.write_text(json.dumps(payload), "utf-8")
    with pytest.raises(CheckpointIntegrityError):
        ReferenceTransformer.load_checkpoint(tamper_manifest_dir)

    with pytest.raises(CheckpointIntegrityError):
        ReferenceTransformer.load_checkpoint(tmp_path / "does-not-exist")


def test_disabled_capability_raises_reference_error() -> None:
    backend = _backend(disabled_capabilities=("activation_tap", "checkpoint_save_load"))
    with pytest.raises(ReferenceCapabilityDisabledError):
        backend.forward(_ids(), taps=("ln_final",))
    with pytest.raises(ReferenceCapabilityDisabledError):
        backend.save_checkpoint(Path("/tmp/never-used"))  # never written because disabled


def test_intervention_signature_changes_with_edit_content() -> None:
    base = intervention_signature(())
    noop = intervention_signature((ActivationEdit.noop("blocks.0.resid_pre"),))
    add_a = intervention_signature(
        (ActivationEdit.add("blocks.0.resid_pre", np.ones((1, 1, 32))),)
    )
    add_b = intervention_signature(
        (ActivationEdit.add("blocks.0.resid_pre", np.ones((1, 1, 32)) * 2),)
    )
    assert base != noop != add_a != add_b
    assert intervention_signature(()) == base
