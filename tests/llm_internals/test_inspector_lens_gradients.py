"""Bounded capture, forward inspection, baseline logit lens and gradient tests (M7·1)."""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest

from pip_workbenches.llm_internals import (
    BaselineLogitLens,
    CaptureBudget,
    CaptureBudgetExceededError,
    CaptureCancelledError,
    ForwardInspector,
    GradientAttributor,
)
from pip_workbenches.session.handles import HandleLifetime
from pip_workbenches.session.reference_backend import ChatMessage, encode_chat
from pip_workbenches.session.session import ModelSession


def _tokens(content: str = "Name the next letter: A or B?") -> tuple[int, ...]:
    return encode_chat((ChatMessage(role="user", content=content),)).token_ids


def test_capture_budget_rejects_evicts_cancels_and_measures() -> None:
    budget = CaptureBudget(
        max_total_bytes=2048,
        max_handles=8,
        overflow_policy="reject",
        dtype=None,
    )
    first = budget.capture("first", np.ones((8, 8), dtype=np.float64), axes=("row", "col"))
    assert first.byte_size == 512
    assert first.axes == ("row", "col")
    assert first.shape == (8, 8)
    assert first.dtype == "float64"
    assert first.tolerance.max_abs_error > 0.0
    assert budget.used_bytes == 512
    assert budget.remaining_bytes == 1536
    snapshot = budget.snapshot()
    assert snapshot.hard_cap_enforced is True
    assert snapshot.cancellation_supported is True
    assert snapshot.gauge_fraction == pytest.approx(512 / 2048)

    second = budget.capture("second", np.ones((8, 8)), axes=("row", "col"))
    budget.capture("third", np.ones((8, 8)), axes=("row", "col"))
    assert budget.used_bytes == 1536
    with pytest.raises(CaptureBudgetExceededError) as exc_info:
        budget.capture("overflow", np.ones((16, 16)), axes=("row", "col"))
    error = exc_info.value
    assert error.reason == "total_capture_budget_exceeded"
    assert error.requested_bytes == 2048
    assert error.used_bytes == 1536
    assert error.max_total_bytes == 2048
    assert error.to_dict()["error_code"] == "capture_budget_exceeded"
    # Rejection leaves existing captures untouched.
    assert budget.used_bytes == 1536
    assert budget.capture_count == 3
    assert budget.evicted_count == 0
    assert budget.read(second).shape == (8, 8)
    assert budget.read(second, copy=True)[0, 0] == 1.0
    # Single capture larger than the cap is rejected even under evict policy.
    evict = CaptureBudget(
        max_total_bytes=1024, max_handles=8, overflow_policy="evict_lru"
    )
    oldest = evict.capture("oldest", np.ones(64), axes=("d",))
    _middle = evict.capture("middle", np.ones(64), axes=("d",))
    newest = evict.capture("newest", np.ones(64), axes=("d",))
    assert evict.used_bytes == 1024
    assert evict.evicted_count == 1
    assert evict.capture_count == 2
    assert evict.read(newest).shape == (64,)
    assert oldest.capture_id not in {rec.capture_id for rec in evict.records()}
    with pytest.raises(CaptureBudgetExceededError) as single_exc:
        evict.capture("too-big", np.ones((64, 64)), axes=("a", "b"))
    assert single_exc.value.reason == "single_capture_exceeds_cap"

    pinned_budget = CaptureBudget(
        max_total_bytes=1024, max_handles=8, overflow_policy="evict_lru"
    )
    pinned = pinned_budget.capture(
        "pinned",
        np.ones(64),
        axes=("d",),
        lifetime_scope=HandleLifetime.PINNED,
    )
    pinned_budget.capture(
        "pinned-2",
        np.ones(64),
        axes=("d",),
        lifetime_scope=HandleLifetime.PINNED,
    )
    with pytest.raises(CaptureBudgetExceededError) as pinned_exc:
        pinned_budget.capture(
            "pinned-3",
            np.ones(64),
            axes=("d",),
            lifetime_scope=HandleLifetime.PINNED,
        )
    assert pinned_exc.value.reason == "pinned_capture_capacity_exhausted"
    assert pinned_budget.read(pinned).shape == (64,)

    assert budget.release(first) is True
    assert budget.release(first) is False
    assert budget.released_count == 1
    released = budget.clear()
    assert released == 2
    assert budget.capture_count == 0
    assert budget.used_bytes == 0

    stop = threading.Event()
    stop.set()
    cancelled = CaptureBudget(stop_event=stop)
    with pytest.raises(CaptureCancelledError):
        cancelled.capture("cancel", np.ones(4), axes=("d",))
    with pytest.raises(CaptureCancelledError):
        cancelled.measure(lambda: 1)

    measured_budget = CaptureBudget(max_total_bytes=4096)
    value, measurement = measured_budget.measure(lambda: 42)
    assert value == 42
    assert measurement.planned_peak_bytes == 4096
    assert measured_budget.last_measurement is not None
    descriptor = measured_budget.last_measurement_descriptor()
    assert descriptor is not None
    assert "actual_peak_bytes" in descriptor
    assert "hardware" in descriptor
    assert "limitations" in descriptor


def test_forward_inspection_captures_declared_tensors_and_measurements(
    session: ModelSession,
) -> None:
    inspector = ForwardInspector(session)
    tokens = _tokens()
    snapshot = inspector.inspect(tokens)
    assert snapshot.measurement is not None
    assert snapshot.measurement["planned_peak_bytes"] == 8 * 1024 * 1024
    assert snapshot.measurement["actual_peak_bytes"] >= 0
    assert "hardware" in snapshot.measurement
    assert snapshot.capture_overhead_ms >= 0.0
    assert snapshot.dtype == "float64"
    assert snapshot.tolerance.max_abs_error > 0.0
    labels = set(snapshot.capture_map())
    expected = {
        "raw_logits",
        "embedding",
        "ln_final",
        "blocks.0.resid_pre",
        "blocks.0.resid_post",
        "blocks.0.ln1_out",
        "blocks.0.ln2_out",
        "blocks.0.attn_pattern",
        "blocks.0.attn_out",
        "blocks.0.mlp_out",
        "blocks.1.resid_pre",
        "blocks.1.resid_post",
    }
    assert expected <= labels
    assert "blocks.1.mlp_out" in labels
    raw_capture = snapshot.logits_capture
    assert raw_capture.axes == ("batch", "seq", "vocab")
    assert raw_capture.shape == (1, len(tokens), session.backend.config.vocab_size)
    expected_bytes = raw_capture.shape[0] * raw_capture.shape[1]
    expected_bytes *= raw_capture.shape[2] * 8
    assert raw_capture.byte_size == expected_bytes
    assert raw_capture.tolerance.max_abs_error > 0.0
    raw = inspector.budget.read(raw_capture)
    assert np.allclose(
        raw, session.backend.forward(tokens).raw_logits, atol=1e-12, rtol=0.0
    )
    pattern_capture = snapshot.capture_for("blocks.0.attn_pattern")
    assert pattern_capture.axes == ("batch", "heads", "query", "key")
    pattern = inspector.budget.read(pattern_capture)
    assert np.allclose(np.sum(pattern, axis=-1), 1.0, atol=1e-12)
    upper = np.triu(np.ones((len(tokens), len(tokens)), dtype=bool), k=1)
    assert np.all(pattern[:, :, upper] == 0.0)
    embedding_capture = snapshot.capture_for("embedding")
    assert embedding_capture.axes == ("batch", "seq", "d_model")
    assert embedding_capture.shape == (1, len(tokens), session.backend.config.d_model)

    descriptor = snapshot.descriptor()
    encoded = json.dumps(descriptor, sort_keys=True)
    assert "ndarray" not in encoded
    assert "raw_logits" in encoded
    assert descriptor["budget"]["hard_cap_enforced"] is True

    positional = inspector.inspect_positional_encoding(tokens)
    assert positional.kind == "learned_additive_wpe"
    assert positional.rope_supported is False
    assert "rotary" in positional.rope_reason
    assert positional.capture.axes == ("positions", "d_model")
    wpe_values = inspector.budget.read(positional.capture)
    assert np.allclose(
        wpe_values, session.backend.parameters["wpe"][: len(tokens)]
    )

    attention = inspector.inspect_attention_heads(tokens, layers=(0,))
    assert len(attention.heads) == session.backend.config.n_heads
    assert all(head.layer == 0 for head in attention.heads)
    assert all(head.query_position == len(tokens) - 1 for head in attention.heads)
    assert all(head.causal_leak_max_abs == 0.0 for head in attention.heads)
    assert all(0.0 <= head.top_weight <= 1.0 for head in attention.heads)
    head_pattern = inspector.read_head_pattern(attention, layer=0, head=1)
    full_pattern = inspector.budget.read(attention.pattern_capture(0))
    assert np.array_equal(head_pattern, full_pattern[0, 1])
    assert "heads" in attention.descriptor()

    # Cooperative cancellation is honored between forward captures too.
    stop = threading.Event()
    stop.set()
    cancelled = ForwardInspector(
        session, budget=CaptureBudget(stop_event=stop)
    )
    with pytest.raises(CaptureCancelledError):
        cancelled.inspect(tokens)


def test_inspection_cap_overflow_rolls_back_partial_captures(session: ModelSession) -> None:
    tokens = _tokens()
    # Large enough for raw logits (~67 KB) but not for every tap capture, so the
    # overflow happens mid-capture sequence and must roll back every capture
    # created by this call.
    budget = CaptureBudget(max_total_bytes=80_000, overflow_policy="reject")
    inspector = ForwardInspector(session, budget=budget, measure_peak=False)
    with pytest.raises(CaptureBudgetExceededError) as exc_info:
        inspector.inspect(tokens)
    assert exc_info.value.reason == "total_capture_budget_exceeded"
    assert budget.capture_count == 0
    assert budget.used_bytes == 0

    tiny_budget = CaptureBudget(max_total_bytes=4096, overflow_policy="reject")
    tiny_inspector = ForwardInspector(
        session, budget=tiny_budget, measure_peak=False
    )
    with pytest.raises(CaptureBudgetExceededError) as single_exc:
        tiny_inspector.inspect(tokens)
    assert single_exc.value.reason == "single_capture_exceeds_cap"
    assert tiny_budget.capture_count == 0
    assert tiny_budget.used_bytes == 0


def test_baseline_logit_lens_matches_final_raw_logits_and_declares_scope(
    session: ModelSession,
) -> None:
    tokens = _tokens()
    target, foil = ord("A"), ord("B")
    lens = BaselineLogitLens(session)
    result = lens.run(tokens, target_token_id=target, foil_token_id=foil, top_k=4)
    assert len(result.layers) == session.backend.config.n_layers
    assert result.position == len(tokens) - 1
    assert result.target_token_id == target
    assert result.foil_token_id == foil
    assert len(result.margin_trajectory) == session.backend.config.n_layers
    assert result.final_lens_matches_raw_logits.passed is True
    assert result.final_lens_matches_raw_logits.max_abs_error <= result.tolerance.max_abs_error
    assert result.tuned_lens_implemented is False
    assert result.sae_feature_probes_implemented is False
    assert "tuned lens" in result.scope_note.lower()
    assert "M7·4" in result.scope_note
    assert "not implemented" in result.scope_note.lower()
    for layer in result.layers:
        assert len(layer.top_tokens) == 4
        assert 0.0 <= layer.max_probability <= 1.0
        assert layer.entropy_nats >= 0.0
        assert layer.target_probability is not None
        assert layer.foil_probability is not None
        assert 0.0 <= layer.target_probability <= 1.0
        assert 0.0 <= layer.foil_probability <= 1.0
        assert layer.target_minus_foil_margin is not None
        assert layer.residual_capture.axes == ("batch", "seq", "d_model")
        assert layer.logits_capture.axes == ("batch", "seq", "vocab")
        top_prob = layer.top_tokens[0].probability
        assert top_prob == pytest.approx(layer.max_probability)
    expected_last_margin = float(
        session.backend.forward(tokens).raw_logits[0, -1, target]
        - session.backend.forward(tokens).raw_logits[0, -1, foil]
    )
    assert result.margin_trajectory[-1] == pytest.approx(expected_last_margin, abs=1e-9)
    descriptor = result.descriptor()
    assert descriptor["tuned_lens_implemented"] is False
    assert "ndarray" not in json.dumps(descriptor, sort_keys=True)

    no_pair = lens.run(tokens, top_k=2)
    assert no_pair.target_token_id is None
    assert no_pair.foil_token_id is None
    assert no_pair.margin_trajectory == ()
    with pytest.raises(ValueError, match="both target_token_id and foil_token_id"):
        lens.run(tokens, target_token_id=target)
    with pytest.raises(ValueError, match="must differ"):
        lens.run(tokens, target_token_id=target, foil_token_id=target)


def test_gradient_attribution_matches_finite_differences_and_saliency_math(
    session: ModelSession,
) -> None:
    tokens = _tokens()
    target, foil = ord("A"), ord("B")
    attributor = GradientAttributor(session)
    result = attributor.attribute(
        tokens,
        target_token_id=target,
        foil_token_id=foil,
        activation_sites=("blocks.0.resid_post",),
    )
    assert result.position == len(tokens) - 1
    assert result.target_token_id == target
    assert result.foil_token_id == foil
    expected_objective = (
        f"logit[{len(tokens) - 1}, {target}] - logit[{len(tokens) - 1}, {foil}]"
    )
    assert result.objective == expected_objective
    baseline = session.backend.forward(tokens).raw_logits
    expected_margin = float(baseline[0, -1, target] - baseline[0, -1, foil])
    assert result.baseline_margin == pytest.approx(expected_margin, abs=1e-12)
    assert result.input_embedding_gradient_capture.axes == ("batch", "seq", "d_model")
    assert result.saliency_capture.axes == ("batch", "seq", "d_model")
    gradient = attributor.budget.read(result.input_embedding_gradient_capture)
    saliency = attributor.budget.read(result.saliency_capture)
    embedding = attributor.budget.read(
        result.baseline_forward.capture_for("embedding")
    )
    assert gradient.shape == embedding.shape
    assert np.allclose(saliency, gradient * embedding, atol=1e-12, rtol=0.0)
    assert result.saliency_l2_norm == pytest.approx(float(np.linalg.norm(saliency)))
    assert result.top_positions
    assert result.top_positions[0].position >= 0
    assert len(result.top_dimensions_at_position) >= 1
    dimension_scores = [abs(item.saliency) for item in result.top_dimensions_at_position]
    assert dimension_scores == sorted(dimension_scores, reverse=True)
    assert len(result.activation_gradients) == 1
    site = result.activation_gradients[0]
    assert site.site == "blocks.0.resid_post"
    assert site.capture.axes == ("batch", "seq", "d_model")
    assert site.position_gradient_l2_norm > 0.0
    checks = {check.name: check for check in result.finite_difference_checks}
    assert "input_embedding" in checks
    assert "activation:blocks.0.resid_post" in checks
    for check in checks.values():
        assert check.passed is True
        assert check.abs_error <= max(1e-4, check.tolerance.max_abs_error * 1e4) or (
            check.rel_error <= 1e-3
        )
    assert result.all_finite_difference_checks_passed is True
    assert result.measurement is not None
    assert "actual_peak_bytes" in result.measurement
    descriptor = result.descriptor()
    assert "does not prove causal mechanism" in descriptor["scope_note"]
    assert "never evidence about a closed model" in descriptor["scope_note"]
    assert "ndarray" not in json.dumps(descriptor, sort_keys=True)

    with pytest.raises(ValueError, match="without gradient attribution support"):
        attributor.attribute(
            tokens,
            target_token_id=target,
            foil_token_id=foil,
            activation_sites=("blocks.0.attn_pattern",),
        )
    with pytest.raises(ValueError, match="must differ"):
        attributor.attribute(tokens, target_token_id=target, foil_token_id=target)
