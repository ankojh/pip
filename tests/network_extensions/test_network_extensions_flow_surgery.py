"""Attention-mask, layer-skip/reorder and early-exit flow surgery tests (M7·4)."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from pip_workbenches.llm_internals.inspector import (
    CaptureBudget,
    CaptureBudgetExceededError,
    CaptureCancelledError,
)
from pip_workbenches.llm_internals.logit_lens import BaselineLogitLens
from pip_workbenches.llm_internals.surgery import (
    ActivationSurgeon,
    InternalsPluginRegistry,
    InterventionPlan,
    shared_internals_registry,
)
from pip_workbenches.network_extensions import (
    FLOW_SURGERY_PLUGIN_IDS,
    AttentionMaskOverride,
    FlowSurgeryEngine,
    FlowSurgeryError,
    default_causal_mask,
    diagonal_only_mask,
    register_flow_surgery_plugins,
    sliding_window_mask,
)
from pip_workbenches.session.parity import (
    compare_arrays,
    tolerance_for,
)
from pip_workbenches.session.reference_backend import (
    MLPActivation,
    ReferenceTransformer,
    ReferenceTransformerConfig,
)
from pip_workbenches.session.session import ModelSessionManager

TOKENS = (1, 2, 3, 4, 5, 6)


def _read_capture(budget: CaptureBudget, capture) -> np.ndarray:
    return np.asarray(budget.read(capture, copy=True), dtype=np.float64)


def test_flow_plugins_register_cleanly_with_m7_1_registry(session) -> None:
    for plugin_id in FLOW_SURGERY_PLUGIN_IDS:
        assert plugin_id in shared_internals_registry()
    surgeon = ActivationSurgeon(session)
    for plugin_id in FLOW_SURGERY_PLUGIN_IDS:
        availability = surgeon.plugin_availability(plugin_id)
        assert availability.available is True
        assert availability.plugin_id == plugin_id

    fresh = InternalsPluginRegistry()
    specs = register_flow_surgery_plugins(fresh)
    assert tuple(spec.plugin_id for spec in specs) == FLOW_SURGERY_PLUGIN_IDS
    assert all(spec.implemented_by_ticket == "M7·4" for spec in specs)
    again = register_flow_surgery_plugins(fresh)
    assert tuple(spec.plugin_id for spec in again) == FLOW_SURGERY_PLUGIN_IDS
    for plugin_id in FLOW_SURGERY_PLUGIN_IDS:
        assert plugin_id in fresh


def test_flow_baseline_matches_reference_and_captures_named_axes(session) -> None:
    engine = FlowSurgeryEngine(session)
    result = engine.run_layer_skip(
        TOKENS,
        [0],
        capture_sites=("blocks.0.attn_pattern", "blocks.0.resid_post"),
    )
    expected = np.asarray(session.backend.forward(TOKENS).raw_logits, dtype=np.float64)
    baseline_logits = _read_capture(
        engine.budget,
        result.baseline_capture.capture_for("layer_skip:baseline:raw_logits"),
    )
    restored_logits = _read_capture(
        engine.budget,
        result.restored_capture.capture_for("layer_skip:restored:raw_logits"),
    )
    tolerance = tolerance_for(session.identity.dtype)
    assert compare_arrays(baseline_logits, expected, tolerance).passed is True
    assert compare_arrays(restored_logits, expected, tolerance).passed is True
    assert result.named_axes["raw_logits"] == ("batch", "seq", "vocab")
    assert result.named_axes["blocks.0.attn_pattern"] == (
        "batch",
        "heads",
        "query",
        "key",
    )
    assert result.named_axes["blocks.0.resid_post"] == ("batch", "seq", "d_model")
    assert result.baseline_capture.capture_for("layer_skip:baseline:raw_logits").axes == (
        "batch",
        "seq",
        "vocab",
    )
    assert result.named_axes == result.intervened_capture.named_axes
    for record in result.baseline_capture.captures:
        assert record.handle.handle_id
        assert record.byte_size > 0
    assert result.changed is True
    assert result.restoration_passed is True
    assert result.restoration_comparison.passed is True
    assert result.base_weights_preserved is True
    assert result.base_weights_sha256 == session.backend.base_weights_sha256
    assert result.budget.hard_cap_enforced is True
    assert result.descriptor()["operation"] == "layer_skip"


def test_layer_skip_agrees_with_m7_1_activation_surgeon_zero_edits(session) -> None:
    engine = FlowSurgeryEngine(session)
    engine_result = engine.run_layer_skip(TOKENS, [0], capture_sites=("blocks.0.resid_post",))
    surgeon = ActivationSurgeon(
        session,
        budget=CaptureBudget(dtype=session.identity.dtype),
    )
    plan = surgeon.build("layer_skip", TOKENS, {"layers": [0]})
    assert plan.plugin_id == "layer_skip"
    assert len(plan.edits) == 2
    assert {edit.site for edit in plan.edits} == {
        "blocks.0.attn_out",
        "blocks.0.mlp_out",
    }
    surgery = surgeon.apply(TOKENS, plan)
    tolerance = tolerance_for(session.identity.dtype)
    engine_logits = _read_capture(
        engine.budget,
        engine_result.intervened_capture.capture_for("layer_skip:intervened:raw_logits"),
    )
    surgeon_logits = _read_capture(surgeon.budget, surgery.intervened.logits_capture)
    assert compare_arrays(engine_logits, surgeon_logits, tolerance).passed is True
    assert surgery.restoration_passed is True
    assert surgery.base_weights_preserved is True


def test_layer_reorder_and_early_exit_projection_and_restoration(session) -> None:
    engine = FlowSurgeryEngine(session)
    reordered = engine.run_layer_reorder(
        TOKENS, (1, 0), capture_sites=("blocks.0.resid_post",)
    )
    assert reordered.operation == "layer_reorder"
    assert reordered.parameters["layer_order"] == [1, 0]
    assert reordered.changed is True
    assert reordered.restoration_passed is True
    assert reordered.base_weights_preserved is True

    with pytest.raises(FlowSurgeryError) as bad_order:
        engine.run_layer_reorder(TOKENS, (0, 0))
    assert bad_order.value.reason_code == "invalid_layer_order"

    early = engine.run_early_exit(TOKENS, 0)
    assert early.operation == "early_exit"
    assert early.parameters["early_exit_layer"] == 0
    assert early.changed is True
    assert early.restoration_passed is True
    assert early.base_weights_preserved is True
    with pytest.raises(FlowSurgeryError) as bad_exit:
        engine.run_early_exit(TOKENS, 99)
    assert bad_exit.value.reason_code == "layer_index_mismatch"

    lens_budget = CaptureBudget(dtype=session.identity.dtype)
    lens = BaselineLogitLens(session, budget=lens_budget).run(
        TOKENS, target_token_id=ord("A"), foil_token_id=ord("B")
    )
    layer0_logits = _read_capture(lens_budget, lens.layers[0].logits_capture)
    early_logits = engine.early_exit_logits(TOKENS, 0)
    tolerance = tolerance_for(session.identity.dtype)
    assert early_logits.shape == (1, len(TOKENS), session.backend.config.vocab_size)
    assert (
        compare_arrays(
            early_logits[0, -1, :],
            layer0_logits[0, 0, :],
            tolerance,
        ).passed
        is True
    )


def test_attention_mask_override_causal_and_head_specific_and_invalid(session) -> None:
    engine = FlowSurgeryEngine(session)
    seq_len = len(TOKENS)
    sliding = engine.run_attention_mask_override(
        TOKENS,
        AttentionMaskOverride.sliding_window(seq_len, 2, layers=(0,)),
        capture_sites=("blocks.0.attn_pattern",),
    )
    assert sliding.operation == "attention_mask_override"
    assert sliding.parameters["attention_mask"]["label"] == "sliding_window_2"
    assert sliding.changed is True
    assert sliding.restoration_passed is True
    assert sliding.base_weights_preserved is True
    pattern = _read_capture(
        engine.budget,
        sliding.intervened_capture.capture_for(
            "attention_mask_override:intervened:blocks.0.attn_pattern"
        ),
    )
    assert pattern.shape == (
        1,
        session.backend.config.n_heads,
        seq_len,
        seq_len,
    )
    assert np.all(pattern[:, :, :, :] >= -1e-12)

    # Head-specific 3-D mask: head 0 attends only to itself; other heads causal.
    n_heads = session.backend.config.n_heads
    per_head = np.zeros((n_heads, seq_len, seq_len), dtype=np.bool_)
    per_head[0] = diagonal_only_mask(seq_len)
    for head in range(1, n_heads):
        per_head[head] = default_causal_mask(seq_len)
    head_specific = engine.run_attention_mask_override(
        TOKENS,
        AttentionMaskOverride(allowed=per_head, layers=(1,), heads=(0,), label="head0_diag"),
        capture_sites=("blocks.1.attn_pattern",),
    )
    assert head_specific.changed is True
    assert head_specific.restoration_passed is True
    pattern_head = _read_capture(
        engine.budget,
        head_specific.intervened_capture.capture_for(
            "attention_mask_override:intervened:blocks.1.attn_pattern"
        ),
    )
    assert np.allclose(pattern_head[0, 0], np.eye(seq_len), atol=1e-9)

    with pytest.raises(FlowSurgeryError) as empty_row:
        engine.run_attention_mask_override(
            TOKENS,
            AttentionMaskOverride(allowed=np.zeros((seq_len, seq_len), dtype=np.bool_)),
        )
    assert empty_row.value.reason_code == "attention_mask_empty_row"

    with pytest.raises(FlowSurgeryError) as wrong_shape:
        engine.run_attention_mask_override(
            TOKENS,
            AttentionMaskOverride(allowed=np.ones((2, 2), dtype=np.bool_)),
        )
    assert wrong_shape.value.reason_code == "attention_mask_shape_mismatch"

    with pytest.raises(FlowSurgeryError) as wrong_layer:
        engine.run_attention_mask_override(
            TOKENS,
            AttentionMaskOverride(
                allowed=sliding_window_mask(seq_len, 2), layers=(99,)
            ),
        )
    assert wrong_layer.value.reason_code == "layer_index_mismatch"

    with pytest.raises(FlowSurgeryError):
        AttentionMaskOverride(allowed=np.ones((seq_len, seq_len)), layers=(-1,))


def test_flow_plans_from_m7_1_registry_execute_in_flow_engine(session) -> None:
    surgeon = ActivationSurgeon(session)
    engine = FlowSurgeryEngine(session)
    mask = sliding_window_mask(len(TOKENS), 3)
    mask_plan = surgeon.build(
        "attention_mask_override",
        TOKENS,
        {"allowed": mask.tolist(), "layers": [0], "label": "plan_mask"},
    )
    assert mask_plan.metadata["requires_flow_runtime"] is True
    mask_result = engine.run_plan(TOKENS, mask_plan)
    assert mask_result.operation == "attention_mask_override"
    assert mask_result.restoration_passed is True

    reorder_plan = surgeon.build("layer_reorder", TOKENS, {"layer_order": [1, 0]})
    reorder_result = engine.run_plan(TOKENS, reorder_plan)
    assert reorder_result.operation == "layer_reorder"
    assert reorder_result.restoration_passed is True

    early_plan = surgeon.build("early_exit", TOKENS, {"early_exit_layer": 0})
    early_result = engine.run_plan(TOKENS, early_plan)
    assert early_result.operation == "early_exit"
    assert early_result.restoration_passed is True

    skip_plan = surgeon.build("layer_skip", TOKENS, {"layers": [1]})
    skip_result = engine.run_plan(TOKENS, skip_plan)
    assert skip_result.operation == "layer_skip"
    assert skip_result.restoration_passed is True

    bad_plan = InterventionPlan(
        intervention_id="bad-plan",
        plugin_id="steering_vector",
        description="not a flow plan",
        edits=(),
        metadata={},
    )
    with pytest.raises(FlowSurgeryError) as invalid_plan:
        engine.run_plan(TOKENS, bad_plan)
    assert invalid_plan.value.reason_code == "invalid_plan"


def test_flow_capture_budget_hard_cap_cancellation_and_swiglu_parity() -> None:
    manager = ModelSessionManager(backend=ReferenceTransformer())
    try:
        session = manager.open_session(session_id="flow-budget-test")
        tiny = CaptureBudget(
            max_total_bytes=64,
            overflow_policy="reject",
            dtype=session.identity.dtype,
        )
        with pytest.raises(CaptureBudgetExceededError):
            FlowSurgeryEngine(session, budget=tiny).run_layer_skip(TOKENS, [0])

        stop = threading.Event()
        stop.set()
        with pytest.raises(CaptureCancelledError):
            FlowSurgeryEngine(session, stop_event=stop).run_layer_skip(TOKENS, [0])
    finally:
        manager.close()

    swiglu_config = ReferenceTransformerConfig(
        mlp_activation=MLPActivation.SWIGLU,
        d_model=16,
        d_mlp=24,
        n_layers=2,
        n_heads=2,
        max_seq_len=64,
    )
    manager2 = ModelSessionManager(backend=ReferenceTransformer(swiglu_config))
    try:
        session2 = manager2.open_session(session_id="flow-swiglu-test")
        engine = FlowSurgeryEngine(session2)
        result = engine.run_layer_skip(TOKENS, [1])
        expected = np.asarray(session2.backend.forward(TOKENS).raw_logits, dtype=np.float64)
        baseline_logits = _read_capture(
            engine.budget,
            result.baseline_capture.capture_for("layer_skip:baseline:raw_logits"),
        )
        tolerance = tolerance_for(session2.identity.dtype)
        assert compare_arrays(baseline_logits, expected, tolerance).passed is True
        assert result.restoration_passed is True
    finally:
        manager2.close()
