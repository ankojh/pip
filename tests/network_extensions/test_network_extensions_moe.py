"""MoE router gate and expert top-k extension tests (M7·4)."""

from __future__ import annotations

import numpy as np
import pytest

from pip_workbenches.network_extensions import (
    DENSE_NOT_MOE_REASON,
    REFERENCE_MOE_EVIDENCE_CLASS,
    ExtensionKind,
    MoEArchitectureError,
    MoERouterLab,
    ReferenceMoEConfig,
    ReferenceMoETransformer,
    architecture_for_dense_backend,
    default_extension_registry,
    moe_extension_availability,
)
from pip_workbenches.session.identity import EvidenceClass
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)

TOKENS = (1, 2, 3, 4, 5, 6)


def test_dense_reference_transformer_cannot_claim_moe_support(session) -> None:
    dense = ReferenceTransformer(ReferenceTransformerConfig())
    assert dense.identity.evidence_class is EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER
    availability = moe_extension_availability(dense)
    assert availability.available is False
    assert availability.unavailable_state is not None
    assert availability.unavailable_state.reason_code == DENSE_NOT_MOE_REASON
    assert availability.unavailable_state.reason_code == "architecture_is_dense_not_moe"
    assert DENSE_NOT_MOE_REASON in availability.reason
    assert DENSE_NOT_MOE_REASON in availability.visible_state

    topk_availability = moe_extension_availability(
        dense, kind=ExtensionKind.MOE_EXPERT_TOPK
    )
    assert topk_availability.available is False
    assert topk_availability.unavailable_state is not None
    assert topk_availability.unavailable_state.reason_code == DENSE_NOT_MOE_REASON

    with pytest.raises(MoEArchitectureError) as dense_lab:
        MoERouterLab(dense)
    assert dense_lab.value.reason_code == DENSE_NOT_MOE_REASON
    assert "architecture_is_dense_not_moe" in str(dense_lab.value)
    with pytest.raises(MoEArchitectureError) as session_lab:
        MoERouterLab(session)
    assert session_lab.value.reason_code == DENSE_NOT_MOE_REASON

    registry = default_extension_registry()
    compat = registry.compatibility(
        "moe_expert_topk",
        identity=dense.identity,
        architecture=architecture_for_dense_backend(dense),
    )
    assert compat.available is False
    assert compat.unavailable_state is not None
    assert compat.unavailable_state.reason_code == DENSE_NOT_MOE_REASON


def test_reference_moe_model_is_genuinely_sparse_moe_and_deterministic() -> None:
    config = ReferenceMoEConfig(
        d_model=16,
        n_heads=2,
        d_ff=24,
        n_experts=4,
        top_k=2,
        max_seq_len=64,
        seed=4,
    )
    model = ReferenceMoETransformer(config)
    assert model.evidence_class == REFERENCE_MOE_EVIDENCE_CLASS
    assert REFERENCE_MOE_EVIDENCE_CLASS == "deterministic_reference_moe"
    first = model.forward(
        TOKENS,
        taps=("blocks.0.router_logits", "blocks.0.moe_out", "blocks.0.resid_post"),
    )
    second = model.forward(TOKENS)
    assert first.evidence_class == "deterministic_reference_moe"
    assert first.raw_logits.shape == (1, len(TOKENS), config.vocab_size)
    assert np.array_equal(first.raw_logits, second.raw_logits)
    assert first.weights_sha256 == model.base_weights_sha256
    assert len(first.router_logits) == config.n_layers
    assert len(first.router_probs) == config.n_layers
    for layer in range(config.n_layers):
        assert first.router_logits[layer].shape == (1, len(TOKENS), config.n_experts)
        assert first.router_probs[layer].shape == (1, len(TOKENS), config.n_experts)
        sums = np.sum(first.router_probs[layer], axis=-1)
        assert np.allclose(sums, 1.0, atol=1e-9)
        assert first.top_k_indices[layer].shape == (1, len(TOKENS), config.top_k)
        assert first.top_k_weights[layer].shape == (1, len(TOKENS), config.top_k)
        weights_sum = np.sum(first.top_k_weights[layer], axis=-1)
        assert np.allclose(weights_sum, 1.0, atol=1e-9)
        unique_per_position = [
            len(set(row)) for row in first.top_k_indices[layer][0].tolist()
        ]
        assert all(count == config.top_k for count in unique_per_position)
        assert float(np.sum(first.expert_load_fractions[layer])) == pytest.approx(1.0)
        assert 0.0 <= first.load_balance_entropy_nats[layer] <= np.log(config.n_experts) + 1e-9
        assert 0.0 <= first.load_balance_entropy_normalized[layer] <= 1.0
        assert 0.0 <= first.router_entropy_nats[layer] <= np.log(config.n_experts) + 1e-9
    assert "blocks.0.router_logits" in first.taps
    assert "blocks.0.moe_out" in first.taps
    assert "blocks.0.resid_post" in first.taps
    descriptor = first.descriptor()
    assert descriptor["evidence_class"] == "deterministic_reference_moe"
    assert "deterministic_reference_moe" in str(descriptor["note"])

    signature = model.architecture_signature()
    assert signature.architecture == "sparse_moe_transformer"
    assert signature.is_moe is True
    assert signature.n_experts == 4
    assert signature.top_k == 2
    assert signature.evidence_class == "deterministic_reference_moe"

    availability = moe_extension_availability(model)
    assert availability.available is True
    assert availability.architecture_compatible is True


def test_router_gate_override_forces_routing_changes_logits_and_restores() -> None:
    model = ReferenceMoETransformer(ReferenceMoEConfig(seed=2, max_seq_len=64))
    baseline = model.forward(TOKENS)
    baseline_top_last = set(baseline.top_k_indices[0][0, -1].tolist())
    missing_expert = next(
        expert for expert in range(model.config.n_experts) if expert not in baseline_top_last
    )
    lab = MoERouterLab(model)
    result = lab.router_gate_override(
        TOKENS,
        layer_index=0,
        positions=(len(TOKENS) - 1,),
        logit_delta={missing_expert: 25.0},
    )
    assert result.operation == "router_gate_override"
    assert result.evidence_class == "deterministic_reference_moe"
    assert result.changed is True
    assert result.restoration_passed is True
    assert result.base_weights_preserved is True
    assert result.base_weights_sha256 == model.base_weights_sha256
    assert result.restoration_comparison.passed is True
    assert result.baseline_logits_capture.axes == ("batch", "seq", "vocab")
    assert result.intervened_logits_capture.axes == ("batch", "seq", "vocab")
    assert result.intervened_router_capture.axes == ("batch", "seq", "n_experts")
    assert missing_expert in result.intervened_routing.top_k_indices_by_position[-1]
    assert result.intervened_routing.top_k_indices_by_position[-1] != (
        result.baseline_routing.top_k_indices_by_position[-1]
    )
    assert result.restored_routing.top_k_indices_by_position == (
        result.baseline_routing.top_k_indices_by_position
    )
    assert np.allclose(
        np.asarray(result.restored_routing.top_k_weights_by_position, dtype=np.float64),
        np.asarray(result.baseline_routing.top_k_weights_by_position, dtype=np.float64),
    )
    assert model.base_weights_sha256 == result.base_weights_sha256
    assert result.descriptor()["evidence_class"] == "deterministic_reference_moe"

    replacement = lab.router_gate_override(
        TOKENS,
        layer_index=0,
        positions=(0,),
        replacement_logits=[10.0, 20.0, 5.0, -5.0],
    )
    assert replacement.changed is True
    assert replacement.intervened_routing.top_k_indices_by_position[0] == (1, 0)
    assert replacement.restoration_passed is True


def test_expert_topk_forcing_and_expert_ablation_and_reset_parity() -> None:
    model = ReferenceMoETransformer(ReferenceMoEConfig(seed=7, max_seq_len=64))
    lab = MoERouterLab(model)
    forced = lab.force_expert_topk(
        TOKENS,
        layer_index=0,
        expert_ids=(2, 3),
        position=len(TOKENS) - 1,
    )
    assert forced.operation == "force_expert_topk"
    assert forced.intervened_routing.top_k_indices_by_position[-1] == (2, 3)
    assert forced.restoration_passed is True
    assert forced.base_weights_preserved is True
    assert forced.restored_routing.top_k_indices_by_position == (
        forced.baseline_routing.top_k_indices_by_position
    )
    assert forced.changed is True

    baseline = model.forward(TOKENS)
    used_expert = int(baseline.top_k_indices[0][0, 0, 0])
    ablated = lab.ablate_expert(TOKENS, layer_index=0, expert_id=used_expert)
    assert ablated.operation == "ablate_expert"
    assert ablated.changed is True
    assert ablated.restoration_passed is True
    assert ablated.base_weights_preserved is True
    assert ablated.intervened_routing.top_k_indices_by_position == (
        ablated.baseline_routing.top_k_indices_by_position
    )
    assert ablated.restoration_comparison.passed is True
    assert model.base_weights_sha256 == ablated.base_weights_sha256

    reset = lab.verify_baseline_reset(TOKENS, layer_index=0)
    assert reset.passed is True
    assert reset.comparison.passed is True
    assert reset.base_weights_preserved is True
    assert reset.evidence_class == "deterministic_reference_moe"
    assert "deterministic_reference_moe" in reset.detail

    with pytest.raises(ValueError):
        lab.force_expert_topk(TOKENS, layer_index=0, expert_ids=(0, 0))
    with pytest.raises(ValueError):
        lab.force_expert_topk(TOKENS, layer_index=0, expert_ids=(0, 1, 2))
    with pytest.raises(ValueError):
        lab.ablate_expert(TOKENS, layer_index=0, expert_id=99)
    with pytest.raises(ValueError):
        lab.router_gate_override(TOKENS, layer_index=0)


def test_moe_extension_is_independent_of_sae_and_tuned_lens_registry_state() -> None:
    model = ReferenceMoETransformer(ReferenceMoEConfig(seed=1, max_seq_len=64))
    registry = default_extension_registry()
    compat = registry.compatibility_for_architecture(
        "moe_router_gate",
        checkpoint_hash=model.checkpoint_hash,
        architecture=model.architecture_signature(),
    )
    assert compat.available is True
    assert compat.required_architecture == "sparse_moe_transformer"
    assert compat.assets == ()
    assert registry.asset_registry.assets() == ()
