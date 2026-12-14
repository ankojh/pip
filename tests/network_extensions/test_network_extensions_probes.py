"""Tuned-lens and SAE feature probe extension tests (M7·4)."""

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
from pip_workbenches.network_extensions import (
    NO_COMPATIBLE_SAE_STATE,
    NO_COMPATIBLE_TUNED_LENS_STATE,
    AssetCompatibilityError,
    AssetRegistry,
    ProbeTrainingCancelledError,
    ProbeTrainingError,
    SAEFeatureProbe,
    TunedLensProbe,
    build_reference_sae_asset,
    build_reference_tuned_lens_asset,
    build_sae_asset,
    build_tuned_lens_asset,
    train_tuned_lens_probe,
)
from pip_workbenches.session.preflight import (
    ResearchPreflightError,
    ResearchResourceEnvelope,
)

TOKENS = (1, 2, 3, 4, 5, 6)
TARGET = ord("A")
FOIL = ord("B")


def test_tuned_lens_requires_asset_and_never_substitutes_baseline_logit_lens(
    session,
) -> None:
    probe = TunedLensProbe(session, AssetRegistry())
    state = probe.availability(1)
    assert state is not None
    assert state.available is False
    assert state.visible_state == NO_COMPATIBLE_TUNED_LENS_STATE
    with pytest.raises(AssetCompatibilityError) as missing:
        probe.run(TOKENS, layer_index=1, target_token_id=TARGET, foil_token_id=FOIL)
    assert missing.value.reason_code == "asset_missing"
    assert not isinstance(probe, BaselineLogitLens)


def test_tuned_lens_asset_run_reports_asset_identity_and_named_axes(session) -> None:
    backend = session.backend
    asset = build_reference_tuned_lens_asset(backend, layer_index=1, seed=5)
    registry = AssetRegistry()
    registry.register(asset)
    probe = TunedLensProbe(session, registry)
    assert probe.availability(1) is None
    result = probe.run(
        TOKENS,
        layer_index=1,
        target_token_id=TARGET,
        foil_token_id=FOIL,
        top_k=3,
    )
    assert result.lens_kind == "tuned_lens"
    assert result.baseline_logit_lens_substituted is False
    assert result.asset_id == asset.asset_id
    assert result.asset_hash == asset.asset_hash
    assert result.checkpoint_hash == session.identity.checkpoint_hash
    assert result.layer_index == 1
    assert result.base_weights_preserved is True
    assert len(result.top_tokens) == 3
    assert result.entropy_nats >= 0.0
    assert result.residual_capture.axes == ("batch", "seq", "d_model")
    assert result.translated_capture.axes == ("batch", "seq", "d_model")
    assert result.logits_capture.axes == ("batch", "seq", "vocab")
    assert result.residual_capture.handle.handle_id
    assert result.target_probability is not None
    assert result.foil_probability is not None
    assert result.target_minus_foil_logit_margin is not None
    descriptor = result.descriptor()
    assert descriptor["lens_kind"] == "tuned_lens"
    assert descriptor["baseline_logit_lens_substituted"] is False


def test_tuned_lens_asset_mismatch_and_tampering_fail_typed(session) -> None:
    backend = session.backend
    wrong_checkpoint = build_tuned_lens_asset(
        asset_id="wrong-checkpoint",
        checkpoint_hash="a" * 64,
        layer_index=1,
        d_model=backend.config.d_model,
        weight=np.eye(backend.config.d_model),
        bias=np.zeros(backend.config.d_model),
    )
    registry = AssetRegistry()
    registry.register(wrong_checkpoint)
    probe = TunedLensProbe(session, registry)
    with pytest.raises(AssetCompatibilityError) as mismatch:
        probe.run(TOKENS, layer_index=1)
    assert mismatch.value.reason_code == "checkpoint_hash_mismatch"

    wrong_layer = build_reference_tuned_lens_asset(backend, layer_index=0, seed=1)
    registry2 = AssetRegistry()
    registry2.register(wrong_layer)
    probe2 = TunedLensProbe(session, registry2)
    with pytest.raises(AssetCompatibilityError) as layer_mismatch:
        probe2.run(TOKENS, layer_index=1)
    assert layer_mismatch.value.reason_code == "layer_index_mismatch"

    tampered = build_reference_tuned_lens_asset(backend, layer_index=1, seed=5)
    tampered.weight[0, 0] = float(tampered.weight[0, 0]) + 1.0
    registry3 = AssetRegistry()
    with pytest.raises(AssetCompatibilityError) as tampered_error:
        registry3.register(tampered)
    assert tampered_error.value.reason_code == "asset_sha256_mismatch"


def test_train_tuned_lens_probe_is_capped_deterministic_and_isolated(
    session, session_manager
) -> None:
    backend = session.backend
    weights_before = backend.base_weights_sha256
    report = train_tuned_lens_probe(
        session,
        layer_index=0,
        steps=12,
        learning_rate=0.05,
        max_steps=20,
    )
    assert report.steps_completed == 12
    assert report.base_weights_preserved is True
    assert report.base_weights_sha256 == weights_before
    assert session.backend.base_weights_sha256 == weights_before
    assert np.isfinite(report.initial_loss)
    assert np.isfinite(report.final_loss)
    assert report.final_loss <= report.initial_loss
    assert report.asset.checkpoint_hash == session.identity.checkpoint_hash
    assert report.asset.layer_index == 0
    assert report.asset.asset_hash
    assert "sandbox" in report.asset.license
    report.asset.verify_integrity()

    second = train_tuned_lens_probe(
        session,
        layer_index=0,
        steps=12,
        learning_rate=0.05,
        max_steps=20,
    )
    assert second.asset.asset_hash == report.asset.asset_hash
    assert second.final_loss == pytest.approx(report.final_loss)

    with pytest.raises(ProbeTrainingError) as cap:
        train_tuned_lens_probe(session, layer_index=0, steps=25, max_steps=20)
    assert cap.value.reason_code == "step_cap_exceeded"
    with pytest.raises(ProbeTrainingError) as absolute_cap:
        train_tuned_lens_probe(session, layer_index=0, steps=1, max_steps=9999)
    assert absolute_cap.value.reason_code == "step_cap_invalid"
    with pytest.raises(ProbeTrainingError) as bad_layer:
        train_tuned_lens_probe(session, layer_index=99, steps=1)
    assert bad_layer.value.reason_code == "invalid_layer_index"

    tight_envelope = ResearchResourceEnvelope(disk_quota_bytes=1)
    with pytest.raises(ResearchPreflightError):
        train_tuned_lens_probe(
            session,
            layer_index=0,
            steps=2,
            envelope=tight_envelope,
        )

    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(ProbeTrainingCancelledError):
        train_tuned_lens_probe(
            session,
            layer_index=0,
            steps=2,
            stop_event=cancelled,
        )
    assert session.backend.base_weights_sha256 == weights_before


def test_sae_probe_reports_exact_unavailable_state_without_asset(session) -> None:
    probe = SAEFeatureProbe(session, AssetRegistry())
    state = probe.availability(1)
    assert state is not None
    assert state.available is False
    assert state.visible_state == NO_COMPATIBLE_SAE_STATE
    assert state.visible_state == (
        "Unavailable for this checkpoint — no compatible SAE asset"
    )
    with pytest.raises(AssetCompatibilityError) as missing:
        probe.encode_features(TOKENS, layer_index=1)
    assert missing.value.reason_code == "asset_missing"
    with pytest.raises(AssetCompatibilityError) as missing_lookup:
        probe.require_asset(1)
    assert missing_lookup.value.reason_code == "asset_missing"


def test_sae_encode_sparsity_clamp_ablate_and_restore(session) -> None:
    backend = session.backend
    asset = build_reference_sae_asset(backend, layer_index=1, dictionary_size=12, seed=9)
    registry = AssetRegistry()
    registry.register(asset)
    probe = SAEFeatureProbe(session, registry)
    assert probe.availability(1) is None
    weights_before = backend.base_weights_sha256

    encoded = probe.encode_features(TOKENS, layer_index=1)
    assert encoded.features_axes == ("batch", "seq", "dictionary")
    assert encoded.residual_capture.axes == ("batch", "seq", "d_model")
    assert encoded.features_capture.axes == ("batch", "seq", "dictionary")
    assert encoded.dictionary_size == 12
    assert encoded.checkpoint_hash == session.identity.checkpoint_hash
    assert 0.0 <= encoded.sparsity_fraction <= 1.0
    features = np.asarray(
        probe.budget.read(encoded.features_capture, copy=True), dtype=np.float64
    )
    assert features.shape == (1, len(TOKENS), 12)
    assert np.all(features >= 0.0)

    sparsity = probe.inspect_sparsity(TOKENS, layer_index=1)
    assert sparsity.dictionary_size == 12
    assert sparsity.total_elements == features.size
    assert sparsity.nonzero_elements == int(np.count_nonzero(features > sparsity.epsilon))
    assert 0.0 <= sparsity.sparsity_fraction <= 1.0
    assert sparsity.dead_feature_count <= 12

    active = encoded.active_feature_indices
    chosen = active[0] if active else 0
    ablated = probe.intervene(
        TOKENS,
        layer_index=1,
        feature_indices=(chosen,),
        mode="ablate",
        position=len(TOKENS) - 1,
    )
    assert ablated.mode == "ablate"
    assert ablated.clamp_value is None
    assert ablated.feature_indices == (chosen,)
    assert ablated.restoration_passed is True
    assert ablated.base_weights_preserved is True
    assert ablated.baseline_capture.axes == ("batch", "seq", "vocab")
    assert ablated.intervened_capture.axes == ("batch", "seq", "vocab")
    assert ablated.restored_capture.axes == ("batch", "seq", "vocab")
    assert ablated.restoration_comparison.passed is True
    assert ablated.intervened_feature_values[0] == pytest.approx(0.0, abs=1e-8)
    assert ablated.changed is True

    clamped = probe.intervene(
        TOKENS,
        layer_index=1,
        feature_indices=(chosen,),
        mode="clamp",
        clamp_value=2.5,
        position=len(TOKENS) - 1,
    )
    assert clamped.mode == "clamp"
    assert clamped.clamp_value == pytest.approx(2.5)
    assert clamped.intervened_feature_values[0] == pytest.approx(2.5, abs=1e-5)
    assert clamped.restoration_passed is True
    assert clamped.restoration_comparison.passed is True
    assert clamped.base_weights_preserved is True
    assert clamped.descriptor()["baseline_capture"]["axes"] == ["batch", "seq", "vocab"]
    assert session.backend.base_weights_sha256 == weights_before

    with pytest.raises(ValueError):
        probe.intervene(TOKENS, layer_index=1, feature_indices=(chosen,), mode="clamp")
    with pytest.raises(ValueError):
        probe.intervene(TOKENS, layer_index=1, feature_indices=(999,))
    with pytest.raises(ValueError):
        probe.intervene(TOKENS, layer_index=1, feature_indices=())


def test_sae_asset_mismatch_tamper_and_wrong_layer_fail_typed(session) -> None:
    backend = session.backend
    sae = build_reference_sae_asset(backend, layer_index=1, dictionary_size=8)
    wrong_layer = build_reference_sae_asset(backend, layer_index=0, dictionary_size=8)
    registry = AssetRegistry()
    registry.register(wrong_layer)
    probe = SAEFeatureProbe(session, registry)
    with pytest.raises(AssetCompatibilityError) as layer_mismatch:
        probe.encode_features(TOKENS, layer_index=1)
    assert layer_mismatch.value.reason_code == "layer_index_mismatch"

    registry.register(sae)
    sae.encoder[0, 0] = float(sae.encoder[0, 0]) + 0.25
    with pytest.raises(AssetCompatibilityError) as tampered:
        probe.encode_features(TOKENS, layer_index=1)
    assert tampered.value.reason_code == "asset_sha256_mismatch"

    wrong_d_model = build_sae_asset(
        asset_id="sae-wrong-dmodel",
        checkpoint_hash=session.identity.checkpoint_hash,
        layer_index=1,
        d_model=backend.config.d_model + 8,
        dictionary_size=4,
        encoder=np.zeros((backend.config.d_model + 8, 4)),
        decoder=np.zeros((4, backend.config.d_model + 8)),
        encoder_bias=np.zeros(4),
    )
    registry2 = AssetRegistry()
    registry2.register(wrong_d_model)
    with pytest.raises(AssetCompatibilityError) as d_model_mismatch:
        SAEFeatureProbe(session, registry2).encode_features(TOKENS, layer_index=1)
    assert d_model_mismatch.value.reason_code == "d_model_mismatch"


def test_probe_budget_hard_cap_and_cooperative_cancellation(session) -> None:
    backend = session.backend
    registry = AssetRegistry()
    registry.register(build_reference_tuned_lens_asset(backend, layer_index=1))
    registry.register(build_reference_sae_asset(backend, layer_index=1, dictionary_size=8))
    tiny_budget = CaptureBudget(
        max_total_bytes=32,
        overflow_policy="reject",
        dtype=session.identity.dtype,
    )
    with pytest.raises(CaptureBudgetExceededError):
        TunedLensProbe(session, registry, budget=tiny_budget).run(TOKENS, layer_index=1)
    with pytest.raises(CaptureBudgetExceededError):
        SAEFeatureProbe(session, registry, budget=tiny_budget).encode_features(
            TOKENS, layer_index=1
        )

    stop = threading.Event()
    stop.set()
    cancelled_budget = CaptureBudget(
        dtype=session.identity.dtype,
        stop_event=stop,
    )
    with pytest.raises(CaptureCancelledError):
        TunedLensProbe(session, registry, budget=cancelled_budget).run(
            TOKENS, layer_index=1
        )
    with pytest.raises(CaptureCancelledError):
        SAEFeatureProbe(session, registry, budget=cancelled_budget).encode_features(
            TOKENS, layer_index=1
        )
