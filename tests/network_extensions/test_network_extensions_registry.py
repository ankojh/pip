"""Per-checkpoint compatibility and asset registry tests (M7·4)."""

from __future__ import annotations

import numpy as np
import pytest

from pip_workbenches.network_extensions import (
    DENSE_NOT_MOE_REASON,
    EXTENSION_KIND_ORDER,
    NO_COMPATIBLE_SAE_STATE,
    NO_COMPATIBLE_TUNED_LENS_STATE,
    AssetCompatibilityError,
    AssetKind,
    AssetRegistry,
    AssetRequirement,
    ExtensionKind,
    architecture_for_dense_backend,
    build_cross_model_comparison,
    build_reference_sae_asset,
    build_reference_tuned_lens_asset,
    build_sae_asset,
    build_tuned_lens_asset,
    default_extension_registry,
)
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)


def test_builtin_registry_covers_every_kind_with_required_metadata() -> None:
    registry = default_extension_registry()
    entries = registry.entries()
    assert {entry.kind for entry in entries} == set(EXTENSION_KIND_ORDER)
    assert len(entries) == len(EXTENSION_KIND_ORDER)
    for entry in entries:
        assert entry.required_architecture
        assert entry.version
        assert entry.license
        assert entry.provenance
        assert entry.demonstrated_operation
        assert isinstance(entry.required_assets, tuple)
        descriptor = entry.descriptor()
        assert descriptor["extension_id"] == entry.extension_id
        assert descriptor["kind"] == entry.kind.value
        assert descriptor["required_architecture"] == entry.required_architecture
        assert descriptor["demonstrated_operation"] == entry.demonstrated_operation
        assert "required_assets" in descriptor


def test_tuned_lens_asset_resolution_rejects_missing_mismatched_and_tampered() -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig())
    checkpoint_hash = backend.identity.checkpoint_hash
    asset = build_reference_tuned_lens_asset(backend, layer_index=1, seed=2)
    registry = AssetRegistry()
    registry.register(asset)
    resolved = registry.resolve(
        AssetKind.TUNED_LENS,
        checkpoint_hash=checkpoint_hash,
        layer_index=1,
        d_model=backend.config.d_model,
        asset_hash=asset.asset_hash,
    )
    assert resolved.asset_id == asset.asset_id

    with pytest.raises(AssetCompatibilityError) as missing:
        AssetRegistry().resolve(
            AssetKind.TUNED_LENS,
            checkpoint_hash=checkpoint_hash,
            layer_index=1,
            d_model=backend.config.d_model,
        )
    assert missing.value.reason_code == "asset_missing"

    with pytest.raises(AssetCompatibilityError) as wrong_checkpoint:
        registry.resolve(
            AssetKind.TUNED_LENS,
            checkpoint_hash="f" * 64,
            layer_index=1,
            d_model=backend.config.d_model,
        )
    assert wrong_checkpoint.value.reason_code == "checkpoint_hash_mismatch"

    with pytest.raises(AssetCompatibilityError) as wrong_layer:
        registry.resolve(
            AssetKind.TUNED_LENS,
            checkpoint_hash=checkpoint_hash,
            layer_index=0,
            d_model=backend.config.d_model,
        )
    assert wrong_layer.value.reason_code == "layer_index_mismatch"

    with pytest.raises(AssetCompatibilityError) as wrong_d_model:
        registry.resolve(
            AssetKind.TUNED_LENS,
            checkpoint_hash=checkpoint_hash,
            layer_index=1,
            d_model=backend.config.d_model + 8,
        )
    assert wrong_d_model.value.reason_code == "d_model_mismatch"

    with pytest.raises(AssetCompatibilityError) as wrong_hash:
        registry.resolve(
            AssetKind.TUNED_LENS,
            checkpoint_hash=checkpoint_hash,
            layer_index=1,
            d_model=backend.config.d_model,
            asset_hash="0" * 64,
        )
    assert wrong_hash.value.reason_code == "asset_hash_mismatch"

    tampered = build_reference_tuned_lens_asset(backend, layer_index=1, seed=2)
    tampered.weight[0, 0] = float(tampered.weight[0, 0]) + 0.5
    with pytest.raises(AssetCompatibilityError) as tampered_error:
        tampered.verify_integrity()
    assert tampered_error.value.reason_code == "asset_sha256_mismatch"
    with pytest.raises(AssetCompatibilityError) as register_tampered:
        AssetRegistry().register(tampered)
    assert register_tampered.value.reason_code == "asset_sha256_mismatch"
    registry_tamper = AssetRegistry()
    registry_tamper.register(asset)
    asset.weight[0, 0] = float(asset.weight[0, 0]) + 0.75
    with pytest.raises(AssetCompatibilityError) as resolve_tampered:
        registry_tamper.resolve(
            AssetKind.TUNED_LENS,
            checkpoint_hash=checkpoint_hash,
            layer_index=1,
            d_model=backend.config.d_model,
        )
    assert resolve_tampered.value.reason_code == "asset_sha256_mismatch"


def test_tampered_builder_hash_is_rejected_immediately() -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig())
    weight = np.eye(backend.config.d_model)
    bias = np.zeros(backend.config.d_model)
    with pytest.raises(AssetCompatibilityError) as error:
        build_tuned_lens_asset(
            asset_id="tampered",
            checkpoint_hash=backend.identity.checkpoint_hash,
            layer_index=0,
            d_model=backend.config.d_model,
            weight=weight,
            bias=bias,
            asset_hash="1" * 64,
        )
    assert error.value.reason_code == "asset_sha256_mismatch"

    with pytest.raises(AssetCompatibilityError) as sae_error:
        build_sae_asset(
            asset_id="tampered-sae",
            checkpoint_hash=backend.identity.checkpoint_hash,
            layer_index=0,
            d_model=backend.config.d_model,
            dictionary_size=4,
            encoder=np.zeros((backend.config.d_model, 4)),
            decoder=np.zeros((4, backend.config.d_model)),
            encoder_bias=np.zeros(4),
            asset_hash="2" * 64,
        )
    assert sae_error.value.reason_code == "asset_sha256_mismatch"


def test_sae_unavailable_state_is_exact_and_flips_after_compatible_asset() -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig())
    registry = default_extension_registry()
    architecture = architecture_for_dense_backend(backend)
    state = registry.sae_availability(
        identity=backend.identity,
        architecture=architecture,
        layer_index=1,
    )
    assert state is not None
    assert state.available is False
    assert state.visible_state == NO_COMPATIBLE_SAE_STATE
    assert state.visible_state == (
        "Unavailable for this checkpoint — no compatible SAE asset"
    )
    assert state.reason_code == "asset_missing"
    compat = registry.compatibility(
        "sae_feature_probe",
        identity=backend.identity,
        architecture=architecture,
        layer_index=1,
    )
    assert compat.available is False
    assert compat.visible_state == NO_COMPATIBLE_SAE_STATE
    assert compat.unavailable_state is not None
    assert compat.unavailable_state.reason_code == "asset_missing"

    asset = build_reference_sae_asset(backend, layer_index=1, dictionary_size=8)
    registry.register_asset(asset)
    entry = registry.register_asset_entry(
        extension_id="sae_reference_asset",
        kind=ExtensionKind.SAE_FEATURE_PROBE,
        asset=asset,
        title="Reference SAE asset",
        demonstrated_operation="SAE feature encoding on the deterministic reference layer",
    )
    assert entry.required_assets[0].checkpoint_hash == backend.identity.checkpoint_hash
    assert entry.required_assets[0].layer_index == 1
    assert entry.required_assets[0].d_model == backend.config.d_model
    assert entry.required_assets[0].asset_hash == asset.asset_hash

    assert registry.sae_availability(
        identity=backend.identity,
        architecture=architecture,
        layer_index=1,
    ) is None
    compat2 = registry.compatibility(
        "sae_feature_probe",
        identity=backend.identity,
        architecture=architecture,
        layer_index=1,
    )
    assert compat2.available is True
    assert asset.asset_id in compat2.assets
    asset_entry_compat = registry.compatibility(
        "sae_reference_asset",
        identity=backend.identity,
        architecture=architecture,
        layer_index=1,
    )
    assert asset_entry_compat.available is True
    assert asset_entry_compat.assets == (asset.asset_id,)

    # A mismatched d_model asset requirement fails closed with typed reason.
    wrong_asset = build_sae_asset(
        asset_id="wrong-d-model",
        checkpoint_hash=backend.identity.checkpoint_hash,
        layer_index=1,
        d_model=backend.config.d_model + 8,
        dictionary_size=4,
        encoder=np.zeros((backend.config.d_model + 8, 4)),
        decoder=np.zeros((4, backend.config.d_model + 8)),
        encoder_bias=np.zeros(4),
    )
    bad_registry = AssetRegistry()
    bad_registry.register(wrong_asset)
    with pytest.raises(AssetCompatibilityError) as mismatch:
        bad_registry.resolve(
            AssetKind.SAE_DICTIONARY,
            checkpoint_hash=backend.identity.checkpoint_hash,
            layer_index=1,
            d_model=backend.config.d_model,
        )
    assert mismatch.value.reason_code == "d_model_mismatch"


def test_tuned_lens_availability_uses_exact_visible_state() -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig())
    registry = default_extension_registry()
    architecture = architecture_for_dense_backend(backend)
    state = registry.tuned_lens_availability(
        identity=backend.identity,
        architecture=architecture,
        layer_index=1,
    )
    assert state is not None
    assert state.visible_state == NO_COMPATIBLE_TUNED_LENS_STATE


def test_dense_checkpoint_cannot_claim_moe_support_in_registry() -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig())
    registry = default_extension_registry()
    architecture = architecture_for_dense_backend(backend)
    compat = registry.compatibility(
        "moe_router_gate",
        identity=backend.identity,
        architecture=architecture,
    )
    assert compat.available is False
    assert compat.architecture_compatible is False
    assert compat.unavailable_state is not None
    assert compat.unavailable_state.reason_code == DENSE_NOT_MOE_REASON
    assert DENSE_NOT_MOE_REASON in compat.reason
    assert DENSE_NOT_MOE_REASON in compat.visible_state
    assert "dense" in compat.reason.lower()


def test_cross_model_comparison_names_both_models_and_disclaims_equivalence() -> None:
    model_a = ReferenceTransformer(ReferenceTransformerConfig(seed=0))
    model_b = ReferenceTransformer(ReferenceTransformerConfig(seed=1))
    comparison = build_cross_model_comparison(
        research_identity=model_a.identity,
        comparison_model=model_b.identity,
        extension_kind=ExtensionKind.SAE_FEATURE_PROBE,
    )
    assert comparison.research_model in comparison.statement
    assert comparison.comparison_model in comparison.statement
    assert model_a.identity.checkpoint_id in comparison.statement
    assert model_b.identity.checkpoint_id in comparison.statement
    assert "does not reveal" in comparison.statement
    assert "does not establish equivalence of hidden internals" in comparison.statement
    assert comparison.equivalence_of_hidden_internals_disclaimed is True
    assert comparison.cross_model_claim_allowed is False
    assert comparison.disclosure.cross_model_claim_allowed is False
    assert comparison.disclosure.reveals_hidden_internals is False
    assert comparison.disclosure.research_model == comparison.research_model
    assert comparison.disclosure.everyday_model == comparison.comparison_model
    descriptor = comparison.descriptor()
    assert descriptor["extension_kind"] == "sae_feature_probe"

    named_string = build_cross_model_comparison(
        research_identity=model_a.identity,
        comparison_model="everyday VLM vendor/closed-model@v1",
        extension_kind=ExtensionKind.MOE_ROUTER_GATE,
    )
    assert "everyday VLM vendor/closed-model@v1" in named_string.statement
    assert model_a.identity.checkpoint_id in named_string.statement
    assert "does not establish equivalence of hidden internals" in named_string.statement


def test_asset_requirement_validation_rejects_bad_hashes() -> None:
    with pytest.raises(ValueError):
        AssetRequirement(
            asset_kind=AssetKind.SAE_DICTIONARY,
            checkpoint_hash="not-a-sha",
            layer_index=0,
            d_model=32,
            asset_hash="0" * 64,
        )
