"""Isolated activation surgery, plugin registry and non-claim tests (M7·1)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from pip_workbenches.llm_internals import (
    ActivationPatchPlugin,
    ActivationSurgeon,
    HeadAblationPlugin,
    InternalsInterventionPlugin,
    InternalsPluginContext,
    InternalsPluginSpec,
    InterventionError,
    InterventionNotRegisteredError,
    InterventionPlan,
    InterventionRegistrationError,
    InterventionUnavailableError,
    NeuronAblationPlugin,
    PluginAvailability,
    SteeringVectorPlugin,
    default_internals_registry,
    reset_shared_internals_registry_for_tests,
    shared_internals_registry,
    unsupported_feature_notices,
)
from pip_workbenches.session.reference_backend import (
    ActivationEdit,
    ChatMessage,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    encode_chat,
)
from pip_workbenches.session.session import ModelSession, ModelSessionManager


def _tokens(content: str = "Name the next letter: A or B?") -> tuple[int, ...]:
    return encode_chat((ChatMessage(role="user", content=content),)).token_ids


def _logits(surgeon: ActivationSurgeon, snapshot) -> np.ndarray:
    return np.asarray(
        surgeon.budget.read(snapshot.logits_capture), dtype=np.float64
    )


def test_registry_exposes_builtin_plugins_and_clean_extension_seam() -> None:
    registry = default_internals_registry()
    specs = registry.list_specs()
    assert [spec.plugin_id for spec in specs] == [
        "activation_patch",
        "head_ablation",
        "neuron_ablation",
        "steering_vector",
    ]
    assert all(
        isinstance(plugin, InternalsInterventionPlugin)
        for plugin in registry.list_plugins()
    )
    assert isinstance(ActivationPatchPlugin(), InternalsInterventionPlugin)
    assert isinstance(HeadAblationPlugin(), InternalsInterventionPlugin)
    assert isinstance(NeuronAblationPlugin(), InternalsInterventionPlugin)
    assert isinstance(SteeringVectorPlugin(), InternalsInterventionPlugin)
    with pytest.raises(InterventionRegistrationError, match="already registered"):
        registry.register(HeadAblationPlugin())
    with pytest.raises(InterventionNotRegisteredError):
        registry.get("missing-plugin")
    with pytest.raises(InterventionRegistrationError, match="InternalsPluginSpec"):
        registry.register(object())  # type: ignore[arg-type]

    custom = _NoOpSitePlugin()
    assert registry.register(custom) is custom
    assert registry.get(custom.spec.plugin_id) is custom
    registry.unregister(custom.spec.plugin_id)
    with pytest.raises(InterventionNotRegisteredError):
        registry.get(custom.spec.plugin_id)

    prior_plugins = tuple(shared_internals_registry().list_plugins())
    try:
        reset_shared_internals_registry_for_tests()
        shared = shared_internals_registry()
        assert len(shared.list_specs()) == 4
        assert shared is shared_internals_registry()
    finally:
        restored = shared_internals_registry()
        for plugin in prior_plugins:
            if plugin.spec.plugin_id not in restored:
                restored.register(plugin)


class _NoOpSitePlugin:
    """Invented M7·4-style extension demonstrating the public plugin seam."""

    _SPEC = InternalsPluginSpec(
        plugin_id="test_noop_site_hook",
        kind="extension_fixture",
        version="1.0",
        description="Custom no-op hook used to prove M7·4 can extend the registry.",
        implemented_by_ticket="M7·4-test-fixture",
    )

    @property
    def spec(self) -> InternalsPluginSpec:
        return self._SPEC

    def availability(self, context: InternalsPluginContext) -> PluginAvailability:
        _ = context
        return PluginAvailability(
            plugin_id=self._SPEC.plugin_id,
            available=True,
            reason="fixture available on any reference session",
        )

    def build(
        self,
        context: InternalsPluginContext,
        parameters: Mapping[str, Any] | None = None,
    ) -> InterventionPlan:
        params = dict(parameters or {})
        site = str(params.get("site", "blocks.0.resid_post"))
        return InterventionPlan(
            intervention_id="test-noop-site",
            plugin_id=self._SPEC.plugin_id,
            description="Identity no-op site edit from extension fixture",
            edits=(ActivationEdit.noop(site),),
            metadata={"custom_extension": True},
        )


def test_custom_plugin_builds_and_applies_with_noop_identity(
    session: ModelSession,
) -> None:
    registry = default_internals_registry()
    registry.register(_NoOpSitePlugin())
    surgeon = ActivationSurgeon(session, registry=registry)
    tokens = _tokens()
    plan = surgeon.build("test_noop_site_hook", tokens, {})
    assert plan.plugin_id == "test_noop_site_hook"
    result = surgeon.apply(tokens, plan)
    assert result.changed is False
    assert result.baseline_minus_intervened_max_abs_delta == 0.0
    assert result.restoration_passed is True
    assert result.base_weights_preserved is True
    assert result.metadata["custom_extension"] is True
    assert result.session_generation_before == result.session_generation_after


def test_plugin_availability_honestly_reports_unsupported_capabilities() -> None:
    manager = ModelSessionManager(
        backend=ReferenceTransformer(
            ReferenceTransformerConfig(disabled_capabilities=("activation_edit",))
        )
    )
    try:
        session = manager.open_session(session_id="surgery-disabled")
        surgeon = ActivationSurgeon(session)
        availability = surgeon.plugin_availability("steering_vector")
        assert availability.available is False
        assert "activation_edit" in availability.missing_capabilities
        assert "activation_edit" in availability.reason
        with pytest.raises(InterventionUnavailableError):
            surgeon.run_steering(
                _tokens(),
                site="blocks.0.resid_post",
                direction=np.linspace(-1.0, 1.0, session.backend.config.d_model),
            )
    finally:
        manager.close()


def test_activation_patching_transfers_clean_activation_and_restores(
    session: ModelSession,
) -> None:
    surgeon = ActivationSurgeon(session)
    corrupted = _tokens("Pick one letter, A or B.")
    clean = _tokens("Name the next letter: A or B?")
    position = len(corrupted) - 1
    weights_before = session.backend.base_weights_sha256
    site = "blocks.0.resid_post"
    result = surgeon.run_activation_patch(
        corrupted,
        clean,
        site=site,
        positions=(position,),
    )
    assert result.plugin_id == "activation_patch"
    assert result.changed is True
    assert result.restoration_passed is True
    assert result.base_weights_preserved is True
    assert result.base_weights_sha256 == weights_before
    assert result.metadata["parameter_changes"] == 0
    assert result.metadata["site"] == site
    assert result.metadata["positions"] == [position]
    assert result.edits[0]["op"] == "replace"
    assert result.edits[0]["site"] == site
    assert result.edits[0]["positions"] == [position]
    assert "M7·4" in " ".join(result.notes)
    intervened_logits = _logits(surgeon, result.intervened)
    expected = session.backend.forward(
        corrupted,
        edits=(
            ActivationEdit.replace(
                site,
                session.backend.forward(clean, taps=(site,)).taps[site][
                    0, position : position + 1, :
                ],
                positions=(position,),
            ),
        ),
    ).raw_logits
    assert np.allclose(intervened_logits, expected, atol=1e-9, rtol=0.0)
    restored_logits = _logits(surgeon, result.restored)
    baseline_logits = _logits(surgeon, result.baseline)
    assert np.allclose(restored_logits, baseline_logits, atol=1e-12, rtol=0.0)
    descriptor = result.descriptor()
    assert "ndarray" not in json.dumps(descriptor, sort_keys=True)
    assert descriptor["restoration_passed"] is True

    with pytest.raises(InterventionError, match="outside sequence length"):
        surgeon.run_activation_patch(
            corrupted,
            clean,
            site=site,
            positions=(len(corrupted),),
        )
    with pytest.raises(InterventionError, match="read-only"):
        surgeon.run_activation_patch(
            corrupted,
            clean,
            site="blocks.0.attn_pattern",
            positions=(position,),
        )


def test_head_ablation_zero_and_mean_restore_and_mark_immutability(
    session: ModelSession,
) -> None:
    surgeon = ActivationSurgeon(session)
    tokens = _tokens()
    position = len(tokens) - 1
    layer = 0
    zero = surgeon.run_head_ablation(
        tokens, layer=layer, heads=(3,), mode="zero", positions=(position,)
    )
    assert zero.changed is True
    assert zero.restoration_passed is True
    assert zero.base_weights_preserved is True
    assert zero.metadata["heads"] == [3]
    assert zero.metadata["mode"] == "zero"
    assert zero.edits[0]["op"] == "add"

    mean = surgeon.run_head_ablation(
        tokens, layer=layer, heads=(3,), mode="mean", positions=(position,)
    )
    assert mean.changed is True
    assert mean.restoration_passed is True
    assert mean.metadata["mode"] == "mean"
    assert not np.allclose(
        _logits(surgeon, zero.intervened), _logits(surgeon, mean.intervened)
    )

    # Zeroing all heads at one layer/position equals zeroing that attn_out slice.
    all_heads = surgeon.run_head_ablation(
        tokens,
        layer=layer,
        heads=tuple(range(session.backend.config.n_heads)),
        mode="zero",
        positions=(position,),
    )
    expected = session.backend.forward(
        tokens,
        edits=(ActivationEdit.zero(f"blocks.{layer}.attn_out", positions=(position,)),),
    ).raw_logits
    assert np.allclose(
        _logits(surgeon, all_heads.intervened), expected, atol=1e-9, rtol=0.0
    )
    assert all_heads.restoration_passed is True

    with pytest.raises(InterventionError, match="outside"):
        surgeon.run_head_ablation(
            tokens, layer=layer, heads=(session.backend.config.n_heads,), positions=(position,)
        )


def test_neuron_ablation_zero_and_mean_restore_and_mark_immutability(
    session: ModelSession,
) -> None:
    surgeon = ActivationSurgeon(session)
    tokens = _tokens()
    position = len(tokens) - 1
    layer = 1
    zero = surgeon.run_neuron_ablation(
        tokens, layer=layer, neurons=(38,), mode="zero", positions=(position,)
    )
    assert zero.changed is True
    assert zero.restoration_passed is True
    assert zero.base_weights_preserved is True
    assert zero.metadata["neurons"] == [38]
    mean = surgeon.run_neuron_ablation(
        tokens, layer=layer, neurons=(38,), mode="mean", positions=(position,)
    )
    assert mean.changed is True
    assert mean.restoration_passed is True
    assert not np.allclose(
        _logits(surgeon, zero.intervened), _logits(surgeon, mean.intervened)
    )

    all_neurons = surgeon.run_neuron_ablation(
        tokens,
        layer=layer,
        neurons=tuple(range(session.backend.config.d_mlp)),
        mode="zero",
        positions=(position,),
    )
    expected = session.backend.forward(
        tokens,
        edits=(ActivationEdit.zero(f"blocks.{layer}.mlp_out", positions=(position,)),),
    ).raw_logits
    assert np.allclose(
        _logits(surgeon, all_neurons.intervened), expected, atol=1e-9, rtol=0.0
    )
    assert all_neurons.restoration_passed is True

    with pytest.raises(InterventionError, match="neuron index outside"):
        surgeon.run_neuron_ablation(
            tokens, layer=layer, neurons=(session.backend.config.d_mlp,)
        )


def test_steering_vector_injection_normalize_scale_and_reset(
    session: ModelSession,
) -> None:
    surgeon = ActivationSurgeon(session)
    tokens = _tokens()
    position = len(tokens) - 1
    d_model = session.backend.config.d_model
    direction = np.linspace(-1.0, 1.0, d_model)
    result = surgeon.run_steering(
        tokens,
        site="blocks.0.resid_post",
        direction=direction,
        scale=0.25,
        normalize=True,
        positions=(position,),
    )
    assert result.plugin_id == "steering_vector"
    assert result.changed is True
    assert result.restoration_passed is True
    assert result.base_weights_preserved is True
    assert result.metadata["scale"] == 0.25
    assert result.metadata["normalize"] is True
    assert result.metadata["vector_norm"] == pytest.approx(0.25)
    assert result.edits[0]["op"] == "add"
    assert result.edits[0]["positions"] == [position]

    # Uniform direction sits in LayerNorm's mean-subtraction null space, so a
    # valid check uses non-uniform direction; zero direction is exact no-op.
    noop = surgeon.run_steering(
        tokens,
        site="blocks.0.resid_post",
        direction=np.zeros(d_model),
        scale=0.5,
        normalize=True,
        positions=(position,),
    )
    assert noop.changed is False
    assert noop.baseline_minus_intervened_max_abs_delta == 0.0
    assert noop.restoration_passed is True

    unnormalized = surgeon.run_steering(
        tokens,
        site="blocks.0.resid_post",
        direction=np.arange(1.0, d_model + 1.0),
        scale=0.1,
        normalize=False,
    )
    assert unnormalized.changed is True
    assert unnormalized.metadata["positions"] is None
    assert unnormalized.restoration_passed is True

    with pytest.raises(InterventionError, match="read-only"):
        surgeon.run_steering(
            tokens,
            site="blocks.0.attn_pattern",
            direction=direction,
            scale=1.0,
        )
    with pytest.raises(InterventionError, match="unknown activation site"):
        surgeon.run_steering(
            tokens,
            site="blocks.9.resid_post",
            direction=direction,
            scale=1.0,
        )
    with pytest.raises(InterventionError, match="requires 'direction'"):
        surgeon.registry.build(
            "steering_vector",
            surgeon.context,
            {"token_ids": tokens, "site": "blocks.0.resid_post", "scale": 1.0},
        )

    parity = surgeon.verify_reset_parity(tokens)
    assert parity.passed is True


def test_unsupported_feature_notices_explicitly_do_not_claim_peer_operations() -> None:
    notices = {notice.feature: notice for notice in unsupported_feature_notices()}
    assert {
        "moe_routing",
        "tuned_lens",
        "sae_feature_probes",
        "attention_mask_editing",
        "layer_skip_reorder_early_exit",
        "topology_edits",
        "decoder_kv_editing",
        "direct_weight_surgery_model_merging",
        "standalone_training",
    } <= set(notices)
    assert all(notice.implemented is False for notice in notices.values())
    assert notices["moe_routing"].owning_ticket == "M7·4"
    assert notices["tuned_lens"].owning_ticket == "M7·4"
    assert notices["sae_feature_probes"].owning_ticket == "M7·4"
    assert notices["decoder_kv_editing"].owning_ticket == "M7·3"
    assert notices["direct_weight_surgery_model_merging"].owning_ticket == "M7·2"
    assert notices["standalone_training"].owning_ticket == "M8·1"
