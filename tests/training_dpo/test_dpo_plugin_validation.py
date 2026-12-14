"""Public M8·1 plugin seam and request/contract validation for DPO (M8·2)."""

from __future__ import annotations

from typing import Any

import pytest
from dpo_support import (
    default_budgets,
    make_base,
    make_curator,
    make_preference_dataset,
    tiny_config,
)

from pip_workbenches.training import (
    TrainingContractError,
    TrainingMethodKind,
    TrainingMethodRegistrationError,
    get_training_method,
    list_training_methods,
    register_sft_method,
    reset_shared_training_method_registry_for_tests,
)
from pip_workbenches.training.methods.dpo import (
    DPO_LOSS_DEFINITION,
    DPO_METHOD_ID,
    DPOConfig,
    DPOMethodRequest,
    DPOMode,
    DPOTrainer,
    DPOTrainingMethod,
    build_dpo_training_method,
    register_dpo_method,
)


def test_dpo_plugin_spec_registers_cleanly_through_m8_1_public_api() -> None:
    reset_shared_training_method_registry_for_tests()
    try:
        register_sft_method()
        assert "dpo" not in {
            spec.method_id for spec in list_training_methods()
        }
        plugin = register_dpo_method()
        assert isinstance(plugin, DPOTrainingMethod)
        assert register_dpo_method() is plugin
        spec = plugin.spec
        assert spec.method_id == DPO_METHOD_ID == "dpo"
        assert spec.kind is TrainingMethodKind.DPO
        assert spec.version == "1.0"
        assert spec.implementation_owner == "M8·2"
        assert spec.implemented is True
        assert spec.contract_only is False
        assert spec.supports_lora is True
        assert spec.supports_full_weight is True
        assert spec.requires_reference_model is True
        assert spec.requires_reward_verifier is False
        assert spec.limits
        assert any("beta" in limit and "KL" in limit for limit in spec.limits)
        assert any("reference" in limit.lower() for limit in spec.limits)
        assert any("auto-promot" in limit.lower() for limit in spec.limits)
        assert [item.method_id for item in list_training_methods(kind="dpo")] == ["dpo"]
        assert get_training_method("dpo") is plugin
        with pytest.raises(TrainingMethodRegistrationError, match="already registered"):
            from pip_workbenches.training import register_training_method

            register_training_method(build_dpo_training_method())
    finally:
        reset_shared_training_method_registry_for_tests()
        register_sft_method()


def test_dpo_plugin_run_dispatches_request_and_rejects_wrong_request(
    dpo_manager: Any,
) -> None:
    _, base = make_base(dpo_manager, config=tiny_config(max_seq_len=128))
    dataset = make_preference_dataset(make_curator(), dataset_id="dpo-plugin-ds")
    trainer = DPOTrainer(
        manager=dpo_manager,
        base_artifact=base,
        config=DPOConfig(
            beta=0.5,
            learning_rate=0.1,
            mode=DPOMode.LORA,
            lora_rank=2,
            lora_alpha=4.0,
            lora_target_modules=("attn.w_q", "mlp.fc1"),
            b_init_scale=0.0,
        ),
    )
    plugin = build_dpo_training_method()
    with pytest.raises(TrainingContractError, match="DPOMethodRequest"):
        plugin.run(None)
    with pytest.raises(TrainingContractError, match="DPOMethodRequest"):
        plugin.run({"dataset": dataset})
    request = DPOMethodRequest(
        trainer=trainer,
        dataset=dataset,
        budgets=default_budgets(),
        job_id="dpo-plugin-job",
        total_steps=1,
    )
    outcome = plugin.run(request)
    assert outcome.summary.status.value == "completed"
    assert outcome.summary.method_id == "dpo"
    assert outcome.summary.loss_definition == DPO_LOSS_DEFINITION
    assert outcome.artifact is not None
    assert outcome.artifact.manifest.operation_parameters["method"] == "dpo"
    assert outcome.artifact_contract is not None
    assert outcome.artifact_contract.metadata["training_method"] == "dpo"
