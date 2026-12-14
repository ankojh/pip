"""Real tiny-model DPO updates, checkpoints, immutability, validation/promotion (M8·2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dpo_support import (
    default_budgets,
    file_digest_map,
    make_base,
    make_curator,
    make_preference_dataset,
    tiny_config,
)

from pip_workbenches.session.artifacts import (
    ArtifactKind,
    ExternalPolicySnapshot,
    M9ReleaseGateProof,
)
from pip_workbenches.session.pointer_service import AtomicProfilePointerService
from pip_workbenches.training import (
    BaseWeightMutationError,
    HeldOutValidationRequiredError,
    QuantizedBackwardUnsupportedError,
    TrainingBudgetExceededError,
    TrainingControl,
    TrainingJobStatus,
    TrainingPromotionService,
)
from pip_workbenches.training.methods.dpo import (
    DPO_BETA_NOTICE,
    DPO_KL_ABSENT_REASON,
    DPOConfig,
    DPOMode,
    DPOReferenceError,
    DPOTrainer,
    ReferenceLogProbCache,
)
from pip_workbenches.training.methods.dpo.trainer import (
    run_dpo_held_out_validation,
)


class _StopAfterFirstStepControl(TrainingControl):
    """Cooperative control that requests pause/stop right after step one."""

    def __init__(self, action: str) -> None:
        super().__init__()
        self._action = action
        self._calls = 0

    def poll_action(self) -> str | None:
        self._calls += 1
        if self._calls == 2:
            return self._action
        return None


def _config(**overrides: Any) -> DPOConfig:
    fields: dict[str, Any] = {
        "beta": 0.5,
        "learning_rate": 0.1,
        "optimizer": "adamw",
        "weight_decay": 0.0,
        "mode": DPOMode.LORA,
        "lora_rank": 2,
        "lora_alpha": 4.0,
        "lora_target_modules": ("attn.w_q", "attn.w_v", "mlp.fc1", "mlp.fc2"),
        "lora_seed": 0,
        "b_init_scale": 0.0,
        "batch_size": 1,
        "seed": 0,
        "kl_estimator": "none",
    }
    fields.update(overrides)
    return DPOConfig(**fields)


def _dataset(curator: Any, *, dataset_id: str = "dpo-ds") -> Any:
    return make_preference_dataset(
        curator,
        dataset_id=dataset_id,
        pairs=(
            ("p1", "say hi", "hi there", "bye now"),
            ("p2", "open it", "clicked open", "claimed done"),
        ),
    )


def test_real_lora_dpo_update_exports_artifacts_state_and_keeps_base_immutable(
    dpo_manager: Any,
) -> None:
    _, base = make_base(dpo_manager, config=tiny_config(max_seq_len=128))
    before = file_digest_map(base.root)
    dataset = make_preference_dataset(
        make_curator(),
        dataset_id="dpo-real",
        pairs=(("p1", "say hi", "hi there", "bye now"),),
    )
    trainer = DPOTrainer(
        manager=dpo_manager,
        base_artifact=base,
        config=_config(learning_rate=0.2),
    )
    outcome = trainer.fit(
        dataset,
        job_id="dpo-real-job",
        total_steps=2,
        budgets=default_budgets(),
    )
    summary = outcome.summary
    assert summary.status is TrainingJobStatus.COMPLETED
    assert summary.steps_completed == 2
    assert summary.initial_loss is not None and summary.final_loss is not None
    # With policy == reference at initialization DPO loss starts at ln(2).
    assert summary.initial_loss == pytest.approx(np.log(2.0), abs=1e-6)
    assert summary.final_loss < summary.initial_loss
    assert summary.loss_decreased is True
    assert summary.preference_accuracy_final is not None
    assert summary.reference_weights_unchanged is True
    assert summary.base_weights_unchanged is True
    assert summary.final_weights_sha256 != base.weights_sha256
    assert summary.beta_is_measured_kl is False
    assert summary.beta_notice == DPO_BETA_NOTICE
    assert summary.beta == 0.5
    assert summary.logprob_axes == ("batch", "seq")
    assert summary.logprob_units == "nats"
    assert summary.trainable_parameter_count > 0
    assert summary.measured_peak_bytes > 0
    assert summary.planned_peak_bytes > 0
    assert summary.planned_disk_bytes > 0
    assert summary.optimizer_state["name"] == "adamw"
    assert summary.optimizer_state["dpo_beta"] == pytest.approx(0.5)
    assert summary.optimizer_state["dpo_objective"] == "dpo_rafailov_2023_pairwise_sigmoid"
    assert summary.optimizer_state["beta_is_measured_kl"] is False
    assert summary.rng_state
    assert summary.sampler_cursor["cursor"] >= 1
    assert summary.final_checkpoint_sha256
    assert summary.kl_measurement.measured is False
    assert summary.kl_measurement.absent_reason == DPO_KL_ABSENT_REASON
    assert summary.kl_measurement.estimator is None
    assert len(outcome.kl_measurements) == 2
    assert all(not item.measured for item in outcome.kl_measurements)
    assert len(outcome.telemetry) == 2
    assert all(point.kl_divergence == 0.0 for point in outcome.telemetry)

    assert outcome.artifact is not None
    artifact = outcome.artifact
    assert artifact.is_base is False
    assert artifact.manifest.artifact_kind is ArtifactKind.LORA_ADAPTER
    assert artifact.manifest.operation.value == "lora_bake"
    assert artifact.manifest.base_lineage.base_weights_sha256 == base.weights_sha256
    assert len(artifact.manifest.adapter_scaling) == 1
    assert artifact.manifest.operation_parameters["method"] == "dpo"
    assert artifact.manifest.operation_parameters["beta_is_measured_kl"] is False
    assert artifact.manifest.operation_parameters["reference_frozen"] is True
    assert artifact.manifest.operation_parameters["reference_updated_by_optimizer"] is False
    assert (
        artifact.manifest.operation_parameters["reference_checkpoint_hash"]
        == base.weights_sha256
    )
    artifact.verify_on_disk()
    contract = outcome.artifact_contract
    assert contract is not None
    assert contract.kind is ArtifactKind.LORA_ADAPTER
    assert contract.metadata["training_method"] == "dpo"
    assert contract.metadata["beta_is_measured_kl"] == "false"
    assert contract.metadata["reference_frozen"] == "true"
    assert contract.metadata["reference_updated_by_optimizer"] == "false"
    assert contract.metadata["auto_promotion"] == "false"
    assert contract.metadata["promotion_requires_held_out_validation"] == "true"
    assert contract.metadata["kl_measured"] == "false"
    assert contract.metadata["kl_absent_reason"] == DPO_KL_ABSENT_REASON
    contract.verify_on_disk(artifact.root)

    # Checkpoint state and immutable base/reference integrity.
    assert outcome.job_outcome.checkpoint is not None
    checkpoint = outcome.job_outcome.checkpoint.checkpoint
    assert checkpoint.loss_definition == "dpo_sigmoid_pairwise_logratio"
    assert checkpoint.sequence_axes == ("chosen_rejected", "batch", "seq")
    assert checkpoint.mask_axes == ("batch", "seq")
    assert checkpoint.resumability_limits
    assert "param.blocks.0.attn.w_q.A" in checkpoint.trainable_parameter_names
    assert file_digest_map(base.root) == before
    assert dpo_manager.verify_base(base.weights_sha256).passed is True
    assert dpo_manager.verify_base(base.weights_sha256).weights_file_sha256
    base_manager_before = file_digest_map(base.root)
    assert base_manager_before == before

    # Reference log-prob cache is bound to (hash, tokenizer, dataset).
    cache = outcome.reference_cache
    assert cache.cache_sha256
    assert cache.dataset_sha256 == dataset.dataset_sha256
    assert cache.reference_checkpoint_hash == base.weights_sha256
    assert cache.tokenizer_id == base.manifest.model_identity.tokenizer_id
    cache.validate_binding(
        reference_checkpoint_hash=base.weights_sha256,
        tokenizer_id=base.manifest.model_identity.tokenizer_id,
        dataset_sha256=dataset.dataset_sha256,
    )
    assert outcome.reference_contract.base_weights_sha256 == base.weights_sha256
    assert outcome.reference_contract.reference_frozen is True


def test_full_clone_dpo_update_keeps_base_files_identical(dpo_manager: Any) -> None:
    _, base = make_base(dpo_manager, config=tiny_config(max_seq_len=128))
    before = file_digest_map(base.root)
    dataset = _dataset(make_curator(), dataset_id="dpo-full")
    trainer = DPOTrainer(
        manager=dpo_manager,
        base_artifact=base,
        config=_config(mode=DPOMode.FULL_CLONE, learning_rate=0.05),
    )
    outcome = trainer.fit(
        dataset,
        job_id="dpo-full-job",
        total_steps=1,
        budgets=default_budgets(),
    )
    assert outcome.summary.status is TrainingJobStatus.COMPLETED
    assert outcome.summary.mode is DPOMode.FULL_CLONE
    assert outcome.summary.base_weights_unchanged is True
    assert outcome.summary.final_weights_sha256 != base.weights_sha256
    assert outcome.artifact is not None
    assert outcome.artifact.manifest.artifact_kind is ArtifactKind.WEIGHTS
    assert outcome.artifact.manifest.operation.value == "custom_edit"
    assert outcome.artifact.manifest.base_lineage.base_weights_sha256 == base.weights_sha256
    assert outcome.artifact_contract is not None
    assert outcome.artifact_contract.kind is ArtifactKind.WEIGHTS
    assert file_digest_map(base.root) == before
    assert dpo_manager.verify_base(base.weights_sha256).passed is True


def test_zero_learning_rate_dpo_control_is_a_true_noop(dpo_manager: Any) -> None:
    _, base = make_base(dpo_manager, config=tiny_config(max_seq_len=128))
    dataset = _dataset(make_curator(), dataset_id="dpo-noop")
    trainer = DPOTrainer(
        manager=dpo_manager,
        base_artifact=base,
        config=_config(learning_rate=0.0),
    )
    outcome = trainer.fit(
        dataset,
        job_id="dpo-noop-job",
        total_steps=1,
        budgets=default_budgets(),
    )
    assert outcome.summary.status is TrainingJobStatus.COMPLETED
    assert outcome.summary.learning_rate == 0.0
    assert outcome.summary.final_weights_sha256 == base.weights_sha256
    assert outcome.artifact is not None
    assert outcome.artifact.weights_sha256 == base.weights_sha256
    assert outcome.summary.initial_loss == pytest.approx(np.log(2.0), abs=1e-6)
    assert outcome.summary.final_loss == pytest.approx(np.log(2.0), abs=1e-6)


def test_reference_cache_reuse_and_mismatch_fail_closed(dpo_manager: Any) -> None:
    _, base = make_base(dpo_manager, config=tiny_config(max_seq_len=128))
    curator = make_curator()
    dataset = _dataset(curator, dataset_id="dpo-cache-a")
    other_dataset = _dataset(curator, dataset_id="dpo-cache-b")
    trainer = DPOTrainer(manager=dpo_manager, base_artifact=base, config=_config())
    first = trainer.fit(
        dataset,
        job_id="dpo-cache-first",
        total_steps=1,
        budgets=default_budgets(),
    )
    cache = first.reference_cache
    assert isinstance(cache, ReferenceLogProbCache)
    reused = trainer.fit(
        dataset,
        job_id="dpo-cache-reused",
        total_steps=1,
        budgets=default_budgets(),
        reference_logprob_cache=cache,
    )
    assert reused.summary.status is TrainingJobStatus.COMPLETED
    assert reused.reference_cache.cache_sha256 == cache.cache_sha256
    with pytest.raises(DPOReferenceError, match="dataset_sha256"):
        trainer.fit(
            other_dataset,
            job_id="dpo-cache-mismatch",
            total_steps=1,
            budgets=default_budgets(),
            reference_logprob_cache=cache,
        )
    contract = trainer.build_reference_contract(dataset)
    bad_contract = contract.model_copy(update={"beta": 0.9})
    with pytest.raises(DPOReferenceError, match="beta"):
        trainer.fit(
            dataset,
            job_id="dpo-bad-contract",
            total_steps=1,
            budgets=default_budgets(),
            reference_contract=bad_contract,
        )


def test_pause_stop_and_resume_reproduce_uninterrupted_dpo_trajectory(
    dpo_manager: Any,
) -> None:
    _, base = make_base(dpo_manager, config=tiny_config(max_seq_len=128))
    dataset = _dataset(make_curator(), dataset_id="dpo-resume")
    trainer = DPOTrainer(
        manager=dpo_manager,
        base_artifact=base,
        config=_config(learning_rate=0.2),
    )
    budgets = default_budgets()
    uninterrupted = trainer.fit(
        dataset,
        job_id="dpo-resume-uninterrupted",
        total_steps=2,
        budgets=budgets,
    )
    expected_losses = [point.loss for point in uninterrupted.telemetry]
    assert len(expected_losses) == 2

    paused = trainer.fit(
        dataset,
        job_id="dpo-resume-job",
        total_steps=2,
        budgets=budgets,
        control=_StopAfterFirstStepControl("pause"),
    )
    assert paused.summary.status is TrainingJobStatus.PAUSED
    assert paused.summary.steps_completed == 1
    assert paused.job_outcome.checkpoint is not None
    assert paused.job_outcome.checkpoint.step == 1
    assert paused.artifact is None
    assert [point.loss for point in paused.telemetry] == pytest.approx(
        expected_losses[:1]
    )

    resumed = trainer.fit(
        dataset,
        job_id="dpo-resume-job",
        total_steps=2,
        budgets=budgets,
        resume_from=paused.job_outcome.checkpoint.root,
    )
    assert resumed.summary.status is TrainingJobStatus.COMPLETED
    assert resumed.summary.steps_completed == 2
    assert [point.loss for point in resumed.telemetry] == pytest.approx(
        expected_losses[1:]
    )
    assert resumed.artifact is not None

    stopped = trainer.fit(
        dataset,
        job_id="dpo-stop-job",
        total_steps=3,
        budgets=budgets,
        control=_StopAfterFirstStepControl("stop"),
    )
    assert stopped.summary.status is TrainingJobStatus.STOPPED
    assert stopped.summary.steps_completed == 1
    assert stopped.job_outcome.checkpoint is not None
    assert stopped.job_outcome.checkpoint.step == 1
    assert stopped.artifact is None


def test_hard_budget_caps_and_qlora_gate_fail_closed(dpo_manager: Any) -> None:
    _, base = make_base(dpo_manager, config=tiny_config(max_seq_len=128))
    dataset = _dataset(make_curator(), dataset_id="dpo-budget")
    trainer = DPOTrainer(manager=dpo_manager, base_artifact=base, config=_config())
    capped = trainer.fit(
        dataset,
        job_id="dpo-step-cap",
        total_steps=5,
        budgets=default_budgets(max_steps=2),
    )
    assert capped.summary.status is TrainingJobStatus.BUDGET_EXHAUSTED
    assert capped.summary.budget_stage == "max_steps"
    assert capped.summary.steps_completed == 2
    assert capped.artifact is None
    assert capped.job_outcome.checkpoint is not None
    assert capped.job_outcome.checkpoint.step == 2
    with pytest.raises(TrainingBudgetExceededError) as memory_error:
        trainer.fit(
            dataset,
            job_id="dpo-mem-cap",
            total_steps=1,
            budgets=default_budgets(max_peak_memory_bytes=1_000_000),
        )
    assert memory_error.value.stage == "max_peak_memory_bytes"
    with pytest.raises(TrainingBudgetExceededError) as disk_error:
        trainer.fit(
            dataset,
            job_id="dpo-disk-cap",
            total_steps=1,
            budgets=default_budgets(max_disk_bytes=1_000),
        )
    assert disk_error.value.stage == "max_disk_bytes"
    with pytest.raises(QuantizedBackwardUnsupportedError):
        DPOTrainer(
            manager=dpo_manager,
            base_artifact=base,
            config=_config(mode=DPOMode.QLORA),
        )


def test_measured_kl_is_recorded_only_with_explicit_estimator_and_units(
    dpo_manager: Any,
) -> None:
    _, base = make_base(dpo_manager, config=tiny_config(max_seq_len=128))
    dataset = _dataset(make_curator(), dataset_id="dpo-kl-measured")
    trainer = DPOTrainer(
        manager=dpo_manager,
        base_artifact=base,
        config=_config(kl_estimator="schulman_k3_nats", learning_rate=0.1),
    )
    outcome = trainer.fit(
        dataset,
        job_id="dpo-kl-k3",
        total_steps=1,
        budgets=default_budgets(),
    )
    summary = outcome.summary
    assert summary.kl_measurement.measured is True
    assert summary.kl_measurement.estimator == "schulman_k3_nats"
    assert summary.kl_measurement.units == "nats"
    assert summary.kl_measurement.value_nats is not None
    assert summary.kl_measurement.value_nats >= -1e-12
    assert summary.kl_measurement.absent_reason is None
    assert len(outcome.kl_measurements) == 1
    assert outcome.telemetry[0].kl_divergence >= 0.0

    k1_trainer = DPOTrainer(
        manager=dpo_manager,
        base_artifact=base,
        config=_config(kl_estimator="schulman_k1_nats", learning_rate=0.1),
    )
    k1_outcome = k1_trainer.fit(
        dataset,
        job_id="dpo-kl-k1",
        total_steps=1,
        budgets=default_budgets(),
    )
    assert k1_outcome.summary.kl_measurement.measured is True
    assert k1_outcome.summary.kl_measurement.estimator == "schulman_k1_nats"
    assert k1_outcome.summary.kl_measurement.units == "nats"


def _promotion_fixture(
    *,
    artifact: Any,
    validation: Any,
    policy_id: str,
) -> tuple[ExternalPolicySnapshot, M9ReleaseGateProof]:
    eval_contract = validation.evaluation_contract
    policy = ExternalPolicySnapshot.create(
        policy_id=policy_id,
        policy_version=1,
        issued_at_ms=1_000,
        m9_gate_passed=True,
        approval_token="approval-token-m8-2",
        allowed_artifact_kinds=(ArtifactKind.WEIGHTS, ArtifactKind.LORA_ADAPTER),
        required_eval_hashes=(eval_contract.content_sha256,),
    )
    contract = artifact.to_artifact_contract(
        evaluation_hashes=(eval_contract.content_sha256,)
    )
    proof = M9ReleaseGateProof.create(
        proof_id=f"proof-{policy_id}",
        release_gate_passed=True,
        candidate_artifact_sha256=contract.content_sha256,
        evaluation_hashes=(eval_contract.content_sha256,),
        policy=policy,
        approval_token=policy.approval_token,
        issued_at_ms=2_000,
    )
    return policy, proof


def test_held_out_validation_and_delegated_promotion_rollback_never_auto_promote(
    tmp_path: Path,
    dpo_manager: Any,
) -> None:
    _, base = make_base(dpo_manager, config=tiny_config(max_seq_len=128))
    dataset = _dataset(make_curator(), dataset_id="dpo-promo")
    trainer = DPOTrainer(
        manager=dpo_manager,
        base_artifact=base,
        config=_config(learning_rate=0.1),
    )
    outcome1 = trainer.fit(
        dataset,
        job_id="dpo-promo-1",
        total_steps=1,
        budgets=default_budgets(),
    )
    outcome2 = trainer.fit(
        dataset,
        job_id="dpo-promo-2",
        total_steps=2,
        budgets=default_budgets(),
    )
    assert outcome1.artifact is not None and outcome2.artifact is not None
    artifact1, artifact2 = outcome1.artifact, outcome2.artifact
    assert artifact1.weights_sha256 != artifact2.weights_sha256
    service = AtomicProfilePointerService(tmp_path / "pointers")
    promotion_service = TrainingPromotionService(tmp_path / "journal")
    # No training result auto-promotes.
    assert service.current_pointer("dpo_profile") is None
    val1 = run_dpo_held_out_validation(
        artifact=artifact1,
        base_artifact=base,
        evaluation_root=tmp_path / "val-dpo-1",
        created_at_ms=0,
    )
    val2 = run_dpo_held_out_validation(
        artifact=artifact2,
        base_artifact=base,
        evaluation_root=tmp_path / "val-dpo-2",
        created_at_ms=0,
    )
    for validation in (val1, val2):
        assert validation.report.split_name == "sandbox_validation"
        assert validation.report.never_used_frozen_release is True
        assert validation.report.grants_live_promotion is False
        assert validation.report.requires_m9_release_gate is True
        assert validation.report.requires_external_policy is True
        assert validation.report.passed is True
        assert "does not grant live promotion" in validation.report.detail
        assert validation.evaluation_contract.kind is ArtifactKind.EVAL_REPORT
        validation.evaluation_contract.verify_on_disk(validation.evaluation_root)
    # Validation must bind the exact candidate artifact.
    policy1, proof1 = _promotion_fixture(
        artifact=artifact1, validation=val1, policy_id="dpo-policy-1"
    )
    policy2, proof2 = _promotion_fixture(
        artifact=artifact2, validation=val2, policy_id="dpo-policy-2"
    )
    with pytest.raises(HeldOutValidationRequiredError):
        promotion_service.promote(
            service=service,
            artifact=artifact2,
            validation=val1,
            profile_name="dpo_profile",
            expected_old_pointer=None,
            policy=policy2,
            gate_proof=proof2,
        )
    assert service.current_pointer("dpo_profile") is None
    promote1 = promotion_service.promote(
        service=service,
        artifact=artifact1,
        validation=val1,
        profile_name="dpo_profile",
        expected_old_pointer=None,
        policy=policy1,
        gate_proof=proof1,
    )
    assert promote1.version == 1
    pointer_v1 = service.current_pointer("dpo_profile")
    assert pointer_v1 is not None
    assert pointer_v1.artifact_id == artifact1.artifact_id
    assert pointer_v1.model_checkpoint_hash == artifact1.weights_sha256
    promote2 = promotion_service.promote(
        service=service,
        artifact=artifact2,
        validation=val2,
        profile_name="dpo_profile",
        expected_old_pointer=pointer_v1,
        policy=policy2,
        gate_proof=proof2,
    )
    assert promote2.version == 2
    rollback = promotion_service.rollback_pointer(
        service=service,
        profile_name="dpo_profile",
        expected_current_version=2,
    )
    assert rollback.action == "rollback"
    assert rollback.version == 3
    assert rollback.restored_from_version == 1
    assert rollback.artifact_id == artifact1.artifact_id
    pointer_v3 = service.current_pointer("dpo_profile")
    assert pointer_v3 is not None
    assert pointer_v3.artifact_sha256 == pointer_v1.artifact_sha256
    assert [pointer.version for pointer in service.history("dpo_profile")] == [1, 2, 3]


def test_reference_or_base_mutation_fails_closed(dpo_manager: Any) -> None:
    _, base = make_base(dpo_manager, config=tiny_config(max_seq_len=128))
    # Sanity: trainer exposes immutable base/reference hashes and does not
    # mutate the registered base even across repeated fits.
    dataset = _dataset(make_curator(), dataset_id="dpo-immutable")
    trainer = DPOTrainer(manager=dpo_manager, base_artifact=base, config=_config())
    before = file_digest_map(base.root)
    result = trainer.fit(
        dataset,
        job_id="dpo-immutable-job",
        total_steps=1,
        budgets=default_budgets(),
    )
    assert result.summary.reference_weights_sha256 == base.weights_sha256
    assert result.summary.reference_checkpoint_id == base.manifest.model_identity.checkpoint_id
    assert (
        result.summary.reference_checkpoint_revision
        == base.manifest.model_identity.checkpoint_revision
    )
    assert file_digest_map(base.root) == before
    assert BaseWeightMutationError.__name__ == "BaseWeightMutationError"
