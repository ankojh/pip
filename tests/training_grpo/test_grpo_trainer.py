"""Real bounded GRPO updates, caps, cancellation, resume, immutable bases and plugin."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from grpo_support import (
    ConstantRewardVerifier,
    StopRequestingVerifier,
    TimeoutVerifier,
    default_budgets,
    make_task,
    make_world_verifier_and_dataset,
    task_prompt_text,
    tiny_config,
)

from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.session.artifacts import ArtifactKind
from pip_workbenches.session.preflight import default_research_envelope
from pip_workbenches.session.reference_backend import (
    ASSISTANT_TOKEN_ID,
    ChatMessage,
    ReferenceTransformer,
    encode_chat,
)
from pip_workbenches.training import (
    GRPODataset,
    TrainingControl,
    TrainingJobRunner,
    TrainingJobStatus,
    TrainingMethodKind,
    TrainingMethodRegistrationError,
    get_training_method,
    list_training_methods,
    register_sft_method,
    register_training_method,
    reset_shared_training_method_registry_for_tests,
)
from pip_workbenches.training.datasets import (
    CuratedRewardPromptRecord,
    DatasetCurator,
    DatasetProvenance,
    SplitFirewall,
    VerifiableRewardPrompt,
)
from pip_workbenches.training.errors import (
    HeldOutLeakageError,
    QuantizedBackwardUnsupportedError,
    TrainingBudgetExceededError,
    TrainingCancelledError,
    TrainingContractError,
    TrainingResumeError,
)
from pip_workbenches.training.methods.grpo.lesson import GRPO_LESSON_ADAPTER_ID
from pip_workbenches.training.methods.grpo.objective import (
    DegenerateGroupPolicy,
    KLEstimator,
    RolloutStatus,
)
from pip_workbenches.training.methods.grpo.trainer import (
    GRPO_LOSS_DEFINITION,
    GRPO_MASK_AXES,
    GRPO_SEQUENCE_AXES,
    GRPO_TOKEN_AXIS,
    GRPO_VARIANT_ID,
    GRPOMethodRequest,
    GRPOTrainer,
    GRPOTrainerConfig,
    GRPOTrainingMethod,
    GRPOTrainingMode,
    build_grpo_training_method,
    register_grpo_method,
)
from pip_workbenches.training.methods.grpo.verifier_bridge import (
    SYNTHETIC_WORLD_VERIFIER_ID,
    VerifierRegistry,
)
from pip_workbenches.weights import WeightCheckpointManager


def _grpo_config(**overrides: object) -> GRPOTrainerConfig:
    fields: dict[str, object] = {
        "learning_rate": 0.5,
        "optimizer": "adamw",
        "mode": GRPOTrainingMode.LORA,
        "group_size": 6,
        "max_new_tokens": 1,
        "temperature": 3.0,
        "top_p": 1.0,
        "allowed_token_ids": (ord("A"), ord("B")),
        "seed": 0,
        "lora_rank": 2,
        "lora_alpha": 4.0,
        "max_rollout_tokens_per_job": 512,
    }
    fields.update(overrides)
    return GRPOTrainerConfig(**fields)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def grpo_world_bundle() -> tuple[Any, Any, Any, Any]:
    task = make_task()
    bridge, registry, dataset = make_world_verifier_and_dataset(
        tasks=[task], dataset_id="grpo-train"
    )
    return task, bridge, registry, dataset


@pytest.fixture()
def grpo_base(
    grpo_manager: WeightCheckpointManager,
) -> tuple[ReferenceTransformer, Any]:
    backend = ReferenceTransformer(tiny_config())
    base = grpo_manager.register_base(backend)
    return backend, base


def _file_digest_map(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            result[path.relative_to(root).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return result


def test_real_tiny_model_grpo_lora_update_base_reference_and_telemetry(
    grpo_manager: WeightCheckpointManager,
    grpo_base: tuple[ReferenceTransformer, Any],
    grpo_world_bundle: tuple[Any, Any, Any, Any],
) -> None:
    base_backend, base = grpo_base
    task, _bridge, registry, dataset = grpo_world_bundle
    base_files_before = _file_digest_map(base.root)
    prompt_text = task_prompt_text(task)
    ids = (
        *encode_chat((ChatMessage(role="user", content=prompt_text),)).token_ids,
        ASSISTANT_TOKEN_ID,
    )
    logits_before = base_backend.forward(ids).raw_logits[0, -1, :]
    trainer = GRPOTrainer(
        manager=grpo_manager,
        base_artifact=base,
        verifiers=registry,
        config=_grpo_config(learning_rate=0.5),
    )
    outcome = trainer.fit(
        dataset,
        job_id="grpo-lora-real",
        total_steps=2,
        budgets=default_budgets(),
    )
    summary = outcome.summary
    assert summary.status is TrainingJobStatus.COMPLETED
    assert summary.method_id == "grpo"
    assert summary.variant_id == GRPO_VARIANT_ID
    assert summary.loss_definition == GRPO_LOSS_DEFINITION
    assert summary.sequence_axes == GRPO_SEQUENCE_AXES == ("group", "seq")
    assert summary.mask_axes == GRPO_MASK_AXES == ("group", "sequence")
    assert summary.token_axis == GRPO_TOKEN_AXIS == "vocab"
    assert summary.base_weights_unchanged is True
    assert summary.reference_weights_unchanged is True
    assert summary.base_weights_sha256 == base.weights_sha256
    assert summary.reference_weights_sha256 == base.weights_sha256
    assert summary.kl_coef == 0.0
    assert summary.kl_applied is False
    assert summary.kl_estimator is KLEstimator.SCHULMAN_K3_NATS
    assert summary.kl_estimator_absent_reason is not None
    assert "kl_coef=0" in summary.kl_estimator_absent_reason
    assert summary.degenerate_group_policy is DegenerateGroupPolicy.SKIP_UPDATE
    assert summary.total_groups == 2
    assert summary.total_rollouts == 12
    assert summary.completed_rollouts == 12
    assert summary.failed_rollouts == 0
    assert summary.timeout_rollouts == 0
    assert summary.empty_rollouts == 0
    assert summary.total_rollout_tokens == 12
    assert summary.total_active_tokens == 12
    assert len(summary.telemetry) == 2
    assert all(
        np.isfinite(point.loss)
        and np.isfinite(point.grad_norm)
        and np.isfinite(point.kl_divergence)
        for point in summary.telemetry
    )
    assert outcome.artifact is not None
    assert outcome.artifact.manifest.artifact_kind is ArtifactKind.LORA_ADAPTER
    assert outcome.artifact.weights_sha256 != base.weights_sha256
    assert summary.final_weights_sha256 == outcome.artifact.weights_sha256
    assert summary.artifact_contract_sha256 is not None
    assert outcome.artifact_contract is not None
    assert outcome.artifact_contract.metadata["training_method"] == "grpo"
    assert outcome.artifact_contract.metadata["variant_id"] == GRPO_VARIANT_ID
    outcome.artifact.verify_on_disk()
    assert _file_digest_map(base.root) == base_files_before
    assert grpo_manager.verify_base(base.weights_sha256).passed is True
    assert len(outcome.groups) == 2
    for group_record in outcome.groups:
        assert group_record.group.total_attempted == 6
        assert group_record.group.advantage_result.statistics_rollout_count == 6
        assert group_record.group.advantage_result.degenerate is False
        assert group_record.grad_norm > 0.0
        assert group_record.update_skipped is False
        assert len(group_record.group.batch.samples) == 6
        assert group_record.group.contract.sequence_axis == "group,sequence"
        assert group_record.group.contract.token_axis == "vocab"
    updated_backend = outcome.artifact.load_backend()
    logits_after = updated_backend.forward(ids).raw_logits[0, -1, :]
    assert not np.allclose(logits_before[ord("A")], logits_after[ord("A")], atol=1e-6)
    assert base_backend.base_weights_sha256 == base.weights_sha256


def test_real_tiny_model_grpo_full_clone_update(
    grpo_manager: WeightCheckpointManager,
    grpo_base: tuple[ReferenceTransformer, Any],
    grpo_world_bundle: tuple[Any, Any, Any, Any],
) -> None:
    _base_backend, base = grpo_base
    _task, _bridge, registry, dataset = grpo_world_bundle
    trainer = GRPOTrainer(
        manager=grpo_manager,
        base_artifact=base,
        verifiers=registry,
        config=_grpo_config(
            learning_rate=0.5,
            mode=GRPOTrainingMode.FULL_CLONE,
            group_size=6,
        ),
    )
    outcome = trainer.fit(
        dataset,
        job_id="grpo-full-clone-real",
        total_steps=1,
        budgets=default_budgets(),
    )
    assert outcome.summary.status is TrainingJobStatus.COMPLETED
    assert outcome.summary.mode is GRPOTrainingMode.FULL_CLONE
    assert outcome.summary.base_weights_unchanged is True
    assert outcome.summary.reference_weights_unchanged is True
    assert outcome.artifact is not None
    assert outcome.artifact.manifest.artifact_kind is ArtifactKind.WEIGHTS
    assert outcome.artifact.weights_sha256 != base.weights_sha256
    assert outcome.summary.final_weights_sha256 == outcome.artifact.weights_sha256
    assert "lm_head.weight" in outcome.summary.trainable_parameter_names
    assert outcome.summary.trainable_parameter_count > 0
    assert grpo_manager.verify_base(base.weights_sha256).passed is True
    assert len(outcome.groups[0].group.details) == 6


def test_degenerate_zero_variance_and_all_failed_groups_skip_update_safely(
    grpo_manager: WeightCheckpointManager,
    grpo_base: tuple[ReferenceTransformer, Any],
) -> None:
    _base_backend, base = grpo_base
    task = make_task()
    record = CuratedRewardPromptRecord(
        record_id="const-p0",
        prompt=task_prompt_text(task),
        verifier_id="test.constant_reward.v1",
        verifier_config={},
        source_kind="synthetic_trajectory",
        task_id=task.task_id,
        template_family=task.template_id,
        provenance_lineage=SplitFirewall.lineage_hash_for_task(task),
        approved=True,
    )
    dataset = DatasetCurator(SplitFirewall()).curate_grpo(
        [record], dataset_id="grpo-constant", version=1
    )
    registry = VerifierRegistry([ConstantRewardVerifier(1.0)])
    trainer = GRPOTrainer(
        manager=grpo_manager,
        base_artifact=base,
        verifiers=registry,
        config=_grpo_config(learning_rate=0.5, group_size=4),
    )
    outcome = trainer.fit(
        dataset,
        job_id="grpo-degenerate-zero-var",
        total_steps=1,
        budgets=default_budgets(),
    )
    assert outcome.summary.status is TrainingJobStatus.COMPLETED
    assert outcome.summary.degenerate_groups == 1
    assert outcome.summary.skipped_updates == 1
    assert outcome.summary.total_rollouts == 4
    assert outcome.summary.completed_rollouts == 4
    record_step = outcome.groups[0]
    assert record_step.update_skipped is True
    assert record_step.skipped_reason == "zero_variance_group"
    assert record_step.grad_norm == 0.0
    assert record_step.loss == 0.0
    assert record_step.kl_divergence_nats == 0.0
    assert record_step.group.advantage_result.degenerate is True
    assert record_step.group.advantage_result.advantages == (0.0, 0.0, 0.0, 0.0)
    assert all(
        np.isfinite(value)
        for point in outcome.telemetry
        for value in (point.loss, point.grad_norm, point.kl_divergence)
    )
    # Zero-variance skip leaves weights identical to base.
    assert outcome.artifact is not None
    assert outcome.artifact.weights_sha256 == base.weights_sha256

    timeout_record = record.model_copy(
        update={"record_id": "timeout-p0", "verifier_id": "test.timeout.v1"}
    )
    timeout_dataset = DatasetCurator(SplitFirewall()).curate_grpo(
        [timeout_record], dataset_id="grpo-timeout", version=1
    )
    timeout_trainer = GRPOTrainer(
        manager=grpo_manager,
        base_artifact=base,
        verifiers=VerifierRegistry([TimeoutVerifier()]),
        config=_grpo_config(learning_rate=0.5, group_size=3),
    )
    timeout_outcome = timeout_trainer.fit(
        timeout_dataset,
        job_id="grpo-degenerate-timeout",
        total_steps=1,
        budgets=default_budgets(),
    )
    assert timeout_outcome.summary.status is TrainingJobStatus.COMPLETED
    assert timeout_outcome.summary.timeout_rollouts == 3
    assert timeout_outcome.summary.total_rollouts == 3
    assert timeout_outcome.summary.skipped_updates == 1
    skipped = timeout_outcome.groups[0]
    assert skipped.update_skipped is True
    assert skipped.skipped_reason == "all_rollouts_failed_timed_out_or_empty"
    assert skipped.group.details[0].status is RolloutStatus.TIMEOUT
    assert timeout_outcome.artifact is not None
    assert timeout_outcome.artifact.weights_sha256 == base.weights_sha256


def test_kl_coef_positive_uses_frozen_reference_and_honest_telemetry(
    grpo_manager: WeightCheckpointManager,
    grpo_base: tuple[ReferenceTransformer, Any],
    grpo_world_bundle: tuple[Any, Any, Any, Any],
) -> None:
    _base_backend, base = grpo_base
    _task, _bridge, registry, dataset = grpo_world_bundle
    trainer = GRPOTrainer(
        manager=grpo_manager,
        base_artifact=base,
        verifiers=registry,
        config=_grpo_config(
            learning_rate=0.5,
            kl_coef=0.1,
            kl_estimator=KLEstimator.SCHULMAN_K3_NATS,
        ),
    )
    outcome = trainer.fit(
        dataset,
        job_id="grpo-kl-positive",
        total_steps=2,
        budgets=default_budgets(),
    )
    assert outcome.summary.kl_applied is True
    assert outcome.summary.kl_estimator_absent_reason is None
    assert outcome.summary.reference_weights_unchanged is True
    assert outcome.summary.reference_weights_sha256 == base.weights_sha256
    assert all(
        point.kl_divergence >= 0.0 and np.isfinite(point.kl_divergence)
        for point in outcome.telemetry
    )
    assert outcome.artifact is not None
    assert outcome.artifact.weights_sha256 != base.weights_sha256


def test_hard_token_step_wall_memory_and_disk_caps_stop_without_artifacts(
    grpo_manager: WeightCheckpointManager,
    grpo_base: tuple[ReferenceTransformer, Any],
    grpo_world_bundle: tuple[Any, Any, Any, Any],
    grpo_weights_root: Path,
) -> None:
    _base_backend, base = grpo_base
    _task, _bridge, registry, dataset = grpo_world_bundle
    token_trainer = GRPOTrainer(
        manager=grpo_manager,
        base_artifact=base,
        verifiers=registry,
        config=_grpo_config(
            learning_rate=0.5,
            group_size=4,
            max_rollout_tokens_per_job=3,
        ),
    )
    token_outcome = token_trainer.fit(
        dataset,
        job_id="grpo-token-cap",
        total_steps=1,
        budgets=default_budgets(),
    )
    assert token_outcome.summary.status is TrainingJobStatus.BUDGET_EXHAUSTED
    assert token_outcome.summary.budget_stage == "max_rollout_tokens_per_job"
    assert token_outcome.summary.steps_completed == 0
    assert token_outcome.artifact is None
    assert token_outcome.summary.final_weights_sha256 == base.weights_sha256
    assert token_outcome.summary.total_rollout_tokens == 3
    assert grpo_manager.list_clones() == ()
    assert grpo_manager.verify_base(base.weights_sha256).passed is True

    step_trainer = GRPOTrainer(
        manager=grpo_manager,
        base_artifact=base,
        verifiers=registry,
        config=_grpo_config(learning_rate=0.5),
    )
    step_outcome = step_trainer.fit(
        dataset,
        job_id="grpo-step-cap",
        total_steps=3,
        budgets=default_budgets(max_steps=1),
    )
    assert step_outcome.summary.status is TrainingJobStatus.BUDGET_EXHAUSTED
    assert step_outcome.summary.budget_stage == "max_steps"
    assert step_outcome.summary.artifact_id is None
    assert step_outcome.artifact is None
    assert step_outcome.summary.final_weights_sha256 == base.weights_sha256
    assert grpo_manager.list_clones() == ()

    # Wall-clock cap via an explicit fake clock runner.
    clock_values = {"now": 0.0}

    def fake_clock() -> float:
        clock_values["now"] += 1.0
        return clock_values["now"]

    wall_runner = TrainingJobRunner(
        grpo_weights_root / "wall-training",
        envelope=default_research_envelope(),
        wall_clock=fake_clock,
    )
    wall_trainer = GRPOTrainer(
        manager=grpo_manager,
        base_artifact=base,
        verifiers=registry,
        config=_grpo_config(learning_rate=0.5),
        runner=wall_runner,
    )
    wall_outcome = wall_trainer.fit(
        dataset,
        job_id="grpo-wall-cap",
        total_steps=2,
        budgets=default_budgets(max_wall_seconds=0.5),
    )
    assert wall_outcome.summary.status is TrainingJobStatus.BUDGET_EXHAUSTED
    assert wall_outcome.summary.budget_stage == "max_wall_seconds"
    assert wall_outcome.artifact is None
    assert grpo_manager.list_clones() == ()

    with pytest.raises(TrainingBudgetExceededError) as memory_error:
        step_trainer.fit(
            dataset,
            job_id="grpo-memory-cap",
            total_steps=1,
            budgets=default_budgets(max_peak_memory_bytes=1),
        )
    assert memory_error.value.stage == "max_peak_memory_bytes"
    with pytest.raises(TrainingBudgetExceededError) as disk_error:
        step_trainer.fit(
            dataset,
            job_id="grpo-disk-cap",
            total_steps=1,
            budgets=default_budgets(max_disk_bytes=1),
        )
    assert disk_error.value.stage == "max_disk_bytes"
    assert grpo_manager.list_clones() == ()
    assert grpo_manager.verify_base(base.weights_sha256).passed is True


def test_cancellation_during_sampling_and_before_start_publishes_no_partial_artifacts(
    grpo_manager: WeightCheckpointManager,
    grpo_base: tuple[ReferenceTransformer, Any],
    grpo_world_bundle: tuple[Any, Any, Any, Any],
) -> None:
    _base_backend, base = grpo_base
    _task, bridge, _registry, dataset = grpo_world_bundle
    control = TrainingControl()
    wrapper_registry = VerifierRegistry([StopRequestingVerifier(control, bridge)])
    trainer = GRPOTrainer(
        manager=grpo_manager,
        base_artifact=base,
        verifiers=wrapper_registry,
        config=_grpo_config(learning_rate=0.5, group_size=4),
    )
    outcome = trainer.fit(
        dataset,
        job_id="grpo-cancel-sampling",
        total_steps=2,
        budgets=default_budgets(),
        control=control,
        checkpoint_every_steps=1,
    )
    assert control.stop_requested is True
    assert outcome.summary.status is TrainingJobStatus.STOPPED
    assert outcome.artifact is None
    assert outcome.summary.artifact_id is None
    assert outcome.summary.final_weights_sha256 == base.weights_sha256
    assert outcome.summary.total_rollout_tokens == 0
    assert outcome.summary.total_rollouts == 0
    assert grpo_manager.list_clones() == ()
    assert grpo_manager.verify_base(base.weights_sha256).passed is True
    assert outcome.job_outcome.checkpoint is not None
    assert outcome.job_outcome.checkpoint.step == 0
    assert outcome.summary.steps_completed == 0
    # No staging directories were left behind by cancellation.
    checkpoints_root = grpo_manager.root / "training" / "checkpoints"
    assert not list(checkpoints_root.rglob(".staging-*"))
    clones_root = grpo_manager.root / "training" / "clones"
    assert not clones_root.exists() or not list(clones_root.rglob("*"))

    pre_stop = TrainingControl()
    pre_stop.request_stop()
    pre_trainer = GRPOTrainer(
        manager=grpo_manager,
        base_artifact=base,
        verifiers=VerifierRegistry([bridge]),
        config=_grpo_config(learning_rate=0.5, group_size=4),
    )
    pre_outcome = pre_trainer.fit(
        dataset,
        job_id="grpo-pre-stopped",
        total_steps=1,
        budgets=default_budgets(),
        control=pre_stop,
    )
    assert pre_outcome.summary.status is TrainingJobStatus.STOPPED
    assert pre_outcome.artifact is None
    assert grpo_manager.list_clones() == ()


def test_checkpoint_resume_matches_uninterrupted_run(
    grpo_weights_root: Path,
    grpo_world_bundle: tuple[Any, Any, Any, Any],
) -> None:
    _task, _bridge, registry, dataset = grpo_world_bundle
    manager_a = WeightCheckpointManager(
        grpo_weights_root / "resume-a", envelope=default_research_envelope()
    )
    manager_b = WeightCheckpointManager(
        grpo_weights_root / "resume-b", envelope=default_research_envelope()
    )
    base_a = manager_a.register_base(ReferenceTransformer(tiny_config()))
    base_b = manager_b.register_base(ReferenceTransformer(tiny_config()))
    assert base_a.weights_sha256 == base_b.weights_sha256
    config = _grpo_config(learning_rate=0.5)
    trainer_a = GRPOTrainer(
        manager=manager_a, base_artifact=base_a, verifiers=registry, config=config
    )
    partial = trainer_a.fit(
        dataset,
        job_id="grpo-resume-job",
        total_steps=2,
        budgets=default_budgets(max_steps=1),
    )
    assert partial.summary.status is TrainingJobStatus.BUDGET_EXHAUSTED
    assert partial.artifact is None
    assert partial.job_outcome.checkpoint is not None
    checkpoint_root = partial.job_outcome.checkpoint.root
    checkpoint = partial.job_outcome.checkpoint.checkpoint
    assert checkpoint.step == 1
    assert checkpoint.sampler_cursor["cursor"] == 1 or checkpoint.sampler_cursor["epoch"] == 1
    resumed = trainer_a.fit(
        dataset,
        job_id="grpo-resume-job",
        total_steps=2,
        budgets=default_budgets(),
        resume_from=checkpoint_root,
    )
    assert resumed.summary.status is TrainingJobStatus.COMPLETED
    assert resumed.summary.steps_completed == 2
    assert resumed.summary.total_groups == 2
    assert resumed.summary.total_rollouts == 12
    assert resumed.artifact is not None

    trainer_b = GRPOTrainer(
        manager=manager_b, base_artifact=base_b, verifiers=registry, config=config
    )
    uninterrupted = trainer_b.fit(
        dataset,
        job_id="grpo-resume-job",
        total_steps=2,
        budgets=default_budgets(),
    )
    assert uninterrupted.artifact is not None
    assert resumed.artifact.weights_sha256 == uninterrupted.artifact.weights_sha256
    # Resume rejects mismatched config/dataset/base context honestly.
    other_config = _grpo_config(learning_rate=0.1)
    trainer_other = GRPOTrainer(
        manager=manager_a,
        base_artifact=base_a,
        verifiers=registry,
        config=other_config,
    )
    with pytest.raises(TrainingResumeError):
        trainer_other.fit(
            dataset,
            job_id="grpo-resume-job",
            total_steps=2,
            budgets=default_budgets(),
            resume_from=checkpoint_root,
        )


def test_qlora_gate_firewall_and_live_handle_rejection(
    grpo_manager: WeightCheckpointManager,
    grpo_base: tuple[ReferenceTransformer, Any],
    grpo_world_bundle: tuple[Any, Any, Any, Any],
) -> None:
    _base_backend, base = grpo_base
    _task, _bridge, registry, _dataset = grpo_world_bundle
    with pytest.raises(QuantizedBackwardUnsupportedError, match="QLoRA"):
        GRPOTrainer(
            manager=grpo_manager,
            base_artifact=base,
            verifiers=registry,
            config=_grpo_config(mode=GRPOTrainingMode.QLORA),
        )
    frozen = SplitManager().generate(
        SplitName.FROZEN_RELEASE, "tmpl-multi-a", 0, allow_frozen=True
    )
    frozen_record = CuratedRewardPromptRecord(
        record_id="frozen-prompt",
        prompt="Open a frozen release target",
        verifier_id=SYNTHETIC_WORLD_VERIFIER_ID,
        verifier_config={},
        source_kind="synthetic_trajectory",
        task_id=frozen.task_id,
        template_family=frozen.template_id,
        provenance_lineage=SplitFirewall.lineage_hash_for_task(frozen),
        approved=True,
    )
    with pytest.raises(HeldOutLeakageError):
        DatasetCurator(SplitFirewall()).curate_grpo(
            [frozen_record], dataset_id="grpo-frozen", version=1
        )
    # A manually forged GRPODataset carrying frozen provenance is also rejected.
    forged = GRPODataset(
        dataset_id="grpo-forged",
        version=1,
        created_at_ms=0,
        prompts=(
            VerifiableRewardPrompt(
                prompt_id="forged-p0",
                prompt="forged prompt",
                verifier_id=SYNTHETIC_WORLD_VERIFIER_ID,
                verifier_config={},
                provenance=DatasetProvenance(
                    source_kind="m0_2_validation_split",
                    source_id=frozen.task_id,
                    task_id=frozen.task_id,
                    template_family=frozen.template_id,
                    provenance_lineage=SplitFirewall.lineage_hash_for_task(frozen),
                ),
            ),
        ),
        firewall_manifest_id=SplitFirewall().frozen_split_manifest_id,
    )
    trainer = GRPOTrainer(
        manager=grpo_manager,
        base_artifact=base,
        verifiers=registry,
        config=_grpo_config(),
    )
    with pytest.raises(HeldOutLeakageError):
        trainer.fit(forged, job_id="grpo-forged", total_steps=1, budgets=default_budgets())
    assert grpo_manager.list_clones() == ()
    # Live desktop handle material in verifier config fails closed before any job.
    allowed_handle_task = make_task()
    handle_record = CuratedRewardPromptRecord(
        record_id="handle-p0",
        prompt=task_prompt_text(allowed_handle_task),
        verifier_id=SYNTHETIC_WORLD_VERIFIER_ID,
        verifier_config={"desktop_handle": "live-1"},
        source_kind="synthetic_trajectory",
        task_id=allowed_handle_task.task_id,
        template_family=allowed_handle_task.template_id,
        provenance_lineage=SplitFirewall.lineage_hash_for_task(allowed_handle_task),
        approved=True,
    )
    handle_dataset = DatasetCurator(SplitFirewall()).curate_grpo(
        [handle_record], dataset_id="grpo-handle", version=1
    )
    with pytest.raises(TrainingContractError, match="forbidden live"):
        trainer.fit(
            handle_dataset, job_id="grpo-handle", total_steps=1, budgets=default_budgets()
        )
    assert grpo_manager.list_clones() == ()


def test_grpo_method_registers_and_runs_through_public_plugin_seam(
    grpo_manager: WeightCheckpointManager,
    grpo_base: tuple[ReferenceTransformer, Any],
    grpo_world_bundle: tuple[Any, Any, Any, Any],
) -> None:
    _base_backend, base = grpo_base
    _task, _bridge, registry, dataset = grpo_world_bundle
    reset_shared_training_method_registry_for_tests()
    try:
        register_sft_method()
        assert "grpo" not in {
            spec.method_id for spec in list_training_methods()
        }
        plugin = register_grpo_method()
        assert isinstance(plugin, GRPOTrainingMethod)
        assert register_grpo_method() is plugin
        assert get_training_method("grpo") is plugin
        spec = plugin.spec
        assert spec.method_id == "grpo"
        assert spec.kind is TrainingMethodKind.GRPO
        assert spec.implementation_owner == "M8·3"
        assert spec.implemented is True
        assert spec.contract_only is False
        assert spec.supports_lora is True
        assert spec.supports_full_weight is True
        assert spec.requires_reference_model is True
        assert spec.requires_reward_verifier is True
        assert [item.method_id for item in list_training_methods(kind="grpo")] == [
            "grpo"
        ]
        with pytest.raises(TrainingMethodRegistrationError, match="already registered"):
            register_training_method(build_grpo_training_method())
        assert GRPO_LESSON_ADAPTER_ID.startswith("training.")
        trainer = GRPOTrainer(
            manager=grpo_manager,
            base_artifact=base,
            verifiers=registry,
            config=_grpo_config(learning_rate=0.5),
        )
        outcome = plugin.run(
            GRPOMethodRequest(
                trainer=trainer,
                dataset=dataset,
                budgets=default_budgets(),
                job_id="grpo-plugin-job",
                total_steps=1,
            )
        )
        assert outcome.summary.status is TrainingJobStatus.COMPLETED
        assert outcome.artifact is not None
        with pytest.raises(TrainingContractError, match="GRPOMethodRequest"):
            plugin.run(object())
    finally:
        reset_shared_training_method_registry_for_tests()
        register_sft_method()


class _CheckpointCancellingRunner(TrainingJobRunner):
    """Test-only runner that raises cooperative cancellation while checkpointing."""

    def save_checkpoint(self, **kwargs: Any) -> Any:
        del kwargs
        raise TrainingCancelledError(
            "simulated cooperative cancellation during checkpointing"
        )


def test_cancellation_during_checkpointing_publishes_no_partial_artifact(
    grpo_manager: WeightCheckpointManager,
    grpo_base: tuple[ReferenceTransformer, Any],
    grpo_world_bundle: tuple[Any, Any, Any, Any],
    grpo_weights_root: Path,
) -> None:
    _base_backend, base = grpo_base
    _task, _bridge, registry, dataset = grpo_world_bundle
    runner = _CheckpointCancellingRunner(
        grpo_weights_root / "cancel-checkpoint-training",
        envelope=default_research_envelope(),
    )
    trainer = GRPOTrainer(
        manager=grpo_manager,
        base_artifact=base,
        verifiers=registry,
        config=_grpo_config(learning_rate=0.5, group_size=4),
        runner=runner,
    )
    control = TrainingControl()
    control.request_stop()
    outcome = trainer.fit(
        dataset,
        job_id="grpo-cancel-checkpoint",
        total_steps=1,
        budgets=default_budgets(),
        control=control,
        checkpoint_every_steps=1,
    )
    assert outcome.summary.status is TrainingJobStatus.STOPPED
    assert outcome.artifact is None
    assert outcome.job_outcome.checkpoint is None
    assert outcome.summary.final_weights_sha256 == base.weights_sha256
    assert grpo_manager.list_clones() == ()
    assert grpo_manager.verify_base(base.weights_sha256).passed is True
    assert not list((grpo_manager.root / "training").rglob(".staging-*"))
