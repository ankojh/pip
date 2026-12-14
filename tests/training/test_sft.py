"""Real SFT/LoRA masking, gradient update, immutability, validation and promotion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from training_support import (
    default_budgets,
    file_digest_map,
    make_base,
    make_curator,
    make_sft_dataset,
    tiny_config,
)

from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.session.artifacts import (
    ArtifactKind,
    ExternalPolicySnapshot,
    M9ReleaseGateProof,
)
from pip_workbenches.session.pointer_service import (
    AtomicProfilePointerService,
    ExternalPolicyError,
)
from pip_workbenches.session.reference_backend import (
    ASSISTANT_TOKEN_ID,
    END_TOKEN_ID,
    ChatMessage,
    ReferenceTransformer,
    encode_chat,
)
from pip_workbenches.training import (
    DatasetProvenance,
    DPOReferenceContract,
    GRPORolloutContract,
    HeldOutValidationRequiredError,
    QuantizedBackwardGate,
    QuantizedBackwardUnsupportedError,
    SFTConfig,
    SFTExample,
    SFTMode,
    SFTTrainer,
    SplitFirewall,
    TrainingMethodKind,
    TrainingMethodNotFoundError,
    TrainingMethodRegistrationError,
    TrainingMethodRegistry,
    TrainingMethodSpec,
    TrainingPromotionError,
    TrainingPromotionService,
    build_validation_sft_dataset,
    collate_sft_examples,
    compute_masked_cross_entropy_gradient,
    compute_masked_cross_entropy_loss,
    mask_sensitivity_probe,
    run_held_out_validation,
    tokenize_sft_example,
)
from pip_workbenches.weights import WeightCheckpointManager


def _example(
    *,
    example_id: str = "ex1",
    prompt: str = "say hi",
    response: str = "hi",
    template_family: str = "tmpl-form-b",
) -> SFTExample:
    return SFTExample(
        example_id=example_id,
        prompt=prompt,
        response=response,
        provenance=DatasetProvenance(
            source_kind="synthetic_trajectory",
            source_id=example_id,
            task_id=f"task-{example_id}",
            template_family=template_family,
            provenance_lineage=SplitFirewall.lineage_hash_for(
                f"task-{example_id}", template_family
            ),
            approved=True,
            redaction_applied=True,
        ),
    )


def _promotion_fixture(
    *,
    artifact: Any,
    validation: Any,
    policy_id: str,
    m9_gate_passed: bool = True,
    policy_version: int = 1,
) -> tuple[ExternalPolicySnapshot, M9ReleaseGateProof]:
    eval_contract = validation.evaluation_contract
    policy = ExternalPolicySnapshot.create(
        policy_id=policy_id,
        policy_version=policy_version,
        issued_at_ms=1_000,
        m9_gate_passed=m9_gate_passed,
        approval_token="approval-token-m8-1",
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


def test_masked_cross_entropy_hand_computable_and_padding_ignored() -> None:
    backend = ReferenceTransformer(tiny_config(max_seq_len=128))
    example = _example(prompt="say hi", response="hi")
    tokenized = tokenize_sft_example(example, max_seq_len=128)
    prompt_encoding = encode_chat((ChatMessage(role="user", content="say hi"),))
    expected_full = [
        *prompt_encoding.token_ids,
        ASSISTANT_TOKEN_ID,
        *b"hi",
        END_TOKEN_ID,
    ]
    assert tokenized.input_ids.tolist() == expected_full[:-1]
    assert tokenized.target_ids.tolist() == expected_full[1:]
    assert tokenized.prompt_token_count == len(prompt_encoding.token_ids)
    assert tokenized.supervised_token_count == len(b"hi") + 1
    assert int(np.sum(tokenized.loss_mask)) == len(b"hi") + 1
    assert not np.any(tokenized.loss_mask[: len(prompt_encoding.token_ids)])

    batch = collate_sft_examples((tokenized,))
    logits = np.asarray(backend.forward(batch.input_ids).raw_logits, dtype=np.float64)
    manual_total = 0.0
    manual_count = 0
    for position in range(logits.shape[1]):
        if not bool(batch.loss_mask[0, position]):
            continue
        row = logits[0, position]
        max_value = float(np.max(row))
        log_z = max_value + float(np.log(np.sum(np.exp(row - max_value))))
        manual_total += log_z - float(row[int(batch.target_ids[0, position])])
        manual_count += 1
    manual_loss = manual_total / manual_count
    assert compute_masked_cross_entropy_loss(backend, batch) == pytest.approx(
        manual_loss, abs=1e-12
    )
    gradient = compute_masked_cross_entropy_gradient(backend, batch)
    assert gradient.loss == pytest.approx(manual_loss, abs=1e-12)
    assert gradient.parameter_gradients["lm_head.weight"].shape == (
        backend.config.d_model,
        backend.config.vocab_size,
    )

    # Perturbing targets at masked prompt/padding positions changes nothing.
    perturbed = batch.target_ids.copy()
    perturbed[~batch.loss_mask] = 7
    assert mask_sensitivity_probe(
        backend, batch, perturbed_target_ids=perturbed
    ) == pytest.approx(0.0, abs=1e-15)

    # Right padding on a shorter second example is ignored by the weighted mask.
    shorter = _example(example_id="ex2", prompt="p", response="q")
    tokenized_shorter = tokenize_sft_example(shorter, max_seq_len=128)
    padded_batch = collate_sft_examples((tokenized, tokenized_shorter))
    assert padded_batch.input_ids.shape == (2, len(tokenized.input_ids))
    assert int(np.sum(padded_batch.loss_mask)) == (
        tokenized.supervised_token_count + tokenized_shorter.supervised_token_count
    )
    assert not np.any(
        padded_batch.loss_mask[1, tokenized_shorter.input_ids.shape[0] :]
    )
    individual = []
    for item in (tokenized, tokenized_shorter):
        single = collate_sft_examples((item,))
        individual.append(
            (
                compute_masked_cross_entropy_loss(backend, single),
                single.active_token_count,
            )
        )
    expected_mean = sum(loss * count for loss, count in individual) / sum(
        count for _, count in individual
    )
    assert compute_masked_cross_entropy_loss(
        backend, padded_batch
    ) == pytest.approx(expected_mean, abs=1e-11)
    probe = padded_batch.target_ids.copy()
    probe[~padded_batch.loss_mask] = 9
    assert mask_sensitivity_probe(
        backend, padded_batch, perturbed_target_ids=probe
    ) == pytest.approx(0.0, abs=1e-15)


def test_lora_training_decreases_loss_and_keeps_base_byte_identical(
    training_weights_root: Path,
) -> None:
    manager = WeightCheckpointManager(training_weights_root)
    _, base = make_base(manager, config=tiny_config(max_seq_len=128))
    base_dir = base.root
    before_digests = file_digest_map(base_dir)
    base_sha = base.weights_sha256
    curator = make_curator()
    dataset = make_sft_dataset(
        curator,
        dataset_id="lora-ds",
        examples=(("e1", "say hi", "hi"),),
    )
    trainer = SFTTrainer(
        manager=manager,
        base_artifact=base,
        config=SFTConfig(
            learning_rate=0.1,
            mode=SFTMode.LORA,
            lora_rank=2,
            lora_alpha=4.0,
            lora_target_modules=("attn.w_q", "mlp.fc1"),
            b_init_scale=0.01,
            seed=0,
            batch_size=1,
        ),
    )
    outcome = trainer.fit(
        dataset,
        job_id="lora-job",
        total_steps=3,
        budgets=default_budgets(),
    )
    summary = outcome.summary
    assert summary.status.value == "completed"
    assert summary.steps_completed == 3
    assert summary.initial_loss is not None and summary.final_loss is not None
    assert summary.final_loss < summary.initial_loss
    assert summary.loss_decreased is True
    assert summary.base_weights_unchanged is True
    assert summary.mode is SFTMode.LORA
    assert summary.artifact_kind is ArtifactKind.LORA_ADAPTER
    assert summary.optimizer == "adamw"
    assert any(name.endswith(".A") for name in summary.trainable_parameter_names)
    assert any(name.endswith(".B") for name in summary.trainable_parameter_names)
    assert summary.planned_peak_bytes > 0
    assert summary.measured_peak_bytes >= 0
    assert len(outcome.telemetry) == 3
    assert outcome.artifact is not None
    artifact = outcome.artifact
    assert artifact.is_base is False
    assert artifact.weights_sha256 != base_sha
    assert artifact.manifest.artifact_kind is ArtifactKind.LORA_ADAPTER
    assert artifact.manifest.operation.value == "lora_bake"
    assert artifact.manifest.base_lineage.base_weights_sha256 == base_sha
    assert len(artifact.manifest.adapter_scaling) == 1
    assert artifact.manifest.adapter_scaling[0].adapter_id.startswith("sft-lora-")
    artifact.verify_on_disk()
    contract = outcome.artifact_contract
    assert contract is not None
    assert contract.kind is ArtifactKind.LORA_ADAPTER
    assert contract.metadata["training_method"] == "sft"
    assert contract.metadata["base_weights_sha256"] == base_sha
    contract.verify_on_disk(artifact.root)
    # Base files are byte-identical and hash-verified.
    assert file_digest_map(base_dir) == before_digests
    assert manager.verify_base(base_sha).passed is True
    # Resume-relevant checkpoint metadata is recorded.
    assert outcome.job_outcome.checkpoint is not None
    checkpoint = outcome.job_outcome.checkpoint.checkpoint
    assert checkpoint.loss_definition == "masked_cross_entropy_response_tokens_only"
    assert checkpoint.sequence_axes == ("batch", "sequence")
    assert checkpoint.mask_axes == ("batch", "sequence")
    assert checkpoint.optimizer_state["name"] == "adamw"
    assert checkpoint.sampler_cursor["cursor"] >= 1
    assert checkpoint.resumability_limits


def test_full_clone_training_leaves_base_untouched_and_outputs_manifest(
    training_weights_root: Path,
) -> None:
    manager = WeightCheckpointManager(training_weights_root)
    _, base = make_base(manager, config=tiny_config(max_seq_len=128))
    before_digests = file_digest_map(base.root)
    base_sha = base.weights_sha256
    curator = make_curator()
    dataset = make_sft_dataset(
        curator,
        dataset_id="full-ds",
        examples=(("e1", "say hi", "hi"),),
    )
    trainer = SFTTrainer(
        manager=manager,
        base_artifact=base,
        config=SFTConfig(
            learning_rate=0.1,
            mode=SFTMode.FULL_CLONE,
            seed=0,
            batch_size=1,
        ),
    )
    outcome = trainer.fit(
        dataset,
        job_id="full-job",
        total_steps=2,
        budgets=default_budgets(),
    )
    assert outcome.summary.status.value == "completed"
    assert outcome.summary.base_weights_unchanged is True
    assert outcome.summary.final_weights_sha256 != base_sha
    assert outcome.artifact is not None
    artifact = outcome.artifact
    assert artifact.manifest.artifact_kind is ArtifactKind.WEIGHTS
    assert artifact.manifest.operation.value == "custom_edit"
    assert artifact.manifest.base_lineage.base_weights_sha256 == base_sha
    assert artifact.manifest.base_lineage.parent_chain[0].artifact_id == base.artifact_id
    assert artifact.weights_sha256 == outcome.summary.final_weights_sha256
    artifact.verify_on_disk()
    contract = outcome.artifact_contract
    assert contract is not None
    assert contract.kind is ArtifactKind.WEIGHTS
    contract.verify_on_disk(artifact.root)
    assert file_digest_map(base.root) == before_digests
    assert manager.verify_base(base_sha).passed is True


def test_qlora_gate_is_disabled_with_explicit_reason(training_manager: Any) -> None:
    _, base = make_base(training_manager, config=tiny_config())
    gate = QuantizedBackwardGate()
    probe = gate.probe()
    assert probe.supports_quantized_backward is False
    assert "quantized backward" in probe.reason.lower()
    assert "inference-only quantization is insufficient" in probe.reason
    with pytest.raises(QuantizedBackwardUnsupportedError) as exc_info:
        gate.require_supported()
    assert exc_info.value.capability == "quantized_backward"
    assert "inference-only quantization is insufficient" in str(exc_info.value)
    config = SFTConfig(learning_rate=0.1, mode=SFTMode.QLORA)
    with pytest.raises(QuantizedBackwardUnsupportedError) as trainer_error:
        SFTTrainer(
            manager=training_manager,
            base_artifact=base,
            config=config,
        )
    assert trainer_error.value.reason == probe.reason


def test_dynamic_method_registry_contracts_for_m8_2_and_m8_3() -> None:
    class _DummyPlugin:
        def __init__(self, spec: TrainingMethodSpec) -> None:
            self._spec = spec

        @property
        def spec(self) -> TrainingMethodSpec:
            return self._spec

        def run(self, request: Any = None) -> Any:
            return self._spec.method_id

    registry = TrainingMethodRegistry()
    dpo_plugin = _DummyPlugin(
        TrainingMethodSpec(
            method_id="dpo",
            kind=TrainingMethodKind.DPO,
            version="1.0",
            title="DPO contract seam",
            description="DPO method plugin registered by M8.2 without editing M8.1",
            implementation_owner="M8·2",
            implemented=False,
            contract_only=True,
            supports_lora=True,
            supports_full_weight=True,
            requires_reference_model=True,
            requires_reward_verifier=False,
        )
    )
    grpo_plugin = _DummyPlugin(
        TrainingMethodSpec(
            method_id="grpo",
            kind=TrainingMethodKind.GRPO,
            version="1.0",
            title="GRPO contract seam",
            description="GRPO method plugin registered by M8.3 without editing M8.1",
            implementation_owner="M8·3",
            implemented=False,
            contract_only=True,
            supports_lora=True,
            supports_full_weight=True,
            requires_reference_model=True,
            requires_reward_verifier=True,
        )
    )
    assert registry.register(dpo_plugin) is dpo_plugin
    assert registry.register(grpo_plugin) is grpo_plugin
    assert [spec.method_id for spec in registry.list(kind="dpo")] == ["dpo"]
    assert [spec.method_id for spec in registry.list(TrainingMethodKind.GRPO)] == [
        "grpo"
    ]
    assert registry.get("dpo").run() == "dpo"
    with pytest.raises(TrainingMethodRegistrationError, match="already registered"):
        registry.register(dpo_plugin)
    with pytest.raises(TrainingMethodNotFoundError):
        registry.get("missing")

    contract = DPOReferenceContract(
        contract_id="dpo-ref",
        dataset_id="pref-ds",
        dataset_version=1,
        base_weights_sha256="a" * 64,
        reference_checkpoint_id="pip/reference-transformer-tiny-numpy",
        reference_checkpoint_revision="m5.3-v1",
        beta=0.5,
    )
    assert contract.reference_frozen is True
    assert contract.implemented_by_m8_1 is False
    grpo_contract = GRPORolloutContract(
        contract_id="grpo-rollout",
        prompt_id="prompt-1",
        group_size=4,
        max_new_tokens=32,
        temperature=0.8,
        seed=7,
        reward_verifier_id="exact-match",
        reward_verifier_config={"expected": "OK"},
    )
    assert grpo_contract.implementation_owner == "M8·3"
    assert grpo_contract.implemented_by_m8_1 is False


def test_held_out_validation_and_delegated_promotion_rollback(
    tmp_path: Path,
    training_weights_root: Path,
) -> None:
    # Validation dataset uses only sandbox_validation templates, never frozen.
    manager_split = SplitManager()
    validation_dataset = build_validation_sft_dataset(max_seq_len=128)
    sandbox_templates = set(manager_split.template_ids(SplitName.SANDBOX_VALIDATION))
    frozen_templates = set(manager_split.template_ids(SplitName.FROZEN_RELEASE))
    assert validation_dataset.example_count >= 1
    for example in validation_dataset.examples:
        assert example.provenance.template_family in sandbox_templates
        assert example.provenance.template_family not in frozen_templates
        assert example.provenance.source_kind == "m0_2_validation_split"
    assert validation_dataset.validate_firewall().passed is True

    manager = WeightCheckpointManager(training_weights_root)
    _, base = make_base(manager, config=tiny_config(max_seq_len=128))
    curator = make_curator()
    dataset = make_sft_dataset(
        curator,
        dataset_id="promo-ds",
        examples=(("e1", "say hi", "hi"),),
    )
    trainer = SFTTrainer(
        manager=manager,
        base_artifact=base,
        config=SFTConfig(
            learning_rate=0.1,
            mode=SFTMode.FULL_CLONE,
            seed=0,
            batch_size=1,
        ),
    )
    outcome1 = trainer.fit(
        dataset, job_id="promo-job-1", total_steps=1, budgets=default_budgets()
    )
    outcome2 = trainer.fit(
        dataset, job_id="promo-job-2", total_steps=2, budgets=default_budgets()
    )
    assert outcome1.artifact is not None and outcome2.artifact is not None
    artifact1, artifact2 = outcome1.artifact, outcome2.artifact
    assert artifact1.weights_sha256 != artifact2.weights_sha256

    val1 = run_held_out_validation(
        artifact=artifact1,
        base_artifact=base,
        validation_dataset=validation_dataset,
        evaluation_root=tmp_path / "val1",
    )
    val2 = run_held_out_validation(
        artifact=artifact2,
        base_artifact=base,
        validation_dataset=validation_dataset,
        evaluation_root=tmp_path / "val2",
    )
    for validation in (val1, val2):
        report = validation.report
        assert report.split_name == "sandbox_validation"
        assert report.never_used_frozen_release is True
        assert report.grants_live_promotion is False
        assert report.requires_m9_release_gate is True
        assert report.requires_external_policy is True
        assert report.passed is True
        assert report.examples_evaluated == validation_dataset.example_count
        assert report.supervised_tokens_evaluated >= report.examples_evaluated
        assert "does not grant live promotion" in report.detail
        assert validation.evaluation_contract.kind is ArtifactKind.EVAL_REPORT
        validation.evaluation_contract.verify_on_disk(validation.evaluation_root)

    policy1, proof1 = _promotion_fixture(
        artifact=artifact1, validation=val1, policy_id="training-policy-1"
    )
    policy2, proof2 = _promotion_fixture(
        artifact=artifact2, validation=val2, policy_id="training-policy-2"
    )
    service = AtomicProfilePointerService(tmp_path / "pointers")
    promotion_service = TrainingPromotionService(tmp_path / "journal")

    # Promotion requires a matching held-out validation report.
    with pytest.raises(HeldOutValidationRequiredError):
        promotion_service.promote(
            service=service,
            artifact=artifact2,
            validation=val1,
            profile_name="training_profile",
            expected_old_pointer=None,
            policy=policy2,
            gate_proof=proof2,
        )
    assert service.current_pointer("training_profile") is None

    # Delegation to the M5·3 service is mandatory (no second pointer path).
    with pytest.raises(TypeError, match="AtomicProfilePointerService"):
        promotion_service.promote(
            service=object(),  # type: ignore[arg-type]
            artifact=artifact1,
            validation=val1,
            profile_name="training_profile",
            expected_old_pointer=None,
            policy=policy1,
            gate_proof=proof1,
        )

    # External policy / M9 gate fail closed through M5·3.
    bad_policy, bad_proof = _promotion_fixture(
        artifact=artifact1,
        validation=val1,
        policy_id="training-policy-bad",
        m9_gate_passed=False,
    )
    with pytest.raises(ExternalPolicyError):
        promotion_service.promote(
            service=service,
            artifact=artifact1,
            validation=val1,
            profile_name="training_profile",
            expected_old_pointer=None,
            policy=bad_policy,
            gate_proof=bad_proof,
        )
    assert service.current_pointer("training_profile") is None
    assert service.load_ledger() == ()

    # Held-out validation + M9 gate proof + external policy promote v1.
    record1 = promotion_service.promote(
        service=service,
        artifact=artifact1,
        validation=val1,
        profile_name="training_profile",
        expected_old_pointer=None,
        policy=policy1,
        gate_proof=proof1,
    )
    assert record1.action == "promote"
    assert record1.version == 1
    assert record1.artifact_id == artifact1.artifact_id
    assert record1.validation_report is not None
    assert record1.validation_report.grants_live_promotion is False
    pointer_v1 = service.current_pointer("training_profile")
    assert pointer_v1 is not None
    assert pointer_v1.version == 1
    assert pointer_v1.artifact_id == artifact1.artifact_id
    assert pointer_v1.model_checkpoint_hash == artifact1.weights_sha256

    record2 = promotion_service.promote(
        service=service,
        artifact=artifact2,
        validation=val2,
        profile_name="training_profile",
        expected_old_pointer=pointer_v1,
        policy=policy2,
        gate_proof=proof2,
    )
    assert record2.version == 2
    pointer_v2 = service.current_pointer("training_profile")
    assert pointer_v2 is not None
    assert pointer_v2.artifact_id == artifact2.artifact_id

    # One-click rollback restores v1's verified artifact as new monotonic v3.
    rollback = promotion_service.rollback_pointer(
        service=service,
        profile_name="training_profile",
        expected_current_version=2,
    )
    assert rollback.action == "rollback"
    assert rollback.version == 3
    assert rollback.restored_from_version == 1
    assert rollback.artifact_id == artifact1.artifact_id
    pointer_v3 = service.current_pointer("training_profile")
    assert pointer_v3 is not None
    assert pointer_v3.version == 3
    assert pointer_v3.artifact_id == artifact1.artifact_id
    assert pointer_v3.artifact_sha256 == pointer_v1.artifact_sha256
    assert pointer_v3.previous_version == 2
    assert [pointer.version for pointer in service.history("training_profile")] == [
        1,
        2,
        3,
    ]
    assert len(service.load_ledger()) == 3
    with pytest.raises(TrainingPromotionError, match="expected 1"):
        promotion_service.rollback_pointer(
            service=service,
            profile_name="training_profile",
            expected_current_version=1,
        )
    # A never-promoted profile has nothing to roll back.
    with pytest.raises(TrainingPromotionError, match="no active pointer"):
        promotion_service.rollback_pointer(
            service=service, profile_name="other_profile"
        )
