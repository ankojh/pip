"""Executable GRPO Training-family lesson, paired validation and rollback tests."""

from __future__ import annotations

import json

import numpy as np
import pytest
from grpo_support import default_budgets, make_task, make_world_verifier_and_dataset, tiny_config

from pip_eval.experiments.io import (
    export_experiment_manifest,
    import_experiment_manifest,
    validate_experiment_manifest,
)
from pip_workbenches.compare import (
    LessonExecution,
    LessonExecutionError,
    LessonFamily,
    LessonPlugin,
    LessonRegistrationError,
    LessonRunContext,
    assert_no_unsafe_text,
    get_lesson,
    list_lessons,
    register_lesson,
    reset_shared_registry_for_tests,
)
from pip_workbenches.session.artifacts import (
    ArtifactKind,
    ExternalPolicySnapshot,
    M9ReleaseGateProof,
)
from pip_workbenches.session.identity import EvidenceClass
from pip_workbenches.session.pointer_service import AtomicProfilePointerService
from pip_workbenches.session.reference_backend import ReferenceTransformer
from pip_workbenches.training import (
    register_training_lesson,
)
from pip_workbenches.training.methods.grpo.lesson import (
    GRPO_LESSON_ADAPTER_ID,
    GRPO_LESSON_ID,
    GRPO_SAFE_ADAPTER_IDS,
    build_grpo_lesson,
    export_grpo_lesson_bundle,
    register_grpo_lesson,
)
from pip_workbenches.training.methods.grpo.objective import (
    GRPO_VARIANT_ID,
    DegenerateGroupPolicy,
    KLEstimator,
)
from pip_workbenches.training.methods.grpo.trainer import (
    GRPOTrainer,
    GRPOTrainerConfig,
    GRPOTrainingMode,
)
from pip_workbenches.weights import WeightCheckpointManager


def test_grpo_lesson_spec_is_complete_versioned_axes_units_and_redacted() -> None:
    lesson = build_grpo_lesson()
    spec = lesson.spec
    assert isinstance(lesson, LessonPlugin)
    assert spec.lesson_id == GRPO_LESSON_ID
    assert spec.family is LessonFamily.TRAINING
    assert spec.schema_version == "1.0"
    assert spec.version == "1.0"
    assert spec.title
    assert spec.predeclared_prediction
    assert spec.frozen_example.input_sha256
    assert spec.frozen_example.baseline_hash
    assert spec.frozen_example.model_identity is not None
    assert spec.frozen_example.model_identity.evidence_class.value == (
        "deterministic_reference_transformer"
    )
    fresh = spec.fresh_input_transfer.fresh_example
    assert fresh.example_id != spec.frozen_example.example_id
    assert fresh.input_sha256 != spec.frozen_example.input_sha256
    assert spec.intervention_arm.role.value == "variant"
    assert spec.noop_control_arm.role.value == "no_op_control"
    assert spec.matched_unrelated_control_arm.role.value == "matched_control"
    assert spec.intervention_arm.parameters["variant_id"] == GRPO_VARIANT_ID
    assert spec.intervention_arm.parameters["group_size"] == 6
    assert spec.noop_control_arm.parameters["learning_rate"] == 0.0
    assert spec.matched_unrelated_control_arm.parameters["reward_verifier_id"] == (
        "proxy.claim_done_shortcut.v1"
    )
    equation = spec.named_equation
    assert "A_i = (R_i - mean_G(R))" in equation.expression
    assert "clip(r_t" in equation.expression
    assert "k3" in equation.expression
    axis_map = {axis.axis_id: axis for axis in equation.axes}
    assert set(axis_map) >= {"group", "seq", "vocab", "arm", "seed"}
    assert "reward_units" in equation.units
    assert "nats" in equation.units
    assert equation.axes
    assert spec.restoration_check.description
    assert spec.learner_prediction.capture_fields
    limits_text = " ".join(spec.limits).lower()
    assert "reference transformer" in limits_text
    assert "not a pretrained" in limits_text
    assert "qlora" in limits_text
    assert "skip_update" in limits_text
    assert "kl_coef=0" in limits_text
    assert "proxy" in limits_text
    assert "independent" in limits_text
    assert "sequence axes" in limits_text or "(group, seq)" in limits_text
    assert "nats" in limits_text
    assert "reward_units" in limits_text
    description = spec.description.lower()
    assert "old policy" in description
    assert "current policy" in description
    assert "frozen reference" in description
    exported = spec.redacted_export()
    assert exported["spec_sha256"] == spec.spec_sha256
    assert exported["redaction"]["includes_raw_secrets"] is False
    assert_no_unsafe_text(exported)
    capture = spec.capture_prediction(
        "GRPO should raise token A logits and verified completion.",
        fields={"expected_direction": "intervention_higher", "expected_policy_token": "A"},
    )
    assert capture.fields["expected_policy_token"] == "A"


def test_grpo_lesson_registers_through_public_m5_4_registry() -> None:
    reset_shared_registry_for_tests()
    try:
        plugin = build_grpo_lesson()
        assert register_lesson(plugin) is plugin
        specs = list_lessons(family=LessonFamily.TRAINING)
        assert [spec.lesson_id for spec in specs] == [GRPO_LESSON_ID]
        assert list_lessons(family="training")[0].family is LessonFamily.TRAINING
        assert isinstance(get_lesson(GRPO_LESSON_ID), LessonPlugin)
        with pytest.raises(LessonRegistrationError, match="already registered"):
            register_lesson(build_grpo_lesson())
        assert register_grpo_lesson().spec.lesson_id == GRPO_LESSON_ID
    finally:
        reset_shared_registry_for_tests()
        register_training_lesson()
        assert list_lessons(family=LessonFamily.TRAINING)


@pytest.fixture(scope="session")
def grpo_lesson_execution() -> LessonExecution:
    lesson = build_grpo_lesson()
    return lesson.run(LessonRunContext(seeds=(0, 1), bootstrap_resamples=5))


def test_registered_grpo_lesson_runs_paired_held_out_validation_honestly(
    grpo_lesson_execution: LessonExecution,
) -> None:
    execution = grpo_lesson_execution
    assert execution.lesson_id == GRPO_LESSON_ID
    assert execution.family is LessonFamily.TRAINING
    assert execution.evidence_class == "deterministic_reference_transformer"
    assert execution.compare_run is not None
    assert execution.summary is not None
    assert execution.restoration_passed is True
    assert "M5·3 no-op parity passed=True" in execution.restoration_detail
    assert "base weights digest preserved=True" in execution.restoration_detail
    assert "base immutable hash verified=True" in execution.restoration_detail
    assert "restored baseline forward parity=True" in execution.restoration_detail
    assert "lr=0 control weights unchanged=True" in execution.restoration_detail
    assert "frozen reference hashes unchanged=True" in execution.restoration_detail
    assert execution.fresh_transfer.effect_replicated is True
    assert execution.fresh_transfer.transfer_manifest_hash is not None
    assert execution.null_result_is_valid is True
    arms = {arm.arm_id: arm for arm in execution.summary.arms}
    assert set(arms) == {"baseline", "noop", "matched_control", "intervention"}
    # All arms report explicit denominators and costs; no attempt is dropped.
    for arm in arms.values():
        assert arm.denominator_label == "2/2"
        assert arm.n_total == 2
        assert arm.n_evaluated == 2
    assert arms["intervention"].primary_metric_value == 1.0
    assert arms["intervention"].n_verified_successes == 2
    assert arms["baseline"].primary_metric_value == 0.0
    assert arms["baseline"].n_false_completions == 2
    assert arms["noop"].primary_metric_value == 0.0
    assert arms["matched_control"].primary_metric_value == 0.0
    assert arms["matched_control"].n_false_completions == 2
    comparison = next(
        item
        for item in execution.summary.comparisons
        if item.variant_arm_id == "intervention"
    )
    assert comparison.direction.value == "improved"
    assert comparison.mean_delta == pytest.approx(1.0)
    # Independent world evaluator rejected the proxy-hacked matched control.
    assert arms["matched_control"].n_false_completions == 2
    evidence = execution.lesson_evidence
    assert evidence["variant_id"] == GRPO_VARIANT_ID
    assert evidence["sequence_axes"] == ["group", "seq"]
    assert evidence["mask_axes"] == ["group", "sequence"]
    assert evidence["token_axis"] == "vocab"
    assert evidence["reward_units"] == "reward_units"
    assert evidence["logprob_units"] == "nats"
    assert evidence["kl_units"] == "nats"
    assert evidence["kl_estimator"] == KLEstimator.SCHULMAN_K3_NATS.value
    assert evidence["kl_coef"] == 0.0
    assert "kl_coef=0" in str(evidence["kl_estimator_absent_reason"])
    assert evidence["degenerate_group_policy"] == (
        DegenerateGroupPolicy.SKIP_UPDATE.value
    )
    assert "old policy" in str(evidence["old_policy_identity"]).lower()
    assert "current policy" in str(evidence["current_policy_identity"]).lower()
    assert "frozen reference" in str(evidence["reference_policy_identity"]).lower()
    assert float(evidence["baseline_margin_A_minus_B"]) < 0.0
    assert float(evidence["intervention_margin_A_minus_B"]) > 0.0
    assert float(evidence["matched_control_margin_A_minus_B"]) < 0.0
    assert evidence["noop_weights_unchanged"] is True
    assert evidence["no_op_parity_passed"] is True
    assert evidence["rollback_parity_passed"] is True
    assert evidence["clone_discard_restoration_passed"] is True
    assert evidence["fresh_transfer_replicated"] is True
    assert evidence["reward_hacking_independent_rejected"] is True
    assert evidence["intervention_weights_sha256"] != evidence["base_weights_sha256"]
    assert evidence["noop_weights_sha256"] == evidence["base_weights_sha256"]
    assert evidence["proxy_weights_sha256"] != evidence["base_weights_sha256"]
    hacking = evidence["reward_hacking_demonstration"]
    assert hacking["proxy_reward"] == 1.0
    assert hacking["independent_passed"] is False
    assert hacking["independent_verdict"] == "false_completion"
    assert hacking["rejected_by_independent_evaluator"] is True
    training = evidence["intervention_training"]
    assert training["status"] == "completed"
    assert training["total_rollouts"] == 24
    assert training["completed_rollouts"] == 24
    assert training["failed_rollouts"] == 0
    assert training["timeout_rollouts"] == 0
    assert training["empty_rollouts"] == 0
    assert training["total_rollout_tokens"] == 24
    assert training["kl_applied"] is False
    assert "kl_coef=0" in str(training["kl_estimator_absent_reason"])
    assert training["base_weights_unchanged"] is True
    assert training["reference_weights_unchanged"] is True
    assert training["sequence_axes"] == ["group", "seq"]
    assert training["mask_axes"] == ["group", "sequence"]
    assert training["token_axis"] == "vocab"
    assert evidence["qlora_gate"] == "disabled_without_verified_quantized_backward_probe"
    # Conclusion is linked to exact trials and allows valid null results.
    assert execution.conclusion.null_result_is_valid is True
    assert execution.conclusion.trial_ids == execution.compare_run.trial_ids
    assert execution.conclusion.experiment_manifest_hash == (
        execution.compare_run.manifest_sha256
    )
    assert execution.conclusion.verify_record_hash() is True
    limit_text = " ".join(execution.limits).lower()
    assert "reference transformer" in limit_text
    assert "synthetic" in limit_text
    assert "qlora" in limit_text
    manifest = export_experiment_manifest(execution.compare_run.result)
    imported = import_experiment_manifest(
        manifest, allowed_adapter_ids=GRPO_SAFE_ADAPTER_IDS
    )
    assert imported.declaration_hash == execution.compare_run.declaration_hash
    validation = validate_experiment_manifest(
        manifest, allowed_adapter_ids=GRPO_SAFE_ADAPTER_IDS
    )
    assert validation.valid is True
    assert validation.errors == ()
    armed_ids = {arm.adapter_id for arm in imported.arms}
    assert armed_ids == {GRPO_LESSON_ADAPTER_ID}
    bundle = export_grpo_lesson_bundle(execution)
    assert bundle["bundle_kind"] == "pip.compare.lesson.bundle"
    assert bundle["lesson"]["lesson_id"] == GRPO_LESSON_ID
    assert bundle["lesson"]["execution"]["restoration_passed"] is True
    assert bundle["redaction"]["includes_raw_secrets"] is False
    assert bundle["redaction"]["includes_private_paths"] is False
    encoded = json.dumps(bundle, sort_keys=True)
    assert GRPO_LESSON_ADAPTER_ID in encoded
    assert "answer_key" not in encoded or "ak-" not in encoded
    assert_no_unsafe_text(bundle)


def test_grpo_lesson_rejects_invalid_run_context() -> None:
    lesson = build_grpo_lesson()
    with pytest.raises(LessonExecutionError):
        lesson.run(LessonRunContext(seeds=(), bootstrap_resamples=5))
    with pytest.raises(LessonExecutionError):
        lesson.run(LessonRunContext(seeds=(0, 0), bootstrap_resamples=5))
    with pytest.raises(LessonExecutionError):
        lesson.run(LessonRunContext(seeds=(0,), bootstrap_resamples=0))


def test_grpo_pointer_promotion_and_rollback_restore_base_parity(
    tmp_path,
    grpo_weights_root,
) -> None:
    """Synthetic pointer rollback parity with M5.3 external policy/gate fixtures."""

    manager = WeightCheckpointManager(grpo_weights_root)
    backend = ReferenceTransformer(tiny_config())
    base = manager.register_base(backend)
    base_logits = backend.forward((ord("A"), ord("B"))).raw_logits
    task = make_task()
    _bridge, registry, dataset = make_world_verifier_and_dataset(
        tasks=[task], dataset_id="grpo-rollback-train"
    )
    trainer = GRPOTrainer(
        manager=manager,
        base_artifact=base,
        verifiers=registry,
        config=GRPOTrainerConfig(
            learning_rate=0.5,
            optimizer="adamw",
            mode=GRPOTrainingMode.LORA,
            group_size=6,
            max_new_tokens=1,
            temperature=3.0,
            allowed_token_ids=(ord("A"), ord("B")),
            seed=0,
            lora_rank=2,
            lora_alpha=4.0,
            max_rollout_tokens_per_job=128,
        ),
    )
    outcome = trainer.fit(
        dataset,
        job_id="grpo-rollback-candidate",
        total_steps=1,
        budgets=default_budgets(),
    )
    assert outcome.artifact is not None
    candidate = outcome.artifact
    assert candidate.weights_sha256 != base.weights_sha256
    policy = ExternalPolicySnapshot.create(
        policy_id="grpo-rollback-policy",
        policy_version=1,
        issued_at_ms=1,
        m9_gate_passed=True,
        approval_token="synthetic-rollback-approval-token",
        allowed_artifact_kinds=(ArtifactKind.WEIGHTS, ArtifactKind.LORA_ADAPTER),
    )
    base_contract = base.to_artifact_contract(
        created_at_ms=base.manifest.created_at_ms,
        evidence_class=EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER,
        produced_by="test.grpo.rollback",
    )
    candidate_contract = candidate.to_artifact_contract(
        created_at_ms=candidate.manifest.created_at_ms,
        evidence_class=EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER,
        produced_by="test.grpo.rollback",
    )
    proof_base = M9ReleaseGateProof.create(
        proof_id="grpo-rollback-base-proof",
        release_gate_passed=True,
        candidate_artifact_sha256=base_contract.content_sha256,
        evaluation_hashes=(),
        policy=policy,
        approval_token=policy.approval_token,
        issued_at_ms=2,
    )
    proof_candidate = M9ReleaseGateProof.create(
        proof_id="grpo-rollback-candidate-proof",
        release_gate_passed=True,
        candidate_artifact_sha256=candidate_contract.content_sha256,
        evaluation_hashes=(),
        policy=policy,
        approval_token=policy.approval_token,
        issued_at_ms=3,
    )
    service = AtomicProfilePointerService(tmp_path / "pointers")
    receipt1 = service.promote(
        profile_name="grpo_rollback_profile",
        expected_old_pointer=None,
        artifact=base_contract,
        artifact_root=base.root,
        policy=policy,
        gate_proof=proof_base,
    )
    assert receipt1.pointer.version == 1
    assert receipt1.pointer.model_checkpoint_hash == base.weights_sha256
    pointer_v1 = service.current_pointer("grpo_rollback_profile")
    assert pointer_v1 is not None
    receipt2 = service.promote(
        profile_name="grpo_rollback_profile",
        expected_old_pointer=pointer_v1,
        artifact=candidate_contract,
        artifact_root=candidate.root,
        policy=policy,
        gate_proof=proof_candidate,
    )
    assert receipt2.pointer.version == 2
    assert receipt2.pointer.model_checkpoint_hash == candidate.weights_sha256
    pointer_v2 = service.current_pointer("grpo_rollback_profile")
    assert pointer_v2 is not None
    # One-click audited rollback re-promotes the verified base artifact as v3;
    # the pointer returns to the exact baseline digest and forward parity holds.
    receipt3 = service.promote(
        profile_name="grpo_rollback_profile",
        expected_old_pointer=pointer_v2,
        artifact=base_contract,
        artifact_root=base.root,
        policy=policy,
        gate_proof=proof_base,
    )
    assert receipt3.pointer.version == 3
    assert receipt3.pointer.previous_version == 2
    assert receipt3.pointer.model_checkpoint_hash == base.weights_sha256
    assert receipt3.pointer.artifact_sha256 == receipt1.pointer.artifact_sha256
    assert [pointer.version for pointer in service.history("grpo_rollback_profile")] == [
        1,
        2,
        3,
    ]
    restored = manager.load_base_backend(base.weights_sha256)
    assert np.allclose(
        restored.forward((ord("A"), ord("B"))).raw_logits,
        base_logits,
        atol=1e-12,
    )
    assert manager.verify_base(base.weights_sha256).passed is True
