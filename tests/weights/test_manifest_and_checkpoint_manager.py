"""Immutable base checkpoint manager, manifest and promotion delegation tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from weights_support import (
    file_digest_map,
    logits_of,
    make_base,
    make_writable,
    sample_tokens,
)

from pip_workbenches.session.artifacts import (
    ArtifactKind,
    ExternalPolicySnapshot,
    M9ReleaseGateProof,
    build_artifact_contract,
)
from pip_workbenches.session.identity import EvidenceClass
from pip_workbenches.session.pointer_service import (
    AtomicProfilePointerService,
    ReleaseGateError,
)
from pip_workbenches.session.preflight import (
    ResearchPreflightError,
    default_research_envelope,
)
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    weights_digest,
)
from pip_workbenches.weights import (
    BaseCheckpointImmutableError,
    WeightArtifactManifest,
    WeightArtifactNotFoundError,
    WeightCheckpointManager,
    WeightOperation,
    WeightOperationCancelledError,
    WeightSurgeon,
    promote_weight_artifact,
    verify_forward_parity,
)


def _promotion_fixture(tmp_path: Path, artifact: object):
    tmp_root = tmp_path / "promotion"
    eval_root = tmp_root / "eval"
    eval_root.mkdir(parents=True)
    (eval_root / "report.json").write_text('{"verified_completion": 1.0}\n', "utf-8")
    eval_contract = build_artifact_contract(
        eval_root,
        ["report.json"],
        artifact_id="m7.2-eval-1",
        kind=ArtifactKind.EVAL_REPORT,
        created_at_ms=1_000,
        evidence_class=EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER,
        produced_by="m7.2-test",
    )
    policy = ExternalPolicySnapshot.create(
        policy_id="m7.2-rsi-policy",
        policy_version=1,
        issued_at_ms=2_000,
        m9_gate_passed=True,
        approval_token="approval-token-m7-2",
        allowed_artifact_kinds=(ArtifactKind.WEIGHTS, ArtifactKind.MERGED_CHECKPOINT),
        required_eval_hashes=(eval_contract.content_sha256,),
    )
    contract = artifact.to_artifact_contract(  # type: ignore[attr-defined]
        created_at_ms=3_000,
        evaluation_hashes=(eval_contract.content_sha256,),
    )
    proof = M9ReleaseGateProof.create(
        proof_id="m7.2-gate-proof",
        release_gate_passed=True,
        candidate_artifact_sha256=contract.content_sha256,
        evaluation_hashes=(eval_contract.content_sha256,),
        policy=policy,
        approval_token=policy.approval_token,
        issued_at_ms=3_100,
    )
    return eval_root, eval_contract, policy, proof, contract


def test_base_checkpoint_is_content_hashed_read_only_and_manifest_complete(
    manager: WeightCheckpointManager,
    weights_root: Path,
) -> None:
    backend, base = make_base(manager)
    assert base.is_base is True
    assert base.artifact_id == f"base-{base.weights_sha256[:16]}"
    base_dir = weights_root / "bases" / base.weights_sha256
    assert base_dir.is_dir()
    assert base.root == base_dir
    assert (base_dir.stat().st_mode & 0o777) == 0o555
    for path in base_dir.rglob("*"):
        assert (path.stat().st_mode & 0o777) == 0o444

    manifest = base.manifest
    assert manifest.schema_version == "m7.2.weight_artifact.v1"
    assert manifest.operation is WeightOperation.BASE_IMPORT
    assert manifest.artifact_kind is ArtifactKind.WEIGHTS
    assert manifest.weights_sha256 == weights_digest(backend.parameters)
    assert manifest.base_lineage.base_weights_sha256 == manifest.weights_sha256
    assert manifest.base_lineage.parent_chain == ()
    assert manifest.tokenizer_id == backend.identity.tokenizer_id
    assert manifest.chat_template_hash == backend.identity.chat_template_hash
    assert manifest.dtype is backend.identity.dtype
    assert manifest.seed == backend.config.seed
    assert manifest.resource_usage.planned_peak_bytes is not None
    assert manifest.resource_usage.measured_peak_bytes is not None
    assert manifest.resource_usage.planned_disk_bytes is not None
    assert manifest.resource_usage.measured_disk_bytes is not None
    assert manifest.model_identity.checkpoint_hash == manifest.weights_sha256

    checkpoint_manifest = json.loads((base_dir / "manifest.json").read_text("utf-8"))
    tensors = {tensor.name: tensor for tensor in manifest.tensors}
    assert set(tensors) == set(checkpoint_manifest["array_sha256"])
    for name, tensor in tensors.items():
        assert tensor.sha256 == checkpoint_manifest["array_sha256"][name]
        assert tensor.shape == tuple(backend.parameters[name].shape)
        assert tensor.dtype == str(backend.parameters[name].dtype)
        assert tensor.num_elements == int(backend.parameters[name].size)
        assert tensor.byte_size == int(backend.parameters[name].nbytes)

    report = manager.verify_base(base.weights_sha256)
    assert report.passed is True
    assert report.permissions_read_only is True
    assert report.parent_chain_empty is True
    assert report.weights_file_sha256 == file_digest_map(base_dir)["weights.npz"]

    # Registering the same content again reuses the immutable base.
    again = manager.register_base(ReferenceTransformer(backend.config))
    assert again.artifact_id == base.artifact_id
    assert again.root == base.root


def test_base_remains_byte_identical_after_surgery_and_merge(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
) -> None:
    backend, base = make_base(manager)
    base_dir = base.root
    before_digests = file_digest_map(base_dir)
    before_sha = base.weights_sha256

    u = np.zeros(backend.parameters["lm_head.weight"].shape[0], dtype=np.float64)
    u[0] = 0.25
    v = np.zeros(backend.parameters["lm_head.weight"].shape[1], dtype=np.float64)
    v[ord("C")] = 1.0
    edited = surgeon.rank1_edit(base, tensor_name="lm_head.weight", u=u, v=v)
    scaled = surgeon.scale_slice(
        base, tensor_name="blocks.0.attn.w_q", axis=0, start=0, stop=2, factor=0.5
    )
    zeroed = surgeon.zero_slice(
        base, tensor_name="blocks.0.attn.w_q", axis=1, start=1, stop=3
    )
    assert file_digest_map(base_dir) == before_digests
    assert manager.verify_base(before_sha).passed
    for clone in (edited, scaled, zeroed):
        clone.verify_on_disk()
        assert clone.weights_sha256 != before_sha
        assert clone.manifest.base_lineage.base_weights_sha256 == before_sha
        assert clone.manifest.base_lineage.parent_chain[0].artifact_id == base.artifact_id
        assert clone.manifest.base_lineage.parent_chain[0].weights_sha256 == before_sha
        assert (manager.root / "bases" / before_sha / "artifact_manifest.json").read_text(
            "utf-8"
        ) != (clone.root / "artifact_manifest.json").read_text("utf-8")
    assert len(manager.verify_all_bases()) == 1
    assert file_digest_map(base_dir) == before_digests


def test_base_tamper_and_writable_permissions_fail_closed(
    manager: WeightCheckpointManager,
    weights_root: Path,
) -> None:
    _, base = make_base(manager)
    weights_file = base.root / "weights.npz"
    original_bytes = weights_file.read_bytes()

    os.chmod(weights_file, 0o644)
    with pytest.raises(BaseCheckpointImmutableError, match="writable"):
        manager.verify_base(base.weights_sha256)
    with pytest.raises(BaseCheckpointImmutableError):
        manager.base(base.weights_sha256)

    # Even restoring read-only permissions cannot hide a byte mutation.
    raw = bytearray(original_bytes)
    raw[len(raw) // 2] ^= 0x01
    weights_file.write_bytes(bytes(raw))
    os.chmod(weights_file, 0o444)
    with pytest.raises(BaseCheckpointImmutableError, match="integrity verification"):
        manager.verify_base(base.weights_sha256)
    with pytest.raises(BaseCheckpointImmutableError):
        manager.load_base_backend(base.weights_sha256)

    # Restore exact bytes and permissions to prove the failure was hash-based.
    make_writable(base.root)
    weights_file.write_bytes(original_bytes)
    for path in base.root.rglob("*"):
        os.chmod(path, 0o444)
    os.chmod(base.root, 0o555)
    assert manager.verify_base(base.weights_sha256).passed is True


def test_clone_discard_cleans_files_and_verifies_restored_forward_parity(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
) -> None:
    backend, base = make_base(manager)
    tokens = sample_tokens()
    baseline_logits = logits_of(backend, tokens)
    base_before = file_digest_map(base.root)

    clone = surgeon.scale_slice(
        base,
        tensor_name="blocks.0.attn.w_q",
        axis=0,
        start=0,
        stop=2,
        factor=0.25,
        artifact_id="discard-me",
    )
    assert clone.root.is_dir()
    assert manager.get("discard-me").artifact_id == "discard-me"
    assert len(manager.list_clones()) == 1

    report = manager.discard_clone(
        clone.artifact_id,
        parity_token_ids=tokens,
        expected_logits=baseline_logits,
    )
    assert report.base_intact is True
    assert report.parity_checked is True
    assert report.parity_passed is True
    assert report.parity_max_abs_error is not None
    assert report.parity_max_abs_error < 1e-9
    assert report.removed_bytes > 0
    assert report.removed_file_count == 3
    assert report.base_sha256 == base.weights_sha256
    assert not clone.root.exists()
    assert manager.list_clones() == ()
    assert list((manager.clones_root).iterdir()) == []
    assert file_digest_map(base.root) == base_before

    restored = manager.load_base_backend(base.weights_sha256)
    parity = verify_forward_parity(baseline_logits, restored, tokens)
    assert parity.passed is True
    assert parity.max_abs_error < 1e-9

    with pytest.raises(WeightArtifactNotFoundError):
        manager.discard_clone(clone.artifact_id)


def test_manifest_converts_to_m5_3_artifact_contract_and_promotion_delegates(
    manager: WeightCheckpointManager,
    surgeon: WeightSurgeon,
    tmp_path: Path,
) -> None:
    backend, base = make_base(manager)
    u = np.zeros(backend.parameters["lm_head.weight"].shape[0], dtype=np.float64)
    u[1] = 0.2
    v = np.zeros(backend.parameters["lm_head.weight"].shape[1], dtype=np.float64)
    v[ord("W")] = 1.0
    clone = surgeon.rank1_edit(
        base, tensor_name="lm_head.weight", u=u, v=v, artifact_id="promo-clone"
    )
    contract = clone.to_artifact_contract(
        created_at_ms=5_000, metadata={"note": "invented-promotion-fixture"}
    )
    assert contract.schema_version == "m5.3.artifact.v1"
    assert contract.kind is ArtifactKind.WEIGHTS
    assert contract.artifact_id == "promo-clone"
    assert contract.parent_ids == (base.artifact_id,)
    assert contract.parent_content_hashes == (base.manifest.artifact_hash,)
    assert contract.model_identity is not None
    assert contract.model_identity.checkpoint_hash == clone.weights_sha256
    assert contract.metadata["weight_artifact_hash"] == clone.manifest.artifact_hash
    assert contract.metadata["base_weights_sha256"] == base.weights_sha256
    assert contract.metadata["operation"] == WeightOperation.RANK1_EDIT.value
    contract.verify_on_disk(clone.root)

    eval_root, eval_contract, policy, proof, promotion_contract = _promotion_fixture(
        tmp_path, clone
    )
    service = AtomicProfilePointerService(tmp_path / "pointer-root")
    with pytest.raises(TypeError, match="AtomicProfilePointerService"):
        promote_weight_artifact(
            service=object(),  # type: ignore[arg-type]
            artifact=clone,
            profile_name="production",
            expected_old_pointer=None,
            policy=policy,
            gate_proof=proof,
        )
    assert service.current_pointer("production") is None

    receipt = promote_weight_artifact(
        service=service,
        artifact=clone,
        profile_name="production",
        expected_old_pointer=None,
        policy=policy,
        gate_proof=proof,
        evaluation_artifacts=((eval_contract, eval_root),),
    )
    assert receipt.pointer.profile_name == "production"
    assert receipt.pointer.version == 1
    assert receipt.pointer.artifact_id == clone.artifact_id
    assert receipt.pointer.artifact_sha256 == promotion_contract.content_sha256
    assert receipt.pointer.model_checkpoint_hash == clone.weights_sha256
    assert receipt.artifact_sha256 == promotion_contract.content_sha256
    assert service.current_pointer("production") == receipt.pointer
    assert len(service.load_ledger()) == 1
    # The weights package root only holds bases/clones, never live pointer state.
    assert set(path.name for path in manager.root.iterdir()) == {"bases", "clones"}

    # Stale proof for a different candidate fails closed through M5.3 service.
    other = surgeon.scale_slice(
        clone, tensor_name="blocks.0.attn.w_q", axis=0, start=0, stop=1, factor=0.5
    )
    with pytest.raises(ReleaseGateError):
        promote_weight_artifact(
            service=service,
            artifact=other,
            profile_name="production",
            expected_old_pointer=receipt.pointer,
            policy=policy,
            gate_proof=proof,
            evaluation_artifacts=((eval_contract, eval_root),),
        )
    assert service.current_pointer("production") == receipt.pointer


def test_preflight_budget_rejects_before_allocation_and_cancellation_cleans_staging(
    weights_root: Path,
    surgeon: WeightSurgeon,
    tiny_config_fixture,
) -> None:
    backend = ReferenceTransformer(tiny_config_fixture)
    parameter_bytes = sum(int(value.nbytes) for value in backend.parameters.values())
    tight_disk = default_research_envelope().model_copy(
        update={"disk_quota_bytes": parameter_bytes + 1_024}
    )
    tight_manager = WeightCheckpointManager(weights_root, envelope=tight_disk)
    _, base = make_base(
        tight_manager, config=tiny_config_fixture
    )
    # Registering a base wrote one copy; a merge of two inputs + output needs
    # three copies, so preflight must reject before any allocation or staging.
    tight_clones_before = sorted(tight_manager.clones_root.iterdir())
    with pytest.raises(ResearchPreflightError) as exc_info:
        tiny_surgeon = WeightSurgeon(tight_manager)
        tiny_surgeon.scale_slice(
            base, tensor_name="blocks.0.attn.w_q", axis=0, start=0, stop=1, factor=0.5
        )
    assert exc_info.value.stage == "disk"
    assert sorted(tight_manager.clones_root.iterdir()) == tight_clones_before

    # Tight memory envelope rejects via M5·3 preflight before planning a clone.
    memory_tight = default_research_envelope().model_copy(
        update={
            "total_memory_bytes": 1_000,
            "os_and_ui_headroom_bytes": 100,
            "stop_path_reserve_bytes": 1_024,
            "disk_quota_bytes": 10**9,
        }
    )
    memory_manager = WeightCheckpointManager(weights_root / "tight-mem", envelope=memory_tight)
    with pytest.raises(ResearchPreflightError):
        memory_manager.register_base(ReferenceTransformer(tiny_config_fixture))
    assert list(memory_manager.bases_root.iterdir()) == []
    assert list(memory_manager.clones_root.iterdir()) == []

    # Cooperative cancellation before compute leaves no clone/staging output.
    manager = WeightCheckpointManager(
        weights_root / "cancel", envelope=default_research_envelope()
    )
    cancel_backend, cancel_base = make_base(manager)
    cancel_surgeon = WeightSurgeon(manager)
    with pytest.raises(WeightOperationCancelledError):
        cancel_surgeon.scale_slice(
            cancel_base,
            tensor_name="blocks.0.attn.w_q",
            axis=0,
            start=0,
            stop=1,
            factor=0.5,
            cancel_check=lambda: True,
        )
    assert list(cancel_base.root.parent.iterdir()) == [
        path for path in cancel_base.root.parent.iterdir() if not path.name.startswith(".")
    ]
    assert cancel_base.root.name in [path.name for path in cancel_base.root.parent.iterdir()]
    assert list(manager.clones_root.iterdir()) == []
    assert manager.verify_base(cancel_base.weights_sha256).passed

    # Cancellation after staging manifests is written cleans partial outputs.
    weights = {key: np.array(value, copy=True) for key, value in cancel_backend.parameters.items()}
    calls = {"count": 0}

    def cancel_on_third_check() -> bool:
        calls["count"] += 1
        return calls["count"] >= 3

    manager_plan = cancel_surgeon.manager.plan_operation([cancel_base], output_copies=1)
    measured = cancel_surgeon.manager.run_measured(
        manager_plan,
        lambda: {key: np.array(value, copy=True) for key, value in weights.items()},
    )
    with pytest.raises(WeightOperationCancelledError):
        cancel_surgeon.manager.clone_from_weights(
            cancel_base,
            measured.result,
            operation=WeightOperation.CUSTOM_EDIT,
            operation_parameters={"tensors": []},
            resource_usage=measured.resource_usage,
            artifact_id="cancelled-after-staging",
            cancel_check=cancel_on_third_check,
        )
    assert list(manager.clones_root.iterdir()) == []
    assert manager.verify_base(cancel_base.weights_sha256).passed
    assert WeightArtifactManifest.model_validate_json(
        json.dumps(cancel_base.manifest.model_dump(mode="json"))
    ) == cancel_base.manifest
