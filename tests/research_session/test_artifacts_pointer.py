"""Artifact contracts, external policy, M9 gate proofs and atomic pointer service."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from pydantic import ValidationError

from pip_workbenches.session.artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    ArtifactIntegrityError,
    ArtifactKind,
    ExternalPolicyIntegrityError,
    ExternalPolicySnapshot,
    M9ReleaseGateProof,
    ReleaseGateProofIntegrityError,
    ResearchArtifactContract,
    build_artifact_contract,
    compute_content_sha256,
)
from pip_workbenches.session.identity import EvidenceClass
from pip_workbenches.session.pointer_service import (
    ArtifactVerificationError,
    AtomicProfilePointerService,
    ExternalPolicyError,
    PointerConflictError,
    PointerIntegrityError,
    PointerPromotionError,
    PointerWriteError,
    ReleaseGateError,
)
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)


def _write_artifact(
    root: Path,
    name: str,
    payload: bytes,
    *,
    artifact_id: str | None = None,
    kind: ArtifactKind = ArtifactKind.WEIGHTS,
    evidence_class: EvidenceClass = EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER,
    parent_ids: tuple[str, ...] = (),
    evaluation_hashes: tuple[str, ...] = (),
) -> ResearchArtifactContract:
    artifact_dir = root / name
    artifact_dir.mkdir(parents=True, exist_ok=True)
    filename = "weights.bin" if kind is not ArtifactKind.EVAL_REPORT else "report.json"
    (artifact_dir / filename).write_bytes(payload)
    return build_artifact_contract(
        artifact_dir,
        [filename],
        artifact_id=artifact_id or name,
        kind=kind,
        created_at_ms=1_000,
        evidence_class=evidence_class,
        parent_ids=parent_ids,
        produced_by="unit-test",
        evaluation_hashes=evaluation_hashes,
    )


def _promotion_fixture(tmp_path: Path):
    artifact_root = tmp_path / "artifacts" / "candidate"
    artifact = _write_artifact(tmp_path / "artifacts", "candidate", b"candidate weights v1")
    eval_root = tmp_path / "evals" / "eval-1"
    eval_contract = _write_artifact(
        tmp_path / "evals",
        "eval-1",
        b'{"verified_completion": 1.0}',
        kind=ArtifactKind.EVAL_REPORT,
        evidence_class=EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER,
    )
    policy = ExternalPolicySnapshot.create(
        policy_id="rsi-policy-1",
        policy_version=1,
        issued_at_ms=2_000,
        m9_gate_passed=True,
        approval_token="approval-token-abc",
        allowed_artifact_kinds=(ArtifactKind.WEIGHTS, ArtifactKind.PROFILE_BUNDLE),
        required_eval_hashes=(eval_contract.content_sha256,),
    )
    proof = M9ReleaseGateProof.create(
        proof_id="release-gate-1",
        release_gate_passed=True,
        candidate_artifact_sha256=artifact.content_sha256,
        evaluation_hashes=(eval_contract.content_sha256,),
        policy=policy,
        approval_token=policy.approval_token,
        issued_at_ms=2_100,
    )
    policy_path = tmp_path / "policy.json"
    policy.write(policy_path)
    return artifact_root, artifact, eval_root, eval_contract, policy, proof, policy_path


def _promote(
    service: AtomicProfilePointerService,
    fixture: tuple,
    *,
    profile_name: str = "production",
    expected_old_pointer: object = None,
    **overrides: object,
):
    artifact_root, artifact, eval_root, eval_contract, policy, proof, policy_path = fixture
    arguments: dict[str, object] = {
        "profile_name": profile_name,
        "expected_old_pointer": expected_old_pointer,
        "artifact": artifact,
        "artifact_root": artifact_root,
        "policy": policy,
        "gate_proof": proof,
        "evaluation_artifacts": [(eval_contract, eval_root)],
        "policy_path": policy_path,
    }
    arguments.update(overrides)
    return service.promote(**arguments)  # type: ignore[arg-type]


def test_artifact_contract_hashes_files_and_verifies_on_disk(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifact"
    artifact_root.mkdir()
    (artifact_root / "a.bin").write_bytes(b"alpha")
    (artifact_root / "b.cfg.json").write_text('{"layers": 2}', "utf-8")
    backend = ReferenceTransformer(ReferenceTransformerConfig())
    contract = build_artifact_contract(
        artifact_root,
        ["a.bin", "b.cfg.json"],
        artifact_id="artifact-1",
        kind=ArtifactKind.LORA_ADAPTER,
        created_at_ms=42,
        evidence_class=EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER,
        parent_ids=("parent-1",),
        parent_content_hashes=("a" * 64,),
        model_identity=backend.identity,
        evaluation_hashes=("b" * 64,),
        metadata={"note": "invented"},
        produced_by="m7.2-test",
    )
    assert contract.schema_version == ARTIFACT_SCHEMA_VERSION
    assert contract.content_sha256 == compute_content_sha256(contract.files)
    assert len(contract.files) == 2
    assert contract.model_identity == backend.identity
    assert contract.evidence_class is EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER
    direct_contract = ResearchArtifactContract(
        artifact_id="direct-artifact",
        kind=ArtifactKind.WEIGHTS,
        created_at_ms=42,
        files=contract.files,
        evidence_class=EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER,
    )
    assert direct_contract.content_sha256 == contract.content_sha256
    contract.verify_on_disk(artifact_root)
    contract.verify_content_sha256()
    manifest_path = contract.write_manifest(artifact_root)
    assert manifest_path.is_file()
    json.loads(manifest_path.read_text("utf-8"))
    json.dumps(contract.descriptor(), sort_keys=True)

    (artifact_root / "a.bin").write_bytes(b"alphX")
    with pytest.raises(ArtifactIntegrityError):
        contract.verify_on_disk(artifact_root)
    (artifact_root / "a.bin").write_bytes(b"alphaX")
    with pytest.raises(ArtifactIntegrityError):
        contract.verify_on_disk(artifact_root)
    (artifact_root / "a.bin").unlink()
    with pytest.raises(ArtifactIntegrityError):
        contract.verify_on_disk(artifact_root)

    tampered = contract.model_copy(update={"content_sha256": "0" * 64})
    with pytest.raises(ArtifactIntegrityError):
        tampered.verify_content_sha256()

    with pytest.raises(ValidationError):
        build_artifact_contract(
            artifact_root,
            ["../escape.bin"],
            artifact_id="bad",
            kind=ArtifactKind.WEIGHTS,
            created_at_ms=1,
            evidence_class=EvidenceClass.UNSUPPORTED,
        )
    with pytest.raises(ArtifactIntegrityError):
        build_artifact_contract(
            artifact_root,
            ["missing.bin"],
            artifact_id="missing",
            kind=ArtifactKind.WEIGHTS,
            created_at_ms=1,
            evidence_class=EvidenceClass.UNSUPPORTED,
        )
    with pytest.raises(ValidationError):
        ResearchArtifactContract(
            artifact_id="dup",
            kind=ArtifactKind.WEIGHTS,
            created_at_ms=1,
            files=(contract.files[0], contract.files[0]),
            content_sha256=contract.content_sha256,
            evidence_class=EvidenceClass.UNSUPPORTED,
        )


def test_external_policy_and_gate_proof_digests_and_tamper_rejection(
    tmp_path: Path,
) -> None:
    fixture = _promotion_fixture(tmp_path)
    artifact = fixture[1]
    eval_contract = fixture[3]
    policy = fixture[4]
    proof = fixture[5]
    policy_path = fixture[6]
    assert policy.approved is True
    assert policy.allows_kind(ArtifactKind.WEIGHTS)
    assert not policy.allows_kind(ArtifactKind.EVAL_REPORT)
    assert len(policy.policy_sha256) == 64
    loaded = ExternalPolicySnapshot.load(policy_path)
    assert loaded.model_dump(mode="json") == policy.model_dump(mode="json")
    assert loaded.verify_digest() is None
    assert proof.proof_sha256
    assert proof.candidate_artifact_sha256 == artifact.content_sha256
    proof_path = tmp_path / "proof.json"
    proof.write(proof_path)
    loaded_proof = M9ReleaseGateProof.load(proof_path)
    assert loaded_proof.model_dump(mode="json") == proof.model_dump(mode="json")

    unapproved = ExternalPolicySnapshot.create(
        policy_id="p2",
        policy_version=1,
        issued_at_ms=1,
        m9_gate_passed=False,
        approval_token="mode: 0644",
        allowed_artifact_kinds=(ArtifactKind.WEIGHTS,),
    )
    assert unapproved.approved is False
    revoked = ExternalPolicySnapshot.create(
        policy_id="p3",
        policy_version=1,
        issued_at_ms=1,
        m9_gate_passed=True,
        approval_token="approval-ok",
        allowed_artifact_kinds=(ArtifactKind.WEIGHTS,),
        revoked=True,
    )
    assert revoked.approved is False
    denied = ExternalPolicySnapshot.create(
        policy_id="p4",
        policy_version=1,
        issued_at_ms=1,
        m9_gate_passed=True,
        approval_token="denied",
        allowed_artifact_kinds=(ArtifactKind.WEIGHTS,),
    )
    assert denied.approved is False

    # Direct construction computes missing canonical digests before validation.
    direct_policy = ExternalPolicySnapshot(
        policy_id="direct-policy",
        policy_version=1,
        issued_at_ms=5,
        m9_gate_passed=True,
        approval_token="approval-direct",
        allowed_artifact_kinds=(ArtifactKind.WEIGHTS,),
        required_eval_hashes=(eval_contract.content_sha256,),
    )
    assert direct_policy.policy_sha256
    direct_policy.verify_digest()
    direct_proof = M9ReleaseGateProof(
        proof_id="direct-proof",
        release_gate_passed=True,
        candidate_artifact_sha256=artifact.content_sha256,
        evaluation_hashes=(eval_contract.content_sha256,),
        policy_sha256=direct_policy.policy_sha256,
        approval_token=direct_policy.approval_token,
        issued_at_ms=6,
    )
    assert direct_proof.proof_sha256
    direct_proof.verify_digest()

    tampered_policy = policy.model_copy(update={"approval_token": "approval-other"})
    with pytest.raises(ExternalPolicyIntegrityError):
        tampered_policy.verify_digest()
    tampered_policy_path = tmp_path / "tampered-policy.json"
    payload = json.loads(policy_path.read_text("utf-8"))
    payload["approval_token"] = "approval-other"
    tampered_policy_path.write_text(json.dumps(payload), "utf-8")
    with pytest.raises(ExternalPolicyIntegrityError):
        ExternalPolicySnapshot.load(tampered_policy_path)

    tampered_proof = proof.model_copy(update={"candidate_artifact_sha256": "c" * 64})
    with pytest.raises(ReleaseGateProofIntegrityError):
        tampered_proof.verify_digest()
    tampered_proof_path = tmp_path / "tampered-proof.json"
    proof_payload = json.loads(proof_path.read_text("utf-8"))
    proof_payload["release_gate_passed"] = False
    tampered_proof_path.write_text(json.dumps(proof_payload), "utf-8")
    with pytest.raises(ReleaseGateProofIntegrityError):
        M9ReleaseGateProof.load(tampered_proof_path)


def test_atomic_pointer_promotion_cas_ledger_and_monotonic_versions(
    tmp_path: Path,
) -> None:
    fixture = _promotion_fixture(tmp_path)
    artifact = fixture[1]
    policy = fixture[4]
    proof = fixture[5]
    service = AtomicProfilePointerService(tmp_path / "state")
    assert service.current_pointer("production") is None
    assert service.history("production") == ()
    assert service.load_ledger() == ()

    receipt = _promote(service, fixture)
    assert receipt.pointer.version == 1
    assert receipt.pointer.previous_version is None
    assert receipt.pointer.artifact_sha256 == artifact.content_sha256
    assert receipt.pointer.policy_sha256 == policy.policy_sha256
    assert receipt.pointer.gate_proof_sha256 == proof.proof_sha256
    assert receipt.ledger_sequence == 1
    assert receipt.atomic_replace_completed is True
    assert receipt.temp_files_cleaned is True
    pointer_one = service.current_pointer("production")
    assert pointer_one == receipt.pointer
    assert pointer_one is not None

    ledger_bytes_before = service.ledger_path.read_bytes()
    second = _promote(service, fixture, expected_old_pointer=pointer_one)
    assert second.pointer.version == 2
    assert second.pointer.previous_version == 1
    assert second.ledger_sequence == 2
    ledger_bytes_after = service.ledger_path.read_bytes()
    assert ledger_bytes_after.startswith(ledger_bytes_before)
    assert service.pointer_at_version("production", 1) == pointer_one
    assert service.pointer_at_version("production", 2) == second.pointer
    assert [p.version for p in service.history("production")] == [1, 2]
    entries = service.load_ledger()
    assert [entry.sequence for entry in entries] == [1, 2]
    assert entries[1].pointer == second.pointer

    with pytest.raises(PointerConflictError):
        _promote(service, fixture, expected_old_pointer=None)
    with pytest.raises(PointerConflictError):
        _promote(service, fixture, expected_old_pointer=pointer_one)
    other_profile_pointer = pointer_one.model_copy(update={"profile_name": "staging"})
    with pytest.raises(PointerConflictError):
        _promote(service, fixture, expected_old_pointer=other_profile_pointer)

    # Promoting a previous artifact again is a new monotonic version (rollback path).
    third = _promote(service, fixture, expected_old_pointer=second.pointer)
    assert third.pointer.version == 3
    assert [p.version for p in service.history("production")] == [1, 2, 3]
    assert third.ledger_sequence == 3
    staging = _promote(
        service,
        fixture,
        profile_name="staging",
        expected_old_pointer=None,
    )
    assert staging.pointer.version == 1
    assert staging.ledger_sequence == 4
    assert len(service.history("staging")) == 1
    assert len(service.history("production")) == 3

    with pytest.raises(ExternalPolicyError):
        _promote(service, fixture, profile_name="Bad Name")


def test_concurrent_promotions_serialize_with_one_cas_winner(tmp_path: Path) -> None:
    fixture = _promotion_fixture(tmp_path)
    service = AtomicProfilePointerService(tmp_path / "state")
    barrier = threading.Barrier(2)
    results: list[object] = []

    def worker() -> None:
        barrier.wait(timeout=2.0)
        try:
            results.append(_promote(service, fixture))
        except PointerPromotionError as exc:
            results.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)
    assert len(results) == 2
    successes = [r for r in results if not isinstance(r, Exception)]
    conflicts = [r for r in results if isinstance(r, PointerConflictError)]
    assert len(successes) == 1
    assert len(conflicts) == 1
    assert service.current_pointer("production").version == 1  # type: ignore[union-attr]
    assert len(service.load_ledger()) == 1


def test_gate_policy_and_artifact_verification_fail_closed(tmp_path: Path) -> None:
    fixture = _promotion_fixture(tmp_path)
    artifact_root = fixture[0]
    artifact = fixture[1]
    eval_root = fixture[2]
    eval_contract = fixture[3]
    policy = fixture[4]
    proof = fixture[5]
    service = AtomicProfilePointerService(tmp_path / "state")

    # Tampered artifact file.
    artifact_file = artifact_root / "weights.bin"
    original_bytes = artifact_file.read_bytes()
    artifact_file.write_bytes(b"tampered weights")
    with pytest.raises(ArtifactVerificationError) as exc_info:
        _promote(service, fixture)
    assert isinstance(exc_info.value, PointerPromotionError)
    assert service.current_pointer("production") is None
    assert service.load_ledger() == ()
    artifact_file.write_bytes(original_bytes)

    # Tampered evaluation file.
    eval_file = eval_root / "report.json"
    original_eval = eval_file.read_bytes()
    eval_file.write_bytes(b'{"verified_completion": 0.0}')
    with pytest.raises(ArtifactVerificationError):
        _promote(service, fixture)
    eval_file.write_bytes(original_eval)

    # Missing required evaluation artifact entirely.
    with pytest.raises(ReleaseGateError):
        _promote(service, fixture, evaluation_artifacts=[])

    # Evaluation artifact wrong kind rejected.
    wrong_kind_eval = _write_artifact(
        tmp_path / "wrong-eval",
        "probe",
        b'{"probe": true}',
        kind=ArtifactKind.CIRCUIT_PROBE_REPORT,
    )
    with pytest.raises(ArtifactVerificationError):
        _promote(
            service,
            fixture,
            evaluation_artifacts=[
                (wrong_kind_eval, tmp_path / "wrong-eval" / "probe")
            ],
        )

    # Failed release gate, candidate mismatch, hash omissions, token mismatch.
    failed_proof = M9ReleaseGateProof.create(
        proof_id="failed-gate",
        release_gate_passed=False,
        candidate_artifact_sha256=artifact.content_sha256,
        evaluation_hashes=(eval_contract.content_sha256,),
        policy=policy,
        approval_token=policy.approval_token,
        issued_at_ms=1,
    )
    with pytest.raises(ReleaseGateError):
        _promote(service, fixture, gate_proof=failed_proof)
    bad_candidate_proof = M9ReleaseGateProof.create(
        proof_id="bad-candidate",
        release_gate_passed=True,
        candidate_artifact_sha256="d" * 64,
        evaluation_hashes=(eval_contract.content_sha256,),
        policy=policy,
        approval_token=policy.approval_token,
        issued_at_ms=1,
    )
    with pytest.raises(ReleaseGateError):
        _promote(service, fixture, gate_proof=bad_candidate_proof)
    missing_eval_proof = M9ReleaseGateProof.create(
        proof_id="missing-evals",
        release_gate_passed=True,
        candidate_artifact_sha256=artifact.content_sha256,
        evaluation_hashes=(),
        policy=policy,
        approval_token=policy.approval_token,
        issued_at_ms=1,
    )
    with pytest.raises(ReleaseGateError):
        _promote(service, fixture, gate_proof=missing_eval_proof)
    unverified_eval_proof = M9ReleaseGateProof.create(
        proof_id="unverified-eval",
        release_gate_passed=True,
        candidate_artifact_sha256=artifact.content_sha256,
        evaluation_hashes=(eval_contract.content_sha256, "e" * 64),
        policy=policy,
        approval_token=policy.approval_token,
        issued_at_ms=1,
    )
    with pytest.raises(ReleaseGateError):
        _promote(service, fixture, gate_proof=unverified_eval_proof)
    bad_token_proof = M9ReleaseGateProof.create(
        proof_id="bad-token",
        release_gate_passed=True,
        candidate_artifact_sha256=artifact.content_sha256,
        evaluation_hashes=(eval_contract.content_sha256,),
        policy=policy,
        approval_token="approval-wrong",
        issued_at_ms=1,
    )
    with pytest.raises(ReleaseGateError):
        _promote(service, fixture, gate_proof=bad_token_proof)
    tampered_proof = proof.model_copy(update={"candidate_artifact_sha256": "f" * 64})
    with pytest.raises(ReleaseGateError):
        _promote(service, fixture, gate_proof=tampered_proof)

    # Unapproved/revoked/unallowed/tampered policy and mismatched policy file.
    unapproved = ExternalPolicySnapshot.create(
        policy_id="unapproved",
        policy_version=1,
        issued_at_ms=1,
        m9_gate_passed=False,
        approval_token="approval-token-abc",
        allowed_artifact_kinds=(ArtifactKind.WEIGHTS,),
        required_eval_hashes=(eval_contract.content_sha256,),
    )
    unapproved_proof = M9ReleaseGateProof.create(
        proof_id="unapproved-proof",
        release_gate_passed=True,
        candidate_artifact_sha256=artifact.content_sha256,
        evaluation_hashes=(eval_contract.content_sha256,),
        policy=unapproved,
        approval_token=unapproved.approval_token,
        issued_at_ms=1,
    )
    with pytest.raises(ExternalPolicyError):
        _promote(
            service,
            fixture,
            policy=unapproved,
            gate_proof=unapproved_proof,
            policy_path=None,
        )
    revoked = ExternalPolicySnapshot.create(
        policy_id="revoked",
        policy_version=2,
        issued_at_ms=1,
        m9_gate_passed=True,
        approval_token="approval-token-abc",
        allowed_artifact_kinds=(ArtifactKind.WEIGHTS,),
        required_eval_hashes=(eval_contract.content_sha256,),
        revoked=True,
    )
    revoked_proof = M9ReleaseGateProof.create(
        proof_id="revoked-proof",
        release_gate_passed=True,
        candidate_artifact_sha256=artifact.content_sha256,
        evaluation_hashes=(eval_contract.content_sha256,),
        policy=revoked,
        approval_token=revoked.approval_token,
        issued_at_ms=1,
    )
    with pytest.raises(ExternalPolicyError):
        _promote(service, fixture, policy=revoked, gate_proof=revoked_proof, policy_path=None)
    not_allowed = ExternalPolicySnapshot.create(
        policy_id="not-allowed",
        policy_version=1,
        issued_at_ms=1,
        m9_gate_passed=True,
        approval_token="approval-token-abc",
        allowed_artifact_kinds=(ArtifactKind.PROFILE_BUNDLE,),
        required_eval_hashes=(eval_contract.content_sha256,),
    )
    not_allowed_proof = M9ReleaseGateProof.create(
        proof_id="not-allowed-proof",
        release_gate_passed=True,
        candidate_artifact_sha256=artifact.content_sha256,
        evaluation_hashes=(eval_contract.content_sha256,),
        policy=not_allowed,
        approval_token=not_allowed.approval_token,
        issued_at_ms=1,
    )
    with pytest.raises(ExternalPolicyError):
        _promote(
            service,
            fixture,
            policy=not_allowed,
            gate_proof=not_allowed_proof,
            policy_path=None,
        )
    # Model-copy bypasses pydantic validation but fails the digest check in-service.
    tampered_policy = policy.model_copy(update={"revoked": True})
    with pytest.raises(ExternalPolicyError):
        _promote(
            service,
            fixture,
            policy=tampered_policy,
            gate_proof=proof,
            policy_path=None,
        )
    mismatch_policy = ExternalPolicySnapshot.create(
        policy_id="mismatch",
        policy_version=9,
        issued_at_ms=1,
        m9_gate_passed=True,
        approval_token="approval-token-abc",
        allowed_artifact_kinds=(ArtifactKind.WEIGHTS,),
        required_eval_hashes=(eval_contract.content_sha256,),
    )
    mismatch_policy_path = tmp_path / "other-policy.json"
    mismatch_policy.write(mismatch_policy_path)
    with pytest.raises(ExternalPolicyError):
        _promote(service, fixture, policy_path=mismatch_policy_path)

    # Nothing was promoted through any failed path.
    assert service.current_pointer("production") is None
    assert service.load_ledger() == ()


@pytest.mark.parametrize("stage", ["after_verify", "after_temp_write", "before_replace"])
def test_cancellation_failure_injection_leaves_pointer_untouched_and_cleans_temp(
    tmp_path: Path, stage: str
) -> None:
    fixture = _promotion_fixture(tmp_path)
    service = AtomicProfilePointerService(tmp_path / "state")
    first = _promote(service, fixture)
    pointer_file = service.pointers_dir / "production.pointer.json"
    pointer_bytes_before = pointer_file.read_bytes()
    ledger_bytes_before = service.ledger_path.read_bytes()

    seen_stages: list[str] = []

    def injector(name: str) -> None:
        seen_stages.append(name)
        if name == stage:
            raise RuntimeError(f"simulated cancellation at {name}")

    with pytest.raises(PointerWriteError) as exc_info:
        _promote(
            service,
            fixture,
            expected_old_pointer=first.pointer,
            failure_injector=injector,
        )
    assert stage in seen_stages
    assert exc_info.value.stage == stage
    assert pointer_file.read_bytes() == pointer_bytes_before
    assert service.current_pointer("production").version == 1  # type: ignore[union-attr]
    assert service.ledger_path.read_bytes() == ledger_bytes_before
    assert list(service.pointers_dir.glob(".*.tmp")) == []
    assert [p.name for p in service.pointers_dir.iterdir()] == ["production.pointer.json"]

    retry = _promote(
        service,
        fixture,
        expected_old_pointer=first.pointer,
    )
    assert retry.pointer.version == 2
    assert retry.ledger_sequence == 2


def test_pointer_and_ledger_corruption_fail_closed(tmp_path: Path) -> None:
    fixture = _promotion_fixture(tmp_path)
    service = AtomicProfilePointerService(tmp_path / "state")
    _promote(service, fixture)
    pointer_file = service.pointers_dir / "production.pointer.json"
    original_pointer_text = pointer_file.read_text("utf-8")
    pointer_file.write_text("{not-json", encoding="utf-8")
    with pytest.raises(PointerIntegrityError):
        service.current_pointer("production")
    with pytest.raises(PointerIntegrityError):
        _promote(service, fixture, expected_old_pointer=None)
    pointer_file.write_text(original_pointer_text, encoding="utf-8")

    original_ledger = service.ledger_path.read_text("utf-8")
    service.ledger_path.write_text(original_ledger + "{bad json}\n", encoding="utf-8")
    with pytest.raises(PointerIntegrityError):
        service.load_ledger()
    service.ledger_path.write_text(original_ledger, encoding="utf-8")

    # Non-monotonic sequence in ledger is rejected.
    entry = json.loads(original_ledger.splitlines()[0])
    entry["sequence"] = 0
    service.ledger_path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    with pytest.raises(PointerIntegrityError):
        service.load_ledger()


def test_pointer_service_does_not_allow_profile_pointer_tamper_bypass(tmp_path: Path) -> None:
    fixture = _promotion_fixture(tmp_path)
    service = AtomicProfilePointerService(tmp_path / "state")
    first = _promote(service, fixture)
    # Rebuilding the pointer object with a different version fails digest validation.
    tampered = first.pointer.model_copy(update={"version": 5})
    with pytest.raises(ValidationError):
        type(first.pointer).model_validate(tampered.model_dump(mode="json"))
    # A pointer for a different profile cannot satisfy CAS for production.
    bad_expected = first.pointer.model_copy(update={"profile_name": "candidate"})
    with pytest.raises(PointerConflictError):
        _promote(service, fixture, expected_old_pointer=bad_expected)
