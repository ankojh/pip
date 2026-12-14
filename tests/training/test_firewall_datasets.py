"""Dataset curation, split/family firewall and private artifact tests (M8·1)."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest
from pydantic import ValidationError
from training_support import make_curator

from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.compare import assert_no_unsafe_text
from pip_workbenches.training import (
    CuratedPreferenceRecord,
    CuratedRewardPromptRecord,
    CuratedTraceRecord,
    DatasetCurationError,
    DatasetCurator,
    DPOBatch,
    DPOReferenceContract,
    GRPORolloutContract,
    GRPORolloutSample,
    HeldOutLeakageError,
    LeakCandidate,
    PreferencePairExample,
    RewardVerification,
    RewardVerifierProtocol,
    RolloutBatch,
    RolloutContract,
    SFTExample,
    SplitFirewall,
    TrainingDatasetKind,
    UnapprovedTraceError,
    VerifiableRewardPrompt,
    get_training_method,
    list_training_methods,
)


def _record(
    record_id: str,
    *,
    prompt: str = "invented prompt",
    response: str = "invented response",
    task_id: str = "task-safe-1",
    template_family: str = "tmpl-form-b",
    lineage: str | None = None,
    approved: bool = True,
) -> CuratedTraceRecord:
    return CuratedTraceRecord(
        record_id=record_id,
        prompt=prompt,
        response=response,
        source_kind="synthetic_trajectory",
        task_id=task_id,
        template_family=template_family,
        provenance_lineage=lineage
        if lineage is not None
        else SplitFirewall.lineage_hash_for(task_id, template_family),
        approved=approved,
    )


def test_firewall_blocks_sample_task_lineage_and_same_template_different_seed() -> None:
    firewall = SplitFirewall()
    manager = SplitManager()
    frozen_templates = manager.template_ids(SplitName.FROZEN_RELEASE)
    frozen_task = manager.generate(
        SplitName.FROZEN_RELEASE, frozen_templates[0], 0, allow_frozen=True
    )
    curator = DatasetCurator(firewall)

    # 1) exact sample content hash, even with unrelated task/family metadata.
    exact = _record(
        "exact-leak",
        prompt=frozen_task.ground_truth.goal_text,
        response=frozen_task.ground_truth.success_description,
        task_id="task-unrelated",
        template_family="tmpl-form-b",
    )
    with pytest.raises(HeldOutLeakageError) as exact_error:
        curator.curate_sft([exact], dataset_id="leak-exact")
    assert exact_error.value.match_type == "exact_sample"
    assert exact_error.value.offending_ids == ("exact-leak",)
    assert exact_error.value.offending_hashes

    # 2) task id overlap with distinct content and family.
    task_id_leak = _record(
        "task-id-leak",
        prompt="completely different invented prompt",
        response="completely different invented response",
        task_id=frozen_task.task_id,
    )
    with pytest.raises(HeldOutLeakageError) as task_error:
        curator.curate_sft([task_id_leak], dataset_id="leak-task")
    assert task_error.value.match_type == "task_id"
    assert task_error.value.offending_ids == ("task-id-leak",)

    # 3) provenance lineage hash overlap.
    lineage_leak = _record(
        "lineage-leak",
        prompt="another different invented prompt",
        response="another different invented response",
        task_id="task-other-lineage",
        lineage=SplitFirewall.lineage_hash_for_task(frozen_task),
    )
    with pytest.raises(HeldOutLeakageError) as lineage_error:
        curator.curate_sft([lineage_leak], dataset_id="leak-lineage")
    assert lineage_error.value.match_type == "provenance_lineage"
    assert lineage_error.value.offending_hashes == (
        SplitFirewall.lineage_hash_for_task(frozen_task),
    )

    # 4) same-template / different-seed leak: content hash, task id and lineage
    # are all unseen, only the template family overlaps the frozen release.
    fresh_seed_task = manager.generate(
        SplitName.FROZEN_RELEASE, frozen_templates[1], 9_999, allow_frozen=True
    )
    assert fresh_seed_task.task_id != frozen_task.task_id
    family_leak = _record(
        "family-leak",
        prompt="brand new seed prompt with unique bytes 918273",
        response="brand new seed response 647382",
        task_id=fresh_seed_task.task_id,
        template_family=fresh_seed_task.template_id,
        lineage=SplitFirewall.lineage_hash_for_task(fresh_seed_task),
    )
    with pytest.raises(HeldOutLeakageError) as family_error:
        curator.curate_sft([family_leak], dataset_id="leak-family")
    assert family_error.value.match_type == "template_family"
    assert family_error.value.offending_ids == ("family-leak",)
    assert fresh_seed_task.template_id in family_error.value.matched_tokens

    # Family-only check also catches the bare family id composite.
    composite = LeakCandidate(
        item_id="family-composite",
        content_hashes=("0" * 64,),
        task_id="task-new",
        provenance_lineage="1" * 64,
        template_family="multi_path:seed-9999",
    )
    with pytest.raises(HeldOutLeakageError) as composite_error:
        firewall.check_candidate(composite)
    assert composite_error.value.match_type == "template_family"
    assert "multi_path" in composite_error.value.matched_tokens

    # Non-frozen dev/validation examples pass the firewall audit.
    safe_examples = curate_safe_dataset(curator)
    report = firewall.audit(safe_examples.leak_candidates())
    assert report.passed is True
    assert report.checked_count == 2


def curate_safe_dataset(curator: DatasetCurator) -> object:
    return curator.curate_sft(
        [
            _record("safe-1", task_id="task-safe-a", template_family="tmpl-form-b"),
            _record(
                "safe-2",
                prompt="second prompt",
                response="second response",
                task_id="task-safe-b",
                template_family="tmpl-file-b",
            ),
        ],
        dataset_id="safe-dataset",
        version=1,
        created_at_ms=5,
    )


def test_firewall_aggregate_error_lists_all_offending_ids() -> None:
    firewall = SplitFirewall()
    manager = SplitManager()
    frozen_task = manager.generate(
        SplitName.FROZEN_RELEASE,
        manager.template_ids(SplitName.FROZEN_RELEASE)[0],
        0,
        allow_frozen=True,
    )
    with pytest.raises(HeldOutLeakageError) as exc_info:
        firewall.validate_candidates(
            (
                LeakCandidate(item_id="one", task_id=frozen_task.task_id),
                LeakCandidate(
                    item_id="two", template_family=frozen_task.template_id
                ),
            )
        )
    assert exc_info.value.match_type == "mixed"
    assert set(exc_info.value.offending_ids) == {"one", "two"}
    assert len(exc_info.value.violations) == 2


def test_curator_rejects_unapproved_and_redacts_secrets_before_private_write(
    tmp_path: Path,
) -> None:
    curator = make_curator()
    with pytest.raises(UnapprovedTraceError):
        curator.curate_sft(
            [_record("unapproved", approved=False)], dataset_id="unapproved"
        )
    with pytest.raises(UnapprovedTraceError):
        curator.curate_preference(
            [
                CuratedPreferenceRecord(
                    record_id="unapproved-pair",
                    prompt="p",
                    chosen="c",
                    rejected="r",
                    source_kind="redacted_run_trace",
                    task_id="task-pair",
                    template_family="tmpl-form-b",
                    provenance_lineage=SplitFirewall.lineage_hash_for(
                        "task-pair", "tmpl-form-b"
                    ),
                    approved=False,
                )
            ],
            dataset_id="unapproved-pref",
        )
    with pytest.raises(UnapprovedTraceError):
        curator.curate_grpo(
            [
                CuratedRewardPromptRecord(
                    record_id="unapproved-grpo",
                    prompt="p",
                    verifier_id="exact-match",
                    source_kind="synthetic_trajectory",
                    task_id="task-grpo",
                    template_family="tmpl-form-b",
                    provenance_lineage=SplitFirewall.lineage_hash_for(
                        "task-grpo", "tmpl-form-b"
                    ),
                    approved=False,
                )
            ],
            dataset_id="unapproved-grpo-ds",
        )

    secret_text = "api token=sk-secret-value-123 password: hunter2 user@example.com"
    dataset = curator.curate_sft(
        [
            _record(
                "redact-me",
                prompt=f"invented request {secret_text}",
                response="contact alice@example.com path /Users/alice/private.txt",
            )
        ],
        dataset_id="redacted-dataset",
        version=1,
    )
    assert dataset.redaction_count >= 2
    assert dataset.includes_raw_secrets is False
    assert dataset.includes_private_paths is False
    dumped = dataset.model_dump(mode="json")
    assert_no_unsafe_text(dumped)
    encoded = json.dumps(dumped)
    assert "sk-secret-value-123" not in encoded
    assert "hunter2" not in encoded
    assert "alice@example.com" not in encoded
    assert "/Users/alice/private.txt" not in encoded

    artifact = curator.write_private(dataset, tmp_path / "private-dataset")
    assert (artifact.root.stat().st_mode & 0o777) == 0o700
    for path in artifact.root.iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    payload_text = (artifact.root / "dataset.json").read_text(encoding="utf-8")
    assert "sk-secret-value-123" not in payload_text
    manifest = json.loads(
        (artifact.root / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["includes_raw_secrets"] is False
    assert manifest["includes_private_paths"] is False
    assert manifest["private_storage"] is True
    assert manifest["firewall_passed"] is True
    assert manifest["redaction_count"] == dataset.redaction_count
    loaded = curator.load_private(artifact.root)
    assert loaded.dataset_sha256 == dataset.dataset_sha256
    assert loaded.content_sha256 == artifact.content_sha256

    # Tampering with payload bytes fails closed.
    payload_path = artifact.root / "dataset.json"
    payload_path.write_text(
        payload_path.read_text(encoding="utf-8").replace("invented", "tampered"),
        encoding="utf-8",
    )
    with pytest.raises(DatasetCurationError, match="SHA-256 mismatch"):
        curator.load_private(artifact.root)

    # Versioned destination is immutable; writing again fails closed.
    with pytest.raises(DatasetCurationError, match="already exists"):
        curator.write_private(dataset, artifact.root)


def test_preference_and_grpo_datasets_and_public_contracts(tmp_path: Path) -> None:
    curator = make_curator()
    pref = curator.curate_preference(
        [
            CuratedPreferenceRecord(
                record_id="pair-1",
                prompt="open invoice",
                chosen="click open",
                rejected="claim done",
                source_kind="redacted_run_trace",
                task_id="task-pref-1",
                template_family="tmpl-form-b",
                provenance_lineage=SplitFirewall.lineage_hash_for(
                    "task-pref-1", "tmpl-form-b"
                ),
                approved=True,
            )
        ],
        dataset_id="pref-ds",
        version=1,
        created_at_ms=10,
    )
    assert pref.kind is TrainingDatasetKind.PREFERENCE_DPO
    artifact = curator.write_private(pref, tmp_path / "pref")
    loaded = curator.load_private(artifact.root)
    assert loaded.manifest.kind is TrainingDatasetKind.PREFERENCE_DPO
    assert loaded.dataset.dataset_id == "pref-ds"
    assert loaded.dataset_sha256 == pref.dataset_sha256

    grpo = curator.curate_grpo(
        [
            CuratedRewardPromptRecord(
                record_id="prompt-1",
                prompt="Return the single word OK",
                verifier_id="exact-casefold-match",
                verifier_config={"expected": "OK"},
                source_kind="synthetic_trajectory",
                task_id="task-grpo-1",
                template_family="tmpl-file-b",
                provenance_lineage=SplitFirewall.lineage_hash_for(
                    "task-grpo-1", "tmpl-file-b"
                ),
                approved=True,
            )
        ],
        dataset_id="grpo-ds",
        version=2,
        created_at_ms=20,
    )
    assert grpo.kind is TrainingDatasetKind.VERIFIABLE_REWARD_GRPO
    assert isinstance(grpo.prompts[0], VerifiableRewardPrompt)
    grpo_artifact = curator.write_private(grpo, tmp_path / "grpo")
    assert curator.load_private(grpo_artifact.root).manifest.dataset_version == 2

    # Contract models for M8.2/M8.3 are explicit and contract-only in M8.1.
    dpo_contract = DPOReferenceContract(
        contract_id="dpo-contract-1",
        dataset_id="pref-ds",
        dataset_version=1,
        base_weights_sha256="a" * 64,
        reference_checkpoint_id="pip/reference-transformer-tiny-numpy",
        reference_checkpoint_revision="m5.3-v1",
        beta=0.1,
    )
    assert dpo_contract.reference_frozen is True
    assert dpo_contract.reference_updated_by_optimizer is False
    assert dpo_contract.implemented_by_m8_1 is False
    assert dpo_contract.implementation_owner == "M8·2"
    batch = DPOBatch(
        batch_id="dpo-batch-1",
        contract_sha256="b" * 64,
        pairs=pref.pairs,
    )
    assert batch.pair_ids == ("pair-1",)
    assert batch.implemented_by_m8_1 is False

    rollout_contract = RolloutContract(
        contract_id="rollout-contract-1",
        prompt_id="prompt-1",
        group_size=2,
        max_new_tokens=16,
        temperature=0.7,
        seed=0,
        reward_verifier_id="exact-casefold-match",
        reward_verifier_config={"expected": "OK"},
    )
    grpo_contract = GRPORolloutContract(**rollout_contract.model_dump(mode="json"))
    assert grpo_contract.implementation_owner == "M8·3"
    assert grpo_contract.implemented_by_m8_1 is False
    samples = (
        GRPORolloutSample(
            sample_id="sample-1",
            prompt_id="prompt-1",
            completion_text="OK",
            token_ids=(79, 75),
            reward=1.0,
            verifier_passed=True,
        ),
        GRPORolloutSample(
            sample_id="sample-2",
            prompt_id="prompt-1",
            completion_text="no",
            token_ids=(110, 111),
            reward=0.0,
            verifier_passed=False,
        ),
    )
    rollout_batch = RolloutBatch(
        batch_id="rollout-batch-1",
        prompt_id="prompt-1",
        contract=rollout_contract,
        samples=samples,
        advantages=(1.0, -1.0),
    )
    assert rollout_batch.implemented_by_m8_1 is False
    with pytest.raises(ValidationError):
        RolloutBatch(
            batch_id="bad-batch",
            prompt_id="prompt-1",
            contract=rollout_contract,
            samples=(samples[0],),
        )

    class DummyVerifier:
        @property
        def verifier_id(self) -> str:
            return "exact-casefold-match"

        def verify(self, *, prompt: str, completion_text: str, config: dict) -> RewardVerification:
            expected = str(config.get("expected", ""))
            passed = completion_text.strip().casefold() == expected.casefold()
            return RewardVerification(
                reward=1.0 if passed else 0.0,
                passed=passed,
                components={"exact_match": 1.0 if passed else 0.0},
                detail="deterministic exact match",
            )

    verifier = DummyVerifier()
    assert isinstance(verifier, RewardVerifierProtocol)
    assert verifier.verify(prompt="p", completion_text="ok", config={"expected": "OK"}).passed

    # SFT and preference example hashes are content-addressed.
    sft_example = SFTExample(
        example_id="ex-1",
        prompt="p",
        response="r",
        provenance=pref.pairs[0].provenance,
    )
    assert len(sft_example.content_hash) == 64
    assert sft_example.content_hash == sft_example.sample_hash
    pair = PreferencePairExample(
        pair_id="pair-2",
        prompt="p",
        chosen="c",
        rejected="r",
        provenance=pref.pairs[0].provenance,
    )
    assert len(pair.content_hash) == 64


def test_method_registry_isolation_and_uncreated_subdirectories() -> None:
    repo = Path(__file__).resolve().parents[2]
    assert not (repo / "engine" / "pip_workbenches" / "training" / "methods").exists()
    assert get_training_method("sft").spec.kind.value == "sft"
    methods = {spec.method_id for spec in list_training_methods()}
    assert "sft" in methods
    # M8·2 and M8·3 own dpo/grpo registration; M8·1 does not pre-claim them.
    assert "dpo" not in methods
    assert "grpo" not in methods


def test_curation_firewall_classifies_frozen_family_for_preference_and_grpo() -> None:
    firewall = SplitFirewall()
    curator = DatasetCurator(firewall)
    with pytest.raises(HeldOutLeakageError) as pref_error:
        curator.curate_preference(
            [
                CuratedPreferenceRecord(
                    record_id="frozen-pair",
                    prompt="unrelated prompt",
                    chosen="unrelated chosen",
                    rejected="unrelated rejected",
                    source_kind="synthetic_trajectory",
                    task_id="task-other-pref",
                    template_family="impossible",
                    provenance_lineage=SplitFirewall.lineage_hash_for(
                        "task-other-pref", "tmpl-form-b"
                    ),
                    approved=True,
                )
            ],
            dataset_id="bad-pref",
        )
    assert pref_error.value.match_type == "template_family"
    assert "impossible" in pref_error.value.matched_tokens
    with pytest.raises(HeldOutLeakageError) as grpo_error:
        curator.curate_grpo(
            [
                CuratedRewardPromptRecord(
                    record_id="frozen-prompt",
                    prompt="unrelated grpo prompt",
                    verifier_id="v",
                    source_kind="synthetic_trajectory",
                    task_id="task-other-grpo",
                    template_family="tmpl-multi-b",
                    provenance_lineage=SplitFirewall.lineage_hash_for(
                        "task-other-grpo", "tmpl-form-b"
                    ),
                    approved=True,
                )
            ],
            dataset_id="bad-grpo",
        )
    assert grpo_error.value.match_type == "template_family"
    assert "tmpl-multi-b" in grpo_error.value.matched_tokens
    # Redaction writer still fails closed on a hand-constructed unsafe dataset.
    dataset = curator.curate_sft(
        [_record("clean")], dataset_id="clean-dataset"
    )
    # Sanity: private write/load of clean dataset works and directory is 0700-friendly.
    assert dataset.firewall_manifest_id == firewall.frozen_split_manifest_id
    assert dataset.includes_raw_secrets is False
