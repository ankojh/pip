"""Held-out validation and delegated profile promotion/rollback (M8·1).

Held-out validation runs only on the M0·2 ``sandbox_validation`` split (never
``frozen_release``) and produces a self-verifying eval-report artifact plus an
honest metric comparison. It **never** grants live promotion: optional profile
promotion still requires an external policy snapshot and an M9 release-gate
proof, and delegates exclusively to M5·3 :class:`AtomicProfilePointerService`.
One-click rollback re-promotes the previous version's verified artifact as a
new monotonic pointer version through the same M5·3 service, preserving the
append-only audit ledger.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.compare.redaction import assert_no_unsafe_text, sanitize_text
from pip_workbenches.session.artifacts import (
    ArtifactKind,
    ExternalPolicySnapshot,
    M9ReleaseGateProof,
    ResearchArtifactContract,
    build_artifact_contract,
)
from pip_workbenches.session.identity import EvidenceClass
from pip_workbenches.session.pointer_service import (
    AtomicProfilePointerService,
    ProfilePointer,
)
from pip_workbenches.session.reference_backend import ReferenceTransformer
from pip_workbenches.training.datasets import (
    DatasetProvenance,
    SFTDataset,
    SFTExample,
)
from pip_workbenches.training.errors import (
    HeldOutValidationRequiredError,
    TrainingError,
    TrainingPromotionError,
)
from pip_workbenches.training.firewall import SplitFirewall, default_split_firewall
from pip_workbenches.training.sft import (
    SFT_LOSS_DEFINITION,
    collate_sft_examples,
    compute_masked_cross_entropy_loss,
    tokenize_sft_example,
)
from pip_workbenches.weights.checkpoint_manager import CheckpointArtifact

HELD_OUT_VALIDATION_SCHEMA_VERSION: Final[Literal["m8.1.held_out_validation.v1"]] = (
    "m8.1.held_out_validation.v1"
)
PROMOTION_RECORD_SCHEMA_VERSION: Final[
    Literal["m8.1.training_promotion_record.v1"]
] = "m8.1.training_promotion_record.v1"
JOURNAL_ENTRY_SCHEMA_VERSION: Final[Literal["m8.1.training_promotion_journal.v1"]] = (
    "m8.1.training_promotion_journal.v1"
)
VALIDATION_REPORT_FILENAME = "validation_report.json"


def build_validation_sft_dataset(
    *,
    split_manager: SplitManager | None = None,
    version: int = 1,
    created_at_ms: int = 0,
    seed: int = 0,
    max_seq_len: int = 128,
) -> SFTDataset:
    """Build a deterministic SFT validation dataset from M0·2 sandbox_validation.

    Prompts are the operator-visible goals of sandbox_validation tasks; the
    synthetic supervised response is the short target ``"ok"`` so validation
    fits the default reference context without silently truncating any sample.
    Tasks whose chat-templated goal exceeds ``max_seq_len`` are skipped, never
    truncated.
    """

    manager = split_manager if split_manager is not None else SplitManager()
    firewall = SplitFirewall(manager)
    examples: list[SFTExample] = []
    redaction_count = 0
    for template_id in sorted(manager.template_ids(SplitName.SANDBOX_VALIDATION)):
        task = manager.generate(
            SplitName.SANDBOX_VALIDATION, template_id, seed, allow_frozen=False
        )
        prompt, prompt_hits = sanitize_text(task.ground_truth.goal_text)
        response, response_hits = sanitize_text("ok")
        redaction_count += prompt_hits + response_hits
        if not prompt.strip() or not response.strip():
            raise TrainingError(
                f"validation task {task.task_id!r} produced an empty sanitized sample"
            )
        example = SFTExample(
            example_id=f"val-{task.task_id}"[:180],
            prompt=prompt,
            response=response,
            provenance=DatasetProvenance(
                source_kind="m0_2_validation_split",
                source_id=task.task_id,
                task_id=task.task_id,
                template_family=task.template_id,
                provenance_lineage=firewall.lineage_hash_for_task(task),
                approved=True,
                redaction_applied=True,
                notes="synthetic M0·2 sandbox_validation split sample",
            ),
        )
        try:
            tokenize_sft_example(example, max_seq_len=max_seq_len)
        except TrainingError:
            continue
        examples.append(example)
    if not examples:
        raise TrainingError(
            f"no sandbox_validation task fits max_seq_len {max_seq_len} for "
            "held-out validation"
        )
    dataset = SFTDataset(
        dataset_id="m0.2-sandbox-validation",
        version=version,
        created_at_ms=created_at_ms,
        examples=tuple(examples),
        firewall_manifest_id=firewall.frozen_split_manifest_id,
        redaction_count=redaction_count,
    )
    firewall.validate_candidates(dataset.leak_candidates())
    return dataset


class HeldOutValidationReport(StrictModel):
    """Immutable held-out validation result; never a live-promotion grant."""

    schema_version: Literal["m8.1.held_out_validation.v1"] = (
        HELD_OUT_VALIDATION_SCHEMA_VERSION
    )
    report_id: str = Field(min_length=1, max_length=200)
    artifact_id: str = Field(min_length=1, max_length=200)
    artifact_content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_name: Literal["sandbox_validation"] = "sandbox_validation"
    split_manifest_id: str = Field(min_length=1, max_length=128)
    validation_dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    examples_evaluated: int = Field(ge=1)
    supervised_tokens_evaluated: int = Field(ge=1)
    baseline_mean_loss: float
    candidate_mean_loss: float
    delta_loss: float
    improved: bool
    passed: bool
    firewall_passed: Literal[True] = True
    never_used_frozen_release: Literal[True] = True
    grants_live_promotion: Literal[False] = False
    requires_m9_release_gate: Literal[True] = True
    requires_external_policy: Literal[True] = True
    evidence_class: str = Field(min_length=1, max_length=80)
    loss_definition: str = SFT_LOSS_DEFINITION
    detail: str = Field(min_length=1, max_length=1_000)


@dataclass(frozen=True)
class HeldOutValidationOutcome:
    """Report plus the verifiable M5·3 evaluation artifact written to disk."""

    report: HeldOutValidationReport
    evaluation_contract: ResearchArtifactContract
    evaluation_root: Path


def _mean_masked_loss(
    backend: ReferenceTransformer,
    dataset: SFTDataset,
) -> tuple[float, int, int]:
    total_loss = 0.0
    total_tokens = 0
    max_seq_len = backend.config.max_seq_len
    for example in dataset.examples:
        tokenized = tokenize_sft_example(example, max_seq_len=max_seq_len)
        batch = collate_sft_examples((tokenized,))
        loss = compute_masked_cross_entropy_loss(backend, batch)
        total_loss += loss * batch.active_token_count
        total_tokens += batch.active_token_count
    if total_tokens == 0:
        raise TrainingError("held-out validation evaluated zero supervised tokens")
    return total_loss / total_tokens, total_tokens, len(dataset.examples)


def run_held_out_validation(
    *,
    artifact: CheckpointArtifact,
    base_artifact: CheckpointArtifact,
    validation_dataset: SFTDataset | None = None,
    evaluation_root: Path | str,
    created_at_ms: int = 0,
    evidence_class: EvidenceClass = EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER,
    firewall: SplitFirewall | None = None,
) -> HeldOutValidationOutcome:
    """Run mandatory held-out validation on sandbox_validation (never frozen)."""

    active_firewall = firewall if firewall is not None else default_split_firewall()
    dataset = (
        validation_dataset
        if validation_dataset is not None
        else build_validation_sft_dataset(
            created_at_ms=created_at_ms,
            max_seq_len=artifact.manifest.architecture.max_seq_len,
        )
    )
    if not all(
        example.provenance.template_family
        and example.provenance.provenance_lineage
        for example in dataset.examples
    ):
        raise TrainingError("validation dataset lacks required provenance")
    audit = dataset.validate_firewall(active_firewall)
    if not audit.passed:  # pragma: no cover - validate_firewall raises first
        raise TrainingError("validation dataset failed frozen-split firewall")
    artifact.verify_on_disk()
    base_artifact.verify_on_disk()
    candidate_backend = artifact.load_backend()
    base_backend = base_artifact.load_backend()
    baseline_loss, token_count, example_count = _mean_masked_loss(base_backend, dataset)
    candidate_loss, candidate_tokens, _ = _mean_masked_loss(
        candidate_backend, dataset
    )
    if candidate_tokens != token_count:
        raise TrainingError("validation token count mismatch between candidate/base")
    delta = candidate_loss - baseline_loss
    finite = all(
        value == value and abs(value) != float("inf")
        for value in (baseline_loss, candidate_loss, delta)
    )
    candidate_contract = artifact.to_artifact_contract(
        created_at_ms=created_at_ms,
        evidence_class=evidence_class,
        produced_by="pip_workbenches.training.promotion",
    )
    report = HeldOutValidationReport(
        report_id=(
            f"validation-{artifact.artifact_id}-"
            f"{candidate_contract.content_sha256[:12]}"
        )[:200],
        artifact_id=artifact.artifact_id,
        artifact_content_sha256=candidate_contract.content_sha256,
        base_weights_sha256=base_artifact.weights_sha256,
        candidate_weights_sha256=artifact.weights_sha256,
        split_manifest_id=active_firewall.frozen_split_manifest_id,
        validation_dataset_sha256=dataset.dataset_sha256,
        examples_evaluated=example_count,
        supervised_tokens_evaluated=token_count,
        baseline_mean_loss=float(baseline_loss),
        candidate_mean_loss=float(candidate_loss),
        delta_loss=float(delta),
        improved=bool(finite and candidate_loss < baseline_loss),
        passed=bool(finite and token_count > 0 and example_count > 0),
        evidence_class=evidence_class.value,
        detail=(
            f"sandbox_validation examples={example_count} tokens={token_count} "
            f"baseline_loss={baseline_loss:.6f} candidate_loss={candidate_loss:.6f} "
            f"delta={delta:.6f}; held-out validation does not grant live promotion"
        ),
    )
    root = Path(evaluation_root)
    root.mkdir(parents=True, exist_ok=True)
    report_path = root / VALIDATION_REPORT_FILENAME
    report_payload = report.model_dump(mode="json")
    assert_no_unsafe_text(report_payload)
    report_path.write_text(
        json.dumps(report_payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    with contextlib.suppress(OSError):
        os.chmod(report_path, 0o600)
    contract = build_artifact_contract(
        root,
        [VALIDATION_REPORT_FILENAME],
        artifact_id=f"validation-{artifact.artifact_id}"[:180],
        kind=ArtifactKind.EVAL_REPORT,
        created_at_ms=created_at_ms,
        evidence_class=evidence_class,
        model_identity=artifact.manifest.model_identity,
        metadata={
            "validation_split": "sandbox_validation",
            "artifact_content_sha256": candidate_contract.content_sha256,
            "grants_live_promotion": "false",
            "requires_m9_release_gate": "true",
        },
        produced_by="pip_workbenches.training.promotion",
    )
    return HeldOutValidationOutcome(
        report=report,
        evaluation_contract=contract,
        evaluation_root=root,
    )


class TrainingPromotionRecord(StrictModel):
    """Auditable result of one delegated promotion or one-click rollback."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("evaluation_hashes"), list):
            result = dict(data)
            result["evaluation_hashes"] = tuple(result["evaluation_hashes"])
            return result
        return data

    schema_version: Literal["m8.1.training_promotion_record.v1"] = (
        PROMOTION_RECORD_SCHEMA_VERSION
    )
    action: Literal["promote", "rollback"] = "promote"
    profile_name: str
    version: int = Field(ge=1)
    artifact_id: str
    artifact_content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pointer: ProfilePointer
    policy_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    gate_proof_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evaluation_hashes: tuple[str, ...] = Field(default_factory=tuple)
    validation_report: HeldOutValidationReport | None = None
    restored_from_version: int | None = Field(default=None, ge=1)
    descriptor_text: str = Field(default="", max_length=1_000)


class _StoredEvalArtifact(StrictModel):
    contract: ResearchArtifactContract
    root: str


class _StoredJournalEntry(StrictModel):
    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("evaluation_artifacts"), list):
            result = dict(data)
            result["evaluation_artifacts"] = tuple(result["evaluation_artifacts"])
            return result
        return data

    schema_version: Literal["m8.1.training_promotion_journal.v1"] = (
        JOURNAL_ENTRY_SCHEMA_VERSION
    )
    profile_name: str
    version: int = Field(ge=1)
    pointer_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifact_root: str
    contract: ResearchArtifactContract
    policy: ExternalPolicySnapshot
    gate_proof: M9ReleaseGateProof
    evaluation_artifacts: tuple[_StoredEvalArtifact, ...] = ()
    validation_report: HeldOutValidationReport | None = None
    restored_from_version: int | None = Field(default=None, ge=1)


class TrainingPromotionService:
    """Mandatory-validation gate + journal for delegated promotion and rollback."""

    def __init__(self, journal_root: Path | str) -> None:
        self._journal_root = Path(journal_root)
        self._journal_root.mkdir(parents=True, exist_ok=True)
        self._entries_root = self._journal_root / "promotions"
        self._entries_root.mkdir(parents=True, exist_ok=True)

    @property
    def journal_root(self) -> Path:
        """Private local directory retaining verified artifact/policy handles."""

        return self._journal_root

    def _entry_path(self, profile_name: str, version: int) -> Path:
        safe_profile = hashlib.sha256(profile_name.encode("utf-8")).hexdigest()[:16]
        return self._entries_root / f"{safe_profile}-v{version}.json"

    def _write_journal(self, entry: _StoredJournalEntry) -> None:
        path = self._entry_path(entry.profile_name, entry.version)
        staging = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
        try:
            staging.write_text(
                json.dumps(entry.model_dump(mode="json"), sort_keys=True, indent=2)
                + "\n",
                encoding="utf-8",
            )
            os.chmod(staging, 0o600)
            staging.replace(path)
        finally:
            if staging.exists():
                staging.unlink(missing_ok=True)

    def _load_journal(
        self, profile_name: str, version: int
    ) -> _StoredJournalEntry:
        path = self._entry_path(profile_name, version)
        if not path.is_file():
            raise TrainingPromotionError(
                f"no retained artifact journal entry for {profile_name!r} v{version}"
            )
        try:
            return _StoredJournalEntry.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise TrainingPromotionError(
                f"promotion journal entry for {profile_name!r} v{version} is invalid: "
                f"{exc}"
            ) from exc

    def promote(
        self,
        *,
        service: AtomicProfilePointerService,
        artifact: CheckpointArtifact,
        validation: HeldOutValidationOutcome | HeldOutValidationReport,
        profile_name: str,
        expected_old_pointer: ProfilePointer | None,
        policy: ExternalPolicySnapshot,
        gate_proof: M9ReleaseGateProof,
        evaluation_artifacts: Sequence[
            tuple[ResearchArtifactContract, Path | str]
        ] = (),
        policy_path: Path | str | None = None,
        created_at_ms: int | None = None,
        evidence_class: EvidenceClass | None = None,
        metadata: dict[str, str] | None = None,
        failure_injector: Any = None,
    ) -> TrainingPromotionRecord:
        """Promote only with matching held-out validation via M5·3 service."""

        if not isinstance(service, AtomicProfilePointerService):
            raise TypeError(
                "promotion must delegate exclusively to M5·3 AtomicProfilePointerService"
            )
        if isinstance(validation, HeldOutValidationOutcome):
            report = validation.report
            eval_pairs: list[tuple[ResearchArtifactContract, Path | str]] = [
                (validation.evaluation_contract, validation.evaluation_root)
            ]
        else:
            report = validation
            eval_pairs = []
        if not report.passed or not report.firewall_passed:
            raise HeldOutValidationRequiredError(
                "held-out validation did not pass; promotion is blocked"
            )
        if (
            report.never_used_frozen_release is not True
            or report.grants_live_promotion is not False
        ):
            raise HeldOutValidationRequiredError(
                "invalid validation report boundary flags"
            )
        seen_eval_hashes = {item[0].content_sha256 for item in eval_pairs}
        for contract, root in evaluation_artifacts:
            if contract.content_sha256 in seen_eval_hashes:
                continue
            seen_eval_hashes.add(contract.content_sha256)
            eval_pairs.append((contract, root))
        base_metadata = dict(metadata or {})
        base_metadata.setdefault(
            "held_out_validation_report_id", report.report_id
        )
        base_metadata.setdefault(
            "held_out_validation_split", report.split_name
        )
        base_metadata.setdefault(
            "validation_grants_live_promotion", "false"
        )
        base_metadata.setdefault(
            "training_promotion_service", "m5.3.AtomicProfilePointerService"
        )
        contract = artifact.to_artifact_contract(
            created_at_ms=created_at_ms,
            evidence_class=evidence_class,
            evaluation_hashes=tuple(
                eval_contract.content_sha256 for eval_contract, _ in eval_pairs
            ),
            metadata=base_metadata,
            produced_by="pip_workbenches.training.promotion",
        )
        if contract.content_sha256 != report.artifact_content_sha256:
            raise HeldOutValidationRequiredError(
                "held-out validation report does not bind the exact candidate "
                "artifact content hash; rerun held-out validation"
            )
        receipt = service.promote(
            profile_name=profile_name,
            expected_old_pointer=expected_old_pointer,
            artifact=contract,
            artifact_root=artifact.root,
            policy=policy,
            gate_proof=gate_proof,
            evaluation_artifacts=eval_pairs,
            policy_path=policy_path,
            failure_injector=failure_injector,
        )
        stored = _StoredJournalEntry(
            profile_name=profile_name,
            version=receipt.pointer.version,
            pointer_sha256=receipt.pointer.pointer_sha256,
            artifact_root=str(artifact.root),
            contract=contract,
            policy=policy,
            gate_proof=gate_proof,
            evaluation_artifacts=tuple(
                _StoredEvalArtifact(contract=eval_contract, root=str(root))
                for eval_contract, root in eval_pairs
            ),
            validation_report=report,
            restored_from_version=None,
        )
        self._write_journal(stored)
        return TrainingPromotionRecord(
            action="promote",
            profile_name=profile_name,
            version=receipt.pointer.version,
            artifact_id=artifact.artifact_id,
            artifact_content_sha256=contract.content_sha256,
            pointer=receipt.pointer,
            policy_sha256=policy.policy_sha256,
            gate_proof_sha256=gate_proof.proof_sha256,
            evaluation_hashes=receipt.evaluation_hashes,
            validation_report=report,
            restored_from_version=None,
            descriptor_text=receipt.descriptor_text,
        )

    def rollback_pointer(
        self,
        *,
        service: AtomicProfilePointerService,
        profile_name: str,
        expected_current_version: int | None = None,
        target_version: int | None = None,
    ) -> TrainingPromotionRecord:
        """One-click rollback restoring the previous versioned pointer artifact.

        Restores the previous version's verified artifact through the same M5·3
        :class:`AtomicProfilePointerService` compare-and-swap, creating a new
        monotonic pointer version and audit-ledger entry.
        """

        if not isinstance(service, AtomicProfilePointerService):
            raise TypeError(
                "rollback must delegate exclusively to M5·3 AtomicProfilePointerService"
            )
        current = service.current_pointer(profile_name)
        if current is None:
            raise TrainingPromotionError(
                f"profile {profile_name!r} has no active pointer to roll back"
            )
        if (
            expected_current_version is not None
            and current.version != expected_current_version
        ):
            raise TrainingPromotionError(
                f"profile {profile_name!r} is at version {current.version}, "
                f"expected {expected_current_version}"
            )
        resolved_target = (
            target_version
            if target_version is not None
            else current.previous_version
        )
        if resolved_target is None:
            raise TrainingPromotionError(
                f"profile {profile_name!r} has no previous version to restore"
            )
        if resolved_target >= current.version or resolved_target < 1:
            raise TrainingPromotionError(
                f"rollback target version {resolved_target} must be earlier than "
                f"current version {current.version}"
            )
        target_pointer = service.pointer_at_version(profile_name, resolved_target)
        if target_pointer is None:
            raise TrainingPromotionError(
                f"historical pointer {profile_name!r} v{resolved_target} is missing"
            )
        entry = self._load_journal(profile_name, resolved_target)
        if (
            entry.contract.content_sha256 != target_pointer.artifact_sha256
            or entry.contract.artifact_id != target_pointer.artifact_id
        ):
            raise TrainingPromotionError(
                "retained rollback artifact journal disagrees with historical pointer"
            )
        eval_pairs: list[tuple[ResearchArtifactContract, Path | str]] = [
            (stored.contract, stored.root) for stored in entry.evaluation_artifacts
        ]
        receipt = service.promote(
            profile_name=profile_name,
            expected_old_pointer=current,
            artifact=entry.contract,
            artifact_root=entry.artifact_root,
            policy=entry.policy,
            gate_proof=entry.gate_proof,
            evaluation_artifacts=eval_pairs,
        )
        stored = _StoredJournalEntry(
            profile_name=profile_name,
            version=receipt.pointer.version,
            pointer_sha256=receipt.pointer.pointer_sha256,
            artifact_root=entry.artifact_root,
            contract=entry.contract,
            policy=entry.policy,
            gate_proof=entry.gate_proof,
            evaluation_artifacts=entry.evaluation_artifacts,
            validation_report=entry.validation_report,
            restored_from_version=resolved_target,
        )
        self._write_journal(stored)
        return TrainingPromotionRecord(
            action="rollback",
            profile_name=profile_name,
            version=receipt.pointer.version,
            artifact_id=entry.contract.artifact_id,
            artifact_content_sha256=entry.contract.content_sha256,
            pointer=receipt.pointer,
            policy_sha256=entry.policy.policy_sha256,
            gate_proof_sha256=entry.gate_proof.proof_sha256,
            evaluation_hashes=receipt.evaluation_hashes,
            validation_report=entry.validation_report,
            restored_from_version=resolved_target,
            descriptor_text=receipt.descriptor_text,
        )

    rollback = rollback_pointer


__all__ = [
    "HELD_OUT_VALIDATION_SCHEMA_VERSION",
    "JOURNAL_ENTRY_SCHEMA_VERSION",
    "PROMOTION_RECORD_SCHEMA_VERSION",
    "VALIDATION_REPORT_FILENAME",
    "HeldOutValidationOutcome",
    "HeldOutValidationReport",
    "TrainingPromotionRecord",
    "TrainingPromotionService",
    "build_validation_sft_dataset",
    "run_held_out_validation",
]
