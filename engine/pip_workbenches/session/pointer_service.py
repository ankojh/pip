"""Single atomic versioned profile-pointer swap service (M5·3).

M7/M8/M9 all promote through this one service. Before swapping a named profile
pointer it verifies:

1. optimistic compare-and-swap against ``expected_old_pointer``;
2. exact artifact and evaluation SHA-256 hashes exist and match on disk;
3. a valid immutable external policy approval and M9 release-gate proof bind the
   exact candidate, policy and required evaluation hashes (no bypass path);
4. atomic temp-file write + ``fsync`` + ``os.replace`` with a monotonic version
   number and append-only audit ledger.

Failure injection/cancellation at any pre-commit stage leaves the active pointer
untouched and cleans up the temporary file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.session.artifacts import (
    ArtifactContractError,
    ArtifactKind,
    ExternalPolicyIntegrityError,
    ExternalPolicySnapshot,
    M9ReleaseGateProof,
    ReleaseGateProofIntegrityError,
    ResearchArtifactContract,
)

POINTER_SERVICE_API_VERSION: Final = "m5.3.pointer-service.v1"
PROFILE_POINTER_SCHEMA_VERSION: Final = "m5.3.profile_pointer.v1"
POINTER_LEDGER_SCHEMA_VERSION: Final = "m5.3.pointer_ledger.v1"
HEX_SHA256: Final = r"^[0-9a-f]{64}$"
PROFILE_NAME_PATTERN: Final = r"^[a-z][a-z0-9_-]{1,63}$"


class PointerPromotionError(RuntimeError):
    """Typed base error for any rejected or cancelled pointer promotion."""

    code: str = "pointer_promotion_error"

    def __init__(self, message: str, *, stage: str = "unknown", **details: object) -> None:
        super().__init__(message)
        self.message = message
        self.stage = stage
        self.details: dict[str, object] = {"stage": stage, **details}

    def to_dict(self) -> dict[str, object]:
        """JSON-safe error description for evidence/UI."""

        return {"error_code": self.code, "message": self.message, **self.details}


class PointerConflictError(PointerPromotionError):
    """The expected old pointer no longer matches the active pointer (CAS lost)."""

    code = "pointer_conflict"


class ArtifactVerificationError(PointerPromotionError):
    """An artifact/evaluation file is missing, partial or tampered."""

    code = "artifact_verification_failed"


class ExternalPolicyError(PointerPromotionError):
    """The external policy is absent, tampered, revoked or not approved."""

    code = "external_policy_rejected"


class ReleaseGateError(PointerPromotionError):
    """The M9 release gate proof is missing, failed, tampered or mismatched."""

    code = "release_gate_rejected"


class PointerIntegrityError(PointerPromotionError):
    """A stored pointer or ledger entry failed integrity validation."""

    code = "pointer_integrity_error"


class PointerWriteError(PointerPromotionError):
    """The atomic promotion write was cancelled/failed before commit."""

    code = "pointer_write_failed"


def _wall_clock_ms() -> int:
    return time.time_ns() // 1_000_000


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


class ProfilePointer(StrictModel):
    """One versioned immutable pointer to the active artifact for a named profile."""

    schema_version: Literal["m5.3.profile_pointer.v1"] = PROFILE_POINTER_SCHEMA_VERSION
    profile_name: str = Field(pattern=PROFILE_NAME_PATTERN)
    version: int = Field(ge=1)
    artifact_id: str = Field(min_length=1, max_length=200)
    artifact_sha256: str = Field(pattern=HEX_SHA256)
    artifact_kind: ArtifactKind
    model_checkpoint_hash: str | None = Field(default=None, pattern=HEX_SHA256)
    previous_version: int | None = Field(default=None, ge=1)
    updated_at_ms: int = Field(ge=0)
    policy_sha256: str = Field(pattern=HEX_SHA256)
    gate_proof_sha256: str = Field(pattern=HEX_SHA256)
    evaluation_hashes: tuple[str, ...] = Field(default=(), max_length=256)
    action: Literal["promote"] = "promote"
    pointer_sha256: str = Field(pattern=HEX_SHA256)

    @model_validator(mode="before")
    @classmethod
    def _coerce_pointer_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        kind = result.get("artifact_kind")
        if isinstance(kind, str) and not isinstance(kind, ArtifactKind):
            result["artifact_kind"] = ArtifactKind(kind)
            kind = result["artifact_kind"]
        eval_hashes = result.get("evaluation_hashes")
        if isinstance(eval_hashes, list):
            result["evaluation_hashes"] = tuple(eval_hashes)
            eval_hashes = result["evaluation_hashes"]
        if not result.get("pointer_sha256"):
            body = {
                "schema_version": result.get(
                    "schema_version", PROFILE_POINTER_SCHEMA_VERSION
                ),
                "profile_name": result.get("profile_name"),
                "version": result.get("version"),
                "artifact_id": result.get("artifact_id"),
                "artifact_sha256": result.get("artifact_sha256"),
                "artifact_kind": (
                    kind.value if isinstance(kind, ArtifactKind) else kind
                ),
                "model_checkpoint_hash": result.get("model_checkpoint_hash"),
                "previous_version": result.get("previous_version"),
                "updated_at_ms": result.get("updated_at_ms"),
                "policy_sha256": result.get("policy_sha256"),
                "gate_proof_sha256": result.get("gate_proof_sha256"),
                "evaluation_hashes": (
                    list(eval_hashes) if isinstance(eval_hashes, tuple) else []
                ),
                "action": result.get("action", "promote"),
            }
            result["pointer_sha256"] = _canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _pointer_is_consistent(self) -> Self:
        if self.previous_version is not None and self.version <= self.previous_version:
            raise ValueError("pointer version must be greater than previous_version")
        if len(set(self.evaluation_hashes)) != len(self.evaluation_hashes):
            raise ValueError("pointer evaluation_hashes must be unique")
        for digest in self.evaluation_hashes:
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError("pointer evaluation_hashes must be lowercase SHA-256 hex")
        expected = _canonical_sha256(self._body())
        if self.pointer_sha256 != expected:
            raise ValueError("profile pointer pointer_sha256 does not match its body")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "profile_name": self.profile_name,
            "version": self.version,
            "artifact_id": self.artifact_id,
            "artifact_sha256": self.artifact_sha256,
            "artifact_kind": self.artifact_kind.value,
            "model_checkpoint_hash": self.model_checkpoint_hash,
            "previous_version": self.previous_version,
            "updated_at_ms": self.updated_at_ms,
            "policy_sha256": self.policy_sha256,
            "gate_proof_sha256": self.gate_proof_sha256,
            "evaluation_hashes": list(self.evaluation_hashes),
            "action": self.action,
        }

    @classmethod
    def create(
        cls,
        *,
        profile_name: str,
        version: int,
        artifact_id: str,
        artifact_sha256: str,
        artifact_kind: ArtifactKind,
        model_checkpoint_hash: str | None,
        previous_version: int | None,
        updated_at_ms: int,
        policy_sha256: str,
        gate_proof_sha256: str,
        evaluation_hashes: tuple[str, ...],
    ) -> ProfilePointer:
        """Construct a pointer with canonical digest computed."""

        body = {
            "schema_version": PROFILE_POINTER_SCHEMA_VERSION,
            "profile_name": profile_name,
            "version": version,
            "artifact_id": artifact_id,
            "artifact_sha256": artifact_sha256,
            "artifact_kind": artifact_kind.value,
            "model_checkpoint_hash": model_checkpoint_hash,
            "previous_version": previous_version,
            "updated_at_ms": updated_at_ms,
            "policy_sha256": policy_sha256,
            "gate_proof_sha256": gate_proof_sha256,
            "evaluation_hashes": list(evaluation_hashes),
            "action": "promote",
        }
        return cls(
            profile_name=profile_name,
            version=version,
            artifact_id=artifact_id,
            artifact_sha256=artifact_sha256,
            artifact_kind=artifact_kind,
            model_checkpoint_hash=model_checkpoint_hash,
            previous_version=previous_version,
            updated_at_ms=updated_at_ms,
            policy_sha256=policy_sha256,
            gate_proof_sha256=gate_proof_sha256,
            evaluation_hashes=evaluation_hashes,
            pointer_sha256=_canonical_sha256(body),
        )

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe pointer descriptor."""

        return self.model_dump(mode="json")


class PointerLedgerEntry(StrictModel):
    """One append-only audit record for a committed pointer swap."""

    schema_version: Literal["m5.3.pointer_ledger.v1"] = POINTER_LEDGER_SCHEMA_VERSION
    sequence: int = Field(ge=1)
    recorded_at_ms: int = Field(ge=0)
    action: Literal["promote"] = "promote"
    profile_name: str = Field(pattern=PROFILE_NAME_PATTERN)
    previous_version: int | None = Field(default=None, ge=1)
    new_version: int = Field(ge=1)
    pointer: ProfilePointer
    policy_sha256: str = Field(pattern=HEX_SHA256)
    gate_proof_sha256: str = Field(pattern=HEX_SHA256)
    evaluation_hashes: tuple[str, ...] = Field(default=(), max_length=256)

    @model_validator(mode="after")
    def _entry_matches_pointer(self) -> Self:
        if self.pointer.profile_name != self.profile_name:
            raise ValueError("ledger entry profile_name disagrees with pointer")
        if self.pointer.version != self.new_version:
            raise ValueError("ledger entry new_version disagrees with pointer")
        if self.pointer.previous_version != self.previous_version:
            raise ValueError("ledger entry previous_version disagrees with pointer")
        if self.pointer.policy_sha256 != self.policy_sha256:
            raise ValueError("ledger entry policy_sha256 disagrees with pointer")
        if self.pointer.gate_proof_sha256 != self.gate_proof_sha256:
            raise ValueError("ledger entry gate_proof_sha256 disagrees with pointer")
        if self.pointer.evaluation_hashes != self.evaluation_hashes:
            raise ValueError("ledger entry evaluation_hashes disagree with pointer")
        return self


class PromotionReceipt(StrictModel):
    """Proof of one committed atomic pointer swap."""

    api_version: str = POINTER_SERVICE_API_VERSION
    pointer: ProfilePointer
    previous_pointer: ProfilePointer | None
    artifact_sha256: str = Field(pattern=HEX_SHA256)
    policy_sha256: str = Field(pattern=HEX_SHA256)
    gate_proof_sha256: str = Field(pattern=HEX_SHA256)
    evaluation_hashes: tuple[str, ...] = Field(default=())
    ledger_sequence: int = Field(ge=1)
    atomic_replace_completed: Literal[True] = True
    temp_files_cleaned: Literal[True] = True
    descriptor_text: str = Field(default="", max_length=1_000)


class AtomicProfilePointerService:
    """The single owner of atomic versioned profile-pointer swaps."""

    def __init__(
        self,
        root: Path | str,
        *,
        clock_ms: Callable[[], int] = _wall_clock_ms,
        failure_injector: Callable[[str], None] | None = None,
    ) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._pointers_dir = self._root / "pointers"
        self._pointers_dir.mkdir(parents=True, exist_ok=True)
        self._ledger_path = self._root / "ledger.jsonl"
        self._clock_ms = clock_ms
        self._failure_injector = failure_injector
        self._lock = threading.RLock()

    @property
    def root(self) -> Path:
        """State directory holding pointers and the audit ledger."""

        return self._root

    @property
    def pointers_dir(self) -> Path:
        """Directory containing per-profile pointer files and staging temp files."""

        return self._pointers_dir

    @property
    def ledger_path(self) -> Path:
        """Append-only JSONL audit ledger path."""

        return self._ledger_path

    def _validate_profile_name(self, profile_name: str) -> str:
        if re.fullmatch(PROFILE_NAME_PATTERN, profile_name) is None:
            raise ExternalPolicyError(
                f"invalid profile name {profile_name!r}",
                stage="validate_request",
                profile_name=profile_name,
            )
        return profile_name

    def _pointer_path(self, profile_name: str) -> Path:
        self._validate_profile_name(profile_name)
        return self._pointers_dir / f"{profile_name}.pointer.json"

    def _read_pointer_unlocked(self, profile_name: str) -> ProfilePointer | None:
        path = self._pointer_path(profile_name)
        if not path.exists():
            return None
        try:
            text = path.read_text(encoding="utf-8")
            pointer = ProfilePointer.model_validate_json(text)
        except Exception as exc:
            raise PointerIntegrityError(
                f"stored pointer for profile {profile_name!r} failed integrity validation: {exc}",
                stage="read_pointer",
                profile_name=profile_name,
            ) from exc
        return pointer

    def current_pointer(self, profile_name: str) -> ProfilePointer | None:
        """Active pointer for ``profile_name``, or ``None`` when never promoted."""

        with self._lock:
            return self._read_pointer_unlocked(profile_name)

    def load_ledger(self) -> tuple[PointerLedgerEntry, ...]:
        """Read and validate the append-only audit ledger."""

        with self._lock:
            if not self._ledger_path.exists():
                return ()
            entries: list[PointerLedgerEntry] = []
            previous_sequence = 0
            try:
                lines = self._ledger_path.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                raise PointerIntegrityError(
                    "cannot read pointer audit ledger",
                    stage="read_ledger",
                    detail=str(exc),
                ) from exc
            for line_number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    entry = PointerLedgerEntry.model_validate_json(line)
                except Exception as exc:
                    raise PointerIntegrityError(
                        f"ledger line {line_number} failed validation: {exc}",
                        stage="read_ledger",
                        line_number=line_number,
                    ) from exc
                if entry.sequence <= previous_sequence:
                    raise PointerIntegrityError(
                        "pointer audit ledger sequence is not strictly increasing",
                        stage="read_ledger",
                        line_number=line_number,
                    )
                previous_sequence = entry.sequence
                entries.append(entry)
            return tuple(entries)

    def history(self, profile_name: str) -> tuple[ProfilePointer, ...]:
        """All committed pointers for ``profile_name`` in monotonic version order."""

        self._validate_profile_name(profile_name)
        return tuple(
            entry.pointer
            for entry in self.load_ledger()
            if entry.profile_name == profile_name
        )

    def pointer_at_version(
        self, profile_name: str, version: int
    ) -> ProfilePointer | None:
        """Look up one historical pointer version (for audited rollback targeting)."""

        for pointer in self.history(profile_name):
            if pointer.version == version:
                return pointer
        return None

    def _inject(self, injector: Callable[[str], None] | None, stage: str) -> None:
        active = injector if injector is not None else self._failure_injector
        if active is not None:
            active(stage)

    def _verify_step(
        self,
        *,
        artifact: ResearchArtifactContract,
        artifact_root: Path | str,
        policy: ExternalPolicySnapshot,
        gate_proof: M9ReleaseGateProof,
        evaluation_artifacts: Sequence[tuple[ResearchArtifactContract, Path | str]],
        policy_path: Path | str | None,
    ) -> tuple[tuple[str, ...], str | None]:
        # 1. External policy digest and approval checks.
        try:
            policy.verify_digest()
        except ExternalPolicyIntegrityError as exc:
            raise ExternalPolicyError(
                "external policy digest is invalid or tampered",
                stage="verify_policy",
                detail=exc.message,
            ) from exc
        if policy_path is not None:
            try:
                loaded_policy = ExternalPolicySnapshot.load(policy_path)
            except ExternalPolicyIntegrityError as exc:
                raise ExternalPolicyError(
                    "external policy file could not be verified",
                    stage="verify_policy",
                    detail=exc.message,
                ) from exc
            if (
                loaded_policy.policy_sha256 != policy.policy_sha256
                or loaded_policy.model_dump(mode="json") != policy.model_dump(mode="json")
            ):
                raise ExternalPolicyError(
                    "external policy file does not match the supplied policy object",
                    stage="verify_policy",
                    expected_sha256=policy.policy_sha256,
                    file_sha256=loaded_policy.policy_sha256,
                )
        if not policy.m9_gate_passed:
            raise ExternalPolicyError(
                "external policy has not passed the M9 release gate",
                stage="verify_policy",
                policy_id=policy.policy_id,
            )
        if not policy.allowed_artifact_kinds:
            raise ExternalPolicyError(
                "external policy permits no artifact kinds",
                stage="verify_policy",
                policy_id=policy.policy_id,
            )
        if policy.revoked:
            raise ExternalPolicyError(
                "external policy is revoked",
                stage="verify_policy",
                policy_id=policy.policy_id,
            )
        if not policy.approved:
            raise ExternalPolicyError(
                "external policy lacks an active approval token",
                stage="verify_policy",
                policy_id=policy.policy_id,
            )
        if not policy.allows_kind(artifact.kind):
            raise ExternalPolicyError(
                f"artifact kind {artifact.kind.value!r} is not allowed by policy",
                stage="verify_policy",
                policy_id=policy.policy_id,
                artifact_kind=artifact.kind.value,
            )

        # 2. Artifact content and on-disk exact hash verification.
        try:
            artifact.verify_on_disk(artifact_root)
        except ArtifactContractError as exc:
            raise ArtifactVerificationError(
                f"candidate artifact failed on-disk verification: {exc.message}",
                stage="verify_artifact",
                artifact_id=artifact.artifact_id,
                detail=exc.to_dict(),
            ) from exc

        # 3. Evaluation artifact verification and required hash coverage.
        verified_eval_hashes: set[str] = set()
        for eval_contract, eval_root in evaluation_artifacts:
            if eval_contract.kind is not ArtifactKind.EVAL_REPORT:
                raise ArtifactVerificationError(
                    "evaluation artifacts must have kind 'eval_report'",
                    stage="verify_evaluations",
                    artifact_id=eval_contract.artifact_id,
                    kind=eval_contract.kind.value,
                )
            try:
                eval_contract.verify_on_disk(eval_root)
            except ArtifactContractError as exc:
                raise ArtifactVerificationError(
                    f"evaluation artifact {eval_contract.artifact_id!r} failed verification: "
                    f"{exc.message}",
                    stage="verify_evaluations",
                    artifact_id=eval_contract.artifact_id,
                    detail=exc.to_dict(),
                ) from exc
            verified_eval_hashes.add(eval_contract.content_sha256)
        required_eval_hashes = set(policy.required_eval_hashes)
        missing_required = sorted(required_eval_hashes - verified_eval_hashes)
        if missing_required:
            raise ReleaseGateError(
                "required evaluation hashes were not verified on disk",
                stage="verify_evaluations",
                missing_hashes=missing_required,
            )

        # 4. M9 release-gate proof verification; no bypass path exists.
        try:
            gate_proof.verify_digest()
        except ReleaseGateProofIntegrityError as exc:
            raise ReleaseGateError(
                "M9 release gate proof digest is invalid or tampered",
                stage="verify_gate_proof",
                detail=exc.message,
            ) from exc
        if not gate_proof.release_gate_passed:
            raise ReleaseGateError(
                "M9 release gate has not passed; promotion is blocked",
                stage="verify_gate_proof",
                proof_id=gate_proof.proof_id,
            )
        if gate_proof.candidate_artifact_sha256 != artifact.content_sha256:
            raise ReleaseGateError(
                "M9 release gate proof does not bind the exact candidate artifact hash",
                stage="verify_gate_proof",
                proof_candidate=gate_proof.candidate_artifact_sha256,
                artifact_sha256=artifact.content_sha256,
            )
        if gate_proof.policy_sha256 != policy.policy_sha256:
            raise ReleaseGateError(
                "M9 release gate proof does not bind the exact external policy hash",
                stage="verify_gate_proof",
                proof_policy=gate_proof.policy_sha256,
                policy_sha256=policy.policy_sha256,
            )
        if gate_proof.approval_token != policy.approval_token:
            raise ReleaseGateError(
                "M9 release gate proof approval token does not match the external policy",
                stage="verify_gate_proof",
            )
        proof_eval_hashes = set(gate_proof.evaluation_hashes)
        missing_in_proof = sorted(required_eval_hashes - proof_eval_hashes)
        if missing_in_proof:
            raise ReleaseGateError(
                "M9 release gate proof omits required evaluation hashes",
                stage="verify_gate_proof",
                missing_hashes=missing_in_proof,
            )
        missing_on_disk = sorted(proof_eval_hashes - verified_eval_hashes)
        if missing_on_disk:
            raise ReleaseGateError(
                "M9 release gate proof references evaluation hashes not verified on disk",
                stage="verify_gate_proof",
                missing_hashes=missing_on_disk,
            )
        evaluation_hashes = tuple(sorted(verified_eval_hashes))
        checkpoint_hash = (
            artifact.model_identity.checkpoint_hash
            if artifact.model_identity is not None
            else None
        )
        return evaluation_hashes, checkpoint_hash

    def _append_ledger_entry(self, entry: PointerLedgerEntry) -> None:
        line = _canonical_json(entry.model_dump(mode="json")) + "\n"
        with self._ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def _fsync_directory(self, directory: Path) -> None:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        try:
            fd = os.open(directory, flags)
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError:
            # Some filesystems do not support directory fsync; file fsync and
            # atomic os.replace still hold.
            pass
        finally:
            os.close(fd)

    def promote(
        self,
        *,
        profile_name: str,
        expected_old_pointer: ProfilePointer | None,
        artifact: ResearchArtifactContract,
        artifact_root: Path | str,
        policy: ExternalPolicySnapshot,
        gate_proof: M9ReleaseGateProof,
        evaluation_artifacts: Sequence[tuple[ResearchArtifactContract, Path | str]] = (),
        policy_path: Path | str | None = None,
        failure_injector: Callable[[str], None] | None = None,
    ) -> PromotionReceipt:
        """Verify all contracts then atomically promote a named profile pointer."""

        profile = self._validate_profile_name(profile_name)
        evaluation_hashes, checkpoint_hash = self._verify_step(
            artifact=artifact,
            artifact_root=artifact_root,
            policy=policy,
            gate_proof=gate_proof,
            evaluation_artifacts=evaluation_artifacts,
            policy_path=policy_path,
        )
        try:
            self._inject(failure_injector, "after_verify")
        except Exception as exc:
            raise PointerWriteError(
                "promotion cancelled after verification",
                stage="after_verify",
                detail=str(exc),
            ) from exc

        with self._lock:
            current = self._read_pointer_unlocked(profile)
            if expected_old_pointer is None:
                if current is not None:
                    raise PointerConflictError(
                        "expected no existing pointer but one is active",
                        stage="compare_and_swap",
                        profile_name=profile,
                        current_version=current.version,
                        current_pointer_sha256=current.pointer_sha256,
                    )
            else:
                if expected_old_pointer.profile_name != profile:
                    raise PointerConflictError(
                        "expected_old_pointer belongs to another profile",
                        stage="compare_and_swap",
                        profile_name=profile,
                        expected_profile=expected_old_pointer.profile_name,
                    )
                if current is None:
                    raise PointerConflictError(
                        "expected an active pointer but none exists",
                        stage="compare_and_swap",
                        profile_name=profile,
                        expected_version=expected_old_pointer.version,
                    )
                if (
                    current.pointer_sha256 != expected_old_pointer.pointer_sha256
                    or current != expected_old_pointer
                ):
                    raise PointerConflictError(
                        "active pointer changed since it was read (concurrent swap or stale view)",
                        stage="compare_and_swap",
                        profile_name=profile,
                        expected_version=expected_old_pointer.version,
                        expected_pointer_sha256=expected_old_pointer.pointer_sha256,
                        current_version=current.version,
                        current_pointer_sha256=current.pointer_sha256,
                    )
            new_version = 1 if current is None else current.version + 1
            previous_version = None if current is None else current.version
            ledger_entries = self.load_ledger()
            next_sequence = (
                ledger_entries[-1].sequence + 1 if ledger_entries else 1
            )
            now_ms = int(self._clock_ms())
            pointer = ProfilePointer.create(
                profile_name=profile,
                version=new_version,
                artifact_id=artifact.artifact_id,
                artifact_sha256=artifact.content_sha256,
                artifact_kind=artifact.kind,
                model_checkpoint_hash=checkpoint_hash,
                previous_version=previous_version,
                updated_at_ms=now_ms,
                policy_sha256=policy.policy_sha256,
                gate_proof_sha256=gate_proof.proof_sha256,
                evaluation_hashes=evaluation_hashes,
            )
            entry = PointerLedgerEntry(
                sequence=next_sequence,
                recorded_at_ms=now_ms,
                profile_name=profile,
                previous_version=previous_version,
                new_version=new_version,
                pointer=pointer,
                policy_sha256=policy.policy_sha256,
                gate_proof_sha256=gate_proof.proof_sha256,
                evaluation_hashes=evaluation_hashes,
            )
            pointer_path = self._pointer_path(profile)
            temp_path = self._pointers_dir / f".{profile}.{uuid.uuid4().hex}.tmp"
            try:
                payload = _canonical_json(pointer.model_dump(mode="json")) + "\n"
                with temp_path.open("w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                for injected_stage in ("after_temp_write", "before_replace"):
                    try:
                        self._inject(failure_injector, injected_stage)
                    except Exception as exc:
                        raise PointerWriteError(
                            "promotion cancelled before atomic pointer replace",
                            stage=injected_stage,
                            profile_name=profile,
                            detail=str(exc),
                        ) from exc
                os.replace(temp_path, pointer_path)
                self._fsync_directory(self._pointers_dir)
            except PointerPromotionError:
                raise
            except Exception as exc:
                raise PointerWriteError(
                    "atomic pointer write failed",
                    stage="atomic_write",
                    profile_name=profile,
                    detail=str(exc),
                ) from exc
            finally:
                try:
                    if temp_path.exists():
                        temp_path.unlink()
                except OSError:
                    pass
            try:
                self._append_ledger_entry(entry)
            except OSError as exc:
                # The pointer was atomically replaced; surface a typed failure so
                # callers can audit/recover rather than silently losing the record.
                raise PointerWriteError(
                    "pointer replaced but audit ledger append failed",
                    stage="append_ledger",
                    profile_name=profile,
                    detail=str(exc),
                ) from exc
            return PromotionReceipt(
                pointer=pointer,
                previous_pointer=current,
                artifact_sha256=artifact.content_sha256,
                policy_sha256=policy.policy_sha256,
                gate_proof_sha256=gate_proof.proof_sha256,
                evaluation_hashes=evaluation_hashes,
                ledger_sequence=next_sequence,
                descriptor_text=(
                    f"promoted {profile} v{new_version} -> artifact "
                    f"{artifact.artifact_id} ({artifact.content_sha256[:12]}), "
                    f"ledger sequence {next_sequence}"
                ),
            )

    # Explicit aliases keep the one-service contract discoverable while there is
    # only one atomic profile-pointer swap primitive.
    swap_pointer = promote
    promote_pointer = promote
    read_pointer = current_pointer


__all__ = [
    "POINTER_LEDGER_SCHEMA_VERSION",
    "POINTER_SERVICE_API_VERSION",
    "PROFILE_NAME_PATTERN",
    "PROFILE_POINTER_SCHEMA_VERSION",
    "ArtifactVerificationError",
    "AtomicProfilePointerService",
    "ExternalPolicyError",
    "PointerConflictError",
    "PointerIntegrityError",
    "PointerLedgerEntry",
    "PointerPromotionError",
    "PointerWriteError",
    "ProfilePointer",
    "PromotionReceipt",
    "ReleaseGateError",
]
