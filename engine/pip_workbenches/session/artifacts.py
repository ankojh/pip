"""Research artifact contracts, external policy and M9 release-gate proofs (M5·3).

These are the immutable shared contracts consumed by M7 (weights/adapters),
M8 (training checkpoints/evals) and M9 (RSI lineage/promotion). Content hashes
cover exact files on disk; external policy and release-gate proofs carry their
own canonical SHA-256 digest and are verified again by the atomic profile
pointer service before any promotion.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.session.identity import EvidenceClass, ResearchModelIdentity

ARTIFACT_SCHEMA_VERSION: Final = "m5.3.artifact.v1"
EXTERNAL_POLICY_SCHEMA_VERSION: Final = "m5.3.external_policy.v1"
RELEASE_GATE_PROOF_SCHEMA_VERSION: Final = "m5.3.release_gate_proof.v1"

HEX_SHA256: Final = r"^[0-9a-f]{64}$"
_APPROVAL_TOKEN_DENYLIST: Final = frozenset(
    {"", "unapproved", "denied", "rejected", "revoked", "none", "null"}
)


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's exact bytes."""

    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class ArtifactContractError(RuntimeError):
    """Base class for artifact/policy/gate contract failures."""

    code: str = "artifact_contract_error"

    def __init__(self, message: str, **details: object) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, object] = dict(details)

    def to_dict(self) -> dict[str, object]:
        """JSON-safe description."""

        return {"error_code": self.code, "message": self.message, **self.details}


class ArtifactIntegrityError(ArtifactContractError):
    """An artifact manifest or on-disk file failed hash/size verification."""

    code = "artifact_integrity_error"


class ExternalPolicyIntegrityError(ArtifactContractError):
    """An external policy object/file was tampered with or malformed."""

    code = "external_policy_integrity_error"


class ReleaseGateProofIntegrityError(ArtifactContractError):
    """An M9 release-gate proof was tampered with or malformed."""

    code = "release_gate_proof_integrity_error"


class ArtifactKind(StrEnum):
    """Kinds of research artifact covered by one contract."""

    WEIGHTS = "weights"
    LORA_ADAPTER = "lora_adapter"
    MERGED_CHECKPOINT = "merged_checkpoint"
    CIRCUIT_PROBE_REPORT = "circuit_probe_report"
    EVAL_REPORT = "eval_report"
    PROFILE_BUNDLE = "profile_bundle"


class ArtifactFile(StrictModel):
    """One exact file inside an artifact, relative to the artifact root."""

    relative_path: str = Field(min_length=1, max_length=1_024)
    sha256: str = Field(pattern=HEX_SHA256)
    byte_size: int = Field(ge=0)

    @model_validator(mode="after")
    def _path_is_safe(self) -> Self:
        if "\\" in self.relative_path or self.relative_path.startswith("/"):
            raise ValueError("artifact relative_path must be a relative POSIX path")
        parts = Path(self.relative_path).parts
        if any(part in {"", ".", ".."} for part in parts):
            raise ValueError("artifact relative_path must not escape its root")
        return self


def compute_content_sha256(files: tuple[ArtifactFile, ...] | list[ArtifactFile]) -> str:
    """Canonical artifact content hash from the sorted file list."""

    entries = [
        {
            "relative_path": entry.relative_path,
            "sha256": entry.sha256,
            "byte_size": entry.byte_size,
        }
        for entry in sorted(files, key=lambda item: item.relative_path)
    ]
    return _canonical_sha256({"files": entries})


class ResearchArtifactContract(StrictModel):
    """Typed immutable manifest for research weights, adapters, evals and profiles."""

    schema_version: Literal["m5.3.artifact.v1"] = ARTIFACT_SCHEMA_VERSION
    artifact_id: str = Field(min_length=1, max_length=200)
    kind: ArtifactKind
    produced_by: str = Field(default="unknown", min_length=1, max_length=200)
    created_at_ms: int = Field(ge=0)
    files: tuple[ArtifactFile, ...] = Field(min_length=1, max_length=2_048)
    content_sha256: str = Field(pattern=HEX_SHA256)
    parent_ids: tuple[str, ...] = Field(default=(), max_length=256)
    parent_content_hashes: tuple[str, ...] = Field(default=(), max_length=256)
    model_identity: ResearchModelIdentity | None = None
    evidence_class: EvidenceClass
    evaluation_hashes: tuple[str, ...] = Field(default=(), max_length=256)
    metadata: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_manifest_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for key in ("parent_ids", "parent_content_hashes", "evaluation_hashes"):
            if key in result and isinstance(result[key], list):
                result[key] = tuple(result[key])
        files = result.get("files")
        if isinstance(files, list):
            coerced_files: list[ArtifactFile] = []
            for item in files:
                if isinstance(item, ArtifactFile):
                    coerced_files.append(item)
                elif isinstance(item, dict):
                    coerced_files.append(
                        ArtifactFile(
                            relative_path=item.get("relative_path", ""),
                            sha256=item.get("sha256", ""),
                            byte_size=item.get("byte_size", 0),
                        )
                    )
                else:
                    coerced_files.append(item)
            result["files"] = tuple(coerced_files)
            files = result["files"]
        if (
            isinstance(files, tuple)
            and all(isinstance(item, ArtifactFile) for item in files)
            and ("content_sha256" not in result or not result["content_sha256"])
        ):
            result["content_sha256"] = compute_content_sha256(files)
        return result

    @model_validator(mode="after")
    def _manifest_is_consistent(self) -> Self:
        paths = [item.relative_path for item in self.files]
        if len(set(paths)) != len(paths):
            raise ValueError("artifact files contain duplicate relative paths")
        expected = compute_content_sha256(self.files)
        if self.content_sha256 != expected:
            raise ValueError(
                "artifact content_sha256 does not match its file list digest"
            )
        if len(set(self.parent_ids)) != len(self.parent_ids):
            raise ValueError("parent_ids must be unique")
        if any(not parent for parent in self.parent_ids):
            raise ValueError("parent_ids must be non-empty")
        if len(set(self.parent_content_hashes)) != len(self.parent_content_hashes):
            raise ValueError("parent_content_hashes must be unique")
        for digest in self.parent_content_hashes:
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError("parent_content_hashes must be lowercase SHA-256 hex")
        if len(set(self.evaluation_hashes)) != len(self.evaluation_hashes):
            raise ValueError("evaluation_hashes must be unique")
        for digest in self.evaluation_hashes:
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError("evaluation_hashes must be lowercase SHA-256 hex")
        if len(self.metadata) > 128:
            raise ValueError("artifact metadata has too many entries")
        for key, value in self.metadata.items():
            if not key or len(key) > 128 or len(value) > 2_000:
                raise ValueError("artifact metadata keys/values are out of bounds")
        return self

    def verify_content_sha256(self) -> None:
        """Recompute and verify the manifest's content digest."""

        expected = compute_content_sha256(self.files)
        if self.content_sha256 != expected:
            raise ArtifactIntegrityError(
                "artifact content_sha256 does not match its file list digest",
                artifact_id=self.artifact_id,
                expected=expected,
                actual=self.content_sha256,
            )

    def verify_on_disk(self, root: Path | str) -> None:
        """Verify every listed file exists under ``root`` and matches hash + size."""

        self.verify_content_sha256()
        base = Path(root).resolve()
        if not base.is_dir():
            raise ArtifactIntegrityError(
                f"artifact root {str(root)!r} does not exist or is not a directory",
                artifact_id=self.artifact_id,
            )
        for entry in self.files:
            candidate = (base / entry.relative_path).resolve()
            if not candidate.is_relative_to(base):
                raise ArtifactIntegrityError(
                    f"artifact file {entry.relative_path!r} escapes root",
                    artifact_id=self.artifact_id,
                )
            if not candidate.is_file():
                raise ArtifactIntegrityError(
                    f"artifact file {entry.relative_path!r} is missing",
                    artifact_id=self.artifact_id,
                    relative_path=entry.relative_path,
                )
            actual_size = candidate.stat().st_size
            if actual_size != entry.byte_size:
                raise ArtifactIntegrityError(
                    f"artifact file {entry.relative_path!r} size mismatch",
                    artifact_id=self.artifact_id,
                    relative_path=entry.relative_path,
                    expected_bytes=entry.byte_size,
                    actual_bytes=actual_size,
                )
            actual_sha = file_sha256(candidate)
            if actual_sha != entry.sha256:
                raise ArtifactIntegrityError(
                    f"artifact file {entry.relative_path!r} SHA-256 mismatch",
                    artifact_id=self.artifact_id,
                    relative_path=entry.relative_path,
                    expected_sha256=entry.sha256,
                    actual_sha256=actual_sha,
                )

    def write_manifest(
        self, root: Path | str, filename: str = "artifact_manifest.json"
    ) -> Path:
        """Write canonical manifest JSON (this does not create artifact payload files)."""

        if "/" in filename or "\\" in filename or filename in {"", ".", ".."}:
            raise ValueError("manifest filename must be a simple file name")
        destination = Path(root) / filename
        destination.write_text(
            json.dumps(self.model_dump(mode="json"), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return destination

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe artifact metadata descriptor."""

        return self.model_dump(mode="json")


def build_artifact_contract(
    root: Path | str,
    relative_paths: list[str] | tuple[str, ...],
    *,
    artifact_id: str,
    kind: ArtifactKind,
    created_at_ms: int,
    evidence_class: EvidenceClass,
    parent_ids: tuple[str, ...] = (),
    parent_content_hashes: tuple[str, ...] = (),
    model_identity: ResearchModelIdentity | None = None,
    evaluation_hashes: tuple[str, ...] = (),
    metadata: dict[str, str] | None = None,
    produced_by: str = "unknown",
) -> ResearchArtifactContract:
    """Hash existing on-disk files under ``root`` into an artifact contract."""

    base = Path(root).resolve()
    if not base.is_dir():
        raise ArtifactIntegrityError(f"artifact root {str(root)!r} is not a directory")
    if not relative_paths:
        raise ArtifactIntegrityError("an artifact contract needs at least one file")
    entries: list[ArtifactFile] = []
    for relative in relative_paths:
        safe = ArtifactFile(
            relative_path=relative,
            sha256="0" * 64,
            byte_size=0,
        )
        candidate = (base / safe.relative_path).resolve()
        if not candidate.is_relative_to(base) or not candidate.is_file():
            raise ArtifactIntegrityError(
                f"artifact source file {relative!r} is missing or escapes root"
            )
        entries.append(
            ArtifactFile(
                relative_path=relative,
                sha256=file_sha256(candidate),
                byte_size=candidate.stat().st_size,
            )
        )
    files = tuple(sorted(entries, key=lambda item: item.relative_path))
    return ResearchArtifactContract(
        artifact_id=artifact_id,
        kind=kind,
        produced_by=produced_by,
        created_at_ms=created_at_ms,
        files=files,
        content_sha256=compute_content_sha256(files),
        parent_ids=parent_ids,
        parent_content_hashes=parent_content_hashes,
        model_identity=model_identity,
        evidence_class=evidence_class,
        evaluation_hashes=evaluation_hashes,
        metadata=metadata or {},
    )


class ExternalPolicySnapshot(StrictModel):
    """Immutable external RSI/promotion policy artifact with self-verifying digest.

    The policy lives outside editable meta-config and mutator capability. A
    pointer promotion verifies both ``m9_gate_passed`` and an active approval
    token; any edit without recomputing the digest fails closed.
    """

    schema_version: Literal["m5.3.external_policy.v1"] = EXTERNAL_POLICY_SCHEMA_VERSION
    policy_id: str = Field(min_length=1, max_length=200)
    policy_version: int = Field(ge=1)
    issued_at_ms: int = Field(ge=0)
    immutable: Literal[True] = True
    m9_gate_passed: bool
    approval_token: str = Field(min_length=1, max_length=256)
    allowed_artifact_kinds: tuple[ArtifactKind, ...] = Field(min_length=1, max_length=16)
    required_eval_hashes: tuple[str, ...] = Field(default=(), max_length=256)
    revoked: bool = False
    policy_sha256: str = Field(pattern=HEX_SHA256)

    @model_validator(mode="before")
    @classmethod
    def _coerce_policy_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        kinds = result.get("allowed_artifact_kinds")
        if isinstance(kinds, (list, tuple)):
            coerced_kinds: list[ArtifactKind] = []
            for kind in kinds:
                coerced_kinds.append(
                    kind if isinstance(kind, ArtifactKind) else ArtifactKind(str(kind))
                )
            result["allowed_artifact_kinds"] = tuple(coerced_kinds)
            kinds = result["allowed_artifact_kinds"]
        hashes = result.get("required_eval_hashes")
        if isinstance(hashes, list):
            result["required_eval_hashes"] = tuple(hashes)
            hashes = result["required_eval_hashes"]
        if not result.get("policy_sha256"):
            kind_values: list[str] = []
            if isinstance(kinds, (list, tuple)):
                kind_values = [
                    kind.value if isinstance(kind, ArtifactKind) else str(kind)
                    for kind in kinds
                ]
            body = {
                "schema_version": result.get("schema_version", EXTERNAL_POLICY_SCHEMA_VERSION),
                "policy_id": result.get("policy_id"),
                "policy_version": result.get("policy_version"),
                "issued_at_ms": result.get("issued_at_ms"),
                "immutable": result.get("immutable", True),
                "m9_gate_passed": result.get("m9_gate_passed"),
                "approval_token": result.get("approval_token"),
                "allowed_artifact_kinds": kind_values,
                "required_eval_hashes": list(hashes) if isinstance(hashes, tuple) else [],
                "revoked": result.get("revoked", False),
            }
            result["policy_sha256"] = _canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _policy_is_consistent(self) -> Self:
        if len(set(self.allowed_artifact_kinds)) != len(self.allowed_artifact_kinds):
            raise ValueError("allowed_artifact_kinds must be unique")
        if len(set(self.required_eval_hashes)) != len(self.required_eval_hashes):
            raise ValueError("required_eval_hashes must be unique")
        for digest in self.required_eval_hashes:
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError("required_eval_hashes must be lowercase SHA-256 hex")
        expected = _canonical_sha256(self._body())
        if self.policy_sha256 != expected:
            raise ValueError("external policy_sha256 does not match its policy body")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "issued_at_ms": self.issued_at_ms,
            "immutable": self.immutable,
            "m9_gate_passed": self.m9_gate_passed,
            "approval_token": self.approval_token,
            "allowed_artifact_kinds": [kind.value for kind in self.allowed_artifact_kinds],
            "required_eval_hashes": list(self.required_eval_hashes),
            "revoked": self.revoked,
        }

    @property
    def approved(self) -> bool:
        """True only for a non-revoked, gate-passed policy with an active token."""

        token = self.approval_token.strip().lower()
        return (
            self.immutable
            and self.m9_gate_passed
            and not self.revoked
            and token not in _APPROVAL_TOKEN_DENYLIST
        )

    def allows_kind(self, kind: ArtifactKind) -> bool:
        """Whether this policy permits promoting an artifact of ``kind``."""

        return kind in self.allowed_artifact_kinds

    def verify_digest(self) -> None:
        """Recompute and verify the policy digest; fail closed on tamper."""

        expected = _canonical_sha256(self._body())
        if self.policy_sha256 != expected:
            raise ExternalPolicyIntegrityError(
                "external policy digest mismatch",
                policy_id=self.policy_id,
                expected_sha256=expected,
                actual_sha256=self.policy_sha256,
            )

    @classmethod
    def create(
        cls,
        *,
        policy_id: str,
        policy_version: int,
        issued_at_ms: int,
        m9_gate_passed: bool,
        approval_token: str,
        allowed_artifact_kinds: tuple[ArtifactKind, ...],
        required_eval_hashes: tuple[str, ...] = (),
        revoked: bool = False,
    ) -> ExternalPolicySnapshot:
        """Construct a policy with its canonical digest computed."""

        body = {
            "schema_version": EXTERNAL_POLICY_SCHEMA_VERSION,
            "policy_id": policy_id,
            "policy_version": policy_version,
            "issued_at_ms": issued_at_ms,
            "immutable": True,
            "m9_gate_passed": m9_gate_passed,
            "approval_token": approval_token,
            "allowed_artifact_kinds": [kind.value for kind in allowed_artifact_kinds],
            "required_eval_hashes": list(required_eval_hashes),
            "revoked": revoked,
        }
        return cls(
            policy_id=policy_id,
            policy_version=policy_version,
            issued_at_ms=issued_at_ms,
            m9_gate_passed=m9_gate_passed,
            approval_token=approval_token,
            allowed_artifact_kinds=allowed_artifact_kinds,
            required_eval_hashes=required_eval_hashes,
            revoked=revoked,
            policy_sha256=_canonical_sha256(body),
        )

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe descriptor."""

        return self.model_dump(mode="json")

    def write(self, path: Path | str) -> Path:
        """Write canonical policy JSON to ``path``."""

        destination = Path(path)
        destination.write_text(
            json.dumps(self.model_dump(mode="json"), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(cls, path: Path | str) -> ExternalPolicySnapshot:
        """Load and verify a policy JSON artifact from disk."""

        try:
            text = Path(path).read_text(encoding="utf-8")
            decoded = json.loads(text)
            if not isinstance(decoded, dict):
                raise ValueError("policy file is not a JSON object")
            policy = cls.model_validate_json(text)
            policy.verify_digest()
            return policy
        except ExternalPolicyIntegrityError:
            raise
        except Exception as exc:
            raise ExternalPolicyIntegrityError(
                f"external policy could not be loaded: {exc}", path=str(path)
            ) from exc


class M9ReleaseGateProof(StrictModel):
    """Immutable proof that M9 release gates evaluated a specific candidate.

    The pointer service accepts no bypass: the proof must pass its digest check,
    bind the exact candidate artifact hash and external policy digest/token, and
    back every required evaluation hash with verified on-disk evaluation files.
    """

    schema_version: Literal["m5.3.release_gate_proof.v1"] = RELEASE_GATE_PROOF_SCHEMA_VERSION
    proof_id: str = Field(min_length=1, max_length=200)
    release_gate_passed: bool
    candidate_artifact_sha256: str = Field(pattern=HEX_SHA256)
    evaluation_hashes: tuple[str, ...] = Field(default=(), max_length=256)
    policy_sha256: str = Field(pattern=HEX_SHA256)
    approval_token: str = Field(min_length=1, max_length=256)
    issued_at_ms: int = Field(ge=0)
    proof_sha256: str = Field(pattern=HEX_SHA256)

    @model_validator(mode="before")
    @classmethod
    def _coerce_proof_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        hashes = result.get("evaluation_hashes")
        if isinstance(hashes, list):
            result["evaluation_hashes"] = tuple(hashes)
            hashes = result["evaluation_hashes"]
        if not result.get("proof_sha256"):
            body = {
                "schema_version": result.get(
                    "schema_version", RELEASE_GATE_PROOF_SCHEMA_VERSION
                ),
                "proof_id": result.get("proof_id"),
                "release_gate_passed": result.get("release_gate_passed"),
                "candidate_artifact_sha256": result.get("candidate_artifact_sha256"),
                "evaluation_hashes": list(hashes) if isinstance(hashes, tuple) else [],
                "policy_sha256": result.get("policy_sha256"),
                "approval_token": result.get("approval_token"),
                "issued_at_ms": result.get("issued_at_ms"),
            }
            result["proof_sha256"] = _canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _proof_is_consistent(self) -> Self:
        if len(set(self.evaluation_hashes)) != len(self.evaluation_hashes):
            raise ValueError("gate proof evaluation_hashes must be unique")
        for digest in self.evaluation_hashes:
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError("evaluation_hashes must be lowercase SHA-256 hex")
        expected = _canonical_sha256(self._body())
        if self.proof_sha256 != expected:
            raise ValueError("release gate proof_sha256 does not match its body")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "proof_id": self.proof_id,
            "release_gate_passed": self.release_gate_passed,
            "candidate_artifact_sha256": self.candidate_artifact_sha256,
            "evaluation_hashes": list(self.evaluation_hashes),
            "policy_sha256": self.policy_sha256,
            "approval_token": self.approval_token,
            "issued_at_ms": self.issued_at_ms,
        }

    def verify_digest(self) -> None:
        """Recompute and verify the proof digest; fail closed on tamper."""

        expected = _canonical_sha256(self._body())
        if self.proof_sha256 != expected:
            raise ReleaseGateProofIntegrityError(
                "release gate proof digest mismatch",
                proof_id=self.proof_id,
                expected_sha256=expected,
                actual_sha256=self.proof_sha256,
            )

    @classmethod
    def create(
        cls,
        *,
        proof_id: str,
        release_gate_passed: bool,
        candidate_artifact_sha256: str,
        evaluation_hashes: tuple[str, ...],
        policy: ExternalPolicySnapshot,
        approval_token: str,
        issued_at_ms: int,
    ) -> M9ReleaseGateProof:
        """Construct a proof with canonical digest computed."""

        body = {
            "schema_version": RELEASE_GATE_PROOF_SCHEMA_VERSION,
            "proof_id": proof_id,
            "release_gate_passed": release_gate_passed,
            "candidate_artifact_sha256": candidate_artifact_sha256,
            "evaluation_hashes": list(evaluation_hashes),
            "policy_sha256": policy.policy_sha256,
            "approval_token": approval_token,
            "issued_at_ms": issued_at_ms,
        }
        return cls(
            proof_id=proof_id,
            release_gate_passed=release_gate_passed,
            candidate_artifact_sha256=candidate_artifact_sha256,
            evaluation_hashes=evaluation_hashes,
            policy_sha256=policy.policy_sha256,
            approval_token=approval_token,
            issued_at_ms=issued_at_ms,
            proof_sha256=_canonical_sha256(body),
        )

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe descriptor."""

        return self.model_dump(mode="json")

    def write(self, path: Path | str) -> Path:
        """Write canonical proof JSON to ``path``."""

        destination = Path(path)
        destination.write_text(
            json.dumps(self.model_dump(mode="json"), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(cls, path: Path | str) -> M9ReleaseGateProof:
        """Load and verify a release-gate proof JSON artifact from disk."""

        try:
            text = Path(path).read_text(encoding="utf-8")
            decoded = json.loads(text)
            if not isinstance(decoded, dict):
                raise ValueError("proof file is not a JSON object")
            proof = cls.model_validate_json(text)
            proof.verify_digest()
            return proof
        except ReleaseGateProofIntegrityError:
            raise
        except Exception as exc:
            raise ReleaseGateProofIntegrityError(
                f"release gate proof could not be loaded: {exc}", path=str(path)
            ) from exc


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "EXTERNAL_POLICY_SCHEMA_VERSION",
    "HEX_SHA256",
    "RELEASE_GATE_PROOF_SCHEMA_VERSION",
    "ArtifactContractError",
    "ArtifactFile",
    "ArtifactIntegrityError",
    "ArtifactKind",
    "ExternalPolicyIntegrityError",
    "ExternalPolicySnapshot",
    "M9ReleaseGateProof",
    "ReleaseGateProofIntegrityError",
    "ResearchArtifactContract",
    "build_artifact_contract",
    "compute_content_sha256",
    "file_sha256",
]
