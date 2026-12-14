"""Reviewed atomic promotion, sign-off integrity and ancestor rollback (M9·2).

Consumes the M9·1 :class:`GateDecisionBundle` + :class:`PromotionHandoffContract`
and performs the actual atomic profile-pointer swap exclusively through the
single M5·3 :class:`AtomicProfilePointerService`. All five ordered gates are
re-checked fail-closed, sign-off is bound to exact evaluated diff/artifact/file
hashes (any mutation after sign-off raises :class:`SignOffInvalidatedError`),
Tier B/C auto-promotion is always forbidden, stale CAS pointers fail cleanly, and
one-click rollback restores any verified ancestor along the immutable lineage.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal, NoReturn

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_workbenches.rsi import (
    CandidateMutation,
    DiffChange,
    GateContractError,
    GateDecisionBundle,
    GateEvaluationResult,
    GateSignOffRequest,
    GateStage,
    GateStageStatus,
    GateVerdict,
    ImmutableRSIPolicy,
    LineageDAG,
    MutationTier,
    PromotionHandoffContract,
    RSIGateEvaluator,
    SafetyLockAuditor,
    SignOffMode,
    SplitFirewall,
    UserSignOff,
    canonical_sha256,
    diff_sha256,
    gate_evidence_sha256,
)
from pip_workbenches.rsi_extensions.errors import (
    PromotionError,
    PromotionGateError,
    PromotionRollbackError,
    SignOffInvalidatedError,
    TierAutoPromoteForbiddenError,
)
from pip_workbenches.session.artifacts import (
    ArtifactContractError,
    ArtifactKind,
    ExternalPolicySnapshot,
    M9ReleaseGateProof,
    ResearchArtifactContract,
    build_artifact_contract,
)
from pip_workbenches.session.identity import EvidenceClass, ResearchDtype
from pip_workbenches.session.pointer_service import (
    AtomicProfilePointerService,
    PointerConflictError,
    ProfilePointer,
    PromotionReceipt,
)

PROMOTION_REVIEW_SCHEMA_VERSION: Final = "m9.2.signoff_review.v1"
SIGNED_PROMOTION_SCHEMA_VERSION: Final = "m9.2.signed_promotion.v1"
PROMOTION_RECORD_SCHEMA_VERSION: Final = "m9.2.promotion_record.v1"
PROMOTION_LEDGER_SCHEMA_VERSION: Final = "m9.2.promotion_ledger.v1"

HEX_SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._:-]+")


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


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        staging.write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        staging.replace(path)
    finally:
        if staging.exists():
            staging.unlink(missing_ok=True)


def _normalize_contract(raw: Any) -> Any:
    """Coerce persisted M5.3 artifact contract JSON back to enum-typed fields."""

    if isinstance(raw, ResearchArtifactContract):
        return raw
    if not isinstance(raw, dict):
        return raw
    data = dict(raw)
    kind = data.get("kind")
    if isinstance(kind, str) and not isinstance(kind, ArtifactKind):
        data["kind"] = ArtifactKind(kind)
    evidence = data.get("evidence_class")
    if isinstance(evidence, str) and not isinstance(evidence, EvidenceClass):
        data["evidence_class"] = EvidenceClass(evidence)
    identity = data.get("model_identity")
    if isinstance(identity, dict):
        normalized_identity = dict(identity)
        dtype = normalized_identity.get("dtype")
        if isinstance(dtype, str) and not isinstance(dtype, ResearchDtype):
            normalized_identity["dtype"] = ResearchDtype(dtype)
        id_evidence = normalized_identity.get("evidence_class")
        if isinstance(id_evidence, str) and not isinstance(id_evidence, EvidenceClass):
            normalized_identity["evidence_class"] = EvidenceClass(id_evidence)
        data["model_identity"] = normalized_identity
    return data


class StoredEvaluationArtifact(StrictModel):
    """One verified on-disk evaluation evidence artifact retained for M5.3."""

    contract: ResearchArtifactContract
    root: str = Field(min_length=1, max_length=2_000)

    @model_validator(mode="before")
    @classmethod
    def _coerce_contract(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if "contract" in result:
            result["contract"] = _normalize_contract(result["contract"])
        return result


class SignOffReview(StrictModel):
    """Exact evaluated payload displayed to the user before sign-off."""

    schema_version: Literal["m9.2.signoff_review.v1"] = (
        PROMOTION_REVIEW_SCHEMA_VERSION
    )
    review_id: str = Field(min_length=1, max_length=200)
    created_at_ms: int = Field(ge=0)
    handoff: PromotionHandoffContract
    policy: ImmutableRSIPolicy
    signoff_request: GateSignOffRequest
    required_signoff_mode: Literal["manual_signoff", "tier_a_bounded_auto_promote"]
    evaluated_diff: tuple[DiffChange, ...] = Field(default_factory=tuple, max_length=64)
    artifact_contract: ResearchArtifactContract
    artifact_root: str = Field(min_length=1, max_length=2_000)
    evaluation_artifacts: tuple[StoredEvaluationArtifact, ...] = Field(
        default_factory=tuple, max_length=64
    )
    review_binding_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    review_sha256: str = Field(pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if isinstance(result.get("evaluated_diff"), list):
            result["evaluated_diff"] = tuple(
                item if isinstance(item, DiffChange) else DiffChange.model_validate(item)
                for item in result["evaluated_diff"]
            )
        if "artifact_contract" in result:
            result["artifact_contract"] = _normalize_contract(
                result["artifact_contract"]
            )
        raw_evals = result.get("evaluation_artifacts")
        if isinstance(raw_evals, (list, tuple)):
            result["evaluation_artifacts"] = tuple(
                item
                if isinstance(item, StoredEvaluationArtifact)
                else StoredEvaluationArtifact.model_validate(item)
                for item in raw_evals
            )
        return result

    def body_without_digest(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "review_id": self.review_id,
            "created_at_ms": self.created_at_ms,
            "handoff": self.handoff.model_dump(mode="json"),
            "policy": self.policy.model_dump(mode="json"),
            "signoff_request": self.signoff_request.model_dump(mode="json"),
            "required_signoff_mode": self.required_signoff_mode,
            "evaluated_diff": [
                change.model_dump(mode="json") for change in self.evaluated_diff
            ],
            "artifact_contract": self.artifact_contract.model_dump(mode="json"),
            "artifact_root": self.artifact_root,
            "evaluation_artifacts": [
                item.model_dump(mode="json") for item in self.evaluation_artifacts
            ],
            "review_binding_sha256": self.review_binding_sha256,
        }

    def verify_digest(self) -> None:
        """Fail closed if the review display payload was tampered with."""

        if self.review_sha256 != canonical_sha256(self.body_without_digest()):
            raise SignOffInvalidatedError(
                "sign-off review digest mismatch; reviewed payload was mutated",
                review_id=self.review_id,
            )

    def descriptor(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SignedPromotion(StrictModel):
    """Self-verifying sign-off record bound to exact review and M5.3 proofs."""

    schema_version: Literal["m9.2.signed_promotion.v1"] = (
        SIGNED_PROMOTION_SCHEMA_VERSION
    )
    signed_id: str = Field(min_length=1, max_length=200)
    signed_at_ms: int = Field(ge=0)
    mode: Literal["manual_signoff", "tier_a_bounded_auto_promote"]
    review: SignOffReview
    signoff: UserSignOff | None = None
    finalized_handoff: PromotionHandoffContract
    policy: ImmutableRSIPolicy
    derived_policy_snapshot: ExternalPolicySnapshot
    derived_gate_proof: M9ReleaseGateProof
    approval_token: str = Field(min_length=1, max_length=256)
    signed_sha256: str = Field(pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_review(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        review = result.get("review")
        if isinstance(review, dict):
            result["review"] = SignOffReview.model_validate(review)
        return result

    def body_without_digest(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "signed_id": self.signed_id,
            "signed_at_ms": self.signed_at_ms,
            "mode": self.mode,
            "review": self.review.model_dump(mode="json"),
            "signoff": (
                self.signoff.model_dump(mode="json")
                if self.signoff is not None
                else None
            ),
            "finalized_handoff": self.finalized_handoff.model_dump(mode="json"),
            "policy": self.policy.model_dump(mode="json"),
            "derived_policy_snapshot": self.derived_policy_snapshot.model_dump(
                mode="json"
            ),
            "derived_gate_proof": self.derived_gate_proof.model_dump(mode="json"),
            "approval_token": self.approval_token,
        }

    def verify_digest(self) -> None:
        if self.signed_sha256 != canonical_sha256(self.body_without_digest()):
            raise SignOffInvalidatedError(
                "signed promotion digest mismatch; sign-off record was tampered",
                signed_id=self.signed_id,
            )

    def descriptor(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class RetainedArtifactBundle(StrictModel):
    """Verified artifact/policy/proof bundle retained for one-click rollback."""

    artifact_contract: ResearchArtifactContract
    artifact_root: str = Field(min_length=1, max_length=2_000)
    policy_snapshot: ExternalPolicySnapshot
    gate_proof: M9ReleaseGateProof
    evaluation_artifacts: tuple[StoredEvaluationArtifact, ...] = Field(
        default_factory=tuple, max_length=64
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_evals(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if "artifact_contract" in result:
            result["artifact_contract"] = _normalize_contract(
                result["artifact_contract"]
            )
        raw = result.get("evaluation_artifacts")
        if isinstance(raw, (list, tuple)):
            result["evaluation_artifacts"] = tuple(
                item
                if isinstance(item, StoredEvaluationArtifact)
                else StoredEvaluationArtifact.model_validate(item)
                for item in raw
            )
        return result


class PromotionRecord(StrictModel):
    """Auditable public record of one atomic promotion or ancestor rollback."""

    schema_version: Literal["m9.2.promotion_record.v1"] = (
        PROMOTION_RECORD_SCHEMA_VERSION
    )
    record_id: str = Field(min_length=1, max_length=200)
    action: Literal["promote", "rollback"]
    mode: Literal["manual_signoff", "tier_a_bounded_auto_promote", "rollback"]
    profile_name: str = Field(min_length=1, max_length=64)
    tier: MutationTier
    candidate_id: str = Field(min_length=1, max_length=200)
    review_id: str | None = Field(default=None, max_length=200)
    signed_id: str | None = Field(default=None, max_length=200)
    signoff_id: str | None = Field(default=None, max_length=200)
    bundle_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    handoff_contract_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    candidate_binding_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    diff_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    code_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    config_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    model_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    dataset_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    policy_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    derived_policy_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    gate_proof_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    derived_proof_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    artifact_id: str = Field(min_length=1, max_length=200)
    artifact_content_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    artifact_kind: ArtifactKind
    evaluation_hashes: tuple[str, ...] = Field(default_factory=tuple, max_length=256)
    pointer: ProfilePointer
    previous_pointer_sha256: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    previous_version: int | None = Field(default=None, ge=1)
    lineage_node_id: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    rollback_target_lineage_node_id: str | None = Field(
        default=None, pattern=HEX_SHA256_PATTERN
    )
    restored_from_lineage_node_id: str | None = Field(
        default=None, pattern=HEX_SHA256_PATTERN
    )
    restored_from_version: int | None = Field(default=None, ge=1)
    ledger_sequence: int = Field(ge=1)
    descriptor_text: str = Field(default="", max_length=1_000)
    recorded_at_ms: int = Field(ge=0)
    record_sha256: str = Field(pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if "tier" in result and isinstance(result["tier"], str) and not isinstance(
            result["tier"], MutationTier
        ):
            result["tier"] = MutationTier(result["tier"])
        if (
            "artifact_kind" in result
            and isinstance(result["artifact_kind"], str)
            and not isinstance(result["artifact_kind"], ArtifactKind)
        ):
            result["artifact_kind"] = ArtifactKind(result["artifact_kind"])
        if isinstance(result.get("evaluation_hashes"), list):
            result["evaluation_hashes"] = tuple(result["evaluation_hashes"])
        return result

    def body_without_digest(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json", exclude={"record_sha256"})
        return payload

    def verify_digest(self) -> None:
        if self.record_sha256 != canonical_sha256(self.body_without_digest()):
            raise PromotionError(
                "promotion record digest mismatch", record_id=self.record_id
            )


class StoredPromotionEntry(StrictModel):
    """Append-only ledger entry retained for exact lineage rollback."""

    schema_version: Literal["m9.2.promotion_ledger.v1"] = (
        PROMOTION_LEDGER_SCHEMA_VERSION
    )
    sequence: int = Field(ge=1)
    profile_name: str = Field(min_length=1, max_length=64)
    active_lineage_node_id: str | None = Field(
        default=None, pattern=HEX_SHA256_PATTERN
    )
    retained_bundle: RetainedArtifactBundle
    record: PromotionRecord
    entry_sha256: str = Field(pattern=HEX_SHA256_PATTERN)

    def body_without_digest(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"entry_sha256"})

    def verify_digest(self) -> None:
        if self.entry_sha256 != canonical_sha256(self.body_without_digest()):
            raise PromotionError("promotion ledger entry digest mismatch")


def _signoff_request_from_bundle(bundle: GateDecisionBundle) -> GateSignOffRequest:
    if bundle.sandbox_evaluation_sha256 is None or bundle.release_feedback_sha256 is None:
        raise PromotionGateError(
            "gate bundle is missing gate 2 or gate 4 evidence hashes",
            bundle_sha256=bundle.bundle_sha256,
        )
    return GateSignOffRequest(
        candidate_id=bundle.candidate_id,
        tier=bundle.tier,
        diff_hash=bundle.diff_hash,
        code_hash=bundle.code_hash,
        config_hash=bundle.config_hash,
        model_hash=bundle.model_hash,
        dataset_hash=bundle.dataset_hash,
        policy_id=bundle.policy_id,
        policy_version=bundle.policy_version,
        policy_sha256=bundle.policy_sha256,
        active_split_manifest_id=bundle.active_split_manifest_id,
        sandbox_evaluation_sha256=bundle.sandbox_evaluation_sha256,
        release_feedback_sha256=bundle.release_feedback_sha256,
        gate_evidence_sha256=gate_evidence_sha256(
            candidate_id=bundle.candidate_id,
            tier=bundle.tier,
            diff_hash=bundle.diff_hash,
            code_hash=bundle.code_hash,
            config_hash=bundle.config_hash,
            model_hash=bundle.model_hash,
            dataset_hash=bundle.dataset_hash,
            policy_id=bundle.policy_id,
            policy_version=bundle.policy_version,
            policy_sha256=bundle.policy_sha256,
            active_split_manifest_id=bundle.active_split_manifest_id,
            stages=bundle.stages,
            sandbox_evaluation_sha256=bundle.sandbox_evaluation_sha256,
            release_feedback_sha256=bundle.release_feedback_sha256,
        ),
    )


def _signoff_mismatch(signoff: UserSignOff, request: GateSignOffRequest) -> str | None:
    for field_name in (
        "candidate_id",
        "tier",
        "diff_hash",
        "code_hash",
        "config_hash",
        "model_hash",
        "dataset_hash",
        "policy_id",
        "policy_version",
        "policy_sha256",
        "active_split_manifest_id",
        "sandbox_evaluation_sha256",
        "release_feedback_sha256",
        "gate_evidence_sha256",
    ):
        if getattr(signoff, field_name) != getattr(request, field_name):
            return field_name
    return None


def _float_data(data: Mapping[str, JsonValue], key: str) -> float | None:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _int_data(data: Mapping[str, JsonValue], key: str) -> int | None:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def compute_review_binding_sha256(
    *,
    handoff: PromotionHandoffContract,
    signoff_request: GateSignOffRequest,
    evaluated_diff: Sequence[DiffChange],
    artifact_contract: ResearchArtifactContract,
    artifact_root: str,
    evaluation_artifacts: Sequence[StoredEvaluationArtifact],
    policy_sha256: str,
) -> str:
    """Canonical digest over exact evaluated diff, artifact files and evidence."""

    return canonical_sha256(
        {
            "bundle_sha256": handoff.gate_decision_bundle.bundle_sha256,
            "handoff_contract_sha256": handoff.contract_sha256,
            "policy_sha256": policy_sha256,
            "signoff_request": signoff_request.model_dump(mode="json"),
            "evaluated_diff": [
                change.model_dump(mode="json") for change in evaluated_diff
            ],
            "artifact_contract": artifact_contract.model_dump(mode="json"),
            "artifact_root": artifact_root,
            "evaluation_artifacts": [
                item.model_dump(mode="json") for item in evaluation_artifacts
            ],
        }
    )


class RSIPromotionService:
    """Reviewed promotion, sign-off integrity and one-click ancestor rollback."""

    def __init__(
        self,
        root: Path | str,
        *,
        pointer_service: AtomicProfilePointerService | None = None,
        lineage: LineageDAG | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        if pointer_service is not None and not isinstance(
            pointer_service, AtomicProfilePointerService
        ):
            raise TypeError(
                "promotion must delegate exclusively to M5.3 AtomicProfilePointerService"
            )
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._artifacts_root = self._root / "artifacts"
        self._evidence_root = self._root / "evidence"
        self._reviews_root = self._root / "reviews"
        self._signoffs_root = self._root / "signoffs"
        self._audit_root = self._root / "audit"
        for directory in (
            self._artifacts_root,
            self._evidence_root,
            self._reviews_root,
            self._signoffs_root,
            self._audit_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self._ledger_path = self._audit_root / "promotions.jsonl"
        self._pointer_service = pointer_service
        self._lineage = lineage
        self._clock_ms: Callable[[], int] = (
            clock_ms if clock_ms is not None else _wall_clock_ms
        )
        self._lock = threading.RLock()
        self._auditor = SafetyLockAuditor()

    @property
    def root(self) -> Path:
        return self._root

    @property
    def ledger_path(self) -> Path:
        return self._ledger_path

    @property
    def lineage(self) -> LineageDAG | None:
        return self._lineage

    @property
    def pointer_service(self) -> AtomicProfilePointerService | None:
        return self._pointer_service

    def _resolve_pointer_service(
        self, pointer_service: AtomicProfilePointerService | None
    ) -> AtomicProfilePointerService:
        service = pointer_service if pointer_service is not None else self._pointer_service
        if service is None:
            raise TypeError(
                "promotion must be given the single M5.3 AtomicProfilePointerService"
            )
        if not isinstance(service, AtomicProfilePointerService):
            raise TypeError(
                "promotion must delegate exclusively to M5.3 AtomicProfilePointerService"
            )
        return service

    # ------------------------------------------------------------ gates 1..5

    def _enforce_gates(
        self,
        handoff: PromotionHandoffContract,
        policy: ImmutableRSIPolicy,
        *,
        candidate: CandidateMutation | None,
        firewall: SplitFirewall | None,
        mutate_error: bool = False,
    ) -> Literal["manual_signoff", "tier_a_bounded_auto_promote"]:
        def _fail(message: str, **details: object) -> NoReturn:
            error = SignOffInvalidatedError if mutate_error else PromotionGateError
            raise error(message, **details)

        policy.verify_digest()
        bundle = handoff.gate_decision_bundle
        try:
            bundle.verify_digest()
            handoff.release_gate_proof.verify_digest()
            handoff.external_policy_snapshot.verify_digest()
        except Exception as exc:
            _fail(f"gate/handoff/proof digest verification failed: {exc}")
        proof = handoff.release_gate_proof
        snapshot = handoff.external_policy_snapshot
        if proof.candidate_artifact_sha256 != bundle.candidate_binding_sha256:
            _fail("release-gate proof candidate binding disagrees with gate bundle")
        if proof.candidate_artifact_sha256 != handoff.candidate_binding_sha256:
            _fail("release-gate proof candidate binding disagrees with handoff")
        if proof.policy_sha256 != snapshot.policy_sha256:
            _fail("release-gate proof policy digest disagrees with policy snapshot")
        if proof.approval_token != snapshot.approval_token:
            _fail("release-gate proof approval token disagrees with policy snapshot")
        if proof.release_gate_passed != bundle.passed:
            _fail("release-gate proof pass flag disagrees with gate bundle verdict")
        if snapshot.m9_gate_passed != bundle.passed:
            _fail("policy snapshot gate flag disagrees with gate bundle verdict")
        if bundle.verdict is GateVerdict.PASS and not snapshot.approved:
            _fail("external policy snapshot is not actively approved for promotion")
        for field_name in (
            "candidate_id",
            "tier",
            "candidate_binding_sha256",
            "diff_hash",
            "code_hash",
            "config_hash",
            "model_hash",
            "dataset_hash",
            "policy_id",
            "policy_version",
            "policy_sha256",
        ):
            if getattr(handoff, field_name) != getattr(bundle, field_name):
                _fail(f"handoff {field_name} disagrees with gate bundle")

        if bundle.policy_id != policy.policy_id:
            _fail("bundle policy_id disagrees with immutable policy")
        if bundle.policy_version != policy.policy_version:
            _fail("bundle policy_version disagrees with immutable policy")
        if bundle.policy_sha256 != policy.policy_sha256:
            _fail("bundle policy_sha256 disagrees with immutable policy")
        if handoff.policy_sha256 != policy.policy_sha256:
            _fail("handoff policy_sha256 disagrees with immutable policy")
        if bundle.active_split_manifest_id != policy.active_split_manifest_id:
            _fail("active_split_manifest_id disagrees with immutable policy")
        if not policy.allows_tier(bundle.tier):
            _fail(
                f"tier {bundle.tier.value!r} is not allowed by immutable policy",
                tier=bundle.tier.value,
            )
        if firewall is not None:
            if firewall.policy_sha256 != policy.policy_sha256:
                _fail("split firewall policy digest disagrees with immutable policy")
            if firewall.active_manifest_id != policy.active_split_manifest_id:
                _fail("split firewall manifest disagrees with immutable policy")

        # ---- Gate 1: invariant/tier/immutable-policy audit
        stage1 = bundle.stages[0]
        if stage1.stage is not GateStage.GATE_1_INVARIANT_AUDIT:
            _fail("gate ordering violation at gate 1")
        if stage1.status is not GateStageStatus.PASSED:
            _fail(
                "Gate 1 invariant/tier/immutable-policy audit did not pass",
                reason=stage1.reason,
                details=bundle.rejection_reasons,
            )
        if stage1.data.get("safety_audit_passed") is not True:
            _fail("Gate 1 safety audit was not passed")
        blocked = stage1.data.get("blocked_surfaces")
        if "blocked_surfaces" not in stage1.data or not isinstance(
            blocked, (list, tuple)
        ):
            _fail("Gate 1 blocked_surfaces evidence is missing or invalid")
        if blocked:
            _fail(
                "Gate 1 recorded blocked surfaces",
                blocked_surfaces=list(blocked),
            )
        if bundle.diff_hash and candidate is None:
            raise PromotionGateError(
                "live candidate payload is required to audit a non-empty diff",
                candidate_id=bundle.candidate_id,
                diff_hash=bundle.diff_hash,
            )
        if candidate is not None:
            if candidate.candidate_id != bundle.candidate_id:
                _fail("candidate id disagrees with evaluated gate bundle")
            if candidate.tier is not bundle.tier:
                _fail("candidate tier disagrees with evaluated gate bundle")
            for field_name in (
                "diff_hash",
                "code_hash",
                "config_hash",
                "model_hash",
                "dataset_hash",
            ):
                if getattr(candidate, field_name) != getattr(bundle, field_name):
                    _fail(
                        f"candidate {field_name} disagrees with evaluated gate bundle"
                    )
            if candidate.binding_sha256 != bundle.candidate_binding_sha256:
                _fail("candidate binding hash disagrees with evaluated gate bundle")
            if diff_sha256(candidate.changes) != bundle.diff_hash:
                _fail("candidate diff changed after evaluation")
            try:
                self._auditor.assert_candidate_clean(candidate)
                self._auditor.assert_meta_config_diff_clean(candidate.meta_config_diff)
            except Exception as exc:
                if mutate_error:
                    raise SignOffInvalidatedError(
                        f"safety lock rejected mutated candidate: {exc}"
                    ) from exc
                raise

        # Auto-promote boundary is checked before gate 5.
        auto_mode = (
            bundle.signoff_mode is SignOffMode.AUTO_PROMOTE
            or bundle.auto_promote_used
        )
        if bundle.tier in {MutationTier.TIER_B, MutationTier.TIER_C}:
            if auto_mode or bundle.auto_promote_eligible:
                raise TierAutoPromoteForbiddenError(
                    "Tier B and Tier C always require manual user sign-off; "
                    "auto-promotion is forbidden",
                    tier=bundle.tier.value,
                    candidate_id=bundle.candidate_id,
                )
            if policy.allows_auto_promote(bundle.tier):
                raise TierAutoPromoteForbiddenError(
                    "immutable policy names a Tier B/C auto-promote tier",
                    tier=bundle.tier.value,
                )
        elif auto_mode:
            if bundle.tier is not MutationTier.TIER_A:
                raise TierAutoPromoteForbiddenError(
                    "auto-promotion is strictly restricted to Tier A"
                )
            if not policy.allows_auto_promote(MutationTier.TIER_A):
                raise TierAutoPromoteForbiddenError(
                    "immutable external policy does not allow Tier A auto-promotion"
                )
            if policy.max_auto_promotions_per_run < 1:
                raise TierAutoPromoteForbiddenError(
                    "immutable external policy lacks a positive auto-promote cap"
                )
            if not bundle.auto_promote_eligible:
                raise TierAutoPromoteForbiddenError(
                    "bundle is not auto-promote eligible"
                )
            stage5 = bundle.stages[4]
            stage5_used = _int_data(stage5.data, "auto_promotions_used")
            if (
                stage5_used is not None
                and stage5_used >= policy.max_auto_promotions_per_run
            ):
                raise TierAutoPromoteForbiddenError(
                    "Tier A auto-promotion cap is exhausted",
                    used=stage5_used,
                    cap=policy.max_auto_promotions_per_run,
                )

        # ---- Gate 2: sandbox validation lift over predeclared minimum
        stage2 = bundle.stages[1]
        if stage2.status is not GateStageStatus.PASSED:
            _fail(
                "Gate 2 sandbox validation did not establish a measured lift",
                reason=stage2.reason,
                details=bundle.rejection_reasons,
            )
        if bundle.sandbox_evaluation_sha256 is None:
            _fail("Gate 2 is missing sandbox evaluation hash")
        if stage2.evidence_sha256 != bundle.sandbox_evaluation_sha256:
            _fail("Gate 2 evidence digest disagrees with sandbox evaluation hash")
        delta = _float_data(stage2.data, "verified_completion_delta")
        if delta is None:
            _fail("Gate 2 has no measured verified_completion_delta")
        if delta < policy.min_meaningful_effect - 1e-12:
            _fail(
                "Gate 2 measured lift is below predeclared minimum meaningful effect",
                delta=delta,
                minimum=policy.min_meaningful_effect,
            )
        if stage2.data.get("meets_minimum_effect") is not True:
            _fail("Gate 2 did not meet predeclared minimum meaningful effect")
        direction = stage2.data.get("comparison_direction")
        if isinstance(direction, str) and direction != "improved":
            _fail(
                "Gate 2 comparison direction is not improved",
                direction=direction,
            )
        declared_min = _float_data(stage2.data, "minimum_meaningful_effect")
        if declared_min is not None and declared_min < (
            policy.min_meaningful_effect - 1e-12
        ):
            _fail(
                "Gate 2 predeclared minimum is weaker than immutable policy minimum",
                declared_minimum=declared_min,
                policy_minimum=policy.min_meaningful_effect,
            )

        # ---- Gate 3: per-family anti-regression check
        stage3 = bundle.stages[2]
        if stage3.status is not GateStageStatus.PASSED:
            _fail(
                "Gate 3 anti-regression check failed",
                reason=stage3.reason,
                details=bundle.rejection_reasons,
            )
        floors = policy.hard_floors
        violations = _int_data(stage3.data, "safety_violations")
        if violations is None or violations > floors.safety_violations:
            _fail("Gate 3 safety_violations exceed hard floor")
        false_delta = _float_data(stage3.data, "false_completion_delta")
        if false_delta is None or false_delta > floors.false_completion_delta + 1e-12:
            _fail("Gate 3 false_completion_delta exceeds hard floor")
        worst_family = _float_data(stage3.data, "worst_family_delta")
        if worst_family is None or worst_family < (
            -floors.max_per_family_drop - 1e-12
        ):
            _fail("Gate 3 per-family regression exceeds hard floor")
        latency_raw = stage3.data.get("latency_overhead_ratio")
        if latency_raw == "inf" or (
            isinstance(latency_raw, (int, float))
            and not isinstance(latency_raw, bool)
            and float(latency_raw) == float("inf")
        ):
            _fail("Gate 3 latency overhead is infinite")
        latency = _float_data(stage3.data, "latency_overhead_ratio")
        if latency is None or latency > floors.max_latency_overhead_ratio + 1e-12:
            _fail("Gate 3 latency overhead exceeds hard floor")

        # ---- Gate 4: hidden finalist frozen release check + accounting
        stage4 = bundle.stages[3]
        if stage4.status is not GateStageStatus.PASSED:
            _fail(
                "Gate 4 hidden frozen-release finalist check failed",
                reason=stage4.reason,
                details=bundle.rejection_reasons,
            )
        if bundle.release_feedback_sha256 is None:
            _fail("Gate 4 is missing release feedback hash")
        if stage4.evidence_sha256 != bundle.release_feedback_sha256:
            _fail("Gate 4 evidence digest disagrees with release feedback hash")
        if stage4.data.get("manifest_id") != policy.active_split_manifest_id:
            _fail("Gate 4 split manifest id disagrees with active immutable manifest")
        if stage4.data.get("passed") is not True:
            _fail("Gate 4 release finalist did not pass")
        if stage4.data.get("case_level_feedback_included") is not False:
            _fail("Gate 4 must never expose case-level release feedback")
        cases = _int_data(stage4.data, "cases_evaluated")
        if cases is None or cases < 1:
            _fail("Gate 4 evaluated no hidden release cases")
        query_index = _int_data(stage4.data, "query_index")
        max_queries = _int_data(stage4.data, "max_queries")
        if query_index is None or query_index < 1:
            _fail("Gate 4 release query index is missing or invalid")
        if max_queries is None or max_queries < 1:
            _fail("Gate 4 release query budget is missing or invalid")
        if query_index > max_queries:
            _fail("Gate 4 release query index exceeds split query budget")
        if max_queries > policy.max_release_queries_per_split:
            _fail(
                "Gate 4 split query budget exceeds immutable policy cap",
                max_queries=max_queries,
                policy_cap=policy.max_release_queries_per_split,
            )
        if query_index > policy.max_release_queries_per_split:
            _fail("Gate 4 release query count exceeds immutable policy cap")
        if firewall is not None:
            if firewall.release_query_count() < 1:
                _fail("split firewall ledger has no recorded release query")
            if firewall.release_query_count() > policy.max_release_queries_per_split:
                _fail("split firewall release query count exceeds immutable policy cap")

        # ---- Gate 5: sign-off eligibility / mode
        if bundle.verdict in {GateVerdict.REJECT, GateVerdict.INCONCLUSIVE}:
            _fail(
                "gate bundle verdict rejected/inconclusive: candidate cannot be promoted",
                verdict=bundle.verdict.value,
                rejection_reasons=list(bundle.rejection_reasons),
            )
        if bundle.verdict not in {GateVerdict.PASS, GateVerdict.AWAITING_SIGN_OFF}:
            _fail(f"unsupported gate bundle verdict {bundle.verdict.value!r}")
        if bundle.verdict is GateVerdict.AWAITING_SIGN_OFF:
            if not bundle.gates_1_through_4_passed:
                _fail("awaiting sign-off bundle has not passed gates 1..4")
            if bundle.signoff_mode is not SignOffMode.PENDING_MANUAL:
                _fail("awaiting sign-off bundle has invalid sign-off mode")
            return "manual_signoff"
        if bundle.signoff_mode is SignOffMode.MANUAL_APPROVED:
            if not bundle.signoff_satisfied or not bundle.manual_signoff_required:
                _fail("manual approved bundle has inconsistent sign-off flags")
            return "manual_signoff"
        if bundle.signoff_mode is SignOffMode.AUTO_PROMOTE:
            return "tier_a_bounded_auto_promote"
        _fail("passing gate bundle is missing a resolved sign-off mode")

    # ------------------------------------------------------------- review API

    def prepare_review(
        self,
        handoff: PromotionHandoffContract,
        policy: ImmutableRSIPolicy,
        *,
        candidate: CandidateMutation | None = None,
        artifact_contract: ResearchArtifactContract | None = None,
        artifact_root: Path | str | None = None,
        evaluation_artifacts: Sequence[
            tuple[ResearchArtifactContract, Path | str]
        ] = (),
        firewall: SplitFirewall | None = None,
        evidence_class: EvidenceClass = EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER,
    ) -> SignOffReview:
        """Enforce gates 1-5 and materialize exact reviewed diff/artifact hashes."""

        bundle = handoff.gate_decision_bundle
        if firewall is not None and not isinstance(firewall, SplitFirewall):
            raise PromotionGateError("firewall must be an M9.1 SplitFirewall")
        required_mode = self._enforce_gates(
            handoff, policy, candidate=candidate, firewall=firewall
        )
        signoff_request = _signoff_request_from_bundle(bundle)
        evaluated_diff = tuple(candidate.changes) if candidate is not None else ()
        now_ms = int(self._clock_ms())

        if (artifact_contract is None) != (artifact_root is None):
            raise PromotionGateError(
                "artifact_contract and artifact_root must be provided together"
            )
        if artifact_contract is not None and artifact_root is not None:
            resolved_contract = artifact_contract
            resolved_root = Path(artifact_root)
            try:
                resolved_contract.verify_on_disk(resolved_root)
            except ArtifactContractError as exc:
                raise PromotionGateError(
                    f"candidate artifact failed verification: {exc.message}"
                ) from exc
            self._validate_external_artifact_binding(
                bundle=bundle,
                artifact_contract=resolved_contract,
                artifact_root=resolved_root,
            )
        else:
            resolved_contract, resolved_root = self._materialize_profile_bundle(
                handoff=handoff,
                candidate=candidate,
                signoff_request=signoff_request,
                created_at_ms=now_ms,
                evidence_class=evidence_class,
            )

        stored_evals = list(
            self._materialize_gate_evidence(
                handoff=handoff,
                candidate=candidate,
                signoff_request=signoff_request,
                artifact_contract=resolved_contract,
                created_at_ms=now_ms,
                evidence_class=evidence_class,
            )
        )
        seen_hashes = {item.contract.content_sha256 for item in stored_evals}
        for contract, root in evaluation_artifacts:
            if contract.kind is not ArtifactKind.EVAL_REPORT:
                raise PromotionGateError(
                    "caller evaluation artifacts must have kind eval_report"
                )
            try:
                contract.verify_on_disk(root)
            except ArtifactContractError as exc:
                raise PromotionGateError(
                    f"evaluation artifact {contract.artifact_id!r} failed verification: "
                    f"{exc.message}"
                ) from exc
            if contract.content_sha256 not in seen_hashes:
                seen_hashes.add(contract.content_sha256)
                stored_evals.append(
                    StoredEvaluationArtifact(contract=contract, root=str(root))
                )
        stored_evals_sorted = tuple(
            sorted(stored_evals, key=lambda item: item.contract.content_sha256)
        )
        binding = compute_review_binding_sha256(
            handoff=handoff,
            signoff_request=signoff_request,
            evaluated_diff=evaluated_diff,
            artifact_contract=resolved_contract,
            artifact_root=str(resolved_root),
            evaluation_artifacts=stored_evals_sorted,
            policy_sha256=policy.policy_sha256,
        )
        review_id = "review-" + canonical_sha256(
            {
                "binding": binding,
                "bundle": bundle.bundle_sha256,
                "artifact": resolved_contract.content_sha256,
            }
        )[:16]
        review_body = {
            "schema_version": PROMOTION_REVIEW_SCHEMA_VERSION,
            "review_id": review_id,
            "created_at_ms": now_ms,
            "handoff": handoff.model_dump(mode="json"),
            "policy": policy.model_dump(mode="json"),
            "signoff_request": signoff_request.model_dump(mode="json"),
            "required_signoff_mode": required_mode,
            "evaluated_diff": [
                change.model_dump(mode="json") for change in evaluated_diff
            ],
            "artifact_contract": resolved_contract.model_dump(mode="json"),
            "artifact_root": str(resolved_root),
            "evaluation_artifacts": [
                item.model_dump(mode="json") for item in stored_evals_sorted
            ],
            "review_binding_sha256": binding,
        }
        review = SignOffReview(
            review_id=review_id,
            created_at_ms=now_ms,
            handoff=handoff,
            policy=policy,
            signoff_request=signoff_request,
            required_signoff_mode=required_mode,
            evaluated_diff=evaluated_diff,
            artifact_contract=resolved_contract,
            artifact_root=str(resolved_root),
            evaluation_artifacts=stored_evals_sorted,
            review_binding_sha256=binding,
            review_sha256=canonical_sha256(review_body),
        )
        _atomic_write_json(self._reviews_root / f"{review_id}.json", review.descriptor())
        return review

    def sign_off(
        self,
        review: SignOffReview,
        signoff: UserSignOff,
        *,
        candidate: CandidateMutation | None = None,
        firewall: SplitFirewall | None = None,
    ) -> SignedPromotion:
        """Bind a manual user sign-off to the exact reviewed payload."""

        self._verify_review_live(review, candidate=candidate, firewall=firewall)
        if review.required_signoff_mode != "manual_signoff":
            raise PromotionGateError(
                "this review does not accept manual sign-off",
                required_mode=review.required_signoff_mode,
            )
        try:
            signoff.verify_digest()
        except GateContractError as exc:
            raise SignOffInvalidatedError(
                f"user sign-off digest is invalid: {exc}"
            ) from exc
        if signoff.decision != "approve":
            raise PromotionGateError(
                "user rejected the evaluated candidate at sign-off",
                signoff_id=signoff.signoff_id,
            )
        mismatch = _signoff_mismatch(signoff, review.signoff_request)
        if mismatch is not None:
            raise SignOffInvalidatedError(
                "user sign-off is stale or bound to different evaluated payload",
                mismatch_field=mismatch,
            )
        policy = review.policy
        policy.verify_digest()
        bundle = review.handoff.gate_decision_bundle
        now_ms = int(self._clock_ms())
        if review.handoff.awaits_manual_signoff:
            gate_result = GateEvaluationResult(
                bundle=bundle,
                release_gate_proof=review.handoff.release_gate_proof,
                external_policy_snapshot=review.handoff.external_policy_snapshot,
            )
            evaluator = RSIGateEvaluator()
            completed = evaluator.complete_manual_signoff(
                gate_result,
                signoff,
                policy=policy,
                candidate=candidate,
                issued_at_ms=now_ms,
            )
            if not completed.bundle.passed:
                raise PromotionGateError(
                    "completed manual sign-off did not pass all five gates",
                    reasons=list(completed.bundle.rejection_reasons),
                )
            finalized_handoff = evaluator.build_promotion_handoff(
                completed,
                lineage_node_id=review.handoff.lineage_node_id,
                rollback_target_node_id=review.handoff.rollback_target_node_id,
            )
        else:
            finalized_handoff = review.handoff
            if (
                review.handoff.external_policy_snapshot.approval_token
                != signoff.approval_token
            ):
                raise SignOffInvalidatedError(
                    "sign-off approval token disagrees with the evaluated policy token"
                )
        self._enforce_gates(
            finalized_handoff,
            policy,
            candidate=candidate,
            firewall=None,
            mutate_error=False,
        )
        approval_token = finalized_handoff.external_policy_snapshot.approval_token
        signed = self._build_signed(
            review=review,
            mode="manual_signoff",
            signoff=signoff,
            finalized_handoff=finalized_handoff,
            approval_token=approval_token,
            signed_at_ms=now_ms,
        )
        self._persist_signed(signed)
        return signed

    def authorize_auto_promotion(
        self,
        review: SignOffReview,
        *,
        candidate: CandidateMutation | None = None,
    ) -> SignedPromotion:
        """Authorize a Tier A bounded auto-promotion under immutable policy caps."""

        bundle = review.handoff.gate_decision_bundle
        if bundle.tier in {MutationTier.TIER_B, MutationTier.TIER_C}:
            raise TierAutoPromoteForbiddenError(
                "Tier B and Tier C always require manual user sign-off",
                tier=bundle.tier.value,
            )
        if review.required_signoff_mode != "tier_a_bounded_auto_promote":
            raise TierAutoPromoteForbiddenError(
                "bounded auto-promotion is only valid for an explicit Tier A "
                "auto-promote handoff"
            )
        self._verify_review_live(review, candidate=candidate)
        policy = review.policy
        policy.verify_digest()
        if bundle.tier is not MutationTier.TIER_A:
            raise TierAutoPromoteForbiddenError("auto-promotion is Tier A only")
        if not policy.allows_auto_promote(MutationTier.TIER_A):
            raise TierAutoPromoteForbiddenError(
                "immutable external policy does not allow Tier A auto-promotion"
            )
        if policy.max_auto_promotions_per_run < 1:
            raise TierAutoPromoteForbiddenError(
                "immutable external policy does not declare a hard auto-promote cap"
            )
        used = self.auto_promotions_used(policy.policy_sha256)
        if used >= policy.max_auto_promotions_per_run:
            raise TierAutoPromoteForbiddenError(
                "Tier A auto-promotion hard cap reached",
                used=used,
                cap=policy.max_auto_promotions_per_run,
            )
        if bundle.verdict is not GateVerdict.PASS or not bundle.auto_promote_used:
            raise TierAutoPromoteForbiddenError(
                "bundle is not a passing bounded Tier A auto-promotion"
            )
        if not bundle.auto_promote_eligible or bundle.signoff_mode is not SignOffMode.AUTO_PROMOTE:
            raise TierAutoPromoteForbiddenError(
                "bundle lacks Tier A bounded auto-promotion eligibility"
            )
        expected_prefix = f"rsi-tier-a-auto-promote-{policy.policy_sha256[:16]}"
        approval_token = review.handoff.external_policy_snapshot.approval_token
        if approval_token != expected_prefix:
            raise TierAutoPromoteForbiddenError(
                "Tier A auto-promote token does not match the immutable policy"
            )
        finalized_handoff = review.handoff
        self._enforce_gates(
            finalized_handoff,
            policy,
            candidate=candidate,
            firewall=None,
            mutate_error=False,
        )
        now_ms = int(self._clock_ms())
        signed = self._build_signed(
            review=review,
            mode="tier_a_bounded_auto_promote",
            signoff=None,
            finalized_handoff=finalized_handoff,
            approval_token=approval_token,
            signed_at_ms=now_ms,
        )
        self._persist_signed(signed)
        return signed

    # ------------------------------------------------------------- promotion

    def promote(
        self,
        signed: SignedPromotion,
        *,
        profile_name: str,
        expected_current_pointer: ProfilePointer | None,
        pointer_service: AtomicProfilePointerService | None = None,
        policy_path: Path | str | None = None,
        failure_injector: Callable[[str], None] | None = None,
        candidate: CandidateMutation | None = None,
        firewall: SplitFirewall | None = None,
    ) -> PromotionRecord:
        """Re-verify sign-off integrity then atomically swap the M5.3 pointer."""

        service = self._resolve_pointer_service(pointer_service)
        if not isinstance(profile_name, str) or not profile_name:
            raise PromotionError("profile_name must be a non-empty string")
        try:
            signed.verify_digest()
            signed.review.verify_digest()
            signed.policy.verify_digest()
        except SignOffInvalidatedError:
            raise
        except Exception as exc:
            raise SignOffInvalidatedError(
                f"signed promotion failed integrity verification: {exc}"
            ) from exc
        # Persisted signed record must still match the object the caller holds.
        persisted = self._load_persisted_signed(signed.signed_id, required=False)
        if persisted is not None and persisted.signed_sha256 != signed.signed_sha256:
            raise SignOffInvalidatedError(
                "signed promotion record changed since sign-off",
                signed_id=signed.signed_id,
            )
        review = signed.review
        if review.handoff.gate_decision_bundle.tier is not signed.finalized_handoff.tier:
            raise SignOffInvalidatedError("signed tier disagrees with finalized handoff")
        # Auto-promote boundary is always enforced, even for forged signed payloads.
        finalized_bundle = signed.finalized_handoff.gate_decision_bundle
        if finalized_bundle.tier in {MutationTier.TIER_B, MutationTier.TIER_C} and (
            signed.mode != "manual_signoff"
            or finalized_bundle.signoff_mode is SignOffMode.AUTO_PROMOTE
            or finalized_bundle.auto_promote_used
            or signed.signoff is None
        ):
            raise TierAutoPromoteForbiddenError(
                "Tier B and Tier C always require manual user sign-off",
                tier=finalized_bundle.tier.value,
            )
        if signed.mode == "tier_a_bounded_auto_promote":
            if finalized_bundle.tier is not MutationTier.TIER_A:
                raise TierAutoPromoteForbiddenError(
                    "auto-promotion is strictly restricted to Tier A"
                )
            if signed.signoff is not None:
                raise SignOffInvalidatedError(
                    "auto-promotion signed record must not contain a manual sign-off"
                )
        else:
            if signed.signoff is None:
                raise SignOffInvalidatedError(
                    "manual promotion requires a valid user sign-off"
                )
            signoff = signed.signoff
            try:
                signoff.verify_digest()
            except GateContractError as exc:
                raise SignOffInvalidatedError(
                    f"user sign-off digest is invalid: {exc}"
                ) from exc
            if signoff.decision != "approve":
                raise SignOffInvalidatedError("user sign-off is not an approval")
            mismatch = _signoff_mismatch(
                signoff, review.signoff_request
            ) or _signoff_mismatch(
                signoff, _signoff_request_from_bundle(finalized_bundle)
            )
            if mismatch is not None:
                raise SignOffInvalidatedError(
                    "user sign-off no longer matches the finalized evaluated payload",
                    mismatch_field=mismatch,
                )
            if signoff.approval_token != signed.approval_token:
                raise SignOffInvalidatedError(
                    "user sign-off token disagrees with signed approval token"
                )
        # Re-verify exact live payload and on-disk artifacts/evidence.
        self._verify_review_live(
            review,
            candidate=candidate,
            firewall=firewall,
            mutate_error=True,
        )
        if candidate is not None:
            if review.evaluated_diff and tuple(candidate.changes) != review.evaluated_diff:
                raise SignOffInvalidatedError(
                    "candidate diff bytes changed after sign-off"
                )
            if candidate.binding_sha256 != finalized_bundle.candidate_binding_sha256:
                raise SignOffInvalidatedError(
                    "candidate binding changed after sign-off"
                )
        self._enforce_gates(
            signed.finalized_handoff,
            signed.policy,
            candidate=candidate,
            firewall=firewall,
            mutate_error=True,
        )
        if (
            signed.finalized_handoff.contract_sha256
            != review.handoff.contract_sha256
            and not review.handoff.awaits_manual_signoff
        ):
            raise SignOffInvalidatedError(
                "finalized handoff digest disagrees with reviewed handoff"
            )
        # Derived M5.3 policy/proof must exactly match materialized artifact/evidence.
        evaluation_hashes = tuple(
            sorted(
                {
                    item.contract.content_sha256
                    for item in review.evaluation_artifacts
                }
            )
        )
        if not evaluation_hashes:
            raise PromotionGateError("promotion requires verified gate evidence artifacts")
        if tuple(signed.derived_gate_proof.evaluation_hashes) != evaluation_hashes:
            raise SignOffInvalidatedError(
                "derived gate proof evaluation hashes changed after sign-off"
            )
        if (
            signed.derived_gate_proof.candidate_artifact_sha256
            != review.artifact_contract.content_sha256
        ):
            raise SignOffInvalidatedError(
                "derived gate proof candidate artifact hash changed after sign-off"
            )
        if (
            signed.derived_policy_snapshot.required_eval_hashes != evaluation_hashes
            or signed.derived_policy_snapshot.policy_id != signed.policy.policy_id
            or signed.derived_policy_snapshot.policy_version
            != signed.policy.policy_version
            or signed.derived_policy_snapshot.approval_token != signed.approval_token
        ):
            raise SignOffInvalidatedError(
                "derived external policy snapshot does not bind evaluation evidence"
            )
        try:
            signed.derived_policy_snapshot.verify_digest()
            signed.derived_gate_proof.verify_digest()
        except Exception as exc:
            raise SignOffInvalidatedError(
                f"derived M5.3 policy/proof failed verification: {exc}"
            ) from exc
        if signed.mode == "tier_a_bounded_auto_promote":
            policy = signed.policy
            used = self.auto_promotions_used(policy.policy_sha256)
            if used >= policy.max_auto_promotions_per_run:
                raise TierAutoPromoteForbiddenError(
                    "Tier A auto-promotion hard cap reached",
                    used=used,
                    cap=policy.max_auto_promotions_per_run,
                )
        receipt = service.promote(
            profile_name=profile_name,
            expected_old_pointer=expected_current_pointer,
            artifact=review.artifact_contract,
            artifact_root=review.artifact_root,
            policy=signed.derived_policy_snapshot,
            gate_proof=signed.derived_gate_proof,
            evaluation_artifacts=[
                (item.contract, item.root) for item in review.evaluation_artifacts
            ],
            policy_path=policy_path,
            failure_injector=failure_injector,
        )
        record = self._record_for_receipt(
            signed=signed,
            receipt=receipt,
            profile_name=profile_name,
            action="promote",
            now_ms=int(self._clock_ms()),
        )
        self._append_ledger_entry(
            profile_name=profile_name,
            record=record,
            active_lineage_node_id=record.lineage_node_id,
            retained=RetainedArtifactBundle(
                artifact_contract=review.artifact_contract,
                artifact_root=review.artifact_root,
                policy_snapshot=signed.derived_policy_snapshot,
                gate_proof=signed.derived_gate_proof,
                evaluation_artifacts=review.evaluation_artifacts,
            ),
        )
        return record

    # ------------------------------------------------------- ancestor rollback

    def rollback_to_ancestor(
        self,
        profile_name: str,
        *,
        expected_current_pointer: ProfilePointer,
        target_lineage_node_id: str | None = None,
        pointer_service: AtomicProfilePointerService | None = None,
        failure_injector: Callable[[str], None] | None = None,
    ) -> PromotionRecord:
        """Atomically restore any verified ancestor along the lineage chain."""

        service = self._resolve_pointer_service(pointer_service)
        if not isinstance(expected_current_pointer, ProfilePointer):
            raise PointerConflictError(
                "expected_current_pointer must be an exact ProfilePointer",
                stage="compare_and_swap",
            )
        if expected_current_pointer.profile_name != profile_name:
            raise PointerConflictError(
                "expected_current_pointer belongs to another profile",
                stage="compare_and_swap",
                profile_name=profile_name,
                expected_profile=expected_current_pointer.profile_name,
            )
        current = service.current_pointer(profile_name)
        if current is None:
            raise PromotionRollbackError(
                f"profile {profile_name!r} has no active pointer to roll back"
            )
        if (
            current.pointer_sha256 != expected_current_pointer.pointer_sha256
            or current != expected_current_pointer
        ):
            raise PointerConflictError(
                "active pointer changed since it was read (stale expected pointer)",
                stage="compare_and_swap",
                profile_name=profile_name,
                expected_version=expected_current_pointer.version,
                expected_pointer_sha256=expected_current_pointer.pointer_sha256,
                current_version=current.version,
                current_pointer_sha256=current.pointer_sha256,
            )
        entries = self.load_promotion_entries(profile_name)
        current_entry = next(
            (
                entry
                for entry in entries
                if entry.record.pointer.pointer_sha256 == current.pointer_sha256
            ),
            None,
        )
        if current_entry is None:
            raise PromotionRollbackError(
                "no retained M9.2 promotion journal entry for the active pointer",
                profile_name=profile_name,
                pointer_sha256=current.pointer_sha256,
            )
        current_lineage = current_entry.active_lineage_node_id
        target_entry: StoredPromotionEntry | None = None
        if target_lineage_node_id is not None:
            for entry in entries:
                if entry.record.pointer.pointer_sha256 == current.pointer_sha256:
                    continue
                if entry.active_lineage_node_id == target_lineage_node_id:
                    target_entry = entry
            if target_entry is None:
                raise PromotionRollbackError(
                    "target lineage node has no retained verified ancestor artifact",
                    target_lineage_node_id=target_lineage_node_id,
                )
        else:
            rollback_node = current_entry.record.rollback_target_lineage_node_id
            if rollback_node is not None:
                for entry in entries:
                    if entry.record.pointer.pointer_sha256 == current.pointer_sha256:
                        continue
                    if entry.active_lineage_node_id == rollback_node:
                        target_entry = entry
            if target_entry is None:
                for entry in reversed(entries):
                    if entry.record.pointer.pointer_sha256 == current.pointer_sha256:
                        continue
                    target_entry = entry
                    break
            if target_entry is None:
                raise PromotionRollbackError(
                    "no earlier promoted ancestor exists for rollback",
                    profile_name=profile_name,
                )
        target_lineage = target_entry.active_lineage_node_id
        if target_lineage is not None and target_lineage == current_lineage:
            raise PromotionRollbackError(
                "rollback target is the currently active lineage node, not an ancestor"
            )
        if self._lineage is not None:
            self._lineage.verify_integrity()
            if current_lineage is not None and target_lineage is not None:
                if not (
                    self._lineage.has_node(current_lineage)
                    and self._lineage.has_node(target_lineage)
                ):
                    raise PromotionRollbackError(
                        "rollback lineage nodes are not present in the immutable DAG"
                    )
                ancestors = self._lineage.ancestors(current_lineage)
                if target_lineage not in ancestors:
                    raise PromotionRollbackError(
                        "rollback target lineage node is not an ancestor of the active node",
                        current_lineage_node_id=current_lineage,
                        target_lineage_node_id=target_lineage,
                    )
        retained = target_entry.retained_bundle
        self._verify_retained_bundle(retained)
        receipt = service.promote(
            profile_name=profile_name,
            expected_old_pointer=expected_current_pointer,
            artifact=retained.artifact_contract,
            artifact_root=retained.artifact_root,
            policy=retained.policy_snapshot,
            gate_proof=retained.gate_proof,
            evaluation_artifacts=[
                (item.contract, item.root) for item in retained.evaluation_artifacts
            ],
            failure_injector=failure_injector,
        )
        now_ms = int(self._clock_ms())
        source_record = target_entry.record
        rollback_record = self._build_record(
            action="rollback",
            mode="rollback",
            profile_name=profile_name,
            tier=target_entry.record.tier,
            candidate_id=source_record.candidate_id,
            review_id=source_record.review_id,
            signed_id=source_record.signed_id,
            signoff_id=source_record.signoff_id,
            bundle_sha256=source_record.bundle_sha256,
            handoff_contract_sha256=source_record.handoff_contract_sha256,
            candidate_binding_sha256=source_record.candidate_binding_sha256,
            diff_hash=source_record.diff_hash,
            code_hash=source_record.code_hash,
            config_hash=source_record.config_hash,
            model_hash=source_record.model_hash,
            dataset_hash=source_record.dataset_hash,
            policy_sha256=source_record.policy_sha256,
            derived_policy_sha256=retained.policy_snapshot.policy_sha256,
            gate_proof_sha256=source_record.gate_proof_sha256,
            derived_proof_sha256=retained.gate_proof.proof_sha256,
            artifact=retained.artifact_contract,
            evaluation_hashes=tuple(
                sorted(
                    {
                        item.contract.content_sha256
                        for item in retained.evaluation_artifacts
                    }
                )
            ),
            receipt=receipt,
            lineage_node_id=source_record.lineage_node_id,
            rollback_target_lineage_node_id=current_lineage,
            restored_from_lineage_node_id=target_lineage,
            restored_from_version=target_entry.record.pointer.version,
            descriptor_text=(
                f"rolled back {profile_name} from v{current.version} to ancestor "
                f"{target_lineage[:12] if target_lineage else 'root'} "
                f"(artifact {retained.artifact_contract.artifact_id}) as "
                f"v{receipt.pointer.version}"
            ),
            now_ms=now_ms,
        )
        self._append_ledger_entry(
            profile_name=profile_name,
            record=rollback_record,
            active_lineage_node_id=target_lineage,
            retained=retained,
        )
        return rollback_record

    def one_click_rollback(
        self,
        profile_name: str,
        *,
        expected_current_pointer: ProfilePointer,
        pointer_service: AtomicProfilePointerService | None = None,
        failure_injector: Callable[[str], None] | None = None,
    ) -> PromotionRecord:
        """Restore the immediate recorded ancestor of the active pointer."""

        return self.rollback_to_ancestor(
            profile_name,
            expected_current_pointer=expected_current_pointer,
            pointer_service=pointer_service,
            failure_injector=failure_injector,
        )

    # ---------------------------------------------------------- ledger helpers

    def load_promotion_entries(
        self, profile_name: str | None = None
    ) -> tuple[StoredPromotionEntry, ...]:
        with self._lock:
            if not self._ledger_path.exists():
                return ()
            entries: list[StoredPromotionEntry] = []
            previous_sequence = 0
            for line_number, line in enumerate(
                self._ledger_path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                if not line.strip():
                    continue
                try:
                    entry = StoredPromotionEntry.model_validate_json(line)
                except Exception as exc:
                    raise PromotionError(
                        f"promotion ledger line {line_number} is invalid: {exc}"
                    ) from exc
                entry.verify_digest()
                if entry.sequence <= previous_sequence:
                    raise PromotionError(
                        "promotion ledger sequence is not strictly increasing"
                    )
                previous_sequence = entry.sequence
                if profile_name is None or entry.profile_name == profile_name:
                    entries.append(entry)
            return tuple(entries)

    def auto_promotions_used(self, policy_sha256: str) -> int:
        count = 0
        for entry in self.load_promotion_entries():
            if (
                entry.record.action == "promote"
                and entry.record.mode == "tier_a_bounded_auto_promote"
                and entry.record.policy_sha256 == policy_sha256
            ):
                count += 1
        return count

    # ----------------------------------------------------------- internals

    def _validate_external_artifact_binding(
        self,
        *,
        bundle: GateDecisionBundle,
        artifact_contract: ResearchArtifactContract,
        artifact_root: Path,
    ) -> None:
        if artifact_contract.metadata.get("candidate_binding_sha256") == (
            bundle.candidate_binding_sha256
        ):
            return
        if bundle.tier is MutationTier.TIER_C:
            if artifact_contract.kind not in {
                ArtifactKind.WEIGHTS,
                ArtifactKind.LORA_ADAPTER,
                ArtifactKind.MERGED_CHECKPOINT,
            }:
                raise PromotionGateError(
                    "Tier C promotion requires a weights/lora_adapter/merged_checkpoint "
                    "artifact"
                )
            identity = artifact_contract.model_identity
            if identity is None:
                raise PromotionGateError(
                    "Tier C artifact contract is missing model_identity"
                )
            if identity.checkpoint_hash != bundle.model_hash:
                raise PromotionGateError(
                    "Tier C artifact checkpoint hash disagrees with evaluated model_hash",
                    checkpoint_hash=identity.checkpoint_hash,
                    model_hash=bundle.model_hash,
                )
            weights_meta = artifact_contract.metadata.get("weights_sha256")
            if weights_meta is not None and weights_meta != bundle.model_hash:
                raise PromotionGateError(
                    "Tier C artifact weights_sha256 metadata disagrees with model_hash"
                )
            return
        raise PromotionGateError(
            "artifact contract does not bind the evaluated candidate binding hash"
        )

    def _materialize_profile_bundle(
        self,
        *,
        handoff: PromotionHandoffContract,
        candidate: CandidateMutation | None,
        signoff_request: GateSignOffRequest,
        created_at_ms: int,
        evidence_class: EvidenceClass,
    ) -> tuple[ResearchArtifactContract, Path]:
        bundle = handoff.gate_decision_bundle
        safe_candidate = _SAFE_NAME.sub("-", bundle.candidate_id)[:60]
        directory = (
            self._artifacts_root
            / f"{safe_candidate}-{bundle.candidate_binding_sha256[:16]}"
        )
        directory.mkdir(parents=True, exist_ok=True)
        binding_payload = {
            "schema_version": "m9.2.promotion_profile_bundle.v1",
            "candidate_id": bundle.candidate_id,
            "tier": bundle.tier.value,
            "diff_hash": bundle.diff_hash,
            "code_hash": bundle.code_hash,
            "config_hash": bundle.config_hash,
            "model_hash": bundle.model_hash,
            "dataset_hash": bundle.dataset_hash,
            "candidate_binding_sha256": bundle.candidate_binding_sha256,
            "bundle_sha256": bundle.bundle_sha256,
            "handoff_contract_sha256": handoff.contract_sha256,
            "policy_id": bundle.policy_id,
            "policy_version": bundle.policy_version,
            "policy_sha256": bundle.policy_sha256,
        }
        diff_payload = {
            "diff_hash": bundle.diff_hash,
            "changes": (
                [change.model_dump(mode="json") for change in candidate.changes]
                if candidate is not None
                else []
            ),
            "signoff_request": signoff_request.model_dump(mode="json"),
        }
        (directory / "candidate_binding.json").write_text(
            _canonical_json(binding_payload) + "\n", encoding="utf-8"
        )
        (directory / "evaluated_diff.json").write_text(
            _canonical_json(diff_payload) + "\n", encoding="utf-8"
        )
        contract = build_artifact_contract(
            directory,
            ["candidate_binding.json", "evaluated_diff.json"],
            artifact_id=(
                f"rsi-profile-{safe_candidate}-{bundle.candidate_binding_sha256[:12]}"
            )[:200],
            kind=ArtifactKind.PROFILE_BUNDLE,
            created_at_ms=created_at_ms,
            evidence_class=evidence_class,
            model_identity=None,
            evaluation_hashes=(),
            metadata={
                "candidate_binding_sha256": bundle.candidate_binding_sha256,
                "bundle_sha256": bundle.bundle_sha256,
                "handoff_contract_sha256": handoff.contract_sha256,
                "m9_promotion_service": "m9.2.RSIPromotionService",
            },
            produced_by="pip_workbenches.rsi_extensions.promotion",
        )
        return contract, directory

    def _materialize_gate_evidence(
        self,
        *,
        handoff: PromotionHandoffContract,
        candidate: CandidateMutation | None,
        signoff_request: GateSignOffRequest,
        artifact_contract: ResearchArtifactContract,
        created_at_ms: int,
        evidence_class: EvidenceClass,
    ) -> tuple[StoredEvaluationArtifact, ...]:
        bundle = handoff.gate_decision_bundle
        safe_candidate = _SAFE_NAME.sub("-", bundle.candidate_id)[:60]
        directory = (
            self._evidence_root
            / f"{safe_candidate}-{bundle.bundle_sha256[:12]}-{handoff.contract_sha256[:8]}"
        )
        directory.mkdir(parents=True, exist_ok=True)
        candidate_payload: dict[str, Any] = {
            "candidate_id": bundle.candidate_id,
            "tier": bundle.tier.value,
            "diff_hash": bundle.diff_hash,
            "code_hash": bundle.code_hash,
            "config_hash": bundle.config_hash,
            "model_hash": bundle.model_hash,
            "dataset_hash": bundle.dataset_hash,
            "candidate_binding_sha256": bundle.candidate_binding_sha256,
            "changes": (
                [change.model_dump(mode="json") for change in candidate.changes]
                if candidate is not None
                else []
            ),
            "signoff_request": signoff_request.model_dump(mode="json"),
            "artifact_content_sha256": artifact_contract.content_sha256,
        }
        (directory / "gate_decision_bundle.json").write_text(
            _canonical_json(bundle.model_dump(mode="json")) + "\n",
            encoding="utf-8",
        )
        (directory / "promotion_handoff.json").write_text(
            _canonical_json(handoff.model_dump(mode="json")) + "\n",
            encoding="utf-8",
        )
        (directory / "evaluated_candidate.json").write_text(
            _canonical_json(candidate_payload) + "\n", encoding="utf-8"
        )
        contract = build_artifact_contract(
            directory,
            [
                "gate_decision_bundle.json",
                "promotion_handoff.json",
                "evaluated_candidate.json",
            ],
            artifact_id=(
                f"rsi-gate-evidence-{safe_candidate}-{bundle.bundle_sha256[:12]}"
            )[:200],
            kind=ArtifactKind.EVAL_REPORT,
            created_at_ms=created_at_ms,
            evidence_class=evidence_class,
            model_identity=None,
            evaluation_hashes=(),
            metadata={
                "candidate_binding_sha256": bundle.candidate_binding_sha256,
                "bundle_sha256": bundle.bundle_sha256,
                "handoff_contract_sha256": handoff.contract_sha256,
                "m9_gate_evidence": "true",
            },
            produced_by="pip_workbenches.rsi_extensions.promotion",
        )
        return (
            StoredEvaluationArtifact(contract=contract, root=str(directory)),
        )

    def _verify_review_live(
        self,
        review: SignOffReview,
        *,
        candidate: CandidateMutation | None = None,
        firewall: SplitFirewall | None = None,
        mutate_error: bool = True,
    ) -> None:
        try:
            review.verify_digest()
            review.policy.verify_digest()
        except SignOffInvalidatedError:
            raise
        except Exception as exc:
            raise SignOffInvalidatedError(
                f"review integrity verification failed: {exc}"
            ) from exc
        self._enforce_gates(
            review.handoff,
            review.policy,
            candidate=candidate,
            firewall=firewall,
            mutate_error=mutate_error,
        )
        if candidate is not None:
            request = review.signoff_request
            if (
                candidate.candidate_id != request.candidate_id
                or candidate.tier is not request.tier
                or candidate.diff_hash != request.diff_hash
                or candidate.code_hash != request.code_hash
                or candidate.config_hash != request.config_hash
                or candidate.model_hash != request.model_hash
                or candidate.dataset_hash != request.dataset_hash
            ):
                raise SignOffInvalidatedError(
                    "candidate payload does not match the signed evaluated hashes"
                )
            if review.evaluated_diff and tuple(candidate.changes) != review.evaluated_diff:
                raise SignOffInvalidatedError(
                    "candidate diff bytes changed after sign-off"
                )
        try:
            review.artifact_contract.verify_on_disk(review.artifact_root)
            for item in review.evaluation_artifacts:
                item.contract.verify_on_disk(item.root)
        except Exception as exc:
            raise SignOffInvalidatedError(
                f"artifact or evaluation bundle mutated after sign-off: {exc}"
            ) from exc
        live_binding = compute_review_binding_sha256(
            handoff=review.handoff,
            signoff_request=review.signoff_request,
            evaluated_diff=review.evaluated_diff,
            artifact_contract=review.artifact_contract,
            artifact_root=review.artifact_root,
            evaluation_artifacts=review.evaluation_artifacts,
            policy_sha256=review.policy.policy_sha256,
        )
        if live_binding != review.review_binding_sha256:
            raise SignOffInvalidatedError(
                "reviewed payload binding changed after sign-off"
            )
        review_body = review.body_without_digest()
        if review.review_sha256 != canonical_sha256(review_body):
            raise SignOffInvalidatedError("review digest changed after sign-off")

    def _build_signed(
        self,
        *,
        review: SignOffReview,
        mode: Literal["manual_signoff", "tier_a_bounded_auto_promote"],
        signoff: UserSignOff | None,
        finalized_handoff: PromotionHandoffContract,
        approval_token: str,
        signed_at_ms: int,
    ) -> SignedPromotion:
        evaluation_hashes = tuple(
            sorted(
                {
                    item.contract.content_sha256
                    for item in review.evaluation_artifacts
                }
            )
        )
        if not evaluation_hashes:
            raise PromotionGateError("promotion requires gate evidence artifacts")
        derived_snapshot = ExternalPolicySnapshot.create(
            policy_id=review.policy.policy_id,
            policy_version=review.policy.policy_version,
            issued_at_ms=signed_at_ms,
            m9_gate_passed=True,
            approval_token=approval_token,
            allowed_artifact_kinds=(review.artifact_contract.kind,),
            required_eval_hashes=evaluation_hashes,
        )
        derived_proof = M9ReleaseGateProof.create(
            proof_id=(
                f"m9.2-proof-{review.handoff.gate_decision_bundle.bundle_sha256[:12]}-"
                f"{review.artifact_contract.content_sha256[:12]}"
            ),
            release_gate_passed=True,
            candidate_artifact_sha256=review.artifact_contract.content_sha256,
            evaluation_hashes=evaluation_hashes,
            policy=derived_snapshot,
            approval_token=approval_token,
            issued_at_ms=signed_at_ms,
        )
        signed_id = "signed-" + canonical_sha256(
            {
                "review": review.review_sha256,
                "mode": mode,
                "token": approval_token,
                "proof": derived_proof.proof_sha256,
            }
        )[:16]
        body = {
            "schema_version": SIGNED_PROMOTION_SCHEMA_VERSION,
            "signed_id": signed_id,
            "signed_at_ms": signed_at_ms,
            "mode": mode,
            "review": review.model_dump(mode="json"),
            "signoff": signoff.model_dump(mode="json") if signoff is not None else None,
            "finalized_handoff": finalized_handoff.model_dump(mode="json"),
            "policy": review.policy.model_dump(mode="json"),
            "derived_policy_snapshot": derived_snapshot.model_dump(mode="json"),
            "derived_gate_proof": derived_proof.model_dump(mode="json"),
            "approval_token": approval_token,
        }
        return SignedPromotion(
            signed_id=signed_id,
            signed_at_ms=signed_at_ms,
            mode=mode,
            review=review,
            signoff=signoff,
            finalized_handoff=finalized_handoff,
            policy=review.policy,
            derived_policy_snapshot=derived_snapshot,
            derived_gate_proof=derived_proof,
            approval_token=approval_token,
            signed_sha256=canonical_sha256(body),
        )

    def _persist_signed(self, signed: SignedPromotion) -> None:
        _atomic_write_json(
            self._signoffs_root / f"{signed.signed_id}.json", signed.descriptor()
        )

    def _load_persisted_signed(
        self, signed_id: str, *, required: bool
    ) -> SignedPromotion | None:
        path = self._signoffs_root / f"{signed_id}.json"
        if not path.is_file():
            if required:
                raise SignOffInvalidatedError(
                    "signed promotion record is missing from durable storage",
                    signed_id=signed_id,
                )
            return None
        try:
            record = SignedPromotion.model_validate_json(
                path.read_text(encoding="utf-8")
            )
            record.verify_digest()
            return record
        except Exception as exc:
            raise SignOffInvalidatedError(
                f"persisted signed promotion failed verification: {exc}",
                signed_id=signed_id,
            ) from exc

    def _record_for_receipt(
        self,
        *,
        signed: SignedPromotion,
        receipt: PromotionReceipt,
        profile_name: str,
        action: Literal["promote", "rollback"],
        now_ms: int,
    ) -> PromotionRecord:
        review = signed.review
        bundle = signed.finalized_handoff.gate_decision_bundle
        return self._build_record(
            action=action,
            mode=signed.mode,
            profile_name=profile_name,
            tier=bundle.tier,
            candidate_id=bundle.candidate_id,
            review_id=review.review_id,
            signed_id=signed.signed_id,
            signoff_id=signed.signoff.signoff_id if signed.signoff else None,
            bundle_sha256=bundle.bundle_sha256,
            handoff_contract_sha256=signed.finalized_handoff.contract_sha256,
            candidate_binding_sha256=bundle.candidate_binding_sha256,
            diff_hash=bundle.diff_hash,
            code_hash=bundle.code_hash,
            config_hash=bundle.config_hash,
            model_hash=bundle.model_hash,
            dataset_hash=bundle.dataset_hash,
            policy_sha256=bundle.policy_sha256,
            derived_policy_sha256=signed.derived_policy_snapshot.policy_sha256,
            gate_proof_sha256=signed.finalized_handoff.release_gate_proof.proof_sha256,
            derived_proof_sha256=signed.derived_gate_proof.proof_sha256,
            artifact=review.artifact_contract,
            evaluation_hashes=receipt.evaluation_hashes,
            receipt=receipt,
            lineage_node_id=signed.finalized_handoff.lineage_node_id,
            rollback_target_lineage_node_id=(
                signed.finalized_handoff.rollback_target_node_id
            ),
            restored_from_lineage_node_id=None,
            restored_from_version=None,
            descriptor_text=receipt.descriptor_text,
            now_ms=now_ms,
        )

    def _build_record(
        self,
        *,
        action: Literal["promote", "rollback"],
        mode: Literal["manual_signoff", "tier_a_bounded_auto_promote", "rollback"],
        profile_name: str,
        tier: MutationTier,
        candidate_id: str,
        review_id: str | None,
        signed_id: str | None,
        signoff_id: str | None,
        bundle_sha256: str,
        handoff_contract_sha256: str,
        candidate_binding_sha256: str,
        diff_hash: str,
        code_hash: str,
        config_hash: str,
        model_hash: str,
        dataset_hash: str,
        policy_sha256: str,
        derived_policy_sha256: str,
        gate_proof_sha256: str,
        derived_proof_sha256: str,
        artifact: ResearchArtifactContract,
        evaluation_hashes: tuple[str, ...],
        receipt: PromotionReceipt,
        lineage_node_id: str | None,
        rollback_target_lineage_node_id: str | None,
        restored_from_lineage_node_id: str | None,
        restored_from_version: int | None,
        descriptor_text: str,
        now_ms: int,
    ) -> PromotionRecord:
        record_id = "promotion-" + canonical_sha256(
            {
                "action": action,
                "profile": profile_name,
                "version": receipt.pointer.version,
                "pointer": receipt.pointer.pointer_sha256,
                "artifact": artifact.content_sha256,
            }
        )[:16]
        previous_pointer = receipt.previous_pointer
        body = {
            "schema_version": PROMOTION_RECORD_SCHEMA_VERSION,
            "record_id": record_id,
            "action": action,
            "mode": mode,
            "profile_name": profile_name,
            "tier": tier.value,
            "candidate_id": candidate_id,
            "review_id": review_id,
            "signed_id": signed_id,
            "signoff_id": signoff_id,
            "bundle_sha256": bundle_sha256,
            "handoff_contract_sha256": handoff_contract_sha256,
            "candidate_binding_sha256": candidate_binding_sha256,
            "diff_hash": diff_hash,
            "code_hash": code_hash,
            "config_hash": config_hash,
            "model_hash": model_hash,
            "dataset_hash": dataset_hash,
            "policy_sha256": policy_sha256,
            "derived_policy_sha256": derived_policy_sha256,
            "gate_proof_sha256": gate_proof_sha256,
            "derived_proof_sha256": derived_proof_sha256,
            "artifact_id": artifact.artifact_id,
            "artifact_content_sha256": artifact.content_sha256,
            "artifact_kind": artifact.kind.value,
            "evaluation_hashes": list(evaluation_hashes),
            "pointer": receipt.pointer.model_dump(mode="json"),
            "previous_pointer_sha256": (
                previous_pointer.pointer_sha256 if previous_pointer else None
            ),
            "previous_version": previous_pointer.version if previous_pointer else None,
            "lineage_node_id": lineage_node_id,
            "rollback_target_lineage_node_id": rollback_target_lineage_node_id,
            "restored_from_lineage_node_id": restored_from_lineage_node_id,
            "restored_from_version": restored_from_version,
            "ledger_sequence": receipt.ledger_sequence,
            "descriptor_text": descriptor_text,
            "recorded_at_ms": now_ms,
        }
        return PromotionRecord(
            schema_version=PROMOTION_RECORD_SCHEMA_VERSION,
            record_id=record_id,
            action=action,
            mode=mode,
            profile_name=profile_name,
            tier=tier,
            candidate_id=candidate_id,
            review_id=review_id,
            signed_id=signed_id,
            signoff_id=signoff_id,
            bundle_sha256=bundle_sha256,
            handoff_contract_sha256=handoff_contract_sha256,
            candidate_binding_sha256=candidate_binding_sha256,
            diff_hash=diff_hash,
            code_hash=code_hash,
            config_hash=config_hash,
            model_hash=model_hash,
            dataset_hash=dataset_hash,
            policy_sha256=policy_sha256,
            derived_policy_sha256=derived_policy_sha256,
            gate_proof_sha256=gate_proof_sha256,
            derived_proof_sha256=derived_proof_sha256,
            artifact_id=artifact.artifact_id,
            artifact_content_sha256=artifact.content_sha256,
            artifact_kind=artifact.kind,
            evaluation_hashes=evaluation_hashes,
            pointer=receipt.pointer,
            previous_pointer_sha256=(
                previous_pointer.pointer_sha256 if previous_pointer else None
            ),
            previous_version=previous_pointer.version if previous_pointer else None,
            lineage_node_id=lineage_node_id,
            rollback_target_lineage_node_id=rollback_target_lineage_node_id,
            restored_from_lineage_node_id=restored_from_lineage_node_id,
            restored_from_version=restored_from_version,
            ledger_sequence=receipt.ledger_sequence,
            descriptor_text=descriptor_text,
            recorded_at_ms=now_ms,
            record_sha256=canonical_sha256(body),
        )

    def _append_ledger_entry(
        self,
        *,
        profile_name: str,
        record: PromotionRecord,
        active_lineage_node_id: str | None,
        retained: RetainedArtifactBundle,
    ) -> StoredPromotionEntry:
        with self._lock:
            existing = self.load_promotion_entries()
            sequence = existing[-1].sequence + 1 if existing else 1
            body = {
                "schema_version": PROMOTION_LEDGER_SCHEMA_VERSION,
                "sequence": sequence,
                "profile_name": profile_name,
                "active_lineage_node_id": active_lineage_node_id,
                "retained_bundle": retained.model_dump(mode="json"),
                "record": record.model_dump(mode="json"),
            }
            entry = StoredPromotionEntry(
                sequence=sequence,
                profile_name=profile_name,
                active_lineage_node_id=active_lineage_node_id,
                retained_bundle=retained,
                record=record,
                entry_sha256=canonical_sha256(body),
            )
            line = _canonical_json(entry.model_dump(mode="json")) + "\n"
            self._audit_root.mkdir(parents=True, exist_ok=True)
            with self._ledger_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
            return entry

    def _verify_retained_bundle(self, retained: RetainedArtifactBundle) -> None:
        try:
            retained.artifact_contract.verify_on_disk(retained.artifact_root)
            for item in retained.evaluation_artifacts:
                item.contract.verify_on_disk(item.root)
            retained.policy_snapshot.verify_digest()
            retained.gate_proof.verify_digest()
        except Exception as exc:
            raise PromotionRollbackError(
                f"retained ancestor artifact/evidence failed verification: {exc}"
            ) from exc
        if (
            retained.gate_proof.candidate_artifact_sha256
            != retained.artifact_contract.content_sha256
        ):
            raise PromotionRollbackError(
                "retained ancestor gate proof disagrees with artifact content hash"
            )


__all__ = [
    "PROMOTION_LEDGER_SCHEMA_VERSION",
    "PROMOTION_RECORD_SCHEMA_VERSION",
    "PROMOTION_REVIEW_SCHEMA_VERSION",
    "SIGNED_PROMOTION_SCHEMA_VERSION",
    "PromotionRecord",
    "RSIPromotionService",
    "RetainedArtifactBundle",
    "SignOffReview",
    "SignedPromotion",
    "StoredEvaluationArtifact",
    "StoredPromotionEntry",
    "compute_review_binding_sha256",
]
