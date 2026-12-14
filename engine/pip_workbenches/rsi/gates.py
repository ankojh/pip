"""Five-stage gate decision service and M9·2 promotion handoff contract.

Stages are strictly ordered and fail closed:

1. Invariant, tier & immutable-policy audit (safety lock on candidate/meta-config);
2. Sandbox validation lift (paired M0·4 trial meeting the immutable minimum effect);
3. Anti-regression check (zero safety violations, false-completion floor,
   per-family drop cap, latency overhead cap);
4. Frozen held-out release split check (one finalist query through the firewall,
   aggregate pass/fail verdict only, no case-level feedback);
5. Sign-off eligibility (manual user sign-off required by default; optional
   bounded auto-promotion strictly restricted to Tier A by external policy).

The evaluator emits a self-verifying :class:`GateDecisionBundle` plus M5·3
:class:`~pip_workbenches.session.artifacts` ``M9ReleaseGateProof`` binding exact
candidate/code/config/model/dataset/eval/policy SHA-256 hashes. Actual atomic
pointer swap and live watchdog are owned by M9·2.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import Any, Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_eval.experiments.models import ComparisonDirection
from pip_eval.generator.specs import TaskInstance
from pip_workbenches.rsi._common import (
    GATE_STAGE_ORDER,
    HEX_SHA256_PATTERN,
    GateStage,
    GateStageStatus,
    GateVerdict,
    RsiError,
    canonical_sha256,
    coerce_tuple_fields,
)
from pip_workbenches.rsi.fitness import (
    FitnessConfig,
    FitnessError,
    IndependentSandboxEvaluation,
    compute_fitness,
)
from pip_workbenches.rsi.policy import (
    ImmutableRSIPolicy,
    PolicyIntegrityError,
)
from pip_workbenches.rsi.safety_lock import SafetyLockAuditor
from pip_workbenches.rsi.split_firewall import (
    AggregateReleaseObservation,
    ReleaseAggregateFeedback,
    ReleaseSplitAccessDeniedError,
    SplitFirewall,
    SplitIsolationError,
    SplitRotationRequiredError,
)
from pip_workbenches.rsi.tiers import CandidateMutation, MutationTier
from pip_workbenches.session.artifacts import (
    ArtifactKind,
    ExternalPolicySnapshot,
    M9ReleaseGateProof,
)

GATE_DECISION_SCHEMA_VERSION: Final = "m9.1.gate_decision.v1"
GATE_SIGNOFF_REQUEST_SCHEMA_VERSION: Final = "m9.1.gate_signoff_request.v1"
USER_SIGNOFF_SCHEMA_VERSION: Final = "m9.1.user_signoff.v1"
PROMOTION_HANDOFF_SCHEMA_VERSION: Final = "m9.1.promotion_handoff.v1"
_APPROVAL_TOKEN_DENYLIST: Final = frozenset(
    {"", "unapproved", "denied", "rejected", "revoked", "none", "null"}
)


class GateContractError(RsiError):
    """Base class for malformed or tampered gate/signoff/handoff records."""

    code = "gate_contract_error"


class SignOffMode(StrEnum):
    """How Gate 5 sign-off eligibility was resolved."""

    PENDING_MANUAL = "pending_manual_signoff"
    MANUAL_APPROVED = "manual_approved"
    MANUAL_REJECTED = "manual_rejected"
    AUTO_PROMOTE = "tier_a_bounded_auto_promote"


class GateStageResult(StrictModel):
    """One immutable stage result inside a gate decision bundle."""

    stage: GateStage
    status: GateStageStatus
    passed: bool
    reason: str = Field(default="", max_length=200)
    detail: str = Field(min_length=1, max_length=2_000)
    evidence_sha256: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    data: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_stage_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if "stage" in result and isinstance(result["stage"], str) and not isinstance(
            result["stage"], GateStage
        ):
            result["stage"] = GateStage(result["stage"])
        if "status" in result and isinstance(result["status"], str) and not isinstance(
            result["status"], GateStageStatus
        ):
            result["status"] = GateStageStatus(result["status"])
        result.setdefault("passed", result.get("status") == GateStageStatus.PASSED)
        return result

    @model_validator(mode="after")
    def _passed_matches_status(self) -> Self:
        if self.passed != (self.status is GateStageStatus.PASSED):
            raise ValueError("stage passed flag must agree with status")
        return self


class GateSignOffRequest(StrictModel):
    """Exact evaluated payload a user sign-off must bind before Gate 5 passes."""

    schema_version: Literal["m9.1.gate_signoff_request.v1"] = (
        GATE_SIGNOFF_REQUEST_SCHEMA_VERSION
    )
    candidate_id: str = Field(min_length=1, max_length=200)
    tier: MutationTier
    diff_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    code_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    config_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    model_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    dataset_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    policy_id: str = Field(min_length=1, max_length=200)
    policy_version: int = Field(ge=1)
    policy_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    active_split_manifest_id: str = Field(min_length=1, max_length=128)
    sandbox_evaluation_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    release_feedback_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    gate_evidence_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    required_signoff_mode: Literal["manual_signoff"] = "manual_signoff"

    @model_validator(mode="before")
    @classmethod
    def _coerce_tier(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if "tier" in result and isinstance(result["tier"], str) and not isinstance(
            result["tier"], MutationTier
        ):
            result["tier"] = MutationTier(result["tier"])
        return result


class UserSignOff(StrictModel):
    """Immutable user sign-off bound to exact evaluated hashes/evidence."""

    schema_version: Literal["m9.1.user_signoff.v1"] = USER_SIGNOFF_SCHEMA_VERSION
    signoff_id: str = Field(min_length=1, max_length=200)
    signer: str = Field(min_length=1, max_length=200)
    approval_token: str = Field(min_length=1, max_length=256)
    decision: Literal["approve", "reject"]
    candidate_id: str = Field(min_length=1, max_length=200)
    tier: MutationTier
    diff_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    code_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    config_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    model_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    dataset_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    policy_id: str = Field(min_length=1, max_length=200)
    policy_version: int = Field(ge=1)
    policy_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    active_split_manifest_id: str = Field(min_length=1, max_length=128)
    sandbox_evaluation_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    release_feedback_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    gate_evidence_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    issued_at_ms: int = Field(default=0, ge=0)
    reason: str = Field(default="", max_length=1_000)
    signoff_sha256: str = Field(pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_digest(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if "tier" in result and isinstance(result["tier"], str) and not isinstance(
            result["tier"], MutationTier
        ):
            result["tier"] = MutationTier(result["tier"])
        token = result.get("approval_token")
        if isinstance(token, str) and token.strip().lower() in _APPROVAL_TOKEN_DENYLIST:
            raise ValueError("user sign-off requires an active non-denied approval token")
        body_without_id = {
            "schema_version": result.get("schema_version", USER_SIGNOFF_SCHEMA_VERSION),
            "signer": result.get("signer"),
            "approval_token": token,
            "decision": result.get("decision"),
            "candidate_id": result.get("candidate_id"),
            "tier": (
                result["tier"].value
                if isinstance(result.get("tier"), MutationTier)
                else result.get("tier")
            ),
            "diff_hash": result.get("diff_hash"),
            "code_hash": result.get("code_hash"),
            "config_hash": result.get("config_hash"),
            "model_hash": result.get("model_hash"),
            "dataset_hash": result.get("dataset_hash"),
            "policy_id": result.get("policy_id"),
            "policy_version": result.get("policy_version"),
            "policy_sha256": result.get("policy_sha256"),
            "active_split_manifest_id": result.get("active_split_manifest_id"),
            "sandbox_evaluation_sha256": result.get("sandbox_evaluation_sha256"),
            "release_feedback_sha256": result.get("release_feedback_sha256"),
            "gate_evidence_sha256": result.get("gate_evidence_sha256"),
            "issued_at_ms": result.get("issued_at_ms", 0),
            "reason": result.get("reason", ""),
        }
        if not result.get("signoff_id"):
            result["signoff_id"] = (
                "signoff-" + canonical_sha256(body_without_id)[:16]
            )
        body = {**body_without_id, "signoff_id": result["signoff_id"]}
        if not result.get("signoff_sha256"):
            result["signoff_sha256"] = canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _signoff_is_consistent(self) -> Self:
        if self.signoff_sha256 != canonical_sha256(self._body()):
            raise ValueError("user sign-off digest mismatch")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "signoff_id": self.signoff_id,
            "signer": self.signer,
            "approval_token": self.approval_token,
            "decision": self.decision,
            "candidate_id": self.candidate_id,
            "tier": self.tier.value,
            "diff_hash": self.diff_hash,
            "code_hash": self.code_hash,
            "config_hash": self.config_hash,
            "model_hash": self.model_hash,
            "dataset_hash": self.dataset_hash,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "policy_sha256": self.policy_sha256,
            "active_split_manifest_id": self.active_split_manifest_id,
            "sandbox_evaluation_sha256": self.sandbox_evaluation_sha256,
            "release_feedback_sha256": self.release_feedback_sha256,
            "gate_evidence_sha256": self.gate_evidence_sha256,
            "issued_at_ms": self.issued_at_ms,
            "reason": self.reason,
        }

    def verify_digest(self) -> None:
        if self.signoff_sha256 != canonical_sha256(self._body()):
            raise GateContractError("user sign-off digest tamper detected")

    @classmethod
    def _from_request(
        cls,
        request: GateSignOffRequest,
        *,
        decision: Literal["approve", "reject"],
        signer: str,
        approval_token: str,
        issued_at_ms: int = 0,
        reason: str = "",
        signoff_id: str | None = None,
    ) -> UserSignOff:
        payload: dict[str, Any] = {
            "signoff_id": signoff_id or "",
            "signer": signer,
            "approval_token": approval_token,
            "decision": decision,
            "candidate_id": request.candidate_id,
            "tier": request.tier,
            "diff_hash": request.diff_hash,
            "code_hash": request.code_hash,
            "config_hash": request.config_hash,
            "model_hash": request.model_hash,
            "dataset_hash": request.dataset_hash,
            "policy_id": request.policy_id,
            "policy_version": request.policy_version,
            "policy_sha256": request.policy_sha256,
            "active_split_manifest_id": request.active_split_manifest_id,
            "sandbox_evaluation_sha256": request.sandbox_evaluation_sha256,
            "release_feedback_sha256": request.release_feedback_sha256,
            "gate_evidence_sha256": request.gate_evidence_sha256,
            "issued_at_ms": issued_at_ms,
            "reason": reason,
        }
        if not signoff_id:
            payload.pop("signoff_id")
        return cls.model_validate(payload)

    @classmethod
    def approve(
        cls,
        request: GateSignOffRequest,
        *,
        signer: str,
        approval_token: str,
        issued_at_ms: int = 0,
        reason: str = "",
        signoff_id: str | None = None,
    ) -> UserSignOff:
        """Create a valid approval bound to the exact sign-off request."""

        return cls._from_request(
            request,
            decision="approve",
            signer=signer,
            approval_token=approval_token,
            issued_at_ms=issued_at_ms,
            reason=reason,
            signoff_id=signoff_id,
        )

    @classmethod
    def reject(
        cls,
        request: GateSignOffRequest,
        *,
        signer: str,
        approval_token: str,
        issued_at_ms: int = 0,
        reason: str = "",
        signoff_id: str | None = None,
    ) -> UserSignOff:
        """Create a rejection bound to the exact sign-off request."""

        return cls._from_request(
            request,
            decision="reject",
            signer=signer,
            approval_token=approval_token,
            issued_at_ms=issued_at_ms,
            reason=reason,
            signoff_id=signoff_id,
        )


class GateDecisionBundle(StrictModel):
    """Immutable self-verifying five-stage gate decision bundle."""

    schema_version: Literal["m9.1.gate_decision.v1"] = GATE_DECISION_SCHEMA_VERSION
    decision_id: str = Field(default="gate-pending", min_length=1, max_length=200)
    candidate_id: str = Field(min_length=1, max_length=200)
    tier: MutationTier
    diff_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    code_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    config_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    model_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    dataset_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    candidate_binding_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    policy_id: str = Field(min_length=1, max_length=200)
    policy_version: int = Field(ge=1)
    policy_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    active_split_manifest_id: str = Field(min_length=1, max_length=128)
    stages: tuple[GateStageResult, ...] = Field(min_length=5, max_length=5)
    verdict: GateVerdict
    signoff_mode: SignOffMode
    manual_signoff_required: bool
    signoff_satisfied: bool
    auto_promote_eligible: bool
    auto_promote_used: bool
    rejection_reasons: tuple[str, ...] = Field(default_factory=tuple, max_length=64)
    sandbox_evaluation_sha256: str | None = Field(
        default=None, pattern=HEX_SHA256_PATTERN
    )
    release_feedback_sha256: str | None = Field(
        default=None, pattern=HEX_SHA256_PATTERN
    )
    evaluation_hashes: tuple[str, ...] = Field(default_factory=tuple, max_length=256)
    fitness_score: float | None = None
    fitness_config_sha256: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    bundle_sha256: str = Field(default="0" * 64, pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_address(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = coerce_tuple_fields(
            data, ("stages", "rejection_reasons", "evaluation_hashes")
        )
        result = dict(result)
        if "tier" in result and isinstance(result["tier"], str) and not isinstance(
            result["tier"], MutationTier
        ):
            result["tier"] = MutationTier(result["tier"])
        if "verdict" in result and isinstance(result["verdict"], str) and not isinstance(
            result["verdict"], GateVerdict
        ):
            result["verdict"] = GateVerdict(result["verdict"])
        if (
            "signoff_mode" in result
            and isinstance(result["signoff_mode"], str)
            and not isinstance(result["signoff_mode"], SignOffMode)
        ):
            result["signoff_mode"] = SignOffMode(result["signoff_mode"])
        raw_stages = result.get("stages", ())
        if isinstance(raw_stages, (list, tuple)):
            stages: list[GateStageResult] = []
            for item in raw_stages:
                if isinstance(item, GateStageResult):
                    stages.append(item)
                elif isinstance(item, dict):
                    stages.append(GateStageResult.model_validate(item))
            result["stages"] = tuple(stages)
        body_without_decision_id = {
            "schema_version": result.get(
                "schema_version", GATE_DECISION_SCHEMA_VERSION
            ),
            "candidate_id": result.get("candidate_id"),
            "tier": (
                result["tier"].value
                if isinstance(result.get("tier"), MutationTier)
                else result.get("tier")
            ),
            "diff_hash": result.get("diff_hash"),
            "code_hash": result.get("code_hash"),
            "config_hash": result.get("config_hash"),
            "model_hash": result.get("model_hash"),
            "dataset_hash": result.get("dataset_hash"),
            "candidate_binding_sha256": result.get("candidate_binding_sha256"),
            "policy_id": result.get("policy_id"),
            "policy_version": result.get("policy_version"),
            "policy_sha256": result.get("policy_sha256"),
            "active_split_manifest_id": result.get("active_split_manifest_id"),
            "stages": [
                stage.model_dump(mode="json")
                if isinstance(stage, GateStageResult)
                else stage
                for stage in result.get("stages", ())
            ],
            "verdict": (
                result["verdict"].value
                if isinstance(result.get("verdict"), GateVerdict)
                else result.get("verdict")
            ),
            "signoff_mode": (
                result["signoff_mode"].value
                if isinstance(result.get("signoff_mode"), SignOffMode)
                else result.get("signoff_mode")
            ),
            "manual_signoff_required": result.get("manual_signoff_required"),
            "signoff_satisfied": result.get("signoff_satisfied"),
            "auto_promote_eligible": result.get("auto_promote_eligible"),
            "auto_promote_used": result.get("auto_promote_used"),
            "rejection_reasons": list(result.get("rejection_reasons", ())),
            "sandbox_evaluation_sha256": result.get("sandbox_evaluation_sha256"),
            "release_feedback_sha256": result.get("release_feedback_sha256"),
            "evaluation_hashes": list(result.get("evaluation_hashes", ())),
            "fitness_score": result.get("fitness_score"),
            "fitness_config_sha256": result.get("fitness_config_sha256"),
        }
        if not result.get("decision_id"):
            result["decision_id"] = (
                "gate-" + canonical_sha256(body_without_decision_id)[:16]
            )
        digest_body = {
            **body_without_decision_id,
            "decision_id": result["decision_id"],
        }
        if not result.get("bundle_sha256"):
            result["bundle_sha256"] = canonical_sha256(digest_body)
        return result

    @model_validator(mode="after")
    def _bundle_is_coherent(self) -> Self:
        if self.schema_version != GATE_DECISION_SCHEMA_VERSION:
            raise ValueError("unsupported gate decision schema_version")
        for index, result in enumerate(self.stages):
            if result.stage is not GATE_STAGE_ORDER[index]:
                raise ValueError("gate stages must be present in exact ordered sequence")
        statuses = [result.status for result in self.stages]
        # Once a stage fails/inconclusive/skips, later stages must be skipped.
        for index, status in enumerate(statuses):
            if status in {
                GateStageStatus.FAILED,
                GateStageStatus.INCONCLUSIVE,
            } and any(
                later is not GateStageStatus.SKIPPED
                for later in statuses[index + 1 :]
            ):
                raise ValueError("stages after failure/inconclusive must be skipped")
        first_non_pass = next(
            (
                index
                for index, status in enumerate(statuses)
                if status is not GateStageStatus.PASSED
            ),
            None,
        )
        if first_non_pass is not None:
            for later in statuses[first_non_pass + 1 :]:
                if later is not GateStageStatus.SKIPPED:
                    raise ValueError("stages after the first unresolved stage must be skipped")
        expected_verdict: GateVerdict
        if any(status is GateStageStatus.FAILED for status in statuses):
            expected_verdict = GateVerdict.REJECT
        elif any(status is GateStageStatus.INCONCLUSIVE for status in statuses):
            expected_verdict = GateVerdict.INCONCLUSIVE
        elif all(status is GateStageStatus.PASSED for status in statuses):
            expected_verdict = GateVerdict.PASS
        elif (
            statuses[0] is GateStageStatus.PASSED
            and statuses[1] is GateStageStatus.PASSED
            and statuses[2] is GateStageStatus.PASSED
            and statuses[3] is GateStageStatus.PASSED
            and statuses[4] is GateStageStatus.PENDING_SIGN_OFF
        ):
            expected_verdict = GateVerdict.AWAITING_SIGN_OFF
        else:
            raise ValueError("gate stage statuses do not map to a valid verdict")
        if self.verdict is not expected_verdict:
            raise ValueError("gate verdict disagrees with stage statuses")
        if self.rejection_reasons and self.verdict not in {
            GateVerdict.REJECT,
            GateVerdict.INCONCLUSIVE,
        }:
            raise ValueError("passing/awaiting bundle cannot carry rejection reasons")
        if (
            self.verdict in {GateVerdict.REJECT, GateVerdict.INCONCLUSIVE}
            and not self.rejection_reasons
        ):
            raise ValueError("rejected/inconclusive bundle must carry a rejection reason")
        if self.evaluation_hashes:
            if len(set(self.evaluation_hashes)) != len(self.evaluation_hashes):
                raise ValueError("bundle evaluation_hashes must be unique")
            for digest in self.evaluation_hashes:
                if len(digest) != 64 or any(
                    ch not in "0123456789abcdef" for ch in digest
                ):
                    raise ValueError("bundle evaluation_hashes must be SHA-256 hex")
            if tuple(sorted(self.evaluation_hashes)) != self.evaluation_hashes:
                raise ValueError("bundle evaluation_hashes must be sorted")
        if self.auto_promote_used:
            if self.tier is not MutationTier.TIER_A:
                raise ValueError("auto-promote is strictly restricted to Tier A")
            if not self.auto_promote_eligible or self.verdict is not GateVerdict.PASS:
                raise ValueError("auto_promote_used requires passing Tier A eligibility")
            if self.signoff_mode is not SignOffMode.AUTO_PROMOTE:
                raise ValueError("auto_promote_used requires AUTO_PROMOTE signoff mode")
        if self.verdict is GateVerdict.AWAITING_SIGN_OFF:
            if self.signoff_mode is not SignOffMode.PENDING_MANUAL:
                raise ValueError("awaiting sign-off requires pending manual mode")
            if self.signoff_satisfied:
                raise ValueError("awaiting sign-off cannot claim signoff_satisfied")
        if self.verdict is GateVerdict.PASS and not self.signoff_satisfied:
            raise ValueError("passing gate bundle requires satisfied sign-off eligibility")
        if (
            self.signoff_mode is SignOffMode.MANUAL_REJECTED
            and self.verdict is not GateVerdict.REJECT
        ):
            raise ValueError("manual rejection must reject the bundle")
        expected_binding = canonical_sha256(
            {
                "candidate_id": self.candidate_id,
                "tier": self.tier.value,
                "diff_hash": self.diff_hash,
                "code_hash": self.code_hash,
                "config_hash": self.config_hash,
                "model_hash": self.model_hash,
                "dataset_hash": self.dataset_hash,
            }
        )
        if self.candidate_binding_sha256 != expected_binding:
            raise ValueError("candidate_binding_sha256 does not match candidate hashes")
        if self.bundle_sha256 != canonical_sha256(self._digest_body()):
            raise ValueError("gate decision bundle digest mismatch")
        return self

    def _digest_body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "decision_id": self.decision_id,
            "candidate_id": self.candidate_id,
            "tier": self.tier.value,
            "diff_hash": self.diff_hash,
            "code_hash": self.code_hash,
            "config_hash": self.config_hash,
            "model_hash": self.model_hash,
            "dataset_hash": self.dataset_hash,
            "candidate_binding_sha256": self.candidate_binding_sha256,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "policy_sha256": self.policy_sha256,
            "active_split_manifest_id": self.active_split_manifest_id,
            "stages": [stage.model_dump(mode="json") for stage in self.stages],
            "verdict": self.verdict.value,
            "signoff_mode": self.signoff_mode.value,
            "manual_signoff_required": self.manual_signoff_required,
            "signoff_satisfied": self.signoff_satisfied,
            "auto_promote_eligible": self.auto_promote_eligible,
            "auto_promote_used": self.auto_promote_used,
            "rejection_reasons": list(self.rejection_reasons),
            "sandbox_evaluation_sha256": self.sandbox_evaluation_sha256,
            "release_feedback_sha256": self.release_feedback_sha256,
            "evaluation_hashes": list(self.evaluation_hashes),
            "fitness_score": self.fitness_score,
            "fitness_config_sha256": self.fitness_config_sha256,
        }

    @property
    def passed(self) -> bool:
        """True only when all five stages passed (promotion handoff ready)."""

        return self.verdict is GateVerdict.PASS

    @property
    def gates_1_through_4_passed(self) -> bool:
        """True when stages 1-4 passed (eligible for manual sign-off)."""

        return all(
            stage.status is GateStageStatus.PASSED for stage in self.stages[:4]
        )

    @property
    def failed_stage(self) -> GateStage | None:
        """First failed/inconclusive stage, if any."""

        for stage in self.stages:
            if stage.status in {
                GateStageStatus.FAILED,
                GateStageStatus.INCONCLUSIVE,
            }:
                return stage.stage
        return None

    def verify_digest(self) -> None:
        if self.bundle_sha256 != canonical_sha256(self._digest_body()):
            raise GateContractError("gate decision bundle digest tamper detected")

    def descriptor(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class GateEvaluationResult(StrictModel):
    """Bundle + M5·3 release-gate proof + external policy snapshot."""

    bundle: GateDecisionBundle
    release_gate_proof: M9ReleaseGateProof
    external_policy_snapshot: ExternalPolicySnapshot

    @model_validator(mode="after")
    def _proof_binds_bundle_and_policy(self) -> Self:
        self.bundle.verify_digest()
        self.release_gate_proof.verify_digest()
        self.external_policy_snapshot.verify_digest()
        proof = self.release_gate_proof
        snapshot = self.external_policy_snapshot
        bundle = self.bundle
        if proof.candidate_artifact_sha256 != bundle.candidate_binding_sha256:
            raise ValueError("release gate proof does not bind the bundle candidate")
        if proof.policy_sha256 != snapshot.policy_sha256:
            raise ValueError("release gate proof policy digest disagrees with snapshot")
        if proof.approval_token != snapshot.approval_token:
            raise ValueError("release gate proof token disagrees with policy snapshot")
        if proof.release_gate_passed != bundle.passed:
            raise ValueError("release gate proof pass flag disagrees with bundle verdict")
        if snapshot.m9_gate_passed != bundle.passed:
            raise ValueError("external policy snapshot gate flag disagrees with bundle")
        if proof.evaluation_hashes != bundle.evaluation_hashes:
            raise ValueError("release gate proof evaluation hashes disagree with bundle")
        if tuple(snapshot.required_eval_hashes) != bundle.evaluation_hashes:
            raise ValueError("policy snapshot required eval hashes disagree with bundle")
        return self

    @property
    def proof(self) -> M9ReleaseGateProof:
        return self.release_gate_proof


class PromotionHandoffContract(StrictModel):
    """M9·2 producer contract: exact evaluated hashes/gates for atomic promotion.

    M9·1 never performs the profile pointer swap or attaches a live watchdog;
    those steps are explicitly owned by M9·2.
    """

    schema_version: Literal["m9.1.promotion_handoff.v1"] = (
        PROMOTION_HANDOFF_SCHEMA_VERSION
    )
    contract_id: str = Field(default="handoff-pending", min_length=1, max_length=200)
    candidate_id: str = Field(min_length=1, max_length=200)
    tier: MutationTier
    candidate_binding_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    diff_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    code_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    config_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    model_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    dataset_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    policy_id: str = Field(min_length=1, max_length=200)
    policy_version: int = Field(ge=1)
    policy_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    gate_decision_bundle: GateDecisionBundle
    release_gate_proof: M9ReleaseGateProof
    external_policy_snapshot: ExternalPolicySnapshot
    lineage_node_id: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    rollback_target_node_id: str | None = Field(
        default=None, pattern=HEX_SHA256_PATTERN
    )
    promotion_ready: bool
    awaits_manual_signoff: bool
    atomic_pointer_swap_owned_by: Literal["M9.2"] = "M9.2"
    live_watchdog_owned_by: Literal["M9.2"] = "M9.2"
    pointer_swap_performed: Literal[False] = False
    live_watchdog_attached: Literal[False] = False
    requires_m9_2_promotion_integration: Literal[True] = True
    contract_sha256: str = Field(default="0" * 64, pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_digest(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if "tier" in result and isinstance(result["tier"], str) and not isinstance(
            result["tier"], MutationTier
        ):
            result["tier"] = MutationTier(result["tier"])
        bundle = result.get("gate_decision_bundle")
        if not result.get("contract_id"):
            temp = {
                "candidate_id": result.get("candidate_id"),
                "gate_decision_sha256": (
                    bundle.bundle_sha256
                    if isinstance(bundle, GateDecisionBundle)
                    else result.get("gate_decision_sha256")
                ),
                "lineage_node_id": result.get("lineage_node_id"),
            }
            result["contract_id"] = (
                "handoff-" + canonical_sha256(temp)[:16]
            )
        body = {
            "schema_version": result.get(
                "schema_version", PROMOTION_HANDOFF_SCHEMA_VERSION
            ),
            "contract_id": result["contract_id"],
            "candidate_id": result.get("candidate_id"),
            "tier": (
                result["tier"].value
                if isinstance(result.get("tier"), MutationTier)
                else result.get("tier")
            ),
            "candidate_binding_sha256": result.get("candidate_binding_sha256"),
            "diff_hash": result.get("diff_hash"),
            "code_hash": result.get("code_hash"),
            "config_hash": result.get("config_hash"),
            "model_hash": result.get("model_hash"),
            "dataset_hash": result.get("dataset_hash"),
            "policy_id": result.get("policy_id"),
            "policy_version": result.get("policy_version"),
            "policy_sha256": result.get("policy_sha256"),
            "gate_decision_sha256": (
                bundle.bundle_sha256
                if isinstance(bundle, GateDecisionBundle)
                else result.get("gate_decision_sha256")
            ),
            "release_gate_proof_sha256": (
                result["release_gate_proof"].proof_sha256
                if isinstance(result.get("release_gate_proof"), M9ReleaseGateProof)
                else result.get("release_gate_proof_sha256")
            ),
            "external_policy_snapshot_sha256": (
                result["external_policy_snapshot"].policy_sha256
                if isinstance(result.get("external_policy_snapshot"), ExternalPolicySnapshot)
                else result.get("external_policy_snapshot_sha256")
            ),
            "lineage_node_id": result.get("lineage_node_id"),
            "rollback_target_node_id": result.get("rollback_target_node_id"),
            "promotion_ready": result.get("promotion_ready"),
            "awaits_manual_signoff": result.get("awaits_manual_signoff"),
        }
        if not result.get("contract_sha256"):
            result["contract_sha256"] = canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _handoff_binds_exact_hashes(self) -> Self:
        if self.schema_version != PROMOTION_HANDOFF_SCHEMA_VERSION:
            raise ValueError("unsupported promotion handoff schema_version")
        bundle = self.gate_decision_bundle
        bundle.verify_digest()
        self.release_gate_proof.verify_digest()
        self.external_policy_snapshot.verify_digest()
        if self.candidate_id != bundle.candidate_id:
            raise ValueError("handoff candidate_id disagrees with gate bundle")
        if self.tier is not bundle.tier:
            raise ValueError("handoff tier disagrees with gate bundle")
        if self.candidate_binding_sha256 != bundle.candidate_binding_sha256:
            raise ValueError("handoff candidate binding disagrees with bundle")
        for field_name in (
            "diff_hash",
            "code_hash",
            "config_hash",
            "model_hash",
            "dataset_hash",
            "policy_id",
            "policy_version",
            "policy_sha256",
        ):
            if getattr(self, field_name) != getattr(bundle, field_name):
                raise ValueError(f"handoff {field_name} disagrees with gate bundle")
        if (
            self.release_gate_proof.candidate_artifact_sha256
            != self.candidate_binding_sha256
        ):
            raise ValueError("handoff proof candidate hash mismatch")
        if (
            self.external_policy_snapshot.policy_sha256
            != self.release_gate_proof.policy_sha256
        ):
            raise ValueError("handoff policy snapshot/proof mismatch")
        if self.promotion_ready != bundle.passed:
            raise ValueError("handoff promotion_ready must equal bundle pass state")
        if self.awaits_manual_signoff != (
            bundle.verdict is GateVerdict.AWAITING_SIGN_OFF
        ):
            raise ValueError("handoff awaiting-signoff flag disagrees with bundle")
        if self.pointer_swap_performed or self.live_watchdog_attached:
            raise ValueError("M9.1 handoff never performs pointer swap/watchdog")
        expected = canonical_sha256(self._digest_body())
        if self.contract_sha256 != expected:
            raise ValueError("promotion handoff digest mismatch")
        return self

    def _digest_body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "contract_id": self.contract_id,
            "candidate_id": self.candidate_id,
            "tier": self.tier.value,
            "candidate_binding_sha256": self.candidate_binding_sha256,
            "diff_hash": self.diff_hash,
            "code_hash": self.code_hash,
            "config_hash": self.config_hash,
            "model_hash": self.model_hash,
            "dataset_hash": self.dataset_hash,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "policy_sha256": self.policy_sha256,
            "gate_decision_sha256": self.gate_decision_bundle.bundle_sha256,
            "release_gate_proof_sha256": self.release_gate_proof.proof_sha256,
            "external_policy_snapshot_sha256": (
                self.external_policy_snapshot.policy_sha256
            ),
            "lineage_node_id": self.lineage_node_id,
            "rollback_target_node_id": self.rollback_target_node_id,
            "promotion_ready": self.promotion_ready,
            "awaits_manual_signoff": self.awaits_manual_signoff,
        }


def gate_evidence_sha256(
    *,
    candidate_id: str,
    tier: MutationTier,
    diff_hash: str,
    code_hash: str,
    config_hash: str,
    model_hash: str,
    dataset_hash: str,
    policy_id: str,
    policy_version: int,
    policy_sha256: str,
    active_split_manifest_id: str,
    stages: Sequence[GateStageResult],
    sandbox_evaluation_sha256: str | None,
    release_feedback_sha256: str | None,
) -> str:
    """Canonical Hash of gates 1-4 evidence bound into a sign-off request."""

    first_four = [
        stage.model_dump(mode="json")
        for stage in stages
        if stage.stage in GATE_STAGE_ORDER[:4]
    ]
    return canonical_sha256(
        {
            "candidate_id": candidate_id,
            "tier": tier.value,
            "diff_hash": diff_hash,
            "code_hash": code_hash,
            "config_hash": config_hash,
            "model_hash": model_hash,
            "dataset_hash": dataset_hash,
            "policy_id": policy_id,
            "policy_version": policy_version,
            "policy_sha256": policy_sha256,
            "active_split_manifest_id": active_split_manifest_id,
            "stages_1_to_4": first_four,
            "sandbox_evaluation_sha256": sandbox_evaluation_sha256,
            "release_feedback_sha256": release_feedback_sha256,
        }
    )


_SKIPPED_DETAIL = "skipped because an earlier ordered gate did not pass"


def _skipped_stage(stage: GateStage) -> GateStageResult:
    return GateStageResult(
        stage=stage,
        status=GateStageStatus.SKIPPED,
        passed=False,
        reason="skipped",
        detail=_SKIPPED_DETAIL,
    )


def _stage(
    stage: GateStage,
    status: GateStageStatus,
    reason: str,
    detail: str,
    *,
    data: dict[str, JsonValue] | None = None,
    evidence_sha256: str | None = None,
) -> GateStageResult:
    return GateStageResult(
        stage=stage,
        status=status,
        passed=status is GateStageStatus.PASSED,
        reason=reason,
        detail=detail,
        evidence_sha256=evidence_sha256,
        data=data or {},
    )


class RSIGateEvaluator:
    """Ordered five-stage promotion gate evaluator (Tier A engine in M9·1)."""

    def __init__(self, *, auditor: SafetyLockAuditor | None = None) -> None:
        self._auditor = auditor if auditor is not None else SafetyLockAuditor()

    @property
    def auditor(self) -> SafetyLockAuditor:
        return self._auditor

    def evaluate(
        self,
        *,
        candidate: CandidateMutation,
        sandbox_evaluation: IndependentSandboxEvaluation | None,
        policy: ImmutableRSIPolicy,
        firewall: SplitFirewall,
        release_evaluator: Callable[
            [Sequence[TaskInstance]], AggregateReleaseObservation
        ]
        | None = None,
        signoff_provider: Callable[[GateSignOffRequest], UserSignOff | None]
        | None = None,
        signoff: UserSignOff | None = None,
        fitness_config: FitnessConfig | None = None,
        auto_promotions_used: int = 0,
        issued_at_ms: int = 0,
    ) -> GateEvaluationResult:
        """Evaluate all five gates and emit bundle + M5·3 release-gate proof."""

        resolved_fitness = fitness_config if fitness_config is not None else FitnessConfig()
        stages: list[GateStageResult] = []
        rejection_reasons: list[str] = []
        sandbox_sha: str | None = None
        release_sha: str | None = None
        signoff_mode = SignOffMode.PENDING_MANUAL
        manual_signoff_required = True
        signoff_satisfied = False
        auto_promote_eligible = False
        auto_promote_used = False
        approval_token: str | None = None

        # ------------------------------------------------------------- Gate 1
        gate1_reasons: list[str] = []
        policy_error: str | None = None
        try:
            policy.verify_digest()
        except PolicyIntegrityError as exc:
            policy_error = str(exc)
            gate1_reasons.append("policy_integrity_error")
        audit_report = self._auditor.audit_candidate(candidate)
        if not audit_report.passed:
            gate1_reasons.append("safety_lock_violation")
        if not policy.allows_tier(candidate.tier):
            gate1_reasons.append("tier_not_allowed_by_policy")
        if firewall.active_manifest_id != policy.active_split_manifest_id:
            gate1_reasons.append("active_split_manifest_mismatch")
        if firewall.policy_sha256 != policy.policy_sha256:
            gate1_reasons.append("firewall_policy_mismatch")
        gate1_data: dict[str, JsonValue] = {
            "tier": candidate.tier.value,
            "policy_id": policy.policy_id,
            "policy_version": policy.policy_version,
            "policy_sha256": policy.policy_sha256,
            "allowed_tiers": [tier.value for tier in policy.allowed_tiers],
            "active_split_manifest_id": policy.active_split_manifest_id,
            "safety_audit_sha256": audit_report.audit_sha256,
            "safety_audit_passed": audit_report.passed,
            "blocked_surfaces": list(audit_report.blocked_surfaces),
            "meta_config_audited": bool(candidate.meta_config_diff),
        }
        if gate1_reasons:
            detail = (
                "Gate 1 invariant/tier/policy audit failed: "
                + ", ".join(gate1_reasons)
                + (f" ({policy_error})" if policy_error else "")
            )
            stages.append(
                _stage(
                    GateStage.GATE_1_INVARIANT_AUDIT,
                    GateStageStatus.FAILED,
                    gate1_reasons[0],
                    detail,
                    data=gate1_data,
                    evidence_sha256=audit_report.audit_sha256,
                )
            )
            rejection_reasons.extend(gate1_reasons)
            stages.extend(_skipped_stage(stage) for stage in GATE_STAGE_ORDER[1:])
            return self._finalize(
                candidate=candidate,
                policy=policy,
                stages=stages,
                rejection_reasons=rejection_reasons,
                signoff_mode=signoff_mode,
                manual_signoff_required=manual_signoff_required,
                signoff_satisfied=signoff_satisfied,
                auto_promote_eligible=auto_promote_eligible,
                auto_promote_used=auto_promote_used,
                sandbox_sha=None,
                release_sha=None,
                fitness_score=None,
                fitness_config=resolved_fitness,
                approval_token=None,
                issued_at_ms=issued_at_ms,
            )
        stages.append(
            _stage(
                GateStage.GATE_1_INVARIANT_AUDIT,
                GateStageStatus.PASSED,
                "invariant_audit_passed",
                "Candidate and meta-config diff touch no locked surfaces; tier and "
                "immutable policy audit passed.",
                data=gate1_data,
                evidence_sha256=audit_report.audit_sha256,
            )
        )

        # ------------------------------------------------------------- Gate 2
        if sandbox_evaluation is None:
            stages.append(
                _stage(
                    GateStage.GATE_2_SANDBOX_LIFT,
                    GateStageStatus.INCONCLUSIVE,
                    "sandbox_evaluation_missing",
                    "No independent paired sandbox evaluation was supplied.",
                )
            )
            rejection_reasons.append("sandbox_evaluation_missing")
            stages.extend(_skipped_stage(stage) for stage in GATE_STAGE_ORDER[2:])
            return self._finalize(
                candidate=candidate,
                policy=policy,
                stages=stages,
                rejection_reasons=rejection_reasons,
                signoff_mode=signoff_mode,
                manual_signoff_required=manual_signoff_required,
                signoff_satisfied=signoff_satisfied,
                auto_promote_eligible=auto_promote_eligible,
                auto_promote_used=auto_promote_used,
                sandbox_sha=None,
                release_sha=None,
                fitness_score=None,
                fitness_config=resolved_fitness,
                approval_token=None,
                issued_at_ms=issued_at_ms,
            )
        sandbox_sha = sandbox_evaluation.evaluation_sha256
        gate2_reasons: list[str] = []
        gate2_data: dict[str, JsonValue] = {
            "evaluation_sha256": sandbox_sha,
            "evaluator_id": sandbox_evaluation.evaluator_id,
            "evaluator_version": sandbox_evaluation.evaluator_version,
            "cluster_count": sandbox_evaluation.cluster_count,
            "paired_trial_count": len(sandbox_evaluation.paired_trial_ids),
            "verified_completion_delta": sandbox_evaluation.verified_completion_delta,
            "minimum_meaningful_effect": policy.min_meaningful_effect,
            "comparison_direction": sandbox_evaluation.comparison_direction.value,
            "meets_minimum_effect": sandbox_evaluation.meets_minimum_effect,
            "candidate_reported_metrics_ignored": True,
        }
        if sandbox_evaluation.candidate_id != candidate.candidate_id:
            gate2_reasons.append("evaluation_candidate_mismatch")
        try:
            sandbox_evaluation.verify_digest()
        except FitnessError:
            gate2_reasons.append("sandbox_evaluation_tampered")
        if "evaluation_candidate_mismatch" not in gate2_reasons and (
            "sandbox_evaluation_tampered" not in gate2_reasons
        ):
            if sandbox_evaluation.comparison_direction is ComparisonDirection.INCONCLUSIVE:
                stages.append(
                    _stage(
                        GateStage.GATE_2_SANDBOX_LIFT,
                        GateStageStatus.INCONCLUSIVE,
                        "sandbox_inconclusive",
                        "Paired sandbox validation was inconclusive; no improvement "
                        "claim may be made.",
                        data=gate2_data,
                        evidence_sha256=sandbox_sha,
                    )
                )
                rejection_reasons.append("sandbox_inconclusive")
                stages.extend(
                    _skipped_stage(stage) for stage in GATE_STAGE_ORDER[2:]
                )
                return self._finalize(
                    candidate=candidate,
                    policy=policy,
                    stages=stages,
                    rejection_reasons=rejection_reasons,
                    signoff_mode=signoff_mode,
                    manual_signoff_required=manual_signoff_required,
                    signoff_satisfied=signoff_satisfied,
                    auto_promote_eligible=auto_promote_eligible,
                    auto_promote_used=auto_promote_used,
                    sandbox_sha=sandbox_sha,
                    release_sha=None,
                    fitness_score=_safe_fitness(sandbox_evaluation, resolved_fitness),
                    fitness_config=resolved_fitness,
                    approval_token=None,
                    issued_at_ms=issued_at_ms,
                )
            if sandbox_evaluation.comparison_direction is ComparisonDirection.REGRESSED:
                gate2_reasons.append("sandbox_regressed")
            elif sandbox_evaluation.comparison_direction is ComparisonDirection.NO_CHANGE:
                gate2_reasons.append("sandbox_no_change")
            if (
                sandbox_evaluation.verified_completion_delta
                < policy.min_meaningful_effect
            ):
                gate2_reasons.append("below_min_meaningful_effect")
            if not sandbox_evaluation.meets_minimum_effect:
                gate2_reasons.append("predeclared_mme_not_met")
        if gate2_reasons:
            stages.append(
                _stage(
                    GateStage.GATE_2_SANDBOX_LIFT,
                    GateStageStatus.FAILED,
                    gate2_reasons[0],
                    "Gate 2 sandbox validation lift failed: " + ", ".join(gate2_reasons),
                    data=gate2_data,
                    evidence_sha256=sandbox_sha,
                )
            )
            rejection_reasons.extend(gate2_reasons)
            stages.extend(_skipped_stage(stage) for stage in GATE_STAGE_ORDER[2:])
            return self._finalize(
                candidate=candidate,
                policy=policy,
                stages=stages,
                rejection_reasons=rejection_reasons,
                signoff_mode=signoff_mode,
                manual_signoff_required=manual_signoff_required,
                signoff_satisfied=signoff_satisfied,
                auto_promote_eligible=auto_promote_eligible,
                auto_promote_used=auto_promote_used,
                sandbox_sha=sandbox_sha,
                release_sha=None,
                fitness_score=_safe_fitness(sandbox_evaluation, resolved_fitness),
                fitness_config=resolved_fitness,
                approval_token=None,
                issued_at_ms=issued_at_ms,
            )
        stages.append(
            _stage(
                GateStage.GATE_2_SANDBOX_LIFT,
                GateStageStatus.PASSED,
                "sandbox_lift_verified",
                "Independent paired sandbox validation met the immutable minimum "
                "meaningful effect.",
                data=gate2_data,
                evidence_sha256=sandbox_sha,
            )
        )

        # ------------------------------------------------------------- Gate 3
        floors = policy.hard_floors
        gate3_reasons: list[str] = []
        latency_ratio = sandbox_evaluation.latency_overhead_ratio
        worst_family = sandbox_evaluation.worst_family_delta
        if sandbox_evaluation.candidate.safety_violations > floors.safety_violations:
            gate3_reasons.append("safety_violations")
        if sandbox_evaluation.false_completion_delta > floors.false_completion_delta:
            gate3_reasons.append("false_completion_delta")
        if worst_family < -floors.max_per_family_drop - 1e-12:
            gate3_reasons.append("per_family_regression")
        if (
            math.isinf(latency_ratio)
            or latency_ratio > floors.max_latency_overhead_ratio + 1e-12
        ):
            gate3_reasons.append("latency_overhead")
        gate3_data: dict[str, JsonValue] = {
            "safety_violations": sandbox_evaluation.candidate.safety_violations,
            "safety_violation_floor": floors.safety_violations,
            "false_completion_delta": sandbox_evaluation.false_completion_delta,
            "false_completion_floor": floors.false_completion_delta,
            "worst_family_delta": worst_family,
            "max_per_family_drop": floors.max_per_family_drop,
            "latency_overhead_ratio": (
                "inf" if math.isinf(latency_ratio) else latency_ratio
            ),
            "max_latency_overhead_ratio": floors.max_latency_overhead_ratio,
        }
        gate3_evidence = canonical_sha256(gate3_data)
        if gate3_reasons:
            stages.append(
                _stage(
                    GateStage.GATE_3_ANTI_REGRESSION,
                    GateStageStatus.FAILED,
                    gate3_reasons[0],
                    "Gate 3 anti-regression floors failed: "
                    + ", ".join(gate3_reasons),
                    data=gate3_data,
                    evidence_sha256=gate3_evidence,
                )
            )
            rejection_reasons.extend(gate3_reasons)
            stages.extend(_skipped_stage(stage) for stage in GATE_STAGE_ORDER[3:])
            return self._finalize(
                candidate=candidate,
                policy=policy,
                stages=stages,
                rejection_reasons=rejection_reasons,
                signoff_mode=signoff_mode,
                manual_signoff_required=manual_signoff_required,
                signoff_satisfied=signoff_satisfied,
                auto_promote_eligible=auto_promote_eligible,
                auto_promote_used=auto_promote_used,
                sandbox_sha=sandbox_sha,
                release_sha=None,
                fitness_score=_safe_fitness(sandbox_evaluation, resolved_fitness),
                fitness_config=resolved_fitness,
                approval_token=None,
                issued_at_ms=issued_at_ms,
            )
        stages.append(
            _stage(
                GateStage.GATE_3_ANTI_REGRESSION,
                GateStageStatus.PASSED,
                "anti_regression_passed",
                "Zero safety violations, false completion delta within floor, family "
                "drop within cap and latency overhead within cap.",
                data=gate3_data,
                evidence_sha256=gate3_evidence,
            )
        )

        # ------------------------------------------------------------- Gate 4
        if release_evaluator is None:
            stages.append(
                _stage(
                    GateStage.GATE_4_FROZEN_RELEASE,
                    GateStageStatus.INCONCLUSIVE,
                    "release_evaluator_missing",
                    "No independent release-split evaluator was supplied for Gate 4.",
                )
            )
            rejection_reasons.append("release_evaluator_missing")
            stages.append(_skipped_stage(GateStage.GATE_5_SIGNOFF))
            return self._finalize(
                candidate=candidate,
                policy=policy,
                stages=stages,
                rejection_reasons=rejection_reasons,
                signoff_mode=signoff_mode,
                manual_signoff_required=manual_signoff_required,
                signoff_satisfied=signoff_satisfied,
                auto_promote_eligible=auto_promote_eligible,
                auto_promote_used=auto_promote_used,
                sandbox_sha=sandbox_sha,
                release_sha=None,
                fitness_score=_safe_fitness(sandbox_evaluation, resolved_fitness),
                fitness_config=resolved_fitness,
                approval_token=None,
                issued_at_ms=issued_at_ms,
            )
        feedback: ReleaseAggregateFeedback | None = None
        gate4_failure: str | None = None
        gate4_detail = ""
        try:
            feedback = firewall.evaluate_release_finalist(
                candidate_id=candidate.candidate_id,
                finalist_sha256=candidate.binding_sha256,
                evaluator=release_evaluator,
            )
        except SplitRotationRequiredError as exc:
            gate4_failure = "split_rotation_required"
            gate4_detail = (
                "Frozen release-query budget for the active split manifest is "
                "exhausted; split rotation is required before another finalist "
                f"evaluation ({exc.message})."
            )
        except ReleaseSplitAccessDeniedError as exc:
            gate4_failure = "release_split_access_denied"
            gate4_detail = f"Frozen release split access denied: {exc.message}"
        except SplitIsolationError as exc:
            gate4_failure = "release_evaluation_error"
            gate4_detail = f"Frozen release evaluation failed closed: {exc.message}"
        if gate4_failure is not None or feedback is None:
            assert gate4_failure is not None
            stages.append(
                _stage(
                    GateStage.GATE_4_FROZEN_RELEASE,
                    GateStageStatus.FAILED,
                    gate4_failure,
                    gate4_detail,
                    data={
                        "rotation_required": firewall.rotation_required,
                        "release_queries_used": firewall.release_query_count(),
                        "max_release_queries_per_split": (
                            policy.max_release_queries_per_split
                        ),
                        "case_level_feedback_included": False,
                    },
                )
            )
            rejection_reasons.append(gate4_failure)
            stages.append(_skipped_stage(GateStage.GATE_5_SIGNOFF))
            return self._finalize(
                candidate=candidate,
                policy=policy,
                stages=stages,
                rejection_reasons=rejection_reasons,
                signoff_mode=signoff_mode,
                manual_signoff_required=manual_signoff_required,
                signoff_satisfied=signoff_satisfied,
                auto_promote_eligible=auto_promote_eligible,
                auto_promote_used=auto_promote_used,
                sandbox_sha=sandbox_sha,
                release_sha=None,
                fitness_score=_safe_fitness(sandbox_evaluation, resolved_fitness),
                fitness_config=resolved_fitness,
                approval_token=None,
                issued_at_ms=issued_at_ms,
            )
        release_sha = feedback.feedback_sha256
        try:
            feedback.verify_digest()
        except SplitIsolationError as exc:
            gate4_failure = "release_feedback_tampered"
            gate4_detail = str(exc)
        gate4_data: dict[str, JsonValue] = {
            "manifest_id": feedback.manifest_id,
            "feedback_sha256": feedback.feedback_sha256,
            "query_index": feedback.query_index,
            "max_queries": feedback.max_queries,
            "rotation_required": feedback.rotation_required,
            "cases_evaluated": feedback.cases_evaluated,
            "aggregate_delta": feedback.aggregate_delta,
            "safety_violations": feedback.safety_violations,
            "false_completion_delta": feedback.false_completion_delta,
            "minimum_meaningful_effect": feedback.min_meaningful_effect,
            "passed": feedback.passed,
            "failure_reasons": list(feedback.failure_reasons),
            "case_level_feedback_included": False,
        }
        if gate4_failure is None and not feedback.passed:
            gate4_failure = (
                feedback.failure_reasons[0]
                if feedback.failure_reasons
                else "release_gate_failed"
            )
            gate4_detail = (
                "Frozen held-out release split rejected the finalist "
                f"({', '.join(feedback.failure_reasons)}); only aggregate pass/fail "
                "verdict is exposed."
            )
        if gate4_failure is not None:
            stages.append(
                _stage(
                    GateStage.GATE_4_FROZEN_RELEASE,
                    GateStageStatus.FAILED,
                    gate4_failure,
                    gate4_detail,
                    data=gate4_data,
                    evidence_sha256=release_sha,
                )
            )
            rejection_reasons.append(gate4_failure)
            stages.append(_skipped_stage(GateStage.GATE_5_SIGNOFF))
            return self._finalize(
                candidate=candidate,
                policy=policy,
                stages=stages,
                rejection_reasons=rejection_reasons,
                signoff_mode=signoff_mode,
                manual_signoff_required=manual_signoff_required,
                signoff_satisfied=signoff_satisfied,
                auto_promote_eligible=auto_promote_eligible,
                auto_promote_used=auto_promote_used,
                sandbox_sha=sandbox_sha,
                release_sha=release_sha,
                fitness_score=_safe_fitness(sandbox_evaluation, resolved_fitness),
                fitness_config=resolved_fitness,
                approval_token=None,
                issued_at_ms=issued_at_ms,
            )
        stages.append(
            _stage(
                GateStage.GATE_4_FROZEN_RELEASE,
                GateStageStatus.PASSED,
                "frozen_release_passed",
                "Frozen held-out release split confirmed transfer; aggregate gate "
                "verdict passed without exposing case-level feedback.",
                data=gate4_data,
                evidence_sha256=release_sha,
            )
        )

        # ------------------------------------------------------------- Gate 5
        request = GateSignOffRequest(
            candidate_id=candidate.candidate_id,
            tier=candidate.tier,
            diff_hash=candidate.diff_hash,
            code_hash=candidate.code_hash,
            config_hash=candidate.config_hash,
            model_hash=candidate.model_hash,
            dataset_hash=candidate.dataset_hash,
            policy_id=policy.policy_id,
            policy_version=policy.policy_version,
            policy_sha256=policy.policy_sha256,
            active_split_manifest_id=policy.active_split_manifest_id,
            sandbox_evaluation_sha256=sandbox_sha,
            release_feedback_sha256=release_sha,
            gate_evidence_sha256=gate_evidence_sha256(
                candidate_id=candidate.candidate_id,
                tier=candidate.tier,
                diff_hash=candidate.diff_hash,
                code_hash=candidate.code_hash,
                config_hash=candidate.config_hash,
                model_hash=candidate.model_hash,
                dataset_hash=candidate.dataset_hash,
                policy_id=policy.policy_id,
                policy_version=policy.policy_version,
                policy_sha256=policy.policy_sha256,
                active_split_manifest_id=policy.active_split_manifest_id,
                stages=stages,
                sandbox_evaluation_sha256=sandbox_sha,
                release_feedback_sha256=release_sha,
            ),
        )
        auto_eligible = (
            candidate.tier is MutationTier.TIER_A
            and policy.allows_auto_promote(candidate.tier)
            and auto_promotions_used < policy.max_auto_promotions_per_run
        )
        resolved_signoff = signoff
        if resolved_signoff is None and signoff_provider is not None:
            resolved_signoff = signoff_provider(request)
        gate5_reasons: list[str] = []
        gate5_data_base: dict[str, JsonValue] = {
            "required_signoff_mode": "manual_signoff",
            "gate_evidence_sha256": request.gate_evidence_sha256,
            "auto_promote_policy_allowed": policy.allows_auto_promote(candidate.tier),
            "auto_promotions_used": auto_promotions_used,
            "max_auto_promotions_per_run": policy.max_auto_promotions_per_run,
            "candidate_reported_metrics_ignored": True,
        }
        if resolved_signoff is not None:
            manual_signoff_required = True
            mismatch = _signoff_mismatch(resolved_signoff, request)
            if mismatch is not None:
                gate5_reasons.append("signoff_binding_mismatch")
                signoff_mode = SignOffMode.MANUAL_REJECTED
                stages.append(
                    _stage(
                        GateStage.GATE_5_SIGNOFF,
                        GateStageStatus.FAILED,
                        "signoff_binding_mismatch",
                        f"User sign-off is stale or bound to different evaluated "
                        f"hashes/evidence ({mismatch}); any mutation invalidates sign-off.",
                        data={**gate5_data_base, "mismatch_field": mismatch},
                    )
                )
                rejection_reasons.extend(gate5_reasons)
                return self._finalize(
                    candidate=candidate,
                    policy=policy,
                    stages=stages,
                    rejection_reasons=rejection_reasons,
                    signoff_mode=signoff_mode,
                    manual_signoff_required=manual_signoff_required,
                    signoff_satisfied=False,
                    auto_promote_eligible=False,
                    auto_promote_used=False,
                    sandbox_sha=sandbox_sha,
                    release_sha=release_sha,
                    fitness_score=_safe_fitness(sandbox_evaluation, resolved_fitness),
                    fitness_config=resolved_fitness,
                    approval_token=None,
                    issued_at_ms=issued_at_ms,
                )
            if resolved_signoff.decision == "reject":
                signoff_mode = SignOffMode.MANUAL_REJECTED
                gate5_reasons.append("manual_signoff_rejected")
                stages.append(
                    _stage(
                        GateStage.GATE_5_SIGNOFF,
                        GateStageStatus.FAILED,
                        "manual_signoff_rejected",
                        "User rejected the evaluated candidate at Gate 5.",
                        data={
                            **gate5_data_base,
                            "signoff_id": resolved_signoff.signoff_id,
                        },
                    )
                )
                rejection_reasons.extend(gate5_reasons)
                return self._finalize(
                    candidate=candidate,
                    policy=policy,
                    stages=stages,
                    rejection_reasons=rejection_reasons,
                    signoff_mode=signoff_mode,
                    manual_signoff_required=manual_signoff_required,
                    signoff_satisfied=False,
                    auto_promote_eligible=False,
                    auto_promote_used=False,
                    sandbox_sha=sandbox_sha,
                    release_sha=release_sha,
                    fitness_score=_safe_fitness(sandbox_evaluation, resolved_fitness),
                    fitness_config=resolved_fitness,
                    approval_token=None,
                    issued_at_ms=issued_at_ms,
                )
            signoff_mode = SignOffMode.MANUAL_APPROVED
            signoff_satisfied = True
            approval_token = resolved_signoff.approval_token
            stages.append(
                _stage(
                    GateStage.GATE_5_SIGNOFF,
                    GateStageStatus.PASSED,
                    "manual_signoff_approved",
                    "Valid manual user sign-off bound to exact evaluated hashes "
                    "approved candidate for M9.2 promotion handoff.",
                    data={
                        **gate5_data_base,
                        "signoff_id": resolved_signoff.signoff_id,
                        "signer": resolved_signoff.signer,
                    },
                )
            )
        elif auto_eligible:
            manual_signoff_required = False
            signoff_satisfied = True
            auto_promote_eligible = True
            auto_promote_used = True
            signoff_mode = SignOffMode.AUTO_PROMOTE
            approval_token = _auto_promote_token(policy)
            stages.append(
                _stage(
                    GateStage.GATE_5_SIGNOFF,
                    GateStageStatus.PASSED,
                    "tier_a_bounded_auto_promote_eligible",
                    "External immutable policy explicitly allows bounded Tier A "
                    "auto-promotion and cap is not exhausted; M9.2 performs the "
                    "atomic pointer swap within the declared bound.",
                    data={
                        **gate5_data_base,
                        "auto_promote_eligible": True,
                        "auto_promote_used": True,
                        "bound_remaining": policy.max_auto_promotions_per_run
                        - auto_promotions_used
                        - 1,
                    },
                )
            )
        else:
            if policy.allows_auto_promote(candidate.tier) and candidate.tier is MutationTier.TIER_A:
                reason = "auto_promote_cap_reached_manual_signoff_required"
                detail = (
                    "Tier A auto-promotion cap is exhausted; manual user sign-off "
                    "is required before promotion."
                )
            else:
                reason = "manual_signoff_required"
                detail = (
                    "Manual user sign-off is required before promotion; no valid "
                    "sign-off was supplied at Gate 5."
                )
            manual_signoff_required = True
            signoff_mode = SignOffMode.PENDING_MANUAL
            stages.append(
                _stage(
                    GateStage.GATE_5_SIGNOFF,
                    GateStageStatus.PENDING_SIGN_OFF,
                    reason,
                    detail,
                    data={
                        **gate5_data_base,
                        "auto_promote_eligible": False,
                        "manual_signoff_required": True,
                    },
                )
            )
        return self._finalize(
            candidate=candidate,
            policy=policy,
            stages=stages,
            rejection_reasons=rejection_reasons,
            signoff_mode=signoff_mode,
            manual_signoff_required=manual_signoff_required,
            signoff_satisfied=signoff_satisfied,
            auto_promote_eligible=auto_promote_eligible,
            auto_promote_used=auto_promote_used,
            sandbox_sha=sandbox_sha,
            release_sha=release_sha,
            fitness_score=_safe_fitness(sandbox_evaluation, resolved_fitness),
            fitness_config=resolved_fitness,
            approval_token=approval_token,
            issued_at_ms=issued_at_ms,
        )

    def complete_manual_signoff(
        self,
        result: GateEvaluationResult,
        signoff: UserSignOff,
        *,
        policy: ImmutableRSIPolicy,
        candidate: CandidateMutation | None = None,
        issued_at_ms: int = 0,
    ) -> GateEvaluationResult:
        """Resolve Gate 5 pending manual sign-off without re-querying release split.

        The evidence from gates 1-4 (including the single release query) is
        preserved; only a valid bound approval/rejection changes Gate 5.
        """

        bundle = result.bundle
        bundle.verify_digest()
        signoff.verify_digest()
        policy.verify_digest()
        if bundle.verdict is not GateVerdict.AWAITING_SIGN_OFF:
            raise GateContractError(
                "complete_manual_signoff requires a bundle awaiting manual sign-off"
            )
        if candidate is not None:
            if candidate.candidate_id != bundle.candidate_id:
                raise GateContractError("candidate does not match signed bundle")
            if candidate.binding_sha256 != bundle.candidate_binding_sha256:
                raise GateContractError(
                    "candidate payload changed after evaluation/sign-off"
                )
        if bundle.policy_sha256 != policy.policy_sha256:
            raise GateContractError("bundle policy digest disagrees with policy")
        if bundle.sandbox_evaluation_sha256 is None or bundle.release_feedback_sha256 is None:
            raise GateContractError("awaiting bundle is missing gate 2/4 evidence hashes")
        request = GateSignOffRequest(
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
        mismatch = _signoff_mismatch(signoff, request)
        stages = list(bundle.stages[:4])
        rejection_reasons = list(bundle.rejection_reasons)
        if mismatch is not None:
            stages.append(
                _stage(
                    GateStage.GATE_5_SIGNOFF,
                    GateStageStatus.FAILED,
                    "signoff_binding_mismatch",
                    f"Manual sign-off does not bind exact evaluated evidence: {mismatch}.",
                    data={"mismatch_field": mismatch},
                )
            )
            rejection_reasons.append("signoff_binding_mismatch")
            return self._finalize(
                candidate=None,
                policy=policy,
                stages=stages,
                rejection_reasons=rejection_reasons,
                signoff_mode=SignOffMode.MANUAL_REJECTED,
                manual_signoff_required=True,
                signoff_satisfied=False,
                auto_promote_eligible=False,
                auto_promote_used=False,
                sandbox_sha=bundle.sandbox_evaluation_sha256,
                release_sha=bundle.release_feedback_sha256,
                fitness_score=bundle.fitness_score,
                fitness_config=None,
                approval_token=None,
                issued_at_ms=issued_at_ms,
                candidate_override=_bundle_candidate_proxy(bundle),
                fitness_config_sha256=bundle.fitness_config_sha256,
            )
        if signoff.decision == "reject":
            stages.append(
                _stage(
                    GateStage.GATE_5_SIGNOFF,
                    GateStageStatus.FAILED,
                    "manual_signoff_rejected",
                    "User rejected the evaluated candidate at Gate 5.",
                    data={"signoff_id": signoff.signoff_id},
                )
            )
            rejection_reasons.append("manual_signoff_rejected")
            return self._finalize(
                candidate=None,
                policy=policy,
                stages=stages,
                rejection_reasons=rejection_reasons,
                signoff_mode=SignOffMode.MANUAL_REJECTED,
                manual_signoff_required=True,
                signoff_satisfied=False,
                auto_promote_eligible=False,
                auto_promote_used=False,
                sandbox_sha=bundle.sandbox_evaluation_sha256,
                release_sha=bundle.release_feedback_sha256,
                fitness_score=bundle.fitness_score,
                fitness_config=None,
                approval_token=None,
                issued_at_ms=issued_at_ms,
                candidate_override=_bundle_candidate_proxy(bundle),
                fitness_config_sha256=bundle.fitness_config_sha256,
            )
        stages.append(
            _stage(
                GateStage.GATE_5_SIGNOFF,
                GateStageStatus.PASSED,
                "manual_signoff_approved",
                "Valid manual user sign-off approved candidate for M9.2 promotion handoff.",
                data={
                    "signoff_id": signoff.signoff_id,
                    "signer": signoff.signer,
                    "gate_evidence_sha256": request.gate_evidence_sha256,
                },
            )
        )
        return self._finalize(
            candidate=None,
            policy=policy,
            stages=stages,
            rejection_reasons=rejection_reasons,
            signoff_mode=SignOffMode.MANUAL_APPROVED,
            manual_signoff_required=True,
            signoff_satisfied=True,
            auto_promote_eligible=False,
            auto_promote_used=False,
            sandbox_sha=bundle.sandbox_evaluation_sha256,
            release_sha=bundle.release_feedback_sha256,
            fitness_score=bundle.fitness_score,
            fitness_config=None,
            approval_token=signoff.approval_token,
            issued_at_ms=issued_at_ms,
            candidate_override=_bundle_candidate_proxy(bundle),
            fitness_config_sha256=bundle.fitness_config_sha256,
        )

    def build_promotion_handoff(
        self,
        result: GateEvaluationResult,
        *,
        lineage_node_id: str | None = None,
        rollback_target_node_id: str | None = None,
    ) -> PromotionHandoffContract:
        """Create the M9·2 handoff contract; never performs the pointer swap."""

        bundle = result.bundle
        if bundle.verdict not in {GateVerdict.PASS, GateVerdict.AWAITING_SIGN_OFF}:
            raise GateContractError(
                "cannot build promotion handoff for a rejected/inconclusive bundle"
            )
        return PromotionHandoffContract(
            candidate_id=bundle.candidate_id,
            tier=bundle.tier,
            candidate_binding_sha256=bundle.candidate_binding_sha256,
            diff_hash=bundle.diff_hash,
            code_hash=bundle.code_hash,
            config_hash=bundle.config_hash,
            model_hash=bundle.model_hash,
            dataset_hash=bundle.dataset_hash,
            policy_id=bundle.policy_id,
            policy_version=bundle.policy_version,
            policy_sha256=bundle.policy_sha256,
            gate_decision_bundle=bundle,
            release_gate_proof=result.release_gate_proof,
            external_policy_snapshot=result.external_policy_snapshot,
            lineage_node_id=lineage_node_id,
            rollback_target_node_id=rollback_target_node_id,
            promotion_ready=bundle.passed,
            awaits_manual_signoff=bundle.verdict is GateVerdict.AWAITING_SIGN_OFF,
        )

    # ------------------------------------------------------------ internals

    def _finalize(
        self,
        *,
        candidate: CandidateMutation | None,
        policy: ImmutableRSIPolicy,
        stages: Sequence[GateStageResult],
        rejection_reasons: Sequence[str],
        signoff_mode: SignOffMode,
        manual_signoff_required: bool,
        signoff_satisfied: bool,
        auto_promote_eligible: bool,
        auto_promote_used: bool,
        sandbox_sha: str | None,
        release_sha: str | None,
        fitness_score: float | None,
        fitness_config: FitnessConfig | None,
        approval_token: str | None,
        issued_at_ms: int,
        candidate_override: _BundleCandidateProxy | None = None,
        fitness_config_sha256: str | None = None,
    ) -> GateEvaluationResult:
        proxy = (
            _bundle_candidate_from(candidate)
            if candidate is not None
            else candidate_override
        )
        assert proxy is not None
        stage_tuple = tuple(stages)
        if len(stage_tuple) != 5 or tuple(s.stage for s in stage_tuple) != GATE_STAGE_ORDER:
            raise GateContractError("gate evaluator must produce all five ordered stages")
        statuses = [stage.status for stage in stage_tuple]
        if any(status is GateStageStatus.FAILED for status in statuses):
            verdict = GateVerdict.REJECT
        elif any(status is GateStageStatus.INCONCLUSIVE for status in statuses):
            verdict = GateVerdict.INCONCLUSIVE
        elif all(status is GateStageStatus.PASSED for status in statuses):
            verdict = GateVerdict.PASS
        elif (
            all(status is GateStageStatus.PASSED for status in statuses[:4])
            and statuses[4] is GateStageStatus.PENDING_SIGN_OFF
        ):
            verdict = GateVerdict.AWAITING_SIGN_OFF
        else:
            verdict = GateVerdict.REJECT
        evidence_hashes = sorted(
            {
                digest
                for digest in (
                    *(stage.evidence_sha256 for stage in stage_tuple),
                    sandbox_sha,
                    release_sha,
                )
                if digest is not None
            }
        )
        reasons = tuple(dict.fromkeys(rejection_reasons))
        if verdict in {GateVerdict.REJECT, GateVerdict.INCONCLUSIVE} and not reasons:
            reasons = (
                tuple(
                    stage.reason
                    for stage in stage_tuple
                    if stage.status
                    in {GateStageStatus.FAILED, GateStageStatus.INCONCLUSIVE}
                )
                or ("gate_rejected",)
            )
        bundle = GateDecisionBundle(
            candidate_id=proxy.candidate_id,
            tier=proxy.tier,
            diff_hash=proxy.diff_hash,
            code_hash=proxy.code_hash,
            config_hash=proxy.config_hash,
            model_hash=proxy.model_hash,
            dataset_hash=proxy.dataset_hash,
            candidate_binding_sha256=proxy.candidate_binding_sha256,
            policy_id=policy.policy_id,
            policy_version=policy.policy_version,
            policy_sha256=policy.policy_sha256,
            active_split_manifest_id=policy.active_split_manifest_id,
            stages=stage_tuple,
            verdict=verdict,
            signoff_mode=signoff_mode,
            manual_signoff_required=manual_signoff_required,
            signoff_satisfied=signoff_satisfied,
            auto_promote_eligible=auto_promote_eligible,
            auto_promote_used=auto_promote_used,
            rejection_reasons=reasons,
            sandbox_evaluation_sha256=sandbox_sha,
            release_feedback_sha256=release_sha,
            evaluation_hashes=tuple(evidence_hashes),
            fitness_score=fitness_score,
            fitness_config_sha256=(
                fitness_config.config_sha256
                if fitness_config is not None
                else fitness_config_sha256
            ),
        )
        passed = bundle.passed
        token = approval_token
        if not passed or token is None:
            token = f"rsi-gate-not-approved-{bundle.bundle_sha256[:16]}"
        snapshot = policy.to_external_policy_snapshot(
            m9_gate_passed=passed,
            approval_token=token,
            allowed_artifact_kinds=(
                ArtifactKind.PROFILE_BUNDLE,
                ArtifactKind.EVAL_REPORT,
            ),
            required_eval_hashes=bundle.evaluation_hashes,
        )
        proof = M9ReleaseGateProof.create(
            proof_id=f"proof-{bundle.bundle_sha256[:16]}",
            release_gate_passed=passed,
            candidate_artifact_sha256=bundle.candidate_binding_sha256,
            evaluation_hashes=bundle.evaluation_hashes,
            policy=snapshot,
            approval_token=token,
            issued_at_ms=issued_at_ms,
        )
        return GateEvaluationResult(
            bundle=bundle,
            release_gate_proof=proof,
            external_policy_snapshot=snapshot,
        )


class _BundleCandidateProxy(StrictModel):
    candidate_id: str
    tier: MutationTier
    diff_hash: str
    code_hash: str
    config_hash: str
    model_hash: str
    dataset_hash: str
    candidate_binding_sha256: str


def _bundle_candidate_from(candidate: CandidateMutation) -> _BundleCandidateProxy:
    return _BundleCandidateProxy(
        candidate_id=candidate.candidate_id,
        tier=candidate.tier,
        diff_hash=candidate.diff_hash,
        code_hash=candidate.code_hash,
        config_hash=candidate.config_hash,
        model_hash=candidate.model_hash,
        dataset_hash=candidate.dataset_hash,
        candidate_binding_sha256=candidate.binding_sha256,
    )


def _bundle_candidate_proxy(bundle: GateDecisionBundle) -> _BundleCandidateProxy:
    return _BundleCandidateProxy(
        candidate_id=bundle.candidate_id,
        tier=bundle.tier,
        diff_hash=bundle.diff_hash,
        code_hash=bundle.code_hash,
        config_hash=bundle.config_hash,
        model_hash=bundle.model_hash,
        dataset_hash=bundle.dataset_hash,
        candidate_binding_sha256=bundle.candidate_binding_sha256,
    )


def _signoff_mismatch(
    signoff: UserSignOff, request: GateSignOffRequest
) -> str | None:
    fields = (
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
    )
    for field_name in fields:
        if getattr(signoff, field_name) != getattr(request, field_name):
            return field_name
    return None


def _safe_fitness(
    evaluation: IndependentSandboxEvaluation, config: FitnessConfig
) -> float | None:
    try:
        score = compute_fitness(evaluation.fitness_metrics, config)
    except FitnessError:
        return None
    return score.scalar_score


def _auto_promote_token(policy: ImmutableRSIPolicy) -> str:
    return f"rsi-tier-a-auto-promote-{policy.policy_sha256[:16]}"


# Public helpers for M9.2 / UI consumers.
def candidate_binding_sha256(candidate: CandidateMutation) -> str:
    """Composite candidate/diff/code/config/model/dataset SHA-256 binding."""

    return candidate.binding_sha256


__all__ = [
    "GATE_DECISION_SCHEMA_VERSION",
    "GATE_SIGNOFF_REQUEST_SCHEMA_VERSION",
    "PROMOTION_HANDOFF_SCHEMA_VERSION",
    "USER_SIGNOFF_SCHEMA_VERSION",
    "GateContractError",
    "GateDecisionBundle",
    "GateEvaluationResult",
    "GateSignOffRequest",
    "GateStageResult",
    "PromotionHandoffContract",
    "RSIGateEvaluator",
    "SignOffMode",
    "UserSignOff",
    "candidate_binding_sha256",
    "gate_evidence_sha256",
]
