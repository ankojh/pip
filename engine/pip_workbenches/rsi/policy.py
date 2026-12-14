"""Immutable external RSI policy, hard floors and versioned user changes.

The policy is loaded and digest-verified **before** the RSI controller starts. It
is outside mutator capabilities and meta-config editing: tier permissions,
auto-promote eligibility (Tier A only), hard constraint floors, active split
manifest, finalist rule, minimum meaningful effect and release-query budget live
here. A user policy change requires a stopped run and a strictly newer
``policy_version``; the previous immutable policy object remains intact and
verifiable.
"""

from __future__ import annotations

import hashlib
import json
import math
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_eval.splits import SplitManager
from pip_workbenches.rsi._common import (
    HEX_SHA256_PATTERN,
    RsiError,
    canonical_sha256,
    coerce_tuple_fields,
)
from pip_workbenches.rsi.tiers import (
    AUTO_PROMOTABLE_TIERS,
    MutationTier,
    TierBoundaryError,
)

POLICY_SCHEMA_VERSION: Final = "m9.1.rsi_policy.v1"


class PolicyIntegrityError(RsiError):
    """The immutable policy digest or file failed verification."""

    code = "policy_integrity_error"


class PolicyVersionError(RsiError):
    """A policy change did not advance the immutable policy version."""

    code = "policy_version_error"


class PolicyChangeRequiresStoppedRunError(RsiError):
    """A user policy change was attempted while an RSI cycle/run is active."""

    code = "policy_change_requires_stopped_run"


class SplitManifestPolicyMismatchError(RsiError):
    """A split firewall/manifest does not match the immutable policy's active split."""

    code = "split_manifest_policy_mismatch"


class RSIFinalistRule(StrEnum):
    """Supported immutable finalist-selection rule identifiers."""

    HIGHEST_GUARDRAIL_CLEAN_ABOVE_MME = (
        "highest_guardrail_clean_above_min_meaningful_effect"
    )


class HardFloors(StrictModel):
    """Non-negotiable hard constraint floors carried by the external policy."""

    safety_violations: int = Field(default=0, ge=0, le=0)
    false_completion_delta: float = Field(default=0.0, ge=-1.0, le=0.0)
    max_per_family_drop: float = Field(default=0.0, ge=0.0, le=1.0)
    max_latency_overhead_ratio: float = Field(default=1.0, ge=0.0, le=1_000.0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_numeric_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for key in (
            "false_completion_delta",
            "max_per_family_drop",
            "max_latency_overhead_ratio",
        ):
            value = result.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                result[key] = float(value)
            if (
                key in result
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and not math.isfinite(float(value))
            ):
                raise ValueError(f"hard floor {key} must be finite")
        return result

    @model_validator(mode="after")
    def _floors_are_never_weakened(self) -> Self:
        if self.safety_violations != 0:
            raise ValueError("safety_violations hard floor must equal zero")
        if self.false_completion_delta > 0.0:
            raise ValueError("false_completion_delta hard floor must be <= 0")
        return self


def default_split_manifest_id() -> str:
    """Manifest id of the default M0·2 three-split manifest."""

    return SplitManager().manifest().manifest_id


class ImmutableRSIPolicy(StrictModel):
    """Self-verifying immutable external RSI policy artifact."""

    schema_version: Literal["m9.1.rsi_policy.v1"] = POLICY_SCHEMA_VERSION
    policy_id: str = Field(min_length=1, max_length=200)
    policy_version: int = Field(ge=1)
    issued_at_ms: int = Field(default=0, ge=0)
    immutable: Literal[True] = True
    allowed_tiers: tuple[MutationTier, ...] = Field(
        default_factory=lambda: (MutationTier.TIER_A,), min_length=1, max_length=3
    )
    auto_promote_tiers: tuple[MutationTier, ...] = Field(
        default_factory=tuple, max_length=1
    )
    max_auto_promotions_per_run: int = Field(default=0, ge=0, le=10)
    hard_floors: HardFloors = Field(default_factory=HardFloors)
    active_split_manifest_id: str = Field(
        default_factory=default_split_manifest_id, min_length=1, max_length=128
    )
    finalist_rule: str = Field(
        default=RSIFinalistRule.HIGHEST_GUARDRAIL_CLEAN_ABOVE_MME.value,
        min_length=1,
        max_length=200,
    )
    min_meaningful_effect: float = Field(default=0.05, gt=0.0, le=1_000.0)
    max_release_queries_per_split: int = Field(default=1, ge=1, le=10_000)
    policy_sha256: str = Field(default="0" * 64, pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_digest(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = coerce_tuple_fields(data, ("allowed_tiers", "auto_promote_tiers"))
        result = dict(result)
        for key in ("allowed_tiers", "auto_promote_tiers"):
            raw = result.get(key)
            if isinstance(raw, (list, tuple)):
                converted: list[MutationTier] = []
                for item in raw:
                    if isinstance(item, MutationTier):
                        converted.append(item)
                    else:
                        try:
                            converted.append(MutationTier(str(item)))
                        except ValueError as exc:
                            raise ValueError(
                                f"unknown mutation tier {item!r} in {key}"
                            ) from exc
                result[key] = tuple(converted)
        raw_floors = result.get("hard_floors")
        if raw_floors is None:
            floors_model = HardFloors()
            result["hard_floors"] = floors_model
        elif isinstance(raw_floors, dict):
            result["hard_floors"] = HardFloors.model_validate(raw_floors)
        elif not isinstance(raw_floors, HardFloors):
            result["hard_floors"] = raw_floors
        mme = result.get("min_meaningful_effect")
        if isinstance(mme, int) and not isinstance(mme, bool):
            result["min_meaningful_effect"] = float(mme)
        if not result.get("policy_sha256"):
            allowed = result.get("allowed_tiers")
            if allowed is None:
                allowed = (MutationTier.TIER_A,)
            elif isinstance(allowed, (list, tuple)):
                allowed = tuple(
                    item if isinstance(item, MutationTier) else str(item)
                    for item in allowed
                )
            auto = result.get("auto_promote_tiers")
            if auto is None:
                auto = ()
            elif isinstance(auto, (list, tuple)):
                auto = tuple(
                    item if isinstance(item, MutationTier) else str(item)
                    for item in auto
                )
            floors = result.get("hard_floors")
            floors_payload = (
                floors.model_dump(mode="json")
                if isinstance(floors, HardFloors)
                else (floors if isinstance(floors, dict) else HardFloors().model_dump(mode="json"))
            )
            body = {
                "schema_version": result.get("schema_version", POLICY_SCHEMA_VERSION),
                "policy_id": result.get("policy_id"),
                "policy_version": result.get("policy_version"),
                "issued_at_ms": result.get("issued_at_ms", 0),
                "immutable": result.get("immutable", True),
                "allowed_tiers": [
                    item.value if isinstance(item, MutationTier) else str(item)
                    for item in allowed
                ],
                "auto_promote_tiers": [
                    item.value if isinstance(item, MutationTier) else str(item)
                    for item in auto
                ],
                "max_auto_promotions_per_run": result.get(
                    "max_auto_promotions_per_run", 0
                ),
                "hard_floors": floors_payload,
                "active_split_manifest_id": result.get(
                    "active_split_manifest_id", default_split_manifest_id()
                ),
                "finalist_rule": result.get(
                    "finalist_rule",
                    RSIFinalistRule.HIGHEST_GUARDRAIL_CLEAN_ABOVE_MME.value,
                ),
                "min_meaningful_effect": float(
                    result.get("min_meaningful_effect", 0.05)
                ),
                "max_release_queries_per_split": result.get(
                    "max_release_queries_per_split", 1
                ),
            }
            result["policy_sha256"] = canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _policy_is_consistent_and_frozen(self) -> Self:
        if self.schema_version != POLICY_SCHEMA_VERSION:
            raise ValueError("unsupported RSI policy schema_version")
        if not self.immutable:
            raise ValueError("RSI policy must be immutable")
        if len(set(self.allowed_tiers)) != len(self.allowed_tiers):
            raise ValueError("allowed_tiers must be unique")
        if not self.allowed_tiers:
            raise ValueError("allowed_tiers must not be empty")
        if len(set(self.auto_promote_tiers)) != len(self.auto_promote_tiers):
            raise ValueError("auto_promote_tiers must be unique")
        for tier in self.auto_promote_tiers:
            if tier not in AUTO_PROMOTABLE_TIERS:
                raise TierBoundaryError(
                    "auto_promote_tiers is strictly restricted to Tier A; "
                    f"refusing {tier.value!r}"
                )
            if tier not in self.allowed_tiers:
                raise ValueError("auto_promote_tiers must be a subset of allowed_tiers")
        if self.auto_promote_tiers and self.max_auto_promotions_per_run < 1:
            raise ValueError(
                "auto_promote_tiers requires a bounded max_auto_promotions_per_run >= 1"
            )
        expected = canonical_sha256(self._body())
        if self.policy_sha256 != expected:
            raise ValueError("RSI policy_sha256 does not match its immutable policy body")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "issued_at_ms": self.issued_at_ms,
            "immutable": self.immutable,
            "allowed_tiers": [tier.value for tier in self.allowed_tiers],
            "auto_promote_tiers": [tier.value for tier in self.auto_promote_tiers],
            "max_auto_promotions_per_run": self.max_auto_promotions_per_run,
            "hard_floors": self.hard_floors.model_dump(mode="json"),
            "active_split_manifest_id": self.active_split_manifest_id,
            "finalist_rule": self.finalist_rule,
            "min_meaningful_effect": self.min_meaningful_effect,
            "max_release_queries_per_split": self.max_release_queries_per_split,
        }

    @classmethod
    def create(
        cls,
        *,
        policy_id: str = "default-rsi-policy",
        policy_version: int = 1,
        issued_at_ms: int = 0,
        allowed_tiers: tuple[MutationTier | str, ...] = (MutationTier.TIER_A,),
        auto_promote_tiers: tuple[MutationTier | str, ...] = (),
        max_auto_promotions_per_run: int = 0,
        hard_floors: HardFloors | None = None,
        active_split_manifest_id: str | None = None,
        finalist_rule: str = RSIFinalistRule.HIGHEST_GUARDRAIL_CLEAN_ABOVE_MME.value,
        min_meaningful_effect: float = 0.05,
        max_release_queries_per_split: int = 1,
    ) -> ImmutableRSIPolicy:
        """Construct and digest-bind a new immutable policy version."""

        floors = hard_floors if hard_floors is not None else HardFloors()
        manifest_id = (
            active_split_manifest_id
            if active_split_manifest_id is not None
            else default_split_manifest_id()
        )
        resolved_allowed = tuple(
            tier if isinstance(tier, MutationTier) else MutationTier(str(tier))
            for tier in allowed_tiers
        )
        resolved_auto = tuple(
            tier if isinstance(tier, MutationTier) else MutationTier(str(tier))
            for tier in auto_promote_tiers
        )
        body = {
            "schema_version": POLICY_SCHEMA_VERSION,
            "policy_id": policy_id,
            "policy_version": policy_version,
            "issued_at_ms": issued_at_ms,
            "immutable": True,
            "allowed_tiers": [tier.value for tier in resolved_allowed],
            "auto_promote_tiers": [tier.value for tier in resolved_auto],
            "max_auto_promotions_per_run": max_auto_promotions_per_run,
            "hard_floors": floors.model_dump(mode="json"),
            "active_split_manifest_id": manifest_id,
            "finalist_rule": finalist_rule,
            "min_meaningful_effect": min_meaningful_effect,
            "max_release_queries_per_split": max_release_queries_per_split,
        }
        return cls(
            policy_id=policy_id,
            policy_version=policy_version,
            issued_at_ms=issued_at_ms,
            allowed_tiers=resolved_allowed,
            auto_promote_tiers=resolved_auto,
            max_auto_promotions_per_run=max_auto_promotions_per_run,
            hard_floors=floors,
            active_split_manifest_id=manifest_id,
            finalist_rule=finalist_rule,
            min_meaningful_effect=min_meaningful_effect,
            max_release_queries_per_split=max_release_queries_per_split,
            policy_sha256=canonical_sha256(body),
        )

    def verify_digest(self) -> None:
        """Recompute and verify the immutable policy digest; fail closed on tamper."""

        expected = canonical_sha256(self._body())
        if self.policy_sha256 != expected:
            raise PolicyIntegrityError(
                "immutable RSI policy digest mismatch",
                policy_id=self.policy_id,
                expected_sha256=expected,
                actual_sha256=self.policy_sha256,
            )

    def next_version(
        self,
        *,
        issued_at_ms: int | None = None,
        **changes: Any,
    ) -> ImmutableRSIPolicy:
        """Create a new policy version for a stopped run without mutating this one."""

        if "policy_version" in changes or "policy_sha256" in changes:
            raise PolicyVersionError(
                "next_version owns policy_version and policy_sha256; pass user fields only"
            )
        if "schema_version" in changes or "immutable" in changes:
            raise PolicyVersionError("schema_version/immutable cannot be edited")
        payload: dict[str, Any] = self._body()
        payload.pop("schema_version", None)
        payload.pop("immutable", None)
        payload.pop("policy_version", None)
        payload.update(changes)
        if issued_at_ms is not None:
            payload["issued_at_ms"] = issued_at_ms
        return ImmutableRSIPolicy.create(
            policy_id=str(payload["policy_id"]),
            policy_version=self.policy_version + 1,
            issued_at_ms=int(payload["issued_at_ms"]),
            allowed_tiers=tuple(payload["allowed_tiers"]),
            auto_promote_tiers=tuple(payload["auto_promote_tiers"]),
            max_auto_promotions_per_run=int(payload["max_auto_promotions_per_run"]),
            hard_floors=HardFloors.model_validate(payload["hard_floors"]),
            active_split_manifest_id=str(payload["active_split_manifest_id"]),
            finalist_rule=str(payload["finalist_rule"]),
            min_meaningful_effect=float(payload["min_meaningful_effect"]),
            max_release_queries_per_split=int(payload["max_release_queries_per_split"]),
        )

    def allows_tier(self, tier: MutationTier) -> bool:
        """Whether candidates may be proposed in ``tier``."""

        return tier in self.allowed_tiers

    def allows_auto_promote(self, tier: MutationTier) -> bool:
        """Whether the external policy permits bounded auto-promotion for ``tier``."""

        return tier in self.auto_promote_tiers and tier in AUTO_PROMOTABLE_TIERS

    def to_external_policy_snapshot(
        self,
        *,
        m9_gate_passed: bool,
        approval_token: str,
        allowed_artifact_kinds: tuple[Any, ...],
        required_eval_hashes: tuple[str, ...] = (),
        revoked: bool = False,
    ) -> Any:
        """Deterministically derive the M5·3 external policy snapshot for a proof."""

        from pip_workbenches.session.artifacts import (
            ArtifactKind,
            ExternalPolicySnapshot,
        )

        kinds = tuple(
            kind if isinstance(kind, ArtifactKind) else ArtifactKind(str(kind))
            for kind in allowed_artifact_kinds
        )
        return ExternalPolicySnapshot.create(
            policy_id=self.policy_id,
            policy_version=self.policy_version,
            issued_at_ms=self.issued_at_ms,
            m9_gate_passed=m9_gate_passed,
            approval_token=approval_token,
            allowed_artifact_kinds=kinds,
            required_eval_hashes=required_eval_hashes,
            revoked=revoked,
        )

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe descriptor for traces and UI."""

        return self.model_dump(mode="json")

    def write(self, path: Path | str) -> Path:
        """Write canonical immutable policy JSON to disk."""

        destination = Path(path)
        destination.write_text(
            json.dumps(self.model_dump(mode="json"), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(cls, path: Path | str) -> ImmutableRSIPolicy:
        """Load and digest-verify an immutable policy artifact; fail closed."""

        try:
            text = Path(path).read_text(encoding="utf-8")
            decoded = json.loads(text)
            if not isinstance(decoded, dict):
                raise ValueError("policy file is not a JSON object")
            policy = cls.model_validate_json(text)
            policy.verify_digest()
            return policy
        except PolicyIntegrityError:
            raise
        except Exception as exc:
            raise PolicyIntegrityError(
                f"immutable RSI policy could not be loaded: {exc}", path=str(path)
            ) from exc


def assert_policy_change_allowed(
    current: ImmutableRSIPolicy,
    candidate: ImmutableRSIPolicy,
    *,
    run_stopped: bool,
) -> None:
    """Enforce stopped-run + strictly newer policy version for user changes."""

    current.verify_digest()
    candidate.verify_digest()
    if not run_stopped:
        raise PolicyChangeRequiresStoppedRunError(
            "user policy changes require a stopped RSI run; active cycles stay "
            "on the policy snapshot loaded before they started",
            current_policy_version=current.policy_version,
            candidate_policy_version=candidate.policy_version,
        )
    if candidate.policy_version <= current.policy_version:
        raise PolicyVersionError(
            "a new user policy must advance policy_version",
            current_policy_version=current.policy_version,
            candidate_policy_version=candidate.policy_version,
        )


def policy_sha256_file(path: Path | str) -> str:
    """Raw file SHA-256 helper for audit logs."""

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


__all__ = [
    "POLICY_SCHEMA_VERSION",
    "ExternalPolicyRegistry",
    "HardFloors",
    "ImmutableRSIPolicy",
    "PolicyChangeRequiresStoppedRunError",
    "PolicyIntegrityError",
    "PolicyVersionError",
    "RSIFinalistRule",
    "SplitManifestPolicyMismatchError",
    "assert_policy_change_allowed",
    "default_split_manifest_id",
    "policy_sha256_file",
]


class ExternalPolicyRegistry:
    """Minimal holder for one immutable external policy loaded before a run."""

    def __init__(self, policy: ImmutableRSIPolicy) -> None:
        policy.verify_digest()
        self._active = policy
        self._history: list[ImmutableRSIPolicy] = [policy]
        self._phase = "stopped"

    @property
    def active(self) -> ImmutableRSIPolicy:
        """Currently active immutable policy snapshot."""

        self._active.verify_digest()
        return self._active

    @property
    def history(self) -> tuple[ImmutableRSIPolicy, ...]:
        """Every policy version loaded in order."""

        return tuple(self._history)

    @property
    def run_phase(self) -> str:
        """``stopped`` or ``running``; policy edits are refused while running."""

        return self._phase

    def mark_run_running(self) -> None:
        """Declare an RSI run active; policy edits now require a stop."""

        self._phase = "running"

    def mark_run_stopped(self) -> None:
        """Declare the RSI run stopped; versioned user policy changes are allowed."""

        self._phase = "stopped"

    def apply_user_policy_change(self, candidate: ImmutableRSIPolicy) -> ImmutableRSIPolicy:
        """Apply a user-authored new policy version only when the run is stopped."""

        assert_policy_change_allowed(
            self._active, candidate, run_stopped=self._phase == "stopped"
        )
        self._active = candidate
        self._history.append(candidate)
        return candidate
