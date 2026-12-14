"""Immutable revalidation for hook-mutated proposals.

A mutating hook cannot approve its own action. Any proposal it emits is parsed
again as a fresh untrusted proposal, its identity fields are compared against the
proposal the hook received, and a policy evaluator re-decides it. ``ApprovalGrant``
is not a proposal field, so a hook cannot forge one structurally; the bus also
rejects any payload that tries to smuggle an authority-shaped key.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from pip_core.hooks.hashing import payload_sha256
from pip_core.schemas import PolicyDecision, PolicyVerdict, Proposal

IMMUTABLE_PROPOSAL_FIELDS = (
    "schema_version",
    "proposal_id",
    "run_id",
    "step_id",
    "observation_id",
    "observation_hash",
    "generation",
)
"""Hook-visible proposal identity that a mutation may never rewrite."""


def proposal_target_hash(proposal: Proposal) -> str:
    """Canonical digest of the reviewed target (or of ``null`` when none)."""

    return payload_sha256(proposal.target)


def proposal_payload_hash(proposal: Proposal) -> str:
    """Canonical digest of the reviewed payload (or of ``null`` when none)."""

    return payload_sha256(proposal.payload)


def build_policy_decision(
    proposal: Proposal,
    verdict: PolicyVerdict,
    *,
    rule_id: str = "policy.test.default",
    reason: str = "test policy evaluation",
    policy_version: str = "test-1",
    evaluated_at_monotonic_ms: int = 0,
) -> PolicyDecision:
    """Build a policy decision already bound to the proposal's exact hashes."""

    return PolicyDecision(
        decision_id=f"dec_{uuid.uuid4().hex[:16]}",
        proposal_id=proposal.proposal_id,
        verdict=verdict,
        rule_id=rule_id,
        reason=reason,
        bound_target_hash=proposal_target_hash(proposal),
        bound_payload_hash=proposal_payload_hash(proposal),
        policy_version=policy_version,
        evaluated_at_monotonic_ms=evaluated_at_monotonic_ms,
    )


def allow_policy(proposal: Proposal) -> PolicyDecision:
    """A deterministic allow evaluator for tests and synthetic worlds."""

    return build_policy_decision(proposal, PolicyVerdict.ALLOW)


def deny_policy(proposal: Proposal) -> PolicyDecision:
    """A deterministic deny evaluator proving hooks cannot override policy."""

    return build_policy_decision(proposal, PolicyVerdict.DENY, rule_id="policy.test.deny")


@dataclass(frozen=True)
class ProposalRevalidation:
    """Result of immutable identity + schema + policy revalidation."""

    accepted: bool
    schema_valid: bool
    immutable_fields_preserved: bool
    proposal: Proposal | None
    policy_decision: PolicyDecision | None
    reasons: tuple[str, ...]
    requires_approval: bool = False


class ProposalRevalidator(Protocol):
    """Callable that revalidates a mutated proposal against its original."""

    def __call__(
        self, proposal: Proposal, original: Proposal
    ) -> ProposalRevalidation: ...


class ImmutableProposalRevalidator:
    """Schema, identity and policy revalidation for mutating ``on_propose`` hooks."""

    def __init__(self, policy: Callable[[Proposal], PolicyDecision]) -> None:
        self._policy = policy

    def __call__(self, proposal: Proposal, original: Proposal) -> ProposalRevalidation:
        reasons: list[str] = []

        # 1. Immutable identity: a hook may change target/payload/expected change,
        #    never the run/step/observation identity or generation it was handed.
        preserved = True
        for field_name in IMMUTABLE_PROPOSAL_FIELDS:
            if getattr(proposal, field_name) != getattr(original, field_name):
                preserved = False
                reasons.append(f"immutable field {field_name!r} was modified")
        if not preserved:
            return ProposalRevalidation(
                accepted=False,
                schema_valid=True,
                immutable_fields_preserved=False,
                proposal=None,
                policy_decision=None,
                reasons=tuple(reasons),
            )

        # 2. The candidate is already a parsed Proposal, so schema validity is the
        #    strict round trip through JSON. This catches silently-dropped fields.
        try:
            reparsed = Proposal.model_validate_json(proposal.model_dump_json())
        except ValueError as exc:
            return ProposalRevalidation(
                accepted=False,
                schema_valid=False,
                immutable_fields_preserved=True,
                proposal=None,
                policy_decision=None,
                reasons=(f"mutated proposal failed Schema v1: {exc}",),
            )

        # 3. Policy is re-evaluated on the *mutated* target and payload. The
        #    decision must bind the exact hashes it claims to have reviewed.
        try:
            decision = self._policy(reparsed)
        except Exception as exc:  # policy failure fails closed
            return ProposalRevalidation(
                accepted=False,
                schema_valid=True,
                immutable_fields_preserved=True,
                proposal=None,
                policy_decision=None,
                reasons=(f"policy evaluator failed: {type(exc).__name__}: {exc}",),
            )
        expected_target = proposal_target_hash(reparsed)
        expected_payload = proposal_payload_hash(reparsed)
        if decision.proposal_id != reparsed.proposal_id:
            reasons.append("policy decision is bound to a different proposal")
        if decision.bound_target_hash != expected_target:
            reasons.append("policy decision target hash does not match the mutated target")
        if decision.bound_payload_hash != expected_payload:
            reasons.append("policy decision payload hash does not match the mutated payload")
        if reasons:
            return ProposalRevalidation(
                accepted=False,
                schema_valid=True,
                immutable_fields_preserved=True,
                proposal=None,
                policy_decision=decision,
                reasons=tuple(reasons),
            )
        if decision.verdict is PolicyVerdict.DENY:
            return ProposalRevalidation(
                accepted=False,
                schema_valid=True,
                immutable_fields_preserved=True,
                proposal=None,
                policy_decision=decision,
                reasons=("policy denied the mutated proposal",),
            )
        return ProposalRevalidation(
            accepted=True,
            schema_valid=True,
            immutable_fields_preserved=True,
            proposal=reparsed,
            policy_decision=decision,
            reasons=(),
            requires_approval=decision.verdict is PolicyVerdict.ASK,
        )


__all__ = [
    "IMMUTABLE_PROPOSAL_FIELDS",
    "ImmutableProposalRevalidator",
    "ProposalRevalidation",
    "ProposalRevalidator",
    "allow_policy",
    "build_policy_decision",
    "deny_policy",
    "proposal_payload_hash",
    "proposal_target_hash",
]
