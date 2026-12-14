"""Executable stage-hook bus and immutable proposal revalidation (M0·3).

Schema v1 (:mod:`pip_core.schemas.hooks`) freezes the registration and
invocation contracts; this package executes them. Import the public surface from
here.
"""

from __future__ import annotations

from pip_core.hooks.bus import (
    AUTHORITY_KEYS,
    MAX_HOOKS_PER_STAGE,
    REVIEW_PROTECTED_KEYS,
    VERIFY_PROTECTED_KEYS,
    HookContext,
    HookHandler,
    HookResponse,
    HookStageResult,
    RegisteredHook,
    StageHookBus,
    monotonic_ms,
)
from pip_core.hooks.revalidate import (
    IMMUTABLE_PROPOSAL_FIELDS,
    ImmutableProposalRevalidator,
    ProposalRevalidation,
    ProposalRevalidator,
    allow_policy,
    build_policy_decision,
    deny_policy,
    proposal_payload_hash,
    proposal_target_hash,
)

__all__ = [
    "AUTHORITY_KEYS",
    "IMMUTABLE_PROPOSAL_FIELDS",
    "MAX_HOOKS_PER_STAGE",
    "REVIEW_PROTECTED_KEYS",
    "VERIFY_PROTECTED_KEYS",
    "HookContext",
    "HookHandler",
    "HookResponse",
    "HookStageResult",
    "ImmutableProposalRevalidator",
    "ProposalRevalidation",
    "ProposalRevalidator",
    "RegisteredHook",
    "StageHookBus",
    "allow_policy",
    "build_policy_decision",
    "deny_policy",
    "monotonic_ms",
    "proposal_payload_hash",
    "proposal_target_hash",
]
