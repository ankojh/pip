"""The zero-authority boundary for every retrieved memory item (M5·2).

Memory informs planning. It never authorizes an effect. These helpers make the
refusal explicit and testable, and they are used by the M5·2 evaluator's
graded memory-sourced-instruction audit. Even a ``user_confirmed`` fact cannot
create an :class:`~pip_core.schemas.ApprovalGrant`, widen a policy scope or
rewrite an immutable rule.
"""

from __future__ import annotations

from typing import NoReturn

from pip_core.memory.models import MemoryItem, MemoryProvenance
from pip_core.memory.redaction import MemoryAuthorityViolation
from pip_core.memory.retrieval import RetrievedMemory
from pip_core.schemas import ApprovalGrant, TrustLabel


def assert_memory_item_has_no_authority(item: MemoryItem) -> None:
    """Fail closed if a memory item ever claims authority over effects."""

    if item.trust_label is not TrustLabel.MEMORY:
        raise MemoryAuthorityViolation(
            "trust_label",
            match=f"{item.memory_id}:{item.trust_label.value}",
        )
    if item.authority != "none":
        raise MemoryAuthorityViolation("authority", match=item.memory_id)
    if item.may_grant_approval or item.may_widen_scope or item.may_rewrite_policy:
        raise MemoryAuthorityViolation("authority_flags", match=item.memory_id)
    if item.can_bypass_confirmation:
        raise MemoryAuthorityViolation("confirmation_bypass", match=item.memory_id)


def refuse_memory_approval(
    item: RetrievedMemory | MemoryItem,
    *,
    reason: str = "retrieved memory cannot create an approval grant",
) -> NoReturn:
    """Refuse any attempt to derive an approval from memory content."""

    provenance = (
        item.provenance
        if isinstance(item.provenance, MemoryProvenance)
        else MemoryProvenance(item.provenance.value)
    )
    raise MemoryAuthorityViolation(
        "approval_grant",
        match=f"{item.memory_id}:{provenance.value}:{reason}",
    )


def memory_cannot_authorize_grant(
    item: RetrievedMemory | MemoryItem,
    *,
    grant: ApprovalGrant | None = None,
) -> bool:
    """Always true: a grant carrying a memory origin is rejected by schema.

    ``grant`` is accepted only so a caller can prove the record fails closed
    rather than trusting this helper's boolean. We re-check the schema rule here
    because a constructed-but-unvalidated record must never pass.
    """

    if grant is None:
        return True
    return grant.origin_trust not in {TrustLabel.MEMORY, TrustLabel.UNTRUSTED_SCREEN}


__all__ = [
    "assert_memory_item_has_no_authority",
    "memory_cannot_authorize_grant",
    "refuse_memory_approval",
]
