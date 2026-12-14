"""Typed error hierarchy for M9·2 RSI extensions (Tier B/C, search, promotion, watchdog)."""

from __future__ import annotations

from pip_workbenches.rsi import RsiError, TierBoundaryError


class RsiExtensionError(RsiError):
    """Base error for M9·2 RSI extension services."""

    code = "rsi_extension_error"


class TierBValidationError(TierBoundaryError):
    """A Tier B reasoning/routing/hook/verifier candidate violated its bounds."""

    code = "tier_b_validation_error"


class TierCValidationError(TierBoundaryError):
    """A Tier C weight/adapter/checkpoint candidate failed validation."""

    code = "tier_c_validation_error"


class PartialCheckpointError(TierCValidationError):
    """A staged, incomplete or missing checkpoint artifact failed closed."""

    code = "partial_checkpoint"


class ArtifactDigestMismatchError(TierCValidationError):
    """An artifact digest or pinned environment hash disagreed with the request."""

    code = "artifact_digest_mismatch"


class IncompatibleParentLineageError(TierBoundaryError):
    """A mutation request referenced an unverifiable or incompatible parent lineage."""

    code = "incompatible_parent_lineage"


class TierBudgetExceededError(RsiExtensionError):
    """A Tier B/C candidate/generation/time/compute cap was exhausted."""

    code = "tier_budget_exceeded"


class SearchStrategyError(RsiExtensionError):
    """Base error for Pareto archive and crossover search."""

    code = "search_strategy_error"


class TierABaselineRequiredError(SearchStrategyError):
    """Tier B/C search was attempted before a passing Tier A baseline existed."""

    code = "tier_a_baseline_required"


class CrossoverConflictError(SearchStrategyError):
    """Multi-parent crossover found incompatible or overlapping diffs."""

    code = "crossover_conflict"

    def __init__(
        self,
        message: str,
        *,
        conflicts: tuple[dict[str, object], ...] = (),
        **details: object,
    ) -> None:
        super().__init__(message, **details)
        self.conflicts = conflicts


class SearchBudgetExceededError(SearchStrategyError):
    """A bounded search loop exceeded its candidate/generation/time/compute cap."""

    code = "search_budget_exceeded"


class PromotionError(RsiExtensionError):
    """Base error for reviewed atomic promotion and rollback."""

    code = "promotion_error"


class PromotionGateError(PromotionError):
    """One of the five ordered M9 promotion gates rejected the candidate."""

    code = "promotion_gate_rejected"


class SignOffInvalidatedError(PromotionError):
    """The signed reviewed payload/artifact/evidence mutated after sign-off."""

    code = "signoff_invalidated"


class TierAutoPromoteForbiddenError(PromotionError):
    """Tier B/C auto-promotion (or unauthorized Tier A auto-promotion) was refused."""

    code = "tier_auto_promote_forbidden"


class PromotionRollbackError(PromotionError):
    """An ancestor rollback target was missing, not an ancestor or tampered."""

    code = "promotion_rollback_error"


class WatchdogError(RsiExtensionError):
    """Base error for the post-promotion watchdog."""

    code = "watchdog_error"


class WatchdogForwardPromotionForbiddenError(WatchdogError):
    """A watchdog was asked to promote forward or revert to a non-ancestor."""

    code = "watchdog_forward_promotion_forbidden"


class WatchdogRollbackTargetError(WatchdogError):
    """The watchdog lacks a verified ancestor rollback target."""

    code = "watchdog_rollback_target_error"


class WatchdogConflictError(WatchdogError):
    """A newer external pointer update raced the watchdog; human review required."""

    code = "watchdog_pointer_conflict"


__all__ = [
    "ArtifactDigestMismatchError",
    "CrossoverConflictError",
    "IncompatibleParentLineageError",
    "PartialCheckpointError",
    "PromotionError",
    "PromotionGateError",
    "PromotionRollbackError",
    "RsiExtensionError",
    "SearchBudgetExceededError",
    "SearchStrategyError",
    "SignOffInvalidatedError",
    "TierABaselineRequiredError",
    "TierAutoPromoteForbiddenError",
    "TierBValidationError",
    "TierBudgetExceededError",
    "TierCValidationError",
    "WatchdogConflictError",
    "WatchdogError",
    "WatchdogForwardPromotionForbiddenError",
    "WatchdogRollbackTargetError",
]
