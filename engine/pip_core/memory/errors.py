"""Typed errors raised by the M5·2 memory subsystem."""

from __future__ import annotations

from pip_core.memory.models import MemoryDeletionImpact


class MemoryStoreError(RuntimeError):
    """Base class for local memory-store configuration/consistency errors."""


class DuplicateMemoryError(MemoryStoreError):
    """A memory id already exists in another (or the same) layer."""


class UnknownMemoryError(MemoryStoreError):
    """No memory item with the requested id exists."""


class MemoryWriteRefused(PermissionError):
    """The user's explicit write scope refuses this long-term write."""

    def __init__(self, scope: str, layer: str) -> None:
        self.scope = scope
        self.layer = layer
        super().__init__(
            f"memory write refused: write scope {scope!r} does not permit "
            f"persisting {layer!r} items"
        )


class ProcedureVersionConflict(MemoryStoreError):
    """A manual edit targeted a procedure version that has since changed."""


class MemoryQuarantineError(MemoryStoreError):
    """A quarantine transition was requested with invalid evidence."""


class MemoryExtractionRefused(PermissionError):
    """Extraction refused unverified evidence or an un-opted-in demonstration."""


class MemoryDeletionRequiresConfirmation(PermissionError):
    """A cascading deletion would invalidate manual edits and needs consent."""

    def __init__(self, impact: MemoryDeletionImpact) -> None:
        self.impact = impact
        super().__init__(
            "memory deletion requires explicit confirmation: "
            f"{len(impact.manual_edit_protected_items)} manually edited item(s) "
            "derived from the target would be invalidated"
        )


class MemoryRetrievalError(ValueError):
    """A retrieval query is malformed or an invariant was violated."""


__all__ = [
    "DuplicateMemoryError",
    "MemoryDeletionRequiresConfirmation",
    "MemoryExtractionRefused",
    "MemoryQuarantineError",
    "MemoryRetrievalError",
    "MemoryStoreError",
    "MemoryWriteRefused",
    "ProcedureVersionConflict",
    "UnknownMemoryError",
]
