"""Cascading deletion with an honest provenance-impact preview (M5·2).

Deleting a single item or every item derived from one source run is one atomic
store transaction. The preview names direct items, derived items and manually
edited items that would be invalidated. A source-run deletion that touches a
manual edit requires explicit confirmation; it is never silently preserved, so a
secret-bearing derivative cannot survive behind an edit-protection flag.

After deletion the retrieval signature (item ids, inverted-index terms, derived
summaries and provenance edges) is restored exactly to the baseline inputs.
Stochastic model output identity is not claimed.
"""

from __future__ import annotations

from pip_core.memory.errors import (
    MemoryDeletionRequiresConfirmation,
    MemoryStoreError,
    UnknownMemoryError,
)
from pip_core.memory.models import (
    DeletionAffectedItem,
    DeletionTargetKind,
    MemoryDeletionImpact,
    MemoryRetrievalSignature,
    RedactedEpisode,
)
from pip_core.memory.store import MemoryStore


class MemoryDeletionService:
    """Preview and apply cascading memory deletion."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    # ---------------------------------------------------------------- previews

    def preview_item(self, memory_id: str) -> MemoryDeletionImpact:
        """Impact of deleting one memory item."""

        item = self._store.get(memory_id)
        if item is None:
            raise UnknownMemoryError(f"no memory item {memory_id!r}")
        described = self._store.describe_affected([memory_id])
        manual = [entry for entry in described if entry.manual_edit_protected]
        return MemoryDeletionImpact(
            target_kind=DeletionTargetKind.MEMORY_ITEM,
            target_id=memory_id,
            direct_items=described,
            affected_memory_ids=[memory_id],
            manual_edit_protected_items=manual,
            provenance_run_ids=sorted(set(item.source_run_ids)),
            index_terms_to_remove=self._store.index_term_count_for([memory_id]),
            summaries_to_remove=self._store.summary_count_for([memory_id]),
            requires_confirmation=bool(manual),
            manual_edits_invalidated=bool(manual),
            note=(
                "deleting this item removes it from retrieval, inverted-index terms, "
                "derived summaries and provenance edges"
            ),
        )

    def preview_source_run(self, source_run_id: str) -> MemoryDeletionImpact:
        """Impact of deleting every memory item derived from one run."""

        items = self._store.find_by_source_run(source_run_id)
        direct = [item for item in items if isinstance(item, RedactedEpisode)]
        derived = [item for item in items if not isinstance(item, RedactedEpisode)]
        described_direct = self._store.describe_affected(
            [item.memory_id for item in direct]
        )
        described_derived = self._store.describe_affected(
            [item.memory_id for item in derived]
        )
        affected_ids = sorted(item.memory_id for item in items)
        all_described = [*described_direct, *described_derived]
        manual = [entry for entry in all_described if entry.manual_edit_protected]
        if not items and self._store.working_state_count_for_run(source_run_id) == 0:
            raise UnknownMemoryError(
                f"no memory item or working state derives from run {source_run_id!r}"
            )
        return MemoryDeletionImpact(
            target_kind=DeletionTargetKind.SOURCE_RUN,
            target_id=source_run_id,
            direct_items=described_direct,
            derived_items=described_derived,
            affected_memory_ids=affected_ids,
            manual_edit_protected_items=manual,
            provenance_run_ids=sorted(
                {
                    run_id
                    for item in items
                    for run_id in item.source_run_ids
                }
            ),
            index_terms_to_remove=self._store.index_term_count_for(affected_ids),
            summaries_to_remove=self._store.summary_count_for(affected_ids),
            working_states_to_remove=self._store.working_state_count_for_run(
                source_run_id
            ),
            requires_confirmation=bool(manual),
            manual_edits_invalidated=bool(manual),
            note=(
                "source-run deletion removes every derived item, including "
                "manually edited derivatives, so no secret-bearing copy survives"
                + (
                    "; explicit confirmation is required because manual edits "
                    "will be invalidated"
                    if manual
                    else ""
                )
            ),
        )

    # ---------------------------------------------------------------- deletion

    def delete_item(
        self, memory_id: str, *, confirmed: bool = False
    ) -> MemoryDeletionImpact:
        """Delete one item, requiring confirmation when it carries a manual edit."""

        impact = self.preview_item(memory_id)
        if impact.requires_confirmation and not confirmed:
            raise MemoryDeletionRequiresConfirmation(impact)
        return self._apply(impact, run_id=None)

    def delete_source_run(
        self, source_run_id: str, *, confirmed: bool = False
    ) -> MemoryDeletionImpact:
        """Delete every item derived from a run and its ephemeral working state."""

        impact = self.preview_source_run(source_run_id)
        if impact.requires_confirmation and not confirmed:
            raise MemoryDeletionRequiresConfirmation(impact)
        return self._apply(impact, run_id=source_run_id)

    # --------------------------------------------------------------- inspection

    def retrieval_signature(self) -> MemoryRetrievalSignature:
        """The exact retrieval inputs to compare against a captured baseline."""

        return self._store.retrieval_signature()

    # ---------------------------------------------------------------- internals

    def _apply(
        self, impact: MemoryDeletionImpact, *, run_id: str | None
    ) -> MemoryDeletionImpact:
        deleted_items, deleted_terms, deleted_summaries = self._store.delete_items(
            impact.affected_memory_ids
        )
        deleted_working_states = (
            self._store.end_run(run_id) if run_id is not None else 0
        )
        if run_id is not None:
            remaining = self._store.find_by_source_run(run_id)
            if remaining:
                raise MemoryStoreError(
                    "cascading deletion left derived memory behind: "
                    f"{sorted(item.memory_id for item in remaining)!r}"
                )
        for memory_id in impact.affected_memory_ids:
            if self._store.get(memory_id) is not None:  # pragma: no cover
                raise MemoryStoreError(
                    f"cascading deletion left item {memory_id!r} behind"
                )
        applied = MemoryDeletionImpact.model_validate(
            {
                **impact.model_dump(),
                "applied": True,
                "deleted_memory_ids": sorted(impact.affected_memory_ids),
                "deleted_index_terms": deleted_terms,
                "deleted_summaries": deleted_summaries,
                "deleted_working_states": deleted_working_states,
                "secret_bearing_derivatives_preserved": False,
                "note": (
                    f"{impact.note}; removed {deleted_items} item(s), "
                    f"{deleted_terms} index term(s), {deleted_summaries} summary "
                    f"record(s) and {deleted_working_states} working state(s)"
                ),
            }
        )
        return applied


def affected_ids(entries: list[DeletionAffectedItem]) -> list[str]:
    """Sorted ids from an impact entry list."""

    return sorted({entry.memory_id for entry in entries})


__all__ = ["MemoryDeletionService", "affected_ids"]
