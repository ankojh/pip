"""Cascading deletion and honest provenance-impact tests (M5·2)."""

from __future__ import annotations

from pathlib import Path

import pytest
from memory_support import (
    live_view,
    make_episode,
    make_evidence,
    make_fact,
    make_procedure,
    make_query,
    passing_validation,
)

from pip_core.memory import (
    MemoryDeletionRequiresConfirmation,
    MemoryDeletionService,
    MemoryExtractor,
    MemoryRetrievalEngine,
    MemoryStore,
    MemoryWriteScope,
    ParameterizedProcedure,
    UnknownMemoryError,
    WorkingState,
)


def _store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path / "memory.sqlite", clock=lambda: 10)


def test_item_deletion_restores_the_exact_baseline_retrieval_inputs(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    service = MemoryDeletionService(store)
    engine = MemoryRetrievalEngine(store)
    baseline = service.retrieval_signature()
    baseline_trace = engine.retrieve(
        make_query(query_id="baseline"), live_observation=live_view()
    )
    fact = store.write_fact(
        make_fact(memory_id="fact-delete", text="A preference to remove."),
        write_scope=MemoryWriteScope.FACTS_ONLY,
    )
    episode = store.write_episode(
        make_episode(memory_id="ep-delete"), write_scope=MemoryWriteScope.VERIFIED_RUNS
    )
    procedure = store.write_procedure(
        make_procedure(memory_id="proc-delete"),
        write_scope=MemoryWriteScope.VERIFIED_RUNS,
    )
    assert service.retrieval_signature() != baseline
    for item in (fact, episode, procedure):
        impact = service.preview_item(item.memory_id)
        assert impact.applied is False
        assert impact.requires_confirmation is False
        assert impact.affected_memory_ids == [item.memory_id]
    deleted = service.delete_item(fact.memory_id)
    assert deleted.applied is True
    assert deleted.deleted_memory_ids == [fact.memory_id]
    assert deleted.deleted_index_terms > 0
    assert store.get(fact.memory_id) is None

    # Remove the remaining two items to prove the whole input signature returns.
    service.delete_item(episode.memory_id)
    service.delete_item(procedure.memory_id)
    assert service.retrieval_signature() == baseline
    restored_trace = engine.retrieve(
        make_query(query_id="baseline"), live_observation=live_view()
    )
    assert restored_trace.trace == baseline_trace.trace
    assert restored_trace.trace.model_dump() == baseline_trace.trace.model_dump()
    store.close()


def test_manual_edit_item_deletion_requires_confirmation_and_then_removes_it(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    service = MemoryDeletionService(store)
    procedure = store.write_procedure(
        make_procedure(memory_id="proc-edit-delete"),
        write_scope=MemoryWriteScope.VERIFIED_RUNS,
    )
    edited = store.edit_procedure(
        procedure.memory_id,
        name=procedure.name,
        description="User edited: open {file} from {folder}.",
        subgoals=procedure.subgoals,
        preconditions=procedure.preconditions,
        expected_transitions=procedure.expected_transitions,
        recovery_branches=procedure.recovery_branches,
        expected_version=1,
        now_ms=20,
    )
    with pytest.raises(MemoryDeletionRequiresConfirmation) as exc_info:
        service.delete_item(edited.memory_id)
    assert exc_info.value.impact.manual_edits_invalidated is True
    assert store.get(edited.memory_id) == edited
    applied = service.delete_item(edited.memory_id, confirmed=True)
    assert applied.applied is True
    assert applied.manual_edits_invalidated is True
    assert applied.deleted_memory_ids == [edited.memory_id]
    assert store.get(edited.memory_id) is None
    store.close()


def test_source_run_deletion_cascades_episode_derived_items_manual_edits_and_state(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    service = MemoryDeletionService(store)
    extractor = MemoryExtractor(
        store,
        write_scope=MemoryWriteScope.VERIFIED_RUNS,
        validator=lambda _procedure: passing_validation(),
    )
    report = extractor.extract_from_verified_run(
        make_evidence("run-source-a"), now_ms=100
    )
    procedure = store.get(report.procedure_id or "")
    assert isinstance(procedure, ParameterizedProcedure)
    edited = store.edit_procedure(
        procedure.memory_id,
        name=procedure.name,
        description="User edit: open {file} from {folder}.",
        subgoals=procedure.subgoals,
        preconditions=procedure.preconditions,
        expected_transitions=procedure.expected_transitions,
        recovery_branches=procedure.recovery_branches,
        expected_version=1,
        now_ms=110,
    )
    quarantined = store.quarantine_procedure(
        edited.memory_id,
        reason="operator note: password: hunter2 should not survive",
        now_ms=115,
    )
    assert quarantined.quarantine_state.value == "quarantined"
    review_notes = [row["note"] for row in store.review_records(edited.memory_id)]
    assert review_notes and "hunter2" not in review_notes[0]
    fact = store.write_fact(
        make_fact(
            memory_id="fact-derived-a",
            text="A fact learned during run A.",
            source_run_ids=("run-source-a",),
        ),
        write_scope=MemoryWriteScope.FACTS_ONLY,
    )
    state = WorkingState(
        memory_id="working-a",
        run_id="run-source-a",
        goal_summary="Run A in progress",
        created_at_ms=100,
        updated_at_ms=100,
    )
    store.write_working_state(state)

    # A second run must survive the cascade.
    other = store.write_fact(
        make_fact(memory_id="fact-run-b", text="A different run's fact."),
        write_scope=MemoryWriteScope.FACTS_ONLY,
    )

    before_preview = service.retrieval_signature()
    impact = service.preview_source_run("run-source-a")
    assert service.retrieval_signature() == before_preview
    assert impact.applied is False
    assert impact.requires_confirmation is True
    assert impact.manual_edits_invalidated is True
    assert [item.memory_id for item in impact.direct_items] == [
        report.episode_id
    ]
    derived_ids = {item.memory_id for item in impact.derived_items}
    assert derived_ids == {edited.memory_id, fact.memory_id}
    assert [item.memory_id for item in impact.manual_edit_protected_items] == [
        edited.memory_id
    ]
    assert set(impact.affected_memory_ids) == {
        report.episode_id,
        edited.memory_id,
        fact.memory_id,
    }
    assert impact.working_states_to_remove == 1
    assert impact.index_terms_to_remove > 0
    assert impact.summaries_to_remove == 3

    with pytest.raises(MemoryDeletionRequiresConfirmation) as exc_info:
        service.delete_source_run("run-source-a")
    assert exc_info.value.impact.affected_memory_ids == impact.affected_memory_ids
    assert store.get(edited.memory_id) == quarantined
    assert store.get(edited.memory_id) is not None
    assert store.get(fact.memory_id) is not None
    assert store.list_working_states("run-source-a")

    applied = service.delete_source_run("run-source-a", confirmed=True)
    assert applied.applied is True
    assert applied.secret_bearing_derivatives_preserved is False
    assert applied.deleted_memory_ids == impact.affected_memory_ids
    assert applied.deleted_working_states == 1
    assert store.find_by_source_run("run-source-a") == []
    assert store.get(edited.memory_id) is None
    assert store.get(fact.memory_id) is None
    assert store.get(report.episode_id or "") is None
    assert store.review_records(edited.memory_id) == []
    assert store.list_working_states("run-source-a") == []
    assert store.get(other.memory_id) is not None
    assert store.index_term_count_for(impact.affected_memory_ids) == 0
    assert store.summary_count_for(impact.affected_memory_ids) == 0
    store.close()


def test_source_run_without_memory_raises_unknown_target(tmp_path: Path) -> None:
    store = _store(tmp_path)
    service = MemoryDeletionService(store)
    with pytest.raises(UnknownMemoryError):
        service.preview_source_run("run-never-seen")
    with pytest.raises(UnknownMemoryError):
        service.preview_item("missing-memory")
    store.close()


def test_item_deletion_removes_exact_index_terms_and_summaries(tmp_path: Path) -> None:
    store = _store(tmp_path)
    service = MemoryDeletionService(store)
    fact = store.write_fact(
        make_fact(memory_id="fact-a", text="alpha bravo charlie preference"),
        write_scope=MemoryWriteScope.FACTS_ONLY,
    )
    other = store.write_fact(
        make_fact(memory_id="fact-b", text="delta echo foxtrot preference"),
        write_scope=MemoryWriteScope.FACTS_ONLY,
    )
    terms_before = store.index_term_count_for([fact.memory_id])
    summaries_before = store.summary_count_for([fact.memory_id])
    impact = service.preview_item(fact.memory_id)
    assert impact.index_terms_to_remove == terms_before
    assert impact.summaries_to_remove == summaries_before
    applied = service.delete_item(fact.memory_id)
    assert applied.deleted_index_terms == terms_before
    assert applied.deleted_summaries == summaries_before
    assert store.index_term_count_for([fact.memory_id]) == 0
    assert store.summary_count_for([fact.memory_id]) == 0
    assert store.get(other.memory_id) is not None
    assert "delta" in store.index_terms(other.memory_id)
    store.close()
