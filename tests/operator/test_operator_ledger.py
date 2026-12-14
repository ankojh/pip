"""Verified-progress ledger and evidence-preserving compaction."""

from __future__ import annotations

import pytest
from operator_support import sha

from pip_core.operator.ledger import LedgerError, ProgressLedger, estimate_tokens
from pip_core.schemas import OutcomeVerdict


def _record(
    ledger: ProgressLedger,
    index: int,
    *,
    verdict: OutcomeVerdict = OutcomeVerdict.CONFIRMED,
    refs: tuple[str, ...] = (),
) -> None:
    if verdict is OutcomeVerdict.CONFIRMED:
        ledger.record_verified(
            step_id=f"step-{index:04d}",
            subgoal=f"subgoal {index} " + ("detail " * 20),
            observation_hash=sha(f"obs-{index}"),
            observation_id=f"obs-{index}",
            dispatch_id=f"dispatch-{index}",
            target_hash=sha(f"target-{index}"),
            payload_hash=sha(f"payload-{index}"),
            evidence_refs=refs,
            recorded_at_ms=index,
        )
    else:
        ledger.record_unresolved(
            step_id=f"step-{index:04d}",
            subgoal=f"uncertain action {index}",
            observation_hash=sha(f"obs-{index}"),
            observation_id=f"obs-{index}",
            dispatch_id=f"dispatch-{index}",
            target_hash=sha(f"target-{index}"),
            payload_hash=sha(f"payload-{index}"),
            evidence_refs=refs,
            recorded_at_ms=index,
        )


def test_only_confirmed_outcomes_advance_progress() -> None:
    ledger = ProgressLedger()
    _record(ledger, 1)
    with pytest.raises(LedgerError):
        ledger.record_verified(
            step_id="step-bad",
            subgoal="bad",
            observation_hash=sha("bad"),
            dispatch_id=None,
            recorded_at_ms=2,
            verdict=OutcomeVerdict.CONTRADICTED,
        )
    assert len(ledger.verified_entries) == 1
    assert ledger.unresolved_entries == ()


def test_unresolved_actions_are_tracked_for_reconciliation() -> None:
    ledger = ProgressLedger()
    _record(ledger, 1)
    _record(ledger, 2, verdict=OutcomeVerdict.UNKNOWN, refs=("artifact:frame-1",))
    assert [entry.evidence.dispatch_id for entry in ledger.unresolved_entries] == [
        "dispatch-2"
    ]
    assert ledger.pending_dispatch_ids == ("dispatch-2",)
    assert ledger.pending_fingerprints == {(sha("target-2"), sha("payload-2"))}
    assert "Unresolved actions awaiting reconciliation:" in ledger.render()
    assert "artifact:frame-1" in ledger.render()


def test_reconciliation_promotes_confirmed_and_removes_contradicted() -> None:
    ledger = ProgressLedger()
    _record(ledger, 1, verdict=OutcomeVerdict.UNKNOWN)
    _record(ledger, 2, verdict=OutcomeVerdict.UNKNOWN)
    assert ledger.resolve_unresolved(
        "dispatch-1",
        verdict=OutcomeVerdict.CONFIRMED,
        recorded_at_ms=10,
        evidence_refs=("reconciliation:confirmed",),
    )
    assert ledger.resolve_unresolved(
        "dispatch-2",
        verdict=OutcomeVerdict.CONTRADICTED,
        recorded_at_ms=11,
        evidence_refs=("reconciliation:contradicted",),
    )
    assert ledger.pending_dispatch_ids == ()
    assert [entry.evidence.dispatch_id for entry in ledger.verified_entries] == [
        "dispatch-1"
    ]
    assert not ledger.resolve_unresolved(
        "dispatch-1",
        verdict=OutcomeVerdict.UNKNOWN,
        recorded_at_ms=12,
    )


def test_compaction_preserves_every_evidence_reference() -> None:
    ledger = ProgressLedger()
    for index in range(1, 6):
        _record(ledger, index, refs=(f"artifact:frame-{index}",))
    before_ids = {entry.entry_id for entry in ledger.verified_entries}
    before_refs = {
        ref
        for entry in ledger.verified_entries
        for ref in entry.evidence.identity_refs()
    }
    report = ledger.compact()
    assert report.changed
    assert set(report.compacted_entry_ids) == before_ids
    summary = ledger.verified_entries[0]
    assert summary.entry_id == report.summary_entry_id
    assert set(summary.preserved_evidence_refs) >= before_refs
    for ref in before_refs:
        assert ref in summary.preserved_evidence_refs
    assert len(ledger.verified_entries) == 1
    assert ledger.unresolved_entries == ()


def test_compaction_is_idempotent_and_never_drops_unresolved_entries() -> None:
    ledger = ProgressLedger()
    for index in range(1, 4):
        _record(ledger, index)
    _record(ledger, 9, verdict=OutcomeVerdict.UNKNOWN)
    first = ledger.compact()
    second = ledger.compact()
    assert first.changed
    assert not second.changed
    assert len(ledger.verified_entries) == 1
    assert len(ledger.unresolved_entries) == 1
    assert "artifact:" not in ledger.render()  # no invented artifact refs here


def test_estimator_is_deterministic_and_never_zero_for_text() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("same") == estimate_tokens("same")
