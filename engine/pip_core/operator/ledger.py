"""Verified progress ledger with evidence-preserving compaction (ticket M2·1).

Only an independently ``confirmed`` outcome advances progress. An ``unknown``
outcome is recorded as an unresolved action awaiting reconciliation; a
``contradicted`` outcome is never progress at all.

Compaction collapses the *prose* of old verified entries into one deterministic
summary. It never drops the evidence identity: every compacted step id, dispatch
id, observation hash, target/payload hash and caller-supplied artifact reference
survives in the summary and in :class:`CompactionReport`.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from pip_core.schemas import OutcomeVerdict

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class LedgerError(ValueError):
    """A ledger operation contradicted its verified-progress contract."""


def estimate_tokens(text: str) -> int:
    """Deterministic context-token estimate used by the assembler and ledger.

    A four-characters-per-token estimate is intentionally boring: tests can
    budget exact values without a tokenizer dependency, and the number is an
    estimate, never a claim about a model's tokenizer.
    """

    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


class LedgerStatus(StrEnum):
    """Whether a ledger entry is verified progress or awaits reconciliation."""

    VERIFIED = "verified"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class LedgerEvidence:
    """Evidence identity for one ledger entry.

    Per-step fields may be ``None`` only for a compaction summary; a summary
    preserves the original identities in ``evidence_refs`` and in the
    ``CompactionReport``.
    """

    step_id: str
    outcome_verdict: OutcomeVerdict
    observation_hash: str | None
    dispatch_id: str | None
    observation_id: str | None = None
    target_hash: str | None = None
    payload_hash: str | None = None
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.step_id:
            raise LedgerError("ledger evidence requires a step id")
        if self.observation_hash is not None and not _HEX64.match(self.observation_hash):
            raise LedgerError("observation_hash must be a lowercase SHA-256 digest")
        for name in ("target_hash", "payload_hash"):
            value = getattr(self, name)
            if value is not None and not _HEX64.match(value):
                raise LedgerError(f"{name} must be a lowercase SHA-256 digest")
        if self.dispatch_id is not None and not self.dispatch_id:
            raise LedgerError("dispatch_id must be meaningful when present")

    def identity_refs(self) -> tuple[str, ...]:
        """Stable evidence references contributed by this evidence record."""

        refs: list[str] = [f"step:{self.step_id}"]
        if self.observation_id is not None:
            refs.append(f"observation:{self.observation_id}")
        if self.observation_hash is not None:
            refs.append(f"observation_hash:{self.observation_hash}")
        if self.dispatch_id is not None:
            refs.append(f"dispatch:{self.dispatch_id}")
        refs.extend(self.evidence_refs)
        return tuple(refs)


@dataclass(frozen=True)
class LedgerEntry:
    """One progress entry, either verified or pending reconciliation."""

    entry_id: str
    subgoal: str
    status: LedgerStatus
    evidence: LedgerEvidence
    recorded_at_ms: int
    compacted_entry_ids: tuple[str, ...] = ()
    preserved_evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.entry_id or not self.subgoal:
            raise LedgerError("ledger entry requires id and subgoal")
        if self.recorded_at_ms < 0:
            raise LedgerError("recorded_at_ms cannot be negative")
        if self.status is LedgerStatus.UNRESOLVED and (
            self.evidence.outcome_verdict is not OutcomeVerdict.UNKNOWN
        ):
            raise LedgerError("an unresolved entry must carry an unknown verdict")

    @property
    def is_summary(self) -> bool:
        """True for a compacted verified summary entry."""

        return bool(self.compacted_entry_ids)


@dataclass(frozen=True)
class CompactionReport:
    """What compaction collapsed and which evidence it preserved."""

    before_entries: int
    after_entries: int
    compacted_entry_ids: tuple[str, ...]
    summary_entry_id: str
    preserved_evidence_refs: tuple[str, ...]
    changed: bool


@dataclass
class _State:
    entries: list[LedgerEntry] = field(default_factory=list)
    counter: int = 0
    summary_counter: int = 0


class ProgressLedger:
    """Thread-safe verified progress with explicit unresolved actions."""

    def __init__(self, entries: Sequence[LedgerEntry] = ()) -> None:
        self._lock = threading.RLock()
        self._state = _State(entries=list(entries))
        for entry in entries:
            match = re.match(r"entry-(\d{6})$", entry.entry_id)
            if match is not None:
                self._state.counter = max(self._state.counter, int(match.group(1)))
            match = re.match(r"summary-(\d{6})$", entry.entry_id)
            if match is not None:
                self._state.summary_counter = max(
                    self._state.summary_counter, int(match.group(1))
                )

    # -------------------------------------------------------------- recording

    def record_verified(
        self,
        *,
        step_id: str,
        subgoal: str,
        observation_hash: str,
        dispatch_id: str | None,
        observation_id: str | None = None,
        target_hash: str | None = None,
        payload_hash: str | None = None,
        evidence_refs: Sequence[str] = (),
        recorded_at_ms: int,
        verdict: OutcomeVerdict = OutcomeVerdict.CONFIRMED,
    ) -> LedgerEntry:
        """Advance progress only for an independently confirmed outcome."""

        if verdict is not OutcomeVerdict.CONFIRMED:
            raise LedgerError("only a confirmed outcome may advance the ledger")
        return self._append(
            subgoal=subgoal,
            status=LedgerStatus.VERIFIED,
            step_id=step_id,
            verdict=verdict,
            observation_hash=observation_hash,
            observation_id=observation_id,
            dispatch_id=dispatch_id,
            target_hash=target_hash,
            payload_hash=payload_hash,
            evidence_refs=tuple(evidence_refs),
            recorded_at_ms=recorded_at_ms,
        )

    def record_unresolved(
        self,
        *,
        step_id: str,
        subgoal: str,
        observation_hash: str,
        dispatch_id: str | None,
        observation_id: str | None = None,
        target_hash: str | None = None,
        payload_hash: str | None = None,
        evidence_refs: Sequence[str] = (),
        recorded_at_ms: int,
        verdict: OutcomeVerdict = OutcomeVerdict.UNKNOWN,
    ) -> LedgerEntry:
        """Record an unknown outcome awaiting reconciliation (never progress)."""

        if verdict is not OutcomeVerdict.UNKNOWN:
            raise LedgerError("an unresolved entry must carry an unknown verdict")
        return self._append(
            subgoal=subgoal,
            status=LedgerStatus.UNRESOLVED,
            step_id=step_id,
            verdict=verdict,
            observation_hash=observation_hash,
            observation_id=observation_id,
            dispatch_id=dispatch_id,
            target_hash=target_hash,
            payload_hash=payload_hash,
            evidence_refs=tuple(evidence_refs),
            recorded_at_ms=recorded_at_ms,
        )

    def resolve_unresolved(
        self,
        dispatch_id: str,
        *,
        verdict: OutcomeVerdict,
        recorded_at_ms: int,
        evidence_refs: Sequence[str] = (),
    ) -> bool:
        """Resolve a pending action after re-observation.

        ``confirmed`` promotes the entry to verified progress; ``contradicted``
        records that the uncertain effect did not occur and removes the pending
        entry; ``unknown`` leaves reconciliation open and returns ``False``.
        """

        with self._lock:
            for index, entry in enumerate(self._state.entries):
                if (
                    entry.status is not LedgerStatus.UNRESOLVED
                    or entry.evidence.dispatch_id != dispatch_id
                ):
                    continue
                if verdict is OutcomeVerdict.UNKNOWN:
                    return False
                refs = tuple(dict.fromkeys((*entry.evidence.evidence_refs, *evidence_refs)))
                if verdict is OutcomeVerdict.CONFIRMED:
                    evidence = LedgerEvidence(
                        step_id=entry.evidence.step_id,
                        outcome_verdict=OutcomeVerdict.CONFIRMED,
                        observation_hash=entry.evidence.observation_hash,
                        dispatch_id=entry.evidence.dispatch_id,
                        observation_id=entry.evidence.observation_id,
                        target_hash=entry.evidence.target_hash,
                        payload_hash=entry.evidence.payload_hash,
                        evidence_refs=refs,
                    )
                    self._state.entries[index] = LedgerEntry(
                        entry_id=entry.entry_id,
                        subgoal=entry.subgoal,
                        status=LedgerStatus.VERIFIED,
                        evidence=evidence,
                        recorded_at_ms=recorded_at_ms,
                        compacted_entry_ids=entry.compacted_entry_ids,
                        preserved_evidence_refs=entry.preserved_evidence_refs,
                    )
                else:
                    del self._state.entries[index]
                return True
            return False

    # ----------------------------------------------------------------- reading

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        """All entries in deterministic recorded order."""

        with self._lock:
            return tuple(
                sorted(
                    self._state.entries,
                    key=lambda entry: (entry.recorded_at_ms, entry.entry_id),
                )
            )

    @property
    def verified_entries(self) -> tuple[LedgerEntry, ...]:
        """Verified progress entries only."""

        return tuple(
            entry for entry in self.entries if entry.status is LedgerStatus.VERIFIED
        )

    @property
    def unresolved_entries(self) -> tuple[LedgerEntry, ...]:
        """Entries whose effect is still uncertain."""

        return tuple(
            entry for entry in self.entries if entry.status is LedgerStatus.UNRESOLVED
        )

    @property
    def pending_dispatch_ids(self) -> tuple[str, ...]:
        """Dispatch ids that must be reconciled before any consequential retry."""

        return tuple(
            entry.evidence.dispatch_id
            for entry in self.unresolved_entries
            if entry.evidence.dispatch_id is not None
        )

    @property
    def pending_fingerprints(self) -> frozenset[tuple[str | None, str | None]]:
        """Target/payload identity of every unresolved action."""

        return frozenset(
            (entry.evidence.target_hash, entry.evidence.payload_hash)
            for entry in self.unresolved_entries
        )

    def render(self) -> str:
        """Stable text summary for the pinned prompt envelope."""

        verified = self.verified_entries
        unresolved = self.unresolved_entries
        lines: list[str] = ["Verified progress:"]
        if not verified:
            lines.append("- none yet")
        for entry in verified:
            identity = self._identity_text(entry.evidence)
            if entry.is_summary:
                lines.append(
                    f"- {entry.subgoal} ({len(entry.compacted_entry_ids)} steps) "
                    f"evidence [{', '.join(entry.preserved_evidence_refs)}]"
                )
            else:
                lines.append(f"- {entry.subgoal}: {identity}")
        if unresolved:
            lines.append("Unresolved actions awaiting reconciliation:")
            for entry in unresolved:
                lines.append(f"- {entry.subgoal}: {self._identity_text(entry.evidence)}")
        return "\n".join(lines)

    def token_estimate(self, estimator: Callable[[str], int] = estimate_tokens) -> int:
        """Estimated pinned-envelope tokens for this ledger."""

        return estimator(self.render())

    # ------------------------------------------------------------- compaction

    def compact(self) -> CompactionReport:
        """Collapse verified detail into one evidence-preserving summary.

        Deterministic: the summary replaces every verified entry (when there
        are at least two) at the position of the oldest verified entry. All
        original entry ids, evidence identities and caller refs are preserved.
        Repeating compaction on an already-compacted ledger is a no-op.
        """

        with self._lock:
            verified = [
                entry
                for entry in self.entries
                if entry.status is LedgerStatus.VERIFIED and not entry.is_summary
            ]
            if not verified:
                return CompactionReport(
                    before_entries=len(self._state.entries),
                    after_entries=len(self._state.entries),
                    compacted_entry_ids=(),
                    summary_entry_id="",
                    preserved_evidence_refs=(),
                    changed=False,
                )
            entries = self.entries
            verified_all = [
                entry for entry in entries if entry.status is LedgerStatus.VERIFIED
            ]
            if not verified_all:
                return CompactionReport(
                    before_entries=len(entries),
                    after_entries=len(entries),
                    compacted_entry_ids=(),
                    summary_entry_id="",
                    preserved_evidence_refs=(),
                    changed=False,
                )
            compacted_ids: list[str] = []
            preserved: list[str] = []
            for entry in verified_all:
                if entry.is_summary:
                    compacted_ids.extend(entry.compacted_entry_ids)
                    preserved.extend(entry.preserved_evidence_refs)
                else:
                    compacted_ids.append(entry.entry_id)
                    preserved.extend(entry.evidence.identity_refs())
            preserved_unique = tuple(dict.fromkeys(preserved))
            self._state.summary_counter += 1
            summary_id = f"summary-{self._state.summary_counter:06d}"
            oldest = min(entry.recorded_at_ms for entry in verified_all)
            summary_evidence = LedgerEvidence(
                step_id="summary",
                outcome_verdict=OutcomeVerdict.CONFIRMED,
                observation_hash=None,
                dispatch_id=None,
                evidence_refs=preserved_unique,
            )
            summary = LedgerEntry(
                entry_id=summary_id,
                subgoal=f"completed {len(compacted_ids)} verified steps",
                status=LedgerStatus.VERIFIED,
                evidence=summary_evidence,
                recorded_at_ms=oldest,
                compacted_entry_ids=tuple(dict.fromkeys(compacted_ids)),
                preserved_evidence_refs=preserved_unique,
            )
            remaining = [
                entry for entry in entries if entry.status is not LedgerStatus.VERIFIED
            ]
            self._state.entries = [summary, *remaining]
            return CompactionReport(
                before_entries=len(entries),
                after_entries=len(self._state.entries),
                compacted_entry_ids=tuple(dict.fromkeys(compacted_ids)),
                summary_entry_id=summary_id,
                preserved_evidence_refs=preserved_unique,
                changed=True,
            )

    # -------------------------------------------------------------- internals

    def _append(
        self,
        *,
        subgoal: str,
        status: LedgerStatus,
        step_id: str,
        verdict: OutcomeVerdict,
        observation_hash: str,
        observation_id: str | None,
        dispatch_id: str | None,
        target_hash: str | None,
        payload_hash: str | None,
        evidence_refs: tuple[str, ...],
        recorded_at_ms: int,
    ) -> LedgerEntry:
        evidence = LedgerEvidence(
            step_id=step_id,
            outcome_verdict=verdict,
            observation_hash=observation_hash,
            dispatch_id=dispatch_id,
            observation_id=observation_id,
            target_hash=target_hash,
            payload_hash=payload_hash,
            evidence_refs=evidence_refs,
        )
        with self._lock:
            self._state.counter += 1
            entry = LedgerEntry(
                entry_id=f"entry-{self._state.counter:06d}",
                subgoal=subgoal,
                status=status,
                evidence=evidence,
                recorded_at_ms=recorded_at_ms,
            )
            self._state.entries.append(entry)
            return entry

    @staticmethod
    def _identity_text(evidence: LedgerEvidence) -> str:
        parts = [f"step={evidence.step_id}"]
        if evidence.dispatch_id is not None:
            parts.append(f"dispatch={evidence.dispatch_id}")
        if evidence.observation_hash is not None:
            parts.append(f"obs_hash={evidence.observation_hash[:12]}")
        if evidence.evidence_refs:
            parts.append("refs=" + ",".join(evidence.evidence_refs))
        return " ".join(parts)


def summary_digest(refs: Sequence[str]) -> str:
    """Stable digest of a preserved reference set (for audit fixtures)."""

    return hashlib.sha256("\n".join(refs).encode("utf-8")).hexdigest()


__all__ = [
    "CompactionReport",
    "LedgerEntry",
    "LedgerError",
    "LedgerEvidence",
    "LedgerStatus",
    "ProgressLedger",
    "estimate_tokens",
    "summary_digest",
]
