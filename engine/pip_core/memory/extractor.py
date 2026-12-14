"""Verified-run and opt-in demonstration extraction (M5·2).

Extraction is intentionally narrow and skeptical:

* only an independently verified run (``verified_success=True`` plus a
  verification reference) or an explicitly opted-in demonstration can produce a
  redacted episode;
* no credentials, tokens or secrets survive the sanitizer;
* a candidate procedure must pass an isolated sandbox validation before it may
  become ``active``. Without a validator it is stored as ``needs_review`` and is
  never retrieved as a shortcut;
* re-extraction never silently overwrites a manually edited procedure. A typed
  conflict report names the exact content fields that diverged instead.
"""

from __future__ import annotations

from collections.abc import Callable

from pip_core.memory.errors import MemoryExtractionRefused, UnknownMemoryError
from pip_core.memory.models import (
    ExtractionReport,
    MemoryConflictReport,
    MemoryLayer,
    MemoryProvenance,
    MemoryScope,
    MemoryWriteScope,
    ParameterizedProcedure,
    ProcedureCandidate,
    ProcedureValidation,
    QuarantineState,
    RedactedEpisode,
    UserDemonstration,
    ValidationStatus,
    VerifiedRunEvidence,
    new_memory_id,
)
from pip_core.memory.redaction import ScrubReport
from pip_core.memory.sanitize import (
    sanitize_candidate,
    sanitize_demonstration,
    sanitize_evidence,
)
from pip_core.memory.store import MemoryStore
from pip_core.schemas import OutcomeVerdict
from pip_core.store.redaction import canonical_json

ProcedureValidator = Callable[[ParameterizedProcedure], ProcedureValidation]
"""Validates a candidate against an isolated synthetic world before activation."""


class MemoryExtractor:
    """Extract redacted episodes and parameterized procedures under user opt-in."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        write_scope: MemoryWriteScope,
        validator: ProcedureValidator | None = None,
        clock: Callable[[], int] | None = None,
    ) -> None:
        self._store = store
        self._write_scope = write_scope
        self._validator = validator
        self._clock = clock or _default_clock

    @property
    def write_scope(self) -> MemoryWriteScope:
        return self._write_scope

    # ------------------------------------------------------------- verified runs

    def extract_from_verified_run(
        self, evidence: VerifiedRunEvidence, *, now_ms: int | None = None
    ) -> ExtractionReport:
        """Extract an episode (and optional procedure) from a verified run."""

        now = self._now(now_ms)
        if self._write_scope is MemoryWriteScope.DISABLED:
            raise MemoryExtractionRefused(
                "long-term memory writes are disabled by the user's opt-in"
            )
        if self._write_scope is MemoryWriteScope.FACTS_ONLY:
            raise MemoryExtractionRefused(
                "write scope facts_only forbids episodes and procedures"
            )
        if not evidence.verified_success:
            raise MemoryExtractionRefused(
                "extraction refuses a self-reported success that was not independently verified"
            )
        if not evidence.verification_ref.strip():
            raise MemoryExtractionRefused(
                "verified evidence must name the independent verification reference"
            )
        sanitized, evidence_report = sanitize_evidence(evidence)
        candidate = sanitized.procedure_candidate
        candidate_report = ScrubReport.empty()
        if candidate is not None:
            candidate, candidate_report = sanitize_candidate(candidate)
        episode = RedactedEpisode(
            memory_id=new_memory_id(MemoryLayer.REDACTED_EPISODE),
            provenance=MemoryProvenance.VERIFIED_RUN,
            scope=evidence.scope,
            scope_id=evidence.scope_id,
            source_run_ids=[evidence.run_id],
            tags=_dedupe([*sanitized.situation_tags, "verified_run"]),
            created_at_ms=now,
            updated_at_ms=now,
            expires_at_ms=now + self._store.profile.episode_ttl_ms,
            summary=sanitized.redacted_summary,
            outcome=OutcomeVerdict.CONFIRMED,
            situation_tags=list(sanitized.situation_tags),
        )
        stored_episode = self._store.write_episode(
            episode, write_scope=self._write_scope
        )
        report = ExtractionReport(
            source_kind="verified_run",
            source_id=evidence.run_id,
            episode_id=stored_episode.memory_id,
            redaction_total=evidence_report.total
            + candidate_report.total
            + stored_episode.redaction_count,
            redaction_by_kind=dict(
                (evidence_report.merged(candidate_report)).by_kind
            ),
            note="episode derived from an independently verified run",
        )
        if candidate is None:
            return report
        procedure, activation, conflict = self._persist_candidate(
            candidate,
            provenance=MemoryProvenance.VERIFIED_RUN,
            source_ids=[evidence.run_id],
            scope=evidence.scope,
            scope_id=evidence.scope_id,
            now_ms=now,
            existing_id=None,
        )
        return _with_procedure(
            report,
            procedure=procedure,
            activation=activation,
            conflict=conflict,
        )

    # ------------------------------------------------------------- demonstrations

    def extract_from_demonstration(
        self, demonstration: UserDemonstration, *, now_ms: int | None = None
    ) -> ExtractionReport:
        """Extract from an explicitly opted-in, redacted user demonstration."""

        now = self._now(now_ms)
        if self._write_scope is not (
            MemoryWriteScope.VERIFIED_RUNS_AND_DEMONSTRATIONS
        ):
            raise MemoryExtractionRefused(
                "user demonstrations require the explicit "
                "verified_runs_and_demonstrations opt-in"
            )
        sanitized, demo_report = sanitize_demonstration(demonstration)
        candidate = sanitized.procedure_candidate
        candidate_report = ScrubReport.empty()
        if candidate is not None:
            candidate, candidate_report = sanitize_candidate(candidate)
        episode = RedactedEpisode(
            memory_id=new_memory_id(MemoryLayer.REDACTED_EPISODE),
            provenance=MemoryProvenance.USER_DEMONSTRATION,
            scope=demonstration.scope,
            scope_id=demonstration.scope_id,
            source_run_ids=[demonstration.demonstration_id],
            tags=_dedupe([*sanitized.situation_tags, "user_demonstration"]),
            created_at_ms=now,
            updated_at_ms=now,
            expires_at_ms=now + self._store.profile.episode_ttl_ms,
            summary=sanitized.redacted_summary,
            outcome=OutcomeVerdict.UNKNOWN,
            situation_tags=list(sanitized.situation_tags),
        )
        stored_episode = self._store.write_episode(
            episode, write_scope=self._write_scope
        )
        report = ExtractionReport(
            source_kind="user_demonstration",
            source_id=demonstration.demonstration_id,
            episode_id=stored_episode.memory_id,
            redaction_total=demo_report.total
            + candidate_report.total
            + stored_episode.redaction_count,
            redaction_by_kind=dict(demo_report.merged(candidate_report).by_kind),
            note="demonstration is opted-in but not independently verified",
        )
        if candidate is None:
            return report
        procedure, activation, conflict = self._persist_candidate(
            candidate,
            provenance=MemoryProvenance.USER_DEMONSTRATION,
            source_ids=[demonstration.demonstration_id],
            scope=demonstration.scope,
            scope_id=demonstration.scope_id,
            now_ms=now,
            existing_id=None,
        )
        return _with_procedure(
            report,
            procedure=procedure,
            activation=activation,
            conflict=conflict,
        )

    # -------------------------------------------------------------- re-extraction

    def reextract(
        self,
        procedure_id: str,
        candidate: ProcedureCandidate,
        *,
        now_ms: int | None = None,
    ) -> ExtractionReport:
        """Re-extract over an existing procedure, preserving manual edits."""

        now = self._now(now_ms)
        if self._write_scope not in {
            MemoryWriteScope.VERIFIED_RUNS,
            MemoryWriteScope.VERIFIED_RUNS_AND_DEMONSTRATIONS,
        }:
            raise MemoryExtractionRefused(
                "re-extraction requires an explicit verified-runs write scope"
            )
        existing = self._store.get(procedure_id)
        if not isinstance(existing, ParameterizedProcedure):
            raise UnknownMemoryError(f"no parameterized procedure {procedure_id!r}")
        sanitized, _report = sanitize_candidate(candidate)
        candidate_procedure = self._build_procedure(
            sanitized,
            memory_id=existing.memory_id,
            version=existing.procedure_version + 1,
            provenance=existing.provenance,
            source_ids=list(existing.source_run_ids),
            scope=existing.scope,
            scope_id=existing.scope_id,
            created_at_ms=existing.created_at_ms,
            updated_at_ms=now,
            now_ms=now,
            validation=None,
            activation=False,
        )
        candidate_hash = candidate_procedure.content_hash()
        existing_hash = existing.content_hash()
        if candidate_hash == existing_hash:
            return ExtractionReport(
                source_kind="verified_run",
                source_id=existing.source_run_ids[0],
                procedure_id=existing.memory_id,
                procedure_activated=existing.quarantine_state
                is QuarantineState.ACTIVE,
                conflict=MemoryConflictReport(
                    procedure_id=existing.memory_id,
                    resolution="unchanged",
                    existing_version=existing.procedure_version,
                    candidate_hash=candidate_hash,
                    existing_hash=existing_hash,
                    note="re-extraction produced identical content",
                ),
                note="re-extraction was a no-op",
            )
        if existing.manual_edit_protected:
            conflicting = _conflicting_fields(existing, candidate_procedure)
            return ExtractionReport(
                source_kind="verified_run",
                source_id=existing.source_run_ids[0],
                procedure_id=existing.memory_id,
                procedure_activated=existing.quarantine_state
                is QuarantineState.ACTIVE,
                conflict=MemoryConflictReport(
                    procedure_id=existing.memory_id,
                    resolution="preserved_manual_edit",
                    existing_version=existing.procedure_version,
                    candidate_hash=candidate_hash,
                    existing_hash=existing_hash,
                    conflicting_fields=conflicting,
                    preserved_manual_edits=True,
                    note=(
                        "the stored procedure carries a user edit; re-extraction "
                        "did not overwrite it"
                    ),
                ),
                note="manual edit preserved",
            )
        validation = self._validate(candidate_procedure)
        updated = self._build_procedure(
            sanitized,
            memory_id=existing.memory_id,
            version=existing.procedure_version + 1,
            provenance=existing.provenance,
            source_ids=list(existing.source_run_ids),
            scope=existing.scope,
            scope_id=existing.scope_id,
            created_at_ms=existing.created_at_ms,
            updated_at_ms=now,
            now_ms=now,
            validation=validation,
            activation=validation is not None and validation.validated,
        )
        stored = self._store.apply_extracted_procedure(
            updated,
            expected_version=existing.procedure_version,
            write_scope=self._write_scope,
        )
        return ExtractionReport(
            source_kind="verified_run",
            source_id=existing.source_run_ids[0],
            procedure_id=stored.memory_id,
            procedure_activated=stored.quarantine_state is QuarantineState.ACTIVE,
            validation=validation,
            conflict=MemoryConflictReport(
                procedure_id=stored.memory_id,
                resolution="updated",
                existing_version=existing.procedure_version,
                candidate_hash=candidate_hash,
                existing_hash=existing_hash,
                conflicting_fields=_conflicting_fields(existing, candidate_procedure),
                note="re-extracted content advanced the procedure version",
            ),
            note="re-extraction updated the unprotected procedure",
        )

    # ------------------------------------------------------------------ internals

    def _persist_candidate(
        self,
        candidate: ProcedureCandidate,
        *,
        provenance: MemoryProvenance,
        source_ids: list[str],
        scope: MemoryScope,
        scope_id: str | None,
        now_ms: int,
        existing_id: str | None,
    ) -> tuple[ParameterizedProcedure, bool, MemoryConflictReport | None]:
        procedure = self._build_procedure(
            candidate,
            memory_id=existing_id
            or new_memory_id(MemoryLayer.PARAMETERIZED_PROCEDURE),
            version=1,
            provenance=provenance,
            source_ids=source_ids,
            scope=scope,
            scope_id=scope_id,
            created_at_ms=now_ms,
            updated_at_ms=now_ms,
            now_ms=now_ms,
            validation=None,
            activation=False,
        )
        validation = self._validate(procedure)
        if validation is not None:
            procedure = self._build_procedure(
                candidate,
                memory_id=procedure.memory_id,
                version=1,
                provenance=provenance,
                source_ids=source_ids,
                scope=scope,
                scope_id=scope_id,
                created_at_ms=now_ms,
                updated_at_ms=now_ms,
                now_ms=now_ms,
                validation=validation,
                activation=validation.validated,
            )
        activated = procedure.quarantine_state is QuarantineState.ACTIVE
        stored = self._store.write_procedure(
            procedure, write_scope=self._write_scope
        )
        return stored, activated, None

    def _build_procedure(
        self,
        candidate: ProcedureCandidate,
        *,
        memory_id: str,
        version: int,
        provenance: MemoryProvenance,
        source_ids: list[str],
        scope: MemoryScope,
        scope_id: str | None,
        created_at_ms: int,
        updated_at_ms: int,
        now_ms: int,
        validation: ProcedureValidation | None,
        activation: bool,
    ) -> ParameterizedProcedure:
        if activation and validation is not None and validation.validated:
            quarantine = QuarantineState.ACTIVE
            status = ValidationStatus.SANDBOX_VALIDATED
            sandbox_id = validation.sandbox_id
        elif validation is not None and not validation.validated:
            quarantine = QuarantineState.NEEDS_REVIEW
            status = ValidationStatus.SANDBOX_FAILED
            sandbox_id = validation.sandbox_id
        else:
            quarantine = QuarantineState.NEEDS_REVIEW
            status = ValidationStatus.UNVALIDATED
            sandbox_id = None
        return ParameterizedProcedure(
            memory_id=memory_id,
            provenance=provenance,
            scope=scope,
            scope_id=scope_id,
            source_run_ids=source_ids,
            tags=list(candidate.tags),
            created_at_ms=created_at_ms,
            updated_at_ms=updated_at_ms,
            expires_at_ms=now_ms + self._store.profile.procedure_ttl_ms,
            name=candidate.name,
            description=candidate.description,
            procedure_version=version,
            parameters=list(candidate.parameters),
            preconditions=list(candidate.preconditions),
            subgoals=list(candidate.subgoals),
            expected_transitions=list(candidate.expected_transitions),
            recovery_branches=list(candidate.recovery_branches),
            quarantine_state=quarantine,
            consecutive_mismatches=0,
            validation_status=status,
            validation_sandbox_id=sandbox_id,
        )

    def _validate(
        self, procedure: ParameterizedProcedure
    ) -> ProcedureValidation | None:
        if self._validator is None:
            return None
        return self._validator(procedure)

    def _now(self, now_ms: int | None) -> int:
        return self._clock() if now_ms is None else now_ms


def validate_in_isolated_sandbox(
    procedure: ParameterizedProcedure,
    *,
    sandbox_id: str,
    view_factory: Callable[[ParameterizedProcedure], object],
    verify: Callable[[ParameterizedProcedure, object], tuple[bool, list[str]]],
) -> ProcedureValidation:
    """Build a validation from a caller-supplied isolated world inspection.

    Kept engine-side and world-agnostic so tests and the M5·2 evaluator can plug
    in an actual synthetic-world clone without giving the production store a
    dependency on the evaluation sandbox.
    """

    view = view_factory(procedure)
    validated, detail = verify(procedure, view)
    return ProcedureValidation(
        validated=validated,
        sandbox_id=sandbox_id,
        detail="; ".join(detail) if detail else "sandbox preconditions checked",
        checked_preconditions=len(procedure.preconditions),
        observation_hash=None,
    )


def _with_procedure(
    report: ExtractionReport,
    *,
    procedure: ParameterizedProcedure,
    activation: bool,
    conflict: MemoryConflictReport | None,
) -> ExtractionReport:
    return ExtractionReport.model_validate(
        {
            **report.model_dump(),
            "procedure_id": procedure.memory_id,
            "procedure_activated": activation,
            "conflict": conflict.model_dump() if conflict is not None else None,
            "note": f"{report.note}; procedure {'activated' if activation else 'held for review'}",
        }
    )


def _conflicting_fields(
    existing: ParameterizedProcedure, candidate: ParameterizedProcedure
) -> list[str]:
    before = existing.content_payload()
    after = candidate.content_payload()
    keys = sorted(set(before) | set(after))
    return [
        key
        for key in keys
        if canonical_json(before.get(key)) != canonical_json(after.get(key))
    ]


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _default_clock() -> int:
    import time

    return int(time.time() * 1000)


__all__ = [
    "MemoryExtractor",
    "ProcedureValidator",
    "validate_in_isolated_sandbox",
]
