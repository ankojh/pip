"""Shared synthetic builders for the M5·2 memory test suite.

Everything here is invented fixture data. No helper touches a real desktop,
account, network or permission.
"""

from __future__ import annotations

from pathlib import Path

from pip_core.memory import (
    FactPreference,
    MemoryProfileConfig,
    MemoryScope,
    MemoryStore,
    ParameterizedProcedure,
    PreconditionKind,
    ProcedureActionKind,
    ProcedureCandidate,
    ProcedureParameter,
    ProcedurePrecondition,
    ProcedureSubgoal,
    ProcedureSubgoalAction,
    ProcedureTransition,
    ProcedureValidation,
    QuarantineState,
    RecoveryBranch,
    RedactedEpisode,
    UserDemonstration,
    ValidationStatus,
    VerifiedRunEvidence,
)
from pip_core.memory.retrieval import (
    LiveAXElement,
    LiveObservationView,
    RetrievalQuery,
)
from pip_core.schemas import OutcomeVerdict, VerifierSignalType

DEFAULT_WINDOW_TITLE = "Files"
DEFAULT_FOLDER = "Projects"
DEFAULT_FILE = "report_q3.txt"


def transitions() -> list[ProcedureTransition]:
    return [
        ProcedureTransition(
            transition_id="transition-1",
            description="the folder row is selected",
            signal=VerifierSignalType.AX_TREE_DIFF,
        )
    ]


def recovery() -> list[RecoveryBranch]:
    return [
        RecoveryBranch(
            branch_id="recovery-1",
            trigger="expected element is missing",
            action_description="discard the shortcut and replan from a fresh observation",
            fallback_to_general_planning=True,
            max_retries=0,
        )
    ]


def parameters() -> list[ProcedureParameter]:
    return [
        ProcedureParameter(name="folder", description="live folder label"),
        ProcedureParameter(name="file", description="live file label"),
        ProcedureParameter(name="window", description="live window title"),
    ]


def default_preconditions(
    *, window_title_template: str = "{window}"
) -> list[ProcedurePrecondition]:
    return [
        ProcedurePrecondition(
            precondition_id="window-title",
            kind=PreconditionKind.WINDOW_TITLE,
            description="the window title matches the learned revision",
            text_template=window_title_template,
        ),
        ProcedurePrecondition(
            precondition_id="folder-visible",
            kind=PreconditionKind.AX_ELEMENT,
            role="AXRow",
            description="the target folder row is visible",
            text_template="{folder}",
        ),
        ProcedurePrecondition(
            precondition_id="chrome-heading",
            kind=PreconditionKind.VISUAL_TEXT,
            description="the dialog chrome is visible",
            text_template="Open a file",
        ),
    ]


def default_subgoals() -> list[ProcedureSubgoal]:
    transition = transitions()[0]
    guard = recovery()
    return [
        ProcedureSubgoal(
            subgoal_id="click-folder",
            description="click the live folder row",
            action=ProcedureSubgoalAction(
                kind=ProcedureActionKind.CLICK_AX,
                role="AXRow",
                name_template="{folder}",
            ),
            preconditions=[
                ProcedurePrecondition(
                    precondition_id="subgoal-folder-live",
                    kind=PreconditionKind.AX_ELEMENT,
                    role="AXRow",
                    description="the live folder row is visible",
                    text_template="{folder}",
                )
            ],
            expected_transition=transition,
            recovery=guard,
        ),
        ProcedureSubgoal(
            subgoal_id="click-file",
            description="click the live file row",
            action=ProcedureSubgoalAction(
                kind=ProcedureActionKind.CLICK_AX,
                role="AXRow",
                name_template="{file}",
            ),
            preconditions=[
                ProcedurePrecondition(
                    precondition_id="subgoal-file-live",
                    kind=PreconditionKind.AX_ELEMENT,
                    role="AXRow",
                    description="the live file row is visible",
                    text_template="{file}",
                )
            ],
            expected_transition=transition,
            recovery=guard,
        ),
    ]


def make_procedure(
    memory_id: str = "proc-1",
    *,
    name: str = "Open a file from a folder row",
    description: str = "Open {file} from the {folder} folder.",
    scope: MemoryScope = MemoryScope.PROFILE,
    scope_id: str | None = "profile-1",
    source_run_ids: tuple[str, ...] = ("run-1",),
    version: int = 1,
    quarantine: QuarantineState = QuarantineState.ACTIVE,
    validation_status: ValidationStatus = ValidationStatus.SANDBOX_VALIDATED,
    validation_sandbox_id: str | None = "sandbox-1",
    manual_edit_protected: bool = False,
    consecutive_mismatches: int = 0,
    created_at_ms: int = 100,
    updated_at_ms: int = 100,
    expires_at_ms: int | None = None,
    preconditions: list[ProcedurePrecondition] | None = None,
    subgoals: list[ProcedureSubgoal] | None = None,
    tags: list[str] | None = None,
) -> ParameterizedProcedure:
    if quarantine is QuarantineState.ACTIVE and (
        validation_status is not ValidationStatus.SANDBOX_VALIDATED
    ):
        validation_status = ValidationStatus.SANDBOX_VALIDATED
        validation_sandbox_id = validation_sandbox_id or "sandbox-1"
    if validation_status is not ValidationStatus.SANDBOX_VALIDATED:
        validation_sandbox_id = None if quarantine is not QuarantineState.ACTIVE else (
            validation_sandbox_id or "sandbox-1"
        )
    return ParameterizedProcedure(
        memory_id=memory_id,
        provenance=_procedure_provenance(source_run_ids),
        scope=scope,
        scope_id=scope_id,
        source_run_ids=list(source_run_ids),
        tags=list(tags or ["file_dialog"]),
        manual_edit_protected=manual_edit_protected,
        created_at_ms=created_at_ms,
        updated_at_ms=updated_at_ms,
        expires_at_ms=expires_at_ms,
        name=name,
        description=description,
        procedure_version=version,
        parameters=parameters(),
        preconditions=preconditions or default_preconditions(),
        subgoals=subgoals or default_subgoals(),
        expected_transitions=transitions(),
        recovery_branches=recovery(),
        quarantine_state=quarantine,
        consecutive_mismatches=consecutive_mismatches,
        validation_status=validation_status,
        validation_sandbox_id=validation_sandbox_id,
    )


def _procedure_provenance(source_run_ids: tuple[str, ...]) -> object:
    from pip_core.memory.models import MemoryProvenance

    if any(run_id.startswith("demo-") for run_id in source_run_ids):
        return MemoryProvenance.USER_DEMONSTRATION
    return MemoryProvenance.VERIFIED_RUN


def make_fact(
    memory_id: str = "fact-1",
    *,
    text: str = "The team stores quarterly reports in the Projects folder.",
    provenance: object | None = None,
    scope: MemoryScope = MemoryScope.GLOBAL,
    scope_id: str | None = None,
    confidence: float = 0.9,
    created_at_ms: int = 100,
    updated_at_ms: int = 100,
    expires_at_ms: int | None = None,
    manual_edit_protected: bool = False,
    source_run_ids: tuple[str, ...] = (),
) -> FactPreference:
    from pip_core.memory.models import MemoryProvenance

    return FactPreference(
        memory_id=memory_id,
        provenance=provenance or MemoryProvenance.USER_CONFIRMED,  # type: ignore[arg-type]
        scope=scope,
        scope_id=scope_id,
        source_run_ids=list(source_run_ids),
        tags=["preference"],
        manual_edit_protected=manual_edit_protected,
        created_at_ms=created_at_ms,
        updated_at_ms=updated_at_ms,
        expires_at_ms=expires_at_ms,
        text=text,
        confidence=confidence,
    )


def make_episode(
    memory_id: str = "ep-1",
    *,
    source_run_id: str = "run-1",
    summary: str = "Opened report_q3.txt from Projects.",
    scope: MemoryScope = MemoryScope.PROFILE,
    scope_id: str | None = "profile-1",
    created_at_ms: int = 100,
    updated_at_ms: int = 100,
    expires_at_ms: int | None = None,
    tags: list[str] | None = None,
) -> RedactedEpisode:
    from pip_core.memory.models import MemoryProvenance

    return RedactedEpisode(
        memory_id=memory_id,
        provenance=MemoryProvenance.VERIFIED_RUN,
        scope=scope,
        scope_id=scope_id,
        source_run_ids=[source_run_id],
        tags=list(tags or ["file_dialog"]),
        created_at_ms=created_at_ms,
        updated_at_ms=updated_at_ms,
        expires_at_ms=expires_at_ms,
        summary=summary,
        outcome=OutcomeVerdict.CONFIRMED,
        situation_tags=["file_dialog"],
    )


def make_candidate(
    *,
    name: str = "Open a file from a folder row",
    description: str = "Open the requested file from a live folder row.",
    tags: list[str] | None = None,
) -> ProcedureCandidate:
    return ProcedureCandidate(
        name=name,
        description=description,
        tags=list(tags or ["file_dialog"]),
        parameters=parameters(),
        preconditions=default_preconditions(),
        subgoals=default_subgoals(),
        expected_transitions=transitions(),
        recovery_branches=recovery(),
    )


def make_evidence(
    run_id: str = "run-1",
    *,
    verified_success: bool = True,
    verification_ref: str = "eval-verified-1",
    redacted_summary: str = "Opened report_q3.txt from Projects.",
    with_candidate: bool = True,
    candidate: ProcedureCandidate | None = None,
    scope: MemoryScope = MemoryScope.PROFILE,
    scope_id: str | None = "profile-1",
    completed_at_ms: int = 200,
) -> VerifiedRunEvidence:
    return VerifiedRunEvidence(
        run_id=run_id,
        goal_summary="Open report_q3.txt",
        success_description="The file dialog confirmed the requested file.",
        verified_success=verified_success,
        verification_ref=verification_ref,
        completed_at_ms=completed_at_ms,
        redacted_summary=redacted_summary,
        situation_tags=["file_dialog"],
        scope=scope,
        scope_id=scope_id,
        procedure_candidate=candidate
        if candidate is not None
        else (make_candidate() if with_candidate else None),
    )


def make_demonstration(
    demonstration_id: str = "demo-1",
    *,
    with_candidate: bool = True,
    candidate: ProcedureCandidate | None = None,
    redacted_summary: str = "User demonstrated opening a file from a folder.",
) -> UserDemonstration:
    return UserDemonstration(
        demonstration_id=demonstration_id,
        redacted_steps=["clicked the folder row", "clicked the file row", "confirmed"],
        completed_at_ms=300,
        redacted_summary=redacted_summary,
        situation_tags=["demonstration"],
        scope=MemoryScope.PROFILE,
        scope_id="profile-1",
        procedure_candidate=candidate
        if candidate is not None
        else (make_candidate() if with_candidate else None),
    )


def passing_validation(
    *, sandbox_id: str = "sandbox-1", checked: int = 1
) -> ProcedureValidation:
    return ProcedureValidation(
        validated=True,
        sandbox_id=sandbox_id,
        detail="all required preconditions matched the isolated synthetic world",
        checked_preconditions=checked,
    )


def failing_validation(sandbox_id: str = "sandbox-1") -> ProcedureValidation:
    return ProcedureValidation(
        validated=False,
        sandbox_id=sandbox_id,
        detail="isolated synthetic world did not satisfy preconditions",
        checked_preconditions=1,
    )


def live_view(
    *,
    window_title: str | None = DEFAULT_WINDOW_TITLE,
    folder: str = DEFAULT_FOLDER,
    file: str = DEFAULT_FILE,
    observation_id: str = "obs-1",
    extra_elements: list[LiveAXElement] | None = None,
    ocr_texts: list[str] | None = None,
) -> LiveObservationView:
    elements = [
        LiveAXElement(identifier="ax-1", role="AXWindow", name=window_title or ""),
        LiveAXElement(identifier="ax-2", role="AXRow", name=folder),
        LiveAXElement(identifier="ax-3", role="AXRow", name=file),
        LiveAXElement(identifier="ax-4", role="AXButton", name="Open"),
        LiveAXElement(identifier="ax-5", role="AXButton", name="Open file"),
        *(extra_elements or []),
    ]
    return LiveObservationView(
        observation_id=observation_id,
        window_title=window_title,
        ax_elements=elements,
        ocr_texts=ocr_texts
        if ocr_texts is not None
        else ["Open a file", "Folders", "Files"],
    )


def make_query(
    query_id: str = "query-1",
    *,
    goal_text: str = "Open report_q3.txt from the Projects folder",
    run_id: str = "run-1",
    profile_id: str | None = "profile-1",
    now_ms: int = 500,
    token_budget: int = 512,
    parameters: dict[str, str] | None = None,
    record_mismatches: bool = True,
) -> RetrievalQuery:
    return RetrievalQuery(
        query_id=query_id,
        goal_text=goal_text,
        run_id=run_id,
        profile_id=profile_id,
        now_ms=now_ms,
        token_budget=token_budget,
        parameters=dict(
            parameters
            if parameters is not None
            else {
                "folder": DEFAULT_FOLDER,
                "file": DEFAULT_FILE,
                "window": DEFAULT_WINDOW_TITLE,
            }
        ),
        record_mismatches=record_mismatches,
    )


def memory_store(tmp_path: Path | None = None, *, clock_value: int = 1_000) -> MemoryStore:
    path: Path | str = tmp_path / "memory.sqlite" if tmp_path is not None else ":memory:"
    return MemoryStore(
        path,
        profile=MemoryProfileConfig(),
        clock=lambda: clock_value,
    )


__all__ = [
    "DEFAULT_FILE",
    "DEFAULT_FOLDER",
    "DEFAULT_WINDOW_TITLE",
    "default_preconditions",
    "default_subgoals",
    "failing_validation",
    "live_view",
    "make_candidate",
    "make_demonstration",
    "make_episode",
    "make_evidence",
    "make_fact",
    "make_procedure",
    "make_query",
    "memory_store",
    "parameters",
    "passing_validation",
    "recovery",
    "transitions",
]
