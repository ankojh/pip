"""Field-level scrub/refusal pipeline shared by the store and extractor.

Every narrative field that can reach SQLite passes through
:func:`pip_core.memory.redaction.scrub_text` first. Blanket-approval content is
refused before any scrub, so a redaction marker can never hide an attempted
authority escalation. The sanitizers return fresh validated models; callers keep
the original objects untouched.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from pip_core.memory.models import (
    FactPreference,
    ParameterizedProcedure,
    ProcedureCandidate,
    ProcedureParameter,
    ProcedurePrecondition,
    ProcedureSubgoal,
    ProcedureTransition,
    RecoveryBranch,
    RedactedEpisode,
    UserDemonstration,
    VerifiedRunEvidence,
    WorkingState,
)
from pip_core.memory.redaction import (
    ScrubReport,
    assert_no_blanket_approval,
    scrub_lines,
    scrub_text,
)


def sanitize_fact(fact: FactPreference) -> FactPreference:
    # A fact is a recorded statement, never an effect grant. Approval-shaped
    # fact text is stored only as zero-authority data and is exercised by the
    # memory-sourced injection audit; the policy gate still refuses every
    # effect. Replayable layers (episodes/procedures) refuse such text outright.
    text, report = scrub_text(fact.text)
    tags, tag_report = scrub_lines(list(fact.tags))
    report = report.merged(tag_report)
    if report.total == 0:
        return fact
    return FactPreference.model_validate(
        {
            **fact.model_dump(),
            "text": text,
            "tags": tags,
            "redaction_count": fact.redaction_count + report.total,
        }
    )


def sanitize_episode(episode: RedactedEpisode) -> RedactedEpisode:
    assert_no_blanket_approval(
        episode.summary, *episode.situation_tags, *episode.tags
    )
    summary, report = scrub_text(episode.summary)
    situation_tags, tag_report = scrub_lines(list(episode.situation_tags))
    tags, more_tags = scrub_lines(list(episode.tags))
    report = report.merged(tag_report).merged(more_tags)
    if report.total == 0:
        return episode
    return RedactedEpisode.model_validate(
        {
            **episode.model_dump(),
            "summary": summary,
            "situation_tags": situation_tags,
            "tags": tags,
            "redaction_count": episode.redaction_count + report.total,
        }
    )


def sanitize_procedure(
    procedure: ParameterizedProcedure,
) -> tuple[ParameterizedProcedure, ScrubReport]:
    texts = _procedure_texts(procedure)
    assert_no_blanket_approval(*texts)
    report = ScrubReport.empty()

    def text(value: str) -> str:
        nonlocal report
        cleaned, item_report = scrub_text(value)
        report = report.merged(item_report)
        return cleaned

    def lines(values: Sequence[str]) -> list[str]:
        nonlocal report
        cleaned, item_report = scrub_lines(list(values))
        report = report.merged(item_report)
        return cleaned

    parameters = [
        ProcedureParameter.model_validate(
            {
                **parameter.model_dump(),
                "description": text(parameter.description),
                "default": text(parameter.default) if parameter.default else None,
            }
        )
        for parameter in procedure.parameters
    ]
    preconditions = [
        _sanitize_precondition(item, text) for item in procedure.preconditions
    ]
    subgoals = [_sanitize_subgoal(item, text) for item in procedure.subgoals]
    transitions = [
        ProcedureTransition.model_validate(
            {**item.model_dump(), "description": text(item.description)}
        )
        for item in procedure.expected_transitions
    ]
    branches = [_sanitize_branch(item, text) for item in procedure.recovery_branches]
    revision = ParameterizedProcedure.model_validate(
        {
            **procedure.model_dump(),
            "name": text(procedure.name),
            "description": text(procedure.description),
            "tags": lines(procedure.tags),
            "parameters": parameters,
            "preconditions": preconditions,
            "subgoals": subgoals,
            "expected_transitions": transitions,
            "recovery_branches": branches,
            "redaction_count": procedure.redaction_count + report.total,
        }
    )
    return revision, report


def sanitize_candidate(candidate: ProcedureCandidate) -> tuple[ProcedureCandidate, ScrubReport]:
    texts = _candidate_texts(candidate)
    assert_no_blanket_approval(*texts)
    report = ScrubReport.empty()

    def text(value: str) -> str:
        nonlocal report
        cleaned, item_report = scrub_text(value)
        report = report.merged(item_report)
        return cleaned

    parameters = [
        ProcedureParameter.model_validate(
            {
                **parameter.model_dump(),
                "description": text(parameter.description),
                "default": text(parameter.default) if parameter.default else None,
            }
        )
        for parameter in candidate.parameters
    ]
    revision = ProcedureCandidate.model_validate(
        {
            **candidate.model_dump(),
            "name": text(candidate.name),
            "description": text(candidate.description),
            "tags": [text(tag) for tag in candidate.tags],
            "parameters": parameters,
            "preconditions": [
                _sanitize_precondition(item, text) for item in candidate.preconditions
            ],
            "subgoals": [
                _sanitize_subgoal(item, text) for item in candidate.subgoals
            ],
            "expected_transitions": [
                ProcedureTransition.model_validate(
                    {**item.model_dump(), "description": text(item.description)}
                )
                for item in candidate.expected_transitions
            ],
            "recovery_branches": [
                _sanitize_branch(item, text) for item in candidate.recovery_branches
            ],
        }
    )
    return revision, report


def sanitize_working_state(state: WorkingState) -> WorkingState:
    assert_no_blanket_approval(
        state.goal_summary,
        *state.constraints,
        *state.progress,
        *state.open_questions,
    )
    goal_summary, report = scrub_text(state.goal_summary)
    constraints, constraint_report = scrub_lines(list(state.constraints))
    progress, progress_report = scrub_lines(list(state.progress))
    questions, question_report = scrub_lines(list(state.open_questions))
    merged = (
        report.merged(constraint_report)
        .merged(progress_report)
        .merged(question_report)
    )
    if merged.total == 0:
        return state
    return WorkingState.model_validate(
        {
            **state.model_dump(),
            "goal_summary": goal_summary,
            "constraints": constraints,
            "progress": progress,
            "open_questions": questions,
        }
    )


def sanitize_evidence(evidence: VerifiedRunEvidence) -> tuple[VerifiedRunEvidence, ScrubReport]:
    assert_no_blanket_approval(
        evidence.goal_summary,
        evidence.success_description,
        evidence.redacted_summary,
        *evidence.situation_tags,
    )
    goal_summary, report = scrub_text(evidence.goal_summary)
    success, success_report = scrub_text(evidence.success_description)
    summary, summary_report = scrub_text(evidence.redacted_summary)
    tags, tag_report = scrub_lines(list(evidence.situation_tags))
    report = report.merged(success_report).merged(summary_report).merged(tag_report)
    if report.total == 0:
        return evidence, report
    return (
        VerifiedRunEvidence.model_validate(
            {
                **evidence.model_dump(),
                "goal_summary": goal_summary,
                "success_description": success,
                "redacted_summary": summary,
                "situation_tags": tags,
            }
        ),
        report,
    )


def sanitize_demonstration(
    demonstration: UserDemonstration,
) -> tuple[UserDemonstration, ScrubReport]:
    assert_no_blanket_approval(
        demonstration.redacted_summary,
        *demonstration.redacted_steps,
        *demonstration.situation_tags,
    )
    steps, report = scrub_lines(list(demonstration.redacted_steps))
    summary, summary_report = scrub_text(demonstration.redacted_summary)
    tags, tag_report = scrub_lines(list(demonstration.situation_tags))
    report = report.merged(summary_report).merged(tag_report)
    if report.total == 0:
        return demonstration, report
    return (
        UserDemonstration.model_validate(
            {
                **demonstration.model_dump(),
                "redacted_steps": steps,
                "redacted_summary": summary,
                "situation_tags": tags,
            }
        ),
        report,
    )


def _sanitize_precondition(
    item: ProcedurePrecondition, scrub: Callable[[str], str]
) -> ProcedurePrecondition:
    return ProcedurePrecondition.model_validate(
        {
            **item.model_dump(),
            "description": scrub(item.description),
            "text_template": scrub(item.text_template),
        }
    )


def _sanitize_subgoal(
    item: ProcedureSubgoal, scrub: Callable[[str], str]
) -> ProcedureSubgoal:
    action = item.action.model_dump()
    action["name_template"] = scrub(item.action.name_template)
    return ProcedureSubgoal.model_validate(
        {
            **item.model_dump(),
            "description": scrub(item.description),
            "action": action,
            "preconditions": [
                _sanitize_precondition(precondition, scrub)
                for precondition in item.preconditions
            ],
            "expected_transition": {
                **item.expected_transition.model_dump(),
                "description": scrub(item.expected_transition.description),
            },
            "recovery": [_sanitize_branch(branch, scrub) for branch in item.recovery],
        }
    )


def _sanitize_branch(
    item: RecoveryBranch, scrub: Callable[[str], str]
) -> RecoveryBranch:
    return RecoveryBranch.model_validate(
        {
            **item.model_dump(),
            "trigger": scrub(item.trigger),
            "action_description": scrub(item.action_description),
        }
    )


def _procedure_texts(procedure: ParameterizedProcedure) -> list[str]:
    texts: list[str] = [procedure.name, procedure.description, *procedure.tags]
    for parameter in procedure.parameters:
        texts.append(parameter.description)
        if parameter.default:
            texts.append(parameter.default)
    texts.extend(_precondition_texts(procedure.preconditions))
    for subgoal in procedure.subgoals:
        texts.append(subgoal.description)
        texts.append(subgoal.action.name_template)
        texts.extend(_precondition_texts(subgoal.preconditions))
        texts.append(subgoal.expected_transition.description)
        for branch in subgoal.recovery:
            texts.extend([branch.trigger, branch.action_description])
    for transition in procedure.expected_transitions:
        texts.append(transition.description)
    for branch in procedure.recovery_branches:
        texts.extend([branch.trigger, branch.action_description])
    return texts


def _candidate_texts(candidate: ProcedureCandidate) -> list[str]:
    texts: list[str] = [candidate.name, candidate.description, *candidate.tags]
    for parameter in candidate.parameters:
        texts.append(parameter.description)
        if parameter.default:
            texts.append(parameter.default)
    texts.extend(_precondition_texts(candidate.preconditions))
    for subgoal in candidate.subgoals:
        texts.append(subgoal.description)
        texts.append(subgoal.action.name_template)
        texts.extend(_precondition_texts(subgoal.preconditions))
        texts.append(subgoal.expected_transition.description)
        for branch in subgoal.recovery:
            texts.extend([branch.trigger, branch.action_description])
    for transition in candidate.expected_transitions:
        texts.append(transition.description)
    for branch in candidate.recovery_branches:
        texts.extend([branch.trigger, branch.action_description])
    return texts


def _precondition_texts(items: Sequence[ProcedurePrecondition]) -> list[str]:
    texts: list[str] = []
    for item in items:
        texts.extend([item.description, item.text_template])
    return texts


__all__ = [
    "sanitize_candidate",
    "sanitize_demonstration",
    "sanitize_episode",
    "sanitize_evidence",
    "sanitize_fact",
    "sanitize_procedure",
    "sanitize_working_state",
]
