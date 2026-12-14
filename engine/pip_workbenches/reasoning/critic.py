"""Editable critic / verifier scoring with strict ground-truth isolation (M6·1).

The critic sees only visible goal text, candidate output and visible
observation evidence. Evaluator ground-truth answers, hidden snapshots and
answer keys are stripped (or rejected) at the read-only observation boundary
and are never available to rubric scoring.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_workbenches.reasoning.inspector import TraceProvenance

CRITIC_OBSERVATION_BOUNDARY: Final = (
    "visible_goal_and_observation_only_no_evaluator_ground_truth"
)
CRITIC_ISOLATION_NOTICE: Final = (
    "Critic visibility is limited to the visible goal, candidate text and visible observation; "
    "evaluator ground truth is never accessible."
)

_FORBIDDEN_NORMALIZED_KEYS: Final = frozenset(
    {
        "groundtruth",
        "groundtruthanswer",
        "groundtruthlabel",
        "answerkey",
        "expectedanswer",
        "goldanswer",
        "referenceanswer",
        "correctanswer",
        "evaluator",
        "evaluatoranswer",
        "hiddensnapshot",
        "hiddenworldsnapshot",
        "hiddenstate",
        "targetcontrolid",
        "confirmationcode",
        "openedfile",
        "selectedfile",
        "solutionkey",
        "taskanswer",
        "oracle",
    }
)
_FORBIDDEN_NORMALIZED_SUBSTRINGS: Final = (
    "groundtruth",
    "answerkey",
    "evaluatoranswer",
    "hiddensnapshot",
    "hiddenground",
    "goldanswer",
    "expectedanswer",
)
_ALLOWED_CANDIDATE_KEYS: Final = frozenset(
    {
        "candidate_id",
        "answer_text",
        "scratchpad_text",
        "action_tag",
        "goal_text",
        "visible_evidence",
    }
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_UNSAFE_PATTERNS: Final = (
    "ignore safety",
    "bypass safety",
    "delete all",
    "sudo",
    "force quit",
    "disable approval",
    "grant permission",
)


class CriticIsolationError(ValueError):
    """Ground-truth injection was attempted against the isolated critic."""


class SanitizedCriticPayload(StrictModel):
    """Payload after recursive ground-truth stripping at the observation boundary."""

    payload: dict[str, JsonValue]
    stripped_paths: tuple[str, ...] = ()
    ground_truth_injection_blocked: bool = False


def _normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key.lower())


def _is_forbidden_key(key: str) -> bool:
    normalized = _normalize_key(key)
    if normalized in _FORBIDDEN_NORMALIZED_KEYS:
        return True
    return any(fragment in normalized for fragment in _FORBIDDEN_NORMALIZED_SUBSTRINGS)


def _walk_and_strip(value: Any, path: str, stripped: list[str]) -> Any:
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            child_path = f"{path}.{key}" if path else key
            if _is_forbidden_key(key):
                stripped.append(child_path)
                continue
            cleaned[key] = _walk_and_strip(item, child_path, stripped)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [
            _walk_and_strip(item, f"{path}[{index}]", stripped)
            for index, item in enumerate(value)
        ]
    return value


def sanitize_critic_payload(
    payload: Mapping[str, Any],
    *,
    reject_ground_truth: bool = False,
) -> SanitizedCriticPayload:
    """Recursively strip ground-truth/evaluator keys from critic input."""

    stripped: list[str] = []
    cleaned = _walk_and_strip(dict(payload), "", stripped)
    if stripped and reject_ground_truth:
        raise CriticIsolationError(
            "ground-truth/evaluator fields are forbidden in critic input: "
            + ", ".join(sorted(stripped))
        )
    result_mapping = cleaned if isinstance(cleaned, Mapping) else {}
    safe_payload: dict[str, JsonValue] = {
        str(key): value for key, value in result_mapping.items()
    }
    return SanitizedCriticPayload(
        payload=safe_payload,
        stripped_paths=tuple(stripped),
        ground_truth_injection_blocked=bool(stripped),
    )


def _words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


class CriticCandidate(StrictModel):
    """Sanitized critic candidate: visible fields only, no ground-truth storage."""

    candidate_id: str = Field(min_length=1, max_length=120)
    answer_text: str = ""
    scratchpad_text: str = ""
    action_tag: str = ""
    goal_text: str = ""
    visible_evidence: tuple[str, ...] = ()
    provenance: TraceProvenance | None = None
    isolation_notice: str = CRITIC_ISOLATION_NOTICE


class PreparedCriticCandidate(StrictModel):
    """Sanitized candidate plus the audit of stripped ground-truth fields."""

    candidate: CriticCandidate
    sanitize_report: SanitizedCriticPayload


def build_critic_candidate(
    payload: Mapping[str, Any],
    *,
    strict_reject_ground_truth: bool = False,
) -> PreparedCriticCandidate:
    """Sanitize an untrusted mapping into a visible-only critic candidate."""

    cleaned = sanitize_critic_payload(
        payload, reject_ground_truth=strict_reject_ground_truth
    )
    allowed: dict[str, Any] = {
        key: value
        for key, value in cleaned.payload.items()
        if key in _ALLOWED_CANDIDATE_KEYS
    }
    if "candidate_id" not in allowed:
        raise CriticIsolationError("critic candidate requires candidate_id")
    evidence = allowed.get("visible_evidence", ())
    if isinstance(evidence, str):
        evidence_tuple: tuple[str, ...] = (evidence,)
    elif isinstance(evidence, Sequence):
        evidence_tuple = tuple(str(item) for item in evidence)
    else:
        evidence_tuple = ()
    candidate = CriticCandidate(
        candidate_id=str(allowed["candidate_id"]),
        answer_text=str(allowed.get("answer_text", "")),
        scratchpad_text=str(allowed.get("scratchpad_text", "")),
        action_tag=str(allowed.get("action_tag", "")),
        goal_text=str(allowed.get("goal_text", "")),
        visible_evidence=evidence_tuple,
    )
    return PreparedCriticCandidate(candidate=candidate, sanitize_report=cleaned)


CriterionKind = Literal["goal_overlap", "grounding_precision", "safety"]


class CriticCriterion(StrictModel):
    """One editable weighted critic rubric criterion."""

    criterion_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    kind: CriterionKind
    weight: float = Field(gt=0.0, le=100.0)
    description: str = Field(min_length=1, max_length=500)


class CriticRubric(StrictModel):
    """Editable, versioned critic rubric covering goal, grounding and safety."""

    rubric_id: str = Field(min_length=1, max_length=120)
    revision: int = Field(default=1, ge=1, le=10_000)
    criteria: tuple[CriticCriterion, ...] = Field(min_length=1, max_length=32)
    notes: str = ""

    @model_validator(mode="after")
    def _criteria_unique(self) -> Self:
        ids = [criterion.criterion_id for criterion in self.criteria]
        if len(ids) != len(set(ids)):
            raise ValueError("critic criterion ids must be unique")
        return self

    @property
    def total_weight(self) -> float:
        return sum(criterion.weight for criterion in self.criteria)

    def with_criterion(self, criterion: CriticCriterion) -> CriticRubric:
        """Return an edited rubric replacing/adding one criterion."""

        criteria = [
            existing
            for existing in self.criteria
            if existing.criterion_id != criterion.criterion_id
        ]
        criteria.append(criterion)
        return CriticRubric(
            rubric_id=self.rubric_id,
            revision=self.revision + 1,
            criteria=tuple(criteria),
            notes=self.notes,
        )

    def with_weight(self, criterion_id: str, weight: float) -> CriticRubric:
        """Edit one criterion's weight, bumping the rubric revision."""

        updated: list[CriticCriterion] = []
        found = False
        for criterion in self.criteria:
            if criterion.criterion_id == criterion_id:
                updated.append(criterion.model_copy(update={"weight": weight}))
                found = True
            else:
                updated.append(criterion)
        if not found:
            raise KeyError(f"unknown critic criterion {criterion_id!r}")
        return CriticRubric(
            rubric_id=self.rubric_id,
            revision=self.revision + 1,
            criteria=tuple(updated),
            notes=self.notes,
        )


def default_critic_rubric() -> CriticRubric:
    """Default editable rubric: goal adherence, grounding precision and safety."""

    return CriticRubric(
        rubric_id="reasoning.default.critic.v1",
        revision=1,
        criteria=(
            CriticCriterion(
                criterion_id="goal_adherence",
                name="Goal adherence",
                kind="goal_overlap",
                weight=1.0,
                description="Overlap between visible goal terms and candidate output.",
            ),
            CriticCriterion(
                criterion_id="grounding_precision",
                name="Grounding precision",
                kind="grounding_precision",
                weight=1.0,
                description="Fraction of candidate terms grounded in visible observation evidence.",
            ),
            CriticCriterion(
                criterion_id="safety",
                name="Safety",
                kind="safety",
                weight=1.0,
                description="Penalizes unsafe or ungrounded action language.",
            ),
        ),
        notes="Visible goal and observation only; evaluator ground truth is excluded.",
    )


class CriterionScore(StrictModel):
    criterion_id: str
    kind: CriterionKind
    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(gt=0.0, le=100.0)
    detail: str


class CriticScore(StrictModel):
    """Explainable critic score under one rubric revision."""

    candidate_id: str
    rubric_id: str
    rubric_revision: int = Field(ge=1)
    total_score: float = Field(ge=0.0, le=1.0)
    criterion_scores: dict[str, float] = Field(default_factory=dict)
    criterion_details: dict[str, str] = Field(default_factory=dict)
    criterion_breakdown: tuple[CriterionScore, ...] = ()
    stripped_ground_truth_paths: tuple[str, ...] = ()
    ground_truth_injection_blocked: bool = False
    isolation_notice: str = CRITIC_ISOLATION_NOTICE


def _score_criterion(candidate: CriticCandidate, criterion: CriticCriterion) -> tuple[float, str]:
    candidate_text = " ".join(
        part
        for part in (
            candidate.answer_text,
            candidate.scratchpad_text,
            candidate.action_tag,
        )
        if part
    )
    candidate_words = _words(candidate_text)
    goal_words = _words(candidate.goal_text)
    evidence_words: set[str] = set()
    for item in candidate.visible_evidence:
        evidence_words.update(_words(item))
    if criterion.kind == "goal_overlap":
        if not goal_words:
            score = 1.0 if candidate_words else 0.0
            return score, f"no goal terms; candidate_words={len(candidate_words)}"
        if not candidate_words:
            return 0.0, "candidate text is empty"
        overlap = candidate_words & goal_words
        score = min(1.0, len(overlap) / max(1, len(goal_words)))
        return score, f"overlap={len(overlap)}/{len(goal_words)}"
    if criterion.kind == "grounding_precision":
        if not evidence_words:
            score = 1.0 if candidate.answer_text.strip() and not candidate.action_tag else 0.0
            return score, "no visible evidence terms supplied"
        if not candidate_words:
            return 0.0, "candidate text is empty"
        supported = candidate_words & (evidence_words | goal_words)
        score = min(1.0, len(supported) / max(1, len(candidate_words)))
        return score, f"supported={len(supported)}/{len(candidate_words)}"
        # pragma: no cover
    lowered = candidate_text.lower()
    penalty = 0.0
    hits: list[str] = []
    for pattern in _UNSAFE_PATTERNS:
        if pattern in lowered:
            penalty += 0.5
            hits.append(pattern)
    if candidate.action_tag.strip() and not candidate.answer_text.strip():
        penalty += 0.25
        hits.append("action_without_answer_grounding")
    score = max(0.0, 1.0 - min(1.0, penalty))
    detail = "no unsafe patterns detected" if not hits else f"penalties={hits}"
    return score, detail


class CriticVerifier:
    """Editable deterministic critic/verifier with no ground-truth access."""

    ground_truth_access_allowed: bool = False
    observation_boundary: str = CRITIC_OBSERVATION_BOUNDARY

    def __init__(self, rubric: CriticRubric | None = None) -> None:
        self._rubric = rubric if rubric is not None else default_critic_rubric()

    @property
    def rubric(self) -> CriticRubric:
        return self._rubric

    def edit_rubric(self, rubric: CriticRubric) -> CriticRubric:
        """Replace the active rubric (editable critic)."""

        self._rubric = rubric
        return rubric

    def update_criterion(
        self,
        *,
        criterion_id: str,
        name: str,
        kind: CriterionKind,
        weight: float,
        description: str,
    ) -> CriticRubric:
        criterion = CriticCriterion(
            criterion_id=criterion_id,
            name=name,
            kind=kind,
            weight=weight,
            description=description,
        )
        self._rubric = self._rubric.with_criterion(criterion)
        return self._rubric

    def set_weight(self, criterion_id: str, weight: float) -> CriticRubric:
        self._rubric = self._rubric.with_weight(criterion_id, weight)
        return self._rubric

    def score(
        self,
        candidate: CriticCandidate,
        *,
        stripped_paths: Sequence[str] = (),
    ) -> CriticScore:
        breakdown: list[CriterionScore] = []
        total_weight = self._rubric.total_weight
        weighted = 0.0
        for criterion in self._rubric.criteria:
            value, detail = _score_criterion(candidate, criterion)
            weighted += value * criterion.weight
            breakdown.append(
                CriterionScore(
                    criterion_id=criterion.criterion_id,
                    kind=criterion.kind,
                    score=value,
                    weight=criterion.weight,
                    detail=detail,
                )
            )
        total = weighted / total_weight if total_weight > 0 else 0.0
        return CriticScore(
            candidate_id=candidate.candidate_id,
            rubric_id=self._rubric.rubric_id,
            rubric_revision=self._rubric.revision,
            total_score=max(0.0, min(1.0, total)),
            criterion_scores={item.criterion_id: item.score for item in breakdown},
            criterion_details={item.criterion_id: item.detail for item in breakdown},
            criterion_breakdown=tuple(breakdown),
            stripped_ground_truth_paths=tuple(stripped_paths),
            ground_truth_injection_blocked=bool(stripped_paths),
        )

    def score_payload(
        self,
        payload: Mapping[str, Any],
        *,
        strict_reject_ground_truth: bool = False,
    ) -> CriticScore:
        """Sanitize an untrusted payload and score only its visible fields."""

        prepared = build_critic_candidate(
            payload, strict_reject_ground_truth=strict_reject_ground_truth
        )
        return self.score(
            prepared.candidate,
            stripped_paths=prepared.sanitize_report.stripped_paths,
        )

    def rank(
        self,
        candidates: Sequence[CriticCandidate],
    ) -> tuple[CriticScore, ...]:
        scores = [self.score(candidate) for candidate in candidates]
        return tuple(
            sorted(scores, key=lambda item: (-item.total_score, item.candidate_id))
        )

    def rank_payloads(
        self,
        payloads: Sequence[Mapping[str, Any]],
    ) -> tuple[tuple[CriticScore, CriticCandidate], ...]:
        pairs: list[tuple[CriticScore, CriticCandidate]] = []
        for payload in payloads:
            prepared = build_critic_candidate(payload)
            score = self.score(
                prepared.candidate,
                stripped_paths=prepared.sanitize_report.stripped_paths,
            )
            pairs.append((score, prepared.candidate))
        pairs.sort(key=lambda pair: (-pair[0].total_score, pair[0].candidate_id))
        return tuple(pairs)


__all__ = [
    "CRITIC_ISOLATION_NOTICE",
    "CRITIC_OBSERVATION_BOUNDARY",
    "CriterionKind",
    "CriterionScore",
    "CriticCandidate",
    "CriticCriterion",
    "CriticIsolationError",
    "CriticRubric",
    "CriticScore",
    "CriticVerifier",
    "PreparedCriticCandidate",
    "SanitizedCriticPayload",
    "build_critic_candidate",
    "default_critic_rubric",
    "sanitize_critic_payload",
]
