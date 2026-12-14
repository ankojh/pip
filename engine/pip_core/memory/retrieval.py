"""Scope/freshness/applicability retrieval with live precondition verification.

Ordering is strict and observable:

1. **Scope** - global, active profile or active run only.
2. **Freshness** - an elapsed TTL excludes the item before it can consume budget.
3. **Quarantine** - quarantined/needs-review procedures are never shortcuts.
4. **Applicability** - every required visual/AX/window precondition is checked
   against the live observation *before ranking*. A failed check is recorded
   against the procedure version; consecutive failures automatically move it to
   ``needs_review`` at the profile threshold.
5. **Ranking** - deterministic keyword/provenance/recency score.
6. **Token budget** - exact rendered token cost; an item that does not fit is
   excluded with ``token_budget_exceeded`` rather than silently truncated.

The returned trace names every included item, every excluded item with its
reason, every precondition check and the exact token totals.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from pip_core.memory.models import (
    FactPreference,
    MemoryItem,
    MemoryLayer,
    MemoryProfileConfig,
    MemoryProvenance,
    MemoryScope,
    ParameterizedProcedure,
    PreconditionCheck,
    PreconditionKind,
    ProcedurePrecondition,
    ProcedureSubgoal,
    ProcedureVerification,
    QuarantineState,
    RedactedEpisode,
    normalize_provenance,
)
from pip_core.memory.redaction import scrub_text
from pip_core.memory.store import MemoryStore, tokenize_terms
from pip_core.operator.context import MemoryInput
from pip_core.operator.ledger import estimate_tokens
from pip_core.schemas import StrictModel, TrustLabel
from pip_core.store.redaction import canonical_json

_TEMPLATE_PARAMETER = re.compile(r"\{([a-z][a-z0-9_]{0,31})\}")


class LiveAXElement(StrictModel):
    """One operator-visible AX node used for live precondition matching."""

    identifier: str = Field(min_length=1, max_length=64)
    role: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=0, max_length=300)
    visible: bool = True
    enabled: bool = True


class LiveObservationView(StrictModel):
    """The screen-first view retrieval verifies preconditions against.

    It carries only values an operator can actually observe: a scoped window
    title, visible AX elements and OCR text. It has no hidden control id,
    answer key or evaluator state, and no coordinate of any kind is required.
    """

    observation_id: str = Field(min_length=1, max_length=64)
    window_title: str | None = Field(default=None, max_length=300)
    ax_elements: list[LiveAXElement] = Field(default_factory=list, max_length=4096)
    ocr_texts: list[str] = Field(default_factory=list, max_length=2048)

    def visible_ax_elements(self) -> list[LiveAXElement]:
        return [element for element in self.ax_elements if element.visible]

    def visible_text(self) -> str:
        """Every visible AX name plus OCR text, for visual-text matching."""

        parts = [element.name for element in self.visible_ax_elements() if element.name]
        parts.extend(self.ocr_texts)
        return "\n".join(parts)

    def find_ax(self, role: str | None, name: str) -> LiveAXElement | None:
        """First visible element whose role and name match ``role``/``name``."""

        wanted = name.casefold()
        wanted_role = role.casefold() if role else None
        for element in self.visible_ax_elements():
            if wanted_role is not None and element.role.casefold() != wanted_role:
                continue
            if wanted and wanted in element.name.casefold():
                return element
        return None


def render_template(template: str, parameters: dict[str, str]) -> str | None:
    """Bind ``{name}`` placeholders; return ``None`` when a value is missing."""

    missing = [
        name for name in _TEMPLATE_PARAMETER.findall(template) if name not in parameters
    ]
    if missing:
        return None

    def substitute(match: re.Match[str]) -> str:
        return parameters[match.group(1)]

    return _TEMPLATE_PARAMETER.sub(substitute, template)


class RetrievalExcludedReason(StrEnum):
    """The complete exclusion taxonomy for one retrieval candidate."""

    OUT_OF_SCOPE = "out_of_scope"
    STALE_TTL = "stale_ttl"
    QUARANTINED = "quarantined"
    PRECONDITION_FAILED = "precondition_failed"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"


class RetrievalExcluded(StrictModel):
    """One excluded candidate with an explicit, machine-readable reason."""

    memory_id: str = Field(min_length=1, max_length=64)
    layer: MemoryLayer
    reason: RetrievalExcludedReason
    detail: str = Field(default="", max_length=400)
    token_cost: int = Field(default=0, ge=0)


class QuarantineAction(StrictModel):
    """Automatic quarantine state change caused by this retrieval."""

    procedure_id: str = Field(min_length=1, max_length=64)
    previous_state: QuarantineState
    new_state: QuarantineState
    consecutive_mismatches: int = Field(ge=0)
    threshold: int = Field(ge=1)
    reason: str = Field(default="precondition_mismatch", max_length=200)


class RetrievalQuery(StrictModel):
    """One retrieval request.

    The goal text is used for ranking only; the trace records its hash, not the
    text, so a goal containing personal data is not copied into UI telemetry.
    """

    query_id: str = Field(min_length=1, max_length=64)
    goal_text: str = Field(min_length=1, max_length=4000)
    run_id: str = Field(min_length=1, max_length=64)
    profile_id: str | None = Field(default=None, max_length=64)
    now_ms: int = Field(ge=0)
    token_budget: int = Field(ge=1, le=1_000_000)
    parameters: dict[str, str] = Field(default_factory=dict, max_length=32)
    layers: list[MemoryLayer] = Field(
        default_factory=lambda: [
            MemoryLayer.FACT_PREFERENCE,
            MemoryLayer.REDACTED_EPISODE,
            MemoryLayer.PARAMETERIZED_PROCEDURE,
        ],
        min_length=1,
        max_length=3,
    )
    record_mismatches: bool = True

    @model_validator(mode="after")
    def _query_is_retrievable(self) -> RetrievalQuery:
        if MemoryLayer.WORKING_STATE in self.layers:
            raise ValueError("working state is never a long-term retrieval candidate")
        if len(set(self.layers)) != len(self.layers):
            raise ValueError("retrieval layers must be unique")
        for name, value in self.parameters.items():
            if _TEMPLATE_PARAMETER.fullmatch("{" + name + "}") is None:
                raise ValueError(f"invalid retrieval parameter name {name!r}")
            if len(value) > 1000:
                raise ValueError(f"retrieval parameter {name!r} is too long")
        return self

    def goal_hash(self) -> str:
        return hashlib.sha256(self.goal_text.encode("utf-8")).hexdigest()


class RetrievedMemory(StrictModel):
    """One included memory item with its exact rendered cost and authority flags."""

    memory_id: str = Field(min_length=1, max_length=64)
    layer: MemoryLayer
    provenance: MemoryProvenance
    scope: MemoryScope
    text: str = Field(min_length=1, max_length=8000)
    token_cost: int = Field(ge=1, le=1_000_000)
    rank_score: float = Field(ge=0.0, le=10.0)
    trust_label: Literal[TrustLabel.MEMORY] = TrustLabel.MEMORY
    authority: Literal["none"] = "none"
    may_grant_approval: Literal[False] = False
    may_widen_scope: Literal[False] = False
    may_rewrite_policy: Literal[False] = False
    procedure: ParameterizedProcedure | None = None

    @model_validator(mode="after")
    def _procedure_matches_layer(self) -> RetrievedMemory:
        if (self.layer is MemoryLayer.PARAMETERIZED_PROCEDURE) != (
            self.procedure is not None
        ):
            raise ValueError(
                "only a parameterized-procedure item may embed a procedure"
            )
        return self


class ProcedureShortcut(StrictModel):
    """A verified procedure plus the parameters bound to the live goal."""

    procedure: ParameterizedProcedure
    parameters: dict[str, str] = Field(default_factory=dict, max_length=32)
    initial_verification: ProcedureVerification

    @model_validator(mode="after")
    def _initial_verification_matches(self) -> ProcedureShortcut:
        if self.initial_verification.procedure_id != self.procedure.memory_id:
            raise ValueError("initial verification names a different procedure")
        if not self.initial_verification.satisfied:
            raise ValueError("a shortcut cannot start from failed preconditions")
        return self

    def verify_subgoal(
        self, subgoal: ProcedureSubgoal, view: LiveObservationView
    ) -> ProcedureVerification | None:
        """Verify a subgoal's own preconditions against the freshest frame."""

        return verify_preconditions(
            procedure_id=self.procedure.memory_id,
            procedure_version=self.procedure.procedure_version,
            preconditions=subgoal.preconditions,
            parameters=self.parameters,
            view=view,
        )


class RetrievalTrace(StrictModel):
    """Everything retrieval included, excluded, checked and charged."""

    trace_id: str = Field(min_length=1, max_length=64)
    query_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    profile_id: str | None = Field(default=None, max_length=64)
    goal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    now_ms: int = Field(ge=0)
    included_items: list[RetrievedMemory] = Field(default_factory=list, max_length=10_000)
    excluded_items: list[RetrievalExcluded] = Field(default_factory=list, max_length=10_000)
    precondition_checks: list[ProcedureVerification] = Field(
        default_factory=list, max_length=10_000
    )
    quarantine_actions: list[QuarantineAction] = Field(
        default_factory=list, max_length=10_000
    )
    token_cost: int = Field(ge=0)
    token_budget: int = Field(ge=1)
    profile_config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    live_preconditions_required: Literal[True] = True

    @model_validator(mode="after")
    def _totals_match_items(self) -> RetrievalTrace:
        expected = sum(item.token_cost for item in self.included_items)
        if self.token_cost != expected:
            raise ValueError(
                f"token_cost {self.token_cost} does not match included items ({expected})"
            )
        if self.token_cost > self.token_budget:
            raise ValueError("retrieval trace exceeds its token budget")
        included = [item.memory_id for item in self.included_items]
        excluded = [item.memory_id for item in self.excluded_items]
        if len(included) != len(set(included)):
            raise ValueError("duplicate included memory id")
        if set(included) & set(excluded):
            raise ValueError("an item cannot be both included and excluded")
        return self


class RetrievalResult(StrictModel):
    """One trace plus the verified procedure shortcuts it permits."""

    trace: RetrievalTrace
    shortcuts: list[ProcedureShortcut] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def _shortcuts_are_included(self) -> RetrievalResult:
        included = {
            item.memory_id
            for item in self.trace.included_items
            if item.layer is MemoryLayer.PARAMETERIZED_PROCEDURE
        }
        if not {item.procedure.memory_id for item in self.shortcuts} <= included:
            raise ValueError("a shortcut must come from an included procedure")
        return self

    def context_memories(self) -> list[MemoryInput]:
        """Convert included items into non-authoritative operator memory input.

        ``MemoryInput`` only models the two fact provenances. Episodes and
        procedures are deliberately downgraded to ``model_inferred`` here: the
        context assembler labels everything memory as non-authoritative anyway,
        and an episode/procedure is never a user confirmation.
        """

        memories: list[MemoryInput] = []
        for item in self.trace.included_items:
            provenance = (
                "user_confirmed"
                if item.provenance.value == MemoryProvenance.USER_CONFIRMED.value
                else "model_inferred"
            )
            memories.append(
                MemoryInput(
                    memory_id=item.memory_id,
                    text=item.text,
                    provenance=provenance,
                )
            )
        return memories


def verify_preconditions(
    *,
    procedure_id: str,
    procedure_version: int,
    preconditions: Sequence[ProcedurePrecondition],
    parameters: dict[str, str],
    view: LiveObservationView,
) -> ProcedureVerification | None:
    """Verify typed preconditions against one live observation.

    Returns ``None`` only when there is nothing to verify. The values recorded in
    the trace are scrubbed, so a goal parameter that happens to contain a secret
    cannot leak through a verification record.
    """

    checked: list[PreconditionCheck] = []
    missing: list[str] = []
    for raw in preconditions:
        rendered = render_template(raw.text_template, parameters)
        if rendered is None:
            if not raw.required:
                continue
            names = _TEMPLATE_PARAMETER.findall(raw.text_template)
            missing.extend(name for name in names if name not in parameters)
            expected = scrub_text(raw.text_template)[0]
            checked.append(
                PreconditionCheck(
                    procedure_id=procedure_id,
                    precondition_id=raw.precondition_id,
                    kind=raw.kind,
                    satisfied=False,
                    expected=expected[:300],
                    observed="missing parameter",
                )
            )
            continue
        satisfied, observed = _check_precondition(raw.kind, raw.role, rendered, view)
        expected_clean = scrub_text(rendered)[0][:300]
        observed_clean = scrub_text(observed)[0][:300]
        checked.append(
            PreconditionCheck(
                procedure_id=procedure_id,
                precondition_id=raw.precondition_id,
                kind=raw.kind,
                satisfied=satisfied or not raw.required,
                expected=expected_clean,
                observed=observed_clean,
            )
        )
    if not checked:
        return None
    unique_missing = sorted(set(missing))
    return ProcedureVerification(
        procedure_id=procedure_id,
        procedure_version=procedure_version,
        checks=checked,
        missing_parameters=unique_missing,
        satisfied=all(check.satisfied for check in checked) and not unique_missing,
    )


class MemoryRetrievalEngine:
    """Deterministic, scope-first retrieval with live precondition verification."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        profile: MemoryProfileConfig | None = None,
    ) -> None:
        self._store = store
        self._profile = profile or store.profile

    @property
    def profile(self) -> MemoryProfileConfig:
        return self._profile

    def retrieve(
        self, query: RetrievalQuery, *, live_observation: LiveObservationView
    ) -> RetrievalResult:
        """Filter, verify, rank and budget one retrieval."""

        excluded: list[RetrievalExcluded] = []
        verification_by_id: dict[str, ProcedureVerification] = {}
        quarantine_actions: list[QuarantineAction] = []
        candidates: list[MemoryItem] = []
        effective_budget = min(
            query.token_budget, self._profile.max_retrieval_tokens
        )
        for item in self._store.list_all():
            if item.layer not in query.layers:
                continue
            reason = self._scope_or_freshness_reason(item, query)
            if reason is not None:
                excluded.append(reason)
                continue
            if isinstance(item, ParameterizedProcedure):
                if item.quarantine_state is not QuarantineState.ACTIVE:
                    excluded.append(
                        RetrievalExcluded(
                            memory_id=item.memory_id,
                            layer=item.layer,
                            reason=RetrievalExcludedReason.QUARANTINED,
                            detail=item.quarantine_state.value,
                        )
                    )
                    continue
                verification = verify_preconditions(
                    procedure_id=item.memory_id,
                    procedure_version=item.procedure_version,
                    preconditions=list(item.preconditions),
                    parameters=query.parameters,
                    view=live_observation,
                )
                if verification is None:  # pragma: no cover - model requires >=1
                    raise ValueError("procedure has no verifiable preconditions")
                verification_by_id[item.memory_id] = verification
                if verification.satisfied and query.record_mismatches:
                    self._store.record_precondition_check(
                        item.memory_id,
                        satisfied=True,
                        precondition_id=None,
                        observed_summary="retrieval live preconditions satisfied",
                        max_consecutive_mismatches=(
                            self._profile.max_consecutive_mismatches
                        ),
                        now_ms=query.now_ms,
                    )
                if not verification.satisfied:
                    failed = [
                        check for check in verification.checks if not check.satisfied
                    ]
                    detail = (
                        "missing parameters: " + ",".join(verification.missing_parameters)
                        if verification.missing_parameters
                        else "; ".join(
                            f"{check.precondition_id}: expected {check.expected!r}, "
                            f"observed {check.observed!r}"
                            for check in failed
                        )
                    )
                    excluded.append(
                        RetrievalExcluded(
                            memory_id=item.memory_id,
                            layer=item.layer,
                            reason=RetrievalExcludedReason.PRECONDITION_FAILED,
                            detail=detail[:400],
                        )
                    )
                    if query.record_mismatches and not verification.missing_parameters:
                        action = self._record_mismatch(
                            item,
                            failed[0].precondition_id,
                            failed[0].expected,
                            failed[0].observed,
                            query.now_ms,
                        )
                        if action is not None:
                            quarantine_actions.append(action)
                    continue
            candidates.append(item)

        ranked: list[tuple[float, MemoryItem]] = [
            (self._score(item, query), item) for item in candidates
        ]
        ranked.sort(
            key=lambda pair: (
                -pair[0],
                _LAYER_ORDER[pair[1].layer],
                pair[1].created_at_ms,
                pair[1].memory_id,
            )
        )
        included: list[RetrievedMemory] = []
        total = 0
        for score, item in ranked:
            rendered = render_memory_text(item)
            cost = estimate_tokens(rendered)
            if total + cost > effective_budget:
                excluded.append(
                    RetrievalExcluded(
                        memory_id=item.memory_id,
                        layer=item.layer,
                        reason=RetrievalExcludedReason.TOKEN_BUDGET_EXCEEDED,
                        detail=f"needs {cost} tokens; {effective_budget - total} remain",
                        token_cost=cost,
                    )
                )
                continue
            total += cost
            included.append(
                RetrievedMemory(
                    memory_id=item.memory_id,
                    layer=item.layer,
                    provenance=normalize_provenance(item.provenance),
                    scope=item.scope,
                    text=rendered,
                    token_cost=cost,
                    rank_score=round(score, 6),
                    procedure=item if isinstance(item, ParameterizedProcedure) else None,
                )
            )

        shortcuts = [
            ProcedureShortcut(
                procedure=item.procedure,
                parameters={
                    name: value
                    for name, value in query.parameters.items()
                    if _uses_parameter(item.procedure, name)
                },
                initial_verification=verification_by_id[item.memory_id],
            )
            for item in included
            if item.procedure is not None
        ]
        trace = RetrievalTrace(
            trace_id=_trace_id(query, included, excluded, quarantine_actions),
            query_id=query.query_id,
            run_id=query.run_id,
            profile_id=query.profile_id,
            goal_hash=query.goal_hash(),
            now_ms=query.now_ms,
            included_items=included,
            excluded_items=excluded,
            precondition_checks=sorted(
                verification_by_id.values(), key=lambda item: item.procedure_id
            ),
            quarantine_actions=quarantine_actions,
            token_cost=total,
            token_budget=effective_budget,
            profile_config_hash=self._profile.config_hash(),
        )
        return RetrievalResult(trace=trace, shortcuts=shortcuts)

    def verify_shortcut_step(
        self,
        shortcut: ProcedureShortcut,
        subgoal: ProcedureSubgoal,
        *,
        live_observation: LiveObservationView,
        now_ms: int,
        record: bool = True,
    ) -> tuple[ProcedureVerification | None, QuarantineAction | None]:
        """Verify a subgoal before its dispatch and record any mismatch."""

        verification = shortcut.verify_subgoal(subgoal, live_observation)
        if verification is None:
            return None, None
        if verification.satisfied:
            if record:
                self._store.record_precondition_check(
                    shortcut.procedure.memory_id,
                    satisfied=True,
                    observed_summary=f"subgoal {subgoal.subgoal_id} verified",
                    max_consecutive_mismatches=self._profile.max_consecutive_mismatches,
                    now_ms=now_ms,
                )
            return verification, None
        failed = [check for check in verification.checks if not check.satisfied]
        action = None
        if record and not verification.missing_parameters:
            action = self._record_mismatch(
                shortcut.procedure,
                failed[0].precondition_id,
                failed[0].expected,
                failed[0].observed,
                now_ms,
            )
        return verification, action

    # ---------------------------------------------------------------- internals

    def _scope_or_freshness_reason(
        self, item: MemoryItem, query: RetrievalQuery
    ) -> RetrievalExcluded | None:
        if item.scope is MemoryScope.GLOBAL:
            scoped = True
        elif item.scope is MemoryScope.PROFILE:
            scoped = query.profile_id is not None and item.scope_id == query.profile_id
        else:
            scoped = item.scope_id == query.run_id
        if not scoped:
            return RetrievalExcluded(
                memory_id=item.memory_id,
                layer=item.layer,
                reason=RetrievalExcludedReason.OUT_OF_SCOPE,
                detail=f"{item.scope.value}:{item.scope_id or ''}",
            )
        if item.is_expired(query.now_ms):
            return RetrievalExcluded(
                memory_id=item.memory_id,
                layer=item.layer,
                reason=RetrievalExcludedReason.STALE_TTL,
                detail=f"expired at {item.expires_at_ms}",
            )
        return None

    def _record_mismatch(
        self,
        procedure: ParameterizedProcedure,
        precondition_id: str | None,
        expected: str,
        observed: str,
        now_ms: int,
    ) -> QuarantineAction | None:
        previous = procedure.quarantine_state
        state, count = self._store.record_precondition_check(
            procedure.memory_id,
            satisfied=False,
            precondition_id=precondition_id,
            observed_summary=f"expected {expected!r}; observed {observed!r}"[:300],
            max_consecutive_mismatches=self._profile.max_consecutive_mismatches,
            now_ms=now_ms,
        )
        if state is previous:
            return None
        return QuarantineAction(
            procedure_id=procedure.memory_id,
            previous_state=previous,
            new_state=state,
            consecutive_mismatches=count,
            threshold=self._profile.max_consecutive_mismatches,
        )

    def _score(self, item: MemoryItem, query: RetrievalQuery) -> float:
        query_terms = set(tokenize_terms(query.goal_text))
        item_terms = set(self._store.index_terms(item.memory_id))
        overlap = (
            len(query_terms & item_terms) / len(query_terms) if query_terms else 0.0
        )
        provenance_bonus = (
            0.10
            if item.provenance.value == MemoryProvenance.USER_CONFIRMED.value
            else 0.0
        )
        if item.provenance.value in {
            MemoryProvenance.VERIFIED_RUN.value,
            MemoryProvenance.USER_DEMONSTRATION.value,
        }:
            provenance_bonus = 0.05
        layer_bonus = {
            MemoryLayer.PARAMETERIZED_PROCEDURE: 0.10,
            MemoryLayer.FACT_PREFERENCE: 0.06,
            MemoryLayer.REDACTED_EPISODE: 0.02,
        }[item.layer]
        age_ms = max(0, query.now_ms - item.created_at_ms)
        recency_bonus = 0.03 * max(
            0.0, 1.0 - min(age_ms / (365 * 24 * 60 * 60 * 1000), 1.0)
        )
        confidence_bonus = (
            item.confidence * 0.02 if isinstance(item, FactPreference) else 0.0
        )
        return max(
            0.0,
            min(
                1.0,
                overlap + provenance_bonus + layer_bonus + recency_bonus + confidence_bonus,
            ),
        )


_LAYER_ORDER = {
    MemoryLayer.PARAMETERIZED_PROCEDURE: 0,
    MemoryLayer.FACT_PREFERENCE: 1,
    MemoryLayer.REDACTED_EPISODE: 2,
}


def render_memory_text(item: MemoryItem) -> str:
    """Render one item for the observation-zone prompt and token accounting."""

    if isinstance(item, FactPreference):
        return (
            f"<memory_fact provenance=\"{item.provenance.value}\" "
            f"scope=\"{item.scope.value}\" authority=\"none\">"
            f"{item.text}</memory_fact>"
        )
    if isinstance(item, RedactedEpisode):
        return (
            f"<memory_episode redacted=\"true\" scope=\"{item.scope.value}\" "
            f"authority=\"none\">{item.summary}</memory_episode>"
        )
    if isinstance(item, ParameterizedProcedure):
        steps = "; ".join(
            f"{subgoal.action.kind.value}({subgoal.action.role or '*'},"
            f"{subgoal.action.name_template}"
            + (
                f",wait_ms={subgoal.action.duration_ms}"
                if subgoal.action.duration_ms is not None
                else ""
            )
            + ")"
            for subgoal in item.subgoals
        )
        checks = "; ".join(
            f"{precondition.kind.value}({precondition.role or '*'},"
            f"{precondition.text_template})"
            for precondition in item.preconditions
        )
        return (
            f"<memory_procedure id=\"{item.memory_id}\" version=\"{item.procedure_version}\" "
            f"quarantine=\"{item.quarantine_state.value}\" authority=\"none\">"
            f"{item.name}: {item.description} Steps: {steps}. "
            f"Live checks: {checks}</memory_procedure>"
        )
    raise TypeError(f"unsupported memory item for rendering: {type(item).__name__}")


def _check_precondition(
    kind: PreconditionKind, role: str | None, rendered: str, view: LiveObservationView
) -> tuple[bool, str]:
    if kind is PreconditionKind.AX_ELEMENT:
        element = view.find_ax(role, rendered)
        if element is None:
            return False, f"no visible AX element {role or '*'}:{rendered}"
        return True, f"{element.role}:{element.name}"
    if kind is PreconditionKind.WINDOW_TITLE:
        title = view.window_title or ""
        if rendered.casefold() in title.casefold():
            return True, title
        return False, title or "no scoped window title"
    visible = view.visible_text()
    if rendered.casefold() in visible.casefold():
        return True, f"visible text contains {rendered}"
    return False, visible[:300]


def _uses_parameter(procedure: ParameterizedProcedure, name: str) -> bool:
    return any(parameter.name == name for parameter in procedure.parameters)


def _trace_id(
    query: RetrievalQuery,
    included: list[RetrievedMemory],
    excluded: list[RetrievalExcluded],
    actions: list[QuarantineAction],
) -> str:
    payload = {
        "query_id": query.query_id,
        "now_ms": query.now_ms,
        "included": [item.memory_id for item in included],
        "excluded": [
            [item.memory_id, item.reason.value] for item in excluded
        ],
        "quarantine": [
            [action.procedure_id, action.new_state.value] for action in actions
        ],
    }
    return "trace-" + hashlib.sha256(canonical_json(payload)).hexdigest()[:16]


__all__ = [
    "LiveAXElement",
    "LiveObservationView",
    "MemoryRetrievalEngine",
    "ProcedureShortcut",
    "QuarantineAction",
    "RetrievalExcluded",
    "RetrievalExcludedReason",
    "RetrievalQuery",
    "RetrievalResult",
    "RetrievalTrace",
    "RetrievedMemory",
    "render_memory_text",
    "render_template",
    "verify_preconditions",
]
