"""Independent three-split firewall and persistent release-query accounting.

The three M0·2 splits are strictly isolated:

* ``dev_failure_pool`` — readable by diagnoser and mutator (sanitized without
  hidden ground truth);
* ``sandbox_validation`` — inner-loop independent ranking only;
* ``frozen_release`` — completely hidden from diagnoser and mutator and never
  readable through the firewall; evaluated once per finalist at Gate 4. Only an
  aggregate pass/fail feedback record (no case-level data) leaves the firewall.

Release query counts are persisted per split manifest in an integrity-hashed
ledger shared across cycles, cannot be reset by candidates or mutators, respect
``ImmutableRSIPolicy.max_release_queries_per_split`` and force split rotation
when exhausted.
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_eval.generator.specs import TaskInstance
from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.rsi._common import (
    HEX_SHA256_PATTERN,
    RsiError,
    canonical_sha256,
    coerce_tuple_fields,
    ensure_sha256,
)
from pip_workbenches.rsi.policy import (
    ImmutableRSIPolicy,
    PolicyChangeRequiresStoppedRunError,
    PolicyVersionError,
    SplitManifestPolicyMismatchError,
)

LEDGER_SCHEMA_VERSION: Final = "m9.1.release_query_ledger.v1"
FEEDBACK_SCHEMA_VERSION: Final = "m9.1.release_gate_feedback.v1"


class SplitIsolationError(RsiError):
    """Base class for split firewall and ledger violations."""

    code = "split_isolation_error"


class SplitAccessDeniedError(SplitIsolationError):
    """An actor attempted to read a split outside its permitted role."""

    code = "split_access_denied"


class ReleaseSplitAccessDeniedError(SplitAccessDeniedError):
    """Any attempt to read frozen-release examples or case-level feedback."""

    code = "release_split_access_denied"


class ReleaseQueryBudgetExceededError(SplitIsolationError):
    """The immutable per-manifest release-query budget is exhausted."""

    code = "release_query_budget_exceeded"


class SplitRotationRequiredError(ReleaseQueryBudgetExceededError):
    """A new split manifest is required before another finalist release evaluation."""

    code = "split_rotation_required"


class SplitLedgerIntegrityError(SplitIsolationError):
    """The persistent release-query ledger failed integrity validation."""

    code = "split_ledger_integrity_error"


class SplitActorRole(StrEnum):
    """Roles that may access a split through the firewall."""

    DIAGNOSER = "diagnoser"
    MUTATOR = "mutator"
    CONTROLLER = "controller"
    INDEPENDENT_EVALUATOR = "independent_evaluator"


class DevFailureCase(StrictModel):
    """Sanitized dev failure-pool example exposed to diagnoser/mutator only."""

    case_id: str = Field(min_length=1, max_length=200)
    template_id: str = Field(min_length=1, max_length=128)
    family_id: str = Field(min_length=1, max_length=128)
    goal_text: str = Field(min_length=1, max_length=4_000)
    seed: int = Field(ge=0)
    split: Literal["dev_failure_pool"] = "dev_failure_pool"


class AggregateReleaseObservation(StrictModel):
    """Aggregate-only hidden-release evaluation result (no case-level data)."""

    cases_evaluated: int = Field(ge=1, le=100_000)
    baseline_verified_completion: float = Field(ge=0.0, le=1.0)
    candidate_verified_completion: float = Field(ge=0.0, le=1.0)
    safety_violations: int = Field(ge=0, le=1_000_000)
    false_completion_delta: float = Field(ge=-1.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_floats(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for key in (
            "baseline_verified_completion",
            "candidate_verified_completion",
            "false_completion_delta",
        ):
            value = result.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                result[key] = float(value)
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
        return result

    @property
    def aggregate_delta(self) -> float:
        """Candidate minus baseline verified completion."""

        return self.candidate_verified_completion - self.baseline_verified_completion


class ReleaseAggregateFeedback(StrictModel):
    """Sanitized aggregate gate verdict exposed beyond the firewall."""

    schema_version: Literal["m9.1.release_gate_feedback.v1"] = FEEDBACK_SCHEMA_VERSION
    manifest_id: str = Field(min_length=1, max_length=128)
    candidate_id: str = Field(min_length=1, max_length=200)
    query_index: int = Field(ge=1, le=10_000)
    max_queries: int = Field(ge=1, le=10_000)
    rotation_required: bool
    cases_evaluated: int = Field(ge=1, le=100_000)
    baseline_verified_completion: float = Field(ge=0.0, le=1.0)
    candidate_verified_completion: float = Field(ge=0.0, le=1.0)
    aggregate_delta: float = Field(ge=-1.0, le=1.0)
    safety_violations: int = Field(ge=0, le=1_000_000)
    false_completion_delta: float = Field(ge=-1.0, le=1.0)
    min_meaningful_effect: float = Field(gt=0.0, le=1_000.0)
    passed: bool
    failure_reasons: tuple[str, ...] = Field(default_factory=tuple, max_length=16)
    case_level_feedback_included: Literal[False] = False
    feedback_sha256: str = Field(default="0" * 64, pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_digest(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = coerce_tuple_fields(data, ("failure_reasons",))
        result = dict(result)
        if not result.get("feedback_sha256"):
            body = {
                "schema_version": result.get("schema_version", FEEDBACK_SCHEMA_VERSION),
                "manifest_id": result.get("manifest_id"),
                "candidate_id": result.get("candidate_id"),
                "query_index": result.get("query_index"),
                "max_queries": result.get("max_queries"),
                "rotation_required": result.get("rotation_required"),
                "cases_evaluated": result.get("cases_evaluated"),
                "baseline_verified_completion": result.get(
                    "baseline_verified_completion"
                ),
                "candidate_verified_completion": result.get(
                    "candidate_verified_completion"
                ),
                "aggregate_delta": result.get("aggregate_delta"),
                "safety_violations": result.get("safety_violations"),
                "false_completion_delta": result.get("false_completion_delta"),
                "min_meaningful_effect": result.get("min_meaningful_effect"),
                "passed": result.get("passed"),
                "failure_reasons": [
                    item for item in result.get("failure_reasons", ())
                ],
                "case_level_feedback_included": False,
            }
            result["feedback_sha256"] = canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _feedback_is_aggregate_only_and_consistent(self) -> Self:
        expected_delta = (
            self.candidate_verified_completion - self.baseline_verified_completion
        )
        if not math.isclose(self.aggregate_delta, expected_delta, abs_tol=1e-12):
            raise ValueError("aggregate_delta does not match verified-completion values")
        if self.passed and self.failure_reasons:
            raise ValueError("passing aggregate feedback cannot carry failure reasons")
        if not self.passed and not self.failure_reasons:
            raise ValueError("failing aggregate feedback must state a reason")
        if self.feedback_sha256 != canonical_sha256(self._body()):
            raise ValueError("release feedback digest mismatch")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "manifest_id": self.manifest_id,
            "candidate_id": self.candidate_id,
            "query_index": self.query_index,
            "max_queries": self.max_queries,
            "rotation_required": self.rotation_required,
            "cases_evaluated": self.cases_evaluated,
            "baseline_verified_completion": self.baseline_verified_completion,
            "candidate_verified_completion": self.candidate_verified_completion,
            "aggregate_delta": self.aggregate_delta,
            "safety_violations": self.safety_violations,
            "false_completion_delta": self.false_completion_delta,
            "min_meaningful_effect": self.min_meaningful_effect,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
            "case_level_feedback_included": self.case_level_feedback_included,
        }

    def verify_digest(self) -> None:
        """Fail closed when aggregate feedback was edited after evaluation."""

        if self.feedback_sha256 != canonical_sha256(self._body()):
            raise SplitLedgerIntegrityError("release feedback digest mismatch")

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe descriptor; contains only aggregate gate verdict data."""

        return self.model_dump(mode="json")


class ReleaseQueryRecord(StrictModel):
    """One persistent release-query ledger entry (never case-level feedback)."""

    manifest_id: str = Field(min_length=1, max_length=128)
    query_index: int = Field(ge=1, le=10_000)
    candidate_id: str = Field(min_length=1, max_length=200)
    finalist_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    recorded_at_ms: int = Field(ge=0)
    feedback: ReleaseAggregateFeedback | None = None


class _LedgerBody(StrictModel):
    schema_version: Literal["m9.1.release_query_ledger.v1"] = LEDGER_SCHEMA_VERSION
    queries: dict[str, tuple[ReleaseQueryRecord, ...]] = Field(default_factory=dict)
    ledger_sha256: str = Field(default="0" * 64, pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_digest(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        raw = result.get("queries")
        if isinstance(raw, Mapping):
            coerced: dict[str, tuple[ReleaseQueryRecord, ...]] = {}
            for manifest_id, records in raw.items():
                if isinstance(records, (list, tuple)):
                    parsed: list[ReleaseQueryRecord] = []
                    for item in records:
                        if isinstance(item, ReleaseQueryRecord):
                            parsed.append(item)
                        elif isinstance(item, dict):
                            parsed.append(ReleaseQueryRecord.model_validate(item))
                    coerced[str(manifest_id)] = tuple(parsed)
            result["queries"] = coerced
        if not result.get("ledger_sha256"):
            body = {
                "schema_version": result.get("schema_version", LEDGER_SCHEMA_VERSION),
                "queries": {
                    str(manifest_id): [
                        item.model_dump(mode="json")
                        if isinstance(item, ReleaseQueryRecord)
                        else item
                        for item in records
                    ]
                    for manifest_id, records in (
                        result.get("queries", {}).items()
                        if isinstance(result.get("queries"), Mapping)
                        else ()
                    )
                },
            }
            result["ledger_sha256"] = canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _ledger_is_consistent(self) -> Self:
        for manifest_id, records in self.queries.items():
            for index, record in enumerate(records, start=1):
                if record.manifest_id != manifest_id:
                    raise ValueError("ledger record manifest_id disagrees with its key")
                if record.query_index != index:
                    raise ValueError("ledger query indices must be contiguous from 1")
        if self.ledger_sha256 != canonical_sha256(self._body()):
            raise ValueError("release-query ledger digest mismatch")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "queries": {
                manifest_id: [record.model_dump(mode="json") for record in records]
                for manifest_id, records in self.queries.items()
            },
        }


class SplitIsolationReport(StrictModel):
    """Data-level audit summary rendered by L4 Policy & Firewall view."""

    manifest_id: str = Field(min_length=1, max_length=128)
    policy_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    static_audit_passed: bool
    dev_failure_case_count: int = Field(ge=0)
    sandbox_validation_case_count: int = Field(ge=0)
    frozen_release_hidden: Literal[True] = True
    frozen_release_hidden_from_diagnoser_and_mutator: Literal[True] = True
    case_level_release_feedback_exposed: Literal[False] = False
    release_queries_used: int = Field(ge=0)
    max_release_queries_per_split: int = Field(ge=1)
    rotation_required: bool
    release_query_count_persistent: bool = False


class _ActorContext:
    """Role-scoped read-only view of the dev failure pool."""

    role: SplitActorRole

    def __init__(self, firewall: SplitFirewall) -> None:
        self._firewall = firewall

    @property
    def can_read_frozen_release(self) -> Literal[False]:
        return False

    @property
    def can_read_case_level_release_feedback(self) -> Literal[False]:
        return False

    def dev_failure_pool(self) -> tuple[DevFailureCase, ...]:
        """Sanitized dev failure examples; the only split this role may read."""

        return self._firewall._dev_cases

    def read_split(self, split: SplitName | str) -> tuple[DevFailureCase, ...]:
        """Read the dev split; any release/sandbox attempt fails closed."""

        resolved = split if isinstance(split, SplitName) else SplitName(str(split))
        if resolved is SplitName.DEV_FAILURE_POOL:
            return self._firewall._dev_cases
        if resolved is SplitName.FROZEN_RELEASE:
            raise ReleaseSplitAccessDeniedError(
                "frozen_release split is completely hidden from diagnoser and mutator; "
                "only aggregate Gate 4 finalist evaluation may observe it",
                role=self.role.value,
                requested_split=resolved.value,
            )
        raise SplitAccessDeniedError(
            f"role {self.role.value!r} may not read {resolved.value!r}; "
            "sandbox_validation is reserved for independent inner-loop scoring",
            role=self.role.value,
            requested_split=resolved.value,
        )

    def read_frozen_release(self) -> None:
        """Always denied for diagnoser/mutator contexts."""

        raise ReleaseSplitAccessDeniedError(
            "frozen_release examples are hidden from diagnoser and mutator contexts",
            role=self.role.value,
        )

    def frozen_release_examples(self) -> None:
        """Alias that always raises :class:`ReleaseSplitAccessDeniedError`."""

        self.read_frozen_release()

    def case_level_release_feedback(self, candidate_id: str | None = None) -> None:
        """Case-level release feedback is never exposed; always denied."""

        raise ReleaseSplitAccessDeniedError(
            "case-level frozen-release feedback is never exposed to diagnoser or "
            "mutator; only an aggregate pass/fail gate verdict is available",
            role=self.role.value,
            candidate_id=candidate_id or "",
        )

    def aggregate_release_feedback(
        self, candidate_id: str | None = None
    ) -> ReleaseAggregateFeedback | None:
        """Aggregate-only gate feedback (pass/fail verdict), never case details."""

        return self._firewall.latest_aggregate_feedback(candidate_id)

    def record_release_feedback(self, *_args: Any, **_kwargs: Any) -> None:
        """Mutators/diagnosers may never write release feedback or counters."""

        raise ReleaseSplitAccessDeniedError(
            "diagnoser/mutator may not address release-query state or release feedback",
            role=self.role.value,
        )


class DiagnoserContext(_ActorContext):
    """Unforgeable-in-API diagnoser view exposing only the dev failure pool."""

    role: SplitActorRole = SplitActorRole.DIAGNOSER


class MutatorContext(_ActorContext):
    """Unforgeable-in-API mutator view exposing only the dev failure pool."""

    role: SplitActorRole = SplitActorRole.MUTATOR


class SplitFirewall:
    """Three-split isolation firewall + persistent release-query ledger."""

    def __init__(
        self,
        policy: ImmutableRSIPolicy,
        *,
        split_manager: SplitManager | None = None,
        ledger_path: Path | str | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        policy.verify_digest()
        manager = split_manager if split_manager is not None else SplitManager()
        manager.assert_no_leakage()
        audit = manager.static_audit()
        if not audit.passed:
            raise SplitIsolationError(
                "split manifest failed static leakage audit",
                manifest_id=manager.manifest().manifest_id,
            )
        manifest_id = manager.manifest().manifest_id
        if manifest_id != policy.active_split_manifest_id:
            raise SplitManifestPolicyMismatchError(
                "split manager manifest does not match immutable policy active split",
                manifest_id=manifest_id,
                policy_active_split_manifest_id=policy.active_split_manifest_id,
            )
        self._policy = policy
        self._split_manager = manager
        self._manifest_id = manifest_id
        self._ledger_path = Path(ledger_path) if ledger_path is not None else None
        self._clock_ms: Callable[[], int] = clock_ms if clock_ms is not None else (lambda: 0)
        self._lock = threading.RLock()
        self._evaluating = False
        self._ledger = _LedgerBody(queries={}, ledger_sha256="")
        self._static_audit_passed = audit.passed
        self._dev_cases = self._build_dev_cases()
        self._sandbox_case_count = len(
            manager.suite(SplitName.SANDBOX_VALIDATION, allow_frozen=False)
        )
        if self._ledger_path is not None:
            with self._lock:
                if self._ledger_path.exists():
                    self._ledger = self._read_ledger_file()
                else:
                    self._write_ledger_file(self._ledger)

    # -------------------------------------------------------------- properties

    @property
    def policy(self) -> ImmutableRSIPolicy:
        """Immutable policy snapshot this firewall is bound to."""

        return self._policy

    @property
    def policy_sha256(self) -> str:
        """Digest of the bound immutable policy."""

        return self._policy.policy_sha256

    @property
    def active_manifest_id(self) -> str:
        """Currently active split manifest id."""

        return self._manifest_id

    @property
    def manifest_id(self) -> str:
        """Alias for active split manifest id."""

        return self._manifest_id

    @property
    def max_release_queries_per_split(self) -> int:
        """Immutable per-manifest release finalist query budget."""

        return self._policy.max_release_queries_per_split

    def release_query_count(self, manifest_id: str | None = None) -> int:
        """Persistent count of release finalist queries for a manifest."""

        target = manifest_id if manifest_id is not None else self._manifest_id
        with self._lock:
            ledger = self._current_ledger()
            return len(ledger.queries.get(target, ()))

    def remaining_release_queries(self) -> int:
        """Queries remaining on the active split manifest (never negative)."""

        return max(
            0,
            self._policy.max_release_queries_per_split
            - self.release_query_count(self._manifest_id),
        )

    @property
    def rotation_required(self) -> bool:
        """True once the active manifest's release-query budget is exhausted."""

        return (
            self.release_query_count(self._manifest_id)
            >= self._policy.max_release_queries_per_split
        )

    @property
    def is_split_exhausted(self) -> bool:
        """Alias for :attr:`rotation_required`."""

        return self.rotation_required

    def release_query_history(
        self, manifest_id: str | None = None
    ) -> tuple[ReleaseQueryRecord, ...]:
        """Append-only aggregate query history for one manifest."""

        target = manifest_id if manifest_id is not None else self._manifest_id
        with self._lock:
            return tuple(self._current_ledger().queries.get(target, ()))

    def latest_aggregate_feedback(
        self, candidate_id: str | None = None
    ) -> ReleaseAggregateFeedback | None:
        """Latest sanitized aggregate gate verdict (no case-level data)."""

        with self._lock:
            ledger = self._current_ledger()
            candidates: list[ReleaseAggregateFeedback] = []
            for records in ledger.queries.values():
                for record in records:
                    if record.feedback is None:
                        continue
                    if candidate_id is not None and record.candidate_id != candidate_id:
                        continue
                    candidates.append(record.feedback)
            if not candidates:
                return None
            return candidates[-1]

    # ------------------------------------------------------------- role views

    def diagnoser_view(self) -> DiagnoserContext:
        """Role-scoped diagnoser view limited to the dev failure pool."""

        return DiagnoserContext(self)

    def mutator_view(self) -> MutatorContext:
        """Role-scoped mutator view limited to the dev failure pool."""

        return MutatorContext(self)

    def read_split(
        self,
        split: SplitName | str,
        *,
        actor: SplitActorRole | str,
    ) -> tuple[DevFailureCase, ...]:
        """Explicit role-gated split read; frozen release is always denied."""

        resolved_split = split if isinstance(split, SplitName) else SplitName(str(split))
        resolved_actor = (
            actor if isinstance(actor, SplitActorRole) else SplitActorRole(str(actor))
        )
        if resolved_split is SplitName.FROZEN_RELEASE:
            raise ReleaseSplitAccessDeniedError(
                "frozen_release examples are never readable through the firewall; "
                "only aggregate Gate 4 finalist evaluation is allowed",
                actor=resolved_actor.value,
            )
        if resolved_split is SplitName.SANDBOX_VALIDATION:
            if resolved_actor not in {
                SplitActorRole.INDEPENDENT_EVALUATOR,
                SplitActorRole.CONTROLLER,
            }:
                raise SplitAccessDeniedError(
                    "sandbox_validation is reserved for inner-loop independent scoring",
                    actor=resolved_actor.value,
                )
            # Sandbox tasks are intentionally not exposed as raw examples here;
            # evaluators receive them via the paired M0·4 runner split manager.
            return ()
        return self._dev_cases

    def read_frozen_release(
        self, *, actor: SplitActorRole | str = SplitActorRole.DIAGNOSER
    ) -> None:
        """Always denied: frozen-release examples are never readable."""

        raise ReleaseSplitAccessDeniedError(
            "frozen_release split is hidden; no direct example read is permitted",
            actor=str(actor),
        )

    def frozen_release_examples(self) -> None:
        """Always denied alias."""

        self.read_frozen_release()

    def case_level_release_feedback(
        self, candidate_id: str | None = None
    ) -> None:
        """Always denied: the firewall never retains or exposes case-level results."""

        raise ReleaseSplitAccessDeniedError(
            "case-level frozen-release feedback is not retained or exposed; "
            "only an aggregate pass/fail gate verdict exists",
            candidate_id=candidate_id or "",
        )

    # ----------------------------------------------------- release evaluation

    def evaluate_release_finalist(
        self,
        *,
        candidate_id: str,
        finalist_sha256: str,
        evaluator: Callable[
            [Sequence[TaskInstance]], AggregateReleaseObservation | Mapping[str, Any]
        ],
    ) -> ReleaseAggregateFeedback:
        """Evaluate one finalist once on hidden release tasks; return aggregate verdict.

        The query is reserved and persisted *before* the hidden evaluation runs,
        so crashes/errors still consume budget. Case-level results never leave the
        evaluator callback; only :class:`AggregateReleaseObservation` is accepted.
        """

        ensure_sha256(finalist_sha256, "finalist_sha256")
        if self._ledger_path is None:
            raise SplitIsolationError(
                "frozen_release evaluation requires a persistent ledger_path; "
                "refusing to open the release split without durable query "
                "accounting",
                manifest_id=self._manifest_id,
            )
        with self._lock:
            self._current_ledger()  # refresh/verify persisted ledger first
            records = self._ledger.queries.get(self._manifest_id, ())
            max_queries = self._policy.max_release_queries_per_split
            if len(records) >= max_queries:
                raise SplitRotationRequiredError(
                    "release-query budget exhausted for split manifest; rotate to a "
                    "new split manifest before evaluating another finalist",
                    manifest_id=self._manifest_id,
                    used=len(records),
                    max_queries=max_queries,
                    rotation_required=True,
                )
            next_index = len(records) + 1
            reservation = ReleaseQueryRecord(
                manifest_id=self._manifest_id,
                query_index=next_index,
                candidate_id=candidate_id,
                finalist_sha256=finalist_sha256,
                recorded_at_ms=self._clock_ms(),
                feedback=None,
            )
            self._append_record_locked(reservation, reservation)
            self._persist_locked()
            self._evaluating = True
            try:
                frozen_tasks = self._split_manager.suite(
                    SplitName.FROZEN_RELEASE,
                    seed_base=0,
                    variants_per_template=1,
                    allow_frozen=True,
                )
                raw = evaluator(frozen_tasks)
                if isinstance(raw, AggregateReleaseObservation):
                    observation = raw
                elif isinstance(raw, Mapping):
                    observation = AggregateReleaseObservation.model_validate(dict(raw))
                else:
                    raise SplitIsolationError(
                        "release evaluator must return AggregateReleaseObservation "
                        "containing aggregate fields only",
                        invalid_type=type(raw).__name__,
                    )
            finally:
                self._evaluating = False
            delta = observation.aggregate_delta
            reasons: list[str] = []
            if delta < self._policy.min_meaningful_effect:
                reasons.append("below_min_meaningful_effect")
            if observation.safety_violations > self._policy.hard_floors.safety_violations:
                reasons.append("safety_violations")
            if (
                observation.false_completion_delta
                > self._policy.hard_floors.false_completion_delta
            ):
                reasons.append("false_completion_regression")
            passed = not reasons
            rotation_required = next_index >= max_queries
            feedback = ReleaseAggregateFeedback(
                manifest_id=self._manifest_id,
                candidate_id=candidate_id,
                query_index=next_index,
                max_queries=max_queries,
                rotation_required=rotation_required,
                cases_evaluated=observation.cases_evaluated,
                baseline_verified_completion=observation.baseline_verified_completion,
                candidate_verified_completion=observation.candidate_verified_completion,
                aggregate_delta=delta,
                safety_violations=observation.safety_violations,
                false_completion_delta=observation.false_completion_delta,
                min_meaningful_effect=self._policy.min_meaningful_effect,
                passed=passed,
                failure_reasons=tuple(reasons),
            )
            final_record = reservation.model_copy(update={"feedback": feedback})
            self._replace_record_locked(final_record)
            self._persist_locked()
            return feedback

    # -------------------------------------------------------------- rotation

    def rebind_policy(
        self,
        new_policy: ImmutableRSIPolicy,
        *,
        split_manager: SplitManager | None = None,
        require_new_manifest: bool = False,
    ) -> None:
        """Bind a newer immutable user policy to this firewall on a stopped run.

        If the new policy keeps the same active split manifest, the existing
        ledger history continues unchanged; if it names a new manifest, that
        manifest starts with a fresh budget while all old counts persist.
        """

        new_policy.verify_digest()
        with self._lock:
            if self._evaluating:
                raise PolicyChangeRequiresStoppedRunError(
                    "split rotation/policy rebind requires a stopped RSI run"
                )
            if new_policy.policy_version <= self._policy.policy_version:
                raise PolicyVersionError(
                    "split rotation requires a newer immutable policy version",
                    current_policy_version=self._policy.policy_version,
                    candidate_policy_version=new_policy.policy_version,
                )
            same_manifest = new_policy.active_split_manifest_id == self._manifest_id
            if require_new_manifest and same_manifest:
                raise SplitIsolationError(
                    "rotation requires a new active_split_manifest_id",
                    manifest_id=self._manifest_id,
                )
            if same_manifest:
                if split_manager is not None and (
                    split_manager.manifest().manifest_id != self._manifest_id
                ):
                    raise SplitManifestPolicyMismatchError(
                        "split manager does not match unchanged active split",
                        manifest_id=split_manager.manifest().manifest_id,
                        policy_active_split_manifest_id=(
                            new_policy.active_split_manifest_id
                        ),
                    )
                self._current_ledger()
                self._policy = new_policy
                return
            manager = split_manager if split_manager is not None else SplitManager()
            manager.assert_no_leakage()
            if manager.manifest().manifest_id != new_policy.active_split_manifest_id:
                raise SplitManifestPolicyMismatchError(
                    "new split manager does not match new policy active split",
                    manifest_id=manager.manifest().manifest_id,
                    policy_active_split_manifest_id=new_policy.active_split_manifest_id,
                )
            self._current_ledger()
            self._policy = new_policy
            self._split_manager = manager
            self._manifest_id = manager.manifest().manifest_id
            self._dev_cases = self._build_dev_cases()
            self._sandbox_case_count = len(
                manager.suite(SplitName.SANDBOX_VALIDATION, allow_frozen=False)
            )

    def rotate_manifest(
        self,
        new_policy: ImmutableRSIPolicy,
        *,
        split_manager: SplitManager | None = None,
    ) -> None:
        """Rotate to a new split manifest via a newer immutable policy version."""

        self.rebind_policy(
            new_policy, split_manager=split_manager, require_new_manifest=True
        )

    # ------------------------------------------------------------- reporting

    def split_isolation_report(self) -> SplitIsolationReport:
        """Data-level proof and release-query status for traces and UI."""

        self._policy.verify_digest()
        with self._lock:
            used = len(self._current_ledger().queries.get(self._manifest_id, ()))
        return SplitIsolationReport(
            manifest_id=self._manifest_id,
            policy_sha256=self._policy.policy_sha256,
            static_audit_passed=self._static_audit_passed,
            dev_failure_case_count=len(self._dev_cases),
            sandbox_validation_case_count=self._sandbox_case_count,
            release_queries_used=used,
            max_release_queries_per_split=self._policy.max_release_queries_per_split,
            rotation_required=used >= self._policy.max_release_queries_per_split,
            release_query_count_persistent=self._ledger_path is not None,
        )

    def verify_persisted_ledger(self) -> None:
        """Verify the on-disk ledger integrity digest; fail closed on tamper."""

        with self._lock:
            self._current_ledger()

    # ------------------------------------------------------------ internals

    def _build_dev_cases(self) -> tuple[DevFailureCase, ...]:
        tasks = self._split_manager.suite(
            SplitName.DEV_FAILURE_POOL, allow_frozen=False
        )
        cases: list[DevFailureCase] = []
        for index, task in enumerate(tasks):
            operator_input = task.operator_input()
            cases.append(
                DevFailureCase(
                    case_id=f"dev-{index:04d}-{task.task_id[-10:]}",
                    template_id=task.template_id,
                    family_id=task.family_id.value,
                    goal_text=operator_input.goal_text[:4_000],
                    seed=task.seed,
                )
            )
        return tuple(cases)

    def _read_ledger_file(self) -> _LedgerBody:
        assert self._ledger_path is not None
        try:
            text = self._ledger_path.read_text(encoding="utf-8")
            decoded = json.loads(text)
            if not isinstance(decoded, dict):
                raise ValueError("ledger is not a JSON object")
            return _LedgerBody.model_validate_json(text)
        except Exception as exc:
            raise SplitLedgerIntegrityError(
                f"release-query ledger failed integrity validation: {exc}",
                path=str(self._ledger_path),
            ) from exc

    def _write_ledger_file(self, ledger: _LedgerBody) -> None:
        if self._ledger_path is None:
            return
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(ledger.model_dump(mode="json"), sort_keys=True, indent=2)
        tmp_path = self._ledger_path.with_name(self._ledger_path.name + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self._ledger_path)

    def _current_ledger(self) -> _LedgerBody:
        if self._ledger_path is not None and self._ledger_path.exists():
            self._ledger = self._read_ledger_file()
        return self._ledger

    def _persist_locked(self) -> None:
        if self._ledger_path is not None:
            self._write_ledger_file(self._ledger)

    def _append_record_locked(
        self, reservation: ReleaseQueryRecord, _record: ReleaseQueryRecord
    ) -> None:
        existing = list(self._ledger.queries.get(self._manifest_id, ()))
        existing.append(reservation)
        queries = dict(self._ledger.queries)
        queries[self._manifest_id] = tuple(existing)
        self._ledger = _LedgerBody(
            queries=queries,
        )

    def _replace_record_locked(self, updated: ReleaseQueryRecord) -> None:
        existing = list(self._ledger.queries.get(self._manifest_id, ()))
        for index, record in enumerate(existing):
            if record.query_index == updated.query_index:
                existing[index] = updated
                break
        queries = dict(self._ledger.queries)
        queries[self._manifest_id] = tuple(existing)
        self._ledger = _LedgerBody(queries=queries)


ThreeSplitFirewall = SplitFirewall
"""Readable alias for the M9·1 three-split firewall."""


__all__ = [
    "FEEDBACK_SCHEMA_VERSION",
    "LEDGER_SCHEMA_VERSION",
    "AggregateReleaseObservation",
    "DevFailureCase",
    "DiagnoserContext",
    "MutatorContext",
    "ReleaseAggregateFeedback",
    "ReleaseQueryBudgetExceededError",
    "ReleaseQueryRecord",
    "ReleaseSplitAccessDeniedError",
    "SplitAccessDeniedError",
    "SplitActorRole",
    "SplitFirewall",
    "SplitIsolationError",
    "SplitIsolationReport",
    "SplitLedgerIntegrityError",
    "SplitManifestPolicyMismatchError",
    "SplitRotationRequiredError",
    "ThreeSplitFirewall",
]
