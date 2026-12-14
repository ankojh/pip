"""Bounded executable stage-hook bus (PLAN §04, ticket M0·3).

The bus runs deterministic, priority-ordered taps and fork-local mutating
middleware across all eight stages. Every invocation records before/after hashes,
a path-only diff summary, its duration and outcome. A mutating hook at
``on_propose`` is only accepted after immutable identity, strict Schema v1 and
fresh policy revalidation; a hook can never return a decision, approval grant or
policy override. At ``on_review``/``on_verify`` the protected verdict fields are
immutable so a middleware cannot forge a policy or verification result.
"""

from __future__ import annotations

import copy
import json
import queue
import threading
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pip_core.hooks.hashing import (
    as_json_mapping,
    diff_size,
    json_diff,
    payload_sha256,
    to_jsonable,
)
from pip_core.hooks.revalidate import (
    ImmutableProposalRevalidator,
    ProposalRevalidation,
    ProposalRevalidator,
)
from pip_core.schemas import (
    MAX_HOOK_MUTATION_BYTES,
    AbsentField,
    AbsentReason,
    ApprovalGrant,
    HookInvocationRecord,
    HookMode,
    HookOutcome,
    HookRegistration,
    HookStage,
    JsonValue,
    Proposal,
)

MAX_HOOKS_PER_STAGE = 32
"""Mirror of the Schema v1 fixture bound for one stage's registration list."""

AUTHORITY_KEYS = frozenset(
    {
        "approval",
        "approval_grant",
        "grant_id",
        "permission_grant",
        "permission_token",
    }
)
"""Keys that would smuggle authority into a hook result; always rejected."""

REVIEW_PROTECTED_KEYS = frozenset(
    {
        "bound_payload_hash",
        "bound_target_hash",
        "decision_id",
        "policy_version",
        "proposal_id",
        "rule_id",
        "verdict",
    }
)
"""Policy-decision fields a mutating ``on_review`` hook may not rewrite."""

VERIFY_PROTECTED_KEYS = frozenset(
    {
        "ack_received",
        "dispatch_id",
        "outcome_id",
        "unresolved",
        "verdict",
    }
)
"""Verification fields a mutating ``on_verify`` hook may not rewrite."""


def monotonic_ms() -> int:
    """Monotonic milliseconds for hook durations and record timestamps."""

    import time

    return time.monotonic_ns() // 1_000_000


def _absent_text(field_hint: str | None = None) -> AbsentField[str]:
    return AbsentField[str](
        absent_reason=AbsentReason.NOT_APPLICABLE,
        type_hint="str",
        field_hint=field_hint,
    )


@dataclass(frozen=True)
class HookContext:
    """Frozen input handed to one hook invocation."""

    stage: HookStage
    run_id: str
    step_id: str | None
    generation: int
    payload: object
    payload_hash: str
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class HookResponse:
    """Optional replacement payload plus a human-readable diff note."""

    payload: object | None = None
    diff_summary: Mapping[str, JsonValue] = field(default_factory=dict)


HookHandler = Callable[[HookContext], HookResponse | None]


@dataclass(frozen=True)
class RegisteredHook:
    """A frozen registration paired with its executable handler."""

    registration: HookRegistration
    handler: HookHandler

    @property
    def hook_id(self) -> str:
        """Stable hook id from the registration."""

        return self.registration.hook_id

    @property
    def stage(self) -> HookStage:
        """Stage this hook intercepts."""

        return self.registration.stage


@dataclass(frozen=True)
class HookStageResult:
    """Result of running every hook for one stage."""

    stage: HookStage
    payload: object
    before_hash: str
    after_hash: str
    mutated: bool
    invocations: tuple[HookInvocationRecord, ...]
    revalidations: tuple[ProposalRevalidation, ...]
    applied_hook_ids: tuple[str, ...]
    rejected_hook_ids: tuple[str, ...]
    requires_fresh_revalidation: Literal[True] = True
    result_authority: Literal["none"] = "none"


@dataclass(frozen=True)
class _Execution:
    response: HookResponse | None
    duration_ms: int
    error: Exception | None
    timed_out: bool


class StageHookBus:
    """Execute registered hooks in a deterministic, bounded order."""

    def __init__(
        self,
        hooks: Iterable[RegisteredHook] = (),
        *,
        clock: Callable[[], int] = monotonic_ms,
        revalidator: ProposalRevalidator | None = None,
        recorder: Callable[[HookInvocationRecord], None] | None = None,
        max_hooks_per_stage: int = MAX_HOOKS_PER_STAGE,
    ) -> None:
        self._by_stage: dict[HookStage, list[RegisteredHook]] = {
            stage: [] for stage in HookStage
        }
        self._hook_ids: set[str] = set()
        self._clock = clock
        self._revalidator = revalidator
        self._recorder = recorder
        self._max_hooks_per_stage = max_hooks_per_stage
        for hook in hooks:
            self.register(hook)

    @property
    def revalidator(self) -> ProposalRevalidator | None:
        """Configured proposal revalidator, or ``None`` (mutations fail closed)."""

        return self._revalidator

    def register(self, hook: RegisteredHook) -> None:
        """Register one hook, rejecting duplicate ids and oversized stage lists."""

        registration = hook.registration
        if registration.hook_id in self._hook_ids:
            raise ValueError(f"duplicate hook_id {registration.hook_id!r}")
        if not callable(hook.handler):
            raise TypeError(f"hook {registration.hook_id!r} has a non-callable handler")
        stage_hooks = self._by_stage[registration.stage]
        if len(stage_hooks) >= self._max_hooks_per_stage:
            raise ValueError(
                f"stage {registration.stage.value!r} already has "
                f"{self._max_hooks_per_stage} hooks"
            )
        stage_hooks.append(hook)
        self._hook_ids.add(registration.hook_id)

    def hooks_for(self, stage: HookStage) -> tuple[RegisteredHook, ...]:
        """Deterministic run order: priority descending, then hook id ascending."""

        return tuple(
            sorted(
                self._by_stage[stage],
                key=lambda hook: (-hook.registration.priority, hook.registration.hook_id),
            )
        )

    def run(
        self,
        stage: HookStage,
        payload: object,
        *,
        run_id: str,
        step_id: str | None = None,
        generation: int = 0,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> HookStageResult:
        """Run all hooks registered for ``stage`` against ``payload``."""

        if not isinstance(stage, HookStage):
            raise TypeError("stage must be a HookStage")
        try:
            to_jsonable(payload)
        except TypeError as exc:
            raise ValueError(f"hook payload is not JSON-representable: {exc}") from exc
        current: object = copy.deepcopy(payload)
        original_proposal = (
            _coerce_proposal(payload) if stage is HookStage.ON_PROPOSE else None
        )
        if stage is HookStage.ON_PROPOSE and original_proposal is None:
            raise ValueError("on_propose payload must be a valid Proposal")
        before_hash = payload_sha256(current)
        current_hash = before_hash
        invocations: list[HookInvocationRecord] = []
        revalidations: list[ProposalRevalidation] = []
        applied: list[str] = []
        rejected: list[str] = []
        mutated_overall = False

        for order_index, hook in enumerate(self.hooks_for(stage)):
            registration = hook.registration
            started = self._clock()
            if not registration.enabled:
                self._emit(
                    invocations,
                    _make_record(
                        registration,
                        order_index=order_index,
                        started_at_ms=started,
                        duration_ms=0,
                        outcome=HookOutcome.SKIPPED,
                        before_hash=current_hash,
                        after_hash=None,
                        mutation_bytes=0,
                        mutated=False,
                        diff_metadata={},
                        error_message=None,
                    ),
                )
                continue
            context = HookContext(
                stage=stage,
                run_id=run_id,
                step_id=step_id,
                generation=generation,
                payload=copy.deepcopy(current),
                payload_hash=current_hash,
                metadata=dict(metadata or {}),
            )
            execution = self._invoke(hook.handler, context, registration.timeout_ms, started)
            if execution.timed_out:
                rejected.append(registration.hook_id)
                self._emit(
                    invocations,
                    _make_record(
                        registration,
                        order_index=order_index,
                        started_at_ms=started,
                        duration_ms=execution.duration_ms,
                        outcome=HookOutcome.TIMEOUT,
                        before_hash=current_hash,
                        after_hash=None,
                        mutation_bytes=0,
                        mutated=False,
                        diff_metadata={},
                        error_message=(
                            f"hook exceeded {registration.timeout_ms} ms; result dropped"
                        ),
                    ),
                )
                continue
            if execution.error is not None:
                rejected.append(registration.hook_id)
                self._emit(
                    invocations,
                    _make_record(
                        registration,
                        order_index=order_index,
                        started_at_ms=started,
                        duration_ms=execution.duration_ms,
                        outcome=HookOutcome.ERROR,
                        before_hash=current_hash,
                        after_hash=None,
                        mutation_bytes=0,
                        mutated=False,
                        diff_metadata={},
                        error_message=(
                            f"{type(execution.error).__name__}: {execution.error}"[:500]
                        ),
                    ),
                )
                continue
            response = execution.response
            if registration.mode is HookMode.READ_ONLY_TAP:
                if response is not None and response.payload is not None:
                    rejected.append(registration.hook_id)
                    self._emit(
                        invocations,
                        _make_record(
                            registration,
                            order_index=order_index,
                            started_at_ms=started,
                            duration_ms=execution.duration_ms,
                            outcome=HookOutcome.REJECTED,
                            before_hash=current_hash,
                            after_hash=None,
                            mutation_bytes=0,
                            mutated=False,
                            diff_metadata={},
                            error_message=(
                                "read_only_tap returned a mutation; it was ignored"
                            ),
                        ),
                    )
                    continue
                summary = _response_summary(response)
                self._emit(
                    invocations,
                    _make_record(
                        registration,
                        order_index=order_index,
                        started_at_ms=started,
                        duration_ms=execution.duration_ms,
                        outcome=HookOutcome.APPLIED,
                        before_hash=current_hash,
                        after_hash=None,
                        mutation_bytes=0,
                        mutated=False,
                        diff_metadata=summary,
                        error_message=None,
                    ),
                )
                continue

            candidate: object = (
                current if response is None or response.payload is None else response.payload
            )
            try:
                candidate_hash = payload_sha256(candidate)
            except TypeError as exc:
                rejected.append(registration.hook_id)
                self._emit(
                    invocations,
                    _make_record(
                        registration,
                        order_index=order_index,
                        started_at_ms=started,
                        duration_ms=execution.duration_ms,
                        outcome=HookOutcome.REJECTED,
                        before_hash=current_hash,
                        after_hash=None,
                        mutation_bytes=0,
                        mutated=False,
                        diff_metadata={},
                        error_message=f"non-JSON mutation result: {exc}"[:500],
                    ),
                )
                continue
            if candidate_hash == current_hash:
                self._emit(
                    invocations,
                    _make_record(
                        registration,
                        order_index=order_index,
                        started_at_ms=started,
                        duration_ms=execution.duration_ms,
                        outcome=HookOutcome.APPLIED,
                        before_hash=current_hash,
                        after_hash=None,
                        mutation_bytes=0,
                        mutated=False,
                        diff_metadata=_response_summary(response),
                        error_message=None,
                    ),
                )
                continue
            changes = json_diff(current, candidate)
            mutation_bytes = diff_size(changes)
            if mutation_bytes > registration.max_mutation_bytes:
                rejected.append(registration.hook_id)
                self._emit(
                    invocations,
                    _make_record(
                        registration,
                        order_index=order_index,
                        started_at_ms=started,
                        duration_ms=execution.duration_ms,
                        outcome=HookOutcome.REJECTED,
                        before_hash=current_hash,
                        after_hash=None,
                        mutation_bytes=0,
                        mutated=False,
                        diff_metadata=as_json_mapping(changes),
                        error_message=(
                            f"mutation diff {mutation_bytes} bytes exceeds budget "
                            f"{registration.max_mutation_bytes}"
                        ),
                    ),
                )
                continue
            authority = _authority_paths(to_jsonable(candidate))
            if authority:
                rejected.append(registration.hook_id)
                self._emit(
                    invocations,
                    _make_record(
                        registration,
                        order_index=order_index,
                        started_at_ms=started,
                        duration_ms=execution.duration_ms,
                        outcome=HookOutcome.REJECTED,
                        before_hash=current_hash,
                        after_hash=None,
                        mutation_bytes=0,
                        mutated=False,
                        diff_metadata=as_json_mapping(changes),
                        error_message=(
                            "hook result attempted to smuggle authority at "
                            f"{authority!r}"
                        ),
                    ),
                )
                continue
            stage_reason = _protected_mutation_reason(stage, current, candidate)
            if stage_reason is not None:
                rejected.append(registration.hook_id)
                self._emit(
                    invocations,
                    _make_record(
                        registration,
                        order_index=order_index,
                        started_at_ms=started,
                        duration_ms=execution.duration_ms,
                        outcome=HookOutcome.REJECTED,
                        before_hash=current_hash,
                        after_hash=None,
                        mutation_bytes=0,
                        mutated=False,
                        diff_metadata=as_json_mapping(changes),
                        error_message=stage_reason,
                    ),
                )
                continue
            if stage is HookStage.ON_PROPOSE:
                accepted, revalidation, reason = self._revalidate_proposal(
                    candidate, current, original_proposal
                )
                if revalidation is not None:
                    revalidations.append(revalidation)
                if not accepted or revalidation is None:
                    rejected.append(registration.hook_id)
                    self._emit(
                        invocations,
                        _make_record(
                            registration,
                            order_index=order_index,
                            started_at_ms=started,
                            duration_ms=execution.duration_ms,
                            outcome=HookOutcome.REJECTED,
                            before_hash=current_hash,
                            after_hash=None,
                            mutation_bytes=0,
                            mutated=False,
                            diff_metadata=as_json_mapping(changes),
                            error_message=reason,
                        ),
                    )
                    continue
                current = revalidation.proposal
                if current is None:  # pragma: no cover - accepted implies proposal
                    continue
            else:
                current = copy.deepcopy(candidate)
            previous_hash = current_hash
            current_hash = payload_sha256(current)
            mutated_overall = True
            applied.append(registration.hook_id)
            summary = as_json_mapping(changes)
            summary.update(dict(_response_summary(response)))
            self._emit(
                invocations,
                _make_record(
                    registration,
                    order_index=order_index,
                    started_at_ms=started,
                    duration_ms=execution.duration_ms,
                    outcome=HookOutcome.APPLIED,
                    before_hash=previous_hash,
                    after_hash=current_hash,
                    mutation_bytes=mutation_bytes,
                    mutated=True,
                    diff_metadata=summary,
                    error_message=None,
                ),
            )

        # Recompute the true pre-stage hash for the result independent of loop-local
        # bookkeeping; a tap-only run must report identical before/after hashes.
        final_hash = payload_sha256(current)
        return HookStageResult(
            stage=stage,
            payload=current,
            before_hash=before_hash,
            after_hash=final_hash,
            mutated=mutated_overall,
            invocations=tuple(invocations),
            revalidations=tuple(revalidations),
            applied_hook_ids=tuple(applied),
            rejected_hook_ids=tuple(rejected),
        )

    # ---------------------------------------------------------------- internals

    def _emit(
        self, bucket: list[HookInvocationRecord], record: HookInvocationRecord
    ) -> None:
        bucket.append(record)
        if self._recorder is not None:
            self._recorder(record)

    def _invoke(
        self,
        handler: HookHandler,
        context: HookContext,
        timeout_ms: int,
        started_at_ms: int,
    ) -> _Execution:
        results: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)

        def target() -> None:
            try:
                results.put(("ok", handler(context)))
            except Exception as exc:
                results.put(("error", exc))

        thread = threading.Thread(
            target=target,
            name=f"pip-hook-{context.stage.value}-{threading.get_ident()}",
            daemon=True,
        )
        thread.start()
        try:
            kind, value = results.get(timeout=timeout_ms / 1000)
        except queue.Empty:
            return _Execution(
                response=None,
                duration_ms=self._elapsed(started_at_ms),
                error=None,
                timed_out=True,
            )
        duration = self._elapsed(started_at_ms)
        if kind == "error":
            return _Execution(
                response=None,
                duration_ms=duration,
                error=value if isinstance(value, Exception) else RuntimeError(str(value)),
                timed_out=False,
            )
        if value is not None and not isinstance(value, HookResponse):
            return _Execution(
                response=None,
                duration_ms=duration,
                error=TypeError(
                    "hook handler must return HookResponse or None, got "
                    f"{type(value).__name__}"
                ),
                timed_out=False,
            )
        return _Execution(
            response=value,
            duration_ms=duration,
            error=None,
            timed_out=False,
        )

    def _elapsed(self, started_at_ms: int) -> int:
        return max(0, self._clock() - started_at_ms)

    def _revalidate_proposal(
        self,
        candidate: object,
        current: object,
        original: Proposal | None,
    ) -> tuple[bool, ProposalRevalidation | None, str]:
        parsed = _coerce_proposal(candidate)
        if parsed is None:
            return (
                False,
                None,
                "mutated proposal failed strict Schema v1 parsing",
            )
        received = _coerce_proposal(current)
        if received is None:
            return (False, None, "hook faced an invalid proposal before mutation")
        revalidator = self._revalidator
        if revalidator is None:
            return (
                False,
                None,
                "mutating on_propose requires immutable schema + policy revalidation",
            )
        result = revalidator(parsed, received if original is None else original)
        if result.accepted:
            return (True, result, "")
        reason = "; ".join(result.reasons) or "proposal revalidation rejected the mutation"
        return (False, result, reason)


def _make_record(
    registration: HookRegistration,
    *,
    order_index: int,
    started_at_ms: int,
    duration_ms: int,
    outcome: HookOutcome,
    before_hash: str,
    after_hash: str | None,
    mutation_bytes: int,
    mutated: bool,
    diff_metadata: Mapping[str, JsonValue],
    error_message: str | None,
) -> HookInvocationRecord:
    capped_duration = min(
        max(0, duration_ms), registration.timeout_ms + 1_000
    )
    return HookInvocationRecord(
        invocation_id=f"inv_{uuid.uuid4().hex[:16]}",
        hook_id=registration.hook_id,
        stage=registration.stage,
        mode=registration.mode,
        provenance=registration.provenance,
        priority=registration.priority,
        order_index=order_index,
        started_at_monotonic_ms=started_at_ms,
        duration_ms=capped_duration,
        timeout_ms=registration.timeout_ms,
        outcome=outcome,
        before_hash=before_hash,
        after_hash=_absent_text("after_hash") if after_hash is None else after_hash,
        mutation_bytes=min(mutation_bytes, MAX_HOOK_MUTATION_BYTES),
        mutated=mutated,
        diff_metadata=dict(diff_metadata),
        error_message=(
            _absent_text("error_message") if error_message is None else error_message
        ),
    )


def _coerce_proposal(value: object) -> Proposal | None:
    if isinstance(value, Proposal):
        return value
    try:
        jsonable = to_jsonable(value)
    except TypeError:
        return None
    try:
        return Proposal.model_validate_json(
            json.dumps(jsonable, sort_keys=True, separators=(",", ":"))
        )
    except ValueError:
        return None


def _response_summary(response: HookResponse | None) -> dict[str, JsonValue]:
    if response is None or not response.diff_summary:
        return {}
    return {"hook_note": dict(response.diff_summary)}


def _authority_paths(value: object, *, path: str = "$") -> list[str]:
    if isinstance(value, ApprovalGrant):
        return [path]
    if isinstance(value, Mapping):
        found: list[str] = []
        for key, item in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}"
            if key_text in AUTHORITY_KEYS:
                found.append(child_path)
            found.extend(_authority_paths(item, path=child_path))
        return found
    if isinstance(value, list):
        found = []
        for index, item in enumerate(value):
            found.extend(_authority_paths(item, path=f"{path}[{index}]"))
        return found
    return []


def _protected_mutation_reason(
    stage: HookStage, before: object, after: object
) -> str | None:
    protected: frozenset[str] | None = None
    if stage is HookStage.ON_REVIEW:
        protected = REVIEW_PROTECTED_KEYS
    elif stage is HookStage.ON_VERIFY:
        protected = VERIFY_PROTECTED_KEYS
    if protected is None:
        return None
    left = _mapping_or_none(before)
    right = _mapping_or_none(after)
    if left is None or right is None:
        return None
    changed = sorted(
        key
        for key in protected
        if left.get(key) != right.get(key)
    )
    if not changed:
        return None
    return f"hook attempted to rewrite protected {stage.value} fields {changed!r}"


def _mapping_or_none(value: object) -> dict[str, Any] | None:
    if isinstance(value, ApprovalGrant):  # pragma: no cover - defensive
        return None
    converted = to_jsonable(value)
    return converted if isinstance(converted, dict) else None


__all__ = [
    "AUTHORITY_KEYS",
    "MAX_HOOKS_PER_STAGE",
    "REVIEW_PROTECTED_KEYS",
    "VERIFY_PROTECTED_KEYS",
    "HookContext",
    "HookHandler",
    "HookResponse",
    "HookStageResult",
    "ImmutableProposalRevalidator",
    "RegisteredHook",
    "StageHookBus",
    "monotonic_ms",
]
