"""Schema v1 stage-hook contracts (PLAN §04).

M0.1 freezes the contracts and their golden fixtures only. The executable hook bus
belongs to M0.3. Hooks are deterministic and bounded, and a mutating hook result is
always a *fresh untrusted proposal* that must pass the same immutable policy and
native pre-dispatch gates again — it is never a policy override. That invariant is
encoded structurally: ``requires_fresh_revalidation`` is the literal ``True``.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas.common import (
    HEX64_PATTERN,
    SCHEMA_VERSION,
    AbsentString,
    HookMode,
    HookOutcome,
    HookProvenance,
    HookStage,
    JsonValue,
    StrictModel,
    is_absent,
)

MAX_HOOK_TIMEOUT_MS = 5_000
MAX_HOOK_MUTATION_BYTES = 1024 * 1024
MIN_HOOK_PRIORITY = -1000
MAX_HOOK_PRIORITY = 1000


class HookRegistration(StrictModel):
    """A declared hook: stage, mode, deterministic priority, and hard bounds."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    hook_id: str = Field(pattern=r"^[a-z][a-z0-9_.:-]{2,63}$")
    label: str = Field(min_length=1, max_length=128)
    stage: HookStage
    mode: HookMode
    provenance: HookProvenance
    enabled: bool = True
    priority: int = Field(ge=MIN_HOOK_PRIORITY, le=MAX_HOOK_PRIORITY)
    timeout_ms: int = Field(ge=1, le=MAX_HOOK_TIMEOUT_MS)
    max_mutation_bytes: int = Field(ge=0, le=MAX_HOOK_MUTATION_BYTES)
    requires_fresh_revalidation: Literal[True] = True

    @model_validator(mode="after")
    def _mode_bounds_are_consistent(self) -> Self:
        if self.mode is HookMode.READ_ONLY_TAP and self.max_mutation_bytes != 0:
            raise ValueError("a read_only_tap may not declare a mutation budget")
        if self.mode is HookMode.MUTATING_MIDDLEWARE and self.max_mutation_bytes == 0:
            raise ValueError(
                "a mutating_middleware hook needs a non-zero bounded mutation budget"
            )
        return self


class HookInvocationRecord(StrictModel):
    """Recorded evidence of one hook invocation, including its bounded diff.

    ``before_hash``/``after_hash`` record the mutation without copying payloads into
    the trace. ``result_is_untrusted_proposal`` is structurally true: downstream
    stages must treat the produced diff as screen-equivalent untrusted input.
    """

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    invocation_id: str = Field(min_length=1, max_length=64)
    hook_id: str = Field(min_length=1, max_length=64)
    stage: HookStage
    mode: HookMode
    provenance: HookProvenance
    priority: int = Field(ge=MIN_HOOK_PRIORITY, le=MAX_HOOK_PRIORITY)
    order_index: int = Field(ge=0, le=10_000)
    started_at_monotonic_ms: int = Field(ge=0)
    duration_ms: int = Field(ge=0, le=MAX_HOOK_TIMEOUT_MS + 1_000)
    timeout_ms: int = Field(ge=1, le=MAX_HOOK_TIMEOUT_MS)
    outcome: HookOutcome
    before_hash: str = Field(pattern=HEX64_PATTERN)
    after_hash: AbsentString
    mutation_bytes: int = Field(ge=0, le=MAX_HOOK_MUTATION_BYTES)
    mutated: bool
    diff_metadata: dict[str, JsonValue] = Field(default_factory=dict)
    error_message: AbsentString
    requires_fresh_revalidation: Literal[True] = True
    result_is_untrusted_proposal: Literal[True] = True
    result_authority: Literal["none"] = "none"

    @model_validator(mode="after")
    def _invocation_shape_is_honest(self) -> Self:
        after = self.after_hash
        if self.duration_ms > self.timeout_ms and self.outcome is HookOutcome.APPLIED:
            raise ValueError("an applied hook cannot exceed its declared timeout")
        if self.mode is HookMode.READ_ONLY_TAP and (
            self.mutated or self.mutation_bytes != 0 or not is_absent(after)
        ):
            raise ValueError("a read_only_tap cannot mutate or produce an after_hash")
        if self.mutated:
            if is_absent(after):
                raise ValueError("a mutated hook result requires after_hash evidence")
            if self.mutation_bytes <= 0:
                raise ValueError("a mutated hook result requires a positive mutation_bytes")
            if self.outcome is not HookOutcome.APPLIED:
                raise ValueError("only an applied hook may report a mutation")
        else:
            if not is_absent(after):
                raise ValueError("an unmutated invocation cannot carry after_hash")
            if self.mutation_bytes != 0:
                raise ValueError("an unmutated invocation cannot report mutation_bytes")
        if self.outcome in {HookOutcome.TIMEOUT, HookOutcome.ERROR} and is_absent(
            self.error_message
        ):
            raise ValueError("timeout/error invocations must record an error_message")
        if self.outcome is HookOutcome.APPLIED and not is_absent(self.error_message):
            raise ValueError("an applied invocation cannot carry an error_message")
        return self


class HookContractFixture(StrictModel):
    """Cross-language fixture: one stage's ordering, bounds and revalidation rules."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    fixture_id: str = Field(min_length=1, max_length=64)
    stage: HookStage
    registrations: list[HookRegistration] = Field(min_length=1, max_length=32)
    expected_order: list[str] = Field(min_length=1, max_length=32)
    invocation_records: list[HookInvocationRecord] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def _ordering_is_deterministic(self) -> Self:
        ids = [registration.hook_id for registration in self.registrations]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate hook_id in fixture registrations")
        if any(registration.stage is not self.stage for registration in self.registrations):
            raise ValueError("every registration must target the fixture's stage")
        if sorted(self.expected_order) != sorted(ids):
            raise ValueError("expected_order must list exactly the registered hook_ids")
        # Deterministic order: mutation budget first (bounded cheap taps first), then
        # priority descending, then hook_id for a total order that cannot drift.
        derived = [
            registration.hook_id
            for registration in sorted(
                self.registrations,
                key=lambda r: (-r.priority, r.hook_id),
            )
        ]
        if derived != self.expected_order:
            raise ValueError(
                "expected_order must be priority-descending then hook_id ascending; "
                f"derived {derived!r}"
            )
        registered = set(ids)
        unknown = [
            record.hook_id
            for record in self.invocation_records
            if record.hook_id not in registered
        ]
        if unknown:
            raise ValueError(f"invocation records name unregistered hooks {unknown!r}")
        return self


__all__ = [
    "MAX_HOOK_MUTATION_BYTES",
    "MAX_HOOK_PRIORITY",
    "MAX_HOOK_TIMEOUT_MS",
    "MIN_HOOK_PRIORITY",
    "HookContractFixture",
    "HookInvocationRecord",
    "HookRegistration",
]
