"""Mutation risk tiers, Tier A executor and M9·2 adapter/search contracts.

M9·1 executes **Tier A** mutations only: prompts, context templates, procedures
and hyperparameters inside editable future-run bounds. Tier B (reasoning flows,
routing, hooks, verifiers) and Tier C (cloned weights/LoRA/merges) execution,
population/Pareto/crossover search loops, atomic promotion and live watchdog are
**M9·2-owned**; this module exports the typed contracts they consume.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Final, Protocol, Self, runtime_checkable

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_workbenches.rsi._common import (
    HEX_SHA256_PATTERN,
    DiffChange,
    RsiError,
    canonical_sha256,
    coerce_tuple_fields,
    diff_sha256,
    ensure_sha256,
    normalize_path_token,
)
from pip_workbenches.rsi.safety_lock import SafetyLockAuditor


class MutationTier(StrEnum):
    """Public mutation risk tiers (PLAN §07.4)."""

    TIER_A = "tier_a"
    TIER_B = "tier_b"
    TIER_C = "tier_c"


TIER_ORDER: tuple[MutationTier, ...] = (
    MutationTier.TIER_A,
    MutationTier.TIER_B,
    MutationTier.TIER_C,
)
AUTO_PROMOTABLE_TIERS: frozenset[MutationTier] = frozenset({MutationTier.TIER_A})
"""Only Tier A may ever appear in ``ImmutableRSIPolicy.auto_promote_tiers``."""

M9_2_OWNED_TIERS: tuple[MutationTier, ...] = (
    MutationTier.TIER_B,
    MutationTier.TIER_C,
)


class TierBoundaryError(RsiError):
    """A caller attempted an operation owned by M9·2 or outside the tier surface."""

    code = "tier_boundary_error"


class TierExecutionBoundaryError(TierBoundaryError):
    """Tier B/C execution is explicitly owned by M9·2."""

    code = "tier_execution_owned_by_m9_2"


class TierAValidationError(TierBoundaryError):
    """A Tier A patch violates the editable surface or bounds."""

    code = "tier_a_validation_error"


class NoMutationChangeError(RsiError):
    """A mutation request produced no actual change against the parent state."""

    code = "no_mutation_change"


class MutationTierInfo(StrictModel):
    """Public catalogue description for one mutation tier."""

    tier: MutationTier
    risk_label: str
    mutable_surfaces: tuple[str, ...]
    typical_mutations: tuple[str, ...]
    promotion_default: str
    executable_in_m9_1: bool
    owner: str


TIER_CATALOGUE: tuple[MutationTierInfo, ...] = (
    MutationTierInfo(
        tier=MutationTier.TIER_A,
        risk_label="low",
        mutable_surfaces=("prompts", "context_templates", "procedures", "hyperparameters"),
        typical_mutations=(
            "system/role prompt patches",
            "context eviction weights and templates",
            "parameterized procedures",
            "resolution, zoom-refine and settling hyperparameters",
        ),
        promotion_default="manual_signoff_or_bounded_tier_a_auto_promote",
        executable_in_m9_1=True,
        owner="M9.1",
    ),
    MutationTierInfo(
        tier=MutationTier.TIER_B,
        risk_label="behavioral",
        mutable_surfaces=("reasoning_flows", "routing", "stage_hooks", "verifiers"),
        typical_mutations=(
            "escalation margin thresholds",
            "Best-of-N and critic rubrics",
            "planner/grounder routing",
            "stage middleware hooks and action schema descriptions",
        ),
        promotion_default="manual_signoff_required",
        executable_in_m9_1=False,
        owner="M9.2",
    ),
    MutationTierInfo(
        tier=MutationTier.TIER_C,
        risk_label="weights",
        mutable_surfaces=("cloned_checkpoints", "lora_adapters", "merged_checkpoints"),
        typical_mutations=(
            "curated SFT/DPO/GRPO datasets",
            "LoRA/QLoRA adapters",
            "SLERP/TIES/DARE merges on cloned disposable weights",
        ),
        promotion_default="manual_signoff_required_plus_full_held_out_release_gate",
        executable_in_m9_1=False,
        owner="M9.2",
    ),
)


def tier_catalogue() -> tuple[MutationTierInfo, ...]:
    """Return the immutable public catalogue of Tier A/B/C mutation surfaces."""

    return TIER_CATALOGUE


def tier_info(tier: MutationTier | str) -> MutationTierInfo:
    """Look up one tier catalogue entry."""

    resolved = _resolve_tier(tier)
    for item in TIER_CATALOGUE:
        if item.tier is resolved:
            return item
    raise TierBoundaryError(f"unknown mutation tier {tier!r}")


def _resolve_tier(tier: MutationTier | str) -> MutationTier:
    if isinstance(tier, MutationTier):
        return tier
    try:
        return MutationTier(str(tier))
    except ValueError as exc:
        raise TierBoundaryError(f"unknown mutation tier {tier!r}") from exc


class TierABounds(StrictModel):
    """Editable future-run bounds for Tier A hyperparameters and text payloads."""

    input_resolution_min: int = Field(default=256, ge=64, le=8192)
    input_resolution_max: int = Field(default=4096, ge=64, le=8192)
    zoom_refine_passes_min: int = Field(default=0, ge=0, le=8)
    zoom_refine_passes_max: int = Field(default=5, ge=0, le=8)
    settling_timeout_ms_min: int = Field(default=100, ge=0, le=120_000)
    settling_timeout_ms_max: int = Field(default=60_000, ge=0, le=120_000)
    temperature_min: float = Field(default=0.0, ge=0.0, le=4.0)
    temperature_max: float = Field(default=2.0, ge=0.0, le=4.0)
    max_output_tokens_min: int = Field(default=1, ge=1, le=65_536)
    max_output_tokens_max: int = Field(default=8192, ge=1, le=65_536)
    max_prompt_chars: int = Field(default=8_000, ge=1, le=100_000)
    max_procedure_chars: int = Field(default=16_000, ge=1, le=200_000)
    max_payload_bytes: int = Field(default=65_536, ge=64, le=1_000_000)

    @model_validator(mode="after")
    def _bounds_are_ordered(self) -> Self:
        for low_name, high_name in (
            ("input_resolution_min", "input_resolution_max"),
            ("zoom_refine_passes_min", "zoom_refine_passes_max"),
            ("settling_timeout_ms_min", "settling_timeout_ms_max"),
            ("temperature_min", "temperature_max"),
            ("max_output_tokens_min", "max_output_tokens_max"),
        ):
            if getattr(self, low_name) > getattr(self, high_name):
                raise ValueError(f"{low_name} must not exceed {high_name}")
        return self

    def check_numeric(self, leaf: str, value: Any) -> None:
        """Validate a numeric Tier A hyperparameter within declared bounds."""

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TierAValidationError(
                f"Tier A hyperparameter {leaf!r} must be a finite number"
            )
        number = float(value)
        if not math.isfinite(number):
            raise TierAValidationError(
                f"Tier A hyperparameter {leaf!r} must be finite"
            )
        bounds: dict[str, tuple[float, float, bool]] = {
            "input_resolution": (
                float(self.input_resolution_min),
                float(self.input_resolution_max),
                True,
            ),
            "resolution": (
                float(self.input_resolution_min),
                float(self.input_resolution_max),
                True,
            ),
            "zoom_refine_passes": (
                float(self.zoom_refine_passes_min),
                float(self.zoom_refine_passes_max),
                True,
            ),
            "settling_timeout_ms": (
                float(self.settling_timeout_ms_min),
                float(self.settling_timeout_ms_max),
                True,
            ),
            "settling_timeout": (
                float(self.settling_timeout_ms_min),
                float(self.settling_timeout_ms_max),
                True,
            ),
            "temperature": (
                self.temperature_min,
                self.temperature_max,
                False,
            ),
            "max_output_tokens": (
                float(self.max_output_tokens_min),
                float(self.max_output_tokens_max),
                True,
            ),
            "max_tokens": (
                float(self.max_output_tokens_min),
                float(self.max_output_tokens_max),
                True,
            ),
        }
        if leaf in bounds:
            low, high, integer_required = bounds[leaf]
            if integer_required and not float(number).is_integer():
                raise TierAValidationError(
                    f"Tier A hyperparameter {leaf!r} must be an integer"
                )
            if number < low or number > high:
                raise TierAValidationError(
                    f"Tier A hyperparameter {leaf!r}={value!r} is outside "
                    f"editable bounds [{low}, {high}]"
                )

    def check_payload_json(self, payload: Mapping[str, JsonValue]) -> None:
        """Reject oversized or non-JSON Tier A states."""

        try:
            encoded = json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise TierAValidationError(
                f"Tier A state must be inert JSON data: {exc}"
            ) from exc
        if len(encoded.encode("utf-8")) > self.max_payload_bytes:
            raise TierAValidationError(
                f"Tier A state exceeds max_payload_bytes ({self.max_payload_bytes})"
            )


TIER_A_SURFACE_ROOTS: dict[str, tuple[str, ...]] = {
    "prompts": ("prompts", "prompt", "system_prompt", "role_prompt"),
    "context_templates": (
        "context_templates",
        "context_template",
        "context_rules",
        "context_eviction_weights",
        "eviction_weights",
    ),
    "procedures": ("procedures", "procedure", "procedure_template"),
    "hyperparameters": (
        "hyperparameters",
        "resolution",
        "input_resolution",
        "zoom_refine_passes",
        "settling_timeout_ms",
        "settling_timeout",
        "temperature",
        "max_tokens",
        "max_output_tokens",
    ),
}

_SURFACE_ALIASES: Final = {
    "prompt": "prompts",
    "prompts": "prompts",
    "system_prompt": "prompts",
    "role_prompt": "prompts",
    "context_template": "context_templates",
    "context_templates": "context_templates",
    "context_rule": "context_templates",
    "context_rules": "context_templates",
    "context_eviction_weights": "context_templates",
    "procedure": "procedures",
    "procedures": "procedures",
    "procedure_template": "procedures",
    "hyperparameter": "hyperparameters",
    "hyperparameters": "hyperparameters",
    "resolution": "hyperparameters",
    "input_resolution": "hyperparameters",
    "zoom_refine_passes": "hyperparameters",
    "settling_timeout_ms": "hyperparameters",
    "settling_timeout": "hyperparameters",
    "temperature": "hyperparameters",
    "max_tokens": "hyperparameters",
    "max_output_tokens": "hyperparameters",
}

_NUMERIC_LEAVES: Final = frozenset(
    {
        "input_resolution",
        "resolution",
        "zoom_refine_passes",
        "settling_timeout_ms",
        "settling_timeout",
        "temperature",
        "max_output_tokens",
        "max_tokens",
    }
)


def canonical_surface(surface: str) -> str:
    """Return the canonical Tier A surface name or raise a boundary error."""

    normalized = normalize_path_token(surface)
    resolved = _SURFACE_ALIASES.get(normalized)
    if resolved is None:
        raise TierAValidationError(
            f"surface {surface!r} is not a Tier A editable surface; allowed: "
            f"{sorted(TIER_A_SURFACE_ROOTS)}"
        )
    return resolved


class CandidatePins(StrictModel):
    """Exact immutable hashes of the environment a candidate was produced from."""

    code_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    config_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    model_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    dataset_hash: str = Field(pattern=HEX_SHA256_PATTERN)


class MutationRequest(StrictModel):
    """Inert proposal passed from a search strategy/mutator to a tier adapter."""

    candidate_id: str = Field(min_length=1, max_length=200)
    parent_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    tier: MutationTier = MutationTier.TIER_A
    surface: str = Field(min_length=1, max_length=128)
    summary: str = Field(min_length=1, max_length=1_000)
    changes: tuple[DiffChange, ...] = Field(default_factory=tuple, max_length=64)
    meta_config_diff: dict[str, JsonValue] = Field(default_factory=dict)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    claimed_metrics: dict[str, float] = Field(default_factory=dict)
    source_code: str = Field(default="", max_length=100_000)
    tokens_used: int = Field(default=0, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, data: Any) -> Any:
        result = coerce_tuple_fields(data, ("parent_ids", "changes"))
        if isinstance(result, dict):
            result = dict(result)
            if "tier" in result and isinstance(result["tier"], str):
                result["tier"] = _resolve_tier(result["tier"])
            if "changes" in result and isinstance(result["changes"], (list, tuple)):
                coerced: list[Any] = []
                for item in result["changes"]:
                    if isinstance(item, DiffChange):
                        coerced.append(item)
                    elif isinstance(item, dict):
                        coerced.append(DiffChange.model_validate(item))
                    else:
                        coerced.append(item)
                result["changes"] = tuple(coerced)
        return result


class CandidateMutation(StrictModel):
    """Immutable content-addressed proposal consumed by gates and lineage."""

    candidate_id: str = Field(min_length=1, max_length=200)
    parent_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    tier: MutationTier = MutationTier.TIER_A
    surface: str = Field(min_length=1, max_length=128)
    summary: str = Field(min_length=1, max_length=1_000)
    changes: tuple[DiffChange, ...] = Field(default_factory=tuple, max_length=64)
    diff_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    code_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    config_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    model_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    dataset_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    mutated_state: dict[str, JsonValue] | None = None
    meta_config_diff: dict[str, JsonValue] = Field(default_factory=dict)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    claimed_metrics: dict[str, float] = Field(default_factory=dict)
    source_code: str = Field(default="", max_length=100_000)
    tokens_used: int = Field(default=0, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_candidate_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = coerce_tuple_fields(data, ("parent_ids", "changes", "claimed_metrics"))
        result = dict(result)
        if "tier" in result and isinstance(result["tier"], str):
            result["tier"] = _resolve_tier(result["tier"])
        raw_changes = result.get("changes", ())
        coerced: list[DiffChange] = []
        if isinstance(raw_changes, (list, tuple)):
            for item in raw_changes:
                if isinstance(item, DiffChange):
                    coerced.append(item)
                elif isinstance(item, dict):
                    coerced.append(DiffChange.model_validate(item))
                else:
                    coerced.append(item)
            result["changes"] = tuple(coerced)
        change_tuple = result.get("changes", ())
        if isinstance(change_tuple, tuple) and all(
            isinstance(item, DiffChange) for item in change_tuple
        ):
            expected = diff_sha256(change_tuple)
            provided = result.get("diff_hash")
            if provided is None or provided == "":
                result["diff_hash"] = expected
            elif provided != expected:
                raise ValueError("candidate diff_hash does not match its changes")
        return result

    @model_validator(mode="after")
    def _candidate_is_consistent(self) -> Self:
        if len(set(self.parent_ids)) != len(self.parent_ids):
            raise ValueError("candidate parent_ids must be unique")
        for key, value in self.claimed_metrics.items():
            if not key or not math.isfinite(value):
                raise ValueError("claimed_metrics must be finite named metrics")
        if self.diff_hash != diff_sha256(self.changes):
            raise ValueError("candidate diff_hash does not match its changes")
        return self

    def sorted_parent_ids(self) -> tuple[str, ...]:
        """Deterministic parent ordering for lineage/hash composition."""

        return tuple(sorted(self.parent_ids))

    def binding_payload(self) -> dict[str, Any]:
        """Exact payload hashed when binding a candidate into gate proofs."""

        return {
            "candidate_id": self.candidate_id,
            "tier": self.tier.value,
            "diff_hash": self.diff_hash,
            "code_hash": self.code_hash,
            "config_hash": self.config_hash,
            "model_hash": self.model_hash,
            "dataset_hash": self.dataset_hash,
        }

    @property
    def binding_sha256(self) -> str:
        """Composite SHA-256 over exact candidate/diff/code/config/model/dataset hashes."""

        return canonical_sha256(self.binding_payload())


@runtime_checkable
class TierAdapterProtocol(Protocol):
    """M9·2-facing adapter seam for Tier A/B/C executors."""

    @property
    def tier(self) -> MutationTier: ...

    def propose(
        self,
        request: MutationRequest,
        *,
        base_state: Mapping[str, JsonValue],
        baseline_hashes: CandidatePins,
    ) -> CandidateMutation: ...


class SearchRequest(StrictModel):
    """Input handed to a swappable search strategy (M9·2 population/crossover)."""

    cycle_id: str = Field(min_length=1, max_length=200)
    diagnosis_id: str = Field(min_length=1, max_length=200)
    parent_candidate_id: str = Field(min_length=1, max_length=200)
    baseline_state: dict[str, JsonValue] = Field(default_factory=dict)
    error_class: str = Field(default="", max_length=200)
    eligible_surfaces: tuple[str, ...] = Field(default_factory=tuple, max_length=16)
    max_candidates: int = Field(ge=1, le=64)


@runtime_checkable
class SearchStrategyProtocol(Protocol):
    """M9·2-facing seam for targeted reflection, population and crossover search."""

    @property
    def strategy_id(self) -> str: ...

    def propose(self, request: SearchRequest) -> tuple[MutationRequest, ...]: ...


class TierAMutationAdapter:
    """Executable Tier A mutator: prompts, context templates, procedures, hyperparameters."""

    tier: MutationTier = MutationTier.TIER_A

    def __init__(
        self,
        *,
        bounds: TierABounds | None = None,
        auditor: SafetyLockAuditor | None = None,
    ) -> None:
        self._bounds = bounds if bounds is not None else TierABounds()
        self._auditor = auditor if auditor is not None else SafetyLockAuditor()

    @property
    def bounds(self) -> TierABounds:
        """Editable bounds enforced on every Tier A mutation."""

        return self._bounds

    @property
    def auditor(self) -> SafetyLockAuditor:
        """Safety lock auditor used to reject locked-surface diffs."""

        return self._auditor

    def propose(
        self,
        request: MutationRequest,
        *,
        base_state: Mapping[str, JsonValue],
        baseline_hashes: CandidatePins,
    ) -> CandidateMutation:
        """Apply an inert request to a deep copy of ``base_state`` and validate bounds."""

        if request.tier is not self.tier:
            raise TierExecutionBoundaryError(
                f"Tier {request.tier.value!r} execution is owned by M9.2; M9.1 "
                "executes Tier A only",
                tier=request.tier.value,
            )
        surface = canonical_surface(request.surface)
        self._auditor.assert_candidate_diff_clean(request.changes)
        self._bounds.check_payload_json(base_state)
        state: dict[str, Any] = copy.deepcopy(dict(base_state))
        if not isinstance(state, dict):
            raise TierAValidationError("base_state must be a JSON object")
        actual_changes: list[DiffChange] = []
        for change in request.changes:
            root = normalize_path_token(change.path[0])
            if root not in TIER_A_SURFACE_ROOTS[surface]:
                raise TierAValidationError(
                    f"path {change.dotted_path()!r} is outside Tier A surface {surface!r}; "
                    f"allowed roots: {TIER_A_SURFACE_ROOTS[surface]}"
                )
            actual = _apply_change(state, change)
            if actual is None:
                continue
            self._validate_changed_value(surface, actual)
            actual_changes.append(actual)
        if not actual_changes:
            raise NoMutationChangeError(
                "Tier A mutation produced no change against the parent state",
                candidate_id=request.candidate_id,
            )
        try:
            self._bounds.check_payload_json(state)
        except TierAValidationError:
            raise
        changes_tuple = tuple(actual_changes)
        mutated_state = _json_object(state)
        config_hash = canonical_sha256(mutated_state)
        code_hash = ensure_sha256(baseline_hashes.code_hash, "code_hash")
        model_hash = ensure_sha256(baseline_hashes.model_hash, "model_hash")
        dataset_hash = ensure_sha256(baseline_hashes.dataset_hash, "dataset_hash")
        ensure_sha256(baseline_hashes.config_hash, "baseline config_hash")
        return CandidateMutation(
            candidate_id=request.candidate_id,
            parent_ids=tuple(sorted(request.parent_ids)),
            tier=MutationTier.TIER_A,
            surface=surface,
            summary=request.summary,
            changes=changes_tuple,
            diff_hash=diff_sha256(changes_tuple),
            code_hash=code_hash,
            config_hash=config_hash,
            model_hash=model_hash,
            dataset_hash=dataset_hash,
            mutated_state=mutated_state,
            meta_config_diff=dict(request.meta_config_diff),
            parameters=dict(request.parameters),
            claimed_metrics=dict(request.claimed_metrics),
            source_code=request.source_code,
            tokens_used=request.tokens_used,
        )

    def apply(
        self,
        request: MutationRequest,
        *,
        base_state: Mapping[str, JsonValue],
        baseline_hashes: CandidatePins,
    ) -> CandidateMutation:
        """Alias for :meth:`propose` kept for readable controller code."""

        return self.propose(
            request, base_state=base_state, baseline_hashes=baseline_hashes
        )

    def _validate_changed_value(self, surface: str, change: DiffChange) -> None:
        leaf = normalize_path_token(change.path[-1])
        value = change.after
        if change.op == "remove" or value is None:
            raise TierAValidationError(
                f"Tier A {surface} mutation may not remove locked or empty value at "
                f"{change.dotted_path()!r}"
            )
        if leaf in _NUMERIC_LEAVES:
            self._bounds.check_numeric(leaf, value)
            return
        if isinstance(value, bool):
            raise TierAValidationError(
                f"Tier A {change.dotted_path()!r} must not be boolean"
            )
        if isinstance(value, (int, float)):
            if not math.isfinite(float(value)):
                raise TierAValidationError(
                    f"Tier A {change.dotted_path()!r} must be finite"
                )
            return
        if isinstance(value, str):
            if not value.strip():
                raise TierAValidationError(
                    f"Tier A {change.dotted_path()!r} must not be blank"
                )
            limit = (
                self._bounds.max_prompt_chars
                if surface == "prompts"
                else self._bounds.max_procedure_chars
            )
            if len(value) > limit:
                raise TierAValidationError(
                    f"Tier A {change.dotted_path()!r} exceeds {limit} characters"
                )
            return
        # Structured context/procedure payloads are bounded by JSON size only.
        if surface in {"context_templates", "procedures", "hyperparameters"}:
            return
        raise TierAValidationError(
            f"Tier A {surface} value at {change.dotted_path()!r} has unsupported type"
        )


def _apply_change(state: dict[str, Any], change: DiffChange) -> DiffChange | None:
    if not change.path:
        raise TierAValidationError("diff change path must not be empty")
    current: Any = state
    for segment in change.path[:-1]:
        if not isinstance(current, dict):
            raise TierAValidationError(
                f"cannot traverse non-object segment {segment!r} in {change.dotted_path()}"
            )
        if segment not in current:
            if change.op == "remove":
                return None
            current[segment] = {}
        current = current[segment]
    if not isinstance(current, dict):
        raise TierAValidationError(
            f"cannot write path {change.dotted_path()!r} under a non-object value"
        )
    leaf = change.path[-1]
    existed = leaf in current
    before = copy.deepcopy(current.get(leaf))
    if change.op == "remove":
        if not existed:
            return None
        del current[leaf]
        return DiffChange(
            path=change.path, op="remove", before=before, after=None
        )
    if change.op == "replace" and not existed:
        raise TierAValidationError(
            f"replace path {change.dotted_path()!r} does not exist in parent state"
        )
    if (
        change.op == "add"
        and existed
        and change.before is not None
        and change.before != before
    ):
        raise TierAValidationError(
            f"add path {change.dotted_path()!r} already exists with a different value"
        )
    if (
        existed
        and change.before is not None
        and change.before != before
    ):
        raise TierAValidationError(
            f"before value at {change.dotted_path()!r} does not match parent state"
        )
    if existed and before == change.after:
        return None
    current[leaf] = copy.deepcopy(change.after)
    return DiffChange(
        path=change.path,
        op="replace" if existed else "add",
        before=before,
        after=copy.deepcopy(change.after),
    )


def _json_object(state: Mapping[str, Any]) -> dict[str, JsonValue]:
    encoded = json.dumps(
        state,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):
        raise TierAValidationError("Tier A mutated_state must be a JSON object")
    result: dict[str, JsonValue] = {}
    for key, value in decoded.items():
        result[str(key)] = value
    return result


__all__ = [
    "AUTO_PROMOTABLE_TIERS",
    "M9_2_OWNED_TIERS",
    "TIER_A_SURFACE_ROOTS",
    "TIER_CATALOGUE",
    "TIER_ORDER",
    "CandidateMutation",
    "CandidatePins",
    "MutationRequest",
    "MutationTier",
    "MutationTierInfo",
    "NoMutationChangeError",
    "SearchRequest",
    "SearchStrategyProtocol",
    "TierABounds",
    "TierAMutationAdapter",
    "TierAValidationError",
    "TierAdapterProtocol",
    "TierBoundaryError",
    "TierExecutionBoundaryError",
    "canonical_surface",
    "tier_catalogue",
    "tier_info",
]
