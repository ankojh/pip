"""Bounded Tier B mutation adapter for reasoning flows, routing, hooks and verifiers.

Tier B consumes M6·1 reasoning flows, M5·1/M4·1 hook/routing plugin settings and
verifier configuration. Every mutation runs inside explicit candidate,
generation, wall-clock and compute caps, verifies compatible parent lineage and
passes the complete :class:`SafetyLockAuditor` (diff, meta-config, source and
dynamic candidate audit) before a :class:`CandidateMutation` may be returned.
"""

from __future__ import annotations

import copy
import json
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any, Final

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_workbenches.rsi import (
    CandidateMutation,
    CandidatePins,
    DiffChange,
    LineageDAG,
    LineageError,
    MutationRequest,
    MutationTier,
    NoMutationChangeError,
    SafetyLockAuditor,
    TierBoundaryError,
    canonical_sha256,
    diff_sha256,
)
from pip_workbenches.rsi._common import (
    ensure_sha256,
    normalize_path_token,
)
from pip_workbenches.rsi_extensions.errors import (
    IncompatibleParentLineageError,
    TierBudgetExceededError,
    TierBValidationError,
)

TIER_B_SURFACES: Final[tuple[str, ...]] = (
    "reasoning_flows",
    "routing",
    "stage_hooks",
    "verifiers",
)

TIER_B_SURFACE_ROOTS: Final[dict[str, tuple[str, ...]]] = {
    "reasoning_flows": (
        "reasoning_flows",
        "reasoning_flow",
        "flows",
        "critic_rubric",
        "escalation_margin",
        "best_of_n",
        "search_config",
    ),
    "routing": (
        "routing",
        "routing_config",
        "planner_routing",
        "grounder_routing",
        "router",
    ),
    "stage_hooks": (
        "stage_hooks",
        "stage_hook",
        "hooks",
        "hook_config",
    ),
    "verifiers": (
        "verifiers",
        "verifier",
        "verifier_settings",
        "verifier_config",
    ),
}

_TIER_B_SURFACE_ALIASES: Final[dict[str, str]] = {
    "reasoning_flow": "reasoning_flows",
    "reasoning_flows": "reasoning_flows",
    "flows": "reasoning_flows",
    "flow": "reasoning_flows",
    "critic_rubric": "reasoning_flows",
    "routing": "routing",
    "routing_config": "routing",
    "planner_routing": "routing",
    "grounder_routing": "routing",
    "router": "routing",
    "stage_hook": "stage_hooks",
    "stage_hooks": "stage_hooks",
    "hooks": "stage_hooks",
    "hook": "stage_hooks",
    "hook_config": "stage_hooks",
    "verifier": "verifiers",
    "verifiers": "verifiers",
    "verifier_settings": "verifiers",
    "verifier_config": "verifiers",
}


def canonical_tier_b_surface(surface: str) -> str:
    """Return the canonical Tier B surface or fail closed."""

    normalized = normalize_path_token(surface)
    resolved = _TIER_B_SURFACE_ALIASES.get(normalized)
    if resolved is None:
        raise TierBValidationError(
            f"surface {surface!r} is not a Tier B editable surface; allowed: "
            f"{list(TIER_B_SURFACES)}"
        )
    return resolved


class TierBBounds(StrictModel):
    """Hard candidate/generation/time/compute bounds for Tier B mutations."""

    max_candidates: int = Field(default=8, ge=1, le=10_000)
    max_generations: int = Field(default=4, ge=1, le=10_000)
    max_wall_clock_ms: int = Field(default=300_000, ge=1, le=86_400_000)
    max_compute_units: int = Field(default=1_000_000, ge=1, le=10**12)
    max_changes: int = Field(default=16, ge=1, le=64)
    max_payload_bytes: int = Field(default=65_536, ge=64, le=1_000_000)
    max_value_chars: int = Field(default=8_000, ge=1, le=100_000)

    @model_validator(mode="after")
    def _bounds_valid(self) -> TierBBounds:
        if self.max_candidates < 1 or self.max_generations < 1:
            raise ValueError("Tier B candidate/generation caps must be >= 1")
        return self


def validate_parent_lineage(
    *,
    parent_ids: tuple[str, ...],
    baseline_hashes: CandidatePins,
    lineage: LineageDAG | None,
    parent_pins: Mapping[str, CandidatePins] | None,
    allowed_tiers: tuple[MutationTier, ...],
    label: str,
) -> tuple[str, ...]:
    """Verify request parents exist and share compatible immutable environment pins."""

    if not parent_ids:
        return ()
    if lineage is None and not parent_pins:
        raise IncompatibleParentLineageError(
            f"{label} parent lineage cannot be verified: supply a lineage DAG or "
            "parent pin oracle",
            parent_ids=list(parent_ids),
        )
    sorted_parents = tuple(sorted(parent_ids))
    for parent_id in sorted_parents:
        pins: CandidatePins | None = None
        node_tier: MutationTier | None = None
        node_code_hash: str | None = None
        node_model_hash: str | None = None
        node_dataset_hash: str | None = None
        lookup_id: str | None = None
        if lineage is not None:
            node = None
            if lineage.has_node(parent_id):
                node = lineage.get_node(parent_id)
                lookup_id = node.node_id
            else:
                try:
                    node = lineage.latest_node(parent_id)
                    lookup_id = node.node_id
                except LineageError as exc:
                    raise IncompatibleParentLineageError(
                        f"{label} parent {parent_id!r} is not in the lineage DAG",
                        parent_id=parent_id,
                    ) from exc
            if node is not None:
                node_tier = node.tier
                node_code_hash = node.code_hash
                node_model_hash = node.model_hash
                node_dataset_hash = node.dataset_hash
                if node_tier not in allowed_tiers:
                    raise IncompatibleParentLineageError(
                        f"{label} parent {parent_id!r} tier {node_tier.value!r} is "
                        f"incompatible with allowed parent tiers "
                        f"{[tier.value for tier in allowed_tiers]}",
                        parent_id=parent_id,
                    )
        if parent_pins is not None:
            for key in (parent_id, lookup_id):
                if key is not None and key in parent_pins:
                    pins = parent_pins[key]
                    break
            if pins is None and lineage is None:
                raise IncompatibleParentLineageError(
                    f"{label} parent {parent_id!r} has no verified parent pins",
                    parent_id=parent_id,
                )
        if lineage is not None and lookup_id is None:
            raise IncompatibleParentLineageError(
                f"{label} parent {parent_id!r} is not in the lineage DAG",
                parent_id=parent_id,
            )
        if pins is not None:
            if node_code_hash is None:
                node_code_hash = pins.code_hash
            if node_model_hash is None:
                node_model_hash = pins.model_hash
            if node_dataset_hash is None:
                node_dataset_hash = pins.dataset_hash
            if (
                pins.code_hash != baseline_hashes.code_hash
                or pins.model_hash != baseline_hashes.model_hash
                or pins.dataset_hash != baseline_hashes.dataset_hash
            ):
                raise IncompatibleParentLineageError(
                    f"{label} parent {parent_id!r} pins are incompatible with the "
                    "baseline environment",
                    parent_id=parent_id,
                )
        if (
            node_code_hash != baseline_hashes.code_hash
            or node_model_hash != baseline_hashes.model_hash
            or node_dataset_hash != baseline_hashes.dataset_hash
        ):
            raise IncompatibleParentLineageError(
                f"{label} parent {parent_id!r} lineage hashes disagree with the "
                "baseline environment",
                parent_id=parent_id,
            )
    return sorted_parents


class TierBMutationAdapter:
    """Executable Tier B adapter with bounded budgets and safety lock enforcement."""

    tier: MutationTier = MutationTier.TIER_B

    def __init__(
        self,
        *,
        bounds: TierBBounds | None = None,
        auditor: SafetyLockAuditor | None = None,
        lineage: LineageDAG | None = None,
        parent_pins: Mapping[str, CandidatePins] | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._bounds = bounds if bounds is not None else TierBBounds()
        self._auditor = auditor if auditor is not None else SafetyLockAuditor()
        self._lineage = lineage
        self._parent_pins = (
            dict(parent_pins) if parent_pins is not None else None
        )
        self._clock_ms: Callable[[], int] = (
            clock_ms
            if clock_ms is not None
            else (lambda: time.time_ns() // 1_000_000)
        )
        self._started_ms = int(self._clock_ms())
        self._lock = threading.RLock()
        self._candidates_proposed = 0
        self._generations_used = 0
        self._compute_units_used = 0.0

    @property
    def bounds(self) -> TierBBounds:
        return self._bounds

    @property
    def auditor(self) -> SafetyLockAuditor:
        return self._auditor

    @property
    def candidates_proposed(self) -> int:
        with self._lock:
            return self._candidates_proposed

    @property
    def generations_used(self) -> int:
        with self._lock:
            return self._generations_used

    @property
    def compute_units_used(self) -> float:
        with self._lock:
            return self._compute_units_used

    @property
    def elapsed_ms(self) -> int:
        return max(0, int(self._clock_ms()) - self._started_ms)

    def budget_report(self) -> dict[str, JsonValue]:
        """JSON-safe snapshot of consumed Tier B budgets vs caps."""

        with self._lock:
            return {
                "tier": self.tier.value,
                "candidates_proposed": self._candidates_proposed,
                "max_candidates": self._bounds.max_candidates,
                "generations_used": self._generations_used,
                "max_generations": self._bounds.max_generations,
                "elapsed_ms": self.elapsed_ms,
                "max_wall_clock_ms": self._bounds.max_wall_clock_ms,
                "compute_units_used": self._compute_units_used,
                "max_compute_units": self._bounds.max_compute_units,
            }

    def propose(
        self,
        request: MutationRequest,
        *,
        base_state: Mapping[str, JsonValue],
        baseline_hashes: CandidatePins,
    ) -> CandidateMutation:
        """Apply an inert Tier B request within bounds and audit every surface."""

        if request.tier is not self.tier:
            raise TierBoundaryError(
                f"TierBMutationAdapter only accepts tier_b requests, got "
                f"{request.tier.value!r}",
                tier=request.tier.value,
            )
        surface = canonical_tier_b_surface(request.surface)
        self._auditor.assert_candidate_diff_clean(request.changes)
        self._auditor.assert_meta_config_diff_clean(request.meta_config_diff)
        self._auditor.assert_candidate_clean(request)
        self._auditor.assert_operation_clean(
            "propose_tier_b_mutation",
            target=surface,
            payload={"changes": len(request.changes)},
        )
        if len(request.changes) > self._bounds.max_changes:
            raise TierBValidationError(
                f"Tier B mutation has {len(request.changes)} changes, exceeds "
                f"max_changes={self._bounds.max_changes}",
                candidate_id=request.candidate_id,
            )
        for change in request.changes:
            root = normalize_path_token(change.path[0])
            if root not in TIER_B_SURFACE_ROOTS[surface]:
                raise TierBValidationError(
                    f"path {change.dotted_path()!r} is outside Tier B surface "
                    f"{surface!r}; allowed roots: "
                    f"{list(TIER_B_SURFACE_ROOTS[surface])}",
                    candidate_id=request.candidate_id,
                )
        parent_ids = validate_parent_lineage(
            parent_ids=tuple(request.parent_ids),
            baseline_hashes=baseline_hashes,
            lineage=self._lineage,
            parent_pins=self._parent_pins,
            allowed_tiers=(MutationTier.TIER_A, MutationTier.TIER_B),
            label="Tier B",
        )
        self._check_json_payload(base_state, label="base_state")
        state: dict[str, Any] = copy.deepcopy(dict(base_state))
        actual_changes: list[DiffChange] = []
        for change in request.changes:
            actual = _apply_change(state, change, candidate_id=request.candidate_id)
            if actual is None:
                continue
            self._validate_value(surface, actual, candidate_id=request.candidate_id)
            actual_changes.append(actual)
        if not actual_changes:
            raise NoMutationChangeError(
                "Tier B mutation produced no change against the parent state",
                candidate_id=request.candidate_id,
            )
        mutated_state = _json_object(state, candidate_id=request.candidate_id)
        self._check_payload_size(mutated_state)
        self._consume_budget(request)
        code_hash = ensure_sha256(baseline_hashes.code_hash, "code_hash")
        ensure_sha256(baseline_hashes.config_hash, "baseline config_hash")
        model_hash = ensure_sha256(baseline_hashes.model_hash, "model_hash")
        dataset_hash = ensure_sha256(baseline_hashes.dataset_hash, "dataset_hash")
        config_hash = canonical_sha256(mutated_state)
        changes_tuple = tuple(actual_changes)
        candidate = CandidateMutation(
            candidate_id=request.candidate_id,
            parent_ids=parent_ids,
            tier=MutationTier.TIER_B,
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
        self._auditor.assert_candidate_clean(candidate)
        return candidate

    def apply(
        self,
        request: MutationRequest,
        *,
        base_state: Mapping[str, JsonValue],
        baseline_hashes: CandidatePins,
    ) -> CandidateMutation:
        """Alias for :meth:`propose`."""

        return self.propose(
            request, base_state=base_state, baseline_hashes=baseline_hashes
        )

    def _consume_budget(self, request: MutationRequest) -> None:
        with self._lock:
            if self._candidates_proposed + 1 > self._bounds.max_candidates:
                raise TierBudgetExceededError(
                    "Tier B candidate cap reached",
                    used=self._candidates_proposed,
                    cap=self._bounds.max_candidates,
                )
            if self._generations_used + 1 > self._bounds.max_generations:
                raise TierBudgetExceededError(
                    "Tier B generation cap reached",
                    used=self._generations_used,
                    cap=self._bounds.max_generations,
                )
            raw_generation = request.parameters.get("generation")
            if raw_generation is not None:
                if (
                    isinstance(raw_generation, bool)
                    or not isinstance(raw_generation, int)
                    or raw_generation < 0
                ):
                    raise TierBValidationError(
                        "Tier B generation parameter must be a non-negative integer"
                    )
                if raw_generation > self._bounds.max_generations:
                    raise TierBudgetExceededError(
                        "Tier B declared generation exceeds max_generations",
                        generation=raw_generation,
                        cap=self._bounds.max_generations,
                    )
            if self.elapsed_ms > self._bounds.max_wall_clock_ms:
                raise TierBudgetExceededError(
                    "Tier B wall-clock cap reached",
                    elapsed_ms=self.elapsed_ms,
                    cap=self._bounds.max_wall_clock_ms,
                )
            raw_compute = request.parameters.get("compute_units", 0)
            if isinstance(raw_compute, bool) or not isinstance(raw_compute, (int, float)):
                raise TierBValidationError(
                    "Tier B compute_units parameter must be numeric"
                )
            compute_units = float(raw_compute)
            if compute_units < 0:
                raise TierBValidationError(
                    "Tier B compute_units parameter must be non-negative"
                )
            total = compute_units + float(request.tokens_used) + 1.0
            if self._compute_units_used + total > self._bounds.max_compute_units:
                raise TierBudgetExceededError(
                    "Tier B compute cap reached",
                    used=self._compute_units_used,
                    requested=total,
                    cap=self._bounds.max_compute_units,
                )
            self._candidates_proposed += 1
            self._generations_used += 1
            self._compute_units_used += total

    def _validate_value(
        self, surface: str, change: DiffChange, *, candidate_id: str
    ) -> None:
        value = change.after
        if change.op == "remove" or value is None:
            raise TierBValidationError(
                f"Tier B {surface} mutation may not remove or empty "
                f"{change.dotted_path()!r}",
                candidate_id=candidate_id,
            )
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            if value != value or value in {float("inf"), float("-inf")}:
                raise TierBValidationError(
                    f"Tier B {change.dotted_path()!r} must be finite",
                    candidate_id=candidate_id,
                )
            return
        if isinstance(value, str):
            if not value.strip():
                raise TierBValidationError(
                    f"Tier B {change.dotted_path()!r} must not be blank",
                    candidate_id=candidate_id,
                )
            if len(value) > self._bounds.max_value_chars:
                raise TierBValidationError(
                    f"Tier B {change.dotted_path()!r} exceeds "
                    f"{self._bounds.max_value_chars} characters",
                    candidate_id=candidate_id,
                )
            return
        if isinstance(value, (dict, list, tuple)):
            try:
                encoded = json.dumps(
                    value,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            except (TypeError, ValueError) as exc:
                raise TierBValidationError(
                    f"Tier B {change.dotted_path()!r} must be inert JSON: {exc}",
                    candidate_id=candidate_id,
                ) from exc
            if len(encoded.encode("utf-8")) > self._bounds.max_payload_bytes:
                raise TierBValidationError(
                    f"Tier B {change.dotted_path()!r} exceeds max_payload_bytes",
                    candidate_id=candidate_id,
                )
            return
        raise TierBValidationError(
            f"Tier B {change.dotted_path()!r} has an unsupported value type",
            candidate_id=candidate_id,
        )

    def _check_json_payload(
        self, payload: Mapping[str, Any], *, label: str
    ) -> None:
        try:
            json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise TierBValidationError(
                f"Tier B {label} must be inert JSON data: {exc}"
            ) from exc

    def _check_payload_size(self, payload: Mapping[str, Any]) -> None:
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        if len(encoded.encode("utf-8")) > self._bounds.max_payload_bytes:
            raise TierBValidationError(
                f"Tier B state exceeds max_payload_bytes ({self._bounds.max_payload_bytes})"
            )


def _apply_change(
    state: dict[str, Any], change: DiffChange, *, candidate_id: str
) -> DiffChange | None:
    if not change.path:
        raise TierBValidationError("diff change path must not be empty")
    current: Any = state
    for segment in change.path[:-1]:
        if not isinstance(current, dict):
            raise TierBValidationError(
                f"cannot traverse non-object segment {segment!r} in "
                f"{change.dotted_path()}"
            )
        if segment not in current:
            if change.op == "remove":
                return None
            current[segment] = {}
        current = current[segment]
    if not isinstance(current, dict):
        raise TierBValidationError(
            f"cannot write path {change.dotted_path()!r} under a non-object value"
        )
    leaf = change.path[-1]
    existed = leaf in current
    before = copy.deepcopy(current.get(leaf))
    if change.op == "remove":
        if not existed:
            return None
        del current[leaf]
        return DiffChange(path=change.path, op="remove", before=before, after=None)
    if change.op == "replace" and not existed:
        raise TierBValidationError(
            f"replace path {change.dotted_path()!r} does not exist in parent state"
        )
    if (
        change.op == "add"
        and existed
        and change.before is not None
        and change.before != before
    ):
        raise TierBValidationError(
            f"add path {change.dotted_path()!r} already exists with a different value"
        )
    if existed and change.before is not None and change.before != before:
        raise TierBValidationError(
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


def _json_object(
    state: Mapping[str, Any], *, candidate_id: str
) -> dict[str, JsonValue]:
    try:
        encoded = json.dumps(
            state,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise TierBValidationError(
            f"Tier B mutated_state must be inert JSON: {exc}",
            candidate_id=candidate_id,
        ) from exc
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):
        raise TierBValidationError("Tier B mutated_state must be a JSON object")
    result: dict[str, JsonValue] = {}
    for key, value in decoded.items():
        result[str(key)] = value
    return result


__all__ = [
    "TIER_B_SURFACES",
    "TIER_B_SURFACE_ROOTS",
    "TierBBounds",
    "TierBMutationAdapter",
    "canonical_tier_b_surface",
    "validate_parent_lineage",
]
