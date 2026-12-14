"""Pareto archive and bounded multi-parent crossover search (M9·2).

Search is gated on a prior passing Tier A baseline: constructing or calling a
search strategy without a verified Tier A gate bundle raises
:class:`TierABaselineRequiredError`. Archive maintenance is deterministic over
primary lift, cost/latency and anti-regression margins. Multi-parent crossover
merges only complementary diffs and fails closed with
:class:`CrossoverConflictError` for overlapping or incompatible diffs unless the
caller provides an explicit per-path conflict resolution.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final

from pydantic import Field

from pip_core.schemas import JsonValue, StrictModel
from pip_workbenches.rsi import (
    CandidateMutation,
    DiffChange,
    GateContractError,
    GateDecisionBundle,
    GateStageStatus,
    GateVerdict,
    LineageDAG,
    LineageNode,
    MutationRequest,
    MutationTier,
    ParetoArchive,
    SafetyLockAuditor,
    SearchRequest,
    canonical_sha256,
    diff_sha256,
)
from pip_workbenches.rsi_extensions.errors import (
    CrossoverConflictError,
    SearchBudgetExceededError,
    SearchStrategyError,
    TierABaselineRequiredError,
)
from pip_workbenches.rsi_extensions.tier_b import (
    TIER_B_SURFACES,
    canonical_tier_b_surface,
)

DEFAULT_PARETO_OBJECTIVES: Final[dict[str, bool]] = {
    "primary_lift": True,
    "cost_or_latency": False,
    "anti_regression_margin": True,
}

_TIER_A_DEFAULT_SURFACES: Final[tuple[str, ...]] = (
    "prompts",
    "context_templates",
    "procedures",
    "hyperparameters",
)
_TIER_C_DEFAULT_SURFACES: Final[tuple[str, ...]] = (
    "cloned_checkpoints",
    "lora_adapters",
    "merged_checkpoints",
)

_TIER_A_ROOT_BY_SURFACE: Final[dict[str, tuple[str, ...]]] = {
    "prompts": ("system_prompt", "role_prompt", "prompt", "prompts"),
    "context_templates": (
        "context_templates",
        "context_template",
        "context_rules",
        "eviction_weights",
    ),
    "procedures": ("procedures", "procedure", "procedure_template"),
    "hyperparameters": (
        "hyperparameters",
        "resolution",
        "input_resolution",
        "zoom_refine_passes",
        "settling_timeout_ms",
        "temperature",
        "max_output_tokens",
    ),
}


class SearchBounds(StrictModel):
    """Bounded search caps for generation/candidate/time/compute and crossover."""

    max_total_candidates: int = Field(default=64, ge=1, le=10_000)
    max_generations: int = Field(default=8, ge=1, le=10_000)
    max_wall_clock_ms: int = Field(default=300_000, ge=1, le=86_400_000)
    max_compute_units: int = Field(default=1_000_000, ge=1, le=10**12)
    max_parents_per_crossover: int = Field(default=4, ge=2, le=32)
    max_archive_entries: int = Field(default=256, ge=1, le=10_000)
    max_merged_changes: int = Field(default=64, ge=1, le=64)


class ParetoRecord(StrictModel):
    """One deterministic archive record with candidate identity and objectives."""

    candidate_id: str = Field(min_length=1, max_length=200)
    node_id: str = Field(min_length=64, max_length=64)
    tier: MutationTier
    surface: str = Field(min_length=1, max_length=128)
    diff_hash: str = Field(min_length=64, max_length=64)
    objectives: dict[str, float] = Field(min_length=1)
    pareto_rank: int = Field(ge=0)
    is_frontier: bool


def _validate_tier_a_baseline(bundle: GateDecisionBundle) -> GateDecisionBundle:
    if not isinstance(bundle, GateDecisionBundle):
        raise TierABaselineRequiredError(
            "a GateDecisionBundle for a passing Tier A baseline is required"
        )
    try:
        bundle.verify_digest()
        rebuilt = GateDecisionBundle.model_validate(bundle.model_dump(mode="json"))
        rebuilt.verify_digest()
    except GateContractError as exc:
        raise TierABaselineRequiredError(
            f"Tier A baseline gate bundle failed digest verification: {exc}"
        ) from exc
    except Exception as exc:
        raise TierABaselineRequiredError(
            f"Tier A baseline gate bundle could not be verified: {exc}"
        ) from exc
    if bundle.tier is not MutationTier.TIER_A:
        raise TierABaselineRequiredError(
            f"baseline bundle tier is {bundle.tier.value!r}; Tier A baseline required"
        )
    if not bundle.gates_1_through_4_passed:
        raise TierABaselineRequiredError(
            "Tier A baseline must pass gates 1 through 4 before search may start",
            verdict=bundle.verdict.value,
            rejection_reasons=list(bundle.rejection_reasons),
        )
    if bundle.verdict not in {GateVerdict.PASS, GateVerdict.AWAITING_SIGN_OFF}:
        raise TierABaselineRequiredError(
            f"Tier A baseline verdict {bundle.verdict.value!r} did not pass",
            rejection_reasons=list(bundle.rejection_reasons),
        )
    if any(
        stage.status is not GateStageStatus.PASSED for stage in bundle.stages[:4]
    ):
        raise TierABaselineRequiredError(
            "Tier A baseline gates 1..4 are not all passed"
        )
    return bundle


class DeterministicParetoArchive:
    """Deterministic non-dominated archive over M9·1 lineage nodes."""

    def __init__(
        self,
        *,
        objectives: Mapping[str, bool | str] | None = None,
        lineage: LineageDAG | None = None,
        max_entries: int = 256,
    ) -> None:
        self._objectives, self._maximize = _normalize_objectives(objectives)
        self._lineage = lineage if lineage is not None else LineageDAG()
        self._max_entries = max_entries
        self._candidates: dict[str, CandidateMutation] = {}
        self._records: dict[str, ParetoRecord] = {}
        self._lock = threading.RLock()

    @property
    def lineage(self) -> LineageDAG:
        return self._lineage

    @property
    def objectives(self) -> tuple[str, ...]:
        return self._objectives

    @property
    def maximize(self) -> dict[str, bool]:
        return dict(self._maximize)

    def add_candidate(
        self,
        candidate: CandidateMutation,
        metrics: Mapping[str, float],
        *,
        gate_verdict: str | None = None,
        status: str | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> LineageNode:
        """Record one candidate and recompute deterministic Pareto ranks."""

        clean_metrics = _clean_objective_metrics(metrics, self._objectives)
        with self._lock:
            if (
                candidate.candidate_id not in self._candidates
                and len(self._candidates) >= self._max_entries
            ):
                raise SearchBudgetExceededError(
                    "Pareto archive entry cap reached",
                    cap=self._max_entries,
                )
            node_metadata: dict[str, JsonValue] = dict(metadata or {})
            node_metadata.setdefault("tier", candidate.tier.value)
            node_metadata.setdefault("surface", candidate.surface)
            node_metadata.setdefault("candidate_id", candidate.candidate_id)
            node_metadata.setdefault("diff_hash", candidate.diff_hash)
            node = self._lineage.add_node(
                candidate_id=candidate.candidate_id,
                parent_ids=candidate.parent_ids,
                tier=candidate.tier,
                diff_hash=candidate.diff_hash,
                code_hash=candidate.code_hash,
                config_hash=candidate.config_hash,
                model_hash=candidate.model_hash,
                dataset_hash=candidate.dataset_hash,
                metrics=clean_metrics,
                gate_verdict=gate_verdict,
                status=status or "candidate",
                metadata=node_metadata,
            )
            self._candidates[candidate.candidate_id] = candidate
            self._recompute_ranks_locked()
            return node

    def _recompute_ranks_locked(self) -> None:
        archive = self._lineage.pareto_archive(objectives=dict(self._maximize))
        rank_by_node = {entry.node_id: entry.pareto_rank for entry in archive.entries}
        values_by_candidate = {
            entry.candidate_id: dict(entry.objective_values)
            for entry in archive.entries
        }
        updated: dict[str, ParetoRecord] = {}
        for candidate_id in sorted(self._candidates):
            candidate = self._candidates[candidate_id]
            latest = self._lineage.latest_node(candidate_id)
            rank = rank_by_node.get(latest.node_id, len(rank_by_node))
            values = values_by_candidate.get(
                candidate_id,
                {name: latest.metrics[name] for name in self._objectives},
            )
            updated[candidate_id] = ParetoRecord(
                candidate_id=candidate_id,
                node_id=latest.node_id,
                tier=candidate.tier,
                surface=candidate.surface,
                diff_hash=candidate.diff_hash,
                objectives=values,
                pareto_rank=rank,
                is_frontier=rank == 0,
            )
        self._records = updated

    def archive(self) -> ParetoArchive:
        """M9·1 Pareto archive metadata over the current deterministic archive."""

        with self._lock:
            return self._lineage.pareto_archive(objectives=dict(self._maximize))

    def entries(self) -> tuple[ParetoRecord, ...]:
        with self._lock:
            return tuple(
                sorted(
                    self._records.values(),
                    key=lambda item: (
                        item.pareto_rank,
                        item.candidate_id,
                        item.node_id,
                    ),
                )
            )

    def frontier(self) -> tuple[ParetoRecord, ...]:
        with self._lock:
            return tuple(
                record for record in self.entries() if record.is_frontier
            )

    def frontier_candidates(self) -> tuple[CandidateMutation, ...]:
        with self._lock:
            return tuple(
                self._candidates[record.candidate_id]
                for record in self.entries()
                if record.is_frontier
            )

    def rank_for(self, candidate_id: str) -> int:
        with self._lock:
            if candidate_id not in self._records:
                raise SearchStrategyError(
                    f"candidate {candidate_id!r} is not in the Pareto archive"
                )
            return self._records[candidate_id].pareto_rank

    def candidate(self, candidate_id: str) -> CandidateMutation:
        with self._lock:
            if candidate_id not in self._candidates:
                raise SearchStrategyError(
                    f"candidate {candidate_id!r} is not in the Pareto archive"
                )
            return self._candidates[candidate_id]

    def metrics_for(self, candidate_id: str) -> dict[str, float]:
        with self._lock:
            if candidate_id not in self._records:
                raise SearchStrategyError(
                    f"candidate {candidate_id!r} is not in the Pareto archive"
                )
            return dict(self._records[candidate_id].objectives)


def _normalize_objectives(
    objectives: Mapping[str, bool | str] | None,
) -> tuple[tuple[str, ...], dict[str, bool]]:
    raw: Mapping[str, bool | str] = (
        dict(DEFAULT_PARETO_OBJECTIVES) if objectives is None else dict(objectives)
    )
    if not raw:
        raise SearchStrategyError("Pareto archive requires at least one objective")
    names = tuple(sorted(str(key) for key in raw))
    maximize: dict[str, bool] = {}
    for key, direction in raw.items():
        if isinstance(direction, bool):
            maximize[str(key)] = direction
        else:
            normalized = str(direction).strip().lower()
            if normalized in {"max", "maximize", "higher", "higher_is_better"}:
                maximize[str(key)] = True
            elif normalized in {"min", "minimize", "lower", "lower_is_better"}:
                maximize[str(key)] = False
            else:
                raise SearchStrategyError(
                    f"unknown Pareto direction {direction!r} for {key!r}"
                )
    return names, maximize


def _clean_objective_metrics(
    metrics: Mapping[str, float], objectives: tuple[str, ...]
) -> dict[str, float]:
    result: dict[str, float] = {}
    for name in objectives:
        if name not in metrics:
            raise SearchStrategyError(
                f"Pareto candidate is missing required objective {name!r}"
            )
        value = metrics[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SearchStrategyError(
                f"Pareto objective {name!r} must be numeric"
            )
        number = float(value)
        if not math.isfinite(number):
            raise SearchStrategyError(
                f"Pareto objective {name!r} must be finite"
            )
        result[name] = number
    return result


def _paths_overlap(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    width = min(len(left), len(right))
    return left[:width] == right[:width]


def _prefix_of(left: tuple[str, ...], right: tuple[str, ...]) -> tuple[str, ...]:
    width = min(len(left), len(right))
    return left[:width] if left[:width] == right[:width] else ()


def _normalize_resolution_value(
    value: str | DiffChange | Mapping[str, Any] | Sequence[Any],
) -> str | tuple[DiffChange, ...]:
    if isinstance(value, str):
        return value
    if isinstance(value, DiffChange):
        return (value,)
    if isinstance(value, Mapping):
        return (
            DiffChange.model_validate(
                {
                    "path": value.get("path", ()),
                    "op": value.get("op", "replace"),
                    "before": value.get("before"),
                    "after": value.get("after"),
                }
            ),
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        changes: list[DiffChange] = []
        for item in value:
            if isinstance(item, DiffChange):
                changes.append(item)
            elif isinstance(item, Mapping):
                changes.append(DiffChange.model_validate(dict(item)))
            else:
                raise CrossoverConflictError(
                    "crossover resolution sequence entries must be DiffChange/dict"
                )
        if not changes:
            raise CrossoverConflictError(
                "crossover resolution sequence must not be empty"
            )
        return tuple(changes)
    raise CrossoverConflictError(
        "crossover resolution must be a parent candidate id or DiffChange(s)"
    )


def merge_complementary_diffs(
    parents: Sequence[CandidateMutation],
    *,
    resolutions: Mapping[str, Any] | None = None,
    max_parents: int = 4,
    max_merged_changes: int = 64,
    auditor: SafetyLockAuditor | None = None,
) -> tuple[DiffChange, ...]:
    """Merge complementary parent diffs; reject overlaps unless explicitly resolved."""

    active_auditor = auditor if auditor is not None else SafetyLockAuditor()
    parent_list = list(parents)
    if len(parent_list) < 2:
        raise CrossoverConflictError(
            "multi-parent crossover requires at least two parents"
        )
    if len(parent_list) > max_parents:
        raise CrossoverConflictError(
            f"multi-parent crossover exceeds max_parents={max_parents}",
            conflict_kind="too_many_parents",
            reason="too_many_parents",
        )
    parent_ids = [parent.candidate_id for parent in parent_list]
    if len(set(parent_ids)) != len(parent_ids):
        raise CrossoverConflictError(
            "crossover parent candidate ids must be unique",
            conflict_kind="duplicate_parent",
            reason="duplicate_parent",
        )
    # Locked surfaces and unsafe meta-config snippets must never be merged.
    for parent in parent_list:
        active_auditor.assert_candidate_diff_clean(parent.changes)
        active_auditor.assert_meta_config_diff_clean(parent.meta_config_diff)
        active_auditor.assert_candidate_clean(parent)
        if parent.meta_config_diff:
            raise CrossoverConflictError(
                f"crossover parent {parent.candidate_id!r} carries meta-config edits; "
                "configuration/policy crossover requires separate explicit review",
                conflicts=(
                    {
                        "reason": "meta_config_crossover_forbidden",
                        "parent_id": parent.candidate_id,
                    },
                ),
                conflict_kind="meta_config_crossover_forbidden",
                reason="meta_config_crossover_forbidden",
            )
    reference = parent_list[0]
    for parent in parent_list[1:]:
        for field_name in ("tier", "surface"):
            if getattr(parent, field_name) != getattr(reference, field_name):
                raise CrossoverConflictError(
                    f"crossover parents disagree on {field_name}: "
                    f"{getattr(reference, field_name)!r} vs "
                    f"{getattr(parent, field_name)!r}",
                    conflicts=(
                        {
                            "reason": f"incompatible_{field_name}",
                            "parent_ids": [reference.candidate_id, parent.candidate_id],
                        },
                    ),
                    conflict_kind=f"incompatible_{field_name}",
                    reason=f"incompatible_{field_name}",
                )
        for field_name in ("code_hash", "model_hash", "dataset_hash"):
            if getattr(parent, field_name) != getattr(reference, field_name):
                raise CrossoverConflictError(
                    f"crossover parents are incompatible on {field_name}",
                    conflicts=(
                        {
                            "reason": f"incompatible_{field_name}",
                            "parent_ids": [reference.candidate_id, parent.candidate_id],
                        },
                    ),
                    conflict_kind=f"incompatible_{field_name}",
                    reason=f"incompatible_{field_name}",
                )
    # Internal overlap inside one parent is also rejected.
    for parent in parent_list:
        seen_paths: list[tuple[str, ...]] = []
        for change in parent.changes:
            for existing in seen_paths:
                if _paths_overlap(existing, change.path):
                    raise CrossoverConflictError(
                        f"parent {parent.candidate_id!r} has internally overlapping "
                        f"diff paths {'.'.join(existing)!r} and "
                        f"{change.dotted_path()!r}",
                        conflicts=(
                            {
                                "path": ".".join(_prefix_of(existing, change.path)),
                                "parent_ids": [parent.candidate_id],
                                "reason": "internal_overlap",
                            },
                        ),
                        conflict_kind="internal_overlap",
                        reason="internal_overlap",
                    )
            seen_paths.append(change.path)
    # Build conflicts across parents.
    conflicts_by_prefix: dict[
        tuple[str, ...], dict[str, Any]
    ] = {}
    changes_by_parent: dict[str, tuple[DiffChange, ...]] = {
        parent.candidate_id: tuple(parent.changes) for parent in parent_list
    }
    for index, left in enumerate(parent_list):
        for right in parent_list[index + 1 :]:
            for left_change in left.changes:
                for right_change in right.changes:
                    if not _paths_overlap(left_change.path, right_change.path):
                        continue
                    prefix = _prefix_of(left_change.path, right_change.path)
                    key = prefix
                    bucket = conflicts_by_prefix.setdefault(
                        key,
                        {
                            "path": ".".join(prefix),
                            "path_segments": list(prefix),
                            "parent_ids": set(),
                            "changes": [],
                            "reason": (
                                "duplicate_path"
                                if left_change.path == right_change.path
                                else "overlapping_path"
                            ),
                        },
                    )
                    bucket["parent_ids"].update(
                        {left.candidate_id, right.candidate_id}
                    )
                    bucket["changes"].append(
                        (left.candidate_id, left_change)
                    )
                    bucket["changes"].append(
                        (right.candidate_id, right_change)
                    )
    if conflicts_by_prefix:
        if resolutions is None:
            conflicts = [
                {
                    "path": str(bucket["path"]),
                    "path_segments": bucket["path_segments"],
                    "parent_ids": sorted(bucket["parent_ids"]),
                    "reason": bucket["reason"],
                }
                for _, bucket in sorted(conflicts_by_prefix.items())
            ]
            raise CrossoverConflictError(
                "multi-parent crossover found overlapping/incompatible diffs; "
                "explicit conflict resolution is required: "
                + ", ".join(str(item["path"]) for item in conflicts),
                conflicts=tuple(conflicts),
                conflict_kind="overlapping_diff",
                reason="overlapping_diff",
            )
        normalized_resolutions: dict[str, Any] = {}
        for resolution_key, value in resolutions.items():
            if not isinstance(resolution_key, str) or not resolution_key.strip():
                raise CrossoverConflictError(
                    "crossover resolution keys must be non-empty dotted paths"
                )
            normalized_resolutions[resolution_key.strip()] = value
        resolved_changes: list[DiffChange] = []
        handled_prefixes: list[tuple[str, ...]] = []
        for prefix, bucket in sorted(conflicts_by_prefix.items()):
            dotted = str(bucket["path"])
            if prefix in handled_prefixes or any(
                _paths_overlap(prefix, handled) for handled in handled_prefixes
            ):
                continue
            if dotted not in normalized_resolutions:
                raise CrossoverConflictError(
                    f"crossover conflict at {dotted!r} is unresolved; provide an "
                    "explicit resolution selecting one parent or replacement change",
                    conflicts=(
                        {
                            "path": dotted,
                            "path_segments": list(prefix),
                            "parent_ids": sorted(bucket["parent_ids"]),
                            "reason": "unresolved_conflict",
                        },
                    ),
                    conflict_kind="unresolved_conflict",
                    reason="unresolved_conflict",
                )
            resolution = _normalize_resolution_value(
                normalized_resolutions[dotted]
            )
            if isinstance(resolution, str):
                if resolution not in changes_by_parent:
                    raise CrossoverConflictError(
                        f"crossover resolution for {dotted!r} names unknown parent "
                        f"{resolution!r}",
                        conflict_kind="unknown_parent_resolution",
                        reason="unknown_parent_resolution",
                    )
                selected = [
                    change
                    for change in changes_by_parent[resolution]
                    if _paths_overlap(change.path, prefix)
                ]
                if not selected:
                    raise CrossoverConflictError(
                        f"parent {resolution!r} does not contain a change for "
                        f"conflict path {dotted!r}",
                        conflict_kind="empty_resolution",
                        reason="empty_resolution",
                    )
                # Nested conflicts handled under this prefix are now resolved.
                resolved_changes.extend(selected)
            else:
                for change in resolution:
                    active_auditor.assert_candidate_diff_clean((change,))
                    if not _paths_overlap(change.path, prefix):
                        raise CrossoverConflictError(
                            f"replacement change {change.dotted_path()!r} does not "
                            f"address conflict path {dotted!r}",
                            conflict_kind="resolution_path_mismatch",
                            reason="resolution_path_mismatch",
                        )
                    resolved_changes.append(change)
            handled_prefixes.append(prefix)
        # Add non-conflicting changes from every parent.
        for parent in parent_list:
            for change in parent.changes:
                if any(_paths_overlap(change.path, prefix) for prefix in conflicts_by_prefix):
                    continue
                resolved_changes.append(change)
        final_changes = resolved_changes
    else:
        final_changes = [
            change for parent in parent_list for change in parent.changes
        ]
    # Deduplicate identical changes deterministically, reject any remaining overlap.
    deduped: dict[tuple[tuple[str, ...], str, str, str], DiffChange] = {}
    for change in final_changes:
        dedup_key = (
            change.path,
            change.op,
            canonical_sha256(change.before),
            canonical_sha256(change.after),
        )
        deduped.setdefault(dedup_key, change)
    ordered = sorted(
        deduped.values(),
        key=lambda item: (item.path, item.op, canonical_sha256(item.after)),
    )
    for index, change in enumerate(ordered):
        for other in ordered[index + 1 :]:
            if _paths_overlap(change.path, other.path):
                raise CrossoverConflictError(
                    f"resolved crossover still contains overlapping diffs "
                    f"{change.dotted_path()!r} and {other.dotted_path()!r}",
                    conflict_kind="unresolved_overlap",
                    reason="unresolved_overlap",
                )
    if not ordered:
        raise CrossoverConflictError(
            "crossover produced no changes",
            conflict_kind="empty_crossover",
            reason="empty_crossover",
        )
    if len(ordered) > max_merged_changes:
        raise CrossoverConflictError(
            f"crossover merged {len(ordered)} changes, exceeds "
            f"max_merged_changes={max_merged_changes}",
            conflict_kind="too_many_changes",
            reason="too_many_changes",
        )
    active_auditor.assert_candidate_diff_clean(tuple(ordered))
    return tuple(ordered)


class ParetoSearchStrategy:
    """Deterministic Pareto-archive + multi-parent crossover search strategy."""

    strategy_id: str = "m9.2.pareto-crossover-search.v1"

    def __init__(
        self,
        *,
        tier_a_baseline: GateDecisionBundle | None = None,
        tier: MutationTier | str = MutationTier.TIER_B,
        bounds: SearchBounds | None = None,
        archive: DeterministicParetoArchive | None = None,
        lineage: LineageDAG | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._tier = _resolve_search_tier(tier)
        self._bounds = bounds if bounds is not None else SearchBounds()
        self._lineage = lineage
        self._archive = (
            archive
            if archive is not None
            else DeterministicParetoArchive(
                lineage=lineage, max_entries=self._bounds.max_archive_entries
            )
        )
        if self._archive.lineage is not self._lineage:
            if lineage is None:
                self._lineage = self._archive.lineage
            else:
                raise SearchStrategyError(
                    "archive lineage must be the same LineageDAG instance"
                )
        else:
            self._lineage = self._archive.lineage
        self._started_ms = int(
            (clock_ms if clock_ms is not None else _wall_clock_ms)()
        )
        self._clock_ms: Callable[[], int] = (
            clock_ms if clock_ms is not None else _wall_clock_ms
        )
        self._lock = threading.RLock()
        self._baseline: GateDecisionBundle | None = None
        self._generations_used = 0
        self._total_candidates = 0
        self._compute_units_used = 0.0
        if tier_a_baseline is not None:
            self.register_tier_a_baseline(tier_a_baseline)

    @property
    def tier(self) -> MutationTier:
        return self._tier

    @property
    def bounds(self) -> SearchBounds:
        return self._bounds

    @property
    def archive(self) -> DeterministicParetoArchive:
        return self._archive

    @property
    def lineage(self) -> LineageDAG:
        assert self._lineage is not None
        return self._lineage

    @property
    def tier_a_baseline(self) -> GateDecisionBundle | None:
        return self._baseline

    @property
    def has_tier_a_baseline(self) -> bool:
        return self._baseline is not None

    @property
    def generations_used(self) -> int:
        return self._generations_used

    @property
    def total_candidates(self) -> int:
        return self._total_candidates

    def register_tier_a_baseline(self, bundle: GateDecisionBundle) -> None:
        """Record the passing Tier A baseline required before search usage."""

        self._baseline = _validate_tier_a_baseline(bundle)

    def require_tier_a_baseline(self) -> GateDecisionBundle:
        if self._baseline is None:
            raise TierABaselineRequiredError(
                "Tier A baseline must pass before Pareto/crossover search may run"
            )
        self._baseline = _validate_tier_a_baseline(self._baseline)
        return self._baseline

    def record_candidate(
        self,
        candidate: CandidateMutation,
        metrics: Mapping[str, float],
        *,
        gate_verdict: str | None = None,
        status: str | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> ParetoRecord:
        """Record a candidate into the deterministic Pareto archive."""

        self.require_tier_a_baseline()
        node = self._archive.add_candidate(
            candidate,
            metrics,
            gate_verdict=gate_verdict,
            status=status,
            metadata=metadata,
        )
        records = {
            record.candidate_id: record for record in self._archive.entries()
        }
        record = records[candidate.candidate_id]
        if record.node_id != node.node_id:
            record = record.model_copy(update={"node_id": node.node_id})
        return record

    def crossover(
        self,
        parents: Sequence[CandidateMutation],
        *,
        candidate_id: str | None = None,
        summary: str | None = None,
        resolutions: Mapping[str, Any] | None = None,
    ) -> MutationRequest:
        """Build a bounded multi-parent crossover MutationRequest."""

        self.require_tier_a_baseline()
        changes = merge_complementary_diffs(
            parents,
            resolutions=resolutions,
            max_parents=self._bounds.max_parents_per_crossover,
            max_merged_changes=self._bounds.max_merged_changes,
            auditor=SafetyLockAuditor(),
        )
        reference = parents[0]
        parent_ids = tuple(sorted(parent.candidate_id for parent in parents))
        resolved_id = candidate_id or (
            "crossover-" + canonical_sha256(
                {
                    "parents": list(parent_ids),
                    "diff_hash": diff_sha256(changes),
                }
            )[:16]
        )
        resolved_summary = summary or (
            "Multi-parent crossover of " + ", ".join(parent_ids)
        )
        return MutationRequest(
            candidate_id=resolved_id,
            parent_ids=parent_ids,
            tier=reference.tier,
            surface=reference.surface,
            summary=resolved_summary[:1_000],
            changes=changes,
            parameters={
                "crossover": True,
                "crossover_parent_ids": list(parent_ids),
            },
        )

    def propose(self, request: SearchRequest) -> tuple[MutationRequest, ...]:
        """Emit bounded, deterministic mutation/crossover requests after baseline."""

        self.require_tier_a_baseline()
        with self._lock:
            if self._generations_used + 1 > self._bounds.max_generations:
                raise SearchBudgetExceededError(
                    "search generation cap reached",
                    used=self._generations_used,
                    cap=self._bounds.max_generations,
                )
            remaining = self._bounds.max_total_candidates - self._total_candidates
            if remaining <= 0:
                raise SearchBudgetExceededError(
                    "search candidate cap reached",
                    used=self._total_candidates,
                    cap=self._bounds.max_total_candidates,
                )
            elapsed = max(0, int(self._clock_ms()) - self._started_ms)
            if elapsed > self._bounds.max_wall_clock_ms:
                raise SearchBudgetExceededError(
                    "search wall-clock cap reached",
                    elapsed_ms=elapsed,
                    cap=self._bounds.max_wall_clock_ms,
                )
            compute_remaining = (
                float(self._bounds.max_compute_units) - self._compute_units_used
            )
            if compute_remaining < 1.0:
                raise SearchBudgetExceededError(
                    "search compute cap reached",
                    used=self._compute_units_used,
                    cap=self._bounds.max_compute_units,
                )
            limit = min(int(request.max_candidates), remaining, int(compute_remaining))
            if limit <= 0:
                return ()
            eligible = self._eligible_surfaces(request)
            proposals: list[MutationRequest] = []
            # 1. Deterministic non-conflicting crossover requests from frontier.
            frontier = list(self._archive.frontier_candidates())
            tier_frontier = [
                candidate
                for candidate in frontier
                if candidate.tier is self._tier
                and candidate.surface in eligible
                and candidate.meta_config_diff == {}
            ]
            pair_cursor = 0
            for left_index in range(len(tier_frontier)):
                for right_index in range(left_index + 1, len(tier_frontier)):
                    if len(proposals) >= limit:
                        break
                    parent_pair = (
                        tier_frontier[left_index],
                        tier_frontier[right_index],
                    )
                    pair_cursor += 1
                    try:
                        crossover_request = self.crossover(parent_pair)
                    except CrossoverConflictError:
                        continue
                    proposals.append(crossover_request)
                if len(proposals) >= limit:
                    break
            # 2. Deterministic targeted reflection requests fill remaining slots.
            index = 0
            while len(proposals) < limit:
                surface = eligible[index % len(eligible)]
                candidate_id = (
                    "search-"
                    + canonical_sha256(
                        {
                            "cycle_id": request.cycle_id,
                            "diagnosis_id": request.diagnosis_id,
                            "error_class": request.error_class,
                            "tier": self._tier.value,
                            "surface": surface,
                            "index": index,
                            "total": self._total_candidates + len(proposals),
                        }
                    )[:16]
                )
                next_request = self._targeted_request(
                    request=request,
                    surface=surface,
                    index=index,
                    candidate_id=candidate_id,
                )
                if next_request is None:
                    break
                proposals.append(next_request)
                index += 1
                if index > limit * 2 + 4:
                    break
            if not proposals:
                self._generations_used += 1
                return ()
            self._generations_used += 1
            self._total_candidates += len(proposals)
            self._compute_units_used += float(len(proposals))
            return tuple(proposals)

    def _eligible_surfaces(self, request: SearchRequest) -> tuple[str, ...]:
        allowed = {
            MutationTier.TIER_A: _TIER_A_DEFAULT_SURFACES,
            MutationTier.TIER_B: TIER_B_SURFACES,
            MutationTier.TIER_C: _TIER_C_DEFAULT_SURFACES,
        }[self._tier]
        if not request.eligible_surfaces:
            return tuple(allowed)
        selected: list[str] = []
        for raw in request.eligible_surfaces:
            canonical = _canonical_surface_for_tier(self._tier, raw)
            if canonical in allowed and canonical not in selected:
                selected.append(canonical)
        return tuple(selected) if selected else tuple(allowed)

    def _targeted_request(
        self,
        *,
        request: SearchRequest,
        surface: str,
        index: int,
        candidate_id: str,
    ) -> MutationRequest | None:
        if self._tier is MutationTier.TIER_C:
            seed = request.baseline_state.get("tier_c_artifact_proposals")
            if not isinstance(seed, list) or index >= len(seed):
                return None
            item = seed[index]
            if not isinstance(item, dict):
                raise SearchStrategyError(
                    "baseline_state.tier_c_artifact_proposals entries must be objects"
                )
            parameters: dict[str, JsonValue] = {}
            for key, value in item.items():
                parameters[str(key)] = value
            parameters.setdefault("generation", index)
            return MutationRequest(
                candidate_id=candidate_id,
                parent_ids=tuple(
                    item.get("parent_ids", ())
                    if isinstance(item.get("parent_ids"), (list, tuple))
                    else ()
                ),
                tier=MutationTier.TIER_C,
                surface=surface,
                summary=(
                    f"Tier C candidate from {request.error_class or 'search'} "
                    f"(generation {index})"
                ),
                changes=(),
                parameters=parameters,
            )
        changes = _targeted_changes(
            tier=self._tier,
            surface=surface,
            baseline_state=request.baseline_state,
            error_class=request.error_class,
            index=index,
        )
        return MutationRequest(
            candidate_id=candidate_id,
            tier=self._tier,
            surface=surface,
            summary=(
                f"Targeted {surface} mutation for "
                f"{request.error_class or 'diagnosed failure'} (generation {index})"
            ),
            changes=(changes,),
            parameters={"generation": index, "search_index": index},
        )


def _resolve_search_tier(tier: MutationTier | str) -> MutationTier:
    if isinstance(tier, MutationTier):
        return tier
    try:
        return MutationTier(str(tier))
    except ValueError as exc:
        raise SearchStrategyError(f"unknown search tier {tier!r}") from exc


def _canonical_surface_for_tier(tier: MutationTier, surface: str) -> str:
    if tier is MutationTier.TIER_B:
        try:
            return canonical_tier_b_surface(surface)
        except Exception:
            return surface
    return surface


def _wall_clock_ms() -> int:
    return time.time_ns() // 1_000_000


def _targeted_changes(
    *,
    tier: MutationTier,
    surface: str,
    baseline_state: Mapping[str, JsonValue],
    error_class: str,
    index: int,
) -> DiffChange:
    if tier is MutationTier.TIER_A:
        roots = _TIER_A_ROOT_BY_SURFACE[surface]
    else:
        from pip_workbenches.rsi_extensions.tier_b import TIER_B_SURFACE_ROOTS

        roots = TIER_B_SURFACE_ROOTS[surface]
    existing_root = next(
        (root for root in roots if root in baseline_state), None
    )
    delta = round(0.01 * float(index + 1), 6)
    if existing_root is not None:
        value = baseline_state[existing_root]
        if isinstance(value, str):
            candidate_value = (
                value.rstrip() + f" Verify visible state before finishing ({index})."
            )
            return DiffChange(
                path=(existing_root,),
                op="replace",
                before=value,
                after=candidate_value,
            )
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return DiffChange(
                path=(existing_root,),
                op="replace",
                before=value,
                after=float(value) + delta,
            )
        if isinstance(value, dict):
            for key in sorted(value):
                leaf_value = value[key]
                if not isinstance(leaf_value, (dict, list)):
                    if isinstance(leaf_value, (int, float)) and not isinstance(
                        leaf_value, bool
                    ):
                        return DiffChange(
                            path=(existing_root, key),
                            op="replace",
                            before=leaf_value,
                            after=float(leaf_value) + delta,
                        )
                    return DiffChange(
                        path=(existing_root, f"{key}_m9_2_search"),
                        op="add",
                        before=None,
                        after={
                            "error_class": error_class or "unclassified",
                            "generation": index,
                        },
                    )
            return DiffChange(
                path=(existing_root, "m9_2_search_patch"),
                op="add",
                before=None,
                after={
                    "error_class": error_class or "unclassified",
                    "generation": index,
                },
            )
    fallback_root = roots[0]
    if surface == "prompts":
        payload: JsonValue = (
            "Verify visible state before finishing; diagnosed "
            f"{error_class or 'failure'} (search {index})."
        )
    else:
        payload = {
            "error_class": error_class or "unclassified",
            "generation": index,
            "surface": surface,
        }
    return DiffChange(
        path=(fallback_root, "m9_2_search_patch"),
        op="add",
        before=None,
        after=payload,
    )


__all__ = [
    "DEFAULT_PARETO_OBJECTIVES",
    "DeterministicParetoArchive",
    "ParetoRecord",
    "ParetoSearchStrategy",
    "SearchBounds",
    "merge_complementary_diffs",
]
