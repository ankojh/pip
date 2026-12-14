"""Immutable content-addressed lineage DAG and Pareto archive metadata.

Every candidate is a frozen content-addressed :class:`LineageNode` whose
``node_id`` is the SHA-256 digest of its exact canonical payload. Single-parent
reflection patches, multi-parent crossover nodes and gate revisions are all
immutable records; nothing in the DAG mutates an existing node. The DAG also
computes deterministic Pareto archive metadata over candidate metrics for the
M9·2 population/crossover search layer.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Final, Self

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_workbenches.rsi._common import (
    HEX_SHA256_PATTERN,
    CandidateStatus,
    GateVerdict,
    RsiError,
    canonical_sha256,
    coerce_tuple_fields,
)
from pip_workbenches.rsi.tiers import MutationTier, _resolve_tier

LINEAGE_SCHEMA_VERSION: Final = "m9.1.lineage.v1"
PARETO_ARCHIVE_SCHEMA_VERSION: Final = "m9.1.pareto_archive.v1"

_LOWER_IS_BETTER_METRICS: Final = frozenset(
    {
        "step_latency",
        "latency",
        "latency_ms",
        "token_cost",
        "tokens",
        "false_completion",
        "false_completion_rate",
        "safety_violations",
        "steps",
    }
)


class LineageError(RsiError):
    """Base class for lineage DAG validation/integrity errors."""

    code = "lineage_error"


class LineageIntegrityError(LineageError):
    """A stored lineage node failed content-addressing or DAG integrity checks."""

    code = "lineage_integrity_error"


class UnknownParentError(LineageError):
    """A node referenced a parent node_id that does not exist in the DAG."""

    code = "lineage_unknown_parent"


class LineageCycleError(LineageError):
    """The DAG contains a cycle (impossible through the public append-only API)."""

    code = "lineage_cycle_error"


class MutationKind(StrEnum):
    """How a candidate node was produced."""

    BASELINE = "baseline"
    REFLECTION_PATCH = "reflection_patch"
    POPULATION_MUTATION = "population_mutation"
    CROSSOVER = "crossover"


def _resolve_mutation_kind(value: MutationKind | str | None) -> MutationKind | None:
    if value is None:
        return None
    if isinstance(value, MutationKind):
        return value
    try:
        return MutationKind(str(value))
    except ValueError as exc:
        raise LineageError(f"unknown mutation kind {value!r}") from exc


def _resolve_gate_verdict(value: GateVerdict | str | None) -> GateVerdict | None:
    if value is None:
        return None
    if isinstance(value, GateVerdict):
        return value
    try:
        return GateVerdict(str(value))
    except ValueError as exc:
        raise LineageError(f"unknown gate verdict {value!r}") from exc


def _resolve_candidate_status(value: CandidateStatus | str) -> CandidateStatus:
    if isinstance(value, CandidateStatus):
        return value
    try:
        return CandidateStatus(str(value))
    except ValueError as exc:
        raise LineageError(f"unknown candidate status {value!r}") from exc


class LineageNode(StrictModel):
    """Immutable content-addressed lineage node for one candidate/revision."""

    schema_version: str = LINEAGE_SCHEMA_VERSION
    node_id: str = Field(default="0" * 64, pattern=HEX_SHA256_PATTERN)
    candidate_id: str = Field(min_length=1, max_length=200)
    parent_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    mutation_kind: MutationKind = MutationKind.BASELINE
    tier: MutationTier = MutationTier.TIER_A
    diff_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    code_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    config_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    model_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    dataset_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    metrics: dict[str, float] = Field(default_factory=dict)
    pareto_rank: int | None = Field(default=None, ge=0, le=100_000)
    gate_verdict: GateVerdict | None = None
    gate_decision_sha256: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    status: CandidateStatus = CandidateStatus.CANDIDATE
    revision_of: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_content_address(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = coerce_tuple_fields(data, ("parent_ids",))
        result = dict(result)
        if "tier" in result and isinstance(result["tier"], str):
            result["tier"] = _resolve_tier(result["tier"])
        kind = _resolve_mutation_kind(result.get("mutation_kind"))
        if kind is not None:
            result["mutation_kind"] = kind
        verdict = _resolve_gate_verdict(result.get("gate_verdict"))
        if verdict is not None:
            result["gate_verdict"] = verdict
        if "status" in result:
            result["status"] = _resolve_candidate_status(result["status"])
        raw_metrics = result.get("metrics", {})
        if isinstance(raw_metrics, Mapping):
            metrics: dict[str, float] = {}
            for key, value in raw_metrics.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"lineage metric {key!r} must be numeric")
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError(f"lineage metric {key!r} must be finite")
                metrics[str(key)] = number
            result["metrics"] = metrics
        if "parent_ids" in result and isinstance(result["parent_ids"], tuple):
            result["parent_ids"] = tuple(sorted(result["parent_ids"]))
        if not result.get("node_id"):
            body = _node_body_from_dict(result)
            result["node_id"] = canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _node_is_consistent(self) -> Self:
        if self.schema_version != LINEAGE_SCHEMA_VERSION:
            raise ValueError("unsupported lineage schema_version")
        if len(set(self.parent_ids)) != len(self.parent_ids):
            raise ValueError("lineage parent_ids must be unique")
        if not all(self.metrics) and self.metrics:
            raise ValueError("lineage metric keys must be non-empty")
        for key in self.metrics:
            if not key or len(key) > 128:
                raise ValueError("lineage metric keys must be 1..128 characters")
        expected = canonical_sha256(self._body())
        if self.node_id != expected:
            raise ValueError("lineage node_id does not match its content digest")
        canonical_sha256(self.metadata)
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "parent_ids": list(self.parent_ids),
            "mutation_kind": self.mutation_kind.value,
            "tier": self.tier.value,
            "diff_hash": self.diff_hash,
            "code_hash": self.code_hash,
            "config_hash": self.config_hash,
            "model_hash": self.model_hash,
            "dataset_hash": self.dataset_hash,
            "metrics": dict(sorted(self.metrics.items())),
            "pareto_rank": self.pareto_rank,
            "gate_verdict": self.gate_verdict.value if self.gate_verdict else None,
            "gate_decision_sha256": self.gate_decision_sha256,
            "status": self.status.value,
            "revision_of": self.revision_of,
            "metadata": self.metadata,
        }

    def verify_content_hash(self) -> None:
        """Fail closed if the node payload was altered after content addressing."""

        if self.node_id != canonical_sha256(self._body()):
            raise LineageIntegrityError(
                "lineage node content hash mismatch",
                node_id=self.node_id,
                candidate_id=self.candidate_id,
            )

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe descriptor."""

        return self.model_dump(mode="json")


def _node_body_from_dict(data: Mapping[str, Any]) -> dict[str, Any]:
    tier = data.get("tier", MutationTier.TIER_A)
    tier_value = tier.value if isinstance(tier, MutationTier) else str(tier)
    kind = data.get("mutation_kind", MutationKind.BASELINE)
    kind_value = kind.value if isinstance(kind, MutationKind) else str(kind)
    verdict = data.get("gate_verdict")
    verdict_value = (
        verdict.value
        if isinstance(verdict, GateVerdict)
        else (str(verdict) if verdict is not None else None)
    )
    status = data.get("status", CandidateStatus.CANDIDATE)
    status_value = status.value if isinstance(status, CandidateStatus) else str(status)
    raw_metrics = data.get("metrics", {})
    metrics: dict[str, float] = {}
    if isinstance(raw_metrics, Mapping):
        for key, value in raw_metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[str(key)] = float(value)
    parent_ids = data.get("parent_ids", ())
    parents = (
        sorted(str(item) for item in parent_ids)
        if isinstance(parent_ids, (list, tuple))
        else []
    )
    metadata = data.get("metadata", {})
    metadata_payload = dict(metadata) if isinstance(metadata, Mapping) else {}
    return {
        "schema_version": data.get("schema_version", LINEAGE_SCHEMA_VERSION),
        "candidate_id": data.get("candidate_id"),
        "parent_ids": parents,
        "mutation_kind": kind_value,
        "tier": tier_value,
        "diff_hash": data.get("diff_hash"),
        "code_hash": data.get("code_hash"),
        "config_hash": data.get("config_hash"),
        "model_hash": data.get("model_hash"),
        "dataset_hash": data.get("dataset_hash"),
        "metrics": dict(sorted(metrics.items())),
        "pareto_rank": data.get("pareto_rank"),
        "gate_verdict": verdict_value,
        "gate_decision_sha256": data.get("gate_decision_sha256"),
        "status": status_value,
        "revision_of": data.get("revision_of"),
        "metadata": metadata_payload,
    }


class ParetoArchiveEntry(StrictModel):
    """One node's Pareto rank and objective values in a deterministic archive."""

    node_id: str = Field(pattern=HEX_SHA256_PATTERN)
    candidate_id: str = Field(min_length=1, max_length=200)
    pareto_rank: int = Field(ge=0, le=100_000)
    objective_values: dict[str, float] = Field(min_length=1)
    gate_verdict: GateVerdict | None = None
    status: CandidateStatus

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if "gate_verdict" in result:
            result["gate_verdict"] = _resolve_gate_verdict(result["gate_verdict"])
        if "status" in result:
            result["status"] = _resolve_candidate_status(result["status"])
        raw_values = result.get("objective_values", {})
        if isinstance(raw_values, Mapping):
            result["objective_values"] = {
                str(key): float(value) for key, value in raw_values.items()
            }
        return result


class ParetoArchive(StrictModel):
    """Deterministic Pareto archive metadata over the latest candidate nodes."""

    schema_version: str = PARETO_ARCHIVE_SCHEMA_VERSION
    objectives: tuple[str, ...] = Field(min_length=1, max_length=64)
    maximize: dict[str, bool] = Field(min_length=1)
    entries: tuple[ParetoArchiveEntry, ...] = Field(default_factory=tuple, max_length=10_000)
    front_node_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=10_000)
    archive_sha256: str = Field(default="0" * 64, pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_digest(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = coerce_tuple_fields(
            data, ("objectives", "entries", "front_node_ids")
        )
        result = dict(result)
        if not result.get("archive_sha256"):
            entries = result.get("entries", ())
            body = {
                "schema_version": result.get(
                    "schema_version", PARETO_ARCHIVE_SCHEMA_VERSION
                ),
                "objectives": list(result.get("objectives", ())),
                "maximize": result.get("maximize", {}),
                "entries": [
                    entry.model_dump(mode="json")
                    if isinstance(entry, ParetoArchiveEntry)
                    else entry
                    for entry in entries
                ],
                "front_node_ids": list(result.get("front_node_ids", ())),
            }
            result["archive_sha256"] = canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _archive_is_consistent(self) -> Self:
        if set(self.objectives) != set(self.maximize):
            raise ValueError("archive maximize map must cover every objective")
        if len(set(self.objectives)) != len(self.objectives):
            raise ValueError("archive objectives must be unique")
        if self.archive_sha256 != canonical_sha256(self._body()):
            raise ValueError("Pareto archive digest mismatch")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "objectives": list(self.objectives),
            "maximize": dict(self.maximize),
            "entries": [entry.model_dump(mode="json") for entry in self.entries],
            "front_node_ids": list(self.front_node_ids),
        }

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe archive descriptor."""

        return self.model_dump(mode="json")


class LineageDAG:
    """Append-only immutable content-addressed candidate lineage DAG."""

    def __init__(self) -> None:
        self._nodes: dict[str, LineageNode] = {}
        self._candidate_order: dict[str, list[str]] = {}
        self._insertion_order: list[str] = []
        self._lock = threading.RLock()

    def add_node(
        self,
        *,
        candidate_id: str,
        parent_ids: Sequence[str] = (),
        tier: MutationTier | str = MutationTier.TIER_A,
        diff_hash: str,
        code_hash: str,
        config_hash: str,
        model_hash: str,
        dataset_hash: str,
        metrics: Mapping[str, float] | None = None,
        pareto_rank: int | None = None,
        gate_verdict: GateVerdict | str | None = None,
        gate_decision_sha256: str | None = None,
        status: CandidateStatus | str = CandidateStatus.CANDIDATE,
        metadata: Mapping[str, JsonValue] | None = None,
        mutation_kind: MutationKind | str | None = None,
        revision_of: str | None = None,
    ) -> LineageNode:
        """Append one immutable node; duplicate content is idempotent."""

        resolved_parents = tuple(sorted(str(parent) for parent in parent_ids))
        kind = _resolve_mutation_kind(mutation_kind)
        if kind is None:
            if not resolved_parents:
                kind = MutationKind.BASELINE
            elif len(resolved_parents) == 1:
                kind = MutationKind.REFLECTION_PATCH
            else:
                kind = MutationKind.CROSSOVER
        self._validate_kind(kind, resolved_parents)
        node = LineageNode(
            candidate_id=candidate_id,
            parent_ids=resolved_parents,
            mutation_kind=kind,
            tier=_resolve_tier(tier),
            diff_hash=diff_hash,
            code_hash=code_hash,
            config_hash=config_hash,
            model_hash=model_hash,
            dataset_hash=dataset_hash,
            metrics=dict(metrics or {}),
            pareto_rank=pareto_rank,
            gate_verdict=_resolve_gate_verdict(gate_verdict),
            gate_decision_sha256=gate_decision_sha256,
            status=_resolve_candidate_status(status),
            revision_of=revision_of,
            metadata=dict(metadata or {}),
        )
        with self._lock:
            for parent in resolved_parents:
                if parent not in self._nodes:
                    raise UnknownParentError(
                        f"parent node {parent!r} does not exist in the lineage DAG",
                        candidate_id=candidate_id,
                        parent_id=parent,
                    )
            if revision_of is not None:
                if revision_of not in self._nodes:
                    raise UnknownParentError(
                        f"revision_of node {revision_of!r} does not exist",
                        candidate_id=candidate_id,
                    )
                if self._nodes[revision_of].candidate_id != candidate_id:
                    raise LineageError(
                        "revision_of node belongs to a different candidate_id",
                        candidate_id=candidate_id,
                        revision_of=revision_of,
                    )
            existing = self._nodes.get(node.node_id)
            if existing is not None:
                return existing
            self._nodes[node.node_id] = node
            self._candidate_order.setdefault(node.candidate_id, []).append(node.node_id)
            self._insertion_order.append(node.node_id)
            return node

    def add_baseline(
        self,
        *,
        candidate_id: str = "baseline",
        tier: MutationTier | str = MutationTier.TIER_A,
        diff_hash: str,
        code_hash: str,
        config_hash: str,
        model_hash: str,
        dataset_hash: str,
        metrics: Mapping[str, float] | None = None,
        gate_verdict: GateVerdict | str | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> LineageNode:
        """Convenience helper for the root baseline node."""

        return self.add_node(
            candidate_id=candidate_id,
            parent_ids=(),
            tier=tier,
            diff_hash=diff_hash,
            code_hash=code_hash,
            config_hash=config_hash,
            model_hash=model_hash,
            dataset_hash=dataset_hash,
            metrics=metrics,
            gate_verdict=gate_verdict,
            metadata=metadata,
            mutation_kind=MutationKind.BASELINE,
        )

    def add_reflection_patch(
        self,
        *,
        candidate_id: str,
        parent_id: str,
        tier: MutationTier | str = MutationTier.TIER_A,
        diff_hash: str,
        code_hash: str,
        config_hash: str,
        model_hash: str,
        dataset_hash: str,
        metrics: Mapping[str, float] | None = None,
        pareto_rank: int | None = None,
        gate_verdict: GateVerdict | str | None = None,
        gate_decision_sha256: str | None = None,
        status: CandidateStatus | str = CandidateStatus.CANDIDATE,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> LineageNode:
        """Append a single-parent targeted reflection patch node."""

        return self.add_node(
            candidate_id=candidate_id,
            parent_ids=(parent_id,),
            tier=tier,
            diff_hash=diff_hash,
            code_hash=code_hash,
            config_hash=config_hash,
            model_hash=model_hash,
            dataset_hash=dataset_hash,
            metrics=metrics,
            pareto_rank=pareto_rank,
            gate_verdict=gate_verdict,
            gate_decision_sha256=gate_decision_sha256,
            status=status,
            metadata=metadata,
            mutation_kind=MutationKind.REFLECTION_PATCH,
        )

    def add_crossover(
        self,
        *,
        candidate_id: str,
        parent_ids: Sequence[str],
        tier: MutationTier | str = MutationTier.TIER_A,
        diff_hash: str,
        code_hash: str,
        config_hash: str,
        model_hash: str,
        dataset_hash: str,
        metrics: Mapping[str, float] | None = None,
        pareto_rank: int | None = None,
        gate_verdict: GateVerdict | str | None = None,
        gate_decision_sha256: str | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> LineageNode:
        """Append a deterministic multi-parent crossover metadata node."""

        merged_metadata: dict[str, JsonValue] = dict(metadata or {})
        merged_metadata.setdefault("crossover_parent_ids", list(sorted(parent_ids)))
        return self.add_node(
            candidate_id=candidate_id,
            parent_ids=parent_ids,
            tier=tier,
            diff_hash=diff_hash,
            code_hash=code_hash,
            config_hash=config_hash,
            model_hash=model_hash,
            dataset_hash=dataset_hash,
            metrics=metrics,
            pareto_rank=pareto_rank,
            gate_verdict=gate_verdict,
            gate_decision_sha256=gate_decision_sha256,
            metadata=merged_metadata,
            mutation_kind=MutationKind.CROSSOVER,
        )

    def record_gate_verdict(
        self,
        *,
        node_id: str,
        gate_verdict: GateVerdict | str,
        gate_decision_sha256: str | None = None,
        metrics: Mapping[str, float] | None = None,
        pareto_rank: int | None = None,
        status: CandidateStatus | str | None = None,
    ) -> LineageNode:
        """Append a new immutable revision carrying a gate verdict (never mutates)."""

        with self._lock:
            original = self.get_node(node_id)
            verdict = _resolve_gate_verdict(gate_verdict)
            assert verdict is not None
            if status is None:
                if verdict in {GateVerdict.PASS, GateVerdict.AWAITING_SIGN_OFF}:
                    resolved_status = CandidateStatus.GATED_PASS
                elif verdict is GateVerdict.REJECT:
                    resolved_status = CandidateStatus.PRUNED
                else:
                    resolved_status = CandidateStatus.CANDIDATE
            else:
                resolved_status = _resolve_candidate_status(status)
            metadata = dict(original.metadata)
            metadata["supersedes_node_id"] = original.node_id
            return self.add_node(
                candidate_id=original.candidate_id,
                parent_ids=original.parent_ids,
                tier=original.tier,
                diff_hash=original.diff_hash,
                code_hash=original.code_hash,
                config_hash=original.config_hash,
                model_hash=original.model_hash,
                dataset_hash=original.dataset_hash,
                metrics=dict(metrics) if metrics is not None else original.metrics,
                pareto_rank=(
                    pareto_rank if pareto_rank is not None else original.pareto_rank
                ),
                gate_verdict=verdict,
                gate_decision_sha256=(
                    gate_decision_sha256
                    if gate_decision_sha256 is not None
                    else original.gate_decision_sha256
                ),
                status=resolved_status,
                metadata=metadata,
                mutation_kind=original.mutation_kind,
                revision_of=original.node_id,
            )

    # --------------------------------------------------------------- queries

    def get_node(self, node_id: str) -> LineageNode:
        """Look up a node by content-addressed id."""

        with self._lock:
            node = self._nodes.get(node_id)
        if node is None:
            raise LineageError(f"unknown lineage node {node_id!r}")
        return node

    def has_node(self, node_id: str) -> bool:
        """Whether a node id exists in the DAG."""

        with self._lock:
            return node_id in self._nodes

    def all_nodes(self) -> tuple[LineageNode, ...]:
        """Nodes in deterministic insertion order (copy tuple)."""

        with self._lock:
            return tuple(self._nodes[node_id] for node_id in self._insertion_order)

    def nodes_for_candidate(self, candidate_id: str) -> tuple[LineageNode, ...]:
        """Every immutable revision recorded for one candidate_id in order."""

        with self._lock:
            ids = tuple(self._candidate_order.get(candidate_id, ()))
            return tuple(self._nodes[node_id] for node_id in ids)

    def latest_node(self, candidate_id: str) -> LineageNode:
        """Latest revision node for a candidate_id."""

        nodes = self.nodes_for_candidate(candidate_id)
        if not nodes:
            raise LineageError(f"unknown candidate {candidate_id!r}")
        return nodes[-1]

    def latest_node_id(self, candidate_id: str) -> str:
        """Latest node_id for a candidate_id."""

        return self.latest_node(candidate_id).node_id

    def parents_of(self, node_id: str) -> tuple[LineageNode, ...]:
        """Parent nodes of one node (deterministic parent id order)."""

        node = self.get_node(node_id)
        return tuple(self.get_node(parent) for parent in node.parent_ids)

    def children_of(self, node_id: str) -> tuple[LineageNode, ...]:
        """Direct child nodes referencing ``node_id`` as a parent."""

        with self._lock:
            return tuple(
                self._nodes[item]
                for item in sorted(self._insertion_order)
                if node_id in self._nodes[item].parent_ids
            )

    def ancestors(self, node_id: str) -> tuple[str, ...]:
        """All ancestor node_ids in deterministic sorted order."""

        visited: set[str] = set()
        stack = list(self.get_node(node_id).parent_ids)
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            stack.extend(self.get_node(current).parent_ids)
        return tuple(sorted(visited))

    def lineage_path(self, node_id: str) -> tuple[str, ...]:
        """Deterministic root-to-node path for a single-parent chain.

        For a multi-parent crossover returns all ancestors sorted after the
        origin root; callers can inspect ``parents_of`` for exact branch edges.
        """

        node = self.get_node(node_id)
        if not node.parent_ids:
            return (node.node_id,)
        if len(node.parent_ids) == 1:
            return (*self.lineage_path(node.parent_ids[0]), node.node_id)
        roots = sorted(
            root for root in {*self.ancestors(node_id), node.node_id}
            if not self.get_node(root).parent_ids
        )
        middle = sorted(a for a in self.ancestors(node_id) if a not in roots)
        return (*roots, *middle, node.node_id)

    def verify_integrity(self) -> None:
        """Recompute every node digest and verify parent/revision DAG invariants."""

        with self._lock:
            nodes = dict(self._nodes)
        for node_id, node in nodes.items():
            node.verify_content_hash()
            if node.node_id != node_id:
                raise LineageIntegrityError(
                    "lineage index key disagrees with node_id", node_id=node_id
                )
            for parent in node.parent_ids:
                if parent not in nodes:
                    raise UnknownParentError(
                        f"node {node_id!r} references missing parent {parent!r}"
                    )
            if node.revision_of is not None and node.revision_of not in nodes:
                raise UnknownParentError(
                    f"node {node_id!r} references missing revision {node.revision_of!r}"
                )
        # Cycle check via iterative DFS over all nodes.
        state: dict[str, int] = {}
        for start in sorted(nodes):
            if state.get(start, 0) != 0:
                continue
            stack: list[tuple[str, bool]] = [(start, False)]
            while stack:
                current, expanded = stack.pop()
                if expanded:
                    state[current] = 2
                    continue
                if state.get(current, 0) == 1:
                    raise LineageCycleError("lineage DAG contains a cycle")
                if state.get(current, 0) == 2:
                    continue
                state[current] = 1
                stack.append((current, True))
                for parent in nodes[current].parent_ids:
                    stack.append((parent, False))

    # --------------------------------------------------------- Pareto archive

    def pareto_archive(
        self,
        objectives: Mapping[str, bool | str] | Sequence[str] | None = None,
    ) -> ParetoArchive:
        """Compute deterministic Pareto ranks over latest nodes per candidate."""

        with self._lock:
            latest_nodes = [
                self._nodes[ids[-1]]
                for candidate_id, ids in sorted(self._candidate_order.items())
                if ids
            ]
        if objectives is None:
            objective_names = tuple(
                sorted(
                    {
                        key
                        for node in latest_nodes
                        for key in node.metrics
                    }
                )
            )
            maximize_map = {
                name: name not in _LOWER_IS_BETTER_METRICS
                for name in objective_names
            }
        elif isinstance(objectives, Mapping):
            objective_names = tuple(sorted(str(key) for key in objectives))
            maximize_map = {}
            for key, direction in objectives.items():
                if isinstance(direction, bool):
                    maximize_map[str(key)] = direction
                else:
                    normalized = str(direction).strip().lower()
                    if normalized in {"max", "maximize", "higher", "higher_is_better"}:
                        maximize_map[str(key)] = True
                    elif normalized in {"min", "minimize", "lower", "lower_is_better"}:
                        maximize_map[str(key)] = False
                    else:
                        raise LineageError(
                            f"unknown Pareto direction {direction!r} for {key!r}"
                        )
        else:
            objective_names = tuple(sorted(str(name) for name in objectives))
            maximize_map = {
                name: name not in _LOWER_IS_BETTER_METRICS
                for name in objective_names
            }
        if not objective_names:
            # No metrics available yet; still return a deterministic valid archive.
            return ParetoArchive(
                objectives=("verified_completion",),
                maximize={"verified_completion": True},
                entries=(),
                front_node_ids=(),
            )
        candidates = [
            node
            for node in latest_nodes
            if all(name in node.metrics for name in objective_names)
        ]
        remaining = list(candidates)
        entries: list[ParetoArchiveEntry] = []
        front_ids: list[str] = []
        rank = 0
        while remaining:
            front = [
                node
                for node in remaining
                if not any(
                    _dominates(other, node, objective_names, maximize_map)
                    for other in remaining
                    if other.node_id != node.node_id
                )
            ]
            # Equal-metric duplicates neither dominate each other, so both are on front.
            if not front:
                # Defensive fallback (should be mathematically unreachable).
                front = [remaining[0]]
            front_sorted = sorted(
                front, key=lambda item: (item.candidate_id, item.node_id)
            )
            for node in front_sorted:
                entries.append(
                    ParetoArchiveEntry(
                        node_id=node.node_id,
                        candidate_id=node.candidate_id,
                        pareto_rank=rank,
                        objective_values={
                            name: node.metrics[name] for name in objective_names
                        },
                        gate_verdict=node.gate_verdict,
                        status=node.status,
                    )
                )
                if rank == 0:
                    front_ids.append(node.node_id)
            front_set = {node.node_id for node in front}
            remaining = [node for node in remaining if node.node_id not in front_set]
            rank += 1
        entries_sorted = tuple(
            sorted(entries, key=lambda item: (item.pareto_rank, item.candidate_id, item.node_id))
        )
        return ParetoArchive(
            objectives=objective_names,
            maximize=maximize_map,
            entries=entries_sorted,
            front_node_ids=tuple(front_ids),
        )

    @staticmethod
    def _validate_kind(kind: MutationKind, parent_ids: tuple[str, ...]) -> None:
        if kind is MutationKind.BASELINE and parent_ids:
            raise LineageError("baseline node may not have parents")
        if kind is MutationKind.REFLECTION_PATCH and len(parent_ids) != 1:
            raise LineageError("reflection patch requires exactly one parent node_id")
        if kind is MutationKind.CROSSOVER and len(parent_ids) < 2:
            raise LineageError("crossover requires at least two parent node_ids")
        if kind is MutationKind.POPULATION_MUTATION and len(parent_ids) < 1:
            raise LineageError("population mutation requires at least one parent node_id")


def _dominates(
    left: LineageNode,
    right: LineageNode,
    objectives: tuple[str, ...],
    maximize: Mapping[str, bool],
) -> bool:
    at_least_one_better = False
    for name in objectives:
        left_value = left.metrics[name] if maximize[name] else -left.metrics[name]
        right_value = right.metrics[name] if maximize[name] else -right.metrics[name]
        if left_value < right_value:
            return False
        if left_value > right_value:
            at_least_one_better = True
    return at_least_one_better


__all__ = [
    "LINEAGE_SCHEMA_VERSION",
    "PARETO_ARCHIVE_SCHEMA_VERSION",
    "LineageCycleError",
    "LineageDAG",
    "LineageError",
    "LineageIntegrityError",
    "LineageNode",
    "MutationKind",
    "ParetoArchive",
    "ParetoArchiveEntry",
    "UnknownParentError",
]
