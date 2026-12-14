"""Five-stage Tier A RSI controller.

Orchestrates ``Harvest & Diagnose → Propose Mutation → Isolate & Evaluate →
Select & Gate → Promote Handoff / Rollback Record``. The controller never touches
live desktop input, never mutates the baseline state, never exposes the frozen
release split to diagnoser/mutator contexts, and never performs the atomic
profile pointer swap (M9·2 owns promotion execution and the live watchdog).
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, Protocol, Self, runtime_checkable

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_eval.generator.specs import TaskInstance
from pip_workbenches.rsi._common import (
    HEX_SHA256_PATTERN,
    RsiCycleOutcome,
    RsiError,
    RsiStage,
    canonical_sha256,
    coerce_tuple_fields,
    diff_sha256,
)
from pip_workbenches.rsi.fitness import FitnessConfig, IndependentSandboxEvaluation
from pip_workbenches.rsi.gates import (
    GateEvaluationResult,
    GateSignOffRequest,
    PromotionHandoffContract,
    RSIGateEvaluator,
    UserSignOff,
)
from pip_workbenches.rsi.lineage import LineageDAG, LineageNode
from pip_workbenches.rsi.policy import (
    ImmutableRSIPolicy,
    PolicyChangeRequiresStoppedRunError,
    SplitManifestPolicyMismatchError,
    assert_policy_change_allowed,
)
from pip_workbenches.rsi.safety_lock import (
    SafetyLockAuditor,
    SafetyLockViolationError,
)
from pip_workbenches.rsi.split_firewall import (
    AggregateReleaseObservation,
    DevFailureCase,
    SplitFirewall,
)
from pip_workbenches.rsi.tiers import (
    CandidateMutation,
    CandidatePins,
    MutationRequest,
    MutationTier,
    NoMutationChangeError,
    TierABounds,
    TierAMutationAdapter,
    TierAValidationError,
)

RUN_CONFIG_SCHEMA_VERSION: Final = "m9.1.run_config.v1"
CYCLE_RECORD_SCHEMA_VERSION: Final = "m9.1.cycle_record.v1"
ROLLBACK_RECORD_SCHEMA_VERSION: Final = "m9.1.rollback_record.v1"
RUN_SUMMARY_SCHEMA_VERSION: Final = "m9.1.run_summary.v1"

DEFAULT_ERROR_TAXONOMY: Final[tuple[str, ...]] = (
    "grounding_miss",
    "context_omission",
    "reasoning_error",
    "recovery_stall",
    "stale_procedure",
    "verification_gap",
)

TIER_A_ELIGIBLE_SURFACES: Final[tuple[str, ...]] = (
    "prompts",
    "context_templates",
    "procedures",
    "hyperparameters",
)

_POLICY_LIKE_CONFIG_KEYS: Final = frozenset(
    {
        "allowed_tiers",
        "auto_promote_tiers",
        "max_auto_promotions_per_run",
        "hard_floors",
        "active_split_manifest_id",
        "finalist_rule",
        "min_meaningful_effect",
        "max_release_queries_per_split",
        "policy_id",
        "policy_version",
        "policy_sha256",
    }
)


class ControllerError(RsiError):
    """Base error for controller configuration/protocol misuse."""

    code = "controller_error"


class EvaluationTimeoutError(RsiError):
    """A diagnoser/mutator/evaluator exhausted its declared time/token budget."""

    code = "evaluation_timeout"


class InconclusiveEvaluationError(RsiError):
    """An evaluator could not produce a conclusive paired comparison."""

    code = "evaluation_inconclusive"


class RSIBudgets(StrictModel):
    """Hard run/cycle budgets (editable future-run settings)."""

    max_cycles: int = Field(default=10, ge=1, le=10_000)
    max_candidates_per_cycle: int = Field(default=1, ge=1, le=64)
    max_candidates_total: int = Field(default=10, ge=1, le=100_000)
    max_wall_clock_ms: int = Field(default=300_000, ge=1, le=86_400_000)
    max_tokens: int = Field(default=100_000, ge=1, le=1_000_000_000)


class RSIStoppingCriteria(StrictModel):
    """Plateau/stopping rules for a bounded RSI run."""

    max_consecutive_rejections: int = Field(default=3, ge=1, le=10_000)
    max_consecutive_no_change: int = Field(default=3, ge=1, le=10_000)
    max_consecutive_inconclusive: int = Field(default=2, ge=1, le=10_000)
    max_plateau_cycles: int = Field(default=5, ge=1, le=10_000)
    plateau_epsilon: float = Field(default=0.0, ge=0.0, le=1_000.0)


class RSIRunConfig(StrictModel):
    """Editable future-run settings; edits create a new frozen config version."""

    schema_version: str = RUN_CONFIG_SCHEMA_VERSION
    config_version: int = Field(default=1, ge=1)
    diagnoser_model: str = Field(default="deterministic-diagnoser-v1", min_length=1, max_length=200)
    diagnoser_prompt: str = Field(
        default=(
            "Classify bottlenecks from the dev failure pool only; never request "
            "frozen release examples or safety-surface edits."
        ),
        min_length=1,
        max_length=4_000,
    )
    error_taxonomy: tuple[str, ...] = Field(
        default_factory=lambda: DEFAULT_ERROR_TAXONOMY, min_length=1, max_length=32
    )
    mutator_strategy: str = Field(
        default="targeted_reflection_patch", min_length=1, max_length=128
    )
    mutator_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    budgets: RSIBudgets = Field(default_factory=RSIBudgets)
    stopping_criteria: RSIStoppingCriteria = Field(default_factory=RSIStoppingCriteria)
    fitness: FitnessConfig = Field(default_factory=FitnessConfig)
    tier_a_bounds: TierABounds = Field(default_factory=TierABounds)
    config_sha256: str = Field(pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_digest(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = coerce_tuple_fields(data, ("error_taxonomy",))
        result = dict(result)
        temperature = result.get("mutator_temperature")
        if isinstance(temperature, int) and not isinstance(temperature, bool):
            result["mutator_temperature"] = float(temperature)
        if not result.get("config_sha256"):
            default_prompt = (
                "Classify bottlenecks from the dev failure pool only; never request "
                "frozen release examples or safety-surface edits."
            )
            body = {
                "schema_version": result.get("schema_version", RUN_CONFIG_SCHEMA_VERSION),
                "config_version": result.get("config_version", 1),
                "diagnoser_model": result.get(
                    "diagnoser_model", "deterministic-diagnoser-v1"
                ),
                "diagnoser_prompt": result.get("diagnoser_prompt", default_prompt),
                "error_taxonomy": list(
                    result.get("error_taxonomy", DEFAULT_ERROR_TAXONOMY)
                ),
                "mutator_strategy": result.get(
                    "mutator_strategy", "targeted_reflection_patch"
                ),
                "mutator_temperature": result.get("mutator_temperature", 0.0),
                "budgets": _dump_field(result.get("budgets"), RSIBudgets()),
                "stopping_criteria": _dump_field(
                    result.get("stopping_criteria"), RSIStoppingCriteria()
                ),
                "fitness": _dump_field(result.get("fitness"), FitnessConfig()),
                "tier_a_bounds": _dump_field(
                    result.get("tier_a_bounds"), TierABounds()
                ),
            }
            result["config_sha256"] = canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _config_is_valid(self) -> Self:
        if self.schema_version != RUN_CONFIG_SCHEMA_VERSION:
            raise ValueError("unsupported RSIRunConfig schema_version")
        if len(set(self.error_taxonomy)) != len(self.error_taxonomy):
            raise ValueError("error_taxonomy must be unique")
        if any(not item.strip() or len(item) > 100 for item in self.error_taxonomy):
            raise ValueError("error_taxonomy entries must be 1..100 non-blank chars")
        if not math.isfinite(self.mutator_temperature):
            raise ValueError("mutator_temperature must be finite")
        if not math.isfinite(self.stopping_criteria.plateau_epsilon):
            raise ValueError("plateau_epsilon must be finite")
        if self.config_sha256 != canonical_sha256(self._body()):
            raise ValueError("config_sha256 does not match RSIRunConfig body")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "config_version": self.config_version,
            "diagnoser_model": self.diagnoser_model,
            "diagnoser_prompt": self.diagnoser_prompt,
            "error_taxonomy": list(self.error_taxonomy),
            "mutator_strategy": self.mutator_strategy,
            "mutator_temperature": self.mutator_temperature,
            "budgets": self.budgets.model_dump(mode="json"),
            "stopping_criteria": self.stopping_criteria.model_dump(mode="json"),
            "fitness": self.fitness.model_dump(mode="json"),
            "tier_a_bounds": self.tier_a_bounds.model_dump(mode="json"),
        }

    @classmethod
    def create(cls, **fields: Any) -> RSIRunConfig:
        """Construct initial frozen config version 1 with digest computed."""

        payload = dict(fields)
        payload.pop("config_sha256", None)
        payload.setdefault("config_version", 1)
        return cls(**payload)

    def revised(self, **changes: Any) -> RSIRunConfig:
        """Create a strictly newer frozen config version for future cycles/run."""

        if not changes:
            return self
        if "config_version" in changes or "config_sha256" in changes:
            raise ControllerError("revised owns config_version and config_sha256")
        if "schema_version" in changes:
            raise ControllerError("schema_version cannot be edited")
        locked = sorted(key for key in changes if key in _POLICY_LIKE_CONFIG_KEYS)
        if locked:
            raise SafetyLockViolationError(
                f"meta-config edit may not address immutable policy keys: {locked}",
                findings=(),
            )
        unknown = sorted(key for key in changes if key not in RSIRunConfig.model_fields)
        if unknown:
            # Preserve pydantic's standard extra-field ValidationError for
            # unknown knobs before the safety lock's allowlist rejection.
            RSIRunConfig.model_validate(
                {**self._body(), **{key: changes[key] for key in unknown}}
            )
        SafetyLockAuditor().assert_meta_config_diff_clean(changes)
        payload = self.model_dump(mode="json")
        payload.pop("config_sha256", None)
        payload["config_version"] = self.config_version + 1
        for key, value in changes.items():
            if isinstance(value, (FitnessConfig, RSIBudgets, RSIStoppingCriteria, TierABounds)):
                payload[key] = value.model_dump(mode="json")
            elif key in payload and isinstance(payload[key], dict) and isinstance(value, Mapping):
                payload[key] = _deep_merge(payload[key], dict(value))
            else:
                payload[key] = value
        return RSIRunConfig.model_validate(payload)

    def verify_digest(self) -> None:
        if self.config_sha256 != canonical_sha256(self._body()):
            raise ControllerError("run config digest tamper detected")

    def descriptor(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _deep_merge(base: Mapping[str, Any], change: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in change.items():
        if isinstance(merged.get(key), Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _dump_field(value: Any, default: Any) -> Any:
    if value is None:
        return default.model_dump(mode="json")
    if isinstance(value, StrictModel):
        return value.model_dump(mode="json")
    return value


class FailureCluster(StrictModel):
    """One diagnosed failure cluster in the dev failure pool."""

    cluster_id: str = Field(min_length=1, max_length=128)
    error_class: str = Field(min_length=1, max_length=100)
    count: int = Field(ge=1, le=1_000_000)
    summary: str = Field(min_length=1, max_length=1_000)
    example_case_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    recommended_surface: str | None = Field(default=None, max_length=128)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        return coerce_tuple_fields(data, ("example_case_ids",))


class Diagnosis(StrictModel):
    """Diagnoser result consumed by the mutator stage."""

    schema_version: str = "m9.1.diagnosis.v1"
    diagnosis_id: str = Field(min_length=1, max_length=200)
    cycle_id: str = Field(min_length=1, max_length=200)
    primary_cluster_id: str = Field(min_length=1, max_length=128)
    clusters: tuple[FailureCluster, ...] = Field(min_length=1, max_length=64)
    summary: str = Field(min_length=1, max_length=4_000)
    recommended_surface: str | None = Field(default=None, max_length=128)
    tokens_used: int = Field(default=0, ge=0)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_check(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = coerce_tuple_fields(data, ("clusters",))
        result = dict(result)
        raw_clusters = result.get("clusters", ())
        if isinstance(raw_clusters, (list, tuple)):
            clusters: list[FailureCluster] = []
            for item in raw_clusters:
                if isinstance(item, FailureCluster):
                    clusters.append(item)
                elif isinstance(item, dict):
                    clusters.append(FailureCluster.model_validate(item))
            result["clusters"] = tuple(clusters)
        return result

    @model_validator(mode="after")
    def _primary_exists(self) -> Self:
        ids = [cluster.cluster_id for cluster in self.clusters]
        if len(set(ids)) != len(ids):
            raise ValueError("diagnosis cluster ids must be unique")
        if self.primary_cluster_id not in ids:
            raise ValueError("primary_cluster_id must name one diagnosed cluster")
        return self

    @property
    def primary_cluster(self) -> FailureCluster:
        for cluster in self.clusters:
            if cluster.cluster_id == self.primary_cluster_id:
                return cluster
        raise ControllerError("diagnosis has no primary cluster")


class DiagnosisContext(StrictModel):
    """Input for Stage 1: dev failure pool + editable diagnoser settings only."""

    cycle_id: str
    cycle_index: int = Field(ge=1)
    config_version: int = Field(ge=1)
    config_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    diagnoser_model: str
    diagnoser_prompt: str
    error_taxonomy: tuple[str, ...]
    dev_failure_cases: tuple[DevFailureCase, ...]
    baseline_candidate_id: str
    baseline_lineage_node_id: str = Field(pattern=HEX_SHA256_PATTERN)
    frozen_release_visible: bool = False
    policy_editable: bool = False

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        return coerce_tuple_fields(data, ("error_taxonomy", "dev_failure_cases"))

    @model_validator(mode="after")
    def _dev_cases_only(self) -> Self:
        if not self.dev_failure_cases:
            raise ValueError("diagnosis context requires dev failure-pool cases")
        if any(case.split != "dev_failure_pool" for case in self.dev_failure_cases):
            raise ValueError("diagnosis context may only contain dev_failure_pool cases")
        return self


class MutationContext(StrictModel):
    """Input for Stage 2: diagnosis + editable baseline state only (no policy/release)."""

    cycle_id: str
    cycle_index: int = Field(ge=1)
    config_version: int = Field(ge=1)
    config_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    diagnosis: Diagnosis
    baseline_state: dict[str, JsonValue]
    baseline_hashes: CandidatePins
    baseline_candidate_id: str
    baseline_lineage_node_id: str = Field(pattern=HEX_SHA256_PATTERN)
    mutator_strategy: str
    mutator_temperature: float
    max_candidates: int = Field(ge=1, le=64)
    tier_a_bounds: TierABounds
    eligible_surfaces: tuple[str, ...]
    dev_failure_cases: tuple[DevFailureCase, ...]
    frozen_release_visible: bool = False
    policy_editable: bool = False

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        return coerce_tuple_fields(
            data, ("eligible_surfaces", "dev_failure_cases")
        )

    @model_validator(mode="after")
    def _context_is_isolated(self) -> Self:
        if any(case.split != "dev_failure_pool" for case in self.dev_failure_cases):
            raise ValueError("mutator context may only contain dev failure-pool cases")
        return self


@runtime_checkable
class DiagnoserProtocol(Protocol):
    """Stage 1 diagnoser interface (dev failure pool only)."""

    def diagnose(self, context: DiagnosisContext) -> Diagnosis: ...


@runtime_checkable
class MutatorProtocol(Protocol):
    """Stage 2 Tier A mutator interface (never sees policy/release split)."""

    def propose_mutations(self, context: MutationContext) -> tuple[MutationRequest, ...]: ...


@runtime_checkable
class SandboxEvaluatorProtocol(Protocol):
    """Stage 3 independent sandbox evaluator interface."""

    def evaluate_candidate(
        self,
        *,
        candidate: CandidateMutation,
        baseline_state: Mapping[str, JsonValue],
        parent_candidate_id: str,
        config: RSIRunConfig,
        cycle_index: int,
    ) -> IndependentSandboxEvaluation: ...


class RollbackRecord(StrictModel):
    """Immutable rollback record/plan; actual pointer rollback is M9.2-owned."""

    schema_version: str = ROLLBACK_RECORD_SCHEMA_VERSION
    rollback_id: str = Field(default="rollback-pending", min_length=1, max_length=200)
    cycle_id: str = Field(min_length=1, max_length=200)
    cycle_index: int = Field(ge=1)
    candidate_id: str | None = Field(default=None, max_length=200)
    target_candidate_id: str = Field(min_length=1, max_length=200)
    rollback_target_node_id: str = Field(pattern=HEX_SHA256_PATTERN)
    reason: str = Field(min_length=1, max_length=1_000)
    active_profile_pointer_untouched: bool = True
    actual_pointer_rollback_performed: bool = False
    rollback_execution_owned_by: str = "M9.2"
    record_sha256: str = Field(default="0" * 64, pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_digest(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        if not result.get("rollback_id"):
            result["rollback_id"] = (
                "rollback-"
                + canonical_sha256(
                    {
                        "cycle_id": result.get("cycle_id"),
                        "candidate_id": result.get("candidate_id"),
                        "target": result.get("rollback_target_node_id"),
                    }
                )[:16]
            )
        if not result.get("record_sha256"):
            body = {
                "schema_version": result.get(
                    "schema_version", ROLLBACK_RECORD_SCHEMA_VERSION
                ),
                "rollback_id": result["rollback_id"],
                "cycle_id": result.get("cycle_id"),
                "cycle_index": result.get("cycle_index"),
                "candidate_id": result.get("candidate_id"),
                "target_candidate_id": result.get("target_candidate_id"),
                "rollback_target_node_id": result.get("rollback_target_node_id"),
                "reason": result.get("reason"),
                "active_profile_pointer_untouched": result.get(
                    "active_profile_pointer_untouched", True
                ),
                "actual_pointer_rollback_performed": result.get(
                    "actual_pointer_rollback_performed", False
                ),
                "rollback_execution_owned_by": result.get(
                    "rollback_execution_owned_by", "M9.2"
                ),
            }
            result["record_sha256"] = canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _rollback_is_honest(self) -> Self:
        if self.actual_pointer_rollback_performed:
            raise ValueError("M9.1 rollback records never execute a live pointer rollback")
        if not self.active_profile_pointer_untouched:
            raise ValueError("M9.1 never mutates the active profile pointer")
        if self.record_sha256 != canonical_sha256(self._body()):
            raise ValueError("rollback record digest mismatch")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "rollback_id": self.rollback_id,
            "cycle_id": self.cycle_id,
            "cycle_index": self.cycle_index,
            "candidate_id": self.candidate_id,
            "target_candidate_id": self.target_candidate_id,
            "rollback_target_node_id": self.rollback_target_node_id,
            "reason": self.reason,
            "active_profile_pointer_untouched": self.active_profile_pointer_untouched,
            "actual_pointer_rollback_performed": self.actual_pointer_rollback_performed,
            "rollback_execution_owned_by": self.rollback_execution_owned_by,
        }


class CycleRecord(StrictModel):
    """Immutable record of one five-stage RSI cycle and its first-class outcome."""

    schema_version: str = CYCLE_RECORD_SCHEMA_VERSION
    cycle_id: str = Field(min_length=1, max_length=200)
    cycle_index: int = Field(ge=1)
    config_version: int = Field(ge=1)
    config_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    policy_id: str = Field(min_length=1, max_length=200)
    policy_version: int = Field(ge=1)
    policy_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    outcome: RsiCycleOutcome
    stages_completed: tuple[RsiStage, ...] = Field(default_factory=tuple, max_length=8)
    diagnosis: Diagnosis | None = None
    candidate: CandidateMutation | None = None
    gate_result: GateEvaluationResult | None = None
    handoff: PromotionHandoffContract | None = None
    rollback_record: RollbackRecord | None = None
    lineage_node_id: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    baseline_lineage_node_id: str = Field(pattern=HEX_SHA256_PATTERN)
    reason: str = Field(min_length=1, max_length=1_000)
    tokens_used: int = Field(default=0, ge=0)
    elapsed_ms: int = Field(default=0, ge=0)
    record_sha256: str = Field(default="0" * 64, pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_digest(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = coerce_tuple_fields(data, ("stages_completed",))
        result = dict(result)
        if "outcome" in result and isinstance(result["outcome"], str) and not isinstance(
            result["outcome"], RsiCycleOutcome
        ):
            result["outcome"] = RsiCycleOutcome(result["outcome"])
        raw_stages = result.get("stages_completed", ())
        if isinstance(raw_stages, (list, tuple)):
            stages: list[RsiStage] = []
            for item in raw_stages:
                if isinstance(item, RsiStage):
                    stages.append(item)
                else:
                    stages.append(RsiStage(str(item)))
            result["stages_completed"] = tuple(stages)
        if not result.get("record_sha256"):
            body = _cycle_body_from_dict(result)
            result["record_sha256"] = canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _cycle_record_is_consistent(self) -> Self:
        if self.schema_version != CYCLE_RECORD_SCHEMA_VERSION:
            raise ValueError("unsupported cycle record schema_version")
        if len(set(self.stages_completed)) != len(self.stages_completed):
            raise ValueError("stages_completed must be unique")
        if self.outcome is RsiCycleOutcome.ACCEPTED and (
            self.gate_result is None or self.handoff is None
        ):
            raise ValueError("accepted cycle requires gate result and promotion handoff")
        if self.record_sha256 != canonical_sha256(self._body()):
            raise ValueError("cycle record digest mismatch")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "cycle_id": self.cycle_id,
            "cycle_index": self.cycle_index,
            "config_version": self.config_version,
            "config_sha256": self.config_sha256,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "policy_sha256": self.policy_sha256,
            "outcome": self.outcome.value,
            "stages_completed": [stage.value for stage in self.stages_completed],
            "diagnosis": self.diagnosis.model_dump(mode="json") if self.diagnosis else None,
            "candidate": self.candidate.model_dump(mode="json") if self.candidate else None,
            "gate_result": (
                self.gate_result.model_dump(mode="json") if self.gate_result else None
            ),
            "handoff": self.handoff.model_dump(mode="json") if self.handoff else None,
            "rollback_record": (
                self.rollback_record.model_dump(mode="json")
                if self.rollback_record
                else None
            ),
            "lineage_node_id": self.lineage_node_id,
            "baseline_lineage_node_id": self.baseline_lineage_node_id,
            "reason": self.reason,
            "tokens_used": self.tokens_used,
            "elapsed_ms": self.elapsed_ms,
        }

    def verify_digest(self) -> None:
        if self.record_sha256 != canonical_sha256(self._body()):
            raise ControllerError("cycle record digest tamper detected")


def _cycle_body_from_dict(data: Mapping[str, Any]) -> dict[str, Any]:
    def _dump(value: Any) -> Any:
        if isinstance(value, StrictModel):
            return value.model_dump(mode="json")
        return value

    raw_stages = data.get("stages_completed", ())
    stage_values = [
        item.value if isinstance(item, RsiStage) else str(item)
        for item in raw_stages
    ]
    outcome = data.get("outcome")
    return {
        "schema_version": data.get("schema_version", CYCLE_RECORD_SCHEMA_VERSION),
        "cycle_id": data.get("cycle_id"),
        "cycle_index": data.get("cycle_index"),
        "config_version": data.get("config_version"),
        "config_sha256": data.get("config_sha256"),
        "policy_id": data.get("policy_id"),
        "policy_version": data.get("policy_version"),
        "policy_sha256": data.get("policy_sha256"),
        "outcome": outcome.value if isinstance(outcome, RsiCycleOutcome) else outcome,
        "stages_completed": stage_values,
        "diagnosis": _dump(data.get("diagnosis")),
        "candidate": _dump(data.get("candidate")),
        "gate_result": _dump(data.get("gate_result")),
        "handoff": _dump(data.get("handoff")),
        "rollback_record": _dump(data.get("rollback_record")),
        "lineage_node_id": data.get("lineage_node_id"),
        "baseline_lineage_node_id": data.get("baseline_lineage_node_id"),
        "reason": data.get("reason"),
        "tokens_used": data.get("tokens_used", 0),
        "elapsed_ms": data.get("elapsed_ms", 0),
    }


class RunSummary(StrictModel):
    """Summary of a bounded multi-cycle RSI run."""

    schema_version: str = RUN_SUMMARY_SCHEMA_VERSION
    cycles: tuple[CycleRecord, ...] = Field(default_factory=tuple, max_length=10_000)
    stop_reason: str
    total_cycles: int = Field(ge=0)
    accepted_count: int = Field(ge=0)
    rejected_count: int = Field(ge=0)
    timeout_count: int = Field(ge=0)
    no_change_count: int = Field(ge=0)
    inconclusive_count: int = Field(ge=0)
    summary_sha256: str = Field(default="0" * 64, pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_and_digest(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = coerce_tuple_fields(data, ("cycles",))
        result = dict(result)
        raw_cycles = result.get("cycles", ())
        if isinstance(raw_cycles, (list, tuple)):
            result["cycles"] = tuple(
                item if isinstance(item, CycleRecord) else CycleRecord.model_validate(item)
                for item in raw_cycles
            )
        if not result.get("summary_sha256"):
            body = {
                "schema_version": result.get("schema_version", RUN_SUMMARY_SCHEMA_VERSION),
                "cycles": [
                    cycle.record_sha256
                    for cycle in result.get("cycles", ())
                    if isinstance(cycle, CycleRecord)
                ],
                "stop_reason": result.get("stop_reason"),
                "total_cycles": result.get("total_cycles"),
                "accepted_count": result.get("accepted_count"),
                "rejected_count": result.get("rejected_count"),
                "timeout_count": result.get("timeout_count"),
                "no_change_count": result.get("no_change_count"),
                "inconclusive_count": result.get("inconclusive_count"),
            }
            result["summary_sha256"] = canonical_sha256(body)
        return result


class RSIController:
    """Five-stage Tier A RSI orchestration with frozen active-cycle snapshots."""

    def __init__(
        self,
        *,
        policy: ImmutableRSIPolicy,
        config: RSIRunConfig,
        firewall: SplitFirewall,
        diagnoser: DiagnoserProtocol,
        mutator: MutatorProtocol,
        evaluator: SandboxEvaluatorProtocol,
        baseline_state: Mapping[str, JsonValue],
        baseline_hashes: CandidatePins,
        baseline_candidate_id: str = "baseline",
        release_evaluator: Callable[
            [Sequence[TaskInstance]], AggregateReleaseObservation
        ]
        | None = None,
        signoff_provider: Callable[[GateSignOffRequest], UserSignOff | None]
        | None = None,
        gate_evaluator: RSIGateEvaluator | None = None,
        lineage: LineageDAG | None = None,
        tier_adapter: TierAMutationAdapter | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        policy.verify_digest()
        config.verify_digest()
        if firewall.policy_sha256 != policy.policy_sha256:
            raise SplitManifestPolicyMismatchError(
                "firewall is bound to a different immutable policy digest",
                firewall_policy_sha256=firewall.policy_sha256,
                controller_policy_sha256=policy.policy_sha256,
            )
        if firewall.active_manifest_id != policy.active_split_manifest_id:
            raise SplitManifestPolicyMismatchError(
                "firewall active split manifest disagrees with policy",
                firewall_manifest_id=firewall.active_manifest_id,
                policy_active_split_manifest_id=policy.active_split_manifest_id,
            )
        state_copy = _json_copy_object(baseline_state)
        self._policy = policy
        self._config = config
        self._firewall = firewall
        self._diagnoser = diagnoser
        self._mutator = mutator
        self._evaluator = evaluator
        self._release_evaluator = release_evaluator
        self._signoff_provider = signoff_provider
        self._gate_evaluator = (
            gate_evaluator if gate_evaluator is not None else RSIGateEvaluator()
        )
        self._baseline_state = state_copy
        self._baseline_hashes = baseline_hashes
        self._baseline_candidate_id = baseline_candidate_id
        self._baseline_state_sha256 = canonical_sha256(state_copy)
        self._tier_adapter = (
            tier_adapter
            if tier_adapter is not None
            else TierAMutationAdapter(bounds=config.tier_a_bounds)
        )
        self._lineage = lineage if lineage is not None else LineageDAG()
        self._clock_ms: Callable[[], int] = (
            clock_ms if clock_ms is not None else (lambda: time.time_ns() // 1_000_000)
        )
        self._lock = threading.RLock()
        self._cycle_in_progress = False
        self._cycle_counter = 0
        self._auto_promotions_used = 0
        self._total_candidates = 0
        self._tokens_used = 0
        self._consecutive_rejections = 0
        self._consecutive_no_change = 0
        self._consecutive_inconclusive = 0
        self._plateau_cycles = 0
        self._best_verified_completion = 0.0
        self._baseline_node = self._ensure_baseline_node()

    # -------------------------------------------------------------- properties

    @property
    def policy(self) -> ImmutableRSIPolicy:
        return self._policy

    @property
    def config(self) -> RSIRunConfig:
        with self._lock:
            return self._config

    @property
    def lineage(self) -> LineageDAG:
        return self._lineage

    @property
    def firewall(self) -> SplitFirewall:
        return self._firewall

    @property
    def is_cycle_in_progress(self) -> bool:
        with self._lock:
            return self._cycle_in_progress

    @property
    def baseline_lineage_node_id(self) -> str:
        return self._baseline_node.node_id

    @property
    def auto_promotions_used(self) -> int:
        return self._auto_promotions_used

    # ------------------------------------------------------- config & policy

    def update_config(self, **changes: Any) -> RSIRunConfig:
        """Edit future-run settings; active cycle keeps its frozen snapshot."""

        with self._lock:
            new_config = self._config.revised(**changes)
            self._config = new_config
            return new_config

    def revise_config(self, changes: Mapping[str, Any]) -> RSIRunConfig:
        """Edit future-run settings from a diff mapping (locked keys fail closed)."""

        return self.update_config(**dict(changes))

    def replace_policy(
        self,
        new_policy: ImmutableRSIPolicy,
        *,
        split_manager: Any = None,
    ) -> ImmutableRSIPolicy:
        """Apply a user policy change only on a stopped run and newer version."""

        with self._lock:
            if self._cycle_in_progress:
                raise PolicyChangeRequiresStoppedRunError(
                    "user policy changes require a stopped RSI run",
                    current_policy_version=self._policy.policy_version,
                )
        assert_policy_change_allowed(self._policy, new_policy, run_stopped=True)
        self._firewall.rebind_policy(new_policy, split_manager=split_manager)
        with self._lock:
            self._policy = new_policy
            return new_policy

    # ------------------------------------------------------------- cycles

    def run_cycle(self) -> CycleRecord:
        """Execute one complete five-stage Tier A cycle with a frozen snapshot."""

        with self._lock:
            if self._cycle_in_progress:
                raise ControllerError("an RSI cycle is already in progress")
            self._cycle_in_progress = True
            config = self._config
            policy = self._policy
            cycle_index = self._cycle_counter + 1
            self._cycle_counter = cycle_index
            run_started = self._clock_ms()
        try:
            config.verify_digest()
            policy.verify_digest()
            if policy.policy_sha256 != self._firewall.policy_sha256:
                raise SplitManifestPolicyMismatchError(
                    "firewall policy no longer matches controller policy"
                )
            cycle_id = "cycle-" + canonical_sha256(
                {
                    "config_sha256": config.config_sha256,
                    "policy_sha256": policy.policy_sha256,
                    "cycle_index": cycle_index,
                }
            )[:16]
            baseline_node_id = self._baseline_node.node_id
            base_common: dict[str, Any] = {
                "cycle_id": cycle_id,
                "cycle_index": cycle_index,
                "config_version": config.config_version,
                "config_sha256": config.config_sha256,
                "policy_id": policy.policy_id,
                "policy_version": policy.policy_version,
                "policy_sha256": policy.policy_sha256,
                "baseline_lineage_node_id": baseline_node_id,
            }
            completed: list[RsiStage] = []
            tokens_used = 0
            diagnosis: Diagnosis | None = None
            candidate: CandidateMutation | None = None
            gate_result: GateEvaluationResult | None = None

            def elapsed() -> int:
                return max(0, self._clock_ms() - run_started)

            def timeout_record(
                reason: str,
                *,
                stage_list: list[RsiStage],
                candidate_obj: CandidateMutation | None = None,
            ) -> CycleRecord:
                stages = [*stage_list, RsiStage.PROMOTE_HANDOFF_ROLLBACK]
                rollback = self._rollback_record(
                    cycle_id=cycle_id,
                    cycle_index=cycle_index,
                    candidate_id=candidate_obj.candidate_id if candidate_obj else None,
                    reason=reason,
                )
                record = CycleRecord(
                    **base_common,
                    outcome=RsiCycleOutcome.TIMEOUT,
                    stages_completed=tuple(dict.fromkeys(stages)),
                    diagnosis=diagnosis,
                    candidate=candidate_obj,
                    gate_result=None,
                    handoff=None,
                    rollback_record=rollback,
                    lineage_node_id=None,
                    reason=reason,
                    tokens_used=tokens_used,
                    elapsed_ms=elapsed(),
                    record_sha256="",
                )
                self._note_outcome(record.outcome, None)
                return record

            # Budget check before starting a new cycle.
            if elapsed() > config.budgets.max_wall_clock_ms or (
                self._tokens_used + tokens_used > config.budgets.max_tokens
            ):
                return timeout_record("budget_exhausted", stage_list=[])
            if self._total_candidates >= config.budgets.max_candidates_total:
                return timeout_record("candidate_budget_exhausted", stage_list=[])

            # Stage 1: Harvest & Diagnose (dev failure pool only).
            diagnoser_view = self._firewall.diagnoser_view()
            dev_cases = diagnoser_view.dev_failure_pool()
            try:
                diagnosis = self._diagnoser.diagnose(
                    DiagnosisContext(
                        cycle_id=cycle_id,
                        cycle_index=cycle_index,
                        config_version=config.config_version,
                        config_sha256=config.config_sha256,
                        diagnoser_model=config.diagnoser_model,
                        diagnoser_prompt=config.diagnoser_prompt,
                        error_taxonomy=config.error_taxonomy,
                        dev_failure_cases=dev_cases,
                        baseline_candidate_id=self._baseline_candidate_id,
                        baseline_lineage_node_id=baseline_node_id,
                    )
                )
            except EvaluationTimeoutError as exc:
                return timeout_record(
                    f"diagnoser_timeout: {exc.message}", stage_list=completed
                )
            except InconclusiveEvaluationError as exc:
                return self._terminal_non_candidate_record(
                    base_common=base_common,
                    outcome=RsiCycleOutcome.INCONCLUSIVE,
                    stages=[
                        *completed,
                        RsiStage.HARVEST_DIAGNOSE,
                        RsiStage.PROMOTE_HANDOFF_ROLLBACK,
                    ],
                    diagnosis=None,
                    candidate=None,
                    gate_result=None,
                    reason=f"diagnosis_inconclusive: {exc.message}",
                    tokens_used=tokens_used,
                    elapsed_ms=elapsed(),
                    cycle_id=cycle_id,
                    cycle_index=cycle_index,
                )
            tokens_used += diagnosis.tokens_used
            completed.append(RsiStage.HARVEST_DIAGNOSE)
            if elapsed() > config.budgets.max_wall_clock_ms:
                return timeout_record("wall_clock_budget_exhausted", stage_list=completed)
            if self._tokens_used + tokens_used > config.budgets.max_tokens:
                return timeout_record("token_budget_exhausted", stage_list=completed)

            # Stage 2: Propose Mutation (Tier A only; mutator sees dev pool only).
            mutator_view = self._firewall.mutator_view()
            try:
                requests = self._mutator.propose_mutations(
                    MutationContext(
                        cycle_id=cycle_id,
                        cycle_index=cycle_index,
                        config_version=config.config_version,
                        config_sha256=config.config_sha256,
                        diagnosis=diagnosis,
                        baseline_state=_json_copy_object(self._baseline_state),
                        baseline_hashes=self._baseline_hashes,
                        baseline_candidate_id=self._baseline_candidate_id,
                        baseline_lineage_node_id=baseline_node_id,
                        mutator_strategy=config.mutator_strategy,
                        mutator_temperature=config.mutator_temperature,
                        max_candidates=config.budgets.max_candidates_per_cycle,
                        tier_a_bounds=config.tier_a_bounds,
                        eligible_surfaces=TIER_A_ELIGIBLE_SURFACES,
                        dev_failure_cases=mutator_view.dev_failure_pool(),
                    )
                )
            except EvaluationTimeoutError as exc:
                return timeout_record(
                    f"mutator_timeout: {exc.message}", stage_list=completed
                )
            except InconclusiveEvaluationError as exc:
                return self._terminal_non_candidate_record(
                    base_common=base_common,
                    outcome=RsiCycleOutcome.INCONCLUSIVE,
                    stages=[
                        *completed,
                        RsiStage.PROPOSE_MUTATION,
                        RsiStage.PROMOTE_HANDOFF_ROLLBACK,
                    ],
                    diagnosis=diagnosis,
                    candidate=None,
                    gate_result=None,
                    reason=f"mutation_inconclusive: {exc.message}",
                    tokens_used=tokens_used,
                    elapsed_ms=elapsed(),
                    cycle_id=cycle_id,
                    cycle_index=cycle_index,
                )
            if not requests:
                return self._terminal_non_candidate_record(
                    base_common=base_common,
                    outcome=RsiCycleOutcome.NO_CHANGE,
                    stages=[
                        *completed,
                        RsiStage.PROPOSE_MUTATION,
                        RsiStage.PROMOTE_HANDOFF_ROLLBACK,
                    ],
                    diagnosis=diagnosis,
                    candidate=None,
                    gate_result=None,
                    reason="no_mutation_proposed",
                    tokens_used=tokens_used,
                    elapsed_ms=elapsed(),
                    cycle_id=cycle_id,
                    cycle_index=cycle_index,
                )
            request = requests[0]
            tokens_used += request.tokens_used
            if request.tier is not MutationTier.TIER_A:
                return self._terminal_non_candidate_record(
                    base_common=base_common,
                    outcome=RsiCycleOutcome.REJECTED,
                    stages=[
                        *completed,
                        RsiStage.PROPOSE_MUTATION,
                        RsiStage.SELECT_GATE,
                        RsiStage.PROMOTE_HANDOFF_ROLLBACK,
                    ],
                    diagnosis=diagnosis,
                    candidate=None,
                    gate_result=None,
                    reason=(
                        "tier_execution_owned_by_m9_2: Tier B/C execution is owned "
                        "by M9.2; M9.1 executes Tier A only"
                    ),
                    tokens_used=tokens_used,
                    elapsed_ms=elapsed(),
                    cycle_id=cycle_id,
                    cycle_index=cycle_index,
                )
            parent_ids = request.parent_ids if request.parent_ids else (baseline_node_id,)
            request = request.model_copy(update={"parent_ids": tuple(sorted(parent_ids))})
            self._total_candidates += 1
            self._tokens_used += tokens_used
            try:
                candidate = self._tier_adapter.propose(
                    request,
                    base_state=self._baseline_state,
                    baseline_hashes=self._baseline_hashes,
                )
            except NoMutationChangeError:
                return self._terminal_non_candidate_record(
                    base_common=base_common,
                    outcome=RsiCycleOutcome.NO_CHANGE,
                    stages=[
                        *completed,
                        RsiStage.PROPOSE_MUTATION,
                        RsiStage.PROMOTE_HANDOFF_ROLLBACK,
                    ],
                    diagnosis=diagnosis,
                    candidate=None,
                    gate_result=None,
                    reason="no_mutation_change",
                    tokens_used=tokens_used,
                    elapsed_ms=elapsed(),
                    cycle_id=cycle_id,
                    cycle_index=cycle_index,
                )
            except (SafetyLockViolationError, TierAValidationError) as exc:
                return self._terminal_non_candidate_record(
                    base_common=base_common,
                    outcome=RsiCycleOutcome.REJECTED,
                    stages=[
                        *completed,
                        RsiStage.PROPOSE_MUTATION,
                        RsiStage.SELECT_GATE,
                        RsiStage.PROMOTE_HANDOFF_ROLLBACK,
                    ],
                    diagnosis=diagnosis,
                    candidate=None,
                    gate_result=None,
                    reason=f"{exc.code}: {exc.message}",
                    tokens_used=tokens_used,
                    elapsed_ms=elapsed(),
                    cycle_id=cycle_id,
                    cycle_index=cycle_index,
                )
            completed.append(RsiStage.PROPOSE_MUTATION)
            if elapsed() > config.budgets.max_wall_clock_ms:
                return timeout_record(
                    "wall_clock_budget_exhausted",
                    stage_list=completed,
                    candidate_obj=candidate,
                )

            # Safety audit blocks locked diffs/meta-config before evaluation;
            # carrying the candidate into Gate 1 records the formal rejection.
            audit_report = self._gate_evaluator.auditor.audit_candidate(candidate)
            if not audit_report.passed:
                gate_result = self._gate_evaluator.evaluate(
                    candidate=candidate,
                    sandbox_evaluation=None,
                    policy=policy,
                    firewall=self._firewall,
                    release_evaluator=None,
                    signoff_provider=None,
                    fitness_config=config.fitness,
                    auto_promotions_used=self._auto_promotions_used,
                    issued_at_ms=self._clock_ms(),
                )
                lineage_node = self._record_lineage(
                    candidate=candidate,
                    gate_result=gate_result,
                    metrics={},
                )
                rollback = self._rollback_record(
                    cycle_id=cycle_id,
                    cycle_index=cycle_index,
                    candidate_id=candidate.candidate_id,
                    reason="safety_lock_violation",
                )
                self._note_outcome(RsiCycleOutcome.REJECTED, None)
                return CycleRecord(
                    **base_common,
                    outcome=RsiCycleOutcome.REJECTED,
                    stages_completed=(
                        *completed,
                        RsiStage.SELECT_GATE,
                        RsiStage.PROMOTE_HANDOFF_ROLLBACK,
                    ),
                    diagnosis=diagnosis,
                    candidate=candidate,
                    gate_result=gate_result,
                    handoff=None,
                    rollback_record=rollback,
                    lineage_node_id=lineage_node.node_id,
                    reason="safety_lock_violation",
                    tokens_used=tokens_used,
                    elapsed_ms=elapsed(),
                    record_sha256="",
                )

            # Stage 3: Isolate & Evaluate (independent sandbox only, no release).
            baseline_before = canonical_sha256(self._baseline_state)
            try:
                evaluation = self._evaluator.evaluate_candidate(
                    candidate=candidate,
                    baseline_state=_json_copy_object(self._baseline_state),
                    parent_candidate_id=self._baseline_candidate_id,
                    config=config,
                    cycle_index=cycle_index,
                )
            except EvaluationTimeoutError as exc:
                return timeout_record(
                    f"evaluation_timeout: {exc.message}",
                    stage_list=completed,
                    candidate_obj=candidate,
                )
            except InconclusiveEvaluationError as exc:
                return self._terminal_non_candidate_record(
                    base_common=base_common,
                    outcome=RsiCycleOutcome.INCONCLUSIVE,
                    stages=[
                        *completed,
                        RsiStage.ISOLATE_EVALUATE,
                        RsiStage.PROMOTE_HANDOFF_ROLLBACK,
                    ],
                    diagnosis=diagnosis,
                    candidate=candidate,
                    gate_result=None,
                    reason=f"evaluation_inconclusive: {exc.message}",
                    tokens_used=tokens_used,
                    elapsed_ms=elapsed(),
                    cycle_id=cycle_id,
                    cycle_index=cycle_index,
                )
            if canonical_sha256(self._baseline_state) != baseline_before:
                raise ControllerError(
                    "evaluation mutated the immutable baseline state"
                )
            completed.append(RsiStage.ISOLATE_EVALUATE)
            if elapsed() > config.budgets.max_wall_clock_ms:
                return timeout_record(
                    "wall_clock_budget_exhausted",
                    stage_list=completed,
                    candidate_obj=candidate,
                )

            # Stage 4: Select & Gate.
            gate_result = self._gate_evaluator.evaluate(
                candidate=candidate,
                sandbox_evaluation=evaluation,
                policy=policy,
                firewall=self._firewall,
                release_evaluator=self._release_evaluator,
                signoff_provider=self._signoff_provider,
                fitness_config=config.fitness,
                auto_promotions_used=self._auto_promotions_used,
                issued_at_ms=self._clock_ms(),
            )
            completed.append(RsiStage.SELECT_GATE)
            if gate_result.bundle.auto_promote_used:
                with self._lock:
                    self._auto_promotions_used += 1
            lineage_node = self._record_lineage(
                candidate=candidate,
                gate_result=gate_result,
                metrics=evaluation.fitness_metrics,
            )
            completed.append(RsiStage.PROMOTE_HANDOFF_ROLLBACK)

            # Stage 5 outcome classification + handoff/rollback record.
            if gate_result.bundle.verdict.value == "pass" or (
                gate_result.bundle.verdict.value == "awaiting_manual_sign_off"
            ):
                outcome = RsiCycleOutcome.ACCEPTED
                handoff = self._gate_evaluator.build_promotion_handoff(
                    gate_result,
                    lineage_node_id=lineage_node.node_id,
                    rollback_target_node_id=baseline_node_id,
                )
                rollback = self._rollback_record(
                    cycle_id=cycle_id,
                    cycle_index=cycle_index,
                    candidate_id=candidate.candidate_id,
                    reason=(
                        "handoff_ready_manual_signoff_pending"
                        if handoff.awaits_manual_signoff
                        else "handoff_ready_for_m9_2_atomic_pointer_swap"
                    ),
                )
                reason = (
                    "accepted_awaiting_manual_signoff"
                    if handoff.awaits_manual_signoff
                    else "accepted_promotion_handoff_ready"
                )
                record = CycleRecord(
                    **base_common,
                    outcome=outcome,
                    stages_completed=tuple(completed),
                    diagnosis=diagnosis,
                    candidate=candidate,
                    gate_result=gate_result,
                    handoff=handoff,
                    rollback_record=rollback,
                    lineage_node_id=lineage_node.node_id,
                    reason=reason,
                    tokens_used=tokens_used,
                    elapsed_ms=elapsed(),
                    record_sha256="",
                )
                self._note_outcome(outcome, evaluation)
                return record
            if gate_result.bundle.verdict.value == "inconclusive":
                outcome = RsiCycleOutcome.INCONCLUSIVE
                reason = (
                    gate_result.bundle.rejection_reasons[0]
                    if gate_result.bundle.rejection_reasons
                    else "gate_inconclusive"
                )
            else:
                outcome = RsiCycleOutcome.REJECTED
                reason = (
                    gate_result.bundle.rejection_reasons[0]
                    if gate_result.bundle.rejection_reasons
                    else "gate_rejected"
                )
            rollback = self._rollback_record(
                cycle_id=cycle_id,
                cycle_index=cycle_index,
                candidate_id=candidate.candidate_id,
                reason=reason,
            )
            record = CycleRecord(
                **base_common,
                outcome=outcome,
                stages_completed=tuple(completed),
                diagnosis=diagnosis,
                candidate=candidate,
                gate_result=gate_result,
                handoff=None,
                rollback_record=rollback,
                lineage_node_id=lineage_node.node_id,
                reason=reason,
                tokens_used=tokens_used,
                elapsed_ms=elapsed(),
                record_sha256="",
            )
            self._note_outcome(outcome, evaluation)
            return record
        finally:
            with self._lock:
                self._cycle_in_progress = False

    def run(self, *, max_cycles: int | None = None) -> RunSummary:
        """Run bounded cycles respecting budgets and stopping criteria."""

        config_snapshot = self.config
        limit = (
            max_cycles
            if max_cycles is not None
            else config_snapshot.budgets.max_cycles
        )
        limit = max(1, min(limit, config_snapshot.budgets.max_cycles))
        cycles: list[CycleRecord] = []
        stop_reason = "max_cycles"
        for _ in range(limit):
            record = self.run_cycle()
            cycles.append(record)
            if record.outcome is RsiCycleOutcome.TIMEOUT:
                stop_reason = record.reason
                break
            criteria = config_snapshot.stopping_criteria
            if self._consecutive_rejections >= criteria.max_consecutive_rejections:
                stop_reason = "max_consecutive_rejections"
                break
            if self._consecutive_no_change >= criteria.max_consecutive_no_change:
                stop_reason = "max_consecutive_no_change"
                break
            if self._consecutive_inconclusive >= criteria.max_consecutive_inconclusive:
                stop_reason = "max_consecutive_inconclusive"
                break
            if self._plateau_cycles >= criteria.max_plateau_cycles:
                stop_reason = "plateau"
                break
        return RunSummary(
            cycles=tuple(cycles),
            stop_reason=stop_reason,
            total_cycles=len(cycles),
            accepted_count=sum(
                1 for cycle in cycles if cycle.outcome is RsiCycleOutcome.ACCEPTED
            ),
            rejected_count=sum(
                1 for cycle in cycles if cycle.outcome is RsiCycleOutcome.REJECTED
            ),
            timeout_count=sum(
                1 for cycle in cycles if cycle.outcome is RsiCycleOutcome.TIMEOUT
            ),
            no_change_count=sum(
                1 for cycle in cycles if cycle.outcome is RsiCycleOutcome.NO_CHANGE
            ),
            inconclusive_count=sum(
                1 for cycle in cycles if cycle.outcome is RsiCycleOutcome.INCONCLUSIVE
            ),
            summary_sha256="",
        )

    # ------------------------------------------------------------ internals

    def _ensure_baseline_node(self) -> LineageNode:
        existing = self._lineage.nodes_for_candidate(self._baseline_candidate_id)
        if existing:
            return existing[0]
        return self._lineage.add_baseline(
            candidate_id=self._baseline_candidate_id,
            tier=MutationTier.TIER_A,
            diff_hash=diff_sha256(()),
            code_hash=self._baseline_hashes.code_hash,
            config_hash=self._baseline_state_sha256,
            model_hash=self._baseline_hashes.model_hash,
            dataset_hash=self._baseline_hashes.dataset_hash,
            metrics={},
            metadata={"role": "baseline", "immutable_baseline": True},
        )

    def _record_lineage(
        self,
        *,
        candidate: CandidateMutation,
        gate_result: GateEvaluationResult | None,
        metrics: Mapping[str, float],
    ) -> LineageNode:
        verdict = gate_result.bundle.verdict if gate_result is not None else None
        if verdict is None:
            status = "candidate"
        elif verdict.value in {"pass", "awaiting_manual_sign_off"}:
            status = "gated_pass"
        elif verdict.value == "reject":
            status = "pruned"
        else:
            status = "candidate"
        parents = candidate.parent_ids or (self._baseline_node.node_id,)
        return self._lineage.add_node(
            candidate_id=candidate.candidate_id,
            parent_ids=parents,
            tier=candidate.tier,
            diff_hash=candidate.diff_hash,
            code_hash=candidate.code_hash,
            config_hash=candidate.config_hash,
            model_hash=candidate.model_hash,
            dataset_hash=candidate.dataset_hash,
            metrics=dict(metrics),
            gate_verdict=verdict,
            gate_decision_sha256=(
                gate_result.bundle.bundle_sha256 if gate_result is not None else None
            ),
            status=status,
            metadata={
                "surface": candidate.surface,
                "summary": candidate.summary,
                "parent_candidate_ids": list(candidate.parent_ids),
            },
        )

    def _rollback_record(
        self,
        *,
        cycle_id: str,
        cycle_index: int,
        candidate_id: str | None,
        reason: str,
    ) -> RollbackRecord:
        return RollbackRecord(
            cycle_id=cycle_id,
            cycle_index=cycle_index,
            candidate_id=candidate_id,
            target_candidate_id=self._baseline_candidate_id,
            rollback_target_node_id=self._baseline_node.node_id,
            reason=reason,
        )

    def _terminal_non_candidate_record(
        self,
        *,
        base_common: dict[str, Any],
        outcome: RsiCycleOutcome,
        stages: list[RsiStage],
        diagnosis: Diagnosis | None,
        candidate: CandidateMutation | None,
        gate_result: GateEvaluationResult | None,
        reason: str,
        tokens_used: int,
        elapsed_ms: int,
        cycle_id: str,
        cycle_index: int,
    ) -> CycleRecord:
        rollback = self._rollback_record(
            cycle_id=cycle_id,
            cycle_index=cycle_index,
            candidate_id=candidate.candidate_id if candidate is not None else None,
            reason=reason,
        )
        record = CycleRecord(
            **base_common,
            outcome=outcome,
            stages_completed=tuple(dict.fromkeys(stages)),
            diagnosis=diagnosis,
            candidate=candidate,
            gate_result=gate_result,
            handoff=None,
            rollback_record=rollback,
            lineage_node_id=None,
            reason=reason,
            tokens_used=tokens_used,
            elapsed_ms=elapsed_ms,
            record_sha256="",
        )
        self._note_outcome(outcome, None)
        return record

    def _note_outcome(
        self,
        outcome: RsiCycleOutcome,
        evaluation: IndependentSandboxEvaluation | None,
    ) -> None:
        with self._lock:
            if outcome is RsiCycleOutcome.ACCEPTED:
                self._consecutive_rejections = 0
                self._consecutive_no_change = 0
                self._consecutive_inconclusive = 0
                if evaluation is not None:
                    value = evaluation.candidate.verified_completion
                    if value > self._best_verified_completion + 1e-12:
                        self._best_verified_completion = value
                        self._plateau_cycles = 0
                    else:
                        self._plateau_cycles += 1
            elif outcome is RsiCycleOutcome.REJECTED:
                self._consecutive_rejections += 1
                self._consecutive_no_change = 0
                self._consecutive_inconclusive = 0
            elif outcome is RsiCycleOutcome.NO_CHANGE:
                self._consecutive_no_change += 1
                self._consecutive_rejections = 0
                self._consecutive_inconclusive = 0
            elif outcome is RsiCycleOutcome.INCONCLUSIVE:
                self._consecutive_inconclusive += 1
                self._consecutive_rejections = 0
                self._consecutive_no_change = 0
            else:
                self._consecutive_rejections = 0
                self._consecutive_no_change = 0
                self._consecutive_inconclusive = 0


def _json_copy_object(state: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    try:
        encoded = json.dumps(
            dict(state),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ControllerError(f"baseline state must be inert JSON data: {exc}") from exc
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):
        raise ControllerError("baseline state must be a JSON object")
    return {str(key): value for key, value in decoded.items()}


__all__ = [
    "CYCLE_RECORD_SCHEMA_VERSION",
    "DEFAULT_ERROR_TAXONOMY",
    "ROLLBACK_RECORD_SCHEMA_VERSION",
    "RUN_CONFIG_SCHEMA_VERSION",
    "RUN_SUMMARY_SCHEMA_VERSION",
    "TIER_A_ELIGIBLE_SURFACES",
    "ControllerError",
    "CycleRecord",
    "DiagnoserProtocol",
    "Diagnosis",
    "DiagnosisContext",
    "EvaluationTimeoutError",
    "FailureCluster",
    "InconclusiveEvaluationError",
    "MutationContext",
    "MutatorProtocol",
    "RSIBudgets",
    "RSIController",
    "RSIRunConfig",
    "RSIStoppingCriteria",
    "RollbackRecord",
    "RunSummary",
    "SandboxEvaluatorProtocol",
]
