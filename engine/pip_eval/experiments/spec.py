"""The versioned, predeclared experiment specification (M0·4).

An experiment must be framed *before* it runs: hypothesis, primary metric,
minimum meaningful effect, guardrails, exclusions, finalist rule, arms, pins,
seeds, world snapshot policy, split/template selection, budgets, cache/memory
reset policy and a reproducible arm-order seed. The whole declaration is hashed
with SHA-256 over its canonical JSON form, so changing a hypothesis, metric,
exclusion or guardrail after execution is detectable.

The spec is inert data. It names adapters by registry id only; it never embeds
Python, hooks, shell commands or permission grants (see
:mod:`pip_eval.experiments.io` for the import firewall).

Progressive-disclosure level: runtime/evaluation foundation. No desktop input.
"""

from __future__ import annotations

import hashlib
import re
from enum import StrEnum
from typing import Any

from pydantic import Field, model_validator

from pip_core.schemas import PerceptionChannel, StrictModel
from pip_core.store import SENSITIVE_KEYS, canonical_json
from pip_eval.generator.specs import FamilyName
from pip_eval.splits import SplitName

EXPERIMENT_SPEC_VERSION = "1.0"
"""The only accepted experiment-spec version; bumping it needs a migration."""

DECLARATION_HASH_PATTERN = r"^[0-9a-f]{64}$"
"""Lowercase SHA-256 digest of the canonical predeclared declaration."""

DEFAULT_BOOTSTRAP_RESAMPLES = 1_000
"""Default predeclared paired-cluster bootstrap resample count."""

_OPAQUE_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,63}$"
_ADAPTER_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,79}$"

SUPPORTED_PRIMARY_METRICS = frozenset(
    {"verified_completion_rate", "false_completion_rate", "mean_steps"}
)
"""Primary metrics the paired statistics layer can derive from attempts."""

HIGHER_IS_BETTER_METRICS = frozenset({"verified_completion_rate"})
"""Metrics where a positive variant-minus-baseline delta is an improvement."""


class ExperimentSpecError(ValueError):
    """Raised when a declaration is internally inconsistent."""


class DeclarationTamperedError(RuntimeError):
    """Raised when a spec no longer matches its predeclared declaration hash."""


class ArmRole(StrEnum):
    """Why one experimental arm exists."""

    BASELINE = "baseline"
    VARIANT = "variant"
    MATCHED_CONTROL = "matched_control"
    NO_OP_CONTROL = "no_op_control"


class MetricDirection(StrEnum):
    """Whether a larger or smaller primary metric is better."""

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


class ClusterKind(StrEnum):
    """Independent unit of analysis; dependent steps are never pooled."""

    TASK = "task"
    SEED = "seed"
    FAMILY = "family"


class ResetMode(StrEnum):
    """Declared between-arm reset policy for a cache or memory."""

    RESET_BETWEEN_ARMS = "reset_between_arms"
    CARRYOVER_DECLARED = "carryover_declared"


class GuardrailMetric(StrEnum):
    """Regression guardrails the statistics layer can derive per arm."""

    FALSE_COMPLETION_RATE = "false_completion_rate"
    TIMEOUT_RATE = "timeout_rate"
    PARSE_ERROR_RATE = "parse_error_rate"
    CANCELED_RATE = "canceled_rate"
    INCONCLUSIVE_RATE = "inconclusive_rate"
    MISSING_ARTIFACT_RATE = "missing_artifact_rate"
    MEAN_STEPS = "mean_steps"


class ExclusionKind(StrEnum):
    """What a predeclared exclusion removes from the trial set."""

    TEMPLATE = "template"
    FAMILY = "family"
    SEED = "seed"
    TASK_TOKEN = "task_token"


class PrimaryMetric(StrictModel):
    """The one primary metric plus its plain-language definition."""

    metric_id: str = Field(pattern=_OPAQUE_ID)
    direction: MetricDirection
    definition: str = Field(min_length=1, max_length=600)

    @model_validator(mode="after")
    def _metric_is_supported(self) -> PrimaryMetric:
        if self.metric_id not in SUPPORTED_PRIMARY_METRICS:
            raise ValueError(
                f"unsupported primary metric {self.metric_id!r}; "
                f"supported: {sorted(SUPPORTED_PRIMARY_METRICS)!r}"
            )
        expected = (
            MetricDirection.HIGHER_IS_BETTER
            if self.metric_id in HIGHER_IS_BETTER_METRICS
            else MetricDirection.LOWER_IS_BETTER
        )
        if self.direction is not expected:
            raise ValueError(
                f"metric {self.metric_id!r} is {expected.value}, not "
                f"{self.direction.value}"
            )
        return self


class Guardrail(StrictModel):
    """A declared maximum allowed regression for a secondary metric."""

    guardrail_id: str = Field(pattern=_OPAQUE_ID)
    metric: GuardrailMetric
    max_increase: float = Field(ge=0.0, le=1_000.0)
    rationale: str = Field(min_length=1, max_length=400)


class ExclusionRule(StrictModel):
    """A predeclared, justified exclusion applied before any arm executes."""

    exclusion_id: str = Field(pattern=_OPAQUE_ID)
    kind: ExclusionKind
    target: str = Field(min_length=1, max_length=64)
    rationale: str = Field(min_length=1, max_length=400)

    @model_validator(mode="after")
    def _target_matches_kind(self) -> ExclusionRule:
        if self.kind is ExclusionKind.SEED and not self.target.isdigit():
            raise ValueError("a seed exclusion target must be a non-negative integer")
        if self.kind is ExclusionKind.TASK_TOKEN and not re.fullmatch(
            r"task-[0-9a-f]{16}", self.target
        ):
            raise ValueError("a task_token exclusion target must be an opaque token")
        if self.kind is ExclusionKind.FAMILY and self.target not in {
            family.value for family in FamilyName
        }:
            raise ValueError("a family exclusion target must be a known family")
        return self


class ExperimentArm(StrictModel):
    """One arm: an adapter registry id plus inert predeclared parameters."""

    arm_id: str = Field(pattern=_OPAQUE_ID)
    role: ArmRole
    adapter_id: str = Field(pattern=_ADAPTER_ID)
    parameters: dict[str, Any] = Field(default_factory=dict)
    paired_with_arm_id: str | None = Field(default=None, pattern=_OPAQUE_ID)
    description: str = Field(min_length=1, max_length=400)

    @model_validator(mode="after")
    def _parameters_are_bounded_json(self) -> ExperimentArm:
        if len(self.parameters) > 32:
            raise ValueError("arm parameters are limited to 32 keys")
        try:
            canonical_json(self.parameters)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"arm parameters must be inert JSON data: {exc}") from exc
        sensitive = sorted(key for key in self.parameters if key in SENSITIVE_KEYS)
        if sensitive:
            raise ValueError(
                f"arm parameters may not carry sensitive keys: {sensitive!r}"
            )
        return self


class ExperimentPins(StrictModel):
    """Every revision and determinism limit the comparison depends on."""

    code_rev: str = Field(min_length=1, max_length=80)
    config_hash: str = Field(pattern=DECLARATION_HASH_PATTERN)
    input_hash: str = Field(pattern=DECLARATION_HASH_PATTERN)
    model_rev: str = Field(min_length=1, max_length=120)
    backend_rev: str = Field(min_length=1, max_length=120)
    tokenizer_rev: str = Field(min_length=1, max_length=120)
    processor_rev: str = Field(min_length=1, max_length=120)
    evaluator_rev: str = Field(min_length=1, max_length=80)
    determinism_limits: list[str] = Field(min_length=1, max_length=16)


class ExperimentBudgets(StrictModel):
    """Hard per-attempt budgets; exhausting one is a preserved ``timeout``."""

    max_steps: int = Field(ge=1, le=10_000)
    timeout_ms: int = Field(ge=1, le=86_400_000)
    token_budget: int = Field(ge=1, le=1_000_000_000)


class WorldSnapshotPolicy(StrictModel):
    """Pairing requires identical initial state and a fresh restore per arm."""

    snapshot_before_arms: bool = True
    restore_fresh_state_per_arm: bool = True
    world_reset_between_trials: bool = True
    carryover_allowed: bool = False

    @model_validator(mode="after")
    def _pairing_is_mandatory(self) -> WorldSnapshotPolicy:
        if not self.snapshot_before_arms:
            raise ValueError("a paired experiment must snapshot before arms run")
        if not self.restore_fresh_state_per_arm:
            raise ValueError("a paired experiment must restore fresh state per arm")
        if not self.world_reset_between_trials:
            raise ValueError("a paired experiment must reset the world between trials")
        if self.carryover_allowed:
            raise ValueError("world carryover would break the paired comparison")
        return self


class ResetPolicy(StrictModel):
    """Declared cache or memory reset behaviour with an explicit detail line."""

    mode: ResetMode
    detail: str = Field(min_length=1, max_length=400)


class FinalistRule(StrictModel):
    """Predeclared promotion rule: best guardrail-clean variant above the MME."""

    candidate_arm_ids: list[str] = Field(min_length=1, max_length=8)
    fallback_arm_id: str = Field(pattern=_OPAQUE_ID)
    require_guardrail_pass: bool = True

    @model_validator(mode="after")
    def _candidates_are_unique(self) -> FinalistRule:
        if len(set(self.candidate_arm_ids)) != len(self.candidate_arm_ids):
            raise ValueError("finalist candidates must be unique")
        if self.fallback_arm_id in self.candidate_arm_ids:
            raise ValueError("the fallback arm cannot also be a finalist candidate")
        if not self.require_guardrail_pass:
            raise ValueError("a finalist must pass every declared guardrail")
        return self


class ExperimentSpec(StrictModel):
    """The complete predeclared experiment, bound by ``declaration_hash``."""

    spec_version: str = EXPERIMENT_SPEC_VERSION
    experiment_id: str = Field(pattern=_OPAQUE_ID)
    title: str = Field(min_length=1, max_length=200)
    hypothesis: str = Field(min_length=1, max_length=2000)
    primary_metric: PrimaryMetric
    minimum_meaningful_effect: float = Field(gt=0.0, le=1_000.0)
    guardrails: list[Guardrail] = Field(default_factory=list, max_length=16)
    exclusions: list[ExclusionRule] = Field(default_factory=list, max_length=32)
    finalist_rule: FinalistRule
    arms: list[ExperimentArm] = Field(min_length=2, max_length=8)
    pins: ExperimentPins
    seeds: list[int] = Field(min_length=1, max_length=64)
    cluster_kind: ClusterKind = ClusterKind.TASK
    world_snapshot_policy: WorldSnapshotPolicy = Field(
        default_factory=WorldSnapshotPolicy
    )
    split_id: SplitName
    family_ids: list[FamilyName] = Field(min_length=1, max_length=16)
    template_ids: list[str] = Field(min_length=1, max_length=128)
    budgets: ExperimentBudgets
    cache_reset_policy: ResetPolicy
    memory_reset_policy: ResetPolicy
    order_seed: int = Field(ge=0, le=2**32 - 1)
    bootstrap_resamples: int = Field(
        default=DEFAULT_BOOTSTRAP_RESAMPLES, ge=1, le=100_000
    )
    perception_channels: list[PerceptionChannel] = Field(min_length=1, max_length=4)
    declaration_hash: str = Field(pattern=DECLARATION_HASH_PATTERN)

    # ------------------------------------------------------------------ shape

    @model_validator(mode="after")
    def _declaration_is_coherent(self) -> ExperimentSpec:
        if self.spec_version != EXPERIMENT_SPEC_VERSION:
            raise ValueError(
                f"unsupported spec_version {self.spec_version!r}; "
                f"expected {EXPERIMENT_SPEC_VERSION!r}"
            )
        arm_ids = [arm.arm_id for arm in self.arms]
        if len(arm_ids) != len(set(arm_ids)):
            raise ValueError("duplicate arm_id in ExperimentSpec.arms")
        baselines = [arm for arm in self.arms if arm.role is ArmRole.BASELINE]
        if len(baselines) != 1:
            raise ValueError("an experiment declares exactly one baseline arm")
        if baselines[0].paired_with_arm_id is not None:
            raise ValueError("the baseline arm cannot be paired with itself")
        for arm in self.arms:
            if arm.paired_with_arm_id is not None and (
                arm.paired_with_arm_id not in arm_ids
            ):
                raise ValueError(
                    f"arm {arm.arm_id!r} pairs with unknown arm "
                    f"{arm.paired_with_arm_id!r}"
                )
        variants = {
            arm.arm_id for arm in self.arms if arm.role is ArmRole.VARIANT
        }
        if not variants:
            raise ValueError("an experiment declares at least one variant arm")
        if not set(self.finalist_rule.candidate_arm_ids) <= variants:
            raise ValueError("finalist candidates must be variant arms")
        if self.finalist_rule.fallback_arm_id != baselines[0].arm_id:
            raise ValueError("the fallback arm must be the baseline arm")

        if len(set(self.template_ids)) != len(self.template_ids):
            raise ValueError("template_ids must be unique")
        if len(set(self.family_ids)) != len(self.family_ids):
            raise ValueError("family_ids must be unique")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        guardrail_ids = [guardrail.guardrail_id for guardrail in self.guardrails]
        if len(guardrail_ids) != len(set(guardrail_ids)):
            raise ValueError("duplicate guardrail_id")
        exclusion_ids = [rule.exclusion_id for rule in self.exclusions]
        if len(exclusion_ids) != len(set(exclusion_ids)):
            raise ValueError("duplicate exclusion_id")
        channels = self.perception_channels
        if len(set(channels)) != len(channels):
            raise ValueError("perception_channels must be unique")
        if PerceptionChannel.PIXELS not in channels:
            raise ValueError("pixels are the mandatory baseline channel")
        if PerceptionChannel.DOM in channels:
            raise ValueError("the DOM channel is not modelled by synthetic worlds")
        if self.split_id is SplitName.FROZEN_RELEASE:
            raise ValueError(
                "frozen_release is evaluator-held and may not be predeclared as an "
                "experiment split"
            )
        if not self._declaration_hash_matches():
            raise ValueError(
                "declaration_hash does not match the predeclared declaration; "
                "declare the experiment or fix the tampered field"
            )
        return self

    # -------------------------------------------------------------- hashing

    def declaration_payload(self) -> dict[str, Any]:
        """The canonical predeclared payload that is hashed."""

        payload = self.model_dump(mode="json", exclude={"declaration_hash"})
        return dict(payload)

    def _declaration_hash_matches(self) -> bool:
        return compute_declaration_hash(self.declaration_payload()) == self.declaration_hash

    def verify_declaration_hash(self) -> bool:
        """Recompute the hash; ``False`` proves post-hoc tampering."""

        return self._declaration_hash_matches()

    def assert_declaration_intact(self) -> None:
        """Fail closed when the declaration no longer matches its hash."""

        if not self.verify_declaration_hash():
            raise DeclarationTamperedError(
                f"experiment {self.experiment_id!r} no longer matches its "
                f"predeclared declaration hash {self.declaration_hash}"
            )

    @classmethod
    def declare(cls, **fields: Any) -> ExperimentSpec:
        """Build a spec and compute its declaration hash over the validated form."""

        payload = dict(fields)
        payload.pop("declaration_hash", None)
        draft = cls.model_construct(**payload)
        digest = compute_declaration_hash(draft.declaration_payload())
        return cls(declaration_hash=digest, **payload)

    def baseline_arm(self) -> ExperimentArm:
        """The single baseline arm."""

        for arm in self.arms:
            if arm.role is ArmRole.BASELINE:
                return arm
        raise ExperimentSpecError("experiment has no baseline arm")

    def comparison_arms(self) -> list[ExperimentArm]:
        """Every non-baseline arm, in declaration order."""

        return [arm for arm in self.arms if arm.role is not ArmRole.BASELINE]

    def arm(self, arm_id: str) -> ExperimentArm:
        """Arm by id; unknown ids raise ``KeyError``."""

        for arm in self.arms:
            if arm.arm_id == arm_id:
                return arm
        raise KeyError(f"unknown arm {arm_id!r}")

    def reset_mode_for(self, kind: str) -> ResetMode:
        """Reset mode for ``"cache"`` or ``"memory"``."""

        if kind == "cache":
            return self.cache_reset_policy.mode
        if kind == "memory":
            return self.memory_reset_policy.mode
        raise KeyError(f"unknown reset policy {kind!r}")


def compute_declaration_hash(payload: dict[str, Any]) -> str:
    """SHA-256 over canonical JSON of the predeclared declaration payload."""

    return hashlib.sha256(canonical_json(payload)).hexdigest()


__all__ = [
    "DECLARATION_HASH_PATTERN",
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "EXPERIMENT_SPEC_VERSION",
    "HIGHER_IS_BETTER_METRICS",
    "SUPPORTED_PRIMARY_METRICS",
    "ArmRole",
    "ClusterKind",
    "DeclarationTamperedError",
    "ExclusionKind",
    "ExclusionRule",
    "ExperimentArm",
    "ExperimentBudgets",
    "ExperimentPins",
    "ExperimentSpec",
    "ExperimentSpecError",
    "FinalistRule",
    "Guardrail",
    "GuardrailMetric",
    "MetricDirection",
    "PrimaryMetric",
    "ResetMode",
    "ResetPolicy",
    "WorldSnapshotPolicy",
    "compute_declaration_hash",
]
