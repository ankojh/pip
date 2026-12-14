"""Declaration-only Compare specification (M5·4).

A no-code compare selection names frozen inputs/world snapshots, a predeclared
hypothesis, primary metric, minimum meaningful effect, and baseline/variant/
control arms before any run. It wraps an intact M0·4 :class:`ExperimentSpec`
instead of duplicating trial or statistics logic, and records the original
baseline/input hashes, requested vs effective settings, determinism limits and
the M5·3 :class:`CrossModelDisclosure` whenever models are compared.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any, Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_core.store import canonical_json
from pip_eval.experiments.adapters import BUILTIN_ADAPTER_IDS
from pip_eval.experiments.spec import ArmRole, ExperimentSpec, PrimaryMetric
from pip_workbenches.compare.retention import (
    HEX_SHA256_PATTERN,
    FrozenInput,
    FrozenInputKind,
)
from pip_workbenches.session.identity import CrossModelDisclosure

COMPARE_SPEC_VERSION: Final = "1.0"
COMPARE_HASH_PATTERN: Final = HEX_SHA256_PATTERN
COMPARE_LESSON_ADAPTER_IDS: Final = frozenset(
    {
        "compare.reference-context-ablation",
        "memory.cold-planning",
        "memory.procedure-reuse",
        "memory.blind-reuse",
    }
)
"""Shipped built-in lesson adapter ids accepted alongside M0·4 safe builtins."""
SAFE_COMPARE_ADAPTER_IDS: Final = BUILTIN_ADAPTER_IDS | COMPARE_LESSON_ADAPTER_IDS
_OPAQUE_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,63}$"


class CompareSpecError(ValueError):
    """A Compare selection is structurally invalid or internally inconsistent."""


class CompareIntegrityError(RuntimeError):
    """A Compare spec/result no longer matches its canonical hash."""


class SettingChange(StrictModel):
    """One requested setting paired with its effective value."""

    key: str = Field(min_length=1, max_length=128)
    requested: JsonValue
    effective: JsonValue
    changed: bool


def _validate_settings(mapping: dict[str, JsonValue], *, field_name: str) -> None:
    if len(mapping) > 64:
        raise ValueError(f"{field_name} is limited to 64 keys")
    for key in mapping:
        if not key or len(key) > 128:
            raise ValueError(f"{field_name} keys must be 1..128 characters")
    try:
        canonical_json(mapping)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be inert JSON data: {exc}") from exc


class CompareSpec(StrictModel):
    """The complete, predeclared no-code comparison bound by ``compare_hash``."""

    compare_version: Literal["1.0"] = COMPARE_SPEC_VERSION
    compare_id: str = Field(pattern=_OPAQUE_ID)
    experiment_spec: ExperimentSpec
    frozen_inputs: tuple[FrozenInput, ...] = Field(min_length=2, max_length=128)
    baseline_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    requested_settings: dict[str, JsonValue]
    effective_settings: dict[str, JsonValue]
    determinism_limits: tuple[str, ...] = Field(min_length=1, max_length=16)
    stochastic: bool = False
    cross_model: bool = False
    cross_model_disclosure: CrossModelDisclosure | None = None
    compare_hash: str = Field(pattern=COMPARE_HASH_PATTERN)

    # ---------------------------------------------------------------- properties

    @property
    def experiment_id(self) -> str:
        """Underlying M0·4 experiment id."""

        return self.experiment_spec.experiment_id

    @property
    def title(self) -> str:
        """Human-readable comparison title from the predeclared experiment."""

        return self.experiment_spec.title

    @property
    def hypothesis(self) -> str:
        """Predeclared hypothesis from the underlying experiment spec."""

        return self.experiment_spec.hypothesis

    @property
    def primary_metric(self) -> PrimaryMetric:
        """Predeclared primary metric."""

        return self.experiment_spec.primary_metric

    @property
    def minimum_meaningful_effect(self) -> float:
        """Predeclared minimum meaningful effect."""

        return self.experiment_spec.minimum_meaningful_effect

    @property
    def arms(self) -> list[Any]:
        """All declared arms in declaration order."""

        return list(self.experiment_spec.arms)

    @property
    def baseline_arm_id(self) -> str:
        """The single baseline arm id."""

        return self.experiment_spec.baseline_arm().arm_id

    def control_arm_ids(self) -> tuple[str, ...]:
        """Matched-unrelated and no-op control arm ids."""

        return tuple(
            arm.arm_id
            for arm in self.experiment_spec.arms
            if arm.role in {ArmRole.NO_OP_CONTROL, ArmRole.MATCHED_CONTROL}
        )

    def setting_changes(self) -> tuple[SettingChange, ...]:
        """Requested vs effective settings diff, sorted by key."""

        changes: list[SettingChange] = []
        for key in sorted(self.requested_settings):
            requested = self.requested_settings[key]
            effective = self.effective_settings[key]
            changes.append(
                SettingChange(
                    key=key,
                    requested=requested,
                    effective=effective,
                    changed=requested != effective,
                )
            )
        return tuple(changes)

    def comparison_limits(self) -> tuple[str, ...]:
        """Every determinism, stochasticity and cross-model interpretation limit."""

        limits: list[str] = []
        for limit in self.determinism_limits:
            if limit not in limits:
                limits.append(limit)
        if self.stochastic:
            stochastic_note = (
                "stochastic behavior is bounded by the declared seeds and sampling "
                "settings; a single seed is not proof of stable behavior"
            )
            if stochastic_note not in limits:
                limits.append(stochastic_note)
        if self.cross_model_disclosure is not None:
            disclosure = self.cross_model_disclosure
            already_named = any(
                disclosure.research_model in limit and disclosure.everyday_model in limit
                for limit in limits
            )
            if not already_named:
                limits.append(
                    f"cross-model comparison names both models: "
                    f"{disclosure.research_model} and {disclosure.everyday_model}; "
                    f"cross_model_claim_allowed=false; reveals_hidden_internals=false. "
                    f"{disclosure.statement}"
                )
        return tuple(limits)

    # ---------------------------------------------------------------- validation

    @model_validator(mode="after")
    def _selection_is_coherent_and_controlled(self) -> Self:
        if self.compare_version != COMPARE_SPEC_VERSION:
            raise ValueError("unsupported compare_version")
        if not self.experiment_spec.verify_declaration_hash():
            raise ValueError(
                "underlying ExperimentSpec does not verify its declaration hash"
            )
        control_arms = self.control_arm_ids()
        if not control_arms:
            raise ValueError(
                "a controlled Compare requires at least one no-op or matched "
                "unrelated control arm"
            )
        if not self.experiment_spec.comparison_arms():
            raise ValueError("a Compare requires at least one variant arm")
        input_ids = [item.input_id for item in self.frozen_inputs]
        if len(input_ids) != len(set(input_ids)):
            raise ValueError("frozen_inputs must have unique input ids")
        baseline_inputs = [
            item
            for item in self.frozen_inputs
            if item.kind is FrozenInputKind.BASELINE_HASH
        ]
        if len(baseline_inputs) != 1:
            raise ValueError(
                "frozen_inputs must declare exactly one baseline_hash input"
            )
        if baseline_inputs[0].sha256 != self.baseline_hash:
            raise ValueError(
                "baseline_hash must match the pinned baseline_hash frozen input"
            )
        if not any(
            item.kind is not FrozenInputKind.BASELINE_HASH
            for item in self.frozen_inputs
        ):
            raise ValueError(
                "frozen_inputs must select at least one snapshot/frame/context input"
            )
        _validate_settings(self.requested_settings, field_name="requested_settings")
        _validate_settings(self.effective_settings, field_name="effective_settings")
        if not self.requested_settings:
            raise ValueError("requested_settings must record at least one setting")
        if not self.effective_settings:
            raise ValueError("effective_settings must record at least one setting")
        missing_effective = sorted(
            set(self.requested_settings) - set(self.effective_settings)
        )
        if missing_effective:
            raise ValueError(
                f"effective_settings is missing requested keys: {missing_effective!r}"
            )
        if len(set(self.determinism_limits)) != len(self.determinism_limits):
            raise ValueError("determinism_limits must be unique")
        if any(not limit.strip() for limit in self.determinism_limits):
            raise ValueError("determinism_limits must not contain blank entries")
        if self.stochastic:
            joined = " ".join(self.determinism_limits).lower()
            if not any(
                token in joined
                for token in ("stochastic", "seed", "sampling", "nondetermin")
            ):
                raise ValueError(
                    "a stochastic comparison must name its seed/sampling "
                    "nondeterminism limit in determinism_limits"
                )
        if self.cross_model:
            if self.cross_model_disclosure is None:
                raise ValueError(
                    "a cross-model comparison requires a CrossModelDisclosure "
                    "naming both models and its limits"
                )
            if not any(
                "cross" in limit.lower() or "does not reveal" in limit.lower()
                for limit in self.comparison_limits()
            ):
                raise ValueError(
                    "a cross-model comparison must name a cross-model interpretation limit"
                )
        elif self.cross_model_disclosure is not None:
            raise ValueError(
                "cross_model_disclosure may only be set when cross_model is true"
            )
        if not self.verify_compare_hash():
            raise ValueError(
                "compare_hash does not match the predeclared Compare selection"
            )
        return self

    # ---------------------------------------------------------------- hashing

    def compare_payload(self) -> dict[str, Any]:
        """Canonical predeclared payload that ``compare_hash`` covers."""

        return dict(self.model_dump(mode="json", exclude={"compare_hash"}))

    def verify_compare_hash(self) -> bool:
        """Recompute the compare hash; ``False`` proves post-hoc tampering."""

        return compute_compare_hash(self.compare_payload()) == self.compare_hash

    def assert_intact(self) -> None:
        """Fail closed when a Compare selection no longer matches its hash."""

        self.experiment_spec.assert_declaration_intact()
        if not self.verify_compare_hash():
            raise CompareIntegrityError(
                f"compare {self.compare_id!r} no longer matches its compare_hash"
            )

    @classmethod
    def declare(
        cls,
        *,
        compare_id: str,
        experiment_spec: ExperimentSpec,
        frozen_inputs: Sequence[FrozenInput],
        baseline_hash: str,
        requested_settings: dict[str, JsonValue],
        effective_settings: dict[str, JsonValue],
        determinism_limits: Sequence[str],
        stochastic: bool = False,
        cross_model: bool = False,
        cross_model_disclosure: CrossModelDisclosure | None = None,
    ) -> CompareSpec:
        """Build a predeclared Compare selection and bind its canonical hash."""

        normalized_inputs = tuple(frozen_inputs)
        normalized_limits = tuple(determinism_limits)
        draft = cls.model_construct(
            compare_version=COMPARE_SPEC_VERSION,
            compare_id=compare_id,
            experiment_spec=experiment_spec,
            frozen_inputs=normalized_inputs,
            baseline_hash=baseline_hash,
            requested_settings=dict(requested_settings),
            effective_settings=dict(effective_settings),
            determinism_limits=normalized_limits,
            stochastic=stochastic,
            cross_model=cross_model,
            cross_model_disclosure=cross_model_disclosure,
            compare_hash="0" * 64,
        )
        digest = compute_compare_hash(draft.compare_payload())
        return cls(
            compare_version=COMPARE_SPEC_VERSION,
            compare_id=compare_id,
            experiment_spec=experiment_spec,
            frozen_inputs=normalized_inputs,
            baseline_hash=baseline_hash,
            requested_settings=dict(requested_settings),
            effective_settings=dict(effective_settings),
            determinism_limits=normalized_limits,
            stochastic=stochastic,
            cross_model=cross_model,
            cross_model_disclosure=cross_model_disclosure,
            compare_hash=digest,
        )


def compute_compare_hash(payload: dict[str, Any]) -> str:
    """SHA-256 over canonical JSON of the predeclared compare payload."""

    return hashlib.sha256(canonical_json(payload)).hexdigest()


__all__ = [
    "COMPARE_HASH_PATTERN",
    "COMPARE_LESSON_ADAPTER_IDS",
    "COMPARE_SPEC_VERSION",
    "SAFE_COMPARE_ADAPTER_IDS",
    "CompareIntegrityError",
    "CompareSpec",
    "CompareSpecError",
    "SettingChange",
    "compute_compare_hash",
]
