"""Versioned executable lesson plugin format and result records (M5·4).

Every research family supplies an executable :class:`LessonPlugin` describing
a frozen real-reference/real-model example with pinned hashes, a learner
prediction prompt with typed capture, a named equation with axes/units,
intervention/no-op/matched-unrelated-control arms, restoration parity, a fresh
unseen-input transfer check and a redacted reproducible export. Families M6,
M7 and M8 register plugins at runtime through the public registry without
editing anything in this package.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Literal, Protocol, Self, runtime_checkable

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_core.store import canonical_json
from pip_eval.experiments.spec import ArmRole
from pip_workbenches.compare.alignment import (
    AlignedTrajectories,
    CompareSummary,
)
from pip_workbenches.compare.conclusions import ConclusionRecord
from pip_workbenches.compare.redaction import (
    COMPARE_REDACTION_POLICY,
    redact_payload,
)
from pip_workbenches.compare.retention import (
    HEX_SHA256_PATTERN,
    RetainedDataCatalog,
)
from pip_workbenches.compare.runner import CompareRunResult
from pip_workbenches.session.identity import ResearchModelIdentity

LESSON_PLUGIN_SCHEMA_VERSION: Final = "1.0"
_OPAQUE_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,99}$"


class LessonPluginError(ValueError):
    """Base error for lesson plugin specs and registration."""


class LessonSpecError(LessonPluginError):
    """A lesson plugin spec or learner capture is invalid."""


class LessonRegistrationError(LessonPluginError):
    """A lesson plugin could not be registered."""


class LessonNotRegisteredError(LookupError):
    """No lesson plugin is registered under the requested id."""


class LessonExecutionError(RuntimeError):
    """A registered lesson plugin failed during execution."""


class LessonFamily(StrEnum):
    """Research families that own executable lessons."""

    AGENT = "agent"
    MEMORY = "memory"
    REASONING = "reasoning"
    LLM_INTERNALS = "llm_internals"
    WEIGHTS = "weights"
    DECODER = "decoder"
    TRAINING = "training"


class FrozenLessonExample(StrictModel):
    """Frozen real-reference/real-model example input with pinned hashes."""

    example_id: str = Field(min_length=1, max_length=100)
    label: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=800)
    input_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    baseline_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    retained_input_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    model_identity: ResearchModelIdentity | None = None
    evidence_class: str = Field(min_length=1, max_length=80)

    @model_validator(mode="after")
    def _retained_ids_unique(self) -> Self:
        if len(set(self.retained_input_ids)) != len(self.retained_input_ids):
            raise ValueError("frozen lesson example retained_input_ids must be unique")
        return self


class LearnerCaptureField(StrictModel):
    """One typed field expected in a learner's captured prediction."""

    field_id: str = Field(min_length=1, max_length=64)
    kind: Literal["text", "number", "boolean", "choice"]
    description: str = Field(min_length=1, max_length=300)
    required: bool = True
    choices: tuple[str, ...] = Field(default_factory=tuple, max_length=32)

    @model_validator(mode="after")
    def _choices_match_kind(self) -> Self:
        if self.kind == "choice":
            if len(self.choices) < 2:
                raise ValueError("a choice capture field needs at least two choices")
            if len(set(self.choices)) != len(self.choices):
                raise ValueError("choice capture field options must be unique")
        elif self.choices:
            raise ValueError("only choice capture fields may declare choices")
        return self


class LearnerPredictionPrompt(StrictModel):
    """Prompt plus typed capture schema for the learner's predeclared prediction."""

    prompt: str = Field(min_length=1, max_length=2_000)
    capture_fields: tuple[LearnerCaptureField, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def _field_ids_unique(self) -> Self:
        ids = [field.field_id for field in self.capture_fields]
        if len(ids) != len(set(ids)):
            raise ValueError("learner capture field ids must be unique")
        return self

    def capture(
        self,
        prediction_text: str,
        fields: Mapping[str, JsonValue] | None = None,
    ) -> LearnerPredictionCapture:
        """Validate and capture a learner prediction against the typed fields."""

        if not prediction_text.strip():
            raise LessonSpecError("learner prediction text must not be empty")
        supplied = dict(fields or {})
        declared = {field.field_id: field for field in self.capture_fields}
        unknown = sorted(set(supplied) - set(declared))
        if unknown:
            raise LessonSpecError(f"unknown learner capture fields: {unknown!r}")
        for field in self.capture_fields:
            if field.field_id not in supplied:
                if field.required:
                    raise LessonSpecError(
                        f"missing required learner capture field {field.field_id!r}"
                    )
                continue
            value = supplied[field.field_id]
            if field.kind == "text":
                if not isinstance(value, str):
                    raise LessonSpecError(
                        f"learner capture field {field.field_id!r} must be text"
                    )
            elif field.kind == "number":
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise LessonSpecError(
                        f"learner capture field {field.field_id!r} must be a number"
                    )
                if not math.isfinite(float(value)):
                    raise LessonSpecError(
                        f"learner capture field {field.field_id!r} must be finite"
                    )
            elif field.kind == "boolean":
                if not isinstance(value, bool):
                    raise LessonSpecError(
                        f"learner capture field {field.field_id!r} must be boolean"
                    )
            elif field.kind == "choice" and (
                not isinstance(value, str) or value not in field.choices
            ):
                raise LessonSpecError(
                    f"learner capture field {field.field_id!r} must be one of "
                    f"{list(field.choices)!r}"
                )
        return LearnerPredictionCapture(
            prediction_text=prediction_text,
            fields=supplied,
        )


class LearnerPredictionCapture(StrictModel):
    """The learner's captured pre-run prediction."""

    prediction_text: str = Field(min_length=1, max_length=2_000)
    fields: dict[str, JsonValue] = Field(default_factory=dict)


class EquationAxis(StrictModel):
    """One explicitly named axis and unit of a lesson equation."""

    axis_id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=120)
    unit: str = Field(min_length=1, max_length=64)


class NamedEquation(StrictModel):
    """Named equation with an explicit expression, axes and units."""

    name: str = Field(min_length=1, max_length=120)
    expression: str = Field(min_length=1, max_length=500)
    axes: tuple[EquationAxis, ...] = Field(min_length=1, max_length=16)
    units: tuple[str, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def _axes_and_units_non_empty(self) -> Self:
        axis_ids = [axis.axis_id for axis in self.axes]
        if len(axis_ids) != len(set(axis_ids)):
            raise ValueError("equation axes must have unique axis ids")
        if any(not unit.strip() for unit in self.units):
            raise ValueError("equation units must not contain blank entries")
        return self


class LessonArmSpec(StrictModel):
    """One declared lesson arm descriptor."""

    arm_id: str = Field(pattern=_OPAQUE_ID)
    role: ArmRole
    label: str = Field(min_length=1, max_length=160)
    description: str = Field(min_length=1, max_length=500)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _parameters_bounded_json(self) -> Self:
        if len(self.parameters) > 32:
            raise ValueError("lesson arm parameters are limited to 32 keys")
        canonical_json(self.parameters)
        return self


class RestorationCheckSpec(StrictModel):
    """Declared reset/restoration parity check for the lesson."""

    check_id: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=500)
    method: str = Field(default="baseline_reset_parity", min_length=1, max_length=100)
    require_identical_hash: bool = True


class FreshInputTransferSpec(StrictModel):
    """Fresh unseen-input transfer check for the same intervention."""

    description: str = Field(min_length=1, max_length=500)
    fresh_example: FrozenLessonExample


class LessonPluginSpec(StrictModel):
    """Versioned declaration of one executable family lesson."""

    schema_version: Literal["1.0"] = LESSON_PLUGIN_SCHEMA_VERSION
    lesson_id: str = Field(pattern=_OPAQUE_ID)
    family: LessonFamily
    title: str = Field(min_length=1, max_length=200)
    version: str = Field(min_length=1, max_length=64)
    description: str = Field(default="", max_length=1_000)
    predeclared_prediction: str = Field(default="", max_length=2_000)
    frozen_example: FrozenLessonExample
    learner_prediction: LearnerPredictionPrompt
    named_equation: NamedEquation
    intervention_arm: LessonArmSpec
    noop_control_arm: LessonArmSpec
    matched_unrelated_control_arm: LessonArmSpec
    restoration_check: RestorationCheckSpec
    fresh_input_transfer: FreshInputTransferSpec
    evidence_class: str = Field(min_length=1, max_length=80)
    limits: tuple[str, ...] = Field(default_factory=tuple, max_length=32)

    @model_validator(mode="after")
    def _lesson_design_is_complete(self) -> Self:
        if self.schema_version != LESSON_PLUGIN_SCHEMA_VERSION:
            raise ValueError("unsupported lesson plugin schema_version")
        if self.intervention_arm.role is not ArmRole.VARIANT:
            raise ValueError("intervention_arm must have role variant")
        if self.noop_control_arm.role is not ArmRole.NO_OP_CONTROL:
            raise ValueError("noop_control_arm must have role no_op_control")
        if self.matched_unrelated_control_arm.role is not ArmRole.MATCHED_CONTROL:
            raise ValueError(
                "matched_unrelated_control_arm must have role matched_control"
            )
        arm_ids = [
            self.intervention_arm.arm_id,
            self.noop_control_arm.arm_id,
            self.matched_unrelated_control_arm.arm_id,
        ]
        if len(set(arm_ids)) != len(arm_ids):
            raise ValueError("lesson arms must have distinct arm ids")
        fresh = self.fresh_input_transfer.fresh_example
        if fresh.example_id == self.frozen_example.example_id:
            raise ValueError("fresh transfer example must use a fresh example_id")
        if fresh.input_sha256 == self.frozen_example.input_sha256:
            raise ValueError("fresh transfer example must pin a fresh unseen input hash")
        if len(set(self.limits)) != len(self.limits):
            raise ValueError("lesson limits must be unique")
        return self

    @property
    def spec_sha256(self) -> str:
        """Canonical SHA-256 of the versioned lesson declaration."""

        return hashlib.sha256(
            canonical_json(self.model_dump(mode="json"))
        ).hexdigest()

    def capture_prediction(
        self,
        prediction_text: str,
        fields: Mapping[str, JsonValue] | None = None,
    ) -> LearnerPredictionCapture:
        """Validate and capture a learner prediction for this lesson."""

        return self.learner_prediction.capture(prediction_text, fields)

    def redacted_export(self) -> dict[str, Any]:
        """Reproducible manifest stripped of secrets/PII with pinned hashes."""

        redacted, count = redact_payload(self.model_dump(mode="json"))
        payload = dict(redacted) if isinstance(redacted, Mapping) else {}
        payload["spec_sha256"] = self.spec_sha256
        payload["redaction"] = {
            "policy": COMPARE_REDACTION_POLICY,
            "redacted_field_count": count,
            "includes_raw_secrets": False,
            "includes_private_paths": False,
            "reproducible": True,
        }
        return payload


@dataclass(frozen=True)
class LessonRunContext:
    """Optional runtime inputs supplied to a lesson plugin."""

    learner_capture: LearnerPredictionCapture | None = None
    seeds: tuple[int, ...] | None = None
    bootstrap_resamples: int | None = None
    retained_data: RetainedDataCatalog | None = None


class FreshInputTransferResult(StrictModel):
    """Measured result of the fresh unseen-input transfer run."""

    fresh_example_id: str
    fresh_input_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    baseline_arm_id: str
    intervention_arm_id: str
    effect_replicated: bool
    baseline_value: float | None = None
    intervention_value: float | None = None
    transfer_verdict: str | None = None
    transfer_trial_ids: tuple[str, ...] = Field(default_factory=tuple)
    transfer_result_hash: str | None = Field(
        default=None, pattern=HEX_SHA256_PATTERN
    )
    transfer_manifest_hash: str | None = Field(
        default=None, pattern=HEX_SHA256_PATTERN
    )
    detail: str = Field(min_length=1, max_length=1_000)


class LessonExecution(StrictModel):
    """Complete immutable execution result of one lesson plugin run."""

    execution_version: Literal["1.0"] = "1.0"
    lesson_id: str
    family: LessonFamily
    plugin_version: str
    lesson_spec: LessonPluginSpec
    learner_capture: LearnerPredictionCapture | None = None
    compare_run: CompareRunResult | None = None
    summary: CompareSummary | None = None
    alignment: AlignedTrajectories | None = None
    restoration_passed: bool
    restoration_detail: str = Field(min_length=1, max_length=1_000)
    fresh_transfer: FreshInputTransferResult
    conclusion: ConclusionRecord
    null_result_observed: bool
    null_result_is_valid: bool = True
    evidence_class: str = Field(min_length=1, max_length=80)
    limits: tuple[str, ...] = Field(min_length=1, max_length=64)
    lesson_evidence: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _execution_matches_spec_and_evidence(self) -> Self:
        if self.lesson_id != self.lesson_spec.lesson_id:
            raise ValueError("execution lesson_id disagrees with its lesson_spec")
        if self.family is not self.lesson_spec.family:
            raise ValueError("execution family disagrees with its lesson_spec")
        if self.plugin_version != self.lesson_spec.version:
            raise ValueError("execution plugin_version disagrees with its lesson_spec")
        if self.compare_run is not None:
            self.compare_run.assert_intact()
            if (
                self.summary is not None
                and self.summary.experiment_id != self.compare_run.experiment_id
            ):
                raise ValueError("execution summary disagrees with its compare_run")
            if set(self.conclusion.trial_ids) != set(self.compare_run.trial_ids):
                raise ValueError("conclusion trial_ids must match the compare_run trials")
            if (
                self.conclusion.experiment_manifest_hash
                != self.compare_run.manifest_sha256
            ):
                raise ValueError(
                    "conclusion experiment_manifest_hash must match the compare_run manifest"
                )
            if (
                self.conclusion.experiment_result_hash
                not in (None, self.compare_run.result_hash)
            ):
                raise ValueError(
                    "conclusion experiment_result_hash must match the compare_run result"
                )
        return self


@runtime_checkable
class LessonPlugin(Protocol):
    """Public executable lesson plugin interface (used by M5·4, M6, M7, M8)."""

    @property
    def spec(self) -> LessonPluginSpec: ...

    def run(self, context: LessonRunContext | None = None) -> LessonExecution: ...


def capture_fields_mapping(
    fields: Sequence[tuple[str, JsonValue]],
) -> dict[str, JsonValue]:
    """Small helper to build a typed capture mapping with duplicate detection."""

    result: dict[str, JsonValue] = {}
    for key, value in fields:
        if key in result:
            raise LessonSpecError(f"duplicate learner capture field {key!r}")
        result[key] = value
    return result


__all__ = [
    "LESSON_PLUGIN_SCHEMA_VERSION",
    "EquationAxis",
    "FreshInputTransferResult",
    "FreshInputTransferSpec",
    "FrozenLessonExample",
    "LearnerCaptureField",
    "LearnerPredictionCapture",
    "LearnerPredictionPrompt",
    "LessonArmSpec",
    "LessonExecution",
    "LessonExecutionError",
    "LessonFamily",
    "LessonNotRegisteredError",
    "LessonPlugin",
    "LessonPluginError",
    "LessonPluginSpec",
    "LessonRegistrationError",
    "LessonRunContext",
    "LessonSpecError",
    "NamedEquation",
    "RestorationCheckSpec",
    "capture_fields_mapping",
]
