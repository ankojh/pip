"""Context-block ablation lesson: executable lesson data for M5·4 (M5·1).

Every L4 research family ships one small runnable lesson on a frozen input. This
lesson is the Agent Workbench's: drop one compressible context block, keep a
matched no-op arm and a same-size matched control arm on **identical frozen
inputs**, restore the baseline, repeat the intervention on a fresh input, and
export the exact inclusion diffs plus a redacted conclusion.

The lesson is inert, deterministic data for M5·4's comparison/lesson surface. It
does not assert a real-model capability: the predictor here is an explicit,
invented inclusion-sensitive stand-in (:func:`default_ablation_predictor`), and
the conclusion says so.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

from pip_core.operator.context import AssembledContext, ContextBlock, ContextZone
from pip_core.schemas import ActionType, EventType, JsonValue, Point
from pip_core.store import EvidenceStore, RecordingDepth, RunRecord
from pip_eval.experiments.spec import ArmRole
from pip_workbenches.agent.context_patching import (
    ContextBlockInspector,
    ContextPatchError,
    InclusionDiff,
    is_locked_block,
)

LESSON_SCHEMA_VERSION: Final = "m5.1.context-ablation-lesson.v1"

DEFAULT_CONTROL_SIZE_TOLERANCE_FRACTION: Final = 0.5
"""Matched control token size may differ by at most this fraction of the target."""

SUBMIT_MARKER: Final = "SUBMIT"
"""Invented marker the deterministic stand-in predictor keys on."""


class LessonError(ValueError):
    """A structurally invalid lesson."""


class LessonDesignError(LessonError):
    """The predeclared lesson cannot be executed as designed."""


@dataclass(frozen=True)
class AblationAxis:
    """One named axis of the ablation design."""

    axis_id: str
    label: str
    values: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.axis_id or not self.label or len(self.values) < 2:
            raise LessonDesignError("an ablation axis needs an id, label and two values")


@dataclass(frozen=True)
class LessonPrediction:
    """One predictor output recorded per arm."""

    prediction_id: str
    action_type: ActionType
    focus_label: str
    inclusion_hash: str
    point: Point | None = None
    rationale: str = ""

    @property
    def action(self) -> str:
        """The raw action value used in comparison tables."""

        return self.action_type.value

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe prediction without any raw context text."""

        return {
            "prediction_id": self.prediction_id,
            "action_type": self.action_type.value,
            "focus_label": self.focus_label,
            "inclusion_hash": self.inclusion_hash,
            "point": None if self.point is None else [self.point.x, self.point.y],
            "rationale": self.rationale,
        }


class AblationPredictor(Protocol):
    """Deterministic predictor over one frozen case and its included block ids."""

    def __call__(
        self, case: LessonCase, included_block_ids: tuple[str, ...]
    ) -> LessonPrediction: ...


@dataclass(frozen=True)
class LessonCase:
    """One frozen context case, identified by an invented, local id."""

    case_id: str
    label: str
    context: AssembledContext

    def __post_init__(self) -> None:
        if not self.case_id or not self.label:
            raise LessonDesignError("a lesson case needs an id and label")
        ids = [block.block_id for block in self.context.blocks]
        if len(ids) != len(set(ids)):
            raise LessonDesignError("context block ids must be unique")

    @property
    def sha256(self) -> str:
        """Digest of this frozen case's block layout and inclusion decisions."""

        return _payload_hash(
            {
                "case_id": self.case_id,
                "blocks": [
                    {
                        "block_id": block.block_id,
                        "source_type": block.source_type.value,
                        "order": block.order,
                        "included": block.included,
                        "token_count": block.token_count,
                    }
                    for block in sorted(self.context.blocks, key=lambda item: item.block_id)
                ],
            }
        )

    def block(self, block_id: str) -> ContextBlock:
        """One block by id."""

        for block in self.context.blocks:
            if block.block_id == block_id:
                return block
        raise LessonDesignError(f"case {self.case_id!r} has no block {block_id!r}")

    def compressible_block_ids(self) -> tuple[str, ...]:
        """Every compressible observation-zone block id in render order."""

        return tuple(
            block.block_id
            for block in sorted(
                self.context.observation_blocks, key=lambda item: item.order
            )
        )

    def observation_zone_tokens(self) -> int:
        """Included observation-zone tokens."""

        return sum(
            block.token_count
            for block in self.context.observation_blocks
            if block.included
        )


def default_ablation_predictor(
    case: LessonCase, included_block_ids: tuple[str, ...]
) -> LessonPrediction:
    """A deterministic, invented inclusion-sensitive stand-in predictor.

    It deliberately keys on an invented marker in the visible observation text so
    that dropping the marked block visibly changes the proposal. This is lesson
    scaffolding, not a model capability claim.
    """

    included = set(included_block_ids)
    visible = [
        block
        for block in case.context.observation_blocks
        if block.block_id in included and block.included
    ]
    submit = next(
        (block for block in visible if SUBMIT_MARKER in block.text.upper()),
        None,
    )
    inclusion_hash = _payload_hash(
        {"case_id": case.case_id, "included": sorted(included)}
    )
    if submit is not None:
        return LessonPrediction(
            prediction_id=f"pred-{inclusion_hash[:12]}",
            action_type=ActionType.CLICK,
            focus_label="invented submit control",
            inclusion_hash=inclusion_hash,
            point=Point(x=120.0, y=80.0),
            rationale=(
                "the invented submit marker is visible in the compressible "
                "observation zone"
            ),
        )
    return LessonPrediction(
        prediction_id=f"pred-{inclusion_hash[:12]}",
        action_type=ActionType.WAIT,
        focus_label="no actionable control visible",
        inclusion_hash=inclusion_hash,
        rationale="no compressible observation block carries the invented marker",
    )


def _payload_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class LessonDeclaration:
    """The predeclared lesson, bound by a declaration hash before execution."""

    lesson_id: str
    title: str
    prediction: str
    hypothesis: str
    primary_metric: str
    minimum_meaningful_effect: float
    axes: tuple[AblationAxis, ...]
    intervention_block_id: str
    control_block_id: str
    transfer_case_id: str
    control_size_tolerance_fraction: float
    declaration_hash: str
    schema_version: str = LESSON_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.lesson_id or not self.title or not self.prediction:
            raise LessonDesignError("a lesson declaration needs id, title and prediction")
        if self.minimum_meaningful_effect <= 0.0:
            raise LessonDesignError("minimum_meaningful_effect must be positive")
        if not axes_are_complete(self.axes):
            raise LessonDesignError("a declaration needs at least two named axes")
        if not 0.0 < self.control_size_tolerance_fraction <= 1.0:
            raise LessonDesignError("control size tolerance must be within (0, 1]")
        if not self.verify():
            raise LessonDesignError(
                "lesson declaration does not match its predeclared hash"
            )

    def payload(self) -> dict[str, Any]:
        """The canonical predeclared payload that is hashed."""

        return {
            "schema_version": self.schema_version,
            "lesson_id": self.lesson_id,
            "title": self.title,
            "prediction": self.prediction,
            "hypothesis": self.hypothesis,
            "primary_metric": self.primary_metric,
            "minimum_meaningful_effect": self.minimum_meaningful_effect,
            "axes": [
                {"axis_id": axis.axis_id, "label": axis.label, "values": list(axis.values)}
                for axis in self.axes
            ],
            "intervention_block_id": self.intervention_block_id,
            "control_block_id": self.control_block_id,
            "transfer_case_id": self.transfer_case_id,
            "control_size_tolerance_fraction": self.control_size_tolerance_fraction,
        }

    def verify(self) -> bool:
        """Recompute the declaration hash; ``False`` proves post-hoc tampering."""

        return _payload_hash(self.payload()) == self.declaration_hash

    @classmethod
    def declare(cls, **fields: Any) -> LessonDeclaration:
        """Build a declaration and hash its validated payload."""

        payload = dict(fields)
        payload.pop("declaration_hash", None)
        normalized = dict(payload)
        normalized.setdefault("schema_version", LESSON_SCHEMA_VERSION)
        axes = payload.get("axes")
        if axes is not None:
            normalized["axes"] = [
                axis
                if isinstance(axis, Mapping)
                else {
                    "axis_id": axis.axis_id,
                    "label": axis.label,
                    "values": list(axis.values),
                }
                for axis in axes
            ]
        digest = _payload_hash(normalized)
        return cls(declaration_hash=digest, **payload)


def axes_are_complete(axes: Sequence[AblationAxis]) -> bool:
    """True when at least two distinct named axes are declared."""

    ids = {axis.axis_id for axis in axes}
    return len(axes) >= 2 and len(ids) == len(axes)


@dataclass(frozen=True)
class LessonArm:
    """One executed lesson arm with its exact inclusion diffs and prediction."""

    arm_id: str
    role: ArmRole
    label: str
    dropped_block_ids: tuple[str, ...]
    included_block_ids: tuple[str, ...]
    inclusion_diffs: tuple[InclusionDiff, ...]
    prediction: LessonPrediction
    prediction_changed: bool
    frozen_input_sha256: str

    @property
    def action(self) -> str:
        """The arm's predicted action value."""

        return self.prediction.action

    @property
    def changed_inclusions(self) -> tuple[InclusionDiff, ...]:
        """Only the inclusion diffs that actually changed."""

        return tuple(diff for diff in self.inclusion_diffs if diff.changed)

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe arm record; raw context text is never exported."""

        return {
            "arm_id": self.arm_id,
            "role": self.role.value,
            "label": self.label,
            "dropped_block_ids": list(self.dropped_block_ids),
            "included_block_ids": list(self.included_block_ids),
            "prediction": self.prediction.descriptor(),
            "prediction_changed": self.prediction_changed,
            "frozen_input_sha256": self.frozen_input_sha256,
            "inclusion_diffs": [
                {
                    "block_id": diff.block_id,
                    "source_type": diff.source_type,
                    "token_count": diff.token_count,
                    "included_before": diff.included_before,
                    "included_after": diff.included_after,
                    "order_before": diff.order_before,
                    "order_after": diff.order_after,
                    "locked": diff.locked,
                    "changed": diff.changed,
                }
                for diff in self.inclusion_diffs
            ],
        }


@dataclass(frozen=True)
class TransferCheck:
    """Fresh-input transfer of the same predeclared intervention."""

    fresh_case_id: str
    fresh_case_sha256: str
    baseline_action: str
    intervention_action: str
    inclusion_pattern_matched: bool
    prediction_effect_replicated: bool
    detail: str


@dataclass(frozen=True)
class LessonConclusion:
    """Redacted lesson conclusion with honest limits."""

    summary: str
    prediction_held: bool
    observed_effect: str
    transfer_supported: bool
    evidence_class: Literal["synthetic_automated"] = "synthetic_automated"
    authoritative_verdict: Literal["not_assessed"] = "not_assessed"
    caveats: tuple[str, ...] = ()

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe conclusion."""

        return {
            "summary": self.summary,
            "prediction_held": self.prediction_held,
            "observed_effect": self.observed_effect,
            "transfer_supported": self.transfer_supported,
            "evidence_class": self.evidence_class,
            "authoritative_verdict": self.authoritative_verdict,
            "caveats": list(self.caveats),
        }


@dataclass(frozen=True)
class LessonResult:
    """Complete executable lesson data for M5·4."""

    declaration: LessonDeclaration
    case_id: str
    case_sha256: str
    baseline: LessonArm
    no_op: LessonArm
    control: LessonArm
    intervention: LessonArm
    transfer: TransferCheck
    conclusion: LessonConclusion
    reset_reproduced_baseline: bool
    declaration_intact: bool

    @property
    def arms(self) -> tuple[LessonArm, ...]:
        """Baseline, no-op, matched control and intervention arms."""

        return (self.baseline, self.no_op, self.control, self.intervention)

    def arm(self, arm_id: str) -> LessonArm:
        """One arm by id."""

        for arm in self.arms:
            if arm.arm_id == arm_id:
                return arm
        raise KeyError(f"unknown lesson arm {arm_id!r}")

    def export(self) -> dict[str, Any]:
        """Redacted, JSON-safe export with exact inclusion diffs."""

        return {
            "schema_version": LESSON_SCHEMA_VERSION,
            "lesson_id": self.declaration.lesson_id,
            "title": self.declaration.title,
            "declaration_hash": self.declaration.declaration_hash,
            "declaration_intact": self.declaration_intact,
            "prediction": self.declaration.prediction,
            "hypothesis": self.declaration.hypothesis,
            "primary_metric": self.declaration.primary_metric,
            "minimum_meaningful_effect": self.declaration.minimum_meaningful_effect,
            "axes": [
                {
                    "axis_id": axis.axis_id,
                    "label": axis.label,
                    "values": list(axis.values),
                }
                for axis in self.declaration.axes
            ],
            "case": {"case_id": self.case_id, "sha256": self.case_sha256},
            "arms": [arm.descriptor() for arm in self.arms],
            "transfer": {
                "fresh_case_id": self.transfer.fresh_case_id,
                "fresh_case_sha256": self.transfer.fresh_case_sha256,
                "baseline_action": self.transfer.baseline_action,
                "intervention_action": self.transfer.intervention_action,
                "inclusion_pattern_matched": self.transfer.inclusion_pattern_matched,
                "prediction_effect_replicated": (
                    self.transfer.prediction_effect_replicated
                ),
                "detail": self.transfer.detail,
            },
            "reset": {
                "reproduced_baseline": self.reset_reproduced_baseline,
                "baseline_inclusion_hash": self.baseline.prediction.inclusion_hash,
            },
            "conclusion": self.conclusion.descriptor(),
            "redactions": [
                "raw context block text",
                "raw screen text and any secrets it may contain",
                "local filesystem paths",
            ],
            "readiness": "m5.4_lesson_consumable",
        }


class ContextBlockAblationLesson:
    """Run the predeclared context-block ablation lesson on frozen inputs."""

    def __init__(
        self,
        *,
        declaration: LessonDeclaration,
        case: LessonCase,
        transfer_case: LessonCase,
        predictor: AblationPredictor = default_ablation_predictor,
        store: EvidenceStore | None = None,
    ) -> None:
        if not declaration.verify():
            raise LessonDesignError(
                "lesson declaration was modified after it was predeclared"
            )
        if case.case_id == transfer_case.case_id:
            raise LessonDesignError("the transfer case must be a fresh, distinct input")
        self._declaration = declaration
        self._case = case
        self._transfer_case = transfer_case
        self._predictor = predictor
        self._store = store
        self._validate()

    @property
    def declaration(self) -> LessonDeclaration:
        """The predeclared lesson."""

        return self._declaration

    # ------------------------------------------------------------- validation

    def _validate(self) -> None:
        target = self._case.block(self._declaration.intervention_block_id)
        control = self._case.block(self._declaration.control_block_id)
        for label, block in (("intervention", target), ("control", control)):
            if is_locked_block(block):
                raise LessonDesignError(
                    f"the {label} block belongs to the immutable safety envelope; "
                    "a lesson never edits locked context"
                )
            if block.zone is not ContextZone.OBSERVATION:
                raise LessonDesignError(f"the {label} block must be compressible")
            if not block.included:
                raise LessonDesignError(f"the {label} block must start included")
        if target.block_id == control.block_id:
            raise LessonDesignError("the matched control must be a different block")
        tolerance = max(
            1.0,
            self._declaration.control_size_tolerance_fraction * float(target.token_count),
        )
        if abs(target.token_count - control.token_count) > tolerance:
            raise LessonDesignError(
                "the matched control is not size-matched: "
                f"{control.token_count} vs {target.token_count} tokens exceeds "
                f"{tolerance:.1f}"
            )
        transfer_target = self._transfer_case.block(self._declaration.intervention_block_id)
        if is_locked_block(transfer_target):
            raise LessonDesignError("the transfer intervention must be compressible")
        if not transfer_target.included:
            raise LessonDesignError("the transfer intervention block must start included")
        if self._transfer_case.case_id != self._declaration.transfer_case_id:
            raise LessonDesignError(
                "the fresh transfer case id does not match the predeclared id"
            )

    # -------------------------------------------------------------- execution

    def run(self) -> LessonResult:
        """Execute every arm, reset, transfer and conclusion."""

        baseline = self._arm(
            case=self._case,
            arm_id="arm-baseline",
            role=ArmRole.BASELINE,
            label="baseline (no drop)",
            drop_block_id=None,
            baseline_prediction=None,
        )
        no_op = self._arm(
            case=self._case,
            arm_id="arm-no-op",
            role=ArmRole.NO_OP_CONTROL,
            label="matched no-op (identical inclusion set)",
            drop_block_id=None,
            baseline_prediction=baseline.prediction,
        )
        control = self._arm(
            case=self._case,
            arm_id="arm-control",
            role=ArmRole.MATCHED_CONTROL,
            label=(
                "matched control (drop same-size unrelated block "
                f"{self._declaration.control_block_id})"
            ),
            drop_block_id=self._declaration.control_block_id,
            baseline_prediction=baseline.prediction,
        )
        intervention = self._arm(
            case=self._case,
            arm_id="arm-intervention",
            role=ArmRole.VARIANT,
            label=(
                "intervention (drop targeted block "
                f"{self._declaration.intervention_block_id})"
            ),
            drop_block_id=self._declaration.intervention_block_id,
            baseline_prediction=baseline.prediction,
        )
        repeated = self._arm(
            case=self._case,
            arm_id="arm-baseline-reset",
            role=ArmRole.NO_OP_CONTROL,
            label="baseline reset check",
            drop_block_id=None,
            baseline_prediction=None,
        )
        reset_reproduced = (
            repeated.included_block_ids == baseline.included_block_ids
            and repeated.prediction.inclusion_hash
            == baseline.prediction.inclusion_hash
            and repeated.prediction.action == baseline.prediction.action
        )
        transfer = self._transfer_check(baseline, intervention)
        conclusion = self._conclude(baseline, no_op, control, intervention, transfer)
        if not reset_reproduced:
            conclusion = LessonConclusion(
                summary=(
                    "inconclusive: the reset did not reproduce the baseline inclusion set"
                ),
                prediction_held=False,
                observed_effect=conclusion.observed_effect,
                transfer_supported=False,
                evidence_class=conclusion.evidence_class,
                caveats=conclusion.caveats,
            )
        result = LessonResult(
            declaration=self._declaration,
            case_id=self._case.case_id,
            case_sha256=self._case.sha256,
            baseline=baseline,
            no_op=no_op,
            control=control,
            intervention=intervention,
            transfer=transfer,
            conclusion=conclusion,
            reset_reproduced_baseline=reset_reproduced,
            declaration_intact=self._declaration.verify(),
        )
        self._record(result)
        return result

    def _arm(
        self,
        *,
        case: LessonCase,
        arm_id: str,
        role: ArmRole,
        label: str,
        drop_block_id: str | None,
        baseline_prediction: LessonPrediction | None,
    ) -> LessonArm:
        inspector = ContextBlockInspector(case.context)
        if drop_block_id is not None:
            try:
                inspector.drop(drop_block_id)
            except ContextPatchError as exc:  # locked blocks already validated
                raise LessonDesignError(str(exc)) from exc
        patched = inspector.patched()
        included = patched.included_block_ids
        prediction = self._predictor(case, included)
        return LessonArm(
            arm_id=arm_id,
            role=role,
            label=label,
            dropped_block_ids=tuple(
                diff.block_id
                for diff in patched.diffs
                if diff.included_before and not diff.included_after
            ),
            included_block_ids=included,
            inclusion_diffs=patched.diffs,
            prediction=prediction,
            prediction_changed=(
                baseline_prediction is not None
                and (
                    prediction.action != baseline_prediction.action
                    or prediction.focus_label != baseline_prediction.focus_label
                )
            ),
            frozen_input_sha256=case.sha256,
        )

    def _transfer_check(
        self, baseline: LessonArm, intervention: LessonArm
    ) -> TransferCheck:
        transfer_baseline = self._arm(
            case=self._transfer_case,
            arm_id="arm-transfer-baseline",
            role=ArmRole.BASELINE,
            label="fresh-input baseline",
            drop_block_id=None,
            baseline_prediction=None,
        )
        transfer_intervention = self._arm(
            case=self._transfer_case,
            arm_id="arm-transfer-intervention",
            role=ArmRole.VARIANT,
            label="fresh-input intervention",
            drop_block_id=self._declaration.intervention_block_id,
            baseline_prediction=transfer_baseline.prediction,
        )
        primary_pattern = _inclusion_pattern(intervention.changed_inclusions)
        transfer_pattern = _inclusion_pattern(transfer_intervention.changed_inclusions)
        effect_replicated = (
            transfer_baseline.prediction.action != transfer_intervention.prediction.action
            and transfer_baseline.prediction.action == baseline.prediction.action
            and transfer_intervention.prediction.action == intervention.prediction.action
        )
        pattern_matched = primary_pattern == transfer_pattern
        return TransferCheck(
            fresh_case_id=self._transfer_case.case_id,
            fresh_case_sha256=self._transfer_case.sha256,
            baseline_action=transfer_baseline.prediction.action,
            intervention_action=transfer_intervention.prediction.action,
            inclusion_pattern_matched=pattern_matched,
            prediction_effect_replicated=effect_replicated,
            detail=(
                "the same predeclared intervention changed the inclusion set the same "
                "way and reproduced the same prediction transition on a fresh input"
                if pattern_matched and effect_replicated
                else (
                    "the fresh-input effect did not replicate the predeclared "
                    "inclusion pattern and prediction transition"
                )
            ),
        )

    def _conclude(
        self,
        baseline: LessonArm,
        no_op: LessonArm,
        control: LessonArm,
        intervention: LessonArm,
        transfer: TransferCheck,
    ) -> LessonConclusion:
        observed = (
            f"baseline {baseline.prediction.action} -> "
            f"intervention {intervention.prediction.action}; "
            f"no-op {no_op.prediction.action}; control {control.prediction.action}; "
            f"fresh-input {transfer.baseline_action} -> {transfer.intervention_action}"
        )
        prediction_held = (
            baseline.prediction.action != intervention.prediction.action
            and not no_op.prediction_changed
            and not control.prediction_changed
            and transfer.inclusion_pattern_matched
            and transfer.prediction_effect_replicated
        )
        summary = (
            "the predeclared prediction held on this synthetic lesson: dropping the "
            "targeted compressible block changed the prediction while the matched "
            "no-op and control arms preserved it, and the effect transferred to a "
            "fresh frozen input"
            if prediction_held
            else (
                "the predeclared prediction did not hold on this synthetic lesson; "
                "the result is reported as a null finding, not forced"
            )
        )
        caveats = (
            "synthetic automated evidence with an invented inclusion-sensitive "
            "predictor, not real-model capability evidence",
            "two frozen inputs only; M5·4 owns paired statistics and the full Compare view",
            "no desktop capture, permission or input occurred during this lesson",
        )
        return LessonConclusion(
            summary=summary,
            prediction_held=prediction_held,
            observed_effect=observed,
            transfer_supported=transfer.prediction_effect_replicated,
            caveats=caveats,
        )

    # ---------------------------------------------------------------- evidence

    def _record(self, result: LessonResult) -> None:
        if self._store is None:
            return
        run_id = f"lesson-{self._declaration.lesson_id}"
        if self._store.get_run(run_id) is None:
            self._store.start_run(
                RunRecord(
                    run_id=run_id,
                    goal_id=None,
                    goal_summary="context-block ablation lesson (synthetic, predict only)",
                    mode="predict",
                    recording_depth=RecordingDepth.INSPECT,
                    metadata={
                        "workbench": "agent.lesson",
                        "execution_mode": "predict_only_isolated",
                        "evidence_class": "synthetic_automated",
                    },
                )
            )
        export = result.export()
        self._store.append_event(
            run_id,
            EventType.CONFIG_APPLIED,
            {
                "workbench": "agent.lesson",
                "lesson_id": self._declaration.lesson_id,
                "declaration_hash": self._declaration.declaration_hash,
                "declaration_intact": result.declaration_intact,
                "case_sha256": result.case_sha256,
                "arms": export["arms"],
                "transfer": export["transfer"],
                "reset": export["reset"],
                "conclusion": export["conclusion"],
                "redactions": export["redactions"],
            },
        )


def _inclusion_pattern(
    diffs: Sequence[InclusionDiff],
) -> tuple[tuple[str, bool, bool], ...]:
    """Inclusion-shape of an intervention, independent of fixture text length."""

    return tuple(
        (diff.source_type, diff.included_before, diff.included_after)
        for diff in diffs
    )


def lesson_evidence_class() -> str:
    """The only honest evidence class for this lesson."""

    return "synthetic_automated"


def as_json_value(payload: Mapping[str, Any]) -> Mapping[str, JsonValue]:
    """Assert an export is JSON-safe and return it unchanged."""

    json.dumps(payload, sort_keys=True)
    return payload


__all__ = [
    "DEFAULT_CONTROL_SIZE_TOLERANCE_FRACTION",
    "LESSON_SCHEMA_VERSION",
    "SUBMIT_MARKER",
    "AblationAxis",
    "AblationPredictor",
    "ContextBlockAblationLesson",
    "LessonArm",
    "LessonCase",
    "LessonConclusion",
    "LessonDeclaration",
    "LessonDesignError",
    "LessonError",
    "LessonPrediction",
    "LessonResult",
    "TransferCheck",
    "as_json_value",
    "axes_are_complete",
    "default_ablation_predictor",
    "lesson_evidence_class",
]
