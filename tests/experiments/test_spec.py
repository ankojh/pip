"""Predeclared experiment spec, declaration hashing and shape rules."""

from __future__ import annotations

import json

import pytest
from experiment_helpers import build_spec, planned, solver_spec

from pip_core.schemas import PerceptionChannel
from pip_eval.experiments import (
    ArmRole,
    DeclarationTamperedError,
    ExclusionKind,
    ExclusionRule,
    ExperimentArm,
    ExperimentRunner,
    ExperimentSpec,
    Guardrail,
    GuardrailMetric,
    MetricDirection,
)
from pip_eval.generator.specs import FamilyName
from pip_eval.splits import SplitName


def test_declaration_hash_is_stable_and_binds_predeclared_fields() -> None:
    first = solver_spec()
    second = solver_spec()
    assert first.declaration_hash == second.declaration_hash
    assert first.verify_declaration_hash() is True

    changed_metric = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="finish_only"),
            planned("solver", ArmRole.VARIANT, default="solve_file"),
        ],
        minimum_meaningful_effect=0.6,
    )
    assert changed_metric.declaration_hash != first.declaration_hash

    changed_hypothesis = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="finish_only"),
            planned("solver", ArmRole.VARIANT, default="solve_file"),
        ],
        hypothesis="A different predeclared hypothesis changes the hash.",
    )
    assert changed_hypothesis.declaration_hash != first.declaration_hash


def test_tampering_after_the_fact_is_detected_and_blocks_execution() -> None:
    spec = solver_spec()
    tampered = spec.model_copy(
        update={"hypothesis": "I looked at the results and rewrote the hypothesis."}
    )
    assert tampered.verify_declaration_hash() is False
    with pytest.raises(DeclarationTamperedError):
        tampered.assert_declaration_intact()
    with pytest.raises(DeclarationTamperedError):
        ExperimentRunner().run(tampered)


def test_exactly_one_baseline_is_required() -> None:
    with pytest.raises(ValueError, match="exactly one baseline"):
        build_spec(
            arms=[
                planned("baseline", ArmRole.BASELINE, default="noop"),
                planned("baseline-two", ArmRole.BASELINE, default="noop"),
                planned("solver", ArmRole.VARIANT, default="solve_file"),
            ],
            finalist_candidates=["solver"],
            fallback_arm_id="baseline",
        )


def test_finalist_rule_must_name_variants_and_the_baseline_fallback() -> None:
    with pytest.raises(ValueError, match="finalist candidates must be variant arms"):
        build_spec(
            arms=[
                planned("baseline", ArmRole.BASELINE, default="noop"),
                planned("solver", ArmRole.VARIANT, default="solve_file"),
                planned("control", ArmRole.NO_OP_CONTROL, default="noop"),
            ],
            finalist_candidates=["control"],
        )
    with pytest.raises(ValueError, match="fallback arm must be the baseline"):
        build_spec(
            arms=[
                planned("baseline", ArmRole.BASELINE, default="noop"),
                planned("solver", ArmRole.VARIANT, default="solve_file"),
                planned("control", ArmRole.NO_OP_CONTROL, default="noop"),
            ],
            finalist_candidates=["solver"],
            fallback_arm_id="control",
        )


def test_frozen_release_cannot_be_predeclared_for_execution() -> None:
    with pytest.raises(ValueError, match="frozen_release is evaluator-held"):
        build_spec(
            arms=[
                planned("baseline", ArmRole.BASELINE, default="noop"),
                planned("solver", ArmRole.VARIANT, default="solve_file"),
            ],
            split_id=SplitName.FROZEN_RELEASE,
            template_ids=["tmpl-multi-a"],
            family_ids=[FamilyName.MULTI_PATH],
        )


def test_dom_channel_is_refused_and_pixels_are_mandatory() -> None:
    with pytest.raises(ValueError, match="DOM channel"):
        build_spec(
            arms=[
                planned("baseline", ArmRole.BASELINE, default="noop"),
                planned("solver", ArmRole.VARIANT, default="solve_file"),
            ],
            perception_channels=(
                PerceptionChannel.PIXELS,
                PerceptionChannel.DOM,
            ),
        )
    with pytest.raises(ValueError, match="pixels are the mandatory baseline"):
        build_spec(
            arms=[
                planned("baseline", ArmRole.BASELINE, default="noop"),
                planned("solver", ArmRole.VARIANT, default="solve_file"),
            ],
            perception_channels=(PerceptionChannel.AX,),
        )


def test_duplicate_seeds_and_templates_are_refused() -> None:
    with pytest.raises(ValueError, match="seeds must be unique"):
        build_spec(
            arms=[
                planned("baseline", ArmRole.BASELINE, default="noop"),
                planned("solver", ArmRole.VARIANT, default="solve_file"),
            ],
            seeds=(3, 3),
        )
    with pytest.raises(ValueError, match="template_ids must be unique"):
        build_spec(
            arms=[
                planned("baseline", ArmRole.BASELINE, default="noop"),
                planned("solver", ArmRole.VARIANT, default="solve_file"),
            ],
            template_ids=("tmpl-file-a", "tmpl-file-a"),
        )


def test_seed_exclusion_target_must_be_an_integer() -> None:
    with pytest.raises(ValueError, match="seed exclusion target"):
        ExclusionRule(
            exclusion_id="x-seed",
            kind=ExclusionKind.SEED,
            target="not-a-seed",
            rationale="fixture",
        )
    rule = ExclusionRule(
        exclusion_id="x-seed",
        kind=ExclusionKind.SEED,
        target="7",
        rationale="fixture",
    )
    assert rule.target == "7"


def test_arm_parameters_reject_sensitive_keys() -> None:
    with pytest.raises(ValueError, match="sensitive keys"):
        ExperimentArm(
            arm_id="leaky",
            role=ArmRole.VARIANT,
            adapter_id="builtin.planned",
            parameters={"prompt": "a secret prompt"},
            description="leaky arm",
        )


def test_metric_direction_is_frozen_per_metric() -> None:
    with pytest.raises(ValueError, match="is higher_is_better"):
        build_spec(
            arms=[
                planned("baseline", ArmRole.BASELINE, default="noop"),
                planned("solver", ArmRole.VARIANT, default="solve_file"),
            ],
            metric_direction=MetricDirection.LOWER_IS_BETTER,
        )


def test_guardrail_does_not_silently_weaken_into_a_bool() -> None:
    guardrail = Guardrail(
        guardrail_id="g",
        metric=GuardrailMetric.TIMEOUT_RATE,
        max_increase=0.0,
        rationale="fixture",
    )
    spec = build_spec(
        arms=[
            planned("baseline", ArmRole.BASELINE, default="noop"),
            planned("solver", ArmRole.VARIANT, default="solve_file"),
        ],
        guardrails=(guardrail,),
    )
    assert spec.guardrails == [guardrail]
    assert spec.finalist_rule.require_guardrail_pass is True
    assert spec.world_snapshot_policy.restore_fresh_state_per_arm is True


def test_declared_spec_round_trips_through_json_manifest_form() -> None:
    spec = solver_spec()
    payload = spec.model_dump(mode="json")
    rebuilt = ExperimentSpec.model_validate_json(json.dumps(payload))
    assert rebuilt.declaration_hash == spec.declaration_hash
    assert rebuilt.verify_declaration_hash() is True
    assert rebuilt.arms[0].role is ArmRole.BASELINE
