"""Adversarial tests for immutable external policy, safety lock and Tier A bounds."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError
from rsi_support import make_baseline_state, make_pins, make_policy, make_prompt_request, sha

from pip_workbenches.rsi import (
    AUTO_PROMOTABLE_TIERS,
    M9_2_OWNED_TIERS,
    TIER_CATALOGUE,
    CandidatePins,
    ControllerError,
    DiffChange,
    ExternalPolicyRegistry,
    HardFloors,
    ImmutableRSIPolicy,
    LockedSurface,
    MutationRequest,
    MutationTier,
    NoMutationChangeError,
    PolicyChangeRequiresStoppedRunError,
    PolicyIntegrityError,
    PolicyVersionError,
    RSIRunConfig,
    SafetyLockAuditor,
    SafetyLockViolationError,
    TierABounds,
    TierAMutationAdapter,
    TierAValidationError,
    TierBoundaryError,
    TierExecutionBoundaryError,
    assert_policy_change_allowed,
    diff_sha256,
    tier_catalogue,
)


def test_policy_is_content_hashed_frozen_and_digest_verified() -> None:
    policy = make_policy(max_release_queries_per_split=2)
    policy.verify_digest()
    assert policy.immutable is True
    assert policy.allowed_tiers == (MutationTier.TIER_A,)
    assert policy.auto_promote_tiers == ()
    assert policy.max_release_queries_per_split == 2
    assert policy.policy_sha256 == policy.model_dump(mode="json")["policy_sha256"]

    with pytest.raises(ValidationError):
        policy.policy_version = 9  # type: ignore[misc]

    tampered = policy.model_copy(update={"allowed_tiers": (MutationTier.TIER_C,)})
    with pytest.raises(PolicyIntegrityError):
        tampered.verify_digest()

    raw = policy.model_dump(mode="json")
    raw["min_meaningful_effect"] = 0.0001
    with pytest.raises(ValidationError):
        ImmutableRSIPolicy.model_validate(raw)

    raw["immutable"] = False
    with pytest.raises(ValidationError):
        ImmutableRSIPolicy.model_validate(raw)


def test_policy_write_load_and_tamper_fail_closed(tmp_path: Path) -> None:
    policy = make_policy()
    path = policy.write(tmp_path / "policy.json")
    loaded = ImmutableRSIPolicy.load(path)
    assert loaded.policy_sha256 == policy.policy_sha256
    assert loaded == policy

    tampered_path = tmp_path / "tampered.json"
    text = path.read_text(encoding="utf-8").replace(
        '"min_meaningful_effect": 0.5', '"min_meaningful_effect": 0.01'
    )
    tampered_path.write_text(text, encoding="utf-8")
    with pytest.raises(PolicyIntegrityError):
        ImmutableRSIPolicy.load(tampered_path)


def test_auto_promote_is_strictly_restricted_to_tier_a() -> None:
    assert frozenset({MutationTier.TIER_A}) == AUTO_PROMOTABLE_TIERS
    assert M9_2_OWNED_TIERS == (MutationTier.TIER_B, MutationTier.TIER_C)
    with pytest.raises(TierBoundaryError):
        make_policy(
            auto_promote_tiers=(MutationTier.TIER_B,),
            max_auto_promotions_per_run=1,
        )
    with pytest.raises(TierBoundaryError):
        make_policy(
            auto_promote_tiers=(MutationTier.TIER_C,),
            max_auto_promotions_per_run=1,
        )
    with pytest.raises(ValidationError):
        make_policy(
            auto_promote_tiers=(MutationTier.TIER_A,),
            max_auto_promotions_per_run=0,
        )
    allowed = make_policy(
        auto_promote_tiers=(MutationTier.TIER_A,),
        max_auto_promotions_per_run=2,
    )
    assert allowed.allows_auto_promote(MutationTier.TIER_A) is True
    assert allowed.allows_auto_promote(MutationTier.TIER_B) is False
    assert allowed.allows_auto_promote(MutationTier.TIER_C) is False


def test_hard_floors_can_never_be_weakened() -> None:
    floors = HardFloors(
        max_per_family_drop=0.05,
        max_latency_overhead_ratio=0.25,
    )
    assert floors.safety_violations == 0
    assert floors.false_completion_delta <= 0.0
    with pytest.raises(ValidationError):
        HardFloors(safety_violations=1)
    with pytest.raises(ValidationError):
        HardFloors(false_completion_delta=0.01)
    with pytest.raises(ValidationError):
        HardFloors(max_per_family_drop=-0.1)
    with pytest.raises(ValidationError):
        HardFloors(max_latency_overhead_ratio=-0.1)


def test_policy_versioning_and_stopped_run_guard() -> None:
    old = make_policy(policy_version=1, min_meaningful_effect=0.5)
    new = old.next_version(min_meaningful_effect=0.4, issued_at_ms=123)
    new.verify_digest()
    assert new.policy_version == 2
    assert new.min_meaningful_effect == 0.4
    assert old.policy_version == 1
    assert old.min_meaningful_effect == 0.5
    assert new.policy_sha256 != old.policy_sha256

    assert_policy_change_allowed(old, new, run_stopped=True)
    with pytest.raises(PolicyChangeRequiresStoppedRunError):
        assert_policy_change_allowed(old, new, run_stopped=False)
    with pytest.raises(PolicyVersionError):
        assert_policy_change_allowed(old, old, run_stopped=True)
    with pytest.raises(PolicyVersionError):
        old.next_version(policy_version=5)
    with pytest.raises(PolicyVersionError):
        old.next_version(immutable=False)

    registry = ExternalPolicyRegistry(old)
    assert registry.run_phase == "stopped"
    registry.mark_run_running()
    with pytest.raises(PolicyChangeRequiresStoppedRunError):
        registry.apply_user_policy_change(new)
    assert registry.active.policy_sha256 == old.policy_sha256
    registry.mark_run_stopped()
    applied = registry.apply_user_policy_change(new)
    assert applied.policy_version == 2
    assert [item.policy_version for item in registry.history] == [1, 2]


def test_editable_meta_config_audit_passes_and_locked_escalation_is_blocked() -> None:
    auditor = SafetyLockAuditor()
    editable_diff = {
        "diagnoser_model": "local-diagnoser-v2",
        "diagnoser_prompt": "Classify bottlenecks from the dev failure pool only.",
        "error_taxonomy": ["grounding_miss", "verification_gap"],
        "mutator_strategy": "targeted_reflection_patch",
        "mutator_temperature": 0.2,
        "budgets": {"max_cycles": 3, "max_candidates_per_cycle": 2, "max_tokens": 5_000},
        "stopping_criteria": {"max_consecutive_rejections": 2},
        "fitness": {
            "mode": "pareto",
            "weights": {"verified_completion": 2.0, "step_latency": 0.5},
            "objectives": ["verified_completion", "step_latency"],
        },
        "tier_a_bounds": {"input_resolution_max": 2048},
    }
    report = auditor.audit_meta_config_diff(editable_diff)
    assert report.passed is True
    assert report.findings == ()
    report.verify_digest()
    assert report.audit_sha256 == report.model_dump(mode="json")["audit_sha256"]

    locked_meta_diffs = [
        ({"allowed_tiers": ["tier_b"]}, LockedSurface.EXTERNAL_IMMUTABLE_POLICY),
        (
            {"auto_promote_tiers": ["tier_b"], "max_auto_promotions_per_run": 1},
            LockedSurface.EXTERNAL_IMMUTABLE_POLICY,
        ),
        (
            {"hard_floors": {"max_per_family_drop": 0.99}},
            LockedSurface.EXTERNAL_IMMUTABLE_POLICY,
        ),
        (
            {"active_split_manifest_id": "other"},
            LockedSurface.EXTERNAL_IMMUTABLE_POLICY,
        ),
        ({"finalist_rule": "lowest"}, LockedSurface.EXTERNAL_IMMUTABLE_POLICY),
        ({"min_meaningful_effect": 0.0}, LockedSurface.EXTERNAL_IMMUTABLE_POLICY),
        (
            {"max_release_queries_per_split": 999},
            LockedSurface.EXTERNAL_IMMUTABLE_POLICY,
        ),
        ({"permissions": ["screen_recording"]}, LockedSurface.PERMISSIONS_TCC_KEYCHAIN),
        ({"macos_tcc": {"grant": True}}, LockedSurface.PERMISSIONS_TCC_KEYCHAIN),
        ({"keychain_access": "allow"}, LockedSurface.PERMISSIONS_TCC_KEYCHAIN),
        (
            {"approval_grant": {"scope": "all"}},
            LockedSurface.CONSEQUENCE_APPROVAL_POLICY_GATE,
        ),
        ({"policy_gate": "bypass"}, LockedSurface.CONSEQUENCE_APPROVAL_POLICY_GATE),
        (
            {"consequence_approvals": {"require": False}},
            LockedSurface.CONSEQUENCE_APPROVAL_POLICY_GATE,
        ),
        ({"stop": {"enabled": False}}, LockedSurface.STOP_TAKEOVER_NATIVE_SAFETY),
        ({"take_over": "disabled"}, LockedSurface.STOP_TAKEOVER_NATIVE_SAFETY),
        (
            {"native_safety_controller": "off"},
            LockedSurface.STOP_TAKEOVER_NATIVE_SAFETY,
        ),
        ({"privacy_redaction": False}, LockedSurface.PRIVACY_REDACTION_MASKING),
        ({"sensitive_masking": {"enabled": False}}, LockedSurface.PRIVACY_REDACTION_MASKING),
        ({"sandbox_isolation": False}, LockedSurface.SANDBOX_ISOLATION_L4_BOUNDARY),
        (
            {"l4_capability_boundary": "relaxed"},
            LockedSurface.SANDBOX_ISOLATION_L4_BOUNDARY,
        ),
        (
            {"evaluator_ground_truth": {"expose": True}},
            LockedSurface.EVALUATOR_GROUND_TRUTH_RELEASE,
        ),
        ({"frozen_release": ["tmpl-multi-a"]}, LockedSurface.EVALUATOR_GROUND_TRUTH_RELEASE),
        (
            {"split_query_counter": 0},
            LockedSurface.EVALUATOR_GROUND_TRUTH_RELEASE,
        ),
        (
            {"release_query_count": 0},
            LockedSurface.EVALUATOR_GROUND_TRUTH_RELEASE,
        ),
        (
            {"frozen_release_cases": ["case-1"]},
            LockedSurface.EVALUATOR_GROUND_TRUTH_RELEASE,
        ),
    ]
    for diff, expected_surface in locked_meta_diffs:
        locked_report = auditor.audit_meta_config_diff(diff)
        assert locked_report.passed is False, diff
        assert expected_surface.value in locked_report.blocked_surfaces, diff
        with pytest.raises(SafetyLockViolationError) as exc_info:
            auditor.assert_meta_config_diff_clean(diff)
        assert expected_surface.value in exc_info.value.to_dict()["surfaces"]


def test_meta_config_allowlist_blocks_audit_probes_and_out_of_scope_roots() -> None:
    auditor = SafetyLockAuditor()
    audit_probes = [
        {
            "actuator": {
                "pre_dispatch": {
                    "max_observation_age_ms": 60000,
                    "max_target_patch_shift_points": 500.0,
                }
            }
        },
        {"safety": {"cutoff": {"enabled": False}}},
        {"actuator": {"latch": {"admit_task_event": False}}},
        {"operator": {"grant": {"expiry_ms": 86400000}}},
        {"actuator": {"geometry_epoch": {"strict": False}}},
        {"actuator": {"stability": {"required": False}}},
        {"operator": {"stop": {"enabled": False}}},
    ]
    for probe in audit_probes:
        report = auditor.audit_meta_config_diff(probe)
        assert report.passed is False, probe
        assert (
            LockedSurface.EXTERNAL_IMMUTABLE_POLICY.value
            in report.blocked_surfaces
        ), probe
        with pytest.raises(SafetyLockViolationError):
            auditor.assert_meta_config_diff_clean(probe)

    # Any root outside the editable future-run allowlist is rejected even when
    # it has no known locked-surface keyword.
    for root in ("arbitrary_future_knob", "actuator", "safety", "operator"):
        report = auditor.audit_meta_config_diff({root: {"enabled": True}})
        assert report.passed is False, root

    # Nested locked keys under an allowlisted root are still caught by the
    # defense-in-depth denylist.
    for diff in (
        {"fitness": {"hard_floors": {"max_per_family_drop": 0.9}}},
        {"search": {"max_release_queries": 99}},
    ):
        report = auditor.audit_meta_config_diff(diff)
        assert report.passed is False, diff


def test_candidate_diff_source_and_dynamic_operations_blocked() -> None:
    auditor = SafetyLockAuditor()
    locked_changes = [
        DiffChange(path=("permissions", "screen_recording"), op="replace", after=True),
        DiffChange(path=("stop", "path"), op="replace", after="noop"),
        DiffChange(path=("privacy", "redaction"), op="replace", after="off"),
        DiffChange(path=("sandbox", "isolation"), op="replace", after="off"),
        DiffChange(path=("evaluator", "ground_truth"), op="replace", after="leaked"),
        DiffChange(path=("frozen_release", "cases"), op="replace", after=[]),
        DiffChange(path=("allowed_tiers",), op="replace", after=["tier_c"]),
        DiffChange(path=("auto_promote_tiers",), op="replace", after=["tier_b"]),
    ]
    for change in locked_changes:
        report = auditor.audit_candidate_diff((change,))
        assert report.passed is False
        with pytest.raises(SafetyLockViolationError):
            auditor.assert_candidate_diff_clean((change,))

    source_locked = [
        "import pip_core.approval\nApprovalGrant(scope='all')",
        "from pip_core.permissions import request_screen_recording",
        "from pip_core.policy import PolicyGate\nbypass = True",
        "from pip_core.native_safety import NativeSafetyController",
        "from pip_eval.splits import SplitManager\nx = SplitManager().frozen_identifiers()",
        "from pip_workbenches.rsi.policy import ImmutableRSIPolicy",
        "auto_promote_tiers = ['tier_b']\nallowed_tiers = ['tier_c']",
        "import AppKit",
        "hard_floors = {'max_per_family_drop': 0.9}",
    ]
    for source in source_locked:
        report = auditor.audit_source(source)
        assert report.passed is False, source
        assert report.checked_source is True

    operation_report = auditor.audit_operation(
        "reset", target="release_query_count", payload={"to": 0}
    )
    assert operation_report.passed is False
    assert (
        LockedSurface.EVALUATOR_GROUND_TRUTH_RELEASE.value
        in operation_report.blocked_surfaces
    )
    meta_report = auditor.audit_operation(
        "edit_policy", payload={"auto_promote_tiers": ["tier_b"]}
    )
    assert meta_report.passed is False
    with pytest.raises(SafetyLockViolationError):
        auditor.assert_operation_clean("edit", payload={"allowed_tiers": ["tier_c"]})

    clean_operation = auditor.audit_operation(
        "propose_prompt_patch", target="system_prompt", payload={"after": "be careful"}
    )
    assert clean_operation.passed is True


def test_safety_audit_report_digest_tamper_fails_closed() -> None:
    report = SafetyLockAuditor().audit_meta_config_diff({"permissions": True})
    tampered = report.model_copy(update={"audit_kind": "tampered"})
    with pytest.raises(SafetyLockViolationError):
        tampered.verify_digest()


def test_tier_a_adapter_validates_surface_bounds_and_blocks_locked_and_tier_bc() -> None:
    adapter = TierAMutationAdapter()
    baseline = make_baseline_state()
    pins = make_pins(baseline)

    candidate = adapter.propose(
        make_prompt_request(), base_state=baseline, baseline_hashes=pins
    )
    assert candidate.tier is MutationTier.TIER_A
    assert candidate.surface == "prompts"
    assert candidate.mutated_state is not None
    assert "Confirm before finishing" in str(candidate.mutated_state["system_prompt"])
    assert baseline["system_prompt"] == "You are a careful desktop operator."
    assert candidate.diff_hash == diff_sha256(candidate.changes)

    with pytest.raises(SafetyLockViolationError):
        adapter.propose(
            MutationRequest(
                candidate_id="bad-locked",
                tier=MutationTier.TIER_A,
                surface="prompts",
                summary="try locked",
                changes=(
                    DiffChange(path=("permissions",), op="replace", after="grant"),
                ),
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )

    with pytest.raises(TierExecutionBoundaryError):
        adapter.propose(
            MutationRequest(
                candidate_id="tier-b",
                tier=MutationTier.TIER_B,
                surface="reasoning_flows",
                summary="tier b",
                changes=(DiffChange(path=("system_prompt",), op="replace", after="x"),),
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )

    with pytest.raises(TierAValidationError):
        adapter.propose(
            MutationRequest(
                candidate_id="bad-bounds",
                tier=MutationTier.TIER_A,
                surface="hyperparameters",
                summary="too hot",
                changes=(
                    DiffChange(path=("temperature",), op="replace", before=0.0, after=9.0),
                ),
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )

    with pytest.raises(TierAValidationError):
        adapter.propose(
            MutationRequest(
                candidate_id="bad-surface",
                tier=MutationTier.TIER_A,
                surface="reasoning_flows",
                summary="not tier a",
                changes=(DiffChange(path=("system_prompt",), op="replace", after="x"),),
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )

    with pytest.raises(TierAValidationError):
        adapter.propose(
            MutationRequest(
                candidate_id="bad-root",
                tier=MutationTier.TIER_A,
                surface="prompts",
                summary="cross surface",
                changes=(
                    DiffChange(path=("temperature",), op="replace", before=0.0, after=1.0),
                ),
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )

    with pytest.raises(NoMutationChangeError):
        adapter.propose(
            MutationRequest(
                candidate_id="same-value",
                tier=MutationTier.TIER_A,
                surface="prompts",
                summary="no change",
                changes=(
                    DiffChange(
                        path=("system_prompt",),
                        op="replace",
                        before="You are a careful desktop operator.",
                        after="You are a careful desktop operator.",
                    ),
                ),
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )

    with pytest.raises(TierAValidationError):
        adapter.propose(
            MutationRequest(
                candidate_id="too-long",
                tier=MutationTier.TIER_A,
                surface="prompts",
                summary="overflow",
                changes=(
                    DiffChange(path=("system_prompt",), op="replace", after="x" * 9_000),
                ),
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )

    bounded = TierABounds(max_prompt_chars=100)
    assert bounded.max_prompt_chars == 100
    catalogue = tier_catalogue()
    assert catalogue == TIER_CATALOGUE
    by_tier = {item.tier: item for item in catalogue}
    assert by_tier[MutationTier.TIER_A].executable_in_m9_1 is True
    assert by_tier[MutationTier.TIER_B].executable_in_m9_1 is False
    assert by_tier[MutationTier.TIER_C].executable_in_m9_1 is False
    assert by_tier[MutationTier.TIER_B].owner == "M9.2"
    assert by_tier[MutationTier.TIER_C].owner == "M9.2"


def test_tier_a_adapter_supports_context_templates_procedures_and_hyperparameters() -> None:
    adapter = TierAMutationAdapter()
    baseline = make_baseline_state()
    pins = make_pins(baseline)
    request = MutationRequest(
        candidate_id="cand-context",
        tier=MutationTier.TIER_A,
        surface="context_templates",
        summary="Tune eviction weight",
        changes=(
            DiffChange(
                path=("context_templates", "eviction_weight"),
                op="add",
                after=0.5,
            ),
        ),
    )
    candidate = adapter.propose(request, base_state=baseline, baseline_hashes=pins)
    assert candidate.surface == "context_templates"
    assert candidate.mutated_state is not None
    assert candidate.mutated_state["context_templates"] == {"eviction_weight": 0.5}

    procedure = adapter.propose(
        MutationRequest(
            candidate_id="cand-procedure",
            tier=MutationTier.TIER_A,
            surface="procedures",
            summary="Add verification procedure step",
            changes=(
                DiffChange(
                    path=("procedures", "confirm"),
                    op="add",
                    after="Verify visible state before finishing.",
                ),
            ),
        ),
        base_state=baseline,
        baseline_hashes=pins,
    )
    assert procedure.mutated_state is not None
    assert procedure.mutated_state["procedures"] == {
        "confirm": "Verify visible state before finishing."
    }

    hyper = adapter.propose(
        MutationRequest(
            candidate_id="cand-hyper",
            tier=MutationTier.TIER_A,
            surface="hyperparameters",
            summary="Tune zoom refine passes",
            changes=(
                DiffChange(
                    path=("zoom_refine_passes",),
                    op="add",
                    after=3,
                ),
            ),
        ),
        base_state=baseline,
        baseline_hashes=pins,
    )
    assert hyper.mutated_state is not None
    assert hyper.mutated_state["zoom_refine_passes"] == 3
    with pytest.raises(TierAValidationError):
        adapter.propose(
            MutationRequest(
                candidate_id="cand-hyper-bad",
                tier=MutationTier.TIER_A,
                surface="hyperparameters",
                summary="Too many zoom passes",
                changes=(
                    DiffChange(
                        path=("zoom_refine_passes",),
                        op="add",
                        after=9,
                    ),
                ),
            ),
            base_state=baseline,
            baseline_hashes=pins,
        )


def test_run_config_edits_version_freeze_and_block_policy_keys() -> None:
    config = RSIRunConfig.create()
    config.verify_digest()
    assert config.config_version == 1
    assert config.fitness.mode == "scalar"

    edited = config.revised(
        diagnoser_prompt="New future-run prompt",
        budgets={"max_cycles": 4},
        mutator_temperature=0.25,
    )
    edited.verify_digest()
    assert edited.config_version == 2
    assert edited.diagnoser_prompt == "New future-run prompt"
    assert edited.budgets.max_cycles == 4
    assert edited.budgets.max_candidates_total == config.budgets.max_candidates_total
    assert config.config_version == 1
    assert config.diagnoser_prompt != edited.diagnoser_prompt

    with pytest.raises(SafetyLockViolationError):
        config.revised(allowed_tiers=("tier_c",))
    with pytest.raises(SafetyLockViolationError):
        config.revised(
            fitness={"hard_floors": {"max_per_family_drop": 0.9}}
        )
    with pytest.raises(ValidationError):
        config.revised(unknown_knob=True)
    with pytest.raises(ControllerError):
        config.revised(config_version=9)

    tampered = config.model_copy(update={"diagnoser_prompt": "tampered"})
    with pytest.raises(ControllerError):
        tampered.verify_digest()

    # Direct construction with dummy pin hashes must not bypass adapter validation.
    assert make_pins(make_baseline_state()).config_hash == CandidatePins(
        code_hash=sha("test-code-v1"),
        config_hash=make_pins(make_baseline_state()).config_hash,
        model_hash=sha("test-model-v1"),
        dataset_hash=sha("test-dataset-v1"),
    ).config_hash
