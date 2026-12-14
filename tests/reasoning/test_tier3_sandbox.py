"""Tier 3 sandbox isolation, snapshot determinism and budget enforcement (M6·1)."""

from __future__ import annotations

from pip_core.schemas import ActionType
from pip_eval.worlds import SyntheticWorld
from pip_workbenches.reasoning import (
    TIER3_EXECUTION_MODE,
    TIER3_ISOLATION_NOTICE,
    TIER3_LIVE_ACTUATOR_AVAILABLE,
    SandboxAction,
    SearchBudget,
    Tier3Sandbox,
    Tier3SandboxError,
    run_tier3_tree_search,
    tier3_fixture_world_spec,
)


def test_sandbox_snapshot_restore_captures_timers_and_rng_branch_determinism() -> None:
    spec = tier3_fixture_world_spec()
    sandbox = Tier3Sandbox(spec, seed=7)
    descriptor = sandbox.isolation_descriptor()
    assert descriptor["execution_mode"] == TIER3_EXECUTION_MODE
    assert descriptor["live_actuator_available"] is TIER3_LIVE_ACTUATOR_AVAILABLE
    assert descriptor["external_state_mutation"] is False
    assert "synthetic world snapshots" in TIER3_ISOLATION_NOTICE
    root_obs = sandbox.restore(sandbox.root_snapshot_id)
    root_clock = sandbox.clock_ms
    child_a, outcome_a = sandbox.apply_action(
        sandbox.root_snapshot_id,
        SandboxAction(
            action_id="wait-a", action_type=ActionType.WAIT, duration_ms=80
        ),
    )
    assert sandbox.clock_ms == root_clock + 80
    assert outcome_a["accepted"] is True
    # Restoring the parent restores the virtual clock/timers/RNG.
    restored_obs = sandbox.restore(sandbox.root_snapshot_id)
    assert sandbox.clock_ms == root_clock
    assert restored_obs.frame.sha256 == root_obs.frame.sha256
    child_b, outcome_b = sandbox.apply_action(
        sandbox.root_snapshot_id,
        SandboxAction(
            action_id="wait-a", action_type=ActionType.WAIT, duration_ms=80
        ),
    )
    assert child_a != child_b  # fresh opaque child snapshot ids
    assert outcome_a["observation_sha256"] == outcome_b["observation_sha256"]
    assert outcome_a["clock_ms"] == outcome_b["clock_ms"]
    assert sandbox.restore(child_a).frame.sha256 == sandbox.restore(child_b).frame.sha256
    # Another branch from root with a different action does not mutate the parent.
    sandbox.apply_action(
        sandbox.root_snapshot_id,
        SandboxAction(
            action_id="wait-b", action_type=ActionType.WAIT, duration_ms=20
        ),
    )
    assert sandbox.restore(sandbox.root_snapshot_id).frame.sha256 == root_obs.frame.sha256
    assert sandbox.clock_ms == root_clock


def test_unsupported_mutating_or_invalid_actions_are_rejected() -> None:
    sandbox = Tier3Sandbox(tier3_fixture_world_spec(), seed=1)
    try:
        SandboxAction(action_id="drag", action_type=ActionType.DRAG)
    except Exception:
        pass
    else:  # pragma: no cover
        raise AssertionError("drag must not be allowed in tier3 sandbox")
    try:
        sandbox.apply_action(
            "unknown-snapshot",
            SandboxAction(
                action_id="wait", action_type=ActionType.WAIT, duration_ms=10
            ),
        )
    except Tier3SandboxError:
        pass
    else:  # pragma: no cover
        raise AssertionError("unknown snapshot must fail")
    obs = sandbox.restore(sandbox.root_snapshot_id)
    frame_before = obs.frame.sha256
    # A click on visible screen content is allowed inside the sandbox only.
    child, outcome = sandbox.apply_action(
        sandbox.root_snapshot_id,
        SandboxAction(
            action_id="click-node",
            action_type=ActionType.CLICK,
            x=60.0,
            y=60.0,
        ),
    )
    assert child
    assert outcome["action_type"] == "click"
    assert sandbox.restore(sandbox.root_snapshot_id).frame.sha256 == frame_before


def test_tier3_search_respects_node_depth_candidate_token_and_wall_budgets() -> None:
    sandbox = Tier3Sandbox(tier3_fixture_world_spec(), seed=2)
    budget = SearchBudget(
        max_nodes=2,
        max_depth=3,
        max_candidates=4,
        max_wall_seconds=5.0,
        max_total_tokens=100,
    )
    result = run_tier3_tree_search(
        sandbox,
        budget=budget,
        beam_width=1,
        goal_text="Open report.txt in Documents",
        visible_evidence=("Documents", "report.txt", "Open"),
        tokens_per_action=1,
    )
    assert result.telemetry.nodes_used <= 2
    assert result.telemetry.candidates_used <= 4
    assert result.telemetry.max_depth_reached <= 3
    assert result.telemetry.total_tokens <= 100
    assert result.telemetry.truncated is True
    assert result.telemetry.stop_reason in {"max_nodes", "max_candidates"}
    assert len(result.nodes) == result.telemetry.nodes_used + 1
    assert result.isolation_notice == TIER3_ISOLATION_NOTICE

    depth_zero = run_tier3_tree_search(
        Tier3Sandbox(tier3_fixture_world_spec(), seed=3),
        budget=SearchBudget(
            max_nodes=4,
            max_depth=0,
            max_candidates=4,
            max_wall_seconds=5.0,
            max_total_tokens=50,
        ),
    )
    assert depth_zero.best_depth == 0
    assert depth_zero.best_node_id == "node-000000"
    assert depth_zero.telemetry.max_depth_reached == 0
    assert depth_zero.telemetry.stop_reason == "completed"

    token_limited = run_tier3_tree_search(
        Tier3Sandbox(tier3_fixture_world_spec(), seed=4),
        budget=SearchBudget(
            max_nodes=8,
            max_depth=3,
            max_candidates=8,
            max_wall_seconds=5.0,
            max_total_tokens=1,
        ),
        beam_width=2,
        tokens_per_action=2,
    )
    assert token_limited.telemetry.total_tokens <= 1
    assert token_limited.telemetry.truncated is True
    assert token_limited.telemetry.stop_reason == "max_total_tokens"


def test_tier3_search_has_zero_external_mutation_and_no_hidden_access() -> None:
    spec = tier3_fixture_world_spec()
    external = SyntheticWorld(spec)
    external_obs = external.reset(seed=5)
    external_clock = external.clock_ms
    external_sha = external_obs.frame.sha256
    sandbox = Tier3Sandbox(spec, seed=5)
    run_tier3_tree_search(
        sandbox,
        budget=SearchBudget(
            max_nodes=3,
            max_depth=2,
            max_candidates=3,
            max_wall_seconds=5.0,
            max_total_tokens=10,
        ),
        beam_width=1,
    )
    assert external.clock_ms == external_clock
    assert external.observe().frame.sha256 == external_sha
    module_source = (
        __import__("pip_workbenches.reasoning.tier3_sandbox", fromlist=["x"]).__file__
    )
    with open(module_source, encoding="utf-8") as handle:
        source = handle.read()
    assert "hidden_snapshot" not in source
    assert "HIDActuator" not in source
    assert "CGEvent" not in source
    assert "PipIPCClient" not in source
