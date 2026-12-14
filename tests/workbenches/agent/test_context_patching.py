"""Context-block editing, safety envelope and subgoal-aligned step branching."""

from __future__ import annotations

import pytest
from agent_support import make_context, make_proposal, sha

from pip_core.catalog.fork import FORK_PRESENTATION_KEYS
from pip_workbenches.agent.context_patching import (
    ContextBlockInspector,
    ContextPatchError,
    ImmutableBaselineError,
    LockedSafetyEnvelopeError,
    StepPatcher,
    StepSnapshot,
    TrajectoryStep,
    align_by_subgoal,
    context_digest,
    is_locked_block,
)


def _snapshot() -> StepSnapshot:
    context = make_context()
    proposal = make_proposal()
    return StepSnapshot(
        run_id=context.run_id,
        step_id=context.step_id,
        generation=context.generation,
        observation_id=proposal.observation_id,
        observation_hash=proposal.observation_hash,
        observation_metadata={"window_title_hint": "Invented Form"},
        proposal=proposal,
        context=context,
        subgoals=(
            TrajectoryStep("step-0001", "subgoal-open-form", "click open"),
            TrajectoryStep("step-0002", "subgoal-open-form", "click open again"),
            TrajectoryStep("step-0003", "subgoal-fill-quantity", "type 1"),
        ),
    )


def test_inspector_shows_exact_token_budget_and_locks_the_envelope() -> None:
    context = make_context()
    inspector = ContextBlockInspector(context)
    views = inspector.view()
    assert len(views) == len(context.blocks)
    by_id = {view.block_id: view for view in views}
    for block in context.blocks:
        assert by_id[block.block_id].token_count == block.token_count
        assert by_id[block.block_id].token_budget_label == f"{block.token_count} tokens"
        assert by_id[block.block_id].locked is is_locked_block(block)
    assert inspector.locked_block_ids == tuple(
        block.block_id for block in context.blocks if is_locked_block(block)
    )
    assert any(view.locked for view in views)
    assert any(view.compressible for view in views)
    assert inspector.pinned_token_count == context.pinned_token_count
    assert inspector.observation_token_count == context.observation_token_count
    assert inspector.total_token_count == context.total_token_count


def test_locked_system_and_safety_blocks_can_never_be_dropped_or_reordered() -> None:
    context = make_context()
    inspector = ContextBlockInspector(context)
    locked_id = next(
        block.block_id for block in context.blocks if is_locked_block(block)
    )
    with pytest.raises(LockedSafetyEnvelopeError):
        inspector.drop(locked_id)
    with pytest.raises(LockedSafetyEnvelopeError):
        inspector.reorder(locked_id, 0)
    with pytest.raises(LockedSafetyEnvelopeError):
        inspector.pin(locked_id)
    assert [edit.block_id for edit in inspector.edits] == []
    with pytest.raises(ContextPatchError):
        inspector.drop("block-9999")


def test_observation_blocks_can_be_pinned_reordered_and_dropped() -> None:
    context = make_context()
    first = next(
        block
        for block in context.observation_blocks
        if block.source_type.value == "screen_observation"
    )
    second = next(
        block
        for block in context.observation_blocks
        if block.source_type.value == "memory"
    )
    inspector = ContextBlockInspector(context)
    inspector.pin(second.block_id)
    inspector.reorder(first.block_id, 10)
    patched = inspector.patched()
    assert patched.changed is True
    assert patched.pinned_block_ids == (second.block_id,)
    observation_ids = {
        block.block_id for block in context.observation_blocks
    }
    included_observation_order = [
        block_id
        for block_id in patched.included_block_ids
        if block_id in observation_ids
    ]
    assert included_observation_order[0] == second.block_id
    assert included_observation_order.index(first.block_id) > 0
    changed = {diff.block_id for diff in patched.diffs if diff.changed}
    assert {first.block_id, second.block_id} <= changed
    assert all(not diff.locked for diff in patched.diffs if diff.changed)
    assert patched.source_digest == context_digest(context)
    assert patched.patched_digest != patched.source_digest
    assert context_digest(context) == context_digest(context)

    dropped = ContextBlockInspector(context)
    dropped.drop(first.block_id)
    patch = dropped.patched()
    assert first.block_id in patch.dropped_block_ids
    rendered = patch.to_assembled_context().render()
    assert first.text not in rendered
    assert "System invariants:" in rendered
    with pytest.raises(ContextPatchError):
        dropped.drop(first.block_id)
    dropped.reset()
    assert dropped.patched().changed is False


def test_patching_a_paused_step_forks_an_isolated_branch_without_touching_baseline() -> None:
    snapshot = _snapshot()
    baseline_digest = snapshot.digest
    patcher = StepPatcher(snapshot)
    patched_proposal = snapshot.proposal.model_copy(
        update={"target": make_proposal(x=200.0, y=150.0).target}
    )
    patch = patcher.patch(
        proposal=patched_proposal,
        note="invented target correction",
    )
    branch = patcher.fork(patch)
    assert tuple(branch.fork_surface) == tuple(FORK_PRESENTATION_KEYS)
    assert branch.fork_surface["baseline_unchanged"] is True
    assert branch.fork_surface["baseline_x"] == pytest.approx(120.0)
    assert branch.fork_surface["variant_x"] == pytest.approx(200.0)
    assert branch.fork_surface["delta_x"] == pytest.approx(80.0)
    assert branch.fork_surface["baseline_proposal"] == snapshot.proposal.proposal_id
    assert branch.fork_surface["variant_proposal"] == snapshot.proposal.proposal_id
    assert branch.fork_surface["cache_key_changed"] is True
    assert branch.fork_surface["cache_hit"] is False
    assert "timings_not_measured" in branch.fork_surface["invalidation_reasons"]
    assert branch.execution_mode == "predict_only_isolated"
    assert branch.baseline_intact is True
    assert branch.isolated is True
    assert branch.baseline_digest == baseline_digest
    assert snapshot.digest == baseline_digest
    branch.assert_baseline_unchanged(snapshot.digest)
    with pytest.raises(ImmutableBaselineError):
        branch.assert_baseline_unchanged("0" * 64)
    descriptor = branch.descriptor()
    assert descriptor["execution_mode"] == "predict_only_isolated"
    assert descriptor["baseline_intact"] is True
    compare = branch.compare_record()
    assert compare["ready_for"] == "m5.4_compare"
    assert compare["frozen"] is True
    assert tuple(compare["fork_surface"]) == tuple(FORK_PRESENTATION_KEYS)
    assert compare["subgoal_alignment"]["aligned_by"] == "subgoal"
    assert compare["subgoal_alignment"]["step_number_pairing_used"] is False


def test_patch_refuses_identity_rewrites_and_foreign_context() -> None:
    snapshot = _snapshot()
    patcher = StepPatcher(snapshot)
    with pytest.raises(ContextPatchError):
        patcher.patch()
    with pytest.raises(ImmutableBaselineError):
        patcher.patch(proposal=make_proposal(proposal_id="prop-rewritten"))
    with pytest.raises(ImmutableBaselineError):
        patcher.patch(observation_metadata={"observation_hash": sha("forged")})
    foreign = ContextBlockInspector(
        make_context(run_id="run-other", step_id="step-other", generation=3)
    )
    with pytest.raises(ImmutableBaselineError):
        patcher.patch(context=foreign.patched())


def test_context_patch_branch_records_exact_inclusion_changes() -> None:
    snapshot = _snapshot()
    inspector = ContextBlockInspector(snapshot.context)
    dropped_id = next(
        block.block_id
        for block in snapshot.context.observation_blocks
        if block.source_type.value == "screen_observation"
    )
    inspector.drop(dropped_id)
    patched_context = inspector.patched()
    patcher = StepPatcher(snapshot)
    branch = patcher.fork(patcher.patch(context=patched_context))
    changed_controls = branch.fork_surface["changed_controls"]
    assert isinstance(changed_controls, list)
    assert f"context.block.{dropped_id}" in changed_controls
    assert "context_edit" in branch.fork_surface["invalidation_reasons"]
    assert branch.branch_context_digest == context_digest(
        patched_context.to_assembled_context()
    )
    assert patched_context.dropped_block_ids == (dropped_id,)
    assert all(
        diff.block_id != dropped_id or diff.included_after is False
        for diff in patched_context.diffs
    )


def test_trajectories_align_by_subgoal_not_by_step_number() -> None:
    baseline = (
        TrajectoryStep("step-0001", "open", "click open"),
        TrajectoryStep("step-0002", "open", "click open again"),
        TrajectoryStep("step-0003", "fill", "type quantity"),
    )
    branch = (
        TrajectoryStep("branch-0001", "open", "click open"),
        TrajectoryStep("branch-0002", "submit", "click submit"),
    )
    aligned = align_by_subgoal(baseline, branch)
    assert aligned.aligned_by == "subgoal"
    assert aligned.step_number_pairing_used is False
    assert aligned.divergent is True
    groups = {group.subgoal_id: group for group in aligned.groups}
    assert groups["open"].baseline_step_ids == ("step-0001", "step-0002")
    assert groups["open"].branch_step_ids == ("branch-0001",)
    assert groups["open"].alignment == "matched"
    assert groups["fill"].alignment == "baseline_only"
    assert groups["submit"].alignment == "branch_only"
    descriptor = aligned.descriptor()
    assert descriptor["aligned_by"] == "subgoal"
    assert descriptor["step_number_pairing_used"] is False
    assert {group["alignment"] for group in descriptor["groups"]} == {
        "matched",
        "baseline_only",
        "branch_only",
    }
