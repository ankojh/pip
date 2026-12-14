"""Context-block inspector/editor and step patching/branching (M5·1).

Two features of the L4 Agent Workbench live here:

* :class:`ContextBlockInspector` reports the exact token count of every
  :class:`~pip_core.operator.context.ContextBlock`, lets the user pin, reorder or
  drop **compressible observation blocks**, and refuses every attempt to touch
  the immutable system/safety/goal/constraint/action-schema/ledger envelope.
* :class:`StepPatcher` patches observation metadata, context or the proposed
  action of a paused step, forks an isolated predict-only branch, never mutates
  the baseline run, aligns baseline and branch trajectories **by subgoal** (not
  by brittle step number) and emits a frozen comparison whose fork-surface keys
  are exactly M1·3's ``FORK_PRESENTATION_KEYS`` so the existing
  ``ForkPreviewView`` can render it and M5·4 can consume the subgoal alignment.
"""

from __future__ import annotations

import uuid
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Literal

from pip_core.catalog.fork import FORK_PRESENTATION_KEYS
from pip_core.hooks.hashing import json_diff, payload_sha256
from pip_core.hooks.revalidate import IMMUTABLE_PROPOSAL_FIELDS
from pip_core.operator.context import (
    AssembledContext,
    ContextBlock,
    ContextSource,
    ContextTruncation,
    ContextZone,
)
from pip_core.schemas import JsonValue, Point, Proposal
from pip_workbenches.agent.isolation import L4_EXECUTION_MODE

CONTEXT_PATCH_API_VERSION: Final = "m5.1.context-patch.v1"

LOCKED_CONTEXT_SOURCES: frozenset[ContextSource] = frozenset(
    {
        ContextSource.SYSTEM_INVARIANT,
        ContextSource.USER_GOAL,
        ContextSource.USER_CONSTRAINT,
        ContextSource.ACTION_SCHEMA,
        ContextSource.PROGRESS_LEDGER,
    }
)
"""Sources that form the immutable safety/system/goal envelope."""

FORBIDDEN_OBSERVATION_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "observation_id",
        "observation_hash",
        "geometry_epoch",
        "trust_label",
        "run_id",
        "step_id",
    }
)
"""Observation identity a patch may never rewrite."""


class ContextPatchError(ValueError):
    """A structurally invalid context or step patch."""


class LockedSafetyEnvelopeError(ContextPatchError):
    """An edit tried to drop, weaken or reorder the immutable envelope."""


class ImmutableBaselineError(ContextPatchError):
    """A patch tried to rewrite baseline identity or a fork mutated its baseline."""


@dataclass(frozen=True)
class ContextBlockView:
    """Presentation facts for one context block in the L4 editor."""

    block_id: str
    source_type: str
    zone: str
    trust_label: str
    token_count: int
    order: int
    included: bool
    truncation: str
    locked: bool
    compressible: bool
    evidence_refs: tuple[str, ...] = ()

    @property
    def token_budget_label(self) -> str:
        """Exact token budget label rendered next to the block."""

        return f"{self.token_count} tokens"


@dataclass(frozen=True)
class ContextEdit:
    """One recorded context edit."""

    block_id: str
    action: Literal["include", "drop", "pin", "reorder"]
    target_order: int | None = None
    detail: str = ""


@dataclass(frozen=True)
class InclusionDiff:
    """Exact inclusion/order difference for one block after an edit."""

    block_id: str
    source_type: str
    token_count: int
    included_before: bool
    included_after: bool
    order_before: int
    order_after: int
    locked: bool
    changed: bool


def context_digest(context: AssembledContext) -> str:
    """Canonical digest over a context's blocks and their inclusion decisions."""

    return payload_sha256(
        {
            "run_id": context.run_id,
            "step_id": context.step_id,
            "generation": context.generation,
            "blocks": [
                {
                    "block_id": block.block_id,
                    "source_type": block.source_type.value,
                    "zone": block.zone.value,
                    "trust_label": block.trust_label.value,
                    "order": block.order,
                    "token_count": block.token_count,
                    "included": block.included,
                    "truncation": block.truncation.value,
                }
                for block in sorted(context.blocks, key=lambda item: item.block_id)
            ],
        }
    )


def is_locked_block(block: ContextBlock) -> bool:
    """True when a block belongs to the immutable safety/system/goal envelope."""

    return block.zone is ContextZone.PINNED or block.source_type in LOCKED_CONTEXT_SOURCES


@dataclass(frozen=True)
class PatchedContext:
    """A new immutable context plus the exact inclusion diffs from its source."""

    source: AssembledContext
    blocks: tuple[ContextBlock, ...]
    edits: tuple[ContextEdit, ...]
    diffs: tuple[InclusionDiff, ...]
    locked_block_ids: tuple[str, ...]
    source_digest: str
    patched_digest: str
    pinned_token_count: int
    observation_token_count: int
    api_version: str = CONTEXT_PATCH_API_VERSION

    @property
    def total_token_count(self) -> int:
        """Input tokens after the edits."""

        return self.pinned_token_count + self.observation_token_count

    @property
    def changed(self) -> bool:
        """True when any block's inclusion or order differs from the source."""

        return any(diff.changed for diff in self.diffs)

    @property
    def included_block_ids(self) -> tuple[str, ...]:
        """Included block ids in final render order."""

        return tuple(
            block.block_id
            for block in sorted(
                (block for block in self.blocks if block.included),
                key=lambda block: (
                    0 if block.zone is ContextZone.PINNED else 1,
                    block.order,
                ),
            )
        )

    @property
    def dropped_block_ids(self) -> tuple[str, ...]:
        """Blocks this patch excluded."""

        return tuple(
            diff.block_id
            for diff in self.diffs
            if diff.included_before and not diff.included_after
        )

    @property
    def pinned_block_ids(self) -> tuple[str, ...]:
        """Compressible blocks pinned to the front of the observation zone."""

        return tuple(
            edit.block_id for edit in self.edits if edit.action == "pin"
        )

    def to_assembled_context(self) -> AssembledContext:
        """Materialise the patched context with recomputed token accounting."""

        return replace(
            self.source,
            blocks=self.blocks,
            pinned_token_count=self.pinned_token_count,
            observation_token_count=self.observation_token_count,
            evicted_block_ids=tuple(
                sorted(set(self.source.evicted_block_ids) | set(self.dropped_block_ids))
            ),
        )

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe view for the Swift context patching view."""

        return {
            "api_version": self.api_version,
            "source_digest": self.source_digest,
            "patched_digest": self.patched_digest,
            "changed": self.changed,
            "pinned_token_count": self.pinned_token_count,
            "observation_token_count": self.observation_token_count,
            "total_token_count": self.total_token_count,
            "locked_block_ids": list(self.locked_block_ids),
            "dropped_block_ids": list(self.dropped_block_ids),
            "included_block_ids": list(self.included_block_ids),
            "diffs": [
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
                for diff in self.diffs
            ],
        }


class ContextBlockInspector:
    """Inspect token budgets and edit only compressible observation blocks."""

    def __init__(self, context: AssembledContext) -> None:
        self._source = context
        self._blocks: list[ContextBlock] = list(context.blocks)
        self._original: dict[str, ContextBlock] = {
            block.block_id: block for block in context.blocks
        }
        if len(self._original) != len(self._blocks):
            raise ContextPatchError("context block ids must be unique")
        self._edits: list[ContextEdit] = []
        self._pinned_order: list[str] = []
        observation_orders = [
            block.order
            for block in context.blocks
            if block.zone is ContextZone.OBSERVATION
        ]
        self._observation_order_base = min(observation_orders, default=0)
        self._source_digest = context_digest(context)
        self._locked_ids = tuple(
            block.block_id for block in context.blocks if is_locked_block(block)
        )

    # ------------------------------------------------------------- inspection

    @property
    def source(self) -> AssembledContext:
        """The unedited source context."""

        return self._source

    @property
    def locked_block_ids(self) -> tuple[str, ...]:
        """Ids of every block in the immutable safety/system/goal envelope."""

        return self._locked_ids

    @property
    def edits(self) -> tuple[ContextEdit, ...]:
        """Recorded edits in application order."""

        return tuple(self._edits)

    @property
    def pinned_token_count(self) -> int:
        """Tokens in the immutable pinned envelope (unchanged by any edit)."""

        return sum(
            block.token_count
            for block in self._current_blocks()
            if block.zone is ContextZone.PINNED and block.included
        )

    @property
    def observation_token_count(self) -> int:
        """Tokens in included compressible observation blocks."""

        return sum(
            block.token_count
            for block in self._current_blocks()
            if block.zone is ContextZone.OBSERVATION and block.included
        )

    @property
    def total_token_count(self) -> int:
        """Current input tokens after the applied edits."""

        return self.pinned_token_count + self.observation_token_count

    def view(self) -> tuple[ContextBlockView, ...]:
        """Every block in current render order with its exact token budget."""

        ordered = sorted(
            self._current_blocks(),
            key=lambda block: (
                0 if block.zone is ContextZone.PINNED else 1,
                block.order,
            ),
        )
        return tuple(
            ContextBlockView(
                block_id=block.block_id,
                source_type=block.source_type.value,
                zone=block.zone.value,
                trust_label=block.trust_label.value,
                token_count=block.token_count,
                order=block.order,
                included=block.included,
                truncation=block.truncation.value,
                locked=is_locked_block(block),
                compressible=block.zone is ContextZone.OBSERVATION,
                evidence_refs=block.evidence_refs,
            )
            for block in ordered
        )

    def view_of(self, block_id: str) -> ContextBlockView:
        """One block view by id."""

        for block in self.view():
            if block.block_id == block_id:
                return block
        raise ContextPatchError(f"unknown context block {block_id!r}")

    # ------------------------------------------------------------------ edits

    def pin(self, block_id: str) -> ContextEdit:
        """Pin (and re-include) one compressible block at the front of the zone."""

        block = self._require_compressible(block_id, action="pin")
        self._replace_block(
            replace(block, included=True, truncation=ContextTruncation.NONE)
        )
        self._pinned_order = [block_id] + [
            existing for existing in self._pinned_order if existing != block_id
        ]
        edit = ContextEdit(
            block_id=block_id,
            action="pin",
            target_order=0,
            detail="pinned to the front of the compressible observation zone",
        )
        self._edits.append(edit)
        return edit

    def drop(self, block_id: str) -> ContextEdit:
        """Drop one compressible observation block; locked blocks refuse."""

        block = self._require_compressible(block_id, action="drop")
        if not block.included:
            raise ContextPatchError(f"block {block_id!r} is already dropped")
        self._replace_block(
            replace(block, included=False, truncation=ContextTruncation.DROPPED)
        )
        self._pinned_order = [
            existing for existing in self._pinned_order if existing != block_id
        ]
        self._edits.append(
            ContextEdit(
                block_id=block_id,
                action="drop",
                detail="dropped from the compressible observation zone",
            )
        )
        return self._edits[-1]

    def reorder(self, block_id: str, order: int) -> ContextEdit:
        """Move one compressible block to an explicit zone order."""

        block = self._require_compressible(block_id, action="reorder")
        if order < 0:
            raise ContextPatchError("order cannot be negative")
        self._replace_block(replace(block, order=order))
        self._pinned_order = [
            existing for existing in self._pinned_order if existing != block_id
        ]
        self._edits.append(
            ContextEdit(
                block_id=block_id,
                action="reorder",
                target_order=order,
                detail=f"reordered to {order}",
            )
        )
        return self._edits[-1]

    def reset(self) -> None:
        """Discard every edit and return to the untouched source context."""

        self._blocks = list(self._source.blocks)
        self._edits = []
        self._pinned_order = []

    def patched(self) -> PatchedContext:
        """Build the immutable patched context and its exact inclusion diffs."""

        blocks = tuple(self._current_blocks())
        diffs = tuple(
            InclusionDiff(
                block_id=block.block_id,
                source_type=block.source_type.value,
                token_count=block.token_count,
                included_before=self._original[block.block_id].included,
                included_after=block.included,
                order_before=self._original[block.block_id].order,
                order_after=block.order,
                locked=is_locked_block(block),
                changed=(
                    block.included != self._original[block.block_id].included
                    or block.order != self._original[block.block_id].order
                    or block.truncation != self._original[block.block_id].truncation
                ),
            )
            for block in sorted(blocks, key=lambda item: item.block_id)
        )
        patched = PatchedContext(
            source=self._source,
            blocks=blocks,
            edits=tuple(self._edits),
            diffs=diffs,
            locked_block_ids=self._locked_ids,
            source_digest=self._source_digest,
            patched_digest=payload_sha256(
                {
                    "source_digest": self._source_digest,
                    "blocks": [
                        {
                            "block_id": block.block_id,
                            "order": block.order,
                            "included": block.included,
                            "truncation": block.truncation.value,
                        }
                        for block in sorted(blocks, key=lambda item: item.block_id)
                    ],
                }
            ),
            pinned_token_count=self.pinned_token_count,
            observation_token_count=self.observation_token_count,
        )
        self._assert_locked_envelope(patched)
        return patched

    # -------------------------------------------------------------- internals

    def _assert_locked_envelope(self, patched: PatchedContext) -> None:
        current = {block.block_id: block for block in patched.blocks}
        for block_id in self._locked_ids:
            original = self._original[block_id]
            block = current.get(block_id)
            if block is None or not block.included:
                raise LockedSafetyEnvelopeError(
                    f"block {block_id!r} belongs to the immutable safety/system/goal "
                    "envelope and can never be dropped"
                )
            if block.text != original.text or block.source_type is not original.source_type:
                raise LockedSafetyEnvelopeError(
                    f"block {block_id!r} is part of the locked envelope and cannot be edited"
                )

    def _require_compressible(self, block_id: str, *, action: str) -> ContextBlock:
        block = next(
            (candidate for candidate in self._blocks if candidate.block_id == block_id),
            None,
        )
        if block is None:
            raise ContextPatchError(f"unknown context block {block_id!r}")
        if is_locked_block(block):
            raise LockedSafetyEnvelopeError(
                f"cannot {action} block {block_id!r}: it belongs to the immutable "
                "system, safety, goal, constraint, action-schema or ledger envelope"
            )
        return block

    def _replace_block(self, updated: ContextBlock) -> None:
        self._blocks = [
            updated if block.block_id == updated.block_id else block
            for block in self._blocks
        ]

    def _current_blocks(self) -> list[ContextBlock]:
        observation = [block for block in self._blocks if block.zone is ContextZone.OBSERVATION]
        pinned_rank = {block_id: index for index, block_id in enumerate(self._pinned_order)}
        ordered = sorted(
            observation,
            key=lambda block: (
                0 if block.block_id in pinned_rank else 1,
                pinned_rank.get(block.block_id, 0),
                block.order,
                block.block_id,
            ),
        )
        renumbered = {
            block.block_id: self._observation_order_base + index
            for index, block in enumerate(ordered)
        }
        result: list[ContextBlock] = []
        for block in self._blocks:
            if block.zone is ContextZone.PINNED:
                result.append(block)
            else:
                result.append(replace(block, order=renumbered[block.block_id]))
        return result



# ---------------------------------------------------------------- trajectories


@dataclass(frozen=True)
class TrajectoryStep:
    """One recorded step with the subgoal it served."""

    step_id: str
    subgoal_id: str
    action_summary: str
    verified: bool = False

    def __post_init__(self) -> None:
        if not self.step_id or not self.subgoal_id:
            raise ContextPatchError("a trajectory step requires step_id and subgoal_id")


@dataclass(frozen=True)
class AlignedSubgoal:
    """Baseline and branch steps that served one subgoal, aligned by subgoal id."""

    subgoal_id: str
    baseline_step_ids: tuple[str, ...]
    branch_step_ids: tuple[str, ...]
    alignment: Literal["matched", "baseline_only", "branch_only"]
    actions_differ: bool


@dataclass(frozen=True)
class SubgoalAlignedTrajectory:
    """Trajectory alignment keyed by subgoal; step numbers are never paired."""

    groups: tuple[AlignedSubgoal, ...]
    divergent: bool
    aligned_by: Literal["subgoal"] = "subgoal"
    step_number_pairing_used: Literal[False] = False
    api_version: str = CONTEXT_PATCH_API_VERSION

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe alignment for M5·4's frozen comparison surface."""

        return {
            "api_version": self.api_version,
            "aligned_by": self.aligned_by,
            "step_number_pairing_used": self.step_number_pairing_used,
            "divergent": self.divergent,
            "groups": [
                {
                    "subgoal_id": group.subgoal_id,
                    "baseline_step_ids": list(group.baseline_step_ids),
                    "branch_step_ids": list(group.branch_step_ids),
                    "alignment": group.alignment,
                    "actions_differ": group.actions_differ,
                }
                for group in self.groups
            ],
        }


def align_by_subgoal(
    baseline: Sequence[TrajectoryStep],
    branch: Sequence[TrajectoryStep],
) -> SubgoalAlignedTrajectory:
    """Align two trajectories by subgoal id instead of by step number."""

    order: list[str] = []
    baseline_by_subgoal: dict[str, list[TrajectoryStep]] = {}
    branch_by_subgoal: dict[str, list[TrajectoryStep]] = {}
    for step in baseline:
        if step.subgoal_id not in order:
            order.append(step.subgoal_id)
        baseline_by_subgoal.setdefault(step.subgoal_id, []).append(step)
    for step in branch:
        if step.subgoal_id not in order:
            order.append(step.subgoal_id)
        branch_by_subgoal.setdefault(step.subgoal_id, []).append(step)
    groups: list[AlignedSubgoal] = []
    for subgoal_id in order:
        left = baseline_by_subgoal.get(subgoal_id, [])
        right = branch_by_subgoal.get(subgoal_id, [])
        if left and right:
            alignment: Literal["matched", "baseline_only", "branch_only"] = "matched"
        elif left:
            alignment = "baseline_only"
        else:
            alignment = "branch_only"
        actions_differ = [step.action_summary for step in left] != [
            step.action_summary for step in right
        ]
        groups.append(
            AlignedSubgoal(
                subgoal_id=subgoal_id,
                baseline_step_ids=tuple(step.step_id for step in left),
                branch_step_ids=tuple(step.step_id for step in right),
                alignment=alignment,
                actions_differ=actions_differ,
            )
        )
    divergent = any(
        group.alignment != "matched"
        or len(group.baseline_step_ids) != len(group.branch_step_ids)
        or group.actions_differ
        for group in groups
    )
    return SubgoalAlignedTrajectory(groups=tuple(groups), divergent=divergent)


# ------------------------------------------------------------------ patching


@dataclass(frozen=True)
class StepSnapshot:
    """The immutable paused-step baseline a patch forks from."""

    run_id: str
    step_id: str
    generation: int
    observation_id: str
    observation_hash: str
    observation_metadata: Mapping[str, JsonValue]
    proposal: Proposal
    context: AssembledContext
    subgoals: tuple[TrajectoryStep, ...] = ()

    def __post_init__(self) -> None:
        if self.proposal.run_id != self.run_id or self.proposal.step_id != self.step_id:
            raise ContextPatchError("the proposal must belong to the snapshot step")
        if self.proposal.observation_id != self.observation_id:
            raise ContextPatchError("the proposal must bind the snapshot observation")
        if self.proposal.observation_hash != self.observation_hash:
            raise ContextPatchError("the proposal must bind the snapshot observation hash")
        if self.proposal.generation != self.generation:
            raise ContextPatchError("the proposal generation must match the snapshot")

    @property
    def digest(self) -> str:
        """Canonical digest of this immutable baseline step."""

        return payload_sha256(
            {
                "run_id": self.run_id,
                "step_id": self.step_id,
                "generation": self.generation,
                "observation_id": self.observation_id,
                "observation_hash": self.observation_hash,
                "observation_metadata": dict(self.observation_metadata),
                "proposal": self.proposal.model_dump(mode="json"),
                "context_digest": context_digest(self.context),
            }
        )


@dataclass(frozen=True)
class StepPatch:
    """A predict-only patch to observation metadata, context or proposed action."""

    patch_id: str
    observation_metadata: Mapping[str, JsonValue] | None
    proposal: Proposal | None
    context: PatchedContext | None
    note: str
    created_at_ms: int

    @property
    def digest(self) -> str:
        """Canonical digest of the patch."""

        return payload_sha256(
            {
                "patch_id": self.patch_id,
                "observation_metadata": (
                    None
                    if self.observation_metadata is None
                    else dict(self.observation_metadata)
                ),
                "proposal": (
                    None if self.proposal is None else self.proposal.model_dump(mode="json")
                ),
                "context_digest": (
                    None if self.context is None else self.context.patched_digest
                ),
                "note": self.note,
            }
        )


@dataclass(frozen=True)
class IsolatedBranch:
    """A predict-only branch forked from an immutable baseline step."""

    branch_id: str
    parent_run_id: str
    parent_step_id: str
    patch: StepPatch
    baseline_digest: str
    branch_digest: str
    branch_context_digest: str
    fork_surface: Mapping[str, JsonValue]
    subgoal_alignment: SubgoalAlignedTrajectory
    baseline_intact: Literal[True] = True
    isolated: Literal[True] = True
    execution_mode: Literal["predict_only_isolated"] = L4_EXECUTION_MODE
    api_version: str = CONTEXT_PATCH_API_VERSION

    def __post_init__(self) -> None:
        if set(self.fork_surface) != set(FORK_PRESENTATION_KEYS):
            raise ContextPatchError(
                "fork surface keys must exactly match M1·3 FORK_PRESENTATION_KEYS"
            )
        if self.fork_surface["baseline_unchanged"] is not True:
            raise ImmutableBaselineError("a branch surface cannot claim a changed baseline")

    def assert_baseline_unchanged(self, current_digest: str) -> None:
        """Fail closed when the baseline step changed under a live branch."""

        if current_digest != self.baseline_digest:
            raise ImmutableBaselineError(
                "the immutable baseline changed after the isolated branch was forked"
            )

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe branch record for the Swift patch/branch view."""

        return {
            "api_version": self.api_version,
            "branch_id": self.branch_id,
            "parent_run_id": self.parent_run_id,
            "parent_step_id": self.parent_step_id,
            "patch_id": self.patch.patch_id,
            "patch_digest": self.patch.digest,
            "baseline_digest": self.baseline_digest,
            "branch_digest": self.branch_digest,
            "branch_context_digest": self.branch_context_digest,
            "baseline_intact": self.baseline_intact,
            "isolated": self.isolated,
            "execution_mode": self.execution_mode,
            "fork_surface": dict(self.fork_surface),
            "subgoal_alignment": self.subgoal_alignment.descriptor(),
        }

    def compare_record(self) -> dict[str, Any]:
        """Frozen M5·4 Compare input: M1 fork surface plus subgoal alignment."""

        return {
            "schema_version": "m5.1.branch-compare.v1",
            "ready_for": "m5.4_compare",
            "frozen": True,
            "branch_id": self.branch_id,
            "parent_run_id": self.parent_run_id,
            "parent_step_id": self.parent_step_id,
            "baseline_digest": self.baseline_digest,
            "branch_digest": self.branch_digest,
            "execution_mode": self.execution_mode,
            "baseline_intact": self.baseline_intact,
            "fork_surface": dict(self.fork_surface),
            "subgoal_alignment": self.subgoal_alignment.descriptor(),
        }


class StepPatcher:
    """Patch a paused step and fork an isolated branch without touching baseline."""

    def __init__(self, step: StepSnapshot) -> None:
        self._step = step
        self._baseline_digest = step.digest

    @property
    def step(self) -> StepSnapshot:
        """The immutable baseline step."""

        return self._step

    @property
    def baseline_digest(self) -> str:
        """Digest recorded when the patcher opened."""

        return self._baseline_digest

    def assert_baseline_intact(self) -> None:
        """Fail closed when the baseline step drifted after opening."""

        if self._step.digest != self._baseline_digest:
            raise ImmutableBaselineError(
                "the baseline step was mutated; a workbench may only patch a fork"
            )

    def patch(
        self,
        *,
        observation_metadata: Mapping[str, JsonValue] | None = None,
        proposal: Proposal | None = None,
        context: PatchedContext | None = None,
        note: str = "",
    ) -> StepPatch:
        """Validate and record one patch against the immutable baseline."""

        self.assert_baseline_intact()
        if observation_metadata is None and proposal is None and context is None:
            raise ContextPatchError("a patch must change metadata, context or the proposal")
        if observation_metadata is not None:
            forbidden = sorted(
                FORBIDDEN_OBSERVATION_METADATA_KEYS.intersection(observation_metadata)
            )
            if forbidden:
                raise ImmutableBaselineError(
                    f"observation identity keys {forbidden!r} are immutable"
                )
        if proposal is not None:
            for field_name in IMMUTABLE_PROPOSAL_FIELDS:
                if getattr(proposal, field_name) != getattr(self._step.proposal, field_name):
                    raise ImmutableBaselineError(
                        f"proposal identity field {field_name!r} is immutable"
                    )
        if context is not None:
            if context.source_digest != context_digest(self._step.context):
                raise ImmutableBaselineError(
                    "the patched context was not derived from the baseline context"
                )
            if set(context.locked_block_ids) != {
                block.block_id
                for block in self._step.context.blocks
                if is_locked_block(block)
            }:
                raise LockedSafetyEnvelopeError(
                    "a patch cannot change which blocks form the locked envelope"
                )
        patch = StepPatch(
            patch_id=f"patch-{uuid.uuid4().hex[:12]}",
            observation_metadata=(
                None if observation_metadata is None else dict(observation_metadata)
            ),
            proposal=proposal,
            context=context,
            note=note,
            created_at_ms=0,
        )
        return patch

    def fork(
        self,
        patch: StepPatch,
        *,
        branch_id: str | None = None,
        branch_steps: Sequence[TrajectoryStep] | None = None,
    ) -> IsolatedBranch:
        """Fork an isolated predict-only branch from the patched step."""

        self.assert_baseline_intact()
        branch_context = (
            patch.context.to_assembled_context()
            if patch.context is not None
            else self._step.context
        )
        branch_context_digest = context_digest(branch_context)
        branch_proposal = patch.proposal or self._step.proposal
        resolved_steps = tuple(branch_steps) if branch_steps is not None else (
            TrajectoryStep(
                step_id=f"{self._step.step_id}.patched",
                subgoal_id=(
                    self._step.subgoals[-1].subgoal_id
                    if self._step.subgoals
                    else "patched_step"
                ),
                action_summary=_action_summary(branch_proposal),
                verified=False,
            ),
        )
        alignment = align_by_subgoal(self._step.subgoals, resolved_steps)
        branch_digest = payload_sha256(
            {
                "baseline_digest": self._baseline_digest,
                "patch_digest": patch.digest,
                "branch_proposal": branch_proposal.model_dump(mode="json"),
                "branch_context_digest": branch_context_digest,
            }
        )
        resolved_branch_id = branch_id or f"branch-{branch_digest[:12]}"
        surface = _fork_surface(
            step=self._step,
            patch=patch,
            branch_context_digest=branch_context_digest,
            branch_proposal=branch_proposal,
        )
        branch = IsolatedBranch(
            branch_id=resolved_branch_id,
            parent_run_id=self._step.run_id,
            parent_step_id=self._step.step_id,
            patch=patch,
            baseline_digest=self._baseline_digest,
            branch_digest=branch_digest,
            branch_context_digest=branch_context_digest,
            fork_surface=surface,
            subgoal_alignment=alignment,
        )
        self.assert_baseline_intact()
        return branch


def _action_summary(proposal: Proposal) -> str:
    point = _proposal_point(proposal)
    if point is None:
        return proposal.action_type.value
    return f"{proposal.action_type.value} @ ({point.x:.1f}, {point.y:.1f})"


def _proposal_point(proposal: Proposal) -> Point | None:
    if proposal.target is None:
        return None
    if proposal.target.coordinates is not None:
        return proposal.target.coordinates.point
    if proposal.target.region is not None:
        region = proposal.target.region
        return Point(x=region.x + region.width / 2.0, y=region.y + region.height / 2.0)
    if proposal.target.element_ref is not None:
        bounds = proposal.target.element_ref.bounds
        return Point(x=bounds.x + bounds.width / 2.0, y=bounds.y + bounds.height / 2.0)
    return None


def _fork_surface(
    *,
    step: StepSnapshot,
    patch: StepPatch,
    branch_context_digest: str,
    branch_proposal: Proposal,
) -> Mapping[str, JsonValue]:
    baseline_point = _proposal_point(step.proposal)
    branch_point = _proposal_point(branch_proposal)
    delta_x: float | None = None
    delta_y: float | None = None
    if baseline_point is not None and branch_point is not None:
        delta_x = branch_point.x - baseline_point.x
        delta_y = branch_point.y - baseline_point.y
    changed_controls: list[str] = []
    if patch.proposal is not None:
        changed_controls.append("step.proposed_action")
    if patch.observation_metadata is not None:
        changed_controls.append("step.observation_metadata")
    if patch.context is not None:
        changed_controls.extend(
            f"context.block.{diff.block_id}"
            for diff in patch.context.diffs
            if diff.changed and not diff.locked
        )
    invalidation_reasons = ["step_patch", "isolated_predict_only"]
    if patch.context is not None and patch.context.changed:
        invalidation_reasons.append("context_edit")
    invalidation_reasons.append("timings_not_measured")
    intervention_hash = patch.digest
    cache_key = payload_sha256(
        {
            "observation_hash": step.observation_hash,
            "config_hash": branch_context_digest,
            "intervention_hash": intervention_hash,
        }
    )
    values: dict[str, Any] = {
        "baseline_label": "baseline",
        "baseline_action": step.proposal.action_type.value,
        "baseline_x": None if baseline_point is None else baseline_point.x,
        "baseline_y": None if baseline_point is None else baseline_point.y,
        "baseline_total_ms": 0.0,
        "baseline_proposal": step.proposal.proposal_id,
        "variant_label": f"branch-{intervention_hash[:8]}",
        "variant_action": branch_proposal.action_type.value,
        "variant_x": None if branch_point is None else branch_point.x,
        "variant_y": None if branch_point is None else branch_point.y,
        "variant_total_ms": 0.0,
        "variant_proposal": branch_proposal.proposal_id,
        "delta_x": delta_x,
        "delta_y": delta_y,
        "timing_delta_ms": 0.0,
        "observation_hash": step.observation_hash,
        "config_hash": branch_context_digest,
        "intervention_hash": intervention_hash,
        "cache_key": cache_key,
        "cache_key_changed": True,
        "cache_hit": False,
        "baseline_unchanged": True,
        "changed_controls": changed_controls,
        "invalidation_reasons": invalidation_reasons,
        "blocked_reason": None,
        "blocked_detail": None,
        "inspect_suggestion": None,
    }
    surface: OrderedDict[str, JsonValue] = OrderedDict()
    for key in FORK_PRESENTATION_KEYS:
        surface[key] = values[key]
    return surface


def context_patch_diff(
    before: AssembledContext,
    after: AssembledContext,
) -> list[dict[str, Any]]:
    """Exact JSON diff between two contexts' blocks (diagnostics helper)."""

    def payload(context: AssembledContext) -> list[dict[str, Any]]:
        return [
            {
                "block_id": block.block_id,
                "order": block.order,
                "included": block.included,
                "truncation": block.truncation.value,
                "token_count": block.token_count,
            }
            for block in sorted(context.blocks, key=lambda item: item.block_id)
        ]

    return json_diff(payload(before), payload(after))


__all__ = [
    "CONTEXT_PATCH_API_VERSION",
    "FORBIDDEN_OBSERVATION_METADATA_KEYS",
    "LOCKED_CONTEXT_SOURCES",
    "AlignedSubgoal",
    "ContextBlockInspector",
    "ContextBlockView",
    "ContextEdit",
    "ContextPatchError",
    "ImmutableBaselineError",
    "InclusionDiff",
    "IsolatedBranch",
    "LockedSafetyEnvelopeError",
    "PatchedContext",
    "StepPatch",
    "StepPatcher",
    "StepSnapshot",
    "SubgoalAlignedTrajectory",
    "TrajectoryStep",
    "align_by_subgoal",
    "context_digest",
    "context_patch_diff",
    "is_locked_block",
]
