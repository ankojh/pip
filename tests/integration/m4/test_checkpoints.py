"""Fault-injection and crash-safe checkpoint/reconciliation tests (M4·2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pytest
from m4_support import OperatorRig, build_rig, run_until_crash, step_with_sync

from pip_core.operator.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointBudget,
    CheckpointError,
    CheckpointIntegrityError,
    CheckpointKind,
    CheckpointManager,
    CheckpointRecorder,
    CheckpointScope,
    CrashPoint,
    DispatchPhase,
    DuplicateUnresolvedActionError,
    PendingActionRecord,
    ResumeConfirmationError,
    ResumeRejectedError,
    SimulatedEngineCrash,
    TargetIdentity,
    build_resume_confirmation,
    verify_target_identity,
)
from pip_core.operator.controller import OperatorState, RunMode
from pip_core.operator.protocols import (
    FocusSnapshot,
    WorldObservation,
    WorldScopeSnapshot,
    WorldStepResult,
)
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionType,
    Proposal,
    ProposalTarget,
    Region,
)
from pip_core.store import EvidenceStore, RunRecord
from pip_eval.splits import SplitManager, SplitName
from pip_eval.suites.phase1_release import (
    PixelReferencePolicy,
    build_phase1_tasks,
)
from pip_eval.worlds import SyntheticWorld


def _dev_form_task():
    manager = SplitManager(release_families=(), seed=0)
    return manager.generate(SplitName.DEV_FAILURE_POOL, "tmpl-form-a", seed=1)


def _pixel_task():
    built = build_phase1_tasks()[0]
    return built.task


def _pixel_policy(task):
    return PixelReferencePolicy(
        goal_text=task.ground_truth.goal_text,
        success_description=task.ground_truth.success_description,
    )


def _open_reconciled(
    rig: OperatorRig,
):
    store = EvidenceStore(rig.db_path)
    manager = CheckpointManager(rig.checkpoint_dir, store=store)
    fresh_adapter = type(rig.adapter)(rig.world)
    summary = manager.reconcile_on_restart(
        rig.world.run_id,
        world=fresh_adapter,
        generation=rig.controller.generation + 1,
        store=store,
    )
    return store, manager, fresh_adapter, summary


def test_checkpoint_fields_atomic_write_milestones_and_store_mirror(tmp_path: Path) -> None:
    task = _dev_form_task()
    rig = build_rig(
        task,
        checkpoint_dir=tmp_path / "checkpoints",
        db_path=tmp_path / "store.sqlite3",
    )
    crash = run_until_crash(rig)
    assert crash is None
    rig.recorder.sync()
    assert rig.controller.state is OperatorState.COMPLETE
    history = rig.manager.history(rig.world.run_id)
    assert len(history) >= 3
    assert [item.checkpoint_seq for item in history] == list(
        range(1, len(history) + 1)
    )
    required = {
        "run_id",
        "checkpoint_seq",
        "generation",
        "operator_state",
        "verified_ledger_entries",
        "remaining_budget",
        "active_scope",
        "last_observation_hash",
        "last_geometry_epoch",
        "last_window_id",
        "in_flight_dispatch_id",
        "dispatch_phase",
        "integrity_digest",
    }
    latest_path = next(rig.checkpoint_dir.glob("checkpoint-*.json"))
    latest_json = json.loads(latest_path.read_text(encoding="utf-8"))
    assert required <= set(latest_json)
    assert latest_json["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert latest_json["run_id"] == rig.world.run_id
    latest = rig.manager.load_latest(rig.world.run_id)
    assert latest is not None
    latest.verify_integrity()
    assert len(latest.verified_ledger_entries) >= 1
    assert latest.last_observation_hash is not None
    assert latest.last_geometry_epoch is not None
    assert latest.last_window_id == "window-main"
    assert latest.active_scope.scope_id == rig.scope.scope_id
    assert latest.remaining_budget.actions_remaining <= 23
    assert latest.dispatch_phase is DispatchPhase.NONE
    # No temp files survive an atomic write-fsync-rename.
    assert list(rig.checkpoint_dir.glob("*.tmp")) == []
    # A verified milestone checkpoint exists.
    assert any(
        item.kind is CheckpointKind.VERIFIED_MILESTONE for item in history
    )
    # A pre-consequential-action checkpoint exists and precedes durable intent.
    pre_action = [
        item
        for item in history
        if item.kind is CheckpointKind.PRE_CONSEQUENTIAL_ACTION
        and item.dispatch_phase is DispatchPhase.BEFORE_INTENT
    ]
    assert pre_action
    assert pre_action[0].pending_action is not None
    assert pre_action[0].in_flight_dispatch_id is None
    events = rig.store.events(rig.world.run_id)
    checkpoint_event_seqs = [
        event.seq
        for event in events
        if event.event_type.value == "config_applied"
        and event.payload.get("kind") == "checkpoint_saved"
        and event.payload.get("dispatch_phase") == "before_intent"
    ]
    intent_seqs = [
        event.seq
        for event in events
        if event.event_type.value == "dispatch_prepared"
        and event.payload.get("action_type") != "wait"
    ]
    assert checkpoint_event_seqs
    assert intent_seqs
    assert checkpoint_event_seqs[0] < intent_seqs[0]
    # Every checkpoint is mirrored durably into the evidence store.
    mirrored = [
        event
        for event in events
        if event.event_type.value == "config_applied"
        and event.payload.get("kind") == "checkpoint_saved"
    ]
    assert len(mirrored) == len(history)
    rig.store.close()

    # Reopened store still contains every mirrored checkpoint event.
    reopened = EvidenceStore(rig.db_path)
    try:
        persisted = [
            event
            for event in reopened.events(rig.world.run_id)
            if event.event_type.value == "config_applied"
            and event.payload.get("kind") == "checkpoint_saved"
        ]
        assert len(persisted) == len(history)
    finally:
        reopened.close()

    # Tampering with the checkpoint body fails its SHA-256 integrity digest.
    tampered_path = rig.manager._path_for(rig.world.run_id, history[-1].checkpoint_seq)
    data = json.loads(tampered_path.read_text(encoding="utf-8"))
    data["note"] = "tampered after the fact"
    tampered_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError):
        rig.manager.load_latest(rig.world.run_id)

    # A leftover temp file from an interrupted atomic write is ignored and cleaned.
    stale_temp = rig.checkpoint_dir / ".leftover.tmp"
    stale_temp.write_text("partial", encoding="utf-8")
    assert rig.manager.cleanup_temp_files() == 1
    assert not stale_temp.exists()


def test_step_mode_reloads_confirmed_progress_and_clean_milestone_resume(
    tmp_path: Path,
) -> None:
    task = _dev_form_task()
    rig = build_rig(
        task,
        checkpoint_dir=tmp_path / "checkpoints",
        db_path=tmp_path / "store.sqlite3",
        mode=RunMode.STEP,
    )
    # Two completed step-mode milestones (the reference policy's initial settles).
    step_with_sync(rig)
    step_with_sync(rig)
    assert len(rig.controller.ledger.verified_entries) >= 2
    confirmed_before = len(rig.controller.ledger.verified_entries)
    budget_before = rig.controller.budget_snapshot
    # Arm the next step to die immediately after the pre-action checkpoint but
    # before any durable dispatch intent is recorded.
    rig.injector.target = CrashPoint.BEFORE_DURABLE_INTENT
    with pytest.raises(SimulatedEngineCrash) as caught:
        rig.controller.step()
    assert caught.value.crash_point is CrashPoint.BEFORE_DURABLE_INTENT
    assert rig.controller.state is OperatorState.REVIEWING
    dispatched_before = list(rig.adapter.step_proposals)
    assert len(dispatched_before) == 2
    history = rig.manager.history(rig.world.run_id)
    latest = history[-1]
    assert latest.kind is CheckpointKind.PRE_CONSEQUENTIAL_ACTION
    assert latest.dispatch_phase is DispatchPhase.BEFORE_INTENT
    assert latest.operator_state is OperatorState.REVIEWING
    assert latest.in_flight_dispatch_id is None
    assert latest.pending_action is not None
    assert latest.pending_action.dispatch_id is None
    assert rig.store.unresolved_intents(rig.world.run_id) == []
    rig.store.close()

    store, manager, _fresh_adapter, summary = _open_reconciled(rig)
    try:
        assert len(summary.confirmed_ledger_entries) == confirmed_before
        assert summary.unresolved_actions == ()
        assert summary.unresolved_count == 0
        assert summary.clean_milestone_resume is True
        assert summary.target_window_drift is False
        assert summary.target_identity_match.matched is True
        assert summary.remaining_budget.actions_remaining == budget_before.actions_remaining
        assert summary.auto_replay_permitted is False
        assert summary.auto_resume_performed is False
        assert summary.requires_resume_confirmation is True
        assert len(summary.ledger().verified_entries) == confirmed_before
        assert "confirmed" in summary.render_l0()
        assert "no unresolved actions" in summary.render_l0()
        text = summary.render_l2()
        assert "Confirmed progress" in text
        assert "Unresolved actions (never auto-replayed)" in text
        assert "reobserve" in text and "confirm_resume" in text and "abort" in text
        confirmation = build_resume_confirmation(summary)
        decision = manager.validate_resume(summary, confirmation)
        assert decision.resumed is True
        assert decision.auto_replay_permitted is False
        assert decision.replay_blocked_dispatch_ids == ()
        assert decision.next_state is OperatorState.OBSERVING
        # No action was dispatched after the crash and confirmation validation.
        assert rig.adapter.step_proposals == dispatched_before
    finally:
        store.close()


@pytest.mark.parametrize("crash_point", list(CrashPoint))
def test_crash_injection_every_state_and_boundary_reconciles_without_duplicates(
    tmp_path: Path, crash_point: CrashPoint
) -> None:
    task = _pixel_task()
    rig = build_rig(
        task,
        checkpoint_dir=tmp_path / "checkpoints",
        db_path=tmp_path / "store.sqlite3",
        policy=_pixel_policy(task),
        crash_point=crash_point,
    )
    crash = run_until_crash(rig)
    assert crash is not None
    assert crash.crash_point is crash_point
    run_id = rig.world.run_id
    dispatched_before = list(rig.adapter.step_proposals)
    history = rig.manager.history(run_id)
    assert history
    latest = history[-1]
    expected_phase = {
        CrashPoint.OBSERVING: DispatchPhase.NONE,
        CrashPoint.REASONING: DispatchPhase.NONE,
        CrashPoint.REVIEWING: DispatchPhase.NONE,
        CrashPoint.BEFORE_DURABLE_INTENT: DispatchPhase.BEFORE_INTENT,
        CrashPoint.AFTER_INTENT_BEFORE_POST: DispatchPhase.AFTER_INTENT_BEFORE_POST,
        CrashPoint.EXECUTING: DispatchPhase.AFTER_INTENT_BEFORE_POST,
        CrashPoint.AFTER_POST_BEFORE_ACK: DispatchPhase.AFTER_POST_BEFORE_ACK,
        CrashPoint.VERIFYING: DispatchPhase.AFTER_POST_BEFORE_ACK,
        CrashPoint.AFTER_VERIFY_BEFORE_COMMIT: DispatchPhase.AFTER_VERIFY_BEFORE_COMMIT,
    }[crash_point]
    assert latest.dispatch_phase is expected_phase
    rig.store.close()

    store = EvidenceStore(rig.db_path)
    manager = CheckpointManager(rig.checkpoint_dir, store=store)
    fresh_adapter = type(rig.adapter)(rig.world)
    generation = rig.controller.generation + 1
    summary = manager.reconcile_on_restart(
        run_id, world=fresh_adapter, generation=generation, store=store
    )
    try:
        assert summary.run_id == run_id
        assert summary.checkpoint_seq == latest.checkpoint_seq
        assert summary.requires_resume_confirmation is True
        assert summary.auto_replay_permitted is False
        assert summary.auto_resume_performed is False
        assert summary.fresh_generation == generation
        assert summary.target_identity_match.matched is True
        assert summary.target_window_drift is False
        if crash_point in {
            CrashPoint.OBSERVING,
            CrashPoint.REASONING,
            CrashPoint.REVIEWING,
            CrashPoint.BEFORE_DURABLE_INTENT,
        }:
            assert summary.unresolved_actions == ()
            assert summary.clean_milestone_resume is True
            assert isinstance(summary, object)
        else:
            assert len(summary.unresolved_actions) >= 1
            assert summary.clean_milestone_resume is False
            action = summary.unresolved_actions[0]
            assert action.auto_replay_permitted is False
            assert action.requires_user_reconciliation is True
            assert action.dispatch_phase is expected_phase
            assert action.target_identity_matched is True
            if crash_point is CrashPoint.AFTER_VERIFY_BEFORE_COMMIT:
                assert action.outcome_verdict is not None
                assert summary.render_l2().count("stale target rejected") == 0
        assert "confirmed" in summary.render_l0()
        l2 = summary.render_l2()
        assert "Confirmed progress" in l2
        assert "never auto-replayed" in l2
        assert "confirm_resume" in l2 and "reobserve" in l2 and "abort" in l2
        # Mandatory fresh confirmation: rejected unless user_confirmed=True,
        # fresh observation hash, fresh generation and exact checkpoint seq.
        with pytest.raises(ResumeConfirmationError):
            build_resume_confirmation(summary, user_confirmed=False)
        valid = build_resume_confirmation(summary)
        with pytest.raises(ResumeRejectedError):
            manager.validate_resume(
                summary,
                valid.model_copy(update={"observation_hash": "0" * 64}),
            )
        with pytest.raises(ResumeRejectedError):
            manager.validate_resume(
                summary,
                valid.model_copy(update={"generation": generation + 1}),
            )
        with pytest.raises(ResumeRejectedError):
            manager.validate_resume(
                summary,
                valid.model_copy(update={"checkpoint_seq": summary.checkpoint_seq + 1}),
            )
        decision = manager.validate_resume(summary, valid)
        assert decision.resumed is True
        assert decision.auto_replay_permitted is False
        assert decision.reobserve_required is True
        assert decision.next_state is OperatorState.OBSERVING
        assert decision.replay_blocked_dispatch_ids == tuple(
            action.dispatch_id for action in summary.unresolved_actions
        )
        with pytest.raises(ResumeRejectedError):
            manager.validate_resume(summary, valid)
        # Reconcile/confirmation never silently re-ran the crashed action.
        assert rig.adapter.step_proposals == dispatched_before
        assert fresh_adapter.step_proposals == []
        if summary.unresolved_actions:
            blocked_id = summary.unresolved_actions[0].dispatch_id
            new_recorder = CheckpointRecorder(manager, run_id=run_id)
            new_recorder.block_dispatch_ids(decision)
            proposal = Proposal(
                proposal_id="prop-blocked",
                run_id=run_id,
                step_id="step-blocked",
                observation_id=summary.fresh_observation_id,
                observation_hash=summary.fresh_observation_hash,
                generation=generation,
                action_type=ActionType.CLICK,
                target=ProposalTarget(region=Region(x=1.0, y=1.0, width=10.0, height=10.0)),
                expected_visible_change="must never replay an unresolved action",
                rationale=AbsentField[str](
                    absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
                ),
            )
            with pytest.raises(DuplicateUnresolvedActionError):
                new_recorder.on_before_post(proposal, blocked_id, None)
        with pytest.raises(CheckpointError):
            manager.reconcile_on_restart(
                run_id,
                world=fresh_adapter,
                generation=generation - 1,
                store=store,
            )
    finally:
        store.close()


class _ShiftedWindowWorld:
    """World wrapper shifting fresh target identity window/display/epoch."""

    def __init__(
        self,
        inner: object,
        *,
        shift: Literal["window", "display", "epoch"],
        same_label: str | None = None,
    ) -> None:
        self._inner = inner
        self._shift = shift
        self._same_label = same_label
        self._last: object | None = None

    @property
    def run_id(self) -> str:
        return str(self._inner.run_id)  # type: ignore[attr-defined]

    def observe(self, channels=None, *, crop=None) -> WorldObservation:  # type: ignore[no-untyped-def]
        if channels is None:
            raw = self._inner.observe()  # type: ignore[attr-defined]
        else:
            raw = self._inner.observe(channels, crop=crop)  # type: ignore[attr-defined]
        self._last = raw
        observation = raw.observation
        if self._shift == "window":
            title = self._same_label or observation.windows[0].title
            windows = [
                window.model_copy(update={"window_id": "window-other"})
                for window in observation.windows
            ]
            windows[0] = windows[0].model_copy(update={"title": title})
            modified = observation.model_copy(
                update={
                    "scoped_window_id": "window-other",
                    "windows": windows,
                    "geometry_epoch": observation.geometry_epoch + 1,
                }
            )
        elif self._shift == "display":
            displays = [
                display.model_copy(update={"display_id": "display-other"})
                for display in observation.displays
            ]
            modified = observation.model_copy(
                update={
                    "active_display_id": "display-other",
                    "displays": displays,
                }
            )
        else:
            modified = observation.model_copy(
                update={"geometry_epoch": observation.geometry_epoch + 1}
            )
        return WorldObservation(
            observation=modified,
            observation_hash=raw.observation_hash,
            frame_bytes=raw.frame_bytes,
            ax_text=raw.ax_text,
            ocr_text=raw.ocr_text,
        )

    def step(self, proposal: Proposal, *, dispatch_id: str) -> WorldStepResult:
        return self._inner.step(proposal, dispatch_id=dispatch_id)  # type: ignore[attr-defined]

    def focus(self) -> FocusSnapshot:
        return self._inner.focus()  # type: ignore[attr-defined]

    def scope(self) -> WorldScopeSnapshot:
        return self._inner.scope()  # type: ignore[attr-defined]


@pytest.mark.parametrize("shift", ["window", "display", "epoch"])
def test_same_label_in_different_window_display_or_epoch_is_a_different_target(
    tmp_path: Path, shift: Literal["window", "display", "epoch"]
) -> None:
    task = _pixel_task()
    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    run_id = world.run_id
    store = EvidenceStore(tmp_path / "store.sqlite3")
    store.start_run(
        RunRecord(run_id=run_id, goal_id="goal-x", goal_summary="invented", created_at_ms=0)
    )
    manager = CheckpointManager(tmp_path / "checkpoints", store=store)
    label = task.spec.window_title
    pending = PendingActionRecord(
        step_id="step-0001",
        proposal_id="prop-0001",
        dispatch_id="dispatch-crashed",
        action_type=ActionType.CLICK,
        subgoal="click: submit the form",
        target=TargetIdentity(
            label=label,
            window_id="window-main",
            window_title=label,
            display_id="display-0",
            geometry_epoch=0,
        ),
    )
    saved = manager.save(
        run_id=run_id,
        generation=0,
        operator_state=OperatorState.EXECUTING,
        remaining_budget=CheckpointBudget(
            max_actions=20,
            actions_remaining=19,
            max_duration_ms=300_000,
            duration_remaining_ms=299_000,
        ),
        active_scope=CheckpointScope(
            scope_id="scope-x",
            allowed_display_ids=("display-0",),
            allowed_window_ids=("window-main",),
            active_display_id="display-0",
            scoped_window_id="window-main",
            window_title=label,
        ),
        last_observation_hash=None,
        last_geometry_epoch=0,
        last_window_id="window-main",
        last_display_id="display-0",
        in_flight_dispatch_id="dispatch-crashed",
        dispatch_phase=DispatchPhase.AFTER_POST_BEFORE_ACK,
        pending_action=pending,
        note="invented crash",
    )
    store.close()

    # A fresh observation whose same label lives in a different window/display/
    # geometry epoch must be rejected as a stale target.
    from m4_support import SyntheticBenchmarkWorld

    adapter = SyntheticBenchmarkWorld(world)
    shifted = _ShiftedWindowWorld(adapter, shift=shift, same_label=label)
    store2 = EvidenceStore(tmp_path / "store.sqlite3")
    manager2 = CheckpointManager(tmp_path / "checkpoints", store=store2)
    summary = manager2.reconcile_on_restart(
        run_id, world=shifted, generation=1, store=store2  # type: ignore[arg-type]
    )
    try:
        assert summary.checkpoint_seq == saved.checkpoint_seq
        assert summary.target_window_drift is True
        assert summary.target_identity_match.stale_target_rejected is True
        assert summary.target_identity_match.matched is False
        if shift == "window":
            assert summary.target_identity_match.window_changed is True
            assert summary.target_identity_match.same_label_seen is True
            assert "window-other" in summary.target_identity_match.same_label_window_ids
            assert "same label" in summary.target_identity_match.reason
        elif shift == "display":
            assert summary.target_identity_match.display_changed is True
        else:
            assert summary.target_identity_match.geometry_epoch_changed is True
        assert summary.target_drift_warning is not None
        assert summary.clean_milestone_resume is False
        assert len(summary.unresolved_actions) == 1
        action = summary.unresolved_actions[0]
        assert action.dispatch_id == "dispatch-crashed"
        assert action.target_identity_matched is False
        assert action.target_mismatch_reason is not None
        l2 = summary.render_l2()
        assert "stale target rejected" in l2
        assert "Warning:" in l2
        assert "target" in summary.render_l0()
        # Fresh confirmation is still required and still blocks the unresolved id.
        confirmation = build_resume_confirmation(summary)
        decision = manager2.validate_resume(summary, confirmation)
        assert decision.resumed is True
        assert decision.auto_replay_permitted is False
        assert decision.replay_blocked_dispatch_ids == ("dispatch-crashed",)
    finally:
        store2.close()


def test_confirm_resume_persists_blocked_dispatch_ids_without_manual_registration(
    tmp_path: Path,
) -> None:
    from m4_support import SyntheticBenchmarkWorld

    task = _pixel_task()
    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    run_id = world.run_id
    manager = CheckpointManager(tmp_path / "checkpoints")
    pending = PendingActionRecord(
        step_id="step-0001",
        proposal_id="prop-0001",
        dispatch_id="dispatch-crashed",
        action_type=ActionType.CLICK,
        subgoal="click: submit the form",
        target=TargetIdentity(
            label=task.spec.window_title,
            window_id="window-main",
            window_title=task.spec.window_title,
            display_id="display-0",
            geometry_epoch=0,
        ),
    )
    manager.save(
        run_id=run_id,
        generation=0,
        operator_state=OperatorState.EXECUTING,
        remaining_budget=CheckpointBudget(
            max_actions=20,
            actions_remaining=19,
            max_duration_ms=300_000,
            duration_remaining_ms=299_000,
        ),
        active_scope=CheckpointScope(
            scope_id="scope-x",
            allowed_display_ids=("display-0",),
            allowed_window_ids=("window-main",),
            active_display_id="display-0",
            scoped_window_id="window-main",
            window_title=task.spec.window_title,
        ),
        last_observation_hash=None,
        last_geometry_epoch=0,
        last_window_id="window-main",
        last_display_id="display-0",
        in_flight_dispatch_id="dispatch-crashed",
        dispatch_phase=DispatchPhase.AFTER_POST_BEFORE_ACK,
        pending_action=pending,
        note="invented unresolved crash",
    )
    summary = manager.reconcile_on_restart(
        run_id,
        world=SyntheticBenchmarkWorld(world),
        generation=1,
    )
    assert [action.dispatch_id for action in summary.unresolved_actions] == [
        "dispatch-crashed"
    ]
    confirmation = build_resume_confirmation(summary)
    decision = manager.confirm_resume(summary, confirmation)
    assert decision.replay_blocked_dispatch_ids == ("dispatch-crashed",)

    proposal = Proposal(
        proposal_id="prop-blocked",
        run_id=run_id,
        step_id="step-blocked",
        observation_id=summary.fresh_observation_id,
        observation_hash=summary.fresh_observation_hash,
        generation=summary.fresh_generation,
        action_type=ActionType.CLICK,
        target=ProposalTarget(
            region=Region(x=1.0, y=1.0, width=10.0, height=10.0)
        ),
        expected_visible_change="must never replay an unresolved action",
        rationale=AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
        ),
    )
    # Current instance blocks replay without a manual block_dispatch_ids call.
    current_recorder = CheckpointRecorder(manager, run_id=run_id)
    with pytest.raises(DuplicateUnresolvedActionError):
        current_recorder.on_before_post(proposal, "dispatch-crashed", None)

    # A freshly reloaded manager/recorder after restart also blocks replay.
    fresh_manager = CheckpointManager(tmp_path / "checkpoints")
    fresh_summary = fresh_manager.reconcile_on_restart(
        run_id,
        world=SyntheticBenchmarkWorld(world),
        generation=2,
    )
    assert fresh_summary.unresolved_actions
    fresh_recorder = CheckpointRecorder(fresh_manager, run_id=run_id)
    with pytest.raises(DuplicateUnresolvedActionError):
        fresh_recorder.on_before_post(proposal, "dispatch-crashed", None)


def test_target_identity_shift_rejects_even_when_label_matches() -> None:
    task = _pixel_task()
    world = SyntheticWorld(task.spec)
    raw = world.reset(task.seed)
    from m4_support import SyntheticBenchmarkWorld

    adapter = SyntheticBenchmarkWorld(world)
    fresh = adapter.observe()
    prior = TargetIdentity(
        label=task.spec.window_title,
        window_id="window-main",
        display_id="display-0",
        geometry_epoch=raw.observation.geometry_epoch,
    )
    match = verify_target_identity(prior, fresh)
    assert match.matched is True
    shifted = _ShiftedWindowWorld(adapter, shift="window", same_label=task.spec.window_title)
    bad = verify_target_identity(prior, shifted.observe())  # type: ignore[arg-type]
    assert bad.matched is False
    assert bad.stale_target_rejected is True
    assert bad.same_label_seen is True
    assert "same label" in bad.reason
