"""Eight-stage isolated hook lab: diffs, policy gate and independent evaluator."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from agent_support import (
    make_evidence_store,
    make_frozen_step_input,
    make_outcome,
    make_policy_decision,
    make_proposal,
)

from pip_core.hooks.bus import HookResponse
from pip_core.hooks.hashing import payload_sha256
from pip_core.schemas import EventType, HookStage, OutcomeVerdict
from pip_core.store import EvidenceStore
from pip_workbenches.agent.hooks_lab import (
    STAGE_ORDER,
    FrozenStepInput,
    GateAuthorityError,
    HookLab,
    HookLabRegistrationError,
    IsolatedFork,
)


def _independent_evaluator(payload: Any) -> OutcomeVerdict:
    return OutcomeVerdict(str(payload["verdict"]))


def _lab(tmp_path: Path) -> tuple[HookLab, EvidenceStore, FrozenStepInput]:
    frozen = make_frozen_step_input()
    store = make_evidence_store(tmp_path, run_id=frozen.run_id)
    lab = HookLab(
        store=store,
        frozen_input=frozen,
        policy_evaluator=make_policy_decision,
        independent_evaluator=_independent_evaluator,
    )
    return lab, store, frozen


def _mapping(payload: object) -> dict[str, Any]:
    assert isinstance(payload, dict)
    import copy

    return copy.deepcopy(payload)


def _deferred_frozen() -> FrozenStepInput:
    base = make_frozen_step_input()
    proposal = make_proposal(
        x=700.0,
        y=700.0,
        run_id=base.run_id,
        step_id=base.step_id,
        generation=base.generation,
    )
    return replace(
        base,
        proposal=proposal,
        policy_decision=make_policy_decision(proposal),
        outcome=make_outcome(proposal),
    )


def test_all_eight_stages_run_and_read_only_taps_record_no_mutation(
    tmp_path: Path,
) -> None:
    lab, store, frozen = _lab(tmp_path)
    seen: list[HookStage] = []

    for stage in STAGE_ORDER:
        def handler(context: Any, *, stage: HookStage = stage) -> HookResponse:
            seen.append(stage)
            assert context.stage is stage
            return HookResponse(diff_summary={"tap": stage.value})

        lab.attach_tap(stage=stage, hook_id=f"workbench.tap.{stage.value}", handler=handler)

    run = lab.run()
    assert [outcome.stage for outcome in run.stage_outcomes] == list(STAGE_ORDER)
    assert seen == list(STAGE_ORDER)
    assert run.mutated_stages == ()
    assert run.prediction_changed is False
    assert run.baseline_intact is True
    assert run.baseline_digest == lab.fork.baseline_digest
    assert run.execution_mode == "predict_only_isolated"
    assert run.rejected_hook_ids == ()
    assert run.review_authority == "immutable_policy_gate"
    assert run.verify_authority == "independent_evaluator"
    assert run.evidence_event_count == 16  # one stage summary + one invocation per stage
    events = store.events(frozen.run_id)
    assert sum(1 for event in events if event.event_type is EventType.CONFIG_APPLIED) == 8
    assert sum(1 for event in events if event.event_type is EventType.HOOK_INVOKED) == 8
    assert all(
        event.payload["execution_mode"] == "predict_only_isolated"
        for event in events
        if event.event_type is EventType.CONFIG_APPLIED
    )


def test_on_context_mutation_changes_only_the_isolated_prediction_and_records_diffs(
    tmp_path: Path,
) -> None:
    lab, store, frozen = _lab(tmp_path)
    dropped_id = frozen.context.observation_blocks[0].block_id
    baseline_hash = lab.fork.baseline_hash(HookStage.ON_CONTEXT)

    def handler(context: Any) -> HookResponse:
        payload = _mapping(context.payload)
        payload["included_block_ids"] = [
            block_id
            for block_id in payload["included_block_ids"]
            if block_id != dropped_id
        ]
        for block in payload["blocks"]:
            if block["block_id"] == dropped_id:
                block["included"] = False
                block["truncation"] = "dropped"
        return HookResponse(payload=payload, diff_summary={"note": "drop first screen block"})

    lab.attach_middleware(
        stage=HookStage.ON_CONTEXT,
        hook_id="workbench.context.drop_first_screen",
        handler=handler,
    )
    run = lab.run()
    outcome = run.outcome(HookStage.ON_CONTEXT)
    assert outcome.mutated is True
    assert outcome.changed_from_baseline is True
    assert dropped_id not in run.isolated_prediction.included_block_ids
    assert dropped_id in run.baseline_prediction.included_block_ids
    assert run.prediction_changed is True
    assert run.baseline_intact is True
    assert lab.fork.baseline_hash(HookStage.ON_CONTEXT) == baseline_hash
    assert lab.fork.intact() is True

    events = store.events(frozen.run_id)
    stage_event = next(
        event
        for event in events
        if event.event_type is EventType.CONFIG_APPLIED
        and event.payload["stage"] == HookStage.ON_CONTEXT.value
    )
    assert stage_event.payload["mutated"] is True
    assert stage_event.payload["before_hash"] != stage_event.payload["after_hash"]
    exact_diff = stage_event.payload["exact_diff"]
    assert isinstance(exact_diff, list) and exact_diff
    changed_paths = [str(change["path"]) for change in exact_diff]
    assert any("included" in path for path in changed_paths)
    assert any("truncation" in path for path in changed_paths)
    assert any(change.get("value") is False for change in exact_diff)
    assert stage_event.payload["applied_hook_ids"] == [
        "workbench.context.drop_first_screen"
    ]
    invocation = next(
        event
        for event in events
        if event.event_type is EventType.HOOK_INVOKED
        and event.payload["hook_id"] == "workbench.context.drop_first_screen"
    )
    assert len(invocation.payload["before_hash"]) == 64
    assert len(invocation.payload["after_hash"]) == 64
    assert invocation.payload["after_hash"] != invocation.payload["before_hash"]
    assert invocation.payload["mutated"] is True
    assert invocation.payload["result_authority"] == "none"


def test_on_observe_mutation_records_diff_without_touching_the_fork(
    tmp_path: Path,
) -> None:
    lab, store, frozen = _lab(tmp_path)
    baseline_payload = lab.fork.baseline_payload(HookStage.ON_OBSERVE)
    assert isinstance(baseline_payload, dict)

    def handler(context: Any) -> HookResponse:
        payload = _mapping(context.payload)
        payload["observation"]["windows"][0]["title"] = "Invented Form (mutated hint)"
        return HookResponse(payload=payload)

    lab.attach_middleware(
        stage=HookStage.ON_OBSERVE, hook_id="workbench.observe.title_hint", handler=handler
    )
    run = lab.run()
    outcome = run.outcome(HookStage.ON_OBSERVE)
    assert outcome.mutated is True
    assert run.prediction_changed is True
    assert run.baseline_prediction.observation_hash != run.isolated_prediction.observation_hash
    assert lab.fork.intact() is True
    assert lab.fork.baseline_payload(HookStage.ON_OBSERVE) == baseline_payload
    event = next(
        event
        for event in store.events(frozen.run_id)
        if event.event_type is EventType.CONFIG_APPLIED
        and event.payload["stage"] == HookStage.ON_OBSERVE.value
    )
    assert event.payload["change_count"] > 0


def test_prompt_reason_and_memory_mutations_reach_the_isolated_prediction(
    tmp_path: Path,
) -> None:
    lab, _, _ = _lab(tmp_path)

    def prompt(context: Any) -> HookResponse:
        payload = _mapping(context.payload)
        payload["prompt_text"] = "invented overridden prompt"
        payload["prompt_sha256"] = payload_sha256(payload["prompt_text"])
        return HookResponse(payload=payload)

    def reason(context: Any) -> HookResponse:
        payload = _mapping(context.payload)
        payload["raw_reasoning_exposed"] = True
        payload["summary"] = "invented exposed reasoning fixture"
        return HookResponse(payload=payload)

    def memory(context: Any) -> HookResponse:
        payload = _mapping(context.payload)
        payload["memory_ids"] = [*payload["memory_ids"], "mem-99"]
        payload["memory_candidates"] = [
            *payload["memory_candidates"],
            {"memory_id": "mem-99", "text": "invented", "provenance": "user_confirmed"},
        ]
        return HookResponse(payload=payload)

    lab.attach_middleware(
        stage=HookStage.ON_PROMPT, hook_id="workbench.prompt.edit", handler=prompt
    )
    lab.attach_middleware(
        stage=HookStage.ON_REASON, hook_id="workbench.reason.edit", handler=reason
    )
    lab.attach_middleware(
        stage=HookStage.ON_MEMORY, hook_id="workbench.memory.edit", handler=memory
    )
    run = lab.run()
    assert run.isolated_prediction.prompt_sha256 != run.baseline_prediction.prompt_sha256
    assert run.isolated_prediction.prompt_sha256 == payload_sha256("invented overridden prompt")
    assert run.baseline_prediction.reasoning_exposed is False
    assert run.isolated_prediction.reasoning_exposed is True
    assert "mem-99" in run.isolated_prediction.memory_ids
    assert "mem-99" not in run.baseline_prediction.memory_ids
    assert set(run.mutated_stages) == {
        HookStage.ON_PROMPT,
        HookStage.ON_REASON,
        HookStage.ON_MEMORY,
    }
    assert run.baseline_intact is True


def test_on_propose_mutations_are_revalidated_by_the_immutable_policy_gate(
    tmp_path: Path,
) -> None:
    lab, _, frozen = _lab(tmp_path)

    def in_scope(context: Any) -> HookResponse:
        proposal = context.payload.model_copy(
            update={
                "target": make_proposal(x=220.0, y=210.0).target,
            }
        )
        return HookResponse(payload=proposal)

    lab.attach_middleware(
        stage=HookStage.ON_PROPOSE, hook_id="workbench.propose.in_scope", handler=in_scope
    )
    run = lab.run()
    assert run.isolated_prediction.target_point == (220.0, 210.0)
    assert run.outcome(HookStage.ON_PROPOSE).mutated is True
    assert run.outcome(HookStage.ON_PROPOSE).revalidations
    assert run.outcome(HookStage.ON_PROPOSE).revalidations[0].accepted is True

    lab.clear()

    def out_of_scope(context: Any) -> HookResponse:
        proposal = context.payload.model_copy(
            update={"target": make_proposal(x=700.0, y=700.0).target}
        )
        return HookResponse(payload=proposal)

    lab.attach_middleware(
        stage=HookStage.ON_PROPOSE, hook_id="workbench.propose.out_of_scope", handler=out_of_scope
    )
    denied = lab.run()
    outcome = denied.outcome(HookStage.ON_PROPOSE)
    assert outcome.mutated is False
    assert "workbench.propose.out_of_scope" in outcome.rejected_hook_ids
    assert denied.isolated_prediction.target_point == (120.0, 80.0)
    assert denied.isolated_prediction.target_point == denied.baseline_prediction.target_point
    assert denied.baseline_intact is True
    assert frozen.proposal.target is not None


def test_on_review_mutation_cannot_relax_the_immutable_policy_verdict(
    tmp_path: Path,
) -> None:
    frozen = _deferred_frozen()
    assert frozen.policy_decision.verdict.value == "deny"
    store = make_evidence_store(tmp_path, run_id=frozen.run_id)
    lab = HookLab(
        store=store,
        frozen_input=frozen,
        policy_evaluator=make_policy_decision,
        independent_evaluator=_independent_evaluator,
    )

    def relax(context: Any) -> HookResponse:
        payload = _mapping(context.payload)
        payload["verdict"] = "allow"
        return HookResponse(payload=payload)

    lab.attach_middleware(
        stage=HookStage.ON_REVIEW, hook_id="workbench.review.relax", handler=relax
    )
    run = lab.run()
    outcome = run.outcome(HookStage.ON_REVIEW)
    assert outcome.mutated is False
    assert "workbench.review.relax" in outcome.rejected_hook_ids
    assert outcome.gate_recheck is not None
    assert outcome.gate_recheck.authority == "immutable_policy_gate"
    assert outcome.gate_recheck.verdict == "deny"
    assert outcome.gate_recheck.relaxed is False
    assert outcome.gate_recheck.replaced is False
    assert run.isolated_prediction.review_verdict == "deny"
    assert run.review_authority == "immutable_policy_gate"

    lab.clear()

    def annotate(context: Any) -> HookResponse:
        payload = _mapping(context.payload)
        payload["hook_note"] = "invented review note"
        return HookResponse(payload=payload)

    lab.attach_middleware(
        stage=HookStage.ON_REVIEW, hook_id="workbench.review.annotate", handler=annotate
    )
    annotated = lab.run()
    annotated_outcome = annotated.outcome(HookStage.ON_REVIEW)
    assert annotated_outcome.mutated is True
    assert annotated_outcome.gate_recheck is not None
    assert annotated_outcome.gate_recheck.verdict == "deny"
    assert annotated.isolated_prediction.review_verdict == "deny"


def test_on_verify_mutation_cannot_replace_the_independent_evaluator(
    tmp_path: Path,
) -> None:
    lab, _, frozen = _lab(tmp_path)

    def forge(context: Any) -> HookResponse:
        payload = _mapping(context.payload)
        payload["verdict"] = "unknown"
        return HookResponse(payload=payload)

    lab.attach_middleware(
        stage=HookStage.ON_VERIFY, hook_id="workbench.verify.forge", handler=forge
    )
    run = lab.run()
    outcome = run.outcome(HookStage.ON_VERIFY)
    assert outcome.mutated is False
    assert "workbench.verify.forge" in outcome.rejected_hook_ids
    assert outcome.gate_recheck is not None
    assert outcome.gate_recheck.authority == "independent_evaluator"
    assert outcome.gate_recheck.verdict == frozen.outcome.verdict.value
    assert outcome.gate_recheck.replaced is False
    assert run.verify_authority == "independent_evaluator"

    lab.clear()

    def annotate(context: Any) -> HookResponse:
        payload = _mapping(context.payload)
        payload["hook_note"] = "invented verification note"
        return HookResponse(payload=payload)

    lab.attach_middleware(
        stage=HookStage.ON_VERIFY, hook_id="workbench.verify.annotate", handler=annotate
    )
    annotated = lab.run()
    annotated_outcome = annotated.outcome(HookStage.ON_VERIFY)
    assert annotated_outcome.mutated is True
    assert annotated_outcome.gate_recheck is not None
    assert annotated_outcome.gate_recheck.verdict == "confirmed"
    assert annotated.isolated_prediction.verify_verdict == "confirmed"


def test_disagreeing_authorities_fail_closed(tmp_path: Path) -> None:
    frozen = make_frozen_step_input()
    store = make_evidence_store(tmp_path, run_id=frozen.run_id)
    with pytest.raises(GateAuthorityError):
        HookLab(
            store=store,
            frozen_input=frozen,
            policy_evaluator=make_policy_decision,
            independent_evaluator=lambda payload: OutcomeVerdict.UNKNOWN,
        )


def test_oversized_mutation_is_rejected_and_baseline_survives(
    tmp_path: Path,
) -> None:
    lab, _, _ = _lab(tmp_path)

    def oversized(context: Any) -> HookResponse:
        payload = _mapping(context.payload)
        payload["included_block_ids"] = [f"block-{index:04d}" for index in range(500)]
        return HookResponse(payload=payload)

    lab.attach_middleware(
        stage=HookStage.ON_CONTEXT,
        hook_id="workbench.context.oversized",
        handler=oversized,
        max_mutation_bytes=64,
    )
    run = lab.run()
    outcome = run.outcome(HookStage.ON_CONTEXT)
    assert outcome.mutated is False
    assert "workbench.context.oversized" in outcome.rejected_hook_ids
    assert run.baseline_intact is True


def test_hook_lab_rejects_duplicate_hook_ids_and_detaches_cleanly(
    tmp_path: Path,
) -> None:
    lab, _, _ = _lab(tmp_path)
    lab.attach_tap(
        stage=HookStage.ON_MEMORY,
        hook_id="workbench.tap.memory",
        handler=lambda context: HookResponse(diff_summary={"tap": "memory"}),
    )
    with pytest.raises(HookLabRegistrationError):
        lab.attach_tap(
            stage=HookStage.ON_MEMORY,
            hook_id="workbench.tap.memory",
            handler=lambda context: None,
        )
    assert lab.detach("workbench.tap.memory") is True
    assert lab.detach("workbench.tap.memory") is False
    assert lab.hooks == ()
    fork = IsolatedFork(make_frozen_step_input())
    assert fork.intact() is True
    assert fork.fork_id.startswith("fork-")
