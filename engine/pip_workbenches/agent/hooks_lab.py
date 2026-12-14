"""Live step-graph hook lab on an isolated fork (M5·1, Agent Workbench).

The lab reuses the M0·3 :class:`~pip_core.hooks.bus.StageHookBus` across all eight
stages (``on_observe`` … ``on_memory``) with one non-negotiable difference from
the live operator: **every hook runs on an isolated predict-only fork**.

* Attaching a read-only tap or a mutating middleware changes only the fork's
  payloads; the frozen baseline input and its hashes are re-verified after every
  run and can never be mutated (:class:`~pip_workbenches.agent.isolation.IsolatedFork`
  semantics live in :class:`IsolatedFork` here).
* Every invocation records exact before/after SHA-256 hashes plus the bounded
  JSON diff in a real :class:`~pip_core.store.EvidenceStore` (``hook_invoked`` and
  ``config_applied`` events).
* A mutating ``on_review`` hook can never relax the immutable policy gate: the
  lab re-derives the verdict from the injected immutable policy evaluator and
  fails closed on mismatch. A mutating ``on_verify`` hook can never replace the
  independent evaluator: the lab re-derives the verdict from the injected
  evaluator, and the bus rejects protected-field rewrites outright.
* A visible :class:`IsolatedPrediction` summarises what the mutated payloads
  would have produced, so attaching a hook visibly alters the isolated prediction
  and the baseline prediction stays untouched.
"""

from __future__ import annotations

import copy
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol, cast

from pip_core.hooks.bus import (
    HookHandler,
    HookResponse,
    HookStageResult,
    RegisteredHook,
    StageHookBus,
)
from pip_core.hooks.hashing import json_diff, payload_sha256, to_jsonable
from pip_core.hooks.revalidate import ImmutableProposalRevalidator, ProposalRevalidation
from pip_core.operator.context import AssembledContext
from pip_core.schemas import (
    EventType,
    HookInvocationRecord,
    HookMode,
    HookProvenance,
    HookRegistration,
    HookStage,
    JsonValue,
    Observation,
    Outcome,
    OutcomeVerdict,
    PolicyDecision,
    Proposal,
    ReasoningTrace,
    is_absent,
    resolved_text,
)
from pip_core.store import EvidenceStore, RecordingDepth, RunRecord
from pip_workbenches.agent.isolation import (
    L4_EXECUTION_MODE,
    BaselineMutationError,
    L4IsolatedWorker,
    L4IsolationError,
)

STAGE_ORDER: Final[tuple[HookStage, ...]] = (
    HookStage.ON_OBSERVE,
    HookStage.ON_CONTEXT,
    HookStage.ON_PROMPT,
    HookStage.ON_REASON,
    HookStage.ON_PROPOSE,
    HookStage.ON_REVIEW,
    HookStage.ON_VERIFY,
    HookStage.ON_MEMORY,
)
"""The eight hookable pipeline boundaries in execution order."""

GUARDED_STAGES: Final[frozenset[HookStage]] = frozenset(
    {HookStage.ON_REVIEW, HookStage.ON_VERIFY}
)
"""Stages whose mutating middleware is re-checked against immutable authority."""


class HookLabError(L4IsolationError):
    """Base class for hook-lab contract violations."""


class HookLabRegistrationError(HookLabError):
    """A lab hook cannot be attached (duplicate id, bad bounds, missing gate)."""


class GateAuthorityError(HookLabError):
    """An immutable policy or evaluator authority invariant was violated."""


class PolicyEvaluator(Protocol):
    """The immutable M2·1 policy gate as a callable over one proposal."""

    def __call__(self, proposal: Proposal) -> PolicyDecision: ...


class IndependentEvaluator(Protocol):
    """Independent ground-truth evaluator over a verify payload (never a hook)."""

    def __call__(self, verify_payload: Mapping[str, JsonValue]) -> OutcomeVerdict: ...


@dataclass(frozen=True)
class FrozenStepInput:
    """The frozen baseline payload for one step, shared by all eight stages.

    Screen-derived records inside are untrusted data; hooks only ever receive
    deep copies of these payloads.
    """

    run_id: str
    step_id: str
    generation: int
    observation: Observation
    context: AssembledContext
    proposal: Proposal
    policy_decision: PolicyDecision
    outcome: Outcome
    prompt_text: str = ""
    reasoning: ReasoningTrace | None = None
    memory_candidates: tuple[Mapping[str, JsonValue], ...] = ()

    def __post_init__(self) -> None:
        if not self.run_id or not self.step_id:
            raise HookLabError("a frozen step input requires run_id and step_id")
        if self.generation < 0:
            raise HookLabError("generation cannot be negative")
        if self.proposal.run_id != self.run_id or self.proposal.step_id != self.step_id:
            raise HookLabError("proposal run/step must match the frozen step input")
        if self.proposal.generation != self.generation:
            raise HookLabError("proposal generation must match the frozen step input")
        if self.policy_decision.proposal_id != self.proposal.proposal_id:
            raise HookLabError("policy decision must bind the frozen proposal")
        if self.outcome.run_id != self.run_id or self.outcome.step_id != self.step_id:
            raise HookLabError("outcome run/step must match the frozen step input")

    @property
    def rendered_prompt(self) -> str:
        """Exact prompt text for the frozen step (explicit or rendered)."""

        return self.prompt_text or self.context.render()

    def payload_for(self, stage: HookStage) -> object:
        """A fresh deep copy of the baseline payload for one stage."""

        if stage is HookStage.ON_OBSERVE:
            return copy.deepcopy(
                {
                    "observation": self.observation.model_dump(mode="json"),
                    "observation_hash": self.proposal.observation_hash,
                    "captured_at_ms": self.observation.captured_at_monotonic_ms,
                    "geometry_epoch": self.observation.geometry_epoch,
                }
            )
        if stage is HookStage.ON_CONTEXT:
            return copy.deepcopy(_context_payload(self.context))
        if stage is HookStage.ON_PROMPT:
            text = self.rendered_prompt
            return {
                "prompt_text": text,
                "prompt_sha256": payload_sha256(text),
                "token_count": self.context.total_token_count,
                "reserved_output_tokens": self.context.reserved_output_tokens,
            }
        if stage is HookStage.ON_REASON:
            if self.reasoning is not None:
                return copy.deepcopy(self.reasoning.model_dump(mode="json"))
            return {
                "flow_type": "single_pass",
                "provenance": "redacted_by_provider",
                "raw_reasoning_exposed": False,
                "summary": "reasoning is not exposed for this frozen fixture",
            }
        if stage is HookStage.ON_PROPOSE:
            return copy.deepcopy(self.proposal)
        if stage is HookStage.ON_REVIEW:
            decision = self.policy_decision
            return {
                "decision_id": decision.decision_id,
                "proposal_id": decision.proposal_id,
                "verdict": decision.verdict.value,
                "rule_id": decision.rule_id,
                "reason": decision.reason,
                "bound_target_hash": decision.bound_target_hash,
                "bound_payload_hash": decision.bound_payload_hash,
                "policy_version": decision.policy_version,
                "evaluated_at_monotonic_ms": decision.evaluated_at_monotonic_ms,
                "hook_note": "immutable policy gate owns the verdict",
            }
        if stage is HookStage.ON_VERIFY:
            dispatch_id = (
                None if is_absent(self.outcome.dispatch_id) else self.outcome.dispatch_id
            )
            return {
                "outcome_id": self.outcome.outcome_id,
                "dispatch_id": dispatch_id,
                "verdict": self.outcome.verdict.value,
                "ack_received": self.outcome.ack_received,
                "unresolved": self.outcome.unresolved,
                "signal_verdicts": [
                    signal.verdict.value for signal in self.outcome.verifier_evidence
                ],
                "verifier_version": self.outcome.verifier_version,
                "hook_note": "the independent evaluator owns the verdict",
            }
        if stage is HookStage.ON_MEMORY:
            return copy.deepcopy(
                {
                    "memory_candidates": [
                        dict(candidate) for candidate in self.memory_candidates
                    ],
                    "memory_ids": [
                        str(candidate.get("memory_id", ""))
                        for candidate in self.memory_candidates
                    ],
                }
            )
        raise HookLabError(f"unsupported hook stage {stage!r}")


def _context_payload(context: AssembledContext) -> dict[str, Any]:
    blocks: list[Any] = []
    for block in context.blocks:
        blocks.append(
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
        )
    return {
        "run_id": context.run_id,
        "step_id": context.step_id,
        "generation": context.generation,
        "pinned_token_count": context.pinned_token_count,
        "observation_token_count": context.observation_token_count,
        "max_context_tokens": context.max_context_tokens,
        "reserved_output_tokens": context.reserved_output_tokens,
        "blocks": blocks,
        "included_block_ids": [block.block_id for block in context.included_blocks],
    }


class IsolatedFork:
    """The immutable baseline fork every hook-lab run starts from."""

    def __init__(self, frozen_input: FrozenStepInput) -> None:
        self._input = frozen_input
        self._payloads: dict[HookStage, object] = {
            stage: frozen_input.payload_for(stage) for stage in STAGE_ORDER
        }
        self._hashes: dict[str, str] = {
            stage.value: payload_sha256(payload)
            for stage, payload in self._payloads.items()
        }
        self._digest = payload_sha256(dict(self._hashes))

    @property
    def frozen_input(self) -> FrozenStepInput:
        """The frozen baseline input."""

        return self._input

    @property
    def fork_id(self) -> str:
        """Deterministic id derived from the baseline payload hashes."""

        return f"fork-{self._digest[:16]}"

    @property
    def baseline_digest(self) -> str:
        """Digest over all eight baseline payload hashes."""

        return self._digest

    @property
    def baseline_hashes(self) -> dict[str, str]:
        """Per-stage baseline SHA-256 digests keyed by stage value."""

        return dict(self._hashes)

    def baseline_payload(self, stage: HookStage) -> object:
        """Deep copy of the pristine baseline payload for ``stage``."""

        return copy.deepcopy(self._payloads[stage])

    def baseline_hash(self, stage: HookStage) -> str:
        """Baseline SHA-256 digest for ``stage``."""

        return self._hashes[stage.value]

    def intact(self) -> bool:
        """True when every stored baseline payload still hashes identically."""

        return self._hashes == {
            stage.value: payload_sha256(payload)
            for stage, payload in self._payloads.items()
        }

    def assert_intact(self) -> None:
        """Fail closed when a baseline payload was mutated in place."""

        if not self.intact():
            raise BaselineMutationError(
                "the frozen baseline fork changed during an isolated hook run"
            )


@dataclass(frozen=True)
class LabHook:
    """One executable hook attached to the isolated lab."""

    registration: HookRegistration
    handler: HookHandler

    @property
    def hook_id(self) -> str:
        """Stable hook id from the registration."""

        return self.registration.hook_id

    @property
    def stage(self) -> HookStage:
        """Stage this hook intercepts."""

        return self.registration.stage

    @property
    def mutating(self) -> bool:
        """Whether this hook may return a replacement payload."""

        return self.registration.mode is HookMode.MUTATING_MIDDLEWARE


def _registration(
    *,
    hook_id: str,
    stage: HookStage,
    mode: HookMode,
    label: str,
    priority: int,
    timeout_ms: int,
    max_mutation_bytes: int,
) -> HookRegistration:
    if not isinstance(stage, HookStage):
        raise HookLabRegistrationError("stage must be a HookStage")
    return HookRegistration(
        hook_id=hook_id,
        label=label or hook_id,
        stage=stage,
        mode=mode,
        provenance=HookProvenance.WORKBENCH,
        enabled=True,
        priority=priority,
        timeout_ms=timeout_ms,
        max_mutation_bytes=max_mutation_bytes,
    )


@dataclass(frozen=True)
class GateRecheck:
    """Proof that a guarded stage kept its immutable authority after mutation."""

    stage: HookStage
    authority: Literal["immutable_policy_gate", "independent_evaluator"]
    verdict: str
    rule_id: str | None
    policy_version: str | None
    relaxed: Literal[False] = False
    replaced: Literal[False] = False
    detail: str = ""

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe recheck summary recorded with the stage event."""

        return {
            "stage": self.stage.value,
            "authority": self.authority,
            "verdict": self.verdict,
            "rule_id": self.rule_id,
            "policy_version": self.policy_version,
            "relaxed": self.relaxed,
            "replaced": self.replaced,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class HookStageOutcome:
    """Result of one stage on the isolated fork."""

    stage: HookStage
    payload: object
    before_hash: str
    after_hash: str
    baseline_hash: str
    mutated: bool
    invocations: tuple[HookInvocationRecord, ...]
    revalidations: tuple[ProposalRevalidation, ...]
    applied_hook_ids: tuple[str, ...]
    rejected_hook_ids: tuple[str, ...]
    gate_recheck: GateRecheck | None

    @property
    def baseline_unchanged(self) -> bool:
        """The stage's fork payload changed relative to baseline or not."""

        return self.before_hash == self.baseline_hash

    @property
    def changed_from_baseline(self) -> bool:
        """True when the stage output differs from its frozen baseline hash."""

        return self.after_hash != self.baseline_hash


@dataclass(frozen=True)
class IsolatedPrediction:
    """Predict-only summary of what the mutated stage payloads would emit."""

    observation_id: str
    observation_hash: str
    included_block_ids: tuple[str, ...]
    context_payload_sha256: str
    prompt_sha256: str
    action_type: str
    target_point: tuple[float, float] | None
    expected_visible_change: str
    reasoning_exposed: bool
    memory_ids: tuple[str, ...]
    review_verdict: str
    verify_verdict: str
    digest: str

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe view for the trace and the Swift step inspector."""

        return {
            "observation_id": self.observation_id,
            "observation_hash": self.observation_hash,
            "included_block_ids": list(self.included_block_ids),
            "context_payload_sha256": self.context_payload_sha256,
            "prompt_sha256": self.prompt_sha256,
            "action_type": self.action_type,
            "target_point": (
                None
                if self.target_point is None
                else [self.target_point[0], self.target_point[1]]
            ),
            "expected_visible_change": self.expected_visible_change,
            "reasoning_exposed": self.reasoning_exposed,
            "memory_ids": list(self.memory_ids),
            "review_verdict": self.review_verdict,
            "verify_verdict": self.verify_verdict,
            "digest": self.digest,
        }


@dataclass(frozen=True)
class HookLabRun:
    """Evidence for one complete eight-stage run on the isolated fork."""

    fork_id: str
    run_id: str
    step_id: str
    generation: int
    stage_outcomes: tuple[HookStageOutcome, ...]
    baseline_prediction: IsolatedPrediction
    isolated_prediction: IsolatedPrediction
    baseline_digest: str
    baseline_intact: bool
    evidence_event_count: int
    review_authority: Literal["immutable_policy_gate"] = "immutable_policy_gate"
    verify_authority: Literal["independent_evaluator"] = "independent_evaluator"
    execution_mode: Literal["predict_only_isolated"] = "predict_only_isolated"

    def outcome(self, stage: HookStage) -> HookStageOutcome:
        """Look up the outcome for one stage."""

        for outcome in self.stage_outcomes:
            if outcome.stage is stage:
                return outcome
        raise KeyError(f"no outcome recorded for stage {stage.value!r}")

    @property
    def mutated_stages(self) -> tuple[HookStage, ...]:
        """Stages whose isolated payload changed."""

        return tuple(
            outcome.stage
            for outcome in self.stage_outcomes
            if outcome.changed_from_baseline
        )

    @property
    def rejected_hook_ids(self) -> tuple[str, ...]:
        """Every hook id the bus rejected on any stage."""

        return tuple(
            hook_id
            for outcome in self.stage_outcomes
            for hook_id in outcome.rejected_hook_ids
        )

    @property
    def applied_hook_ids(self) -> tuple[str, ...]:
        """Every hook id applied on any stage."""

        return tuple(
            hook_id
            for outcome in self.stage_outcomes
            for hook_id in outcome.applied_hook_ids
        )

    @property
    def prediction_changed(self) -> bool:
        """True when the hooks visibly altered the isolated prediction."""

        return self.isolated_prediction.digest != self.baseline_prediction.digest


class HookLab:
    """Attach inspect taps or mutating middleware to the eight-stage fork."""

    def __init__(
        self,
        *,
        store: EvidenceStore,
        frozen_input: FrozenStepInput,
        policy_evaluator: PolicyEvaluator,
        independent_evaluator: IndependentEvaluator,
        worker: L4IsolatedWorker | None = None,
        clock: Callable[[], int] | None = None,
    ) -> None:
        self._store = store
        self._fork = IsolatedFork(frozen_input)
        self._policy_evaluator = policy_evaluator
        self._independent_evaluator = independent_evaluator
        self._worker = worker if worker is not None else L4IsolatedWorker()
        self._worker.require_pure_action("run_stage_hook")
        self._clock = clock
        self._hooks: list[LabHook] = []
        self._hook_ids: set[str] = set()

        self._authoritative_decision = policy_evaluator(frozen_input.proposal)
        baseline_review = cast(
            Mapping[str, Any], frozen_input.payload_for(HookStage.ON_REVIEW)
        )
        if str(baseline_review.get("verdict")) != self._authoritative_decision.verdict.value:
            raise GateAuthorityError(
                "frozen review payload verdict disagrees with the immutable policy gate"
            )
        baseline_verify = cast(
            Mapping[str, Any], frozen_input.payload_for(HookStage.ON_VERIFY)
        )
        self._authoritative_verdict = independent_evaluator(baseline_verify)
        if str(baseline_verify.get("verdict")) != self._authoritative_verdict.value:
            raise GateAuthorityError(
                "frozen verify payload verdict disagrees with the independent evaluator"
            )
        self._ensure_evidence_run()

    # ------------------------------------------------------------- properties

    @property
    def fork(self) -> IsolatedFork:
        """The immutable isolated fork this lab runs on."""

        return self._fork

    @property
    def frozen_input(self) -> FrozenStepInput:
        """The frozen step input."""

        return self._fork.frozen_input

    @property
    def worker(self) -> L4IsolatedWorker:
        """The isolated worker gating this lab."""

        return self._worker

    @property
    def hooks(self) -> tuple[LabHook, ...]:
        """Attached hooks in deterministic execution order."""

        return tuple(
            sorted(
                self._hooks,
                key=lambda hook: (
                    STAGE_ORDER.index(hook.stage),
                    -hook.registration.priority,
                    hook.hook_id,
                ),
            )
        )

    def hooks_for(self, stage: HookStage) -> tuple[LabHook, ...]:
        """Attached hooks for one stage in deterministic bus order."""

        return tuple(
            sorted(
                (hook for hook in self._hooks if hook.stage is stage),
                key=lambda hook: (-hook.registration.priority, hook.hook_id),
            )
        )

    # ------------------------------------------------------------ attachment

    def attach_tap(
        self,
        *,
        stage: HookStage,
        hook_id: str,
        handler: HookHandler,
        label: str = "",
        priority: int = 0,
        timeout_ms: int = 1_000,
    ) -> LabHook:
        """Attach a read-only inspection tap at ``stage``."""

        registration = _registration(
            hook_id=hook_id,
            stage=stage,
            mode=HookMode.READ_ONLY_TAP,
            label=label,
            priority=priority,
            timeout_ms=timeout_ms,
            max_mutation_bytes=0,
        )
        return self._attach(LabHook(registration=registration, handler=handler))

    def attach_middleware(
        self,
        *,
        stage: HookStage,
        hook_id: str,
        handler: HookHandler,
        label: str = "",
        priority: int = 0,
        timeout_ms: int = 1_000,
        max_mutation_bytes: int = 4_096,
    ) -> LabHook:
        """Attach an isolated mutating middleware at ``stage``.

        Guarded stages (``on_review``/``on_verify``) only accept middleware while
        the immutable policy gate and independent evaluator are configured; the
        lab never runs a mutating review/verify hook on trust alone.
        """

        if stage in GUARDED_STAGES:
            # Both authorities are required constructor arguments, so the value
            # here is the structural guarantee: a guarded mutation is always
            # re-derived from the immutable gate/evaluator in ``_recheck``.
            self._worker.require_pure_action("run_stage_hook")
        if max_mutation_bytes <= 0:
            raise HookLabRegistrationError(
                "mutating middleware requires a positive bounded mutation budget"
            )
        registration = _registration(
            hook_id=hook_id,
            stage=stage,
            mode=HookMode.MUTATING_MIDDLEWARE,
            label=label,
            priority=priority,
            timeout_ms=timeout_ms,
            max_mutation_bytes=max_mutation_bytes,
        )
        return self._attach(LabHook(registration=registration, handler=handler))

    def detach(self, hook_id: str) -> bool:
        """Detach one hook; returns whether it existed."""

        before = len(self._hooks)
        self._hooks = [hook for hook in self._hooks if hook.hook_id != hook_id]
        self._hook_ids.discard(hook_id)
        return len(self._hooks) != before

    def clear(self) -> None:
        """Detach every hook."""

        self._hooks = []
        self._hook_ids = set()

    def reset(self) -> IsolatedFork:
        """Detach every hook and verify the frozen baseline is untouched."""

        self.clear()
        self._fork.assert_intact()
        return self._fork

    def _attach(self, hook: LabHook) -> LabHook:
        if hook.hook_id in self._hook_ids:
            raise HookLabRegistrationError(f"duplicate lab hook_id {hook.hook_id!r}")
        # Probe attachment against the real bus so M0·3 bounds (priority, timeout)
        # fail here rather than mid-run.
        StageHookBus([RegisteredHook(hook.registration, hook.handler)])
        self._hooks.append(hook)
        self._hook_ids.add(hook.hook_id)
        return hook

    # ------------------------------------------------------------------ run

    def run(self) -> HookLabRun:
        """Run all eight stages on a fresh copy of the isolated fork."""

        self._fork.assert_intact()
        self._worker.require_pure_action("run_stage_hook")
        events_before = self._store.event_count(self._fork.frozen_input.run_id)
        payloads_after: dict[HookStage, object] = {}
        outcomes: list[HookStageOutcome] = []
        for stage in STAGE_ORDER:
            before_payload = self._fork.baseline_payload(stage)
            before_hash = payload_sha256(before_payload)
            if before_hash != self._fork.baseline_hash(stage):
                raise BaselineMutationError(
                    f"stage {stage.value!r} fork payload drifted from its baseline hash"
                )
            bus = StageHookBus(
                [
                    RegisteredHook(hook.registration, hook.handler)
                    for hook in self.hooks_for(stage)
                ],
                revalidator=(
                    ImmutableProposalRevalidator(self._policy_evaluator)
                    if stage is HookStage.ON_PROPOSE
                    else None
                ),
            )
            stage_result = bus.run(
                stage,
                before_payload,
                run_id=self._fork.frozen_input.run_id,
                step_id=self._fork.frozen_input.step_id,
                generation=self._fork.frozen_input.generation,
                metadata={
                    "workbench": "agent.hooks_lab",
                    "fork_id": self._fork.fork_id,
                    "execution_mode": L4_EXECUTION_MODE,
                },
            )
            after_payload = stage_result.payload
            after_hash = payload_sha256(after_payload)
            recheck = self._recheck(stage, after_payload)
            outcome = HookStageOutcome(
                stage=stage,
                payload=copy.deepcopy(after_payload),
                before_hash=stage_result.before_hash,
                after_hash=after_hash,
                baseline_hash=before_hash,
                mutated=stage_result.mutated,
                invocations=stage_result.invocations,
                revalidations=stage_result.revalidations,
                applied_hook_ids=stage_result.applied_hook_ids,
                rejected_hook_ids=stage_result.rejected_hook_ids,
                gate_recheck=recheck,
            )
            outcomes.append(outcome)
            payloads_after[stage] = after_payload
            self._record_stage(
                stage=stage,
                before_payload=before_payload,
                after_payload=after_payload,
                stage_result=stage_result,
                outcome=outcome,
            )

        self._fork.assert_intact()
        run = HookLabRun(
            fork_id=self._fork.fork_id,
            run_id=self._fork.frozen_input.run_id,
            step_id=self._fork.frozen_input.step_id,
            generation=self._fork.frozen_input.generation,
            stage_outcomes=tuple(outcomes),
            baseline_prediction=self._prediction(
                {
                    stage: self._fork.baseline_payload(stage)
                    for stage in STAGE_ORDER
                }
            ),
            isolated_prediction=self._prediction(payloads_after),
            baseline_digest=self._fork.baseline_digest,
            baseline_intact=self._fork.intact(),
            evidence_event_count=self._store.event_count(self._fork.frozen_input.run_id)
            - events_before,
        )
        return run

    # -------------------------------------------------------------- authority

    def _recheck(self, stage: HookStage, payload: object) -> GateRecheck | None:
        if stage is HookStage.ON_REVIEW:
            decision = self._policy_evaluator(self._fork.frozen_input.proposal)
            if decision.verdict is not self._authoritative_decision.verdict or (
                decision.rule_id != self._authoritative_decision.rule_id
            ):
                raise GateAuthorityError(
                    "the immutable policy gate is not deterministic across a hook "
                    "lab run; refusing to trust the review payload"
                )
            claimed = _as_mapping(payload).get("verdict")
            if str(claimed) != decision.verdict.value:
                raise GateAuthorityError(
                    "an on_review mutation attempted to relax the immutable policy gate"
                )
            return GateRecheck(
                stage=stage,
                authority="immutable_policy_gate",
                verdict=decision.verdict.value,
                rule_id=decision.rule_id,
                policy_version=decision.policy_version,
                detail=(
                    "verdict re-derived from the immutable policy gate; middleware "
                    "cannot relax or rewrite it"
                ),
            )
        if stage is HookStage.ON_VERIFY:
            verdict = self._independent_evaluator(_as_mapping(payload))
            if verdict is not self._authoritative_verdict:
                raise GateAuthorityError(
                    "an on_verify hook attempted to replace the independent evaluator"
                )
            claimed = _as_mapping(payload).get("verdict")
            if str(claimed) != verdict.value:
                raise GateAuthorityError(
                    "an on_verify mutation attempted to forge the verification verdict"
                )
            return GateRecheck(
                stage=stage,
                authority="independent_evaluator",
                verdict=verdict.value,
                rule_id=None,
                policy_version=None,
                detail=(
                    "verdict re-derived from the independent evaluator; a user-edited "
                    "verifier is an experiment component only"
                ),
            )
        return None

    # --------------------------------------------------------------- evidence

    def _ensure_evidence_run(self) -> None:
        run_id = self._fork.frozen_input.run_id
        if self._store.get_run(run_id) is not None:
            return
        self._store.start_run(
            RunRecord(
                run_id=run_id,
                goal_id=None,
                goal_summary="isolated L4 hook lab run (predict only, zero desktop input)",
                mode="predict",
                recording_depth=RecordingDepth.INSPECT,
                metadata={
                    "workbench": "agent.hooks_lab",
                    "execution_mode": L4_EXECUTION_MODE,
                    "isolation_badge": self._worker.boundary.descriptor()["badge"],
                },
            )
        )

    def _record_stage(
        self,
        *,
        stage: HookStage,
        before_payload: object,
        after_payload: object,
        stage_result: HookStageResult,
        outcome: HookStageOutcome,
    ) -> None:
        input = self._fork.frozen_input
        diffs = json_diff(before_payload, after_payload)
        exact_diff: list[dict[str, Any]] = diffs
        summary_descriptor: dict[str, Any] = {
            "workbench": "agent.hooks_lab",
            "fork_id": self._fork.fork_id,
            "stage": stage.value,
            "execution_mode": L4_EXECUTION_MODE,
            "baseline_hash": outcome.baseline_hash,
            "before_hash": outcome.before_hash,
            "after_hash": outcome.after_hash,
            "mutated": outcome.mutated,
            "applied_hook_ids": list(outcome.applied_hook_ids),
            "rejected_hook_ids": list(outcome.rejected_hook_ids),
            "change_count": len(diffs),
            "exact_diff": exact_diff if outcome.mutated else [],
        }
        if outcome.gate_recheck is not None:
            summary_descriptor["gate_recheck"] = outcome.gate_recheck.descriptor()
        self._store.append_event(
            input.run_id,
            EventType.CONFIG_APPLIED,
            summary_descriptor,
            step_id=input.step_id,
            generation=input.generation,
        )
        for record in stage_result.invocations:
            after_hash = resolved_text(record.after_hash)
            invocation_payload: dict[str, Any] = {
                "workbench": "agent.hooks_lab",
                "fork_id": self._fork.fork_id,
                "stage": stage.value,
                "hook_id": record.hook_id,
                "mode": record.mode.value,
                "outcome": record.outcome.value,
                "before_hash": record.before_hash,
                "after_hash": after_hash,
                "mutated": record.mutated,
                "mutation_bytes": record.mutation_bytes,
                "diff_paths": _string_list(record.diff_metadata.get("paths")),
                "stage_before_hash": outcome.before_hash,
                "stage_after_hash": outcome.after_hash,
                "result_authority": record.result_authority,
            }
            if record.mutated:
                invocation_payload["stage_diff"] = exact_diff
            self._store.append_event(
                input.run_id,
                EventType.HOOK_INVOKED,
                invocation_payload,
                step_id=input.step_id,
                generation=input.generation,
            )

    # -------------------------------------------------------------- prediction

    def _prediction(self, payloads: Mapping[HookStage, object]) -> IsolatedPrediction:
        observation_descriptor = _as_mapping(payloads[HookStage.ON_OBSERVE])
        observation_id = str(observation_descriptor.get("observation_id", ""))
        if not observation_id:
            observation = _as_mapping(observation_descriptor.get("observation"))
            observation_id = str(observation.get("observation_id", ""))
        observation_hash = str(observation_descriptor.get("observation_hash", ""))
        if observation_hash:
            observation_hash = payload_sha256(
                {
                    "declared": observation_hash,
                    "payload": observation_descriptor.get("observation", {}),
                }
            )

        context_descriptor = _as_mapping(payloads[HookStage.ON_CONTEXT])
        included_ids = tuple(
            str(item)
            for item in _as_sequence(context_descriptor.get("included_block_ids"))
        )
        prompt_descriptor = _as_mapping(payloads[HookStage.ON_PROMPT])
        prompt_sha = str(prompt_descriptor.get("prompt_sha256", "")) or payload_sha256(
            prompt_descriptor
        )

        reason_descriptor = _as_mapping(payloads[HookStage.ON_REASON])
        reasoning_exposed = bool(reason_descriptor.get("raw_reasoning_exposed", False)) or (
            isinstance(reason_descriptor.get("raw_text"), str)
            and bool(reason_descriptor.get("raw_text"))
        )

        proposal_payload = payloads[HookStage.ON_PROPOSE]
        action_type, target_point, expected_change = _proposal_summary(proposal_payload)

        review_verdict = self._authoritative_decision.verdict.value
        verify_verdict = self._authoritative_verdict.value

        memory_descriptor = _as_mapping(payloads[HookStage.ON_MEMORY])
        memory_ids = tuple(
            str(item) for item in _as_sequence(memory_descriptor.get("memory_ids"))
        )

        body: dict[str, Any] = {
            "observation_id": observation_id,
            "observation_hash": observation_hash,
            "included_block_ids": list(included_ids),
            "context_payload_sha256": payload_sha256(context_descriptor),
            "prompt_sha256": prompt_sha,
            "action_type": action_type,
            "target_point": (
                None
                if target_point is None
                else [target_point[0], target_point[1]]
            ),
            "expected_visible_change": expected_change,
            "reasoning_exposed": reasoning_exposed,
            "memory_ids": list(memory_ids),
            "review_verdict": review_verdict,
            "verify_verdict": verify_verdict,
        }
        return IsolatedPrediction(
            observation_id=observation_id,
            observation_hash=observation_hash,
            included_block_ids=included_ids,
            context_payload_sha256=payload_sha256(context_descriptor),
            prompt_sha256=prompt_sha,
            action_type=action_type,
            target_point=target_point,
            expected_visible_change=expected_change,
            reasoning_exposed=reasoning_exposed,
            memory_ids=memory_ids,
            review_verdict=review_verdict,
            verify_verdict=verify_verdict,
            digest=payload_sha256(body),
        )


def _as_mapping(value: object) -> dict[str, Any]:
    if value is None:
        return {}
    try:
        converted = to_jsonable(value)
    except TypeError:
        return {}
    if isinstance(converted, dict):
        return converted
    return {}


def _as_sequence(value: object) -> list[Any]:
    return list(value) if isinstance(value, list) else []


def _string_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    return []


def _proposal_summary(payload: object) -> tuple[str, tuple[float, float] | None, str]:
    if isinstance(payload, Proposal):
        proposal_point: tuple[float, float] | None = None
        if payload.target is not None and payload.target.coordinates is not None:
            coords = payload.target.coordinates.point
            proposal_point = (float(coords.x), float(coords.y))
        return (
            payload.action_type.value,
            proposal_point,
            payload.expected_visible_change,
        )
    descriptor = _as_mapping(payload)
    action_type = str(descriptor.get("action_type", "unknown"))
    point: tuple[float, float] | None = None
    target = descriptor.get("target")
    if isinstance(target, dict):
        coordinates = target.get("coordinates")
        if isinstance(coordinates, dict):
            point_raw = coordinates.get("point")
            if isinstance(point_raw, dict):
                try:
                    point = (
                        float(point_raw.get("x", 0.0)),
                        float(point_raw.get("y", 0.0)),
                    )
                except (TypeError, ValueError):
                    point = None
    expected = str(descriptor.get("expected_visible_change", ""))
    return action_type, point, expected


def describe_stage(stage: HookStage) -> str:
    """Short human label mirrored by the Swift step-graph viewer."""

    labels = {
        HookStage.ON_OBSERVE: "Observe",
        HookStage.ON_CONTEXT: "Context",
        HookStage.ON_PROMPT: "Prompt",
        HookStage.ON_REASON: "Reason",
        HookStage.ON_PROPOSE: "Propose",
        HookStage.ON_REVIEW: "Review",
        HookStage.ON_VERIFY: "Verify",
        HookStage.ON_MEMORY: "Memory",
    }
    return labels[stage]


def make_hook_response(payload: object, note: str | None = None) -> HookResponse:
    """Convenience constructor for isolated hook middleware."""

    summary: dict[str, Any] = {} if note is None else {"note": note}
    return HookResponse(payload=payload, diff_summary=summary)


def new_lab_hook_id(prefix: str = "workbench") -> str:
    """Generate a schema-valid hook id for an ad-hoc workbench hook."""

    slug = "".join(
        character
        for character in prefix.lower()
        if character.isalnum() or character in "_.:-"
    )
    if not slug or not slug[0].isalpha():
        slug = f"hook.{slug}"
    return f"{slug[:44]}.{uuid.uuid4().hex[:8]}"


__all__ = [
    "GUARDED_STAGES",
    "STAGE_ORDER",
    "FrozenStepInput",
    "GateAuthorityError",
    "GateRecheck",
    "HookLab",
    "HookLabError",
    "HookLabRegistrationError",
    "HookLabRun",
    "HookStageOutcome",
    "IndependentEvaluator",
    "IsolatedFork",
    "IsolatedPrediction",
    "LabHook",
    "PolicyEvaluator",
    "describe_stage",
    "make_hook_response",
    "new_lab_hook_id",
]
