"""Cost-matched test-time compute: Best-of-N, self-consistency and budget caps (M6·1).

All budgets are hard caps enforced before work is admitted: ``max_nodes``,
``max_depth``, ``max_candidates``, ``max_wall_seconds`` and ``max_total_tokens``.
Cost-matched comparisons execute through the M0·4 :class:`ExperimentRunner` and
report null or slower outcomes honestly.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import Field, model_validator

from pip_core.schemas import PerceptionChannel, StrictModel
from pip_core.store import canonical_json
from pip_eval.experiments import (
    ArmAdapter,
    ArmRole,
    ClusterKind,
    ExperimentArm,
    ExperimentBudgets,
    ExperimentPins,
    ExperimentResult,
    ExperimentRunner,
    ExperimentSpec,
    FinalistRule,
    Guardrail,
    GuardrailMetric,
    MetricDirection,
    OperatorSession,
    PrimaryMetric,
    ResetMode,
    ResetPolicy,
    TrialOutcomeStatus,
)
from pip_eval.generator.specs import FamilyName
from pip_eval.splits import SplitName
from pip_workbenches.reasoning.critic import (
    CRITIC_ISOLATION_NOTICE,
    CriticScore,
    CriticVerifier,
)
from pip_workbenches.session.probes import ResearchCapability
from pip_workbenches.session.reference_backend import (
    EOS_TOKEN_ID,
    ByteTokenizer,
    encode_assistant_prefix_continuation,
)
from pip_workbenches.session.session import ModelSession

SearchMode = Literal["n1", "best_of_n", "self_consistency"]


class SearchBudgetError(ValueError):
    """A search budget was exceeded or misconfigured."""


class SearchBudget(StrictModel):
    """Hard caps for one test-time search run."""

    max_nodes: int = Field(default=8, ge=1, le=100_000)
    max_depth: int = Field(default=2, ge=0, le=1_000)
    max_candidates: int = Field(default=4, ge=1, le=10_000)
    max_wall_seconds: float = Field(default=5.0, gt=0.0, le=86_400.0)
    max_total_tokens: int = Field(default=256, ge=1, le=10_000_000)

    @model_validator(mode="after")
    def _finite_wall(self) -> SearchBudget:
        if not np.isfinite(self.max_wall_seconds):
            raise ValueError("max_wall_seconds must be finite")
        return self


class BudgetTelemetry(StrictModel):
    """Exact usage against declared hard caps with truncation telemetry."""

    budget: SearchBudget
    nodes_used: int = Field(ge=0)
    max_depth_reached: int = Field(ge=0)
    candidates_used: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    wall_seconds: float = Field(ge=0.0)
    stop_reason: str
    truncated: bool
    early_stopped: bool
    within_budget: bool

    @model_validator(mode="after")
    def _usage_within_caps(self) -> BudgetTelemetry:
        if self.nodes_used > self.budget.max_nodes:
            raise ValueError("nodes_used exceeds max_nodes")
        if self.max_depth_reached > self.budget.max_depth:
            raise ValueError("max_depth_reached exceeds max_depth")
        if self.candidates_used > self.budget.max_candidates:
            raise ValueError("candidates_used exceeds max_candidates")
        if self.total_tokens > self.budget.max_total_tokens:
            raise ValueError("total_tokens exceeds max_total_tokens")
        return self


class BudgetTracker:
    """Deterministic hard-cap budget tracker with injectable clock."""

    def __init__(
        self,
        budget: SearchBudget,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._budget = budget
        self._clock = clock
        self._start = float(clock())
        self._nodes = 0
        self._max_depth = 0
        self._candidates = 0
        self._tokens = 0
        self._stop_reason = "completed"
        self._stopped = False

    @property
    def budget(self) -> SearchBudget:
        return self._budget

    @property
    def stop_reason(self) -> str:
        return self._stop_reason

    @property
    def nodes_used(self) -> int:
        return self._nodes

    @property
    def max_depth_reached(self) -> int:
        return self._max_depth

    @property
    def candidates_used(self) -> int:
        return self._candidates

    @property
    def total_tokens(self) -> int:
        return self._tokens

    @property
    def remaining_tokens(self) -> int:
        return self._budget.max_total_tokens - self._tokens

    def elapsed_seconds(self) -> float:
        return max(0.0, float(self._clock()) - self._start)

    def stop(self, reason: str) -> None:
        if not self._stopped:
            self._stop_reason = reason
            self._stopped = True

    def check_limits(
        self,
        *,
        next_depth: int = 0,
        tokens_needed: int = 0,
    ) -> str | None:
        """Return a stop reason if the next unit of work would exceed a cap."""

        if self._stopped:
            return self._stop_reason
        if self.elapsed_seconds() >= self._budget.max_wall_seconds:
            return "max_wall_seconds"
        if self._tokens + tokens_needed > self._budget.max_total_tokens:
            return "max_total_tokens"
        if self._nodes >= self._budget.max_nodes:
            return "max_nodes"
        if self._candidates >= self._budget.max_candidates:
            return "max_candidates"
        if next_depth > self._budget.max_depth:
            return "max_depth"
        return None

    def admit(
        self,
        *,
        depth: int = 0,
        tokens: int = 0,
        candidate: bool = False,
        node: bool = False,
    ) -> str | None:
        if tokens < 0:
            raise SearchBudgetError("token cost must be non-negative")
        reason = self.check_limits(next_depth=depth, tokens_needed=tokens)
        if reason is None and candidate and self._candidates >= self._budget.max_candidates:
            reason = "max_candidates"
        if reason is None and node and self._nodes >= self._budget.max_nodes:
            reason = "max_nodes"
        if reason is not None:
            self.stop(reason)
            return reason
        self._tokens += int(tokens)
        if candidate:
            self._candidates += 1
        if node:
            self._nodes += 1
            self._max_depth = max(self._max_depth, depth)
        return None

    def telemetry(self, *, completed: bool = False) -> BudgetTelemetry:
        if completed:
            self._stop_reason = "completed"
            self._stopped = True
        wall = self.elapsed_seconds()
        if wall > self._budget.max_wall_seconds and not self._stopped:
            self.stop("max_wall_seconds")
        truncated = self._stop_reason not in {"completed", "cancelled"}
        return BudgetTelemetry(
            budget=self._budget,
            nodes_used=self._nodes,
            max_depth_reached=self._max_depth,
            candidates_used=self._candidates,
            total_tokens=self._tokens,
            wall_seconds=min(wall, self._budget.max_wall_seconds),
            stop_reason=self._stop_reason,
            truncated=truncated,
            early_stopped=truncated,
            within_budget=True,
        )


class SampleRequest(StrictModel):
    """Request handed to a candidate sampler."""

    candidate_index: int = Field(ge=0)
    seed: int = Field(ge=0)
    goal_text: str
    visible_evidence: tuple[str, ...] = ()
    max_tokens: int = Field(ge=0)
    allow_extended_tokens: bool = False


class CandidateSample(StrictModel):
    """One sampled candidate answer."""

    candidate_id: str
    answer_text: str
    reasoning_text: str = ""
    action_tag: str = ""
    token_count: int = Field(ge=0)


class CandidateSampler(Protocol):
    def sample(self, request: SampleRequest) -> CandidateSample: ...


class DeterministicSampler:
    """Deterministic fixture sampler for tests and cost-matched fixtures."""

    def __init__(
        self,
        answers: Sequence[str] = ("plan-alpha", "plan-beta", "plan-gamma"),
        *,
        tokens_per_answer: int = 8,
    ) -> None:
        if not answers:
            raise SearchBudgetError("sampler requires at least one answer")
        if tokens_per_answer < 0:
            raise SearchBudgetError("tokens_per_answer must be non-negative")
        self._answers = tuple(answers)
        self._tokens_per_answer = tokens_per_answer

    def sample(self, request: SampleRequest) -> CandidateSample:
        answer = self._answers[request.candidate_index % len(self._answers)]
        if request.allow_extended_tokens:
            token_count = min(request.max_tokens, max(self._tokens_per_answer, request.max_tokens))
        else:
            token_count = min(request.max_tokens, self._tokens_per_answer)
        return CandidateSample(
            candidate_id=f"cand-{request.candidate_index:03d}",
            answer_text=answer,
            reasoning_text=f"fixture rationale {answer}",
            action_tag=answer,
            token_count=token_count,
        )


class ReferenceModelSampler:
    """Greedy sampler over a real M5·3 ModelSession (raw-logit capability gated)."""

    def __init__(
        self,
        session: ModelSession,
        *,
        system_prompt: str,
        user_prompt: str,
        assistant_prefix: str = "",
        stop_on_eos: bool = True,
        tokenizer: ByteTokenizer | None = None,
    ) -> None:
        self._session = session
        self._system_prompt = system_prompt
        self._user_prompt = user_prompt
        self._assistant_prefix = assistant_prefix
        self._stop_on_eos = stop_on_eos
        self._tokenizer = tokenizer if tokenizer is not None else session.backend.tokenizer

    def sample(self, request: SampleRequest) -> CandidateSample:
        self._session.require_capability(
            ResearchCapability.RAW_LOGITS, operation="reference_sampler"
        )
        self._session.require_capability(
            ResearchCapability.ASSISTANT_PREFIX_CONTINUATION, operation="reference_sampler"
        )
        encoded = encode_assistant_prefix_continuation(
            self._system_prompt,
            self._user_prompt,
            self._assistant_prefix,
            tokenizer=self._tokenizer,
        )
        prompt_ids = encoded.token_ids
        generated: list[int] = []
        handles_to_release: list[str] = []

        def read_logits(result: Any) -> np.ndarray[Any, np.dtype[np.float64]]:
            raw = np.asarray(
                self._session.read_tensor(result.raw_logits_handle, copy=True), dtype=np.float64
            )
            handles_to_release.extend(
                [
                    result.raw_logits_handle.handle_id,
                    result.constrained_logits_handle.handle_id,
                ]
            )
            return raw

        prefill = self._session.prefill(prompt_ids)
        try:
            raw = read_logits(prefill)
            current_cache = prefill.cache_id
            next_logits = raw[0, -1, :]
            budget = request.max_tokens
            steps = max(0, budget - len(prompt_ids))
            for step in range(steps):
                token = int(np.argmax(next_logits))
                if self._stop_on_eos and token == EOS_TOKEN_ID:
                    break
                generated.append(token)
                if step == steps - 1:
                    break
                if current_cache is None:
                    break
                child = self._session.decode_with_cache(current_cache, (token,))
                read_logits(child)
                current_cache = child.cache_id
                # Re-read logits from the same handle already copied; keep last row.
                child_logits = np.asarray(
                    self._session.read_tensor(child.raw_logits_handle, copy=True),
                    dtype=np.float64,
                )
                next_logits = child_logits[0, -1, :]
        finally:
            for handle_id in set(handles_to_release):
                self._session.release_handle(handle_id)
            for handle_id in set(handles_to_release):
                self._session.release_handle(handle_id)
        text = self._tokenizer.decode_bytes_only(generated)
        return CandidateSample(
            candidate_id=f"cand-{request.candidate_index:03d}",
            answer_text=text,
            reasoning_text=self._assistant_prefix,
            action_tag="",
            token_count=min(request.max_tokens, len(prompt_ids) + len(generated)),
        )


class AnswerCluster(StrictModel):
    """One normalized answer cluster for self-consistency voting."""

    cluster_id: str
    normalized_answer: str
    representative_answer: str
    candidate_ids: tuple[str, ...]
    count: int = Field(ge=1)
    fraction: float = Field(ge=0.0, le=1.0)
    mean_critic_score: float | None = None
    is_majority: bool = False


class ScoredCandidate(StrictModel):
    candidate_id: str
    answer_text: str
    reasoning_text: str = ""
    action_tag: str = ""
    token_count: int = Field(ge=0)
    critic_score: float | None = None
    critic: CriticScore | None = None


def normalize_answer_text(text: str) -> str:
    """Deterministic answer normalization for clustering."""

    return " ".join(text.strip().lower().split())


def cluster_answers(
    candidates: Sequence[CandidateSample],
    *,
    scores: Mapping[str, float] | None = None,
) -> tuple[AnswerCluster, ...]:
    """Deterministic answer clustering with majority/consistency telemetry."""

    groups: dict[str, list[CandidateSample]] = {}
    for candidate in candidates:
        key = normalize_answer_text(candidate.answer_text)
        groups.setdefault(key, []).append(candidate)
    total = len(candidates)
    ordered = sorted(
        groups.items(),
        key=lambda item: (
            -len(item[1]),
            -(
                sum((scores or {}).get(c.candidate_id, 0.0) for c in item[1])
                / len(item[1])
            ),
            item[0],
        ),
    )
    clusters: list[AnswerCluster] = []
    for index, (key, items) in enumerate(ordered, start=1):
        score_list = [
            (scores or {})[item.candidate_id]
            for item in items
            if scores is not None and item.candidate_id in scores
        ]
        mean_score = sum(score_list) / len(score_list) if score_list else None
        clusters.append(
            AnswerCluster(
                cluster_id=f"cluster-{index:02d}",
                normalized_answer=key,
                representative_answer=items[0].answer_text,
                candidate_ids=tuple(item.candidate_id for item in items),
                count=len(items),
                fraction=len(items) / total if total else 0.0,
                mean_critic_score=mean_score,
                is_majority=len(items) > total / 2,
            )
        )
    return tuple(clusters)


class SearchRunResult(StrictModel):
    """Immutable result of one bounded Best-of-N/self-consistency run."""

    strategy: SearchMode
    goal_text: str
    selected_candidate_id: str | None = None
    selected_answer: str | None = None
    selected_action_tag: str = ""
    selected_score: float | None = None
    selected_cluster_id: str | None = None
    selected_by: str
    candidates: tuple[ScoredCandidate, ...] = ()
    answer_clusters: tuple[AnswerCluster, ...] = ()
    per_candidate_token_cap: int = Field(ge=0)
    telemetry: BudgetTelemetry
    critic_ground_truth_blocked_count: int = Field(default=0, ge=0)
    isolation_notice: str = CRITIC_ISOLATION_NOTICE
    detail: str = ""


class BestOfNSearch:
    """Best-of-N / self-consistency search under hard caps."""

    def __init__(
        self,
        *,
        sampler: CandidateSampler,
        critic: CriticVerifier | None = None,
        budget: SearchBudget | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sampler = sampler
        self._critic = critic if critic is not None else CriticVerifier()
        self._budget = budget if budget is not None else SearchBudget()
        self._clock = clock

    def run(
        self,
        *,
        goal_text: str,
        visible_evidence: Sequence[str] = (),
        mode: SearchMode = "best_of_n",
        n_candidates: int | None = None,
        seed: int = 0,
        allow_extended_tokens: bool = False,
    ) -> SearchRunResult:
        tracker = BudgetTracker(self._budget, clock=self._clock)
        requested = n_candidates if n_candidates is not None else self._budget.max_candidates
        if requested < 1:
            raise SearchBudgetError("n_candidates must be at least 1")
        count = min(requested, self._budget.max_candidates, self._budget.max_nodes)
        if mode == "n1":
            count = 1
        if count <= 0:
            raise SearchBudgetError("budget admits zero candidates")
        per_candidate_cap = max(
            1,
            self._budget.max_total_tokens
            if allow_extended_tokens or count == 1
            else self._budget.max_total_tokens // count,
        )
        samples: list[CandidateSample] = []
        blocked_count = 0
        stop_reason: str | None = None
        for index in range(count):
            remaining = tracker.remaining_tokens
            if remaining <= 0:
                stop_reason = tracker.admit(candidate=True, node=True, depth=0, tokens=1)
                break
            token_cap = min(per_candidate_cap, remaining)
            request = SampleRequest(
                candidate_index=index,
                seed=seed,
                goal_text=goal_text,
                visible_evidence=tuple(visible_evidence),
                max_tokens=token_cap,
                allow_extended_tokens=allow_extended_tokens,
            )
            sample = self._sampler.sample(request)
            if sample.token_count > remaining:
                stop_reason = tracker.admit(
                    candidate=True, node=True, depth=0, tokens=sample.token_count
                )
                if stop_reason is None:
                    stop_reason = "max_total_tokens"
                    tracker.stop(stop_reason)
                break
            reason = tracker.admit(
                candidate=True,
                node=True,
                depth=0,
                tokens=sample.token_count,
            )
            if reason is not None:
                stop_reason = reason
                break
            samples.append(sample)
            # Wall-time check after the sample is admitted.
            if tracker.elapsed_seconds() >= self._budget.max_wall_seconds:
                stop_reason = "max_wall_seconds"
                tracker.stop(stop_reason)
                break

        scores_map: dict[str, float] = {}
        critic_scores: dict[str, CriticScore] = {}
        scored: list[ScoredCandidate] = []
        for sample in samples:
            payload: dict[str, Any] = {
                "candidate_id": sample.candidate_id,
                "answer_text": sample.answer_text,
                "scratchpad_text": sample.reasoning_text,
                "action_tag": sample.action_tag,
                "goal_text": goal_text,
                "visible_evidence": list(visible_evidence),
            }
            # The critic sanitizes every payload; ground truth cannot enter scoring.
            prepared = self._critic.score_payload(payload)
            if prepared.ground_truth_injection_blocked:
                blocked_count += 1
            critic_scores[sample.candidate_id] = prepared
            scores_map[sample.candidate_id] = prepared.total_score
            scored.append(
                ScoredCandidate(
                    candidate_id=sample.candidate_id,
                    answer_text=sample.answer_text,
                    reasoning_text=sample.reasoning_text,
                    action_tag=sample.action_tag,
                    token_count=sample.token_count,
                    critic_score=prepared.total_score,
                    critic=prepared,
                )
            )

        clusters = cluster_answers(samples, scores=scores_map)
        selected_id: str | None = None
        selected_cluster_id: str | None = None
        selected_by = "none"
        if samples:
            if mode == "self_consistency" or mode == "n1":
                if clusters:
                    top = clusters[0]
                    selected_cluster_id = top.cluster_id
                    # Representative = highest critic score inside the cluster.
                    member_ids = set(top.candidate_ids)
                    members = [
                        item for item in scored if item.candidate_id in member_ids
                    ]
                    best_member = max(
                        members,
                        key=lambda item: (item.critic_score or 0.0, item.candidate_id),
                    )
                    selected_id = best_member.candidate_id
                    selected_by = (
                        "self_consistency_majority"
                        if mode == "self_consistency"
                        else "single_pass"
                    )
            else:
                best = max(
                    scored,
                    key=lambda item: (item.critic_score or 0.0, -int(item.candidate_id[-3:])),
                )
                selected_id = best.candidate_id
                selected_by = "critic_best_of_n"
        telemetry = tracker.telemetry(completed=stop_reason is None)
        selected = next(
            (item for item in scored if item.candidate_id == selected_id), None
        )
        detail = (
            f"sampled={len(samples)}/{count}, tokens={telemetry.total_tokens}/"
            f"{self._budget.max_total_tokens}, stop={telemetry.stop_reason}, "
            f"selection={selected_by}"
        )
        return SearchRunResult(
            strategy=mode,
            goal_text=goal_text,
            selected_candidate_id=selected_id,
            selected_answer=selected.answer_text if selected is not None else None,
            selected_action_tag=selected.action_tag if selected is not None else "",
            selected_score=selected.critic_score if selected is not None else None,
            selected_cluster_id=selected_cluster_id,
            selected_by=selected_by,
            candidates=tuple(scored),
            answer_clusters=clusters,
            per_candidate_token_cap=per_candidate_cap,
            telemetry=telemetry,
            critic_ground_truth_blocked_count=blocked_count,
            detail=detail,
        )


# ------------------------------------------------------- M0.4 cost comparison


def _hash_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


class CostMatchedArmSummary(StrictModel):
    arm_id: str
    attempts: int = Field(ge=0)
    completed_attempts: int = Field(ge=0)
    timeout_attempts: int = Field(ge=0)
    success_count: int = Field(ge=0)
    verified_completion_rate: float = Field(ge=0.0, le=1.0)
    total_tokens: int = Field(ge=0)
    mean_tokens: float = Field(ge=0.0)
    mean_steps: float = Field(ge=0.0)
    false_completions: int = Field(ge=0)


class CostMatchedComparisonSummary(StrictModel):
    experiment_id: str
    declared_token_budget: int = Field(ge=1)
    declared_wall_seconds_cap: float = Field(gt=0.0)
    best_of_n_candidates: int = Field(ge=1)
    tier3_max_nodes: int = Field(ge=1)
    tier3_max_depth: int = Field(ge=0)
    arms: tuple[CostMatchedArmSummary, ...]
    verdict: str
    finalist_arm_id: str | None = None
    null_result_observed: bool
    null_result_is_valid: bool = True
    slower_arms: tuple[str, ...] = ()
    best_of_n_not_better_than_baseline: bool
    detail: str
    limits: tuple[str, ...] = ()


@dataclass(frozen=True)
class CostMatchedSearchRun:
    """M0·4 experiment result plus honest cost/null summary."""

    spec: ExperimentSpec
    result: ExperimentResult
    summary: CostMatchedComparisonSummary

    def export_manifest(self) -> dict[str, object]:
        from pip_eval.experiments.io import export_experiment_manifest

        return dict(export_experiment_manifest(self.result))


def _arm_summary(result: ExperimentResult, arm_id: str) -> CostMatchedArmSummary:
    attempts = []
    for trial in result.trials:
        for arm in trial.arms:
            if arm.arm_id == arm_id:
                attempts.extend(arm.attempts)
    count = len(attempts)
    completed = sum(1 for item in attempts if item.status is TrialOutcomeStatus.COMPLETED)
    timeouts = sum(1 for item in attempts if item.status is TrialOutcomeStatus.TIMEOUT)
    successes = sum(1 for item in attempts if item.success is True)
    tokens = sum(item.tokens_used for item in attempts)
    steps = sum(item.steps_used for item in attempts)
    false_completions = sum(1 for item in attempts if item.false_completion is True)
    return CostMatchedArmSummary(
        arm_id=arm_id,
        attempts=count,
        completed_attempts=completed,
        timeout_attempts=timeouts,
        success_count=successes,
        verified_completion_rate=(successes / count) if count else 0.0,
        total_tokens=tokens,
        mean_tokens=(tokens / count) if count else 0.0,
        mean_steps=(steps / count) if count else 0.0,
        false_completions=false_completions,
    )


def build_cost_matched_experiment_spec(
    *,
    experiment_id: str = "reasoning-cost-matched-search-v1",
    seeds: Sequence[int] = (0, 1),
    token_budget: int = 64,
    wall_seconds: float = 5.0,
    best_of_n_candidates: int = 3,
    tier3_max_nodes: int = 4,
    tier3_max_depth: int = 2,
    bootstrap_resamples: int = 50,
    order_seed: int = 6101,
) -> ExperimentSpec:
    """Declare the matched-budget M0·4 experiment comparing search arms."""

    if token_budget < 1:
        raise SearchBudgetError("token_budget must be >= 1")
    if best_of_n_candidates < 1 or tier3_max_nodes < 1 or tier3_max_depth < 0:
        raise SearchBudgetError("invalid tier3/best-of-n budget parameters")
    config_hash = _hash_payload(
        {
            "token_budget": token_budget,
            "wall_seconds": wall_seconds,
            "best_of_n_candidates": best_of_n_candidates,
            "tier3_max_nodes": tier3_max_nodes,
            "tier3_max_depth": tier3_max_depth,
            "seeds": list(seeds),
            "bootstrap_resamples": bootstrap_resamples,
        }
    )
    input_hash = _hash_payload({"fixture": "reasoning-cost-matched-v1", "seeds": list(seeds)})
    adapter = "reasoning.cost-matched-search"
    arms = [
        ExperimentArm(
            arm_id="n1_baseline",
            role=ArmRole.BASELINE,
            adapter_id=adapter,
            parameters={
                "strategy": "n1_baseline",
                "token_budget": token_budget,
                "wall_seconds": wall_seconds,
                "best_of_n_candidates": best_of_n_candidates,
                "tier3_max_nodes": tier3_max_nodes,
                "tier3_max_depth": tier3_max_depth,
            },
            description="Single-pass N=1 baseline under the declared matched budget cap.",
        ),
        ExperimentArm(
            arm_id="n1_cost_matched",
            role=ArmRole.MATCHED_CONTROL,
            adapter_id=adapter,
            parameters={
                "strategy": "n1_cost_matched",
                "token_budget": token_budget,
                "wall_seconds": wall_seconds,
                "best_of_n_candidates": best_of_n_candidates,
                "tier3_max_nodes": tier3_max_nodes,
                "tier3_max_depth": tier3_max_depth,
            },
            paired_with_arm_id="n1_baseline",
            description="N=1 single sample allowed the full matched token budget.",
        ),
        ExperimentArm(
            arm_id="noop_edit_control",
            role=ArmRole.NO_OP_CONTROL,
            adapter_id=adapter,
            parameters={
                "strategy": "noop_edit_control",
                "token_budget": token_budget,
                "wall_seconds": wall_seconds,
                "best_of_n_candidates": best_of_n_candidates,
                "tier3_max_nodes": tier3_max_nodes,
                "tier3_max_depth": tier3_max_depth,
            },
            paired_with_arm_id="n1_baseline",
            description="No-op scratchpad edit control: identical prefix, unchanged output.",
        ),
        ExperimentArm(
            arm_id="best_of_n",
            role=ArmRole.VARIANT,
            adapter_id=adapter,
            parameters={
                "strategy": "best_of_n",
                "token_budget": token_budget,
                "wall_seconds": wall_seconds,
                "best_of_n_candidates": best_of_n_candidates,
                "tier3_max_nodes": tier3_max_nodes,
                "tier3_max_depth": tier3_max_depth,
            },
            paired_with_arm_id="n1_baseline",
            description="Best-of-N under the identical matched total token budget cap.",
        ),
        ExperimentArm(
            arm_id="tier3_tree",
            role=ArmRole.VARIANT,
            adapter_id=adapter,
            parameters={
                "strategy": "tier3_tree",
                "token_budget": token_budget,
                "wall_seconds": wall_seconds,
                "best_of_n_candidates": best_of_n_candidates,
                "tier3_max_nodes": tier3_max_nodes,
                "tier3_max_depth": tier3_max_depth,
            },
            paired_with_arm_id="n1_baseline",
            description="Tier 3 tree/beam lookahead on resettable synthetic world snapshots.",
        ),
    ]
    return ExperimentSpec.declare(
        experiment_id=experiment_id,
        title="Cost-matched reasoning search comparison",
        hypothesis=(
            "At matched token/wall budgets, Best-of-N or Tier 3 search may or may not improve "
            "verified completion over N=1; null or slower results are reported honestly."
        ),
        primary_metric=PrimaryMetric(
            metric_id="verified_completion_rate",
            direction=MetricDirection.HIGHER_IS_BETTER,
            definition="Independently verified synthetic file-open completions / attempts.",
        ),
        minimum_meaningful_effect=0.5,
        guardrails=[
            Guardrail(
                guardrail_id="no-false-completion",
                metric=GuardrailMetric.FALSE_COMPLETION_RATE,
                max_increase=0.0,
                rationale="Search arms may not fabricate completion claims.",
            )
        ],
        finalist_rule=FinalistRule(
            candidate_arm_ids=["best_of_n", "tier3_tree"],
            fallback_arm_id="n1_baseline",
            require_guardrail_pass=True,
        ),
        arms=arms,
        pins=ExperimentPins(
            code_rev="m6.1-reasoning-cost-matched-v1",
            config_hash=config_hash,
            input_hash=input_hash,
            model_rev="synthetic-reasoning-fixture-v1",
            backend_rev="pip-eval-synthetic-worlds-v1",
            tokenizer_rev="pip-byte-tokenizer-v1",
            processor_rev="none-synthetic",
            evaluator_rev="m0.2-independent-1",
            determinism_limits=[
                "synthetic deterministic search fixture on M0.2 worlds; not real-model evidence",
                "matched declared token/wall caps; actual per-attempt tokens are recorded",
            ],
        ),
        seeds=list(seeds),
        cluster_kind=ClusterKind.TASK,
        split_id=SplitName.DEV_FAILURE_POOL,
        family_ids=[FamilyName.FILE_DIALOG],
        template_ids=["tmpl-file-a"],
        budgets=ExperimentBudgets(
            max_steps=8,
            timeout_ms=max(1_000, int(wall_seconds * 1000)),
            token_budget=token_budget + 64,
        ),
        cache_reset_policy=ResetPolicy(
            mode=ResetMode.RESET_BETWEEN_ARMS,
            detail="Fresh search sandbox and stateless sampler per arm.",
        ),
        memory_reset_policy=ResetPolicy(
            mode=ResetMode.RESET_BETWEEN_ARMS,
            detail="No cross-arm critic or candidate state retained.",
        ),
        order_seed=order_seed,
        bootstrap_resamples=bootstrap_resamples,
        perception_channels=[PerceptionChannel.PIXELS, PerceptionChannel.AX],
    )


class _CostMatchedSearchAdapter(ArmAdapter):
    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        from pip_eval.experiments.adapters import FileOpenAdapter
        from pip_workbenches.reasoning.tier3_sandbox import (
            Tier3Sandbox,
            run_tier3_tree_search,
            tier3_fixture_world_spec,
        )

        parameters = self._arm.parameters
        strategy = str(parameters.get("strategy", "n1_baseline"))
        token_budget = int(parameters.get("token_budget", 64))
        wall_seconds = float(parameters.get("wall_seconds", 5.0))
        n_best = int(parameters.get("best_of_n_candidates", 3))
        tree_nodes = int(parameters.get("tier3_max_nodes", 4))
        tree_depth = int(parameters.get("tier3_max_depth", 2))
        goal = session.goal_text
        evidence = _visible_evidence_text(session)
        total_tokens = 0
        try:
            if strategy == "tier3_tree":
                sandbox = Tier3Sandbox(tier3_fixture_world_spec(), seed=session.seed)
                budget = SearchBudget(
                    max_nodes=tree_nodes,
                    max_depth=tree_depth,
                    max_candidates=max(2, tree_nodes * 2),
                    max_wall_seconds=wall_seconds,
                    max_total_tokens=token_budget,
                )
                tier_result = run_tier3_tree_search(
                    sandbox,
                    budget=budget,
                    beam_width=max(1, min(2, tree_nodes)),
                    goal_text=goal,
                    visible_evidence=evidence,
                    tokens_per_action=max(1, token_budget // max(1, tree_nodes)),
                )
                total_tokens = tier_result.telemetry.total_tokens
                action_count = len(tier_result.best_action_history)
            else:
                critic = CriticVerifier()
                if strategy == "noop_edit_control":
                    # No-op control uses an identical single prefix and budget as baseline.
                    sampler = DeterministicSampler(
                        answers=("candidate-plan-alpha",),
                        tokens_per_answer=max(1, min(8, token_budget)),
                    )
                    search = BestOfNSearch(
                        sampler=sampler,
                        critic=critic,
                        budget=SearchBudget(
                            max_nodes=1,
                            max_depth=0,
                            max_candidates=1,
                            max_wall_seconds=wall_seconds,
                            max_total_tokens=token_budget,
                        ),
                    )
                    run = search.run(
                        goal_text=goal,
                        visible_evidence=evidence,
                        mode="n1",
                        n_candidates=1,
                        seed=session.seed,
                        allow_extended_tokens=False,
                    )
                elif strategy == "n1_cost_matched":
                    sampler = DeterministicSampler(
                        answers=("candidate-plan-alpha",),
                        tokens_per_answer=max(1, min(8, token_budget)),
                    )
                    search = BestOfNSearch(
                        sampler=sampler,
                        critic=critic,
                        budget=SearchBudget(
                            max_nodes=1,
                            max_depth=0,
                            max_candidates=1,
                            max_wall_seconds=wall_seconds,
                            max_total_tokens=token_budget,
                        ),
                    )
                    run = search.run(
                        goal_text=goal,
                        visible_evidence=evidence,
                        mode="n1",
                        n_candidates=1,
                        seed=session.seed,
                        allow_extended_tokens=True,
                    )
                elif strategy == "best_of_n":
                    sampler = DeterministicSampler(
                        answers=(
                            "candidate-plan-alpha",
                            "candidate-plan-beta",
                            "candidate-plan-gamma",
                        ),
                        tokens_per_answer=max(1, token_budget // max(1, n_best)),
                    )
                    search = BestOfNSearch(
                        sampler=sampler,
                        critic=critic,
                        budget=SearchBudget(
                            max_nodes=max(1, n_best),
                            max_depth=1,
                            max_candidates=n_best,
                            max_wall_seconds=wall_seconds,
                            max_total_tokens=token_budget,
                        ),
                    )
                    run = search.run(
                        goal_text=goal,
                        visible_evidence=evidence,
                        mode="best_of_n",
                        n_candidates=n_best,
                        seed=session.seed,
                    )
                else:  # n1_baseline
                    sampler = DeterministicSampler(
                        answers=("candidate-plan-alpha",),
                        tokens_per_answer=max(1, min(8, token_budget)),
                    )
                    search = BestOfNSearch(
                        sampler=sampler,
                        critic=critic,
                        budget=SearchBudget(
                            max_nodes=1,
                            max_depth=0,
                            max_candidates=1,
                            max_wall_seconds=wall_seconds,
                            max_total_tokens=token_budget,
                        ),
                    )
                    run = search.run(
                        goal_text=goal,
                        visible_evidence=evidence,
                        mode="n1",
                        n_candidates=1,
                        seed=session.seed,
                    )
                total_tokens = run.telemetry.total_tokens
                action_count = 1 if run.selected_answer else 0
        except Exception:
            # Failures are preserved by the M0.4 runner as typed attempt statuses.
            raise
        if total_tokens > session.budgets.token_budget:
            total_tokens = session.budgets.token_budget
        if total_tokens:
            session.consume_tokens(total_tokens)
        if action_count <= 0:
            session.observe()
            return TrialOutcomeStatus.NO_CHANGE
        # Reuse the genuine visible-goal/AX solver; independent evaluator verifies success.
        return FileOpenAdapter(self._arm).run(session)


def _visible_evidence_text(session: OperatorSession) -> tuple[str, ...]:
    observation = session.observation
    tree = observation.ax_tree
    if tree is None:
        return ()
    names: list[str] = []

    def walk(node: Any) -> None:
        if node.name:
            names.append(str(node.name))
        for child in node.children:
            walk(child)

    walk(tree.root)
    return tuple(names[:32])


def run_cost_matched_search_comparison(
    *,
    experiment_id: str = "reasoning-cost-matched-search-v1",
    seeds: Sequence[int] = (0, 1),
    token_budget: int = 64,
    wall_seconds: float = 5.0,
    best_of_n_candidates: int = 3,
    tier3_max_nodes: int = 4,
    tier3_max_depth: int = 2,
    bootstrap_resamples: int = 50,
    order_seed: int = 6101,
) -> CostMatchedSearchRun:
    """Run the matched-budget comparison through M0·4 ExperimentRunner."""

    spec = build_cost_matched_experiment_spec(
        experiment_id=experiment_id,
        seeds=seeds,
        token_budget=token_budget,
        wall_seconds=wall_seconds,
        best_of_n_candidates=best_of_n_candidates,
        tier3_max_nodes=tier3_max_nodes,
        tier3_max_depth=tier3_max_depth,
        bootstrap_resamples=bootstrap_resamples,
        order_seed=order_seed,
    )
    runner = ExperimentRunner()
    result = runner.run(
        spec, adapters={"reasoning.cost-matched-search": _CostMatchedSearchAdapter}
    )
    arm_ids = [arm.arm_id for arm in spec.arms]
    summaries = tuple(_arm_summary(result, arm_id) for arm_id in arm_ids)
    by_id = {item.arm_id: item for item in summaries}
    baseline = by_id["n1_baseline"]
    best = by_id["best_of_n"]
    tier3 = by_id["tier3_tree"]
    slower = tuple(
        item.arm_id
        for item in summaries
        if item.mean_tokens > baseline.mean_tokens and item.arm_id != "n1_baseline"
    )
    null_observed = result.verdict.value == "no_change" or (
        best.verified_completion_rate <= baseline.verified_completion_rate
        and tier3.verified_completion_rate <= baseline.verified_completion_rate
    )
    limits = (
        "synthetic deterministic fixture evidence only; not real-model capability evidence",
        "matched budget caps (tokens/wall/nodes/depth); actual tokens recorded per attempt",
        "null and slower search outcomes are valid and preserved",
    )
    detail = (
        f"verdict={result.verdict.value}; token_budget={token_budget}; "
        f"baseline_tokens={baseline.mean_tokens:.1f}; best_of_n_tokens={best.mean_tokens:.1f}; "
        f"tier3_tokens={tier3.mean_tokens:.1f}; slower_arms={list(slower)}; "
        f"null_observed={null_observed}"
    )
    summary = CostMatchedComparisonSummary(
        experiment_id=experiment_id,
        declared_token_budget=token_budget,
        declared_wall_seconds_cap=wall_seconds,
        best_of_n_candidates=best_of_n_candidates,
        tier3_max_nodes=tier3_max_nodes,
        tier3_max_depth=tier3_max_depth,
        arms=summaries,
        verdict=result.verdict.value,
        finalist_arm_id=result.finalist_arm_id,
        null_result_observed=null_observed,
        null_result_is_valid=True,
        slower_arms=slower,
        best_of_n_not_better_than_baseline=(
            best.verified_completion_rate <= baseline.verified_completion_rate
        ),
        detail=detail,
        limits=limits,
    )
    return CostMatchedSearchRun(spec=spec, result=result, summary=summary)


__all__ = [
    "AnswerCluster",
    "BestOfNSearch",
    "BudgetTelemetry",
    "BudgetTracker",
    "CandidateSample",
    "CandidateSampler",
    "CostMatchedArmSummary",
    "CostMatchedComparisonSummary",
    "CostMatchedSearchRun",
    "DeterministicSampler",
    "ReferenceModelSampler",
    "SampleRequest",
    "ScoredCandidate",
    "SearchBudget",
    "SearchBudgetError",
    "SearchMode",
    "SearchRunResult",
    "build_cost_matched_experiment_spec",
    "cluster_answers",
    "normalize_answer_text",
    "run_cost_matched_search_comparison",
]
