"""Isolated verifiable-reward rollout engine for GRPO (M8·3).

Each rollout group samples ``group_size`` completions from the current policy
(the old policy snapshot for this step), records exact per-token old-policy
log-probabilities over the declared allowed action vocabulary, verifies every
completion through an allow-listed :class:`VerifierRegistry` and preserves all
failed, timed-out and empty attempts in the batch and evaluation denominator.

Sampling distribution pin: ``temperature`` and ``top_p`` control token sampling,
while old/current/reference log-probabilities are always the temperature-1
policy log-softmax over the allowed vocabulary mask (``nats``). Importance
ratios therefore compare policy distributions, not sampler noise.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Sequence
from typing import Any, Final

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.session.reference_backend import (
    ASSISTANT_TOKEN_ID,
    END_TOKEN_ID,
    EOS_TOKEN_ID,
    ChatMessage,
    ReferenceTransformer,
    encode_chat,
)
from pip_workbenches.training.contracts import (
    GRPORolloutContract,
    GRPORolloutSample,
    RewardVerification,
)
from pip_workbenches.training.datasets import RolloutBatch
from pip_workbenches.training.errors import (
    TrainingBudgetExceededError,
    TrainingContractError,
)
from pip_workbenches.training.methods.grpo.objective import (
    DegenerateGroupPolicy,
    GroupAdvantageResult,
    RolloutStatus,
    compute_group_advantages,
    masked_policy_probabilities,
    validate_allowed_token_ids,
)
from pip_workbenches.training.methods.grpo.verifier_bridge import VerifierRegistry

DEFAULT_STOP_TOKEN_IDS: Final = (EOS_TOKEN_ID, END_TOKEN_ID)


class RolloutCancelledError(RuntimeError):
    """Cooperative stop/pause requested while sampling or before an update."""


class GRPORolloutDetail(StrictModel):
    """Extended per-rollout provenance kept beside the public RolloutSample."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for field in ("token_mask", "token_logprobs_old", "completion_token_ids"):
            value = result.get(field)
            if isinstance(value, list):
                result[field] = tuple(value)
        return result

    sample_id: str
    index: int = Field(ge=0)
    status: RolloutStatus
    truncated: bool = False
    prompt_token_count: int = Field(ge=0)
    completion_token_count: int = Field(ge=0)
    sampled_token_count: int = Field(ge=0)
    token_mask: tuple[bool, ...] = Field(default_factory=tuple)
    token_logprobs_old: tuple[float, ...] = Field(default_factory=tuple)
    completion_token_ids: tuple[int, ...] = Field(default_factory=tuple)
    reward: float
    verifier_passed: bool
    verifier_id: str
    verifier_detail: str = Field(default="", max_length=1_000)
    failure_detail: str = Field(default="", max_length=1_000)

    @property
    def trainable(self) -> bool:
        """Only completed rollouts with at least one token contribute gradients."""

        return self.status is RolloutStatus.COMPLETED and bool(self.completion_token_ids)


class GRPOPromptGroup(StrictModel):
    """One GRPO rollout group: contract batch, details and advantage result."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for field in ("prompt_token_ids", "details"):
            value = result.get(field)
            if isinstance(value, list):
                result[field] = tuple(value)
        return result

    group_id: str
    prompt_id: str
    prompt_text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_token_ids: tuple[int, ...] = Field(min_length=1)
    contract: GRPORolloutContract
    batch: RolloutBatch
    details: tuple[GRPORolloutDetail, ...] = Field(min_length=2)
    advantage_result: GroupAdvantageResult
    rollout_tokens_used: int = Field(ge=0)
    completed_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    timeout_count: int = Field(ge=0)
    empty_count: int = Field(ge=0)
    total_attempted: int = Field(ge=2)

    def status_count(self, status: RolloutStatus) -> int:
        """Number of attempts with an exact status (never dropped)."""

        return sum(1 for detail in self.details if detail.status is status)


def encode_rollout_prompt(prompt_text: str) -> tuple[int, ...]:
    """Encode the operator-visible prompt with the assistant prefix marker."""

    encoded = encode_chat((ChatMessage(role="user", content=prompt_text),))
    return (*encoded.token_ids, ASSISTANT_TOKEN_ID)


def _sample_from_policy(
    *,
    logits: npt.NDArray[Any],
    allowed_token_ids: tuple[int, ...] | None,
    temperature: float,
    top_p: float,
    rng: np.random.Generator,
) -> tuple[int, float]:
    """Sample one token with temperature/top-p; return ``(token, old_logprob)``."""

    row = np.asarray(logits, dtype=np.float64)
    probabilities = masked_policy_probabilities(row, allowed_token_ids)
    vocab_size = row.shape[0]
    if allowed_token_ids is None:
        candidate_ids = np.arange(vocab_size, dtype=np.int64)
    else:
        candidate_ids = np.asarray(allowed_token_ids, dtype=np.int64)
    candidate_logits = row[candidate_ids] / float(temperature)
    masked = candidate_logits
    maximum = float(np.max(masked))
    if not math.isfinite(maximum):
        raise TrainingContractError("sampling logits are non-finite")
    weights = np.exp(masked - maximum)
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        raise TrainingContractError("sampling distribution is invalid")
    probabilities_candidates = weights / total
    if top_p < 1.0:
        order = np.argsort(-probabilities_candidates, kind="stable")
        sorted_p = probabilities_candidates[order]
        cumulative = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cumulative, top_p, side="left")) + 1
        cutoff = max(1, min(cutoff, len(candidate_ids)))
        keep = order[:cutoff]
        filtered = np.zeros_like(probabilities_candidates)
        filtered[keep] = probabilities_candidates[keep]
        filtered_total = float(np.sum(filtered))
        if not math.isfinite(filtered_total) or filtered_total <= 0.0:
            raise TrainingContractError("top-p sampling distribution is invalid")
        probabilities_candidates = filtered / filtered_total
    sampled_index = int(rng.choice(len(candidate_ids), p=probabilities_candidates))
    token_id = int(candidate_ids[sampled_index])
    old_probability = float(probabilities[token_id])
    if old_probability <= 0.0 or not math.isfinite(old_probability):
        raise TrainingContractError("sampled token has zero old-policy probability")
    return token_id, float(math.log(old_probability))


def _status_counts(details: Sequence[GRPORolloutDetail]) -> dict[str, int]:
    counts = {
        "completed": 0,
        "failed": 0,
        "timeout": 0,
        "empty": 0,
    }
    for detail in details:
        counts[detail.status.value] += 1
    return counts


def sample_rollout_group(
    *,
    backend: ReferenceTransformer,
    contract: GRPORolloutContract,
    prompt_text: str,
    prompt_id: str,
    verifiers: VerifierRegistry,
    rng: np.random.Generator,
    allowed_token_ids: Sequence[int] | None = None,
    stop_token_ids: Sequence[int] = DEFAULT_STOP_TOKEN_IDS,
    degenerate_policy: DegenerateGroupPolicy = DegenerateGroupPolicy.SKIP_UPDATE,
    advantage_eps: float = 1e-8,
    advantage_zero_tolerance: float = 1e-12,
    sampling_timeout_ms: int | None = None,
    remaining_token_budget: int | None = None,
    abort_check: Callable[[], bool] | None = None,
    wall_clock: Callable[[], float] = time.monotonic,
) -> GRPOPromptGroup:
    """Sample and verify one full rollout group against a frozen contract.

    Every rollout is attempted exactly once. Timeouts, failures and empty
    completions are preserved with reward floor ``0.0`` and status metadata;
    they remain in the group's reward mean/std and evaluation denominator.
    ``abort_check`` is polled between rollouts and between generated tokens; an
    abort raises :class:`RolloutCancelledError` without returning a partial
    group so cancellation never produces a partial update or artifact.
    """

    if contract.prompt_id != prompt_id:
        raise TrainingContractError(
            f"rollout contract prompt_id {contract.prompt_id!r} != {prompt_id!r}"
        )
    if not isinstance(backend, ReferenceTransformer):
        raise TrainingContractError("rollout sampling requires the M5·3 reference backend")
    if not isinstance(verifiers, VerifierRegistry):
        raise TrainingContractError("rollout sampling requires a VerifierRegistry")
    resolved_allowed = validate_allowed_token_ids(
        allowed_token_ids, vocab_size=backend.config.vocab_size
    )
    stop_ids = {int(token) for token in stop_token_ids}
    for token in stop_ids:
        if token < 0 or token >= backend.config.vocab_size:
            raise TrainingContractError(
                f"stop token id {token} is outside vocab size {backend.config.vocab_size}"
            )
    prompt_token_ids = encode_rollout_prompt(prompt_text)
    max_new_tokens = contract.max_new_tokens
    if len(prompt_token_ids) + max_new_tokens > backend.config.max_seq_len:
        raise TrainingContractError(
            f"prompt ({len(prompt_token_ids)} tokens) plus max_new_tokens "
            f"({max_new_tokens}) exceeds model max_seq_len "
            f"{backend.config.max_seq_len}; silent truncation is forbidden"
        )
    if sampling_timeout_ms is not None and sampling_timeout_ms < 1:
        raise TrainingContractError("sampling_timeout_ms must be positive when given")
    assert contract.group_size >= 2
    assert math.isfinite(contract.temperature) and contract.temperature > 0.0
    assert 0.0 < contract.top_p <= 1.0

    batch_digest = hashlib.sha256(
        f"{contract.contract_id}:{contract.seed}:{contract.group_size}".encode()
    ).hexdigest()[:16]
    batch_id = f"grpo-batch-{batch_digest}"
    details: list[GRPORolloutDetail] = []
    samples: list[GRPORolloutSample] = []
    tokens_used = 0
    tokenizer = backend.tokenizer

    for index in range(contract.group_size):
        if abort_check is not None and abort_check():
            raise RolloutCancelledError("cancellation requested before rollout sampling")
        if remaining_token_budget is not None and tokens_used >= remaining_token_budget:
            raise TrainingBudgetExceededError(
                f"GRPO rollout token budget {remaining_token_budget} exhausted "
                f"before rollout {index} of group for prompt {prompt_id!r}",
                stage="max_rollout_tokens_per_job",
                limit=float(remaining_token_budget),
                actual=float(tokens_used),
            )
        start_clock = wall_clock()
        status = RolloutStatus.COMPLETED
        truncated = False
        failure_detail = ""
        completion_tokens: list[int] = []
        old_logprobs: list[float] = []
        sampled_count = 0
        try:
            prefill = backend.forward(prompt_token_ids, return_cache=True)
            cache = prefill.kv_cache
            if cache is None:  # pragma: no cover - defensive
                raise TrainingContractError("reference backend returned no KV cache")
            next_logits = prefill.raw_logits[0, -1, :]
            for step in range(max_new_tokens):
                if abort_check is not None and abort_check():
                    raise RolloutCancelledError(
                        "cancellation requested during rollout sampling"
                    )
                if (
                    sampling_timeout_ms is not None
                    and (wall_clock() - start_clock) * 1000.0 > sampling_timeout_ms
                ):
                    status = RolloutStatus.TIMEOUT
                    failure_detail = (
                        f"sampling wall budget {sampling_timeout_ms} ms exceeded"
                    )
                    break
                if remaining_token_budget is not None and tokens_used >= remaining_token_budget:
                    raise TrainingBudgetExceededError(
                        f"GRPO rollout token budget {remaining_token_budget} exhausted "
                        f"while sampling rollout {index} of prompt {prompt_id!r}",
                        stage="max_rollout_tokens_per_job",
                        limit=float(remaining_token_budget),
                        actual=float(tokens_used),
                    )
                token_id, old_logprob = _sample_from_policy(
                    logits=next_logits,
                    allowed_token_ids=resolved_allowed,
                    temperature=float(contract.temperature),
                    top_p=float(contract.top_p),
                    rng=rng,
                )
                sampled_count += 1
                tokens_used += 1
                if token_id in stop_ids:
                    break
                completion_tokens.append(token_id)
                old_logprobs.append(old_logprob)
                if step == max_new_tokens - 1:
                    truncated = True
                    break
                next_position = len(prompt_token_ids) + step
                if next_position >= backend.config.max_seq_len:
                    truncated = True
                    break
                step_result = backend.forward(
                    (token_id,),
                    positions=(next_position,),
                    kv_cache=cache,
                    return_cache=True,
                )
                assert step_result.kv_cache is not None
                cache = step_result.kv_cache
                next_logits = step_result.raw_logits[0, -1, :]
            if status is RolloutStatus.COMPLETED and not completion_tokens:
                status = RolloutStatus.EMPTY
                failure_detail = "completion produced zero tokens"
        except RolloutCancelledError:
            raise
        except TrainingBudgetExceededError:
            raise
        except Exception as exc:
            status = RolloutStatus.FAILED
            failure_detail = f"{type(exc).__name__}: {exc}"[:1_000]

        completion_text = (
            tokenizer.decode_bytes_only(completion_tokens)
            if completion_tokens
            else ""
        )
        verifier_config: dict[str, Any] = {
            **dict(contract.reward_verifier_config),
            "prompt_id": prompt_id,
        }
        verifier_id = contract.reward_verifier_id
        reward = 0.0
        verifier_passed = False
        verifier_detail = ""
        components: dict[str, float] = {
            "non_trainable_rollout": 1.0 if status is not RolloutStatus.COMPLETED else 0.0
        }
        if status is RolloutStatus.COMPLETED:
            verifier_detail = f"status={status.value}"
            try:
                verification: RewardVerification = verifiers.verify(
                    verifier_id,
                    prompt=prompt_text,
                    completion_text=completion_text,
                    config=verifier_config,
                )
                if not math.isfinite(float(verification.reward)):
                    raise TrainingContractError("verifier returned a non-finite reward")
                reward = float(verification.reward)
                verifier_passed = bool(verification.passed)
                verifier_detail = verification.detail
                components = {
                    str(key): float(value)
                    for key, value in verification.components.items()
                }
            except TimeoutError as exc:
                status = RolloutStatus.TIMEOUT
                reward = 0.0
                verifier_passed = False
                verifier_detail = ""
                failure_detail = f"verifier timeout: {exc}"[:1_000]
                components = {"non_trainable_rollout": 1.0}
            except Exception as exc:
                status = RolloutStatus.FAILED
                reward = 0.0
                verifier_passed = False
                verifier_detail = ""
                failure_detail = f"verifier failure: {type(exc).__name__}: {exc}"[:1_000]
                components = {"non_trainable_rollout": 1.0}
        else:
            verifier_detail = failure_detail or f"status={status.value}"

        sample_id = f"{batch_id}-s{index:03d}"
        token_mask = tuple(True for _ in completion_tokens)
        logprob_sum = float(sum(old_logprobs)) if old_logprobs else 0.0
        sample = GRPORolloutSample(
            sample_id=sample_id,
            prompt_id=prompt_id,
            completion_text=completion_text,
            token_ids=tuple(completion_tokens),
            reward=reward,
            reward_components=components,
            verifier_passed=verifier_passed,
            verifier_detail=verifier_detail[:1_000],
            logprob_sum=logprob_sum,
        )
        detail = GRPORolloutDetail(
            sample_id=sample_id,
            index=index,
            status=status,
            truncated=truncated,
            prompt_token_count=len(prompt_token_ids),
            completion_token_count=len(completion_tokens),
            sampled_token_count=sampled_count,
            token_mask=token_mask,
            token_logprobs_old=tuple(old_logprobs),
            completion_token_ids=tuple(completion_tokens),
            reward=reward,
            verifier_passed=verifier_passed,
            verifier_id=verifier_id,
            verifier_detail=verifier_detail[:1_000],
            failure_detail=failure_detail[:1_000],
        )
        samples.append(sample)
        details.append(detail)

    advantage_result = compute_group_advantages(
        rewards=[sample.reward for sample in samples],
        statuses=[detail.status for detail in details],
        normalization=contract.advantage_normalization,
        degenerate_policy=degenerate_policy,
        eps=advantage_eps,
        zero_tolerance=advantage_zero_tolerance,
    )
    batch = RolloutBatch(
        batch_id=batch_id,
        prompt_id=prompt_id,
        contract=contract,
        samples=tuple(samples),
        advantages=advantage_result.advantages,
    )
    counts = _status_counts(details)
    return GRPOPromptGroup(
        group_id=batch_id,
        prompt_id=prompt_id,
        prompt_text_sha256=hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        prompt_token_ids=prompt_token_ids,
        contract=contract,
        batch=batch,
        details=tuple(details),
        advantage_result=advantage_result,
        rollout_tokens_used=tokens_used,
        completed_count=counts["completed"],
        failed_count=counts["failed"],
        timeout_count=counts["timeout"],
        empty_count=counts["empty"],
        total_attempted=len(details),
    )


__all__ = [
    "DEFAULT_STOP_TOKEN_IDS",
    "GRPOPromptGroup",
    "GRPORolloutDetail",
    "RolloutCancelledError",
    "encode_rollout_prompt",
    "sample_rollout_group",
]
