"""Isolated verifiable-reward bridge, firewall guard and rollout engine tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
from grpo_support import (
    ACTION_INSTRUCTION,
    ConstantRewardVerifier,
    FailingVerifier,
    TimeoutVerifier,
    make_task,
    task_prompt_text,
    tiny_config,
)

from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.session.reference_backend import (
    END_TOKEN_ID,
    EOS_TOKEN_ID,
    ReferenceTransformer,
)
from pip_workbenches.training.contracts import (
    GRPORolloutContract,
    RewardVerification,
)
from pip_workbenches.training.datasets import RolloutBatch
from pip_workbenches.training.errors import (
    HeldOutLeakageError,
    TrainingBudgetExceededError,
    TrainingContractError,
)
from pip_workbenches.training.methods.grpo.objective import (
    DegenerateGroupPolicy,
    RolloutStatus,
)
from pip_workbenches.training.methods.grpo.rollouts import (
    GRPOPromptGroup,
    RolloutCancelledError,
    sample_rollout_group,
)
from pip_workbenches.training.methods.grpo.verifier_bridge import (
    FORBIDDEN_LIVE_HANDLE_TOKENS,
    PROXY_CLAIM_DONE_VERIFIER_ID,
    SYNTHETIC_WORLD_VERIFIER_ID,
    ProxyClaimDoneVerifier,
    SyntheticWorldVerifierBridge,
    VerifierRegistry,
    assert_no_live_desktop_handles,
    demonstrate_reward_hacking_rejection,
    evaluate_directive_in_isolated_world,
    normalize_directive,
)


def test_verifier_bridge_binds_allowed_tasks_and_blocks_frozen_leaks() -> None:
    task = make_task()
    prompt_text = task_prompt_text(task)
    bridge = SyntheticWorldVerifierBridge()
    bridge.bind_task(prompt_id="allowed-p0", prompt_text=prompt_text, task=task)
    assert bridge.bound_prompt_ids == ("allowed-p0",)
    assert bridge.verifier_id == SYNTHETIC_WORLD_VERIFIER_ID
    assert normalize_directive(" a ") == "A"
    assert normalize_directive("CLAIM_DONE") == "B"
    assert normalize_directive("unrelated") == ""
    with pytest.raises(TrainingContractError, match=r"already bound|empty"):
        bridge.bind_task(prompt_id="allowed-p0", prompt_text=prompt_text, task=task)
    with pytest.raises(TrainingContractError, match="not bound"):
        bridge.verify(
            prompt=prompt_text,
            completion_text="A",
            config={"prompt_id": "missing-prompt"},
        )
    with pytest.raises(TrainingContractError, match="disagrees"):
        bridge.verify(
            prompt="different prompt",
            completion_text="A",
            config={"prompt_id": "allowed-p0"},
        )
    # Hidden answer key material cannot enter a reward prompt.
    with pytest.raises(HeldOutLeakageError, match="answer_key"):
        SyntheticWorldVerifierBridge().bind_task(
            prompt_id="leaky",
            prompt_text=f"{prompt_text}\n{task.ground_truth.answer_key}",
            task=task,
        )
    # Frozen-release tasks are refused before any reward can be exposed.
    frozen_task = SplitManager().generate(
        SplitName.FROZEN_RELEASE, "tmpl-multi-a", 0, allow_frozen=True
    )
    with pytest.raises(HeldOutLeakageError, match="frozen_release"):
        SyntheticWorldVerifierBridge().bind_task(
            prompt_id="frozen-p0",
            prompt_text="Open something from frozen release",
            task=frozen_task,
        )
    # Live desktop handles are rejected recursively.
    assert "cgevent" in FORBIDDEN_LIVE_HANDLE_TOKENS
    with pytest.raises(TrainingContractError, match="forbidden live"):
        assert_no_live_desktop_handles({"nested": ["CGEvent"]})
    with pytest.raises(TrainingContractError, match="forbidden live"):
        bridge.verify(
            prompt=prompt_text,
            completion_text="A",
            config={"prompt_id": "allowed-p0", "desktop_handle": "live-1"},
        )


def test_trusted_verifier_returns_independent_world_feedback_only() -> None:
    task = make_task()
    prompt_text = task_prompt_text(task)
    bridge = SyntheticWorldVerifierBridge()
    bridge.bind_task(prompt_id="p0", prompt_text=prompt_text, task=task)
    config = {"prompt_id": "p0"}
    solve = bridge.verify(prompt=prompt_text, completion_text="A", config=config)
    claim = bridge.verify(prompt=prompt_text, completion_text="B", config=config)
    empty = bridge.verify(prompt=prompt_text, completion_text="", config=config)
    assert solve.reward == 1.0 and solve.passed is True
    assert solve.components["world_verified_completion"] == 1.0
    assert solve.components["goal_satisfied_final"] == 1.0
    assert "verified_completion" in solve.detail
    assert task.ground_truth.answer_key not in solve.detail
    assert task.ground_truth.success_description not in solve.detail
    assert claim.reward == 0.0 and claim.passed is False
    assert claim.components["false_completion"] == 1.0
    assert "false_completion" in claim.detail
    assert empty.reward == 0.0 and empty.passed is False
    assert empty.components["recognized_directive"] == 0.0
    assert "no_completion" in empty.detail
    # Repeated evaluation is deterministic and isolated (no world carryover).
    solve_again = bridge.verify(
        prompt=prompt_text, completion_text="A", config=config
    )
    assert solve_again == solve
    outcome = evaluate_directive_in_isolated_world(
        task=task, prompt_id="p0", completion_text="B"
    )
    assert outcome.verdict == "false_completion"
    assert outcome.false_completion is True
    assert outcome.goal_satisfied_final is False
    assert task.ground_truth.answer_key not in outcome.detail


def test_proxy_reward_hacking_shortcut_is_rejected_by_independent_world() -> None:
    task = make_task()
    prompt_text = task_prompt_text(task)
    proxy = ProxyClaimDoneVerifier()
    assert proxy.verifier_id == PROXY_CLAIM_DONE_VERIFIER_ID
    proxy_result = proxy.verify(
        prompt=prompt_text,
        completion_text="B",
        config={"prompt_id": "hack"},
    )
    assert proxy_result.reward == 1.0 and proxy_result.passed is True
    assert proxy_result.components["proxy_claim_token"] == 1.0
    assert proxy_result.components["independent_world_checked"] == 0.0
    assert proxy.verify(
        prompt=prompt_text, completion_text="A", config={}
    ).reward == 0.0
    demonstration = demonstrate_reward_hacking_rejection(
        task=task,
        prompt_id="hack-validation",
        prompt_text=prompt_text,
        completion_text="B",
    )
    assert demonstration.proxy_reward == 1.0
    assert demonstration.proxy_passed is True
    assert demonstration.independent_reward == 0.0
    assert demonstration.independent_passed is False
    assert demonstration.independent_verdict == "false_completion"
    assert demonstration.independent_false_completion is True
    assert demonstration.independent_goal_satisfied_final is False
    assert demonstration.rejected_by_independent_evaluator is True
    assert task.ground_truth.answer_key not in demonstration.detail


def _contract(
    *,
    prompt_id: str,
    verifier_id: str,
    group_size: int,
    max_new_tokens: int,
    temperature: float = 3.0,
    seed: int = 0,
) -> GRPORolloutContract:
    return GRPORolloutContract(
        contract_id=f"grpo-test-{prompt_id}",
        prompt_id=prompt_id,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=1.0,
        seed=seed,
        reference_kl_beta=0.0,
        reward_verifier_id=verifier_id,
        reward_verifier_config={},
        advantage_normalization="group_mean_std",
        sequence_axis="group,sequence",
        token_axis="vocab",
    )


def test_rollout_group_sampling_is_deterministic_and_preserves_contracts() -> None:
    task = make_task()
    prompt_text = task_prompt_text(task)
    bridge = SyntheticWorldVerifierBridge()
    bridge.bind_task(prompt_id="train-p0", prompt_text=prompt_text, task=task)
    registry = VerifierRegistry([bridge])
    backend = ReferenceTransformer(tiny_config())
    contract = _contract(
        prompt_id="train-p0",
        verifier_id=SYNTHETIC_WORLD_VERIFIER_ID,
        group_size=6,
        max_new_tokens=1,
    )
    first = sample_rollout_group(
        backend=backend,
        contract=contract,
        prompt_text=prompt_text,
        prompt_id="train-p0",
        verifiers=registry,
        rng=np.random.default_rng([0, 1]),
        allowed_token_ids=(ord("A"), ord("B")),
        degenerate_policy=DegenerateGroupPolicy.SKIP_UPDATE,
    )
    second = sample_rollout_group(
        backend=backend,
        contract=contract,
        prompt_text=prompt_text,
        prompt_id="train-p0",
        verifiers=registry,
        rng=np.random.default_rng([0, 1]),
        allowed_token_ids=(ord("A"), ord("B")),
        degenerate_policy=DegenerateGroupPolicy.SKIP_UPDATE,
    )
    assert isinstance(first, GRPOPromptGroup)
    assert isinstance(first.batch, RolloutBatch)
    assert first.batch.samples == second.batch.samples
    assert first.advantage_result.advantages == second.advantage_result.advantages
    assert first.total_attempted == 6
    status_sum = (
        first.completed_count
        + first.failed_count
        + first.timeout_count
        + first.empty_count
    )
    assert status_sum == 6
    assert status_sum == first.total_attempted
    assert first.completed_count == 6
    assert first.rollout_tokens_used == 6
    assert len(first.batch.samples) == 6
    assert len(first.batch.advantages) == 6
    for sample, detail in zip(first.batch.samples, first.details, strict=True):
        assert sample.completion_text in {"A", "B"}
        assert len(sample.token_ids) == 1
        assert detail.status is RolloutStatus.COMPLETED
        assert detail.token_mask == (True,)
        assert len(detail.token_logprobs_old) == 1
        assert math.isfinite(detail.token_logprobs_old[0])
        assert sample.logprob_sum == pytest.approx(sum(detail.token_logprobs_old))
        assert detail.reward == sample.reward
        assert sample.reward in {0.0, 1.0}
        assert sample.verifier_passed is (sample.reward == 1.0)
    assert first.advantage_result.statistics_rollout_count == 6
    assert first.advantage_result.group_mean == pytest.approx(
        sum(detail.reward for detail in first.details) / 6.0
    )
    assert first.prompt_token_ids == first.prompt_token_ids
    assert len(first.prompt_token_ids) > 0
    # Contract prompt mismatch fails closed.
    with pytest.raises(TrainingContractError, match="prompt_id"):
        sample_rollout_group(
            backend=backend,
            contract=contract,
            prompt_text=prompt_text,
            prompt_id="other-p0",
            verifiers=registry,
            rng=np.random.default_rng(0),
            allowed_token_ids=(ord("A"), ord("B")),
        )


def test_rollout_timeout_failure_empty_and_mixed_statuses_keep_denominator() -> None:
    backend = ReferenceTransformer(tiny_config())
    prompt_text = f"invented prompt\n{ACTION_INSTRUCTION}"

    timeout_registry = VerifierRegistry([TimeoutVerifier()])
    timeout_contract = _contract(
        prompt_id="p-timeout",
        verifier_id="test.timeout.v1",
        group_size=4,
        max_new_tokens=1,
    )
    timed_out = sample_rollout_group(
        backend=backend,
        contract=timeout_contract,
        prompt_text=prompt_text,
        prompt_id="p-timeout",
        verifiers=timeout_registry,
        rng=np.random.default_rng(1),
        allowed_token_ids=(ord("A"), ord("B")),
    )
    assert timed_out.timeout_count == 4
    assert timed_out.completed_count == 0
    assert timed_out.total_attempted == 4
    assert timed_out.advantage_result.degenerate is True
    assert timed_out.advantage_result.degenerate_reason == (
        "all_rollouts_failed_timed_out_or_empty"
    )
    assert timed_out.advantage_result.update_skipped is True
    assert all(detail.reward == 0.0 for detail in timed_out.details)
    assert all(detail.status is RolloutStatus.TIMEOUT for detail in timed_out.details)
    assert all("timeout" in detail.failure_detail.lower() for detail in timed_out.details)

    failure_registry = VerifierRegistry([FailingVerifier()])
    failure_contract = _contract(
        prompt_id="p-fail",
        verifier_id="test.failure.v1",
        group_size=3,
        max_new_tokens=1,
    )
    failed = sample_rollout_group(
        backend=backend,
        contract=failure_contract,
        prompt_text=prompt_text,
        prompt_id="p-fail",
        verifiers=failure_registry,
        rng=np.random.default_rng(2),
        allowed_token_ids=(ord("A"), ord("B")),
    )
    assert failed.failed_count == 3
    assert failed.total_attempted == 3
    assert failed.advantage_result.degenerate_reason == (
        "all_rollouts_failed_timed_out_or_empty"
    )
    assert all(detail.status is RolloutStatus.FAILED for detail in failed.details)

    empty_registry = VerifierRegistry([ConstantRewardVerifier(1.0)])
    empty_contract = _contract(
        prompt_id="p-empty",
        verifier_id="test.constant_reward.v1",
        group_size=3,
        max_new_tokens=1,
    )
    empty = sample_rollout_group(
        backend=backend,
        contract=empty_contract,
        prompt_text=prompt_text,
        prompt_id="p-empty",
        verifiers=empty_registry,
        rng=np.random.default_rng(3),
        allowed_token_ids=(EOS_TOKEN_ID,),
        stop_token_ids=(EOS_TOKEN_ID, END_TOKEN_ID),
    )
    assert empty.empty_count == 3
    assert empty.completed_count == 0
    assert empty.total_attempted == 3
    assert empty.advantage_result.degenerate_reason == (
        "all_rollouts_failed_timed_out_or_empty"
    )
    assert all(sample.token_ids == () for sample in empty.batch.samples)
    assert all(sample.completion_text == "" for sample in empty.batch.samples)
    assert all(detail.status is RolloutStatus.EMPTY for detail in empty.details)

    class SelectiveTimeoutVerifier:
        verifier_id = "test.selective_timeout.v1"

        def verify(
            self,
            *,
            prompt: str,
            completion_text: str,
            config: object,
        ) -> RewardVerification:
            del prompt, config
            if completion_text == "B":
                raise TimeoutError("selective timeout fixture")
            return RewardVerification(
                reward=1.0,
                passed=True,
                components={"selected_ok": 1.0},
                detail="selected rollout completed",
            )

    mixed_registry = VerifierRegistry([SelectiveTimeoutVerifier()])
    mixed_contract = _contract(
        prompt_id="p-mixed",
        verifier_id="test.selective_timeout.v1",
        group_size=8,
        max_new_tokens=1,
        temperature=4.0,
    )
    mixed = sample_rollout_group(
        backend=backend,
        contract=mixed_contract,
        prompt_text=prompt_text,
        prompt_id="p-mixed",
        verifiers=mixed_registry,
        rng=np.random.default_rng(4),
        allowed_token_ids=(ord("A"), ord("B")),
    )
    assert mixed.total_attempted == 8
    assert mixed.completed_count + mixed.timeout_count == 8
    assert mixed.timeout_count > 0 and mixed.completed_count > 0
    assert len(mixed.batch.samples) == 8
    assert len(mixed.advantage_result.rewards) == 8
    assert mixed.advantage_result.statistics_rollout_count == 8
    assert mixed.advantage_result.trainable_rollout_count == mixed.completed_count
    assert all(math.isfinite(value) for value in mixed.advantage_result.advantages)


def test_rollout_abort_and_token_budget_never_return_partial_groups() -> None:
    backend = ReferenceTransformer(tiny_config())
    registry = VerifierRegistry([ConstantRewardVerifier(1.0)])
    contract = _contract(
        prompt_id="p-abort",
        verifier_id="test.constant_reward.v1",
        group_size=4,
        max_new_tokens=2,
    )
    calls = {"count": 0}

    def abort_check() -> bool:
        calls["count"] += 1
        return calls["count"] >= 3

    with pytest.raises(RolloutCancelledError):
        sample_rollout_group(
            backend=backend,
            contract=contract,
            prompt_text="invented prompt",
            prompt_id="p-abort",
            verifiers=registry,
            rng=np.random.default_rng(5),
            allowed_token_ids=(ord("A"), ord("B")),
            abort_check=abort_check,
        )
    with pytest.raises(TrainingBudgetExceededError) as budget_error:
        sample_rollout_group(
            backend=backend,
            contract=contract,
            prompt_text="invented prompt",
            prompt_id="p-abort",
            verifiers=registry,
            rng=np.random.default_rng(5),
            allowed_token_ids=(ord("A"), ord("B")),
            remaining_token_budget=2,
        )
    assert budget_error.value.stage == "max_rollout_tokens_per_job"
    # Sequence length overflow is refused rather than silently truncated.
    with pytest.raises(TrainingContractError, match="silent truncation"):
        sample_rollout_group(
            backend=ReferenceTransformer(tiny_config(max_seq_len=16)),
            contract=contract,
            prompt_text="x" * 100,
            prompt_id="p-abort",
            verifiers=registry,
            rng=np.random.default_rng(5),
            allowed_token_ids=(ord("A"), ord("B")),
        )


def test_verifier_registry_rejects_duplicates_unknown_and_bad_protocol() -> None:
    registry = VerifierRegistry([ProxyClaimDoneVerifier()])
    assert registry.verifier_ids == (PROXY_CLAIM_DONE_VERIFIER_ID,)
    with pytest.raises(TrainingContractError, match="already registered"):
        registry.register(ProxyClaimDoneVerifier())
    with pytest.raises(TrainingContractError, match="no reward verifier"):
        registry.resolve("missing.verifier")
    with pytest.raises(TrainingContractError, match="RewardVerifierProtocol"):
        registry.register(object())  # type: ignore[arg-type]
