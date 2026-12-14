"""Hand-checked pinned GRPO math: advantages, clipping, KL honesty and masks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pip_workbenches.training.errors import TrainingContractError
from pip_workbenches.training.methods.grpo.objective import (
    GRPO_ALGORITHM_REFERENCE,
    GRPO_LOSS_DEFINITION,
    GRPO_MASK_AXES,
    GRPO_SEQUENCE_AXES,
    GRPO_TOKEN_AXIS,
    GRPO_VARIANT_ID,
    GRPO_VARIANT_SPEC,
    DegenerateGroupPolicy,
    KLEstimator,
    RolloutStatus,
    compute_group_advantages,
    compute_grpo_loss_from_logprobs,
    masked_policy_log_probs,
    masked_policy_probabilities,
    token_logprob_from_logits,
    token_logprobs_for_sequence,
    validate_allowed_token_ids,
)


def test_pinned_grpo_variant_spec_declares_axes_units_and_policy_identities() -> None:
    spec = GRPO_VARIANT_SPEC
    assert spec.variant_id == GRPO_VARIANT_ID
    assert "DeepSeekMath" in spec.algorithm_reference
    assert GRPO_ALGORITHM_REFERENCE in spec.algorithm_reference
    assert GRPO_LOSS_DEFINITION == "grpo_group_relative_clipped_surrogate_v1"
    assert spec.sequence_axes == GRPO_SEQUENCE_AXES == ("group", "seq")
    assert spec.mask_axes == GRPO_MASK_AXES == ("group", "sequence")
    assert spec.token_axis == GRPO_TOKEN_AXIS == "vocab"
    assert spec.reward_units == "reward_units"
    assert spec.advantage_units == "reward_units"
    assert spec.logprob_units == "nats"
    assert spec.kl_units == "nats"
    assert spec.default_degenerate_group_policy is DegenerateGroupPolicy.SKIP_UPDATE
    assert "old policy" in spec.old_policy_identity
    assert "current policy" in spec.current_policy_identity
    assert "frozen reference" in spec.reference_policy_identity
    assert "proxy" in spec.reward_hacking_note.lower()
    assert "independent" in spec.reward_hacking_note.lower()
    descriptor = spec.descriptor()
    assert descriptor["variant_id"] == GRPO_VARIANT_ID
    assert descriptor["sequence_axes"] == ["group", "seq"]
    assert descriptor["kl_estimator_options"] == ["schulman_k3_nats", "none"]


def test_group_relative_advantage_hand_checked_and_normalization_none() -> None:
    result = compute_group_advantages(
        rewards=[1.0, 0.0, 0.0, 1.0],
        statuses=[
            RolloutStatus.COMPLETED,
            RolloutStatus.COMPLETED,
            RolloutStatus.COMPLETED,
            RolloutStatus.COMPLETED,
        ],
        eps=1e-8,
    )
    assert result.group_mean == pytest.approx(0.5)
    assert result.group_std == pytest.approx(0.5)
    assert result.degenerate is False
    assert result.degenerate_reason is None
    assert result.update_skipped is False
    expected = (
        0.5 / (0.5 + 1e-8),
        -0.5 / (0.5 + 1e-8),
        -0.5 / (0.5 + 1e-8),
        0.5 / (0.5 + 1e-8),
    )
    assert result.advantages == pytest.approx(expected)
    assert all(math.isfinite(value) for value in result.advantages)
    raw = compute_group_advantages(
        rewards=[1.0, 2.0, 3.0],
        statuses=[RolloutStatus.COMPLETED] * 3,
        normalization="none",
    )
    assert raw.advantages == (1.0, 2.0, 3.0)
    assert raw.degenerate is False
    assert raw.update_skipped is False


def test_zero_variance_group_skips_update_without_dividing_by_zero() -> None:
    skipped = compute_group_advantages(
        rewards=[1.0, 1.0, 1.0],
        statuses=[RolloutStatus.COMPLETED] * 3,
        degenerate_policy=DegenerateGroupPolicy.SKIP_UPDATE,
    )
    assert skipped.degenerate is True
    assert skipped.degenerate_reason == "zero_variance_group"
    assert skipped.update_skipped is True
    assert skipped.advantages == (0.0, 0.0, 0.0)
    assert math.isfinite(skipped.group_std) and skipped.group_std == 0.0
    fallback = compute_group_advantages(
        rewards=[1.0, 1.0, 1.0],
        statuses=[RolloutStatus.COMPLETED] * 3,
        degenerate_policy=DegenerateGroupPolicy.ZERO_ADVANTAGE,
    )
    assert fallback.degenerate is True
    assert fallback.update_skipped is False
    assert fallback.advantages == (0.0, 0.0, 0.0)
    assert all(math.isfinite(value) for value in fallback.advantages)


def test_all_failed_timeout_empty_and_mixed_groups_keep_denominators() -> None:
    all_bad = compute_group_advantages(
        rewards=[0.0, 0.0, 0.0],
        statuses=[
            RolloutStatus.FAILED,
            RolloutStatus.TIMEOUT,
            RolloutStatus.EMPTY,
        ],
    )
    assert all_bad.degenerate is True
    assert all_bad.degenerate_reason == "all_rollouts_failed_timed_out_or_empty"
    assert all_bad.update_skipped is True
    assert all_bad.advantages == (0.0, 0.0, 0.0)
    assert all_bad.statistics_rollout_count == 3
    assert all_bad.trainable_rollout_count == 0
    assert all_bad.statuses == (
        RolloutStatus.FAILED,
        RolloutStatus.TIMEOUT,
        RolloutStatus.EMPTY,
    )
    mixed = compute_group_advantages(
        rewards=[1.0, 0.0, 0.0, 0.0],
        statuses=[
            RolloutStatus.COMPLETED,
            RolloutStatus.TIMEOUT,
            RolloutStatus.EMPTY,
            RolloutStatus.FAILED,
        ],
        eps=1e-8,
    )
    assert mixed.statistics_rollout_count == 4
    assert mixed.trainable_rollout_count == 1
    assert mixed.group_mean == pytest.approx(0.25)
    assert mixed.group_std == pytest.approx(math.sqrt(0.1875))
    assert len(mixed.advantages) == 4
    assert all(math.isfinite(value) for value in mixed.advantages)
    with pytest.raises(TrainingContractError):
        compute_group_advantages(
            rewards=[1.0, float("nan")],
            statuses=[RolloutStatus.COMPLETED] * 2,
        )
    with pytest.raises(TrainingContractError):
        compute_group_advantages(
            rewards=[1.0, 0.0],
            statuses=[RolloutStatus.COMPLETED],
        )
    with pytest.raises(TrainingContractError):
        compute_group_advantages(
            rewards=[1.0, 0.0],
            statuses=[RolloutStatus.COMPLETED] * 2,
            normalization="bad",  # type: ignore[arg-type]
        )


def test_hand_checked_surrogate_loss_clipping_and_gradients() -> None:
    r0a, r0b = 1.1, 0.9
    r1a, r1b = 1.05, 0.8
    result = compute_grpo_loss_from_logprobs(
        advantages=[1.0, -1.0],
        old_logprobs=[[0.0, 0.0], [0.0, 0.0]],
        current_logprobs=[
            [math.log(r0a), math.log(r0b)],
            [math.log(r1a), math.log(r1b)],
        ],
        token_masks=[[True, True], [True, True]],
        clip_epsilon=0.2,
        kl_coef=0.0,
    )
    surrogate_sum = -(r0a + r0b) + (r1a + r1b)
    expected_loss = surrogate_sum / 4.0
    assert result.total_loss == pytest.approx(expected_loss)
    assert result.surrogate_loss == pytest.approx(expected_loss)
    assert result.active_tokens == 4
    assert result.clipped_tokens == 0
    assert result.kl_applied is False
    assert result.kl_divergence_nats == 0.0
    assert result.kl_penalty == 0.0
    assert result.kl_absent_reason is not None
    assert "kl_coef=0" in result.kl_absent_reason
    assert np.allclose(
        np.asarray(result.dloss_dlogprob),
        np.asarray(
            (
                (-r0a / 4.0, -r0b / 4.0),
                (r1a / 4.0, r1b / 4.0),
            )
        ),
        atol=1e-12,
    )
    assert result.ratio_min == pytest.approx(0.8)
    assert result.ratio_max == pytest.approx(max(r0a, r1a))


def test_clipped_branch_has_zero_gradient_and_opposite_direction_keeps_gradient() -> None:
    positive = compute_grpo_loss_from_logprobs(
        advantages=[1.0],
        old_logprobs=[[0.0, 0.0]],
        current_logprobs=[[math.log(1.5), math.log(0.5)]],
        token_masks=[[True, True]],
        clip_epsilon=0.2,
        kl_coef=0.0,
    )
    # token0 ratio 1.5 > 1.2 has clipped branch selected (gradient 0); token1
    # ratio 0.5 < lower is outside the clip interval but min selects unclipped
    # r*A = 0.5*A, so its gradient remains -r*A.
    assert positive.clipped_tokens == 2
    assert positive.surrogate_loss == pytest.approx((-1.2 - 0.5) / 2.0)
    assert positive.dloss_dlogprob[0] == pytest.approx((0.0, -0.5 / 2.0))
    negative = compute_grpo_loss_from_logprobs(
        advantages=[-1.0],
        old_logprobs=[[0.0, 0.0]],
        current_logprobs=[[math.log(0.5), math.log(1.5)]],
        token_masks=[[True, True]],
        clip_epsilon=0.2,
        kl_coef=0.0,
    )
    # A<0: ratio 0.5 < 0.8 had clipped branch selected (gradient 0); ratio
    # 1.5 > 1.2 keeps unclipped min(1.5*-1, 1.2*-1) = -1.5 and gradient -r*A.
    assert negative.clipped_tokens == 2
    assert negative.surrogate_loss == pytest.approx((0.8 + 1.5) / 2.0)
    assert negative.dloss_dlogprob[0] == pytest.approx((0.0, 1.5 / 2.0))


def test_token_mask_isolates_positions_and_empty_mask_is_safe() -> None:
    masked = compute_grpo_loss_from_logprobs(
        advantages=[1.0, -1.0],
        old_logprobs=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        current_logprobs=[
            [math.log(1.1), math.log(99.0), math.log(1.05)],
            [math.log(0.9), math.log(88.0), math.log(0.95)],
        ],
        token_masks=[[True, False, True], [True, False, True]],
        clip_epsilon=0.2,
        kl_coef=0.0,
    )
    assert masked.active_tokens == 4
    assert masked.dloss_dlogprob[0][1] == 0.0
    assert masked.dloss_dlogprob[1][1] == 0.0
    assert masked.surrogate_loss == pytest.approx(
        (-(1.1 + 1.05) + (0.9 + 0.95)) / 4.0
    )
    empty = compute_grpo_loss_from_logprobs(
        advantages=[1.0, -1.0],
        old_logprobs=[[0.0, 0.0], [0.0, 0.0]],
        current_logprobs=[[0.5, 0.5], [0.5, 0.5]],
        token_masks=[[False, False], [False, False]],
        clip_epsilon=0.2,
        kl_coef=0.0,
    )
    assert empty.active_tokens == 0
    assert empty.total_loss == 0.0
    assert empty.dloss_dlogprob == ((0.0, 0.0), (0.0, 0.0))
    assert math.isfinite(empty.total_loss)


def test_k3_kl_estimator_is_nonnegative_absent_at_zero_and_finite_difference_checked() -> None:
    advantages = [1.0, -1.0]
    old = [[0.0, 0.0], [0.0, 0.0]]
    current = [[math.log(1.1), math.log(0.9)], [math.log(1.0), math.log(1.2)]]
    reference = [[math.log(1.05), math.log(0.95)], [math.log(1.1), math.log(1.15)]]
    masks = [[True, True], [True, True]]
    result = compute_grpo_loss_from_logprobs(
        advantages=advantages,
        old_logprobs=old,
        current_logprobs=current,
        token_masks=masks,
        reference_logprobs=reference,
        clip_epsilon=0.2,
        kl_coef=0.1,
        kl_estimator=KLEstimator.SCHULMAN_K3_NATS,
    )
    assert result.kl_applied is True
    assert result.kl_absent_reason is None
    assert result.kl_divergence_nats >= 0.0
    assert result.kl_penalty == pytest.approx(0.1 * result.kl_divergence_nats)
    assert result.total_loss == pytest.approx(
        result.surrogate_loss + result.kl_penalty
    )
    # Finite-difference check of dloss/dlogprob including the k3 term.
    step = 1e-6
    for row in range(2):
        for column in range(2):
            plus = [list(r) for r in current]
            minus = [list(r) for r in current]
            plus[row][column] += step
            minus[row][column] -= step
            loss_plus = compute_grpo_loss_from_logprobs(
                advantages=advantages,
                old_logprobs=old,
                current_logprobs=plus,
                token_masks=masks,
                reference_logprobs=reference,
                clip_epsilon=0.2,
                kl_coef=0.1,
                kl_estimator=KLEstimator.SCHULMAN_K3_NATS,
            ).total_loss
            loss_minus = compute_grpo_loss_from_logprobs(
                advantages=advantages,
                old_logprobs=old,
                current_logprobs=minus,
                token_masks=masks,
                reference_logprobs=reference,
                clip_epsilon=0.2,
                kl_coef=0.1,
                kl_estimator=KLEstimator.SCHULMAN_K3_NATS,
            ).total_loss
            numeric = (loss_plus - loss_minus) / (2.0 * step)
            assert result.dloss_dlogprob[row][column] == pytest.approx(
                numeric, abs=1e-5
            )


def test_kl_requirements_and_estimator_contract_fail_closed() -> None:
    current = [[0.0]]
    with pytest.raises(TrainingContractError, match="requires"):
        compute_grpo_loss_from_logprobs(
            advantages=[1.0],
            old_logprobs=[[0.0]],
            current_logprobs=current,
            token_masks=[[True]],
            reference_logprobs=None,
            kl_coef=0.1,
            kl_estimator=KLEstimator.SCHULMAN_K3_NATS,
        )
    with pytest.raises(TrainingContractError, match="requires an explicit KL estimator"):
        compute_grpo_loss_from_logprobs(
            advantages=[1.0],
            old_logprobs=[[0.0]],
            current_logprobs=current,
            token_masks=[[True]],
            reference_logprobs=[[0.0]],
            kl_coef=0.1,
            kl_estimator=KLEstimator.NONE,
        )
    absent = compute_grpo_loss_from_logprobs(
        advantages=[1.0],
        old_logprobs=[[0.0]],
        current_logprobs=current,
        token_masks=[[True]],
        kl_coef=0.0,
        kl_estimator=KLEstimator.NONE,
    )
    assert absent.kl_applied is False
    assert absent.kl_absent_reason is not None
    assert "kl_coef=0" in absent.kl_absent_reason
    with pytest.raises(TrainingContractError, match="finite"):
        compute_grpo_loss_from_logprobs(
            advantages=[1.0],
            old_logprobs=[[0.0]],
            current_logprobs=[[float("nan")]],
            token_masks=[[True]],
            kl_coef=0.0,
        )
    with pytest.raises(TrainingContractError):
        compute_grpo_loss_from_logprobs(
            advantages=[1.0],
            old_logprobs=[[0.0]],
            current_logprobs=[[0.0]],
            token_masks=[[True]],
            clip_epsilon=1.5,
        )


def test_policy_logprob_helpers_respect_allowed_action_vocabulary() -> None:
    logits = np.array([0.2, -0.4, 1.1, 0.0], dtype=np.float64)
    probs = masked_policy_probabilities(logits, (0, 2))
    assert probs[1] == 0.0 and probs[3] == 0.0
    assert float(np.sum(probs)) == pytest.approx(1.0)
    log_probs = masked_policy_log_probs(logits, (0, 2))
    assert log_probs[1] == -math.inf
    assert math.isfinite(float(log_probs[0]))
    assert token_logprob_from_logits(logits, 2, allowed_token_ids=(0, 2)) == pytest.approx(
        float(log_probs[2])
    )
    with pytest.raises(TrainingContractError):
        token_logprob_from_logits(logits, 1, allowed_token_ids=(0, 2))
    matrix = np.asarray([logits, logits], dtype=np.float64)[None, :, :]
    values = token_logprobs_for_sequence(
        matrix, target_ids=[0, 2], positions=[0, 1], allowed_token_ids=(0, 2)
    )
    assert len(values) == 2
    assert all(math.isfinite(value) for value in values)
    assert validate_allowed_token_ids((0, 2), vocab_size=4) == (0, 2)
    assert validate_allowed_token_ids((), vocab_size=4) is None
    with pytest.raises(TrainingContractError):
        validate_allowed_token_ids((0, 0), vocab_size=4)
    with pytest.raises(TrainingContractError):
        validate_allowed_token_ids((9,), vocab_size=4)
