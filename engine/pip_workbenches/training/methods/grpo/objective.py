"""Pinned GRPO objective, group-relative advantages and token-level math (M8·3).

The variant implemented here is explicitly pinned to the DeepSeekMath GRPO
formulation (Shao et al., 2024):

* group-relative advantage ``A_i = (R_i - mean_G(R)) / (std_G(R) + eps)``
  using the population standard deviation over every rollout in the group
  (failed, timed-out and empty rollouts stay in the group reward statistics and
  in evaluation denominators; they never contribute training tokens);
* token-mean PPO-style clipped importance-ratio surrogate using the old policy
  and current policy log-probabilities:
  ``L_surr = -mean_active_tokens(min(r_t * A_i, clip(r_t, 1-eps, 1+eps) * A_i))``
  with ``r_t = exp(log pi_theta(a_t|s_t) - log pi_old(a_t|s_t))``;
* optional frozen-reference KL penalty with the explicit non-negative Schulman
  k3 estimator in nats:
  ``k3 = exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1``.
  When ``kl_coef == 0`` the KL term is honestly absent and carries an explicit
  ``kl_absent_reason`` string instead of fabricating a value.

All distributions are computed over an optional allowed action vocabulary mask
(``nats`` log-probabilities over the masked vocabulary). Masked prompt/padding
positions contribute neither loss nor gradient.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.training.errors import TrainingContractError

GRPO_VARIANT_ID: Final = "deepseekmath_grpo_group_relative_clip_v1"
GRPO_ALGORITHM_REFERENCE: Final = (
    "Shao et al., 2024, DeepSeekMath GRPO (group-relative advantage, "
    "PPO-style clipped importance ratio, optional frozen-reference KL)"
)
GRPO_LOSS_DEFINITION: Final = "grpo_group_relative_clipped_surrogate_v1"
GRPO_SEQUENCE_AXES: Final = ("group", "seq")
GRPO_MASK_AXES: Final = ("group", "sequence")
GRPO_TOKEN_AXIS: Final = "vocab"
GRPO_REWARD_UNITS: Final = "reward_units"
GRPO_LOGPROB_UNITS: Final = "nats"


class RolloutStatus(StrEnum):
    """Terminal status of one rollout attempt; every attempt is preserved."""

    COMPLETED = "completed"
    EMPTY = "empty"
    TIMEOUT = "timeout"
    FAILED = "failed"


class DegenerateGroupPolicy(StrEnum):
    """Declared safe policy for degenerate rollout groups (zero variance/failures)."""

    SKIP_UPDATE = "skip_update"
    ZERO_ADVANTAGE = "zero_advantage"


class KLEstimator(StrEnum):
    """Explicit reference-KL estimator options."""

    SCHULMAN_K3_NATS = "schulman_k3_nats"
    NONE = "none"


GRPO_KL_ABSENT_AT_ZERO_COEF: Final = (
    "kl_coef=0: frozen-reference KL penalty is absent, so no KL estimator is "
    "applied and kl_divergence is reported as 0 nats"
)


class GRPOVariantSpec(StrictModel):
    """Pinned, inspectable declaration of the GRPO variant and its axes/units."""

    schema_version: Literal["m8.3.grpo_variant_spec.v1"] = "m8.3.grpo_variant_spec.v1"
    variant_id: Literal["deepseekmath_grpo_group_relative_clip_v1"] = (
        "deepseekmath_grpo_group_relative_clip_v1"
    )
    algorithm_reference: str = GRPO_ALGORITHM_REFERENCE
    advantage_definition: Literal["group_relative_mean_std_population"] = (
        "group_relative_mean_std_population"
    )
    advantage_formula: str = "A_i = (R_i - mean_G(R)) / (std_G(R) + eps)"
    objective_definition: Literal[
        "token_mean_ppo_clipped_surrogate_plus_optional_reference_kl"
    ] = "token_mean_ppo_clipped_surrogate_plus_optional_reference_kl"
    surrogate_formula: str = (
        "L_surr = -mean_active_tokens(min(r_t*A_i, clip(r_t,1-eps,1+eps)*A_i)); "
        "r_t = exp(log pi_theta(a_t|s_t) - log pi_old(a_t|s_t))"
    )
    kl_formula: str = (
        "k3 = exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1; "
        "L_kl = kl_coef * mean_active_tokens(k3)"
    )
    old_policy_identity: str = (
        "old policy pi_old: rollout-time policy snapshot whose per-token "
        "log-probabilities were recorded while sampling each group"
    )
    current_policy_identity: str = (
        "current policy pi_theta: trainable cloned/LoRA backend evaluated during "
        "the gradient step; the only policy mutated by the optimizer"
    )
    reference_policy_identity: str = (
        "frozen reference policy pi_ref: separate backend loaded from the "
        "immutable base checkpoint; never updated by the optimizer"
    )
    token_normalization: Literal["global_active_token_mean"] = (
        "global_active_token_mean"
    )
    sequence_axes: tuple[str, ...] = GRPO_SEQUENCE_AXES
    mask_axes: tuple[str, ...] = GRPO_MASK_AXES
    token_axis: Literal["vocab"] = "vocab"
    reward_units: str = GRPO_REWARD_UNITS
    advantage_units: str = GRPO_REWARD_UNITS
    logprob_units: str = GRPO_LOGPROB_UNITS
    kl_units: str = GRPO_LOGPROB_UNITS
    surrogate_loss_units: str = GRPO_REWARD_UNITS
    total_loss_units: str = "reward_units + kl_coef * nats"
    default_degenerate_group_policy: DegenerateGroupPolicy = (
        DegenerateGroupPolicy.SKIP_UPDATE
    )
    kl_estimator_options: tuple[str, ...] = (
        KLEstimator.SCHULMAN_K3_NATS.value,
        KLEstimator.NONE.value,
    )
    reward_hacking_note: str = (
        "Proxy/editable reward shortcuts can be rewarded by a flawed verifier; "
        "independent isolated M0·2 world evaluation is authoritative and must "
        "reject candidates whose actual world state is wrong."
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for field in ("sequence_axes", "mask_axes", "kl_estimator_options"):
            value = result.get(field)
            if isinstance(value, list):
                result[field] = tuple(value)
        return result

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe pinned variant descriptor for lesson exports/traces."""

        return self.model_dump(mode="json")


GRPO_VARIANT_SPEC: Final = GRPOVariantSpec()


class GroupAdvantageResult(StrictModel):
    """Group-relative advantage computation result with explicit degeneracy."""

    rewards: tuple[float, ...]
    statuses: tuple[RolloutStatus, ...]
    advantages: tuple[float, ...]
    statistics_rollout_count: int = Field(ge=1)
    trainable_rollout_count: int = Field(ge=0)
    group_mean: float
    group_std: float
    normalization: Literal["group_mean_std", "none"]
    degenerate: bool
    degenerate_reason: str | None = None
    degenerate_policy: DegenerateGroupPolicy
    update_skipped: bool
    eps: float = Field(gt=0.0)
    zero_tolerance: float = Field(ge=0.0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for field in ("rewards", "statuses", "advantages"):
            value = result.get(field)
            if isinstance(value, list):
                result[field] = tuple(value)
        return result

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe advantage descriptor."""

        return self.model_dump(mode="json")


def compute_group_advantages(
    *,
    rewards: Sequence[float],
    statuses: Sequence[RolloutStatus | str],
    normalization: Literal["group_mean_std", "none"] = "group_mean_std",
    degenerate_policy: DegenerateGroupPolicy = DegenerateGroupPolicy.SKIP_UPDATE,
    eps: float = 1e-8,
    zero_tolerance: float = 1e-12,
) -> GroupAdvantageResult:
    """Compute group-relative advantages without ever dividing by zero.

    Every rollout reward (including failed, timed-out and empty rollouts) is
    included in the group mean and population standard deviation. Failed,
    timed-out and empty rollouts carry no trainable completion tokens, and when
    all rollouts are non-completed (or a normalized group has zero variance)
    the group is explicitly marked degenerate. ``skip_update`` (default) zeroes
    the advantages and sets ``update_skipped=True``; the declared
    ``zero_advantage`` fallback keeps zero advantages without a division.
    """

    reward_tuple = tuple(float(value) for value in rewards)
    if not reward_tuple:
        raise TrainingContractError("GRPO advantage computation requires at least one rollout")
    if len(statuses) != len(reward_tuple):
        raise TrainingContractError("GRPO reward and status counts disagree")
    parsed_statuses = tuple(
        status if isinstance(status, RolloutStatus) else RolloutStatus(str(status))
        for status in statuses
    )
    for reward in reward_tuple:
        if not math.isfinite(reward):
            raise TrainingContractError("GRPO rewards must be finite")
    if normalization not in {"group_mean_std", "none"}:
        raise TrainingContractError(
            f"unsupported GRPO advantage normalization {normalization!r}"
        )
    if not math.isfinite(eps) or eps <= 0.0:
        raise TrainingContractError("GRPO advantage eps must be finite and positive")
    if not math.isfinite(zero_tolerance) or zero_tolerance < 0.0:
        raise TrainingContractError("GRPO advantage zero_tolerance must be non-negative")

    count = len(reward_tuple)
    mean = sum(reward_tuple) / count
    variance = sum((reward - mean) ** 2 for reward in reward_tuple) / count
    std = math.sqrt(max(0.0, variance))
    trainable_count = sum(
        1 for status in parsed_statuses if status is RolloutStatus.COMPLETED
    )
    all_non_completed = trainable_count == 0
    degenerate_reason: str | None = None
    if all_non_completed:
        degenerate_reason = "all_rollouts_failed_timed_out_or_empty"
    elif normalization == "group_mean_std" and std <= zero_tolerance:
        degenerate_reason = "zero_variance_group"
    degenerate = degenerate_reason is not None
    if degenerate:
        advantages = tuple(0.0 for _ in reward_tuple)
        update_skipped = degenerate_policy is DegenerateGroupPolicy.SKIP_UPDATE
    else:
        update_skipped = False
        if normalization == "none":
            advantages = reward_tuple
        else:
            advantages = tuple(
                (reward - mean) / (std + eps) for reward in reward_tuple
            )
    if any(not math.isfinite(value) for value in advantages):
        raise TrainingContractError("GRPO advantage computation produced non-finite values")
    return GroupAdvantageResult(
        rewards=reward_tuple,
        statuses=parsed_statuses,
        advantages=advantages,
        statistics_rollout_count=count,
        trainable_rollout_count=trainable_count,
        group_mean=float(mean),
        group_std=float(std),
        normalization=normalization,
        degenerate=degenerate,
        degenerate_reason=degenerate_reason,
        degenerate_policy=degenerate_policy,
        update_skipped=update_skipped,
        eps=float(eps),
        zero_tolerance=float(zero_tolerance),
    )


class GRPOLossResult(StrictModel):
    """Token-level GRPO loss, KL honesty metadata and dloss/dlogprob coefficients."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for field in ("dloss_dlogprob", "token_masks"):
            value = result.get(field)
            if isinstance(value, list):
                result[field] = tuple(
                    tuple(item) if isinstance(item, list) else item for item in value
                )
        return result

    total_loss: float
    surrogate_loss: float
    kl_divergence_nats: float
    kl_penalty: float
    active_tokens: int = Field(ge=0)
    clipped_tokens: int = Field(ge=0)
    ratio_min: float
    ratio_max: float
    clip_epsilon: float = Field(gt=0.0, lt=1.0)
    kl_coef: float = Field(ge=0.0)
    kl_estimator: KLEstimator
    kl_applied: bool
    kl_absent_reason: str | None = None
    dloss_dlogprob: tuple[tuple[float, ...], ...]
    token_masks: tuple[tuple[bool, ...], ...]


def compute_grpo_loss_from_logprobs(
    *,
    advantages: Sequence[float],
    old_logprobs: Sequence[Sequence[float]],
    current_logprobs: Sequence[Sequence[float]],
    token_masks: Sequence[Sequence[bool]],
    reference_logprobs: Sequence[Sequence[float]] | None = None,
    clip_epsilon: float = 0.2,
    kl_coef: float = 0.0,
    kl_estimator: KLEstimator | str = KLEstimator.SCHULMAN_K3_NATS,
) -> GRPOLossResult:
    """Hand-checkable clipped GRPO surrogate plus optional k3 KL penalty.

    Returns both the scalar loss components and exact derivatives with respect
    to every active token's current-policy log-probability. Masked positions
    have zero derivative. Empty active masks return zero loss and zero
    derivatives without division by zero.
    """

    estimator = (
        kl_estimator
        if isinstance(kl_estimator, KLEstimator)
        else KLEstimator(str(kl_estimator))
    )
    if not math.isfinite(clip_epsilon) or not (0.0 < clip_epsilon < 1.0):
        raise TrainingContractError("clip_epsilon must be strictly inside (0, 1)")
    if not math.isfinite(kl_coef) or kl_coef < 0.0:
        raise TrainingContractError("kl_coef must be finite and non-negative")
    advantage_tuple = tuple(float(value) for value in advantages)
    if not advantage_tuple:
        raise TrainingContractError("GRPO loss requires at least one advantage")
    if any(not math.isfinite(value) for value in advantage_tuple):
        raise TrainingContractError("GRPO advantages must be finite")
    old_rows = tuple(tuple(float(v) for v in row) for row in old_logprobs)
    current_rows = tuple(tuple(float(v) for v in row) for row in current_logprobs)
    mask_rows = tuple(tuple(bool(v) for v in row) for row in token_masks)
    if len(old_rows) != len(advantage_tuple):
        raise TrainingContractError("advantages count must match logprob group rows")
    if len(current_rows) != len(advantage_tuple):
        raise TrainingContractError("current logprob rows must match advantages")
    if len(mask_rows) != len(advantage_tuple):
        raise TrainingContractError("token mask rows must match advantages")
    for row_index in range(len(advantage_tuple)):
        if not (
            len(old_rows[row_index])
            == len(current_rows[row_index])
            == len(mask_rows[row_index])
        ):
            raise TrainingContractError(
                f"logprob/mask row {row_index} lengths disagree; pad rows explicitly"
            )
    kl_applied = kl_coef > 0.0
    kl_absent_reason: str | None = None
    reference_rows: tuple[tuple[float, ...], ...] = ()
    if kl_applied:
        if estimator is KLEstimator.NONE:
            raise TrainingContractError(
                "kl_coef > 0 requires an explicit KL estimator; 'none' is not allowed"
            )
        if reference_logprobs is None:
            raise TrainingContractError(
                "kl_coef > 0 requires frozen reference-policy logprobs"
            )
        reference_rows = tuple(tuple(float(v) for v in row) for row in reference_logprobs)
        if len(reference_rows) != len(advantage_tuple):
            raise TrainingContractError("reference logprob rows must match advantages")
        for row_index in range(len(advantage_tuple)):
            if len(reference_rows[row_index]) != len(old_rows[row_index]):
                raise TrainingContractError(
                    f"reference logprob row {row_index} length disagrees"
                )
    else:
        kl_absent_reason = GRPO_KL_ABSENT_AT_ZERO_COEF

    group_size = len(advantage_tuple)
    coefficients: list[list[float]] = [
        [0.0 for _ in old_rows[row]] for row in range(group_size)
    ]
    active_count = 0
    clipped_count = 0
    ratio_min = math.inf
    ratio_max = -math.inf
    surrogate_sum = 0.0
    kl_sum = 0.0
    lower = 1.0 - clip_epsilon
    upper = 1.0 + clip_epsilon

    for row in range(group_size):
        advantage = advantage_tuple[row]
        for column, active in enumerate(mask_rows[row]):
            if not active:
                continue
            old_lp = old_rows[row][column]
            current_lp = current_rows[row][column]
            if not math.isfinite(old_lp) or not math.isfinite(current_lp):
                raise TrainingContractError(
                    "active token log-probabilities must be finite"
                )
            log_ratio = current_lp - old_lp
            if log_ratio > 500.0:
                raise TrainingContractError(
                    "importance ratio overflow; refusing to fabricate non-finite loss"
                )
            ratio = math.exp(log_ratio)
            if not math.isfinite(ratio) or ratio <= 0.0:
                raise TrainingContractError("importance ratio must be finite and positive")
            active_count += 1
            ratio_min = min(ratio_min, ratio)
            ratio_max = max(ratio_max, ratio)
            clipped_ratio = min(max(ratio, lower), upper)
            if clipped_ratio != ratio:
                clipped_count += 1
            unclipped_value = ratio * advantage
            clipped_value = clipped_ratio * advantage
            selected = min(unclipped_value, clipped_value)
            surrogate_sum += -selected
            surrogate_branch_active = not (
                (advantage >= 0.0 and ratio > upper)
                or (advantage < 0.0 and ratio < lower)
            )
            surrogate_coefficient = (
                -ratio * advantage if surrogate_branch_active else 0.0
            )
            kl_coefficient = 0.0
            if kl_applied:
                ref_lp = reference_rows[row][column]
                if not math.isfinite(ref_lp):
                    raise TrainingContractError(
                        "active reference log-probabilities must be finite"
                    )
                delta = ref_lp - current_lp
                if delta > 500.0:
                    raise TrainingContractError(
                        "k3 KL overflow; refusing to fabricate non-finite loss"
                    )
                exp_delta = math.exp(delta)
                k3 = exp_delta - delta - 1.0
                if k3 < 0.0:
                    # Convexity guarantees k3 >= 0; tolerate only floating-point noise.
                    if k3 < -1e-9:
                        raise TrainingContractError("k3 KL estimator became negative")
                    k3 = 0.0
                kl_sum += k3
                kl_coefficient = kl_coef * (1.0 - exp_delta)
            coefficients[row][column] = surrogate_coefficient + kl_coefficient

    if active_count == 0:
        zero_rows = tuple(tuple(0.0 for _ in old_rows[row]) for row in range(group_size))
        return GRPOLossResult(
            total_loss=0.0,
            surrogate_loss=0.0,
            kl_divergence_nats=0.0,
            kl_penalty=0.0,
            active_tokens=0,
            clipped_tokens=0,
            ratio_min=1.0,
            ratio_max=1.0,
            clip_epsilon=float(clip_epsilon),
            kl_coef=float(kl_coef),
            kl_estimator=estimator,
            kl_applied=kl_applied,
            kl_absent_reason=kl_absent_reason,
            dloss_dlogprob=zero_rows,
            token_masks=mask_rows,
        )

    surrogate_loss = surrogate_sum / float(active_count)
    kl_divergence = kl_sum / float(active_count)
    kl_penalty = kl_coef * kl_divergence if kl_applied else 0.0
    total_loss = surrogate_loss + kl_penalty
    scaled_coefficients = tuple(
        tuple(value / float(active_count) for value in row) for row in coefficients
    )
    for name, value in (
        ("total_loss", total_loss),
        ("surrogate_loss", surrogate_loss),
        ("kl_divergence", kl_divergence),
    ):
        if not math.isfinite(value):
            raise TrainingContractError(f"GRPO {name} is non-finite")
    if any(
        not math.isfinite(value)
        for row in scaled_coefficients
        for value in row
    ):
        raise TrainingContractError("GRPO dloss/dlogprob contains non-finite values")
    return GRPOLossResult(
        total_loss=float(total_loss),
        surrogate_loss=float(surrogate_loss),
        kl_divergence_nats=float(kl_divergence),
        kl_penalty=float(kl_penalty),
        active_tokens=active_count,
        clipped_tokens=clipped_count,
        ratio_min=float(ratio_min),
        ratio_max=float(ratio_max),
        clip_epsilon=float(clip_epsilon),
        kl_coef=float(kl_coef),
        kl_estimator=estimator,
        kl_applied=kl_applied,
        kl_absent_reason=kl_absent_reason,
        dloss_dlogprob=scaled_coefficients,
        token_masks=mask_rows,
    )


# --------------------------------------------------------- policy log-probs


def validate_allowed_token_ids(
    allowed_token_ids: Sequence[int] | None,
    *,
    vocab_size: int,
) -> tuple[int, ...] | None:
    """Validate an optional allowed action-vocabulary token-id tuple."""

    if allowed_token_ids is None:
        return None
    resolved = tuple(int(token) for token in allowed_token_ids)
    if not resolved:
        return None
    if len(set(resolved)) != len(resolved):
        raise TrainingContractError("allowed_token_ids must not contain duplicates")
    for token in resolved:
        if token < 0 or token >= vocab_size:
            raise TrainingContractError(
                f"allowed token id {token} is outside vocab size {vocab_size}"
            )
    return resolved


def masked_policy_probabilities(
    logits: npt.NDArray[Any],
    allowed_token_ids: Sequence[int] | None = None,
) -> npt.NDArray[np.float64]:
    """Softmax over the optional allowed vocabulary mask; zeros outside it."""

    row = np.asarray(logits, dtype=np.float64)
    if row.ndim != 1:
        raise TrainingContractError("masked_policy_probabilities expects a 1-D logit row")
    if not np.all(np.isfinite(row)):
        raise TrainingContractError("model produced non-finite logits")
    mask = np.ones(row.shape[0], dtype=np.bool_)
    if allowed_token_ids is not None:
        mask[:] = False
        for token in allowed_token_ids:
            if token < 0 or token >= row.shape[0]:
                raise TrainingContractError(
                    f"allowed token id {token} is outside logits dimension {row.shape[0]}"
                )
            mask[int(token)] = True
        if not bool(np.any(mask)):
            raise TrainingContractError("allowed_token_ids selects no vocabulary entry")
    masked = np.where(mask, row, -np.inf)
    maximum = float(np.max(masked))
    if not math.isfinite(maximum):
        raise TrainingContractError("masked logits contain no finite entry")
    exp_values = np.where(mask, np.exp(masked - maximum), 0.0)
    total = float(np.sum(exp_values))
    if not math.isfinite(total) or total <= 0.0:
        raise TrainingContractError("masked policy softmax denominator is invalid")
    return np.asarray(exp_values / total, dtype=np.float64)


def masked_policy_log_probs(
    logits: npt.NDArray[Any],
    allowed_token_ids: Sequence[int] | None = None,
) -> npt.NDArray[np.float64]:
    """Stable log-softmax over the optional allowed vocabulary mask (nats)."""

    row = np.asarray(logits, dtype=np.float64)
    if row.ndim != 1:
        raise TrainingContractError("masked_policy_log_probs expects a 1-D logit row")
    probabilities = masked_policy_probabilities(row, allowed_token_ids)
    with np.errstate(divide="ignore"):
        return np.asarray(
            np.where(probabilities > 0.0, np.log(probabilities), -np.inf),
            dtype=np.float64,
        )


def token_logprob_from_logits(
    logits: npt.NDArray[Any],
    token_id: int,
    *,
    allowed_token_ids: Sequence[int] | None = None,
) -> float:
    """Current-policy log-probability (nats) for one token at one position."""

    row = np.asarray(logits, dtype=np.float64)
    if token_id < 0 or token_id >= row.shape[0]:
        raise TrainingContractError(f"token id {token_id} is outside logits row")
    probabilities = masked_policy_probabilities(row, allowed_token_ids)
    probability = float(probabilities[int(token_id)])
    if probability <= 0.0 or not math.isfinite(probability):
        raise TrainingContractError(
            f"token id {token_id} has zero probability under the allowed vocabulary mask"
        )
    return float(math.log(probability))


def token_logprobs_for_sequence(
    logits: npt.NDArray[Any],
    target_ids: Sequence[int],
    positions: Sequence[int],
    *,
    allowed_token_ids: Sequence[int] | None = None,
) -> tuple[float, ...]:
    """Per-target log-probabilities for selected sequence positions."""

    matrix = np.asarray(logits, dtype=np.float64)
    if matrix.ndim != 3 or matrix.shape[0] != 1:
        raise TrainingContractError(
            "token_logprobs_for_sequence expects logits with shape (1, seq, vocab)"
        )
    values: list[float] = []
    for target_id, position in zip(target_ids, positions, strict=True):
        if position < 0 or position >= matrix.shape[1]:
            raise TrainingContractError("logprob position is outside sequence length")
        values.append(
            token_logprob_from_logits(
                matrix[0, position, :],
                int(target_id),
                allowed_token_ids=allowed_token_ids,
            )
        )
    return tuple(values)


def logprob_table_from_rows(
    rows: Sequence[Sequence[float]], width: int, *, fill: float = 0.0
) -> tuple[tuple[float, ...], ...]:
    """Right-pad ragged per-rollout logprob rows for the group-level math."""

    padded: list[tuple[float, ...]] = []
    for row in rows:
        values = [float(value) for value in row]
        if len(values) > width:
            raise TrainingContractError("logprob row exceeds padded group width")
        values.extend(fill for _ in range(width - len(values)))
        padded.append(tuple(values))
    return tuple(padded)


def objective_descriptor() -> Mapping[str, Any]:
    """Return the pinned variant descriptor as a plain JSON-safe mapping."""

    return GRPO_VARIANT_SPEC.descriptor()


__all__ = [
    "GRPO_ALGORITHM_REFERENCE",
    "GRPO_KL_ABSENT_AT_ZERO_COEF",
    "GRPO_LOGPROB_UNITS",
    "GRPO_LOSS_DEFINITION",
    "GRPO_MASK_AXES",
    "GRPO_REWARD_UNITS",
    "GRPO_SEQUENCE_AXES",
    "GRPO_TOKEN_AXIS",
    "GRPO_VARIANT_ID",
    "GRPO_VARIANT_SPEC",
    "DegenerateGroupPolicy",
    "GRPOLossResult",
    "GRPOVariantSpec",
    "GroupAdvantageResult",
    "KLEstimator",
    "RolloutStatus",
    "compute_group_advantages",
    "compute_grpo_loss_from_logprobs",
    "logprob_table_from_rows",
    "masked_policy_log_probs",
    "masked_policy_probabilities",
    "objective_descriptor",
    "token_logprob_from_logits",
    "token_logprobs_for_sequence",
    "validate_allowed_token_ids",
]
