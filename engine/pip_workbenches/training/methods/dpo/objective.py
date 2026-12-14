"""Exact Rafailov et al. (2023) DPO objective, gradients and honest KL (M8·2).

Sequence log-probabilities are summed over supervised response/END tokens with
axes ``("batch", "seq")`` and units ``nats``.  The DPO loss is::

    L_DPO(pi_theta; pi_ref) = -E[ log sigmoid( beta * (
        log pi_theta(y_w|x) - log pi_ref(y_w|x)
        - (log pi_theta(y_l|x) - log pi_ref(y_l|x)) ) ) ]

``beta`` scales this reference-relative preference objective and is **not** a
measured KL divergence.  KL is reported only when an estimator is explicitly
computed (with estimator name and ``nats`` units); otherwise a
:class:`DPOKLReport` records an explicit ``absent_reason``.

The analytical parameter/LoRA update is exact reverse-mode differentiation via
the M5·3 :class:`GradientContext`: the upstream logit gradient is the exact
chain rule through the softmax/log-probability terms of the DPO loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from pip_workbenches.session.reference_backend import (
    GradientResult,
    ReferenceTransformer,
)
from pip_workbenches.training.contracts import DPOReferenceContract
from pip_workbenches.training.methods.dpo.constants import (
    DPO_BETA_IS_MEASURED_KL,
    DPO_KL_ABSENT_REASON,
    DPO_LOGPROB_AXES,
    DPO_LOGPROB_UNITS,
    DPO_LOSS_DEFINITION,
    DPO_OBJECTIVE_EXPRESSION,
    DPO_OBJECTIVE_NAME,
    KL_ESTIMATOR_NONE,
    KL_ESTIMATOR_SCHULMAN_K1,
    KL_ESTIMATOR_SCHULMAN_K3,
    KL_ESTIMATORS,
    DPOKLReport,
    DPOReferenceError,
    DPOValidationError,
)
from pip_workbenches.training.methods.dpo.pairs import (
    CollatedDPOBatch,
    ReferenceLogProbCache,
    ReferenceLogProbCacheEntry,
)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]

HAND_COMPUTABLE_DPO_LOGPROBS: Final[dict[str, float]] = {
    "beta": 0.5,
    "chosen_policy_logprob": -2.0,
    "chosen_reference_logprob": -2.5,
    "rejected_policy_logprob": -3.0,
    "rejected_reference_logprob": -2.0,
}


@dataclass(frozen=True)
class DPOObjectiveResult:
    """Per-pair and mean DPO objective values for one hand-checkable batch."""

    pair_ids: tuple[str, ...]
    beta: float
    chosen_policy_logprobs: FloatArray
    rejected_policy_logprobs: FloatArray
    chosen_reference_logprobs: FloatArray
    rejected_reference_logprobs: FloatArray
    chosen_log_ratios: FloatArray
    rejected_log_ratios: FloatArray
    chosen_implicit_rewards: FloatArray
    rejected_implicit_rewards: FloatArray
    margins: FloatArray
    losses: FloatArray
    mean_loss: float
    accuracy: float
    gradient_chosen_logprob: FloatArray
    gradient_rejected_logprob: FloatArray
    beta_is_measured_kl: bool = DPO_BETA_IS_MEASURED_KL


@dataclass(frozen=True)
class DPOForwardResult:
    """Combined chosen/rejected policy forward with token and sequence log-probs."""

    combined_input_ids: IntArray
    combined_target_ids: IntArray
    combined_loss_mask: BoolArray
    logits: FloatArray
    token_logprobs: FloatArray
    chosen_policy_logprobs: FloatArray
    rejected_policy_logprobs: FloatArray


def stable_sigmoid(values: FloatArray) -> FloatArray:
    """Numerically stable elementwise logistic sigmoid."""

    x = np.asarray(values, dtype=np.float64)
    positive = x >= 0.0
    exp_neg = np.exp(-np.where(positive, x, 0.0))
    exp_pos = np.exp(np.where(positive, 0.0, x))
    return np.where(positive, 1.0 / (1.0 + exp_neg), exp_pos / (1.0 + exp_pos))


def log_softmax(logits: FloatArray, *, axis: int = -1) -> FloatArray:
    """Stable log-softmax along ``axis``."""

    values = np.asarray(logits, dtype=np.float64)
    max_values = np.max(values, axis=axis, keepdims=True)
    shifted = values - max_values
    log_z = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_z


def per_token_logprobs_from_logits(
    logits: FloatArray,
    target_ids: IntArray,
) -> FloatArray:
    """Log-probability of each target token under its row's logits."""

    logits_array = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(target_ids, dtype=np.int64)
    if logits_array.ndim != 3:
        raise DPOValidationError("logits must have shape (batch, seq, vocab)")
    if targets.shape != logits_array.shape[:2]:
        raise DPOValidationError(
            "target_ids shape must match (batch, seq) of logits"
        )
    vocab_size = int(logits_array.shape[-1])
    if np.any(targets < 0) or np.any(targets >= vocab_size):
        raise DPOValidationError("target token id is outside the vocabulary")
    log_probs = log_softmax(logits_array, axis=-1)
    gathered = np.take_along_axis(log_probs, targets[:, :, None], axis=-1)[:, :, 0]
    result = np.asarray(gathered, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise DPOValidationError("log-probabilities contain non-finite values")
    return result


def sequence_logprobs_from_logits(
    logits: FloatArray,
    target_ids: IntArray,
    loss_mask: BoolArray,
) -> FloatArray:
    """Sum supervised target log-probabilities per row (axes ``(batch, seq)``)."""

    token_logprobs = per_token_logprobs_from_logits(logits, target_ids)
    mask = np.asarray(loss_mask, dtype=np.bool_)
    if mask.shape != token_logprobs.shape:
        raise DPOValidationError("loss_mask shape must match (batch, seq) logits")
    counts = np.sum(mask, axis=1)
    if np.any(counts == 0):
        raise DPOValidationError("every sequence requires at least one supervised token")
    masked = np.where(mask, token_logprobs, 0.0)
    sums = np.sum(masked, axis=1)
    if not np.all(np.isfinite(sums)):
        raise DPOValidationError("sequence log-probabilities contain non-finite values")
    return np.asarray(sums, dtype=np.float64)


def _combine_batch(
    batch: CollatedDPOBatch,
) -> tuple[IntArray, IntArray, BoolArray]:
    if batch.batch_size < 1:
        raise DPOValidationError("DPO batch must contain at least one pair")
    chosen_width = int(batch.chosen_input_ids.shape[1])
    rejected_width = int(batch.rejected_input_ids.shape[1])
    width = max(chosen_width, rejected_width)
    rows = batch.batch_size * 2
    inputs = np.zeros((rows, width), dtype=np.int64)
    targets = np.zeros((rows, width), dtype=np.int64)
    masks = np.zeros((rows, width), dtype=np.bool_)
    inputs[: batch.batch_size, :chosen_width] = batch.chosen_input_ids
    inputs[batch.batch_size :, :rejected_width] = batch.rejected_input_ids
    targets[: batch.batch_size, :chosen_width] = batch.chosen_target_ids
    targets[batch.batch_size :, :rejected_width] = batch.rejected_target_ids
    masks[: batch.batch_size, :chosen_width] = batch.chosen_loss_mask
    masks[batch.batch_size :, :rejected_width] = batch.rejected_loss_mask
    return inputs, targets, masks


def forward_dpo_batch(
    backend: ReferenceTransformer,
    batch: CollatedDPOBatch,
) -> DPOForwardResult:
    """Run policy/reference forward over concatenated chosen+rejected rows."""

    combined_inputs, combined_targets, combined_mask = _combine_batch(batch)
    forward = backend.forward(combined_inputs)
    logits = np.asarray(forward.raw_logits, dtype=np.float64)
    if logits.ndim != 3 or logits.shape[:2] != combined_inputs.shape:
        raise DPOValidationError("backend returned logits with unexpected shape")
    token_logprobs = per_token_logprobs_from_logits(logits, combined_targets)
    counts = np.sum(combined_mask, axis=1)
    if np.any(counts == 0):
        raise DPOValidationError("every combined sequence needs supervised tokens")
    sequence_sums = np.sum(
        np.where(combined_mask, token_logprobs, 0.0), axis=1
    )
    chosen_sequence = np.asarray(sequence_sums[: batch.batch_size], dtype=np.float64)
    rejected_sequence = np.asarray(sequence_sums[batch.batch_size :], dtype=np.float64)
    return DPOForwardResult(
        combined_input_ids=combined_inputs,
        combined_target_ids=combined_targets,
        combined_loss_mask=combined_mask,
        logits=np.asarray(logits, dtype=np.float64),
        token_logprobs=np.asarray(token_logprobs, dtype=np.float64),
        chosen_policy_logprobs=chosen_sequence,
        rejected_policy_logprobs=rejected_sequence,
    )


def _as_logprob_vector(value: Any, *, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise DPOValidationError(f"{name} must be a 1-D batch of sequence log-probs")
    if array.size == 0:
        raise DPOValidationError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise DPOValidationError(f"{name} contains non-finite values")
    return array


def compute_dpo_loss_from_logprobs(
    policy_chosen_logprobs: Any,
    policy_rejected_logprobs: Any,
    reference_chosen_logprobs: Any,
    reference_rejected_logprobs: Any,
    *,
    beta: float,
    pair_ids: tuple[str, ...] | None = None,
) -> DPOObjectiveResult:
    """Exact DPO loss, implicit reward margin and log-prob gradients.

    :math:`\\log \\pi(y|x)` is the summed supervised response log-probability in
    ``nats``.  The loss is averaged over the batch of preference pairs.
    """

    if not np.isfinite(beta) or beta <= 0.0:
        raise DPOValidationError("beta must be a finite positive number")
    chosen_p = _as_logprob_vector(policy_chosen_logprobs, name="policy_chosen_logprobs")
    rejected_p = _as_logprob_vector(
        policy_rejected_logprobs, name="policy_rejected_logprobs"
    )
    chosen_r = _as_logprob_vector(
        reference_chosen_logprobs, name="reference_chosen_logprobs"
    )
    rejected_r = _as_logprob_vector(
        reference_rejected_logprobs, name="reference_rejected_logprobs"
    )
    if not (
        chosen_p.shape == rejected_p.shape == chosen_r.shape == rejected_r.shape
    ):
        raise DPOValidationError("all log-probability vectors must share batch shape")
    count = int(chosen_p.shape[0])
    if pair_ids is None:
        resolved_ids = tuple(f"pair-{index}" for index in range(count))
    else:
        if len(pair_ids) != count:
            raise DPOValidationError("pair_ids length must match the batch size")
        resolved_ids = tuple(pair_ids)
    chosen_ratio = chosen_p - chosen_r
    rejected_ratio = rejected_p - rejected_r
    chosen_reward = beta * chosen_ratio
    rejected_reward = beta * rejected_ratio
    margins = chosen_reward - rejected_reward
    losses = np.logaddexp(0.0, -margins)
    mean_loss = float(np.mean(losses))
    if not np.isfinite(mean_loss):
        raise DPOValidationError("DPO loss became non-finite")
    sigmoid_neg_margin = stable_sigmoid(-margins)
    scale = float(beta) / float(count)
    gradient_chosen = -scale * sigmoid_neg_margin
    gradient_rejected = scale * sigmoid_neg_margin
    accuracy = float(np.mean(margins > 0.0))
    return DPOObjectiveResult(
        pair_ids=resolved_ids,
        beta=float(beta),
        chosen_policy_logprobs=chosen_p,
        rejected_policy_logprobs=rejected_p,
        chosen_reference_logprobs=chosen_r,
        rejected_reference_logprobs=rejected_r,
        chosen_log_ratios=np.asarray(chosen_ratio, dtype=np.float64),
        rejected_log_ratios=np.asarray(rejected_ratio, dtype=np.float64),
        chosen_implicit_rewards=np.asarray(chosen_reward, dtype=np.float64),
        rejected_implicit_rewards=np.asarray(rejected_reward, dtype=np.float64),
        margins=np.asarray(margins, dtype=np.float64),
        losses=np.asarray(losses, dtype=np.float64),
        mean_loss=mean_loss,
        accuracy=accuracy,
        gradient_chosen_logprob=np.asarray(gradient_chosen, dtype=np.float64),
        gradient_rejected_logprob=np.asarray(gradient_rejected, dtype=np.float64),
    )


def compute_dpo_objective(
    backend: ReferenceTransformer,
    batch: CollatedDPOBatch,
    reference_chosen_logprobs: Any,
    reference_rejected_logprobs: Any,
    *,
    beta: float,
) -> DPOObjectiveResult:
    """Forward-only exact DPO objective for a collated preference batch."""

    forward = forward_dpo_batch(backend, batch)
    return compute_dpo_loss_from_logprobs(
        forward.chosen_policy_logprobs,
        forward.rejected_policy_logprobs,
        reference_chosen_logprobs,
        reference_rejected_logprobs,
        beta=beta,
        pair_ids=batch.pair_ids,
    )


def compute_dpo_gradient(
    backend: ReferenceTransformer,
    batch: CollatedDPOBatch,
    reference_chosen_logprobs: Any,
    reference_rejected_logprobs: Any,
    *,
    beta: float,
) -> tuple[DPOObjectiveResult, GradientResult]:
    """Exact analytical DPO parameter/LoRA gradients through M5·3 reverse mode."""

    forward = forward_dpo_batch(backend, batch)
    objective = compute_dpo_loss_from_logprobs(
        forward.chosen_policy_logprobs,
        forward.rejected_policy_logprobs,
        reference_chosen_logprobs,
        reference_rejected_logprobs,
        beta=beta,
        pair_ids=batch.pair_ids,
    )
    log_probs = log_softmax(forward.logits, axis=-1)
    probs = np.exp(log_probs)
    one_hot = np.zeros_like(probs)
    np.put_along_axis(
        one_hot,
        forward.combined_target_ids[:, :, None],
        1.0,
        axis=-1,
    )
    # d log pi(y|x) / d logits = one_hot - softmax(logits)
    chosen_grad = objective.gradient_chosen_logprob
    rejected_grad = objective.gradient_rejected_logprob
    upstream = np.concatenate(
        [
            chosen_grad[:, None, None] * (one_hot[: batch.batch_size] - probs[: batch.batch_size]),
            rejected_grad[:, None, None]
            * (one_hot[batch.batch_size :] - probs[batch.batch_size :]),
        ],
        axis=0,
    )
    upstream = np.where(
        forward.combined_loss_mask[:, :, None],
        upstream,
        0.0,
    ).astype(backend.config.np_dtype, copy=False)
    if not np.all(np.isfinite(upstream)):
        raise DPOValidationError("DPO upstream logit gradient is non-finite")
    with backend.gradient_context() as context:
        gradient = context.backward_from_logits(
            forward.combined_input_ids,
            np.asarray(upstream, dtype=backend.config.np_dtype),
        )
    return objective, gradient


def compute_reference_logprob_cache(
    reference_backend: ReferenceTransformer,
    batch: CollatedDPOBatch,
    *,
    reference_contract: DPOReferenceContract,
    dataset_sha256: str,
    created_at_ms: int = 0,
) -> ReferenceLogProbCache:
    """Compute a validated frozen-reference log-prob cache for a batch."""

    if reference_backend.active_adapter_ids:
        raise DPOReferenceError(
            "reference log-prob cache requires an unadapted frozen reference backend"
        )
    identity = reference_backend.identity
    if reference_backend.base_weights_sha256 != reference_contract.base_weights_sha256:
        raise DPOReferenceError(
            "reference backend weights SHA-256 disagrees with the frozen contract"
        )
    if (
        identity.checkpoint_id != reference_contract.reference_checkpoint_id
        or identity.checkpoint_revision != reference_contract.reference_checkpoint_revision
    ):
        raise DPOReferenceError(
            "reference backend checkpoint identity/revision disagrees with contract"
        )
    forward = forward_dpo_batch(reference_backend, batch)
    if reference_backend.base_weights_sha256 != reference_contract.base_weights_sha256:
        raise DPOReferenceError("frozen reference weights changed during cache computation")
    entries = tuple(
        ReferenceLogProbCacheEntry(
            pair_id=pair_id,
            chosen_logprob=float(forward.chosen_policy_logprobs[index]),
            rejected_logprob=float(forward.rejected_policy_logprobs[index]),
            chosen_supervised_tokens=int(np.sum(batch.chosen_loss_mask[index])),
            rejected_supervised_tokens=int(np.sum(batch.rejected_loss_mask[index])),
        )
        for index, pair_id in enumerate(batch.pair_ids)
    )
    return ReferenceLogProbCache.create(
        reference_checkpoint_id=reference_contract.reference_checkpoint_id,
        reference_checkpoint_revision=reference_contract.reference_checkpoint_revision,
        reference_checkpoint_hash=reference_contract.base_weights_sha256,
        tokenizer_id=identity.tokenizer_id,
        dataset_sha256=dataset_sha256,
        entries=entries,
        created_at_ms=created_at_ms,
    )


def compute_token_kl_estimator(
    log_ratio_policy_over_reference: Any,
    *,
    estimator: str,
) -> float:
    """Explicit token-level KL estimator on provided response-token log-ratios.

    ``estimator`` must be ``schulman_k1_nats`` or ``schulman_k3_nats``:
    ``k1 = delta`` and ``k3 = exp(-delta) - 1 + delta`` where
    ``delta = log(pi_theta / pi_ref)``; returned in ``nats``.
    """

    if estimator not in KL_ESTIMATORS:
        raise DPOValidationError(
            f"unknown KL estimator {estimator!r}; expected one of {KL_ESTIMATORS}"
        )
    delta = np.asarray(log_ratio_policy_over_reference, dtype=np.float64).reshape(-1)
    if delta.size == 0 or not np.all(np.isfinite(delta)):
        raise DPOValidationError("KL estimator requires finite non-empty token log-ratios")
    if estimator == KL_ESTIMATOR_SCHULMAN_K1:
        values = delta
    elif estimator == KL_ESTIMATOR_SCHULMAN_K3:
        values = np.expm1(-delta) + delta
    else:  # pragma: no cover - guarded by membership above
        raise DPOValidationError(f"unknown KL estimator {estimator!r}")
    value = float(np.mean(values))
    if not np.isfinite(value):
        raise DPOValidationError("KL estimator produced a non-finite value")
    return value


def compute_dpo_kl_estimate(
    policy_backend: ReferenceTransformer,
    reference_backend: ReferenceTransformer,
    batch: CollatedDPOBatch,
    *,
    estimator: str,
) -> DPOKLReport:
    """Explicitly measured token-level KL report with estimator name and units."""

    if estimator == KL_ESTIMATOR_NONE:
        return DPOKLReport.absent(DPO_KL_ABSENT_REASON)
    if policy_backend.config.model_dump(mode="json") != reference_backend.config.model_dump(
        mode="json"
    ):
        raise DPOValidationError(
            "policy and reference architectures must match to estimate KL"
        )
    if reference_backend.active_adapter_ids:
        raise DPOReferenceError(
            "reference backend used for KL must remain unadapted and frozen"
        )
    policy_forward = forward_dpo_batch(policy_backend, batch)
    reference_forward = forward_dpo_batch(reference_backend, batch)
    mask = policy_forward.combined_loss_mask
    delta = (policy_forward.token_logprobs - reference_forward.token_logprobs)[mask]
    value = compute_token_kl_estimator(delta, estimator=estimator)
    return DPOKLReport.measured_value(
        estimator=estimator,
        value_nats=value,
        units="nats",
    )


def run_hand_computable_dpo_fixture() -> DPOObjectiveResult:
    """Evaluate the small hand-computable log-probability fixture."""

    fixture = HAND_COMPUTABLE_DPO_LOGPROBS
    return compute_dpo_loss_from_logprobs(
        [fixture["chosen_policy_logprob"]],
        [fixture["rejected_policy_logprob"]],
        [fixture["chosen_reference_logprob"]],
        [fixture["rejected_reference_logprob"]],
        beta=fixture["beta"],
        pair_ids=("hand-pair-1",),
    )


__all__ = [
    "DPO_LOGPROB_AXES",
    "DPO_LOGPROB_UNITS",
    "DPO_LOSS_DEFINITION",
    "DPO_OBJECTIVE_EXPRESSION",
    "DPO_OBJECTIVE_NAME",
    "HAND_COMPUTABLE_DPO_LOGPROBS",
    "DPOForwardResult",
    "DPOObjectiveResult",
    "compute_dpo_gradient",
    "compute_dpo_kl_estimate",
    "compute_dpo_loss_from_logprobs",
    "compute_dpo_objective",
    "compute_reference_logprob_cache",
    "compute_token_kl_estimator",
    "forward_dpo_batch",
    "log_softmax",
    "per_token_logprobs_from_logits",
    "run_hand_computable_dpo_fixture",
    "sequence_logprobs_from_logits",
    "stable_sigmoid",
]
